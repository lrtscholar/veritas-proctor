/**
 * VeritasProctor — ExamSoft-Parity Offline Resilience & Sync Queue (`OfflineSyncQueue`)
 * =====================================================================================
 * Guarantees zero lost MBA answers or integrity telemetry events across transient Wi-Fi
 * drops, campus router handoffs, or server hiccups:
 *   - Primary persistence: IndexedDB (`veritas_proctor_offline_v1`, store `sync_queue`)
 *   - Automatic fallback #1: `window.localStorage` (`veritas_proctor_offline_v1_queue`)
 *   - Automatic fallback #2: in-memory FIFO array (Node.js / restricted private mode)
 *   - Strict FIFO draining to `/api/sessions/:id/answers` and `/api/sessions/:id/events`
 *   - Graceful retry on network failure without dropping or reordering queued answers
 *   - Reactive subscriber notifications (`subscribe`) + `online`/`offline` auto-sync
 *   - IT evaluation helper `simulateOfflineDrop(durationMs)` for exam-day resilience demos
 */

const DEFAULT_DB_NAME = 'veritas_proctor_offline_v1';
const DB_VERSION = 1;
const STORE_NAME = 'sync_queue';
const LOCAL_STORAGE_KEY = 'veritas_proctor_offline_v1_queue';

function hasIndexedDB() {
  try {
    return typeof indexedDB !== 'undefined' && indexedDB !== null && typeof indexedDB.open === 'function';
  } catch {
    return false;
  }
}

function hasLocalStorage() {
  try {
    if (typeof localStorage === 'undefined' || localStorage === null) return false;
    const probe = '__vp_offline_probe__';
    localStorage.setItem(probe, '1');
    localStorage.removeItem(probe);
    return true;
  } catch {
    return false;
  }
}

function idbRequestToPromise(req) {
  return new Promise((resolve, reject) => {
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error || new Error('IndexedDB request failed'));
  });
}

function idbTxComplete(tx) {
  return new Promise((resolve, reject) => {
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error || new Error('IndexedDB transaction failed'));
    tx.onabort = () => reject(tx.error || new Error('IndexedDB transaction aborted'));
  });
}

function sortFifo(items) {
  return items.sort((a, b) => {
    if (a.id < b.id) return -1;
    if (a.id > b.id) return 1;
    return 0;
  });
}

function buildEndpoint(kind, sessionId) {
  const safeId = encodeURIComponent(String(sessionId));
  return kind === 'answer'
    ? `/api/sessions/${safeId}/answers`
    : `/api/sessions/${safeId}/events`;
}

export class OfflineSyncQueue {
  constructor(options = {}) {
    this.dbName = options.dbName || DEFAULT_DB_NAME;
    this.localStorageKey = options.localStorageKey || LOCAL_STORAGE_KEY;
    this.storageMode = options.storageMode || 'auto'; // 'auto' | 'indexeddb' | 'localstorage' | 'memory'
    this.autoFlushIntervalMs = options.autoFlushIntervalMs || 5000;

    this._db = null;
    this._storageBackend = 'uninitialized'; // 'indexeddb' | 'localstorage' | 'memory'
    this._initPromise = null;
    this._memoryStore = [];
    this._seq = 0;

    this._subscribers = new Set();
    this._apiClient = null;
    this._syncTimer = null;
    this._boundOnlineHandler = null;
    this._boundOfflineHandler = null;
    this._autoSyncRunning = false;

    this._flushing = false;
    this._flushPromise = null;
    this._simulatedOffline = false;
    this._simulatedOfflineUntil = 0;
    this._simOfflineTimer = null;

    this.pendingCount = 0;
    this.pendingAnswers = 0;
    this.pendingEvents = 0;
    this.totalFlushed = 0;
    this.lastFlushAt = null;
    this.lastError = null;
  }

  /* ==========================================================================
   * STORAGE LAYER (IndexedDB -> localStorage -> In-Memory)
   * ========================================================================== */

  async _ensureStorage() {
    if (this._storageBackend !== 'uninitialized') {
      return this._storageBackend;
    }
    if (this._initPromise) {
      return this._initPromise;
    }

    this._initPromise = (async () => {
      const preferIdb = this.storageMode === 'auto' || this.storageMode === 'indexeddb';
      const allowLs = this.storageMode === 'auto' || this.storageMode === 'localstorage';

      if (preferIdb && hasIndexedDB()) {
        try {
          this._db = await this._openIndexedDb();
          this._storageBackend = 'indexeddb';
          await this._refreshCachedCounts();
          return this._storageBackend;
        } catch {
          this._db = null;
        }
      }

      if (allowLs && hasLocalStorage()) {
        this._storageBackend = 'localstorage';
        await this._refreshCachedCounts();
        return this._storageBackend;
      }

      this._storageBackend = 'memory';
      await this._refreshCachedCounts();
      return this._storageBackend;
    })();

    try {
      return await this._initPromise;
    } finally {
      this._initPromise = null;
    }
  }

  _openIndexedDb() {
    return new Promise((resolve, reject) => {
      const req = indexedDB.open(this.dbName, DB_VERSION);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(STORE_NAME)) {
          const store = db.createObjectStore(STORE_NAME, { keyPath: 'id' });
          store.createIndex('sessionId', 'sessionId', { unique: false });
          store.createIndex('kind', 'kind', { unique: false });
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error || new Error('Failed to open IndexedDB'));
      req.onblocked = () => reject(new Error('IndexedDB open blocked'));
    });
  }

  _readLocalStorageItems() {
    try {
      const raw = localStorage.getItem(this.localStorageKey);
      if (!raw) return [];
      const parsed = JSON.parse(raw);
      return Array.isArray(parsed) ? sortFifo(parsed) : [];
    } catch {
      return [];
    }
  }

  _writeLocalStorageItems(items) {
    try {
      localStorage.setItem(this.localStorageKey, JSON.stringify(items));
    } catch {
      // If quota exceeded, gracefully migrate into memory so answers are not lost in-session
      this._memoryStore = items.slice();
      this._storageBackend = 'memory';
    }
  }

  async _putItem(item) {
    const backend = await this._ensureStorage();
    if (backend === 'indexeddb' && this._db) {
      try {
        const tx = this._db.transaction(STORE_NAME, 'readwrite');
        tx.objectStore(STORE_NAME).put(item);
        await idbTxComplete(tx);
        return;
      } catch {
        // Fallback to localStorage or memory on runtime IDB failure
        this._storageBackend = hasLocalStorage() ? 'localstorage' : 'memory';
      }
    }

    if (this._storageBackend === 'localstorage') {
      const items = this._readLocalStorageItems();
      const idx = items.findIndex((x) => x.id === item.id);
      if (idx >= 0) items[idx] = item;
      else items.push(item);
      this._writeLocalStorageItems(sortFifo(items));
      return;
    }

    const idx = this._memoryStore.findIndex((x) => x.id === item.id);
    if (idx >= 0) this._memoryStore[idx] = item;
    else this._memoryStore.push(item);
    sortFifo(this._memoryStore);
  }

  async _deleteItem(id) {
    const backend = await this._ensureStorage();
    if (backend === 'indexeddb' && this._db) {
      try {
        const tx = this._db.transaction(STORE_NAME, 'readwrite');
        tx.objectStore(STORE_NAME).delete(id);
        await idbTxComplete(tx);
        return;
      } catch {
        this._storageBackend = hasLocalStorage() ? 'localstorage' : 'memory';
      }
    }

    if (this._storageBackend === 'localstorage') {
      const items = this._readLocalStorageItems().filter((x) => x.id !== id);
      this._writeLocalStorageItems(items);
      return;
    }

    this._memoryStore = this._memoryStore.filter((x) => x.id !== id);
  }

  async _getAllItems() {
    const backend = await this._ensureStorage();
    if (backend === 'indexeddb' && this._db) {
      try {
        const tx = this._db.transaction(STORE_NAME, 'readonly');
        const items = await idbRequestToPromise(tx.objectStore(STORE_NAME).getAll());
        return sortFifo(Array.isArray(items) ? items : []);
      } catch {
        this._storageBackend = hasLocalStorage() ? 'localstorage' : 'memory';
      }
    }

    if (this._storageBackend === 'localstorage') {
      return this._readLocalStorageItems();
    }

    return sortFifo(this._memoryStore.slice());
  }

  async _clearStorage() {
    const backend = await this._ensureStorage();
    if (backend === 'indexeddb' && this._db) {
      try {
        const tx = this._db.transaction(STORE_NAME, 'readwrite');
        tx.objectStore(STORE_NAME).clear();
        await idbTxComplete(tx);
        return;
      } catch {
        // Ignore and fall through
      }
    }
    if (this._storageBackend === 'localstorage') {
      try {
        localStorage.removeItem(this.localStorageKey);
      } catch {
        // Ignore
      }
    }
    this._memoryStore = [];
  }

  async _refreshCachedCounts() {
    const items = await this._getAllItems();
    this.pendingCount = items.length;
    let answers = 0;
    let events = 0;
    for (let i = 0; i < items.length; i += 1) {
      if (items[i].kind === 'answer') answers += 1;
      else events += 1;
    }
    this.pendingAnswers = answers;
    this.pendingEvents = events;
    return items;
  }

  /* ==========================================================================
   * PUBLIC QUEUE API
   * ========================================================================== */

  isOnline() {
    if (this._simulatedOffline) return false;
    if (typeof navigator !== 'undefined' && typeof navigator.onLine === 'boolean') {
      return navigator.onLine;
    }
    return true;
  }

  getStatus() {
    const simulatedOfflineRemainingMs = this._simulatedOffline
      ? Math.max(0, this._simulatedOfflineUntil - Date.now())
      : 0;
    return {
      online: this.isOnline(),
      simulatedOffline: this._simulatedOffline,
      simulatedOfflineRemainingMs,
      pendingCount: this.pendingCount,
      pendingAnswers: this.pendingAnswers,
      pendingEvents: this.pendingEvents,
      flushing: this._flushing,
      autoSyncRunning: this._autoSyncRunning,
      storageBackend: this._storageBackend,
      totalFlushed: this.totalFlushed,
      lastFlushAt: this.lastFlushAt,
      lastError: this.lastError,
    };
  }

  _notify() {
    const snapshot = this.getStatus();
    for (const cb of this._subscribers) {
      try {
        cb(snapshot);
      } catch (err) {
        console.error('[OfflineSyncQueue] subscriber error:', err);
      }
    }
  }

  /**
   * Subscribes to queue & connectivity state updates.
   * Immediately invokes `cb(status)` with the current snapshot and returns an unsubscribe fn.
   */
  subscribe(cb) {
    if (typeof cb !== 'function') {
      return () => {};
    }
    this._subscribers.add(cb);
    try {
      cb(this.getStatus());
    } catch {
      // Ignore initial subscriber throw
    }
    return () => {
      this._subscribers.delete(cb);
    };
  }

  async _enqueue(kind, sessionId, payload) {
    if (!sessionId) {
      throw new Error(`OfflineSyncQueue.${kind === 'answer' ? 'enqueueAnswer' : 'enqueueEvent'} requires a sessionId.`);
    }
    await this._ensureStorage();
    this._seq += 1;
    const now = Date.now();
    const id = `${String(now).padStart(15, '0')}-${String(this._seq).padStart(6, '0')}`;
    const item = {
      id,
      kind,
      sessionId: String(sessionId),
      endpoint: buildEndpoint(kind, sessionId),
      payload: payload && typeof payload === 'object' ? { ...payload } : payload,
      enqueuedAt: new Date(now).toISOString(),
      attempts: 0,
      lastError: null,
    };

    await this._putItem(item);
    await this._refreshCachedCounts();
    this._notify();
    return item;
  }

  /**
   * Persists an MBA answer submission into the FIFO offline queue.
   */
  async enqueueAnswer(sessionId, payload) {
    return this._enqueue('answer', sessionId, payload);
  }

  /**
   * Persists a proctoring telemetry event into the FIFO offline queue.
   */
  async enqueueEvent(sessionId, payload) {
    return this._enqueue('event', sessionId, payload);
  }

  /**
   * Returns the exact number of pending unsynced items in persistent storage.
   */
  async getPendingCount() {
    const items = await this._refreshCachedCounts();
    return items.length;
  }

  /**
   * Returns a shallow copy of all pending queued items in FIFO order.
   */
  async getPendingItems() {
    return this._refreshCachedCounts();
  }

  async _dispatchItem(item, apiClient) {
    if (apiClient && typeof apiClient.post === 'function') {
      return apiClient.post(item.endpoint, item.payload);
    }
    if (item.kind === 'answer' && apiClient && typeof apiClient.saveAnswer === 'function') {
      return apiClient.saveAnswer(item.sessionId, item.payload);
    }
    if (item.kind === 'event' && apiClient && typeof apiClient.postTelemetryEvent === 'function') {
      return apiClient.postTelemetryEvent(item.sessionId, item.payload);
    }
    if (typeof apiClient === 'function') {
      return apiClient(item.endpoint, item.payload, item);
    }
    if (typeof fetch === 'function') {
      const res = await fetch(item.endpoint, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Accept: 'application/json',
        },
        body: JSON.stringify(item.payload),
      });
      if (!res.ok) {
        const err = new Error(`HTTP ${res.status} while syncing ${item.endpoint}`);
        err.status = res.status;
        throw err;
      }
      return res.json().catch(() => null);
    }
    throw new Error('No apiClient or fetch implementation available to flush OfflineSyncQueue.');
  }

  /**
   * Drains queued items strictly FIFO to `/api/sessions/:id/answers` and
   * `/api/sessions/:id/events`. Stops gracefully on network failure so no answer
   * is ever lost or reordered, retrying automatically when connectivity returns.
   */
  async flush(apiClient = this._apiClient) {
    if (this._flushPromise) {
      return this._flushPromise;
    }

    const client = apiClient || this._apiClient;
    if (!this.isOnline()) {
      const remaining = await this.getPendingCount();
      return {
        flushed: 0,
        failed: 0,
        remaining,
        skippedOffline: true,
        error: null,
      };
    }

    this._flushPromise = (async () => {
      this._flushing = true;
      this.lastError = null;
      this._notify();

      let flushed = 0;
      let failed = 0;
      let failureMessage = null;

      try {
        const items = await this._getAllItems();
        for (let i = 0; i < items.length; i += 1) {
          if (!this.isOnline()) {
            break;
          }
          const item = items[i];
          try {
            await this._dispatchItem(item, client);
            await this._deleteItem(item.id);
            flushed += 1;
            this.totalFlushed += 1;
            this.lastFlushAt = new Date().toISOString();
          } catch (err) {
            failed += 1;
            failureMessage = err?.message || String(err);
            this.lastError = failureMessage;
            // Persist updated attempt count and halt FIFO drain so later writes cannot overtake failed ones
            await this._putItem({
              ...item,
              attempts: (item.attempts || 0) + 1,
              lastError: failureMessage,
            });
            break;
          }
        }
      } finally {
        this._flushing = false;
        this._flushPromise = null;
        await this._refreshCachedCounts();
        this._notify();
      }

      return {
        flushed,
        failed,
        remaining: this.pendingCount,
        skippedOffline: false,
        error: failureMessage,
      };
    })();

    return this._flushPromise;
  }

  /**
   * Convenience helper: sends an answer immediately if online (with FIFO queue intact),
   * or queues transparently if offline or if the network request fails.
   */
  async sendOrEnqueueAnswer(sessionId, payload, apiClient = this._apiClient) {
    const hasBacklog = (await this.getPendingCount()) > 0;
    if (!this.isOnline() || hasBacklog) {
      const item = await this.enqueueAnswer(sessionId, payload);
      if (this.isOnline() && apiClient) {
        this.flush(apiClient).catch(() => {});
      }
      return { synced: false, queued: true, item };
    }
    try {
      const response = await this._dispatchItem(
        { kind: 'answer', sessionId, endpoint: buildEndpoint('answer', sessionId), payload },
        apiClient
      );
      return { synced: true, queued: false, response };
    } catch {
      const item = await this.enqueueAnswer(sessionId, payload);
      return { synced: false, queued: true, item };
    }
  }

  /**
   * Convenience helper: sends a telemetry event immediately if online, or queues on drop.
   */
  async sendOrEnqueueEvent(sessionId, payload, apiClient = this._apiClient) {
    const hasBacklog = (await this.getPendingCount()) > 0;
    if (!this.isOnline() || hasBacklog) {
      const item = await this.enqueueEvent(sessionId, payload);
      if (this.isOnline() && apiClient) {
        this.flush(apiClient).catch(() => {});
      }
      return { synced: false, queued: true, item };
    }
    try {
      const response = await this._dispatchItem(
        { kind: 'event', sessionId, endpoint: buildEndpoint('event', sessionId), payload },
        apiClient
      );
      return { synced: true, queued: false, response };
    } catch {
      const item = await this.enqueueEvent(sessionId, payload);
      return { synced: false, queued: true, item };
    }
  }

  /**
   * Starts automatic queue synchronization: attaches `window` `'online'`/`'offline'`
   * listeners and runs a periodic background flush timer.
   */
  startAutoSync(apiClient, { intervalMs = this.autoFlushIntervalMs } = {}) {
    this.stopAutoSync();
    this._apiClient = apiClient || this._apiClient;
    this._autoSyncRunning = true;

    if (typeof window !== 'undefined' && typeof window.addEventListener === 'function') {
      this._boundOnlineHandler = () => {
        this._notify();
        if (this.isOnline()) {
          this.flush(this._apiClient).catch(() => {});
        }
      };
      this._boundOfflineHandler = () => {
        this._notify();
      };
      window.addEventListener('online', this._boundOnlineHandler);
      window.addEventListener('offline', this._boundOfflineHandler);
    }

    const period = Math.max(500, Number(intervalMs) || this.autoFlushIntervalMs);
    this._syncTimer = setInterval(() => {
      if (!this._autoSyncRunning) return;
      if (this.isOnline() && this.pendingCount > 0 && !this._flushing) {
        this.flush(this._apiClient).catch(() => {});
      }
    }, period);

    // Hydrate cached counts and immediately flush any pre-existing items left from a page reload
    this.getPendingCount()
      .then((count) => {
        this._notify();
        if (count > 0 && this.isOnline() && this._apiClient) {
          this.flush(this._apiClient).catch(() => {});
        }
      })
      .catch(() => {});

    return this.getStatus();
  }

  stopAutoSync() {
    this._autoSyncRunning = false;
    if (this._syncTimer) {
      clearInterval(this._syncTimer);
      this._syncTimer = null;
    }
    if (typeof window !== 'undefined' && typeof window.removeEventListener === 'function') {
      if (this._boundOnlineHandler) {
        window.removeEventListener('online', this._boundOnlineHandler);
        this._boundOnlineHandler = null;
      }
      if (this._boundOfflineHandler) {
        window.removeEventListener('offline', this._boundOfflineHandler);
        this._boundOfflineHandler = null;
      }
    }
  }

  /**
   * Simulates a temporary Wi-Fi / internet outage for `durationMs` (IT evaluation &
   * ExamSoft-parity failover demo). Queued answers remain safely persisted locally and
   * automatically drain FIFO once the simulated drop ends.
   */
  simulateOfflineDrop(durationMs = 8000) {
    const safeDuration = Math.max(50, Number(durationMs) || 8000);
    if (this._simOfflineTimer) {
      clearTimeout(this._simOfflineTimer);
      this._simOfflineTimer = null;
    }

    this._simulatedOffline = true;
    this._simulatedOfflineUntil = Date.now() + safeDuration;
    this._notify();

    const restoreNow = () => {
      if (this._simOfflineTimer) {
        clearTimeout(this._simOfflineTimer);
        this._simOfflineTimer = null;
      }
      if (!this._simulatedOffline) return Promise.resolve(this.getStatus());
      this._simulatedOffline = false;
      this._simulatedOfflineUntil = 0;
      this._notify();
      if (this.isOnline() && this._apiClient) {
        return this.flush(this._apiClient);
      }
      return Promise.resolve(this.getStatus());
    };

    this._simOfflineTimer = setTimeout(() => {
      restoreNow().catch(() => {});
    }, safeDuration);

    return {
      active: true,
      durationMs: safeDuration,
      restoreAt: new Date(this._simulatedOfflineUntil).toISOString(),
      restoreNow,
    };
  }

  async clear() {
    await this._clearStorage();
    await this._refreshCachedCounts();
    this._notify();
  }

  dispose() {
    this.stopAutoSync();
    if (this._simOfflineTimer) {
      clearTimeout(this._simOfflineTimer);
      this._simOfflineTimer = null;
    }
    this._simulatedOffline = false;
    this._simulatedOfflineUntil = 0;
    this._subscribers.clear();
    if (this._db) {
      try {
        this._db.close();
      } catch {
        // Ignore
      }
      this._db = null;
    }
    this._storageBackend = 'uninitialized';
  }
}

export const offlineSyncQueue = new OfflineSyncQueue();
export default OfflineSyncQueue;
