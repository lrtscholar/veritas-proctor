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
 *   - AES-256-GCM + PBKDF2-SHA256 (100k iterations) encrypted offline exam recovery bundle
 *     export, SHA-256 integrity verification, decryption, and `.veritas.json` file download
 */

const DEFAULT_DB_NAME = 'veritas_proctor_offline_v1';
const DB_VERSION = 1;
const STORE_NAME = 'sync_queue';
const LOCAL_STORAGE_KEY = 'veritas_proctor_offline_v1_queue';

export const RECOVERY_BUNDLE_FORMAT = 'veritas-recovery-v1';
export const RECOVERY_KDF_ITERATIONS = 100000;
const RECOVERY_SALT_BYTES = 16;
const RECOVERY_IV_BYTES = 12;
const RECOVERY_GCM_TAG_MIN_BYTES = 16;

function getWebCrypto() {
  const c = globalThis?.crypto;
  if (!c || !c.subtle || typeof c.getRandomValues !== 'function') {
    throw new Error(
      'Web Crypto API (crypto.subtle) is unavailable in this runtime. HTTPS or Node 22+ is required.'
    );
  }
  return c;
}

function utf8Encode(str) {
  return new TextEncoder().encode(String(str));
}

function utf8Decode(bytes) {
  return new TextDecoder('utf-8', { fatal: true }).decode(bytes);
}

function toUint8Array(input, label = 'bytes') {
  if (input instanceof Uint8Array) {
    return new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
  }
  if (input instanceof ArrayBuffer) {
    return new Uint8Array(input);
  }
  if (ArrayBuffer.isView(input)) {
    return new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
  }
  throw new Error(`Invalid ${label}: expected Uint8Array or ArrayBuffer.`);
}

function bytesToBase64(bytes) {
  const u8 = toUint8Array(bytes);
  if (typeof btoa === 'function') {
    let binary = '';
    const chunkSize = 0x8000;
    for (let i = 0; i < u8.length; i += chunkSize) {
      const slice = u8.subarray(i, i + chunkSize);
      binary += String.fromCharCode.apply(null, slice);
    }
    return btoa(binary);
  }
  if (typeof Buffer !== 'undefined') {
    return Buffer.from(u8.buffer, u8.byteOffset, u8.byteLength).toString('base64');
  }
  throw new Error('Base64 encoding is unavailable in this runtime.');
}

function base64ToBytes(b64, label = 'base64 field') {
  if (typeof b64 !== 'string' || !b64.trim()) {
    throw new Error(`Invalid or empty ${label}.`);
  }
  const normalized = b64.trim();
  if (!/^[A-Za-z0-9+/]+={0,2}$/.test(normalized) || normalized.length % 4 !== 0) {
    throw new Error(`Malformed base64 encoding in ${label}.`);
  }
  if (typeof atob === 'function') {
    const binary = atob(normalized);
    const out = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i += 1) {
      out[i] = binary.charCodeAt(i);
    }
    return out;
  }
  if (typeof Buffer !== 'undefined') {
    const buf = Buffer.from(normalized, 'base64');
    return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
  }
  throw new Error('Base64 decoding is unavailable in this runtime.');
}

function bytesToHex(bytes) {
  const u8 = toUint8Array(bytes);
  let hex = '';
  for (let i = 0; i < u8.length; i += 1) {
    hex += u8[i].toString(16).padStart(2, '0');
  }
  return hex;
}

function timingSafeEqualString(a, b) {
  if (typeof a !== 'string' || typeof b !== 'string' || a.length !== b.length) {
    return false;
  }
  let diff = 0;
  for (let i = 0; i < a.length; i += 1) {
    diff |= a.charCodeAt(i) ^ b.charCodeAt(i);
  }
  return diff === 0;
}

function normalizeRequiredCredential(value, fieldName) {
  if (value === undefined || value === null) {
    throw new Error(`Recovery bundle requires a non-empty ${fieldName}.`);
  }
  const str = String(value).trim();
  if (!str) {
    throw new Error(`Recovery bundle requires a non-empty ${fieldName}.`);
  }
  return str;
}

function sanitizeFilenamePart(value) {
  const cleaned = String(value ?? 'session')
    .trim()
    .replace(/[^a-zA-Z0-9._-]+/g, '_')
    .replace(/^_+|_+$/g, '');
  return cleaned || 'session';
}

/**
 * Derives an AES-256-GCM CryptoKey from `(sessionId, studentCode, saltBytes)` using
 * PBKDF2-SHA256 with 100,000 iterations via standard Web Crypto API (`crypto.subtle`).
 */
export async function deriveRecoveryKey(sessionId, studentCode, saltBytes) {
  const cryptoApi = getWebCrypto();
  const safeSessionId = normalizeRequiredCredential(sessionId, 'sessionId');
  const safeStudentCode = normalizeRequiredCredential(studentCode, 'studentCode');
  const salt =
    typeof saltBytes === 'string'
      ? base64ToBytes(saltBytes, 'saltBytes')
      : toUint8Array(saltBytes, 'saltBytes');

  if (salt.byteLength < 8) {
    throw new Error('deriveRecoveryKey requires at least 8 bytes of salt.');
  }

  const passphraseMaterial = utf8Encode(
    `${RECOVERY_BUNDLE_FORMAT}::${safeSessionId}::${safeStudentCode}`
  );
  const baseKey = await cryptoApi.subtle.importKey(
    'raw',
    passphraseMaterial,
    { name: 'PBKDF2' },
    false,
    ['deriveKey']
  );

  return cryptoApi.subtle.deriveKey(
    {
      name: 'PBKDF2',
      salt,
      iterations: RECOVERY_KDF_ITERATIONS,
      hash: 'SHA-256',
    },
    baseKey,
    { name: 'AES-GCM', length: 256 },
    false,
    ['encrypt', 'decrypt']
  );
}

/**
 * Encrypts a complete exam recovery snapshot (answers, question timings, behavioral telemetry,
 * and pending offline events) with AES-256-GCM + PBKDF2-SHA256 + SHA-256 integrity digest.
 * Solves Wi-Fi drops at exam submission so zero student work is ever lost.
 */
export async function createEncryptedRecoveryBundle({
  sessionId,
  examId = null,
  studentCode,
  answers = {},
  questionTimings = {},
  behavioralSnapshot = null,
  pendingEvents = [],
} = {}) {
  const cryptoApi = getWebCrypto();
  const safeSessionId = normalizeRequiredCredential(sessionId, 'sessionId');
  const safeStudentCode = normalizeRequiredCredential(studentCode, 'studentCode');
  const safeExamId = examId !== undefined && examId !== null ? String(examId) : null;
  const createdAt = new Date().toISOString();

  const plaintextPayload = {
    format: RECOVERY_BUNDLE_FORMAT,
    sessionId: safeSessionId,
    examId: safeExamId,
    studentCode: safeStudentCode,
    createdAt,
    answers: answers ?? {},
    questionTimings: questionTimings ?? {},
    behavioralSnapshot: behavioralSnapshot ?? null,
    pendingEvents: Array.isArray(pendingEvents) ? pendingEvents : [],
  };

  const plaintextBytes = utf8Encode(JSON.stringify(plaintextPayload));
  const digestBuf = await cryptoApi.subtle.digest('SHA-256', plaintextBytes);
  const payloadSha256 = bytesToHex(new Uint8Array(digestBuf));

  const saltBytes = new Uint8Array(RECOVERY_SALT_BYTES);
  const ivBytes = new Uint8Array(RECOVERY_IV_BYTES);
  cryptoApi.getRandomValues(saltBytes);
  cryptoApi.getRandomValues(ivBytes);

  const key = await deriveRecoveryKey(safeSessionId, safeStudentCode, saltBytes);
  const cipherBuf = await cryptoApi.subtle.encrypt(
    { name: 'AES-GCM', iv: ivBytes },
    key,
    plaintextBytes
  );

  return {
    format: RECOVERY_BUNDLE_FORMAT,
    alg: 'AES-256-GCM',
    kdf: 'PBKDF2-SHA256',
    sessionId: safeSessionId,
    examId: safeExamId,
    studentCode: safeStudentCode,
    createdAt,
    saltBase64: bytesToBase64(saltBytes),
    ivBase64: bytesToBase64(ivBytes),
    ciphertextBase64: bytesToBase64(new Uint8Array(cipherBuf)),
    payloadSha256,
  };
}

/**
 * Verifies metadata, decrypts AES-256-GCM ciphertext using `(sessionId, studentCode)`,
 * validates the SHA-256 plaintext integrity digest, and returns the exact recovered payload.
 * Throws cleanly on wrong credentials, malformed envelopes, or any ciphertext/metadata tampering.
 */
export async function decryptRecoveryBundle(bundleInput, { sessionId, studentCode } = {}) {
  const cryptoApi = getWebCrypto();
  const safeSessionId = normalizeRequiredCredential(sessionId, 'sessionId');
  const safeStudentCode = normalizeRequiredCredential(studentCode, 'studentCode');

  let bundle = bundleInput;
  if (typeof bundle === 'string') {
    try {
      bundle = JSON.parse(bundle);
    } catch {
      throw new Error('Invalid recovery bundle JSON.');
    }
  }
  if (!bundle || typeof bundle !== 'object') {
    throw new Error('Recovery bundle must be a valid JSON object.');
  }
  if (bundle.format !== RECOVERY_BUNDLE_FORMAT) {
    throw new Error(`Unsupported recovery bundle format: ${String(bundle.format || 'missing')}.`);
  }
  if (bundle.alg !== 'AES-256-GCM') {
    throw new Error(`Unsupported recovery bundle cipher: ${String(bundle.alg || 'missing')}.`);
  }
  if (bundle.kdf !== 'PBKDF2-SHA256') {
    throw new Error(`Unsupported recovery bundle KDF: ${String(bundle.kdf || 'missing')}.`);
  }
  if (typeof bundle.payloadSha256 !== 'string' || !/^[a-f0-9]{64}$/i.test(bundle.payloadSha256)) {
    throw new Error('Recovery bundle is missing a valid SHA-256 integrity digest.');
  }
  if (bundle.sessionId && String(bundle.sessionId).trim() !== safeSessionId) {
    throw new Error('Recovery bundle sessionId does not match the provided sessionId.');
  }
  if (bundle.studentCode && String(bundle.studentCode).trim() !== safeStudentCode) {
    throw new Error('Recovery bundle studentCode does not match the provided studentCode.');
  }

  const saltBytes = base64ToBytes(bundle.saltBase64, 'saltBase64');
  const ivBytes = base64ToBytes(bundle.ivBase64, 'ivBase64');
  const ciphertextBytes = base64ToBytes(bundle.ciphertextBase64, 'ciphertextBase64');

  if (ivBytes.byteLength !== RECOVERY_IV_BYTES) {
    throw new Error(
      `Invalid recovery bundle IV length: expected ${RECOVERY_IV_BYTES} bytes, got ${ivBytes.byteLength}.`
    );
  }
  if (ciphertextBytes.byteLength < RECOVERY_GCM_TAG_MIN_BYTES) {
    throw new Error('Invalid recovery bundle ciphertext: truncated authentication tag.');
  }

  const key = await deriveRecoveryKey(safeSessionId, safeStudentCode, saltBytes);
  let plaintextBuf;
  try {
    plaintextBuf = await cryptoApi.subtle.decrypt(
      { name: 'AES-GCM', iv: ivBytes },
      key,
      ciphertextBytes
    );
  } catch {
    throw new Error(
      'Failed to decrypt recovery bundle: wrong session/student credentials or tampered ciphertext.'
    );
  }

  const plaintextBytes = new Uint8Array(plaintextBuf);
  const digestBuf = await cryptoApi.subtle.digest('SHA-256', plaintextBytes);
  const computedSha256 = bytesToHex(new Uint8Array(digestBuf));

  if (!timingSafeEqualString(computedSha256, bundle.payloadSha256.toLowerCase())) {
    throw new Error('Recovery bundle SHA-256 integrity check failed.');
  }

  let parsed;
  try {
    parsed = JSON.parse(utf8Decode(plaintextBytes));
  } catch {
    throw new Error('Decrypted recovery bundle payload is not valid UTF-8 JSON.');
  }

  if (
    !parsed ||
    typeof parsed !== 'object' ||
    parsed.sessionId !== safeSessionId ||
    parsed.studentCode !== safeStudentCode
  ) {
    throw new Error('Decrypted recovery payload identity mismatch.');
  }
  if (bundle.examId !== undefined && bundle.examId !== parsed.examId) {
    throw new Error('Recovery bundle metadata integrity mismatch (examId).');
  }
  if (bundle.createdAt && parsed.createdAt && bundle.createdAt !== parsed.createdAt) {
    throw new Error('Recovery bundle metadata integrity mismatch (createdAt).');
  }

  return {
    sessionId: parsed.sessionId,
    examId: parsed.examId ?? null,
    studentCode: parsed.studentCode,
    createdAt: parsed.createdAt,
    answers: parsed.answers ?? {},
    questionTimings: parsed.questionTimings ?? {},
    behavioralSnapshot: parsed.behavioralSnapshot ?? null,
    pendingEvents: Array.isArray(parsed.pendingEvents) ? parsed.pendingEvents : [],
    payloadSha256: computedSha256,
    verified: true,
  };
}

/**
 * Triggers a browser file download named `veritas-recovery-<sessionId>.veritas.json`.
 * Safe to call in headless/Node environments (returns file metadata + serialized JSON).
 */
export function downloadRecoveryBundleFile(bundle) {
  if (!bundle || typeof bundle !== 'object') {
    throw new Error('downloadRecoveryBundleFile requires a recovery bundle object.');
  }
  const safeSession = sanitizeFilenamePart(bundle.sessionId);
  const filename = `veritas-recovery-${safeSession}.veritas.json`;
  const serialized = JSON.stringify(bundle, null, 2);

  if (
    typeof document !== 'undefined' &&
    typeof document.createElement === 'function' &&
    typeof Blob !== 'undefined' &&
    typeof URL !== 'undefined' &&
    typeof URL.createObjectURL === 'function'
  ) {
    const blob = new Blob([serialized], { type: 'application/json;charset=utf-8' });
    const objectUrl = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = objectUrl;
    link.download = filename;
    link.rel = 'noopener';
    if (link.style) {
      link.style.display = 'none';
    }
    const parent = document.body || document.documentElement;
    if (parent && typeof parent.appendChild === 'function') {
      parent.appendChild(link);
    }
    try {
      link.click();
    } finally {
      if (link.parentNode && typeof link.parentNode.removeChild === 'function') {
        link.parentNode.removeChild(link);
      }
      if (typeof URL.revokeObjectURL === 'function') {
        setTimeout(() => {
          try {
            URL.revokeObjectURL(objectUrl);
          } catch {
            // Ignore revoke cleanup failure
          }
        }, 1000);
      }
    }
    return { downloaded: true, filename, sizeBytes: serialized.length };
  }

  return { downloaded: false, filename, sizeBytes: serialized.length, content: serialized };
}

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

  /* ==========================================================================
   * AES-256-GCM ENCRYPTED OFFLINE EXAM RECOVERY BUNDLE API
   * ========================================================================== */

  async deriveRecoveryKey(sessionId, studentCode, saltBytes) {
    return deriveRecoveryKey(sessionId, studentCode, saltBytes);
  }

  /**
   * Builds an AES-256-GCM encrypted recovery bundle for offline exam submission fallback.
   * When `pendingEvents` is omitted, automatically attaches any unsynced telemetry events
   * currently persisted in this `OfflineSyncQueue` for `sessionId`.
   */
  async createEncryptedRecoveryBundle(params = {}) {
    const {
      sessionId,
      examId = null,
      studentCode,
      answers = {},
      questionTimings = {},
      behavioralSnapshot = null,
      pendingEvents,
    } = params || {};

    let resolvedPendingEvents = pendingEvents;
    if (resolvedPendingEvents === undefined && sessionId) {
      const queued = await this.getPendingItems();
      const targetId = String(sessionId).trim();
      resolvedPendingEvents = queued
        .filter((item) => item.kind === 'event' && String(item.sessionId).trim() === targetId)
        .map((item) => ({
          id: item.id,
          enqueuedAt: item.enqueuedAt,
          payload: item.payload,
        }));
    }

    return createEncryptedRecoveryBundle({
      sessionId,
      examId,
      studentCode,
      answers,
      questionTimings,
      behavioralSnapshot,
      pendingEvents: resolvedPendingEvents ?? [],
    });
  }

  async decryptRecoveryBundle(bundle, credentials) {
    return decryptRecoveryBundle(bundle, credentials);
  }

  downloadRecoveryBundleFile(bundle) {
    return downloadRecoveryBundleFile(bundle);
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
