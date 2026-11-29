/**
 * VeritasProctor — REST API & Auto-Reconnecting WebSocket Client
 * ==============================================================
 * Implements the REST API contract (Section 5) and WebSocket protocol (Section 6)
 * defined in docs/ARCHITECTURE.md.
 */

const TOKEN_STORAGE_KEY = 'veritas_auth_token';
const FINGERPRINT_STORAGE_KEY = 'veritas_client_fingerprint';
const SESSION_LEASE_STORAGE_PREFIX = 'veritas_session_lease_';

let _memoryFingerprint = null;
const _memorySessionLeases = new Map();

export class ApiError extends Error {
  constructor(message, status = 0, data = null) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.data = data;
  }
}

function generateRandomId(prefix = 'vp-tab') {
  try {
    if (typeof globalThis !== 'undefined' && typeof globalThis.crypto?.randomUUID === 'function') {
      return `${prefix}-${globalThis.crypto.randomUUID()}`;
    }
    if (typeof globalThis !== 'undefined' && typeof globalThis.crypto?.getRandomValues === 'function') {
      const bytes = new Uint8Array(16);
      globalThis.crypto.getRandomValues(bytes);
      const hex = Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('');
      return `${prefix}-${hex}`;
    }
  } catch {
    // Fall back to Math.random below
  }
  const rand = `${Math.random().toString(36).slice(2)}${Math.random().toString(36).slice(2)}`;
  return `${prefix}-${Date.now().toString(36)}-${rand.slice(0, 16)}`;
}

/**
 * Returns a stable per-browser-tab random fingerprint persisted strictly in
 * `sessionStorage` (NOT `localStorage`) so each distinct browser tab/window
 * produces its own identity for single-session concurrency conflict detection.
 */
export function getClientFingerprint() {
  try {
    if (typeof window !== 'undefined' && window.sessionStorage) {
      let existing = window.sessionStorage.getItem(FINGERPRINT_STORAGE_KEY);
      if (!existing) {
        existing = generateRandomId('vp-fp');
        window.sessionStorage.setItem(FINGERPRINT_STORAGE_KEY, existing);
      }
      _memoryFingerprint = existing;
      return existing;
    }
  } catch {
    // Private mode / restricted storage fallback below
  }

  if (!_memoryFingerprint) {
    _memoryFingerprint = generateRandomId('vp-fp');
  }
  return _memoryFingerprint;
}

export function setSessionLease(sessionId, leaseToken) {
  if (!sessionId) return;
  const key = String(sessionId);
  if (!leaseToken) {
    clearSessionLease(key);
    return;
  }
  const tokenStr = String(leaseToken);
  _memorySessionLeases.set(key, tokenStr);
  try {
    if (typeof window !== 'undefined' && window.sessionStorage) {
      window.sessionStorage.setItem(`${SESSION_LEASE_STORAGE_PREFIX}${key}`, tokenStr);
    }
  } catch {
    // Ignore storage quota / private mode restrictions
  }
}

export function getSessionLease(sessionId) {
  if (!sessionId) return null;
  const key = String(sessionId);
  try {
    if (typeof window !== 'undefined' && window.sessionStorage) {
      const stored = window.sessionStorage.getItem(`${SESSION_LEASE_STORAGE_PREFIX}${key}`);
      if (stored) {
        _memorySessionLeases.set(key, stored);
        return stored;
      }
    }
  } catch {
    // Fall back to in-memory lease map
  }
  return _memorySessionLeases.get(key) || null;
}

export function clearSessionLease(sessionId) {
  if (!sessionId) return;
  const key = String(sessionId);
  _memorySessionLeases.delete(key);
  try {
    if (typeof window !== 'undefined' && window.sessionStorage) {
      window.sessionStorage.removeItem(`${SESSION_LEASE_STORAGE_PREFIX}${key}`);
    }
  } catch {
    // Ignore
  }
}

export function getAuthToken() {
  try {
    if (typeof window === 'undefined') return null;
    return window.sessionStorage?.getItem(TOKEN_STORAGE_KEY)
      || window.localStorage?.getItem(TOKEN_STORAGE_KEY)
      || null;
  } catch {
    return null;
  }
}

export function setAuthToken(token, { persist = false } = {}) {
  try {
    if (typeof window === 'undefined') return;
    if (!token) {
      clearAuthToken();
      return;
    }
    window.sessionStorage?.setItem(TOKEN_STORAGE_KEY, token);
    if (persist) {
      window.localStorage?.setItem(TOKEN_STORAGE_KEY, token);
    }
  } catch {
    // Ignore storage quota / private mode restrictions
  }
}

export function clearAuthToken() {
  try {
    if (typeof window === 'undefined') return;
    window.sessionStorage?.removeItem(TOKEN_STORAGE_KEY);
    window.localStorage?.removeItem(TOKEN_STORAGE_KEY);
  } catch {
    // Ignore
  }
}

function normalizePath(path) {
  if (!path) return '/api';
  if (/^https?:\/\//i.test(path)) return path;
  return path.startsWith('/') ? path : `/${path}`;
}

function hasHeaderCaseInsensitive(headers, targetName) {
  const lower = targetName.toLowerCase();
  return Object.keys(headers).some((k) => k.toLowerCase() === lower);
}

function extractSessionIdFromUrl(url) {
  if (!url) return null;
  let pathname = url;
  if (/^https?:\/\//i.test(url)) {
    try {
      pathname = new URL(url).pathname;
    } catch {
      return null;
    }
  } else {
    pathname = url.split('?')[0].split('#')[0];
  }

  const match = pathname.match(/^\/api\/(?:ai-proctor\/)?sessions\/([^/]+)(?:\/.*)?$/);
  if (!match || !match[1]) return null;
  const segment = match[1];
  if (segment === 'by-code') return null;
  try {
    return decodeURIComponent(segment);
  } catch {
    return segment;
  }
}

async function request(method, path, body = undefined, options = {}) {
  const url = normalizePath(path);
  const headers = {
    Accept: 'application/json',
    ...(options.headers || {}),
  };

  const token = options.token ?? getAuthToken();
  if (token && !hasHeaderCaseInsensitive(headers, 'Authorization')) {
    headers.Authorization = `Bearer ${token}`;
  }

  const matchedSessionId = options.sessionId || extractSessionIdFromUrl(url);
  if (matchedSessionId) {
    if (!hasHeaderCaseInsensitive(headers, 'X-Client-Fingerprint')) {
      const fingerprint = options.clientFingerprint || getClientFingerprint();
      if (fingerprint) {
        headers['X-Client-Fingerprint'] = fingerprint;
      }
    }
    if (!hasHeaderCaseInsensitive(headers, 'X-Veritas-Lease')) {
      const lease = options.leaseToken ?? getSessionLease(matchedSessionId);
      if (lease) {
        headers['X-Veritas-Lease'] = lease;
      }
    }
  }

  const init = {
    method,
    headers,
    signal: options.signal,
  };

  if (body !== undefined && method !== 'GET' && method !== 'HEAD') {
    if (body instanceof FormData || typeof body === 'string') {
      init.body = body;
    } else {
      headers['Content-Type'] = headers['Content-Type'] || 'application/json';
      init.body = JSON.stringify(body);
    }
  }

  let response;
  try {
    response = await fetch(url, init);
  } catch (networkErr) {
    throw new ApiError(
      networkErr?.message || 'Network error while contacting VeritasProctor server.',
      0,
      null
    );
  }

  const contentType = response.headers.get('content-type') || '';
  let data = null;
  if (response.status !== 204) {
    if (contentType.includes('application/json')) {
      try {
        data = await response.json();
      } catch {
        data = null;
      }
    } else {
      data = await response.text();
    }
  }

  if (!response.ok) {
    const message =
      (data && typeof data === 'object' && (data.error || data.message)) ||
      (typeof data === 'string' && data.trim()) ||
      `Request failed (${response.status} ${response.statusText})`;
    throw new ApiError(message, response.status, data);
  }

  return data;
}

export const api = {
  request,
  get: (path, options) => request('GET', path, undefined, options),
  post: (path, body, options) => request('POST', path, body, options),
  put: (path, body, options) => request('PUT', path, body, options),
  patch: (path, body, options) => request('PATCH', path, body, options),
  delete: (path, options) => request('DELETE', path, undefined, options),

  // Convenience endpoints matching ARCHITECTURE.md Section 5
  health: () => request('GET', '/api/health'),
  getDemoUsers: () => request('GET', '/api/auth/demo-users'),
  login: (payload) => request('POST', '/api/auth/login', payload),

  getExams: (role = null) =>
    request('GET', role ? `/api/exams?role=${encodeURIComponent(role)}` : '/api/exams'),
  getExam: (examId, role = 'student') =>
    request('GET', `/api/exams/${encodeURIComponent(examId)}?role=${encodeURIComponent(role)}`),
  createExam: (payload) => request('POST', '/api/exams', payload),
  updateExam: (examId, payload) => request('PUT', `/api/exams/${encodeURIComponent(examId)}`, payload),
  getExamSebConfigUrl: (examId) => `/api/exams/${encodeURIComponent(examId)}/seb-config`,
  getExamPsychometrics: (examId) => request('GET', `/api/exams/${encodeURIComponent(examId)}/psychometrics`),

  createSession: (payload) => request('POST', '/api/sessions', payload),
  getSessions: (params = {}) => {
    const qs = new URLSearchParams();
    if (params.status) qs.set('status', params.status);
    if (params.examId) qs.set('examId', params.examId);
    const suffix = qs.toString() ? `?${qs.toString()}` : '';
    return request('GET', `/api/sessions${suffix}`);
  },
  getSession: (sessionId, role = null) =>
    request(
      'GET',
      role
        ? `/api/sessions/${encodeURIComponent(sessionId)}?role=${encodeURIComponent(role)}`
        : `/api/sessions/${encodeURIComponent(sessionId)}`
    ),
  getSessionByCode: (pairingCode) =>
    request('GET', `/api/sessions/by-code/${encodeURIComponent(pairingCode)}`),
  saveOnboarding: (sessionId, payload) =>
    request('POST', `/api/sessions/${encodeURIComponent(sessionId)}/onboarding`, payload),
  startSession: (sessionId, payload = {}) =>
    request('POST', `/api/sessions/${encodeURIComponent(sessionId)}/start`, payload),
  postTelemetryEvent: (sessionId, payload) =>
    request('POST', `/api/sessions/${encodeURIComponent(sessionId)}/events`, payload),
  saveAnswer: (sessionId, payload) =>
    request('POST', `/api/sessions/${encodeURIComponent(sessionId)}/answers`, payload),
  submitSession: (sessionId, payload = {}) =>
    request('POST', `/api/sessions/${encodeURIComponent(sessionId)}/submit`, payload),

  proctorAction: (sessionId, payload) =>
    request('POST', `/api/sessions/${encodeURIComponent(sessionId)}/proctor-action`, payload),
  adjudicateSession: (sessionId) =>
    request('POST', `/api/sessions/${encodeURIComponent(sessionId)}/adjudicate`, {}),
  updateSessionDisposition: (sessionId, payload) =>
    request('PATCH', `/api/sessions/${encodeURIComponent(sessionId)}/disposition`, payload),
  updateEventDisposition: (eventId, payload) =>
    request('PATCH', `/api/events/${encodeURIComponent(eventId)}/disposition`, payload),
  getSessionReport: (sessionId) =>
    request('GET', `/api/sessions/${encodeURIComponent(sessionId)}/report`),
  decodeWatermark: (text) => request('POST', '/api/forensics/decode', { text }),

  getLtiConfig: () => request('GET', '/api/lti/config'),
  ltiLaunchPreview: (payload) => request('POST', '/api/lti/launch-preview', payload),

  // v9.0 Live Multimodal AI Proctor, Voice/Realtime & Admin LLM Config endpoints
  getAiProctorCapabilities: () => request('GET', '/api/ai-proctor/capabilities'),
  analyzeLiveScene: (sessionId, payload) =>
    request('POST', `/api/ai-proctor/sessions/${encodeURIComponent(sessionId)}/analyze-scene`, payload),
  sendAiVoiceTurn: (sessionId, payload) =>
    request('POST', `/api/ai-proctor/sessions/${encodeURIComponent(sessionId)}/voice-turn`, payload),
  requestRealtimeVoiceSession: (sessionId, payload = {}) =>
    request('POST', `/api/ai-proctor/sessions/${encodeURIComponent(sessionId)}/realtime-session`, payload),
  logSpokenCoaching: (sessionId, payload) =>
    request('POST', `/api/ai-proctor/sessions/${encodeURIComponent(sessionId)}/spoken-coaching`, payload),
  getAiProctorLogs: (sessionId, params = {}) => {
    const qs = new URLSearchParams();
    if (params && typeof params === 'object') {
      for (const [key, value] of Object.entries(params)) {
        if (value !== undefined && value !== null && value !== '') {
          qs.set(key, String(value));
        }
      }
    }
    const suffix = qs.toString() ? `?${qs.toString()}` : '';
    return request('GET', `/api/ai-proctor/sessions/${encodeURIComponent(sessionId)}/logs${suffix}`);
  },
  proctorSpeak: (sessionId, payload) =>
    request('POST', `/api/ai-proctor/sessions/${encodeURIComponent(sessionId)}/proctor-speak`, payload),

  getLlmConfig: () => request('GET', '/api/admin/llm-config'),
  updateLlmConfig: (payload) => request('PUT', '/api/admin/llm-config', payload),
  testLlmConfig: (payload = {}) => request('POST', '/api/admin/llm-config/test', payload),
};

/**
 * Auto-reconnecting WebSocket client speaking the VeritasProctor protocol:
 *   ws://host/ws?role=student|companion|proctor&sessionId=<id>&code=<pairingCode>
 *   JSON messages: { type, sessionId, payload, timestamp }
 */
export class VeritasSocket {
  constructor({
    role = 'student',
    sessionId = '',
    code = '',
    wsUrl = null,
    reconnect = true,
    initialReconnectMs = 1000,
    maxReconnectMs = 10000,
    maxQueueSize = 25,
  } = {}) {
    this.role = role;
    this.sessionId = sessionId;
    this.code = code;
    this.wsUrl = wsUrl;
    this.reconnectEnabled = reconnect;
    this.initialReconnectMs = initialReconnectMs;
    this.maxReconnectMs = maxReconnectMs;
    this.maxQueueSize = maxQueueSize;

    this.ws = null;
    this.status = 'disconnected'; // 'connecting' | 'connected' | 'reconnecting' | 'disconnected'
    this.reconnectAttempts = 0;
    this.reconnectTimer = null;
    this.closedManually = false;
    this.listeners = new Map();
    this.outboundQueue = [];
  }

  buildUrl() {
    if (this.wsUrl) return this.wsUrl;
    if (typeof window === 'undefined') {
      throw new Error('VeritasSocket requires wsUrl outside of a browser environment.');
    }
    const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const params = new URLSearchParams();
    if (this.role) params.set('role', this.role);
    if (this.sessionId) params.set('sessionId', this.sessionId);
    if (this.code) params.set('code', this.code);
    return `${proto}//${window.location.host}/ws?${params.toString()}`;
  }

  connect() {
    if (this.ws && (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === WebSocket.CONNECTING)) {
      return this;
    }
    this.closedManually = false;
    this._clearReconnectTimer();
    this._setStatus(this.reconnectAttempts > 0 ? 'reconnecting' : 'connecting');

    let url;
    try {
      url = this.buildUrl();
      this.ws = new WebSocket(url);
    } catch (err) {
      this._emit('error', { error: err });
      this._scheduleReconnect();
      return this;
    }

    this.ws.onopen = () => {
      this.reconnectAttempts = 0;
      this._setStatus('connected');
      this._emit('open', { role: this.role, sessionId: this.sessionId });
      this._flushQueue();
    };

    this.ws.onmessage = (event) => {
      let msg;
      try {
        msg = JSON.parse(event.data);
      } catch {
        return;
      }
      if (!msg || typeof msg !== 'object') return;
      if (msg.sessionId && !this.sessionId) {
        this.sessionId = msg.sessionId;
      }
      this._emit(msg.type, msg.payload, msg);
      this._emit('*', msg, msg);
    };

    this.ws.onerror = (event) => {
      this._emit('error', { event });
    };

    this.ws.onclose = (event) => {
      this.ws = null;
      this._emit('close', { code: event.code, reason: event.reason });
      if (!this.closedManually && this.reconnectEnabled) {
        this._setStatus('reconnecting');
        this._scheduleReconnect();
      } else {
        this._setStatus('disconnected');
      }
    };

    return this;
  }

  send(type, payload = {}, { queueIfDisconnected = true, sessionId = null } = {}) {
    const envelope = {
      type,
      sessionId: sessionId || this.sessionId || null,
      payload,
      timestamp: new Date().toISOString(),
    };

    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      try {
        this.ws.send(JSON.stringify(envelope));
        return true;
      } catch {
        // Fall through to queue
      }
    }

    // Never buffer high-frequency raw frames while offline; keep control/alert messages
    const isTransientFrame = type === 'primary_frame' || type === 'companion_telemetry';
    if (queueIfDisconnected && !isTransientFrame) {
      if (this.outboundQueue.length >= this.maxQueueSize) {
        this.outboundQueue.shift();
      }
      this.outboundQueue.push(envelope);
    }
    return false;
  }

  on(type, handler) {
    if (!this.listeners.has(type)) {
      this.listeners.set(type, new Set());
    }
    this.listeners.get(type).add(handler);
    return () => this.off(type, handler);
  }

  off(type, handler) {
    const set = this.listeners.get(type);
    if (set) {
      set.delete(handler);
      if (set.size === 0) this.listeners.delete(type);
    }
  }

  getState() {
    return {
      status: this.status,
      connected: this.status === 'connected',
      reconnectAttempts: this.reconnectAttempts,
      sessionId: this.sessionId,
      role: this.role,
    };
  }

  close() {
    this.closedManually = true;
    this._clearReconnectTimer();
    this.outboundQueue = [];
    if (this.ws) {
      try {
        this.ws.close(1000, 'Client closed');
      } catch {
        // Ignore
      }
      this.ws = null;
    }
    this._setStatus('disconnected');
  }

  _setStatus(nextStatus) {
    if (this.status === nextStatus) return;
    this.status = nextStatus;
    this._emit('status', { status: nextStatus, connected: nextStatus === 'connected' });
  }

  _emit(type, payload, rawMessage = null) {
    const handlers = this.listeners.get(type);
    if (!handlers) return;
    for (const fn of handlers) {
      try {
        fn(payload, rawMessage);
      } catch (err) {
        console.error(`[VeritasSocket] Handler error for "${type}":`, err);
      }
    }
  }

  _flushQueue() {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return;
    while (this.outboundQueue.length > 0) {
      const msg = this.outboundQueue.shift();
      try {
        this.ws.send(JSON.stringify(msg));
      } catch {
        this.outboundQueue.unshift(msg);
        break;
      }
    }
  }

  _scheduleReconnect() {
    this._clearReconnectTimer();
    const delay = Math.min(
      this.initialReconnectMs * Math.pow(1.5, this.reconnectAttempts),
      this.maxReconnectMs
    );
    this.reconnectAttempts += 1;
    this.reconnectTimer = setTimeout(() => {
      if (!this.closedManually) {
        this.connect();
      }
    }, Math.round(delay));
  }

  _clearReconnectTimer() {
    if (this.reconnectTimer) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
  }
}

export default api;
