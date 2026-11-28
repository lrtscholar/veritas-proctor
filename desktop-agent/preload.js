/**
 * VeritasProctor Sentinel Desktop — Secure Context-Isolated Preload Bridge
 * ============================================================================
 * Exposes a minimal, frozen `window.__VERITAS_DESKTOP_AGENT__` API to the
 * Southern College VeritasProctor exam page via Electron's `contextBridge`.
 *
 * Security Invariants (enforced by main.js BrowserWindow webPreferences):
 * - contextIsolation: true
 * - nodeIntegration: false
 * - sandbox: true
 * - Zero raw ipcRenderer / fs / child_process access exposed to renderer.
 *
 * Note: Electron executes sandboxed preload scripts with its built-in
 * `require('electron')` shim regardless of package.json `"type": "module"`.
 */

const { contextBridge, ipcRenderer } = require('electron');

const SENTINEL_UPDATE_CHANNEL = 'veritas:sentinel-update';

const desktopAgentApi = Object.freeze({
  version: '4.0.0',
  platform: process.platform,

  /**
   * Fetches a fresh HMAC-SHA256 signed desktop attestation envelope from the
   * main kiosk process.
   */
  getAttestation(options = {}) {
    return ipcRenderer.invoke('veritas:get-attestation', {
      sessionId: options?.sessionId ?? null,
      examUrl: options?.examUrl ?? null,
    });
  },

  /**
   * Triggers an immediate native OS process & VM scan and returns the latest
   * telemetry + signed attestation envelope.
   */
  requestProcessScan() {
    return ipcRenderer.invoke('veritas:request-process-scan');
  },

  /**
   * Registers or clears the active VeritasProctor exam session so main.js can
   * enforce kiosk close protection, clipboard lock, and session-scoped signing.
   */
  setExamContext(context = {}) {
    return ipcRenderer.invoke('veritas:set-exam-context', {
      sessionId: context?.sessionId ?? null,
      examActive: Boolean(context?.examActive),
      examUrl: context?.examUrl ?? null,
    });
  },

  /**
   * Subscribes to live OS Sentinel telemetry pushes (5-second process scans,
   * hot-plugged external display alerts, and content-protection updates).
   * Returns an unsubscribe function for clean React useEffect teardown.
   */
  onSentinelUpdate(callback) {
    if (typeof callback !== 'function') {
      return () => {};
    }
    const listener = (_event, payload) => {
      try {
        callback(payload);
      } catch {
        // Isolate renderer callback exceptions
      }
    };
    ipcRenderer.on(SENTINEL_UPDATE_CHANNEL, listener);
    return () => {
      ipcRenderer.removeListener(SENTINEL_UPDATE_CHANNEL, listener);
    };
  },

  /**
   * Cleanly unlocks and exits the exam kiosk after submission or proctor
   * termination confirmation.
   */
  exitExamKiosk(options = {}) {
    return ipcRenderer.invoke('veritas:exit-kiosk', {
      reason: options?.reason || 'student_completed',
      sessionId: options?.sessionId ?? null,
    });
  },
});

contextBridge.exposeInMainWorld('__VERITAS_DESKTOP_AGENT__', desktopAgentApi);
