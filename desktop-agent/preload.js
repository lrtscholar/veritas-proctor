/**
 * VeritasProctor Sentinel Desktop — Secure Context-Isolated Preload Bridge (v6.0)
 * ===============================================================================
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
  version: '6.0.0',
  platform: process.platform,

  /**
   * Fetches a fresh HMAC-SHA256 signed v6 desktop attestation envelope from
   * the main kiosk process.
   */
  getAttestation(options = {}) {
    return ipcRenderer.invoke('veritas:get-attestation', {
      sessionId: options?.sessionId ?? null,
      examUrl: options?.examUrl ?? null,
    });
  },

  /**
   * Triggers an immediate native OS process, local TCP port, foreground window,
   * hardware delta, VM, and local AI decision scan.
   */
  requestProcessScan() {
    return ipcRenderer.invoke('veritas:request-process-scan');
  },

  /**
   * Runs the Pre-Flight Environment Kill-Gate (`runPreFlightSecurityAudit()`)
   * verifying that no prohibited apps, local LLM servers, remote desktop ports,
   * VMs, or secondary displays are active before exam launch.
   */
  runPreFlightAudit(options = {}) {
    return ipcRenderer.invoke('veritas:run-preflight-audit', {
      expectedHostOrTitle: options?.expectedHostOrTitle ?? null,
      excludePorts: Array.isArray(options?.excludePorts) ? options.excludePorts : [],
      allowVm: options?.allowVm,
    });
  },

  /**
   * Retrieves the latest embedded AI + Deterministic OS decision object
   * (`osRiskScore`, `osTrustScore`, `osRiskTier`, `dominantClass`,
   * `probabilities`, `deterministicTriggers`, `recommendedAction`, `latencyMs`).
   */
  getLocalDecision() {
    return ipcRenderer.invoke('veritas:get-local-decision');
  },

  /**
   * Registers or clears the active VeritasProctor exam session so main.js can
   * enforce kiosk close protection, clipboard lock, page risk fusion, and
   * session-scoped attestation signing.
   */
  setExamContext(context = {}) {
    return ipcRenderer.invoke('veritas:set-exam-context', {
      sessionId: context?.sessionId ?? null,
      examActive: Boolean(context?.examActive),
      examUrl: context?.examUrl ?? null,
      pageRiskHint:
        context?.pageRiskHint !== undefined ? Number(context.pageRiskHint) : undefined,
    });
  },

  /**
   * Subscribes to live OS Sentinel telemetry pushes (3-second process/port/
   * focus/hardware scans, local AI decision updates, shortcut-block alerts,
   * and signed attestation updates).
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
