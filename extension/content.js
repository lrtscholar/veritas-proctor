/**
 * VeritasProctor Browser Guard — Content Script Bridge
 * ============================================================================
 * Runs at document_start on allowed origins.
 *
 * Strict Privacy & Zero-Background-Leakage Design:
 * - Dormant by default on every webpage.
 * - Activates telemetry polling ONLY when the active VeritasProctor exam page
 *   explicitly sends a `VERITAS_EXT_EXAM_STATE` message with `active: true`.
 * - Immediately suspends all polling when the exam ends or tab closes.
 * - Never sends data to any external server; posts strictly back to the
 *   current window via window.postMessage.
 */

(() => {
  const PAGE_SOURCE = 'veritas-proctor-page';
  const EXT_SOURCE = 'veritas-browser-guard-ext';
  const POLL_INTERVAL_MS = 3000;

  let examActive = false;
  let currentSessionId = null;
  let pollTimer = null;

  function getTargetOrigin() {
    const origin = window.location?.origin;
    if (origin && origin !== 'null') {
      return origin;
    }
    return '*';
  }

  function postTelemetryToPage(payload, reason = 'periodic_poll') {
    if (!payload) return;
    try {
      window.postMessage(
        {
          source: EXT_SOURCE,
          type: 'ATTESTATION_TELEMETRY',
          reason,
          payload,
        },
        getTargetOrigin()
      );
    } catch {
      // Ignore cross-origin frame post errors
    }
  }

  function sendRuntimeMessage(message) {
    return new Promise((resolve) => {
      try {
        if (!chrome?.runtime?.id) {
          resolve(null);
          return;
        }
        chrome.runtime.sendMessage(message, (response) => {
          if (chrome.runtime.lastError) {
            resolve(null);
            return;
          }
          resolve(response || null);
        });
      } catch {
        resolve(null);
      }
    });
  }

  function stopPolling() {
    if (pollTimer !== null) {
      clearInterval(pollTimer);
      pollTimer = null;
    }
  }

  async function pollOnce(reason = 'periodic_poll') {
    if (!examActive && reason === 'periodic_poll') {
      stopPolling();
      return;
    }
    const response = await sendRuntimeMessage({
      type: 'GET_AUDIT',
      sessionId: currentSessionId,
    });
    if (response?.ok && response.audit) {
      postTelemetryToPage(response.audit, reason);
    } else if (!chrome?.runtime?.id) {
      // Extension was reloaded/disabled; clean up interval
      stopPolling();
    }
  }

  function startPolling() {
    stopPolling();
    pollTimer = setInterval(() => {
      pollOnce('periodic_poll');
    }, POLL_INTERVAL_MS);
  }

  // Listen for handshake pings & exam lock-mode transitions from the VeritasProctor page
  window.addEventListener('message', async (event) => {
    if (event.source !== window) return;
    const data = event.data;
    if (!data || typeof data !== 'object' || data.source !== PAGE_SOURCE) {
      return;
    }

    if (data.type === 'VERITAS_EXT_PING') {
      if (data.sessionId || data.payload?.sessionId) {
        currentSessionId = data.sessionId || data.payload.sessionId;
      }
      const response = await sendRuntimeMessage({
        type: 'GET_AUDIT',
        sessionId: currentSessionId,
        ping: true,
      });
      if (response?.ok && response.audit) {
        postTelemetryToPage(response.audit, 'ping_response');
      }
      return;
    }

    if (data.type === 'VERITAS_EXT_EXAM_STATE') {
      const nextActive = Boolean(
        data.active !== undefined ? data.active : data.payload?.active
      );
      const nextSessionId =
        data.sessionId || data.payload?.sessionId || currentSessionId;
      const nextExamCode = data.examCode || data.payload?.examCode || null;

      examActive = nextActive;
      currentSessionId = nextActive ? nextSessionId : null;

      const response = await sendRuntimeMessage({
        type: 'SET_EXAM_LOCK_MODE',
        active: nextActive,
        sessionId: nextSessionId,
        examCode: nextExamCode,
        origin: window.location?.origin || null,
      });

      if (nextActive) {
        startPolling();
        if (response?.ok && response.audit) {
          postTelemetryToPage(response.audit, 'exam_started');
        }
      } else {
        stopPolling();
        if (response?.ok && response.audit) {
          postTelemetryToPage(response.audit, 'exam_ended');
        }
      }
    }
  });

  // Forward immediate push notifications from background.js on focus loss / tab switch / banned tab
  if (typeof chrome !== 'undefined' && chrome.runtime?.onMessage) {
    chrome.runtime.onMessage.addListener((message) => {
      if (message?.type === 'AUDIT_BROADCAST' && message.payload) {
        postTelemetryToPage(message.payload, message.reason || 'violation_broadcast');
      }
    });
  }

  // Suspend polling & notify background cleanly if the exam tab closes or reloads
  window.addEventListener('pagehide', () => {
    if (examActive) {
      examActive = false;
      stopPolling();
      try {
        chrome.runtime?.sendMessage?.({
          type: 'SET_EXAM_LOCK_MODE',
          active: false,
          sessionId: currentSessionId,
        });
      } catch {
        // Ignore teardown errors
      }
    }
  });
})();
