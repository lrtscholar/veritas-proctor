/**
 * VeritasProctor Browser Guard — Manifest V3 Background Service Worker
 * ============================================================================
 * Institution: Southern College — School of Business (MBA Proctored Suite)
 * Version:     4.0.0
 *
 * Privacy Guarantee:
 * - Zero telemetry is ever transmitted off-device by this extension.
 * - Environment audits are delivered strictly to the student's active
 *   VeritasProctor exam tab via chrome.tabs.sendMessage / content script.
 * - Benign tab URLs and browsing history are NEVER collected or reported;
 *   only counts and matches against the institutional prohibited AI/cheat
 *   domain & extension policy lists are surfaced.
 */

export const EXTENSION_VERSION = '4.0.0';
const ATTESTATION_PROVENANCE_SALT = 'veritas-browser-guard-v4.0.0-southern-college';
const STORAGE_KEY = 'veritas_guard_state_v4';
const KEEP_ALIVE_ALARM = 'veritas_exam_guard_heartbeat';

/**
 * Curated institutional signatures for prohibited AI assistants, homework
 * solvers, screen-capture helpers, and OCR extensions.
 */
export const BANNED_EXTENSION_SIGNATURES = [
  'chatgpt',
  'openai',
  'claude',
  'monica',
  'sider',
  'merlin',
  'harpa',
  'gauth',
  'chegg',
  'coursehero',
  'course hero',
  'brainly',
  'quizlet',
  'quillbot',
  'grammarly',
  'screen capture',
  'screen recorder',
  'ocr',
  'answer solver',
  'perplexity',
  'copilot',
  'blackbox ai',
  'homework helper',
];

/**
 * Curated institutional policy list of prohibited AI & exam-cheating domains.
 */
export const BANNED_DOMAINS = [
  'chatgpt.com',
  'chat.openai.com',
  'openai.com',
  'claude.ai',
  'gemini.google.com',
  'perplexity.ai',
  'chegg.com',
  'coursehero.com',
  'brainly.com',
  'gauthmath.com',
  'poe.com',
  'copilot.microsoft.com',
  'deepseek.com',
  'quizlet.com',
  'quillbot.com',
  'wolframalpha.com',
  'symbolab.com',
  'bartleby.com',
  'studocu.com',
  'numerade.com',
];

const DEFAULT_STATE = {
  examLockActive: false,
  activeSessionId: null,
  activeExamCode: null,
  activeExamTabId: null,
  activeExamWindowId: null,
  activeExamOrigin: null,
  mainWindowFocused: true,
  windowFocusLostCount: 0,
  tabSwitchCount: 0,
  focusedMs: 0,
  unfocusedMs: 0,
  lastFocusTransitionAt: Date.now(),
  examStartedAt: null,
};

let state = { ...DEFAULT_STATE };
let stateLoaded = false;

/**
 * Hydrates runtime focus/exam state from chrome.storage.session so MV3
 * service worker restarts never lose focus accounting during an active exam.
 */
async function ensureStateLoaded() {
  if (stateLoaded) return state;
  stateLoaded = true;
  try {
    const store = chrome?.storage?.session || chrome?.storage?.local;
    if (store) {
      const saved = await store.get(STORAGE_KEY);
      if (saved && saved[STORAGE_KEY] && typeof saved[STORAGE_KEY] === 'object') {
        state = { ...DEFAULT_STATE, ...saved[STORAGE_KEY] };
      }
    }
  } catch {
    // Fallback to in-memory default state
  }
  return state;
}

async function persistState() {
  try {
    const store = chrome?.storage?.session || chrome?.storage?.local;
    if (store) {
      await store.set({ [STORAGE_KEY]: state });
    }
  } catch {
    // Non-fatal in restricted storage environments
  }
}

/**
 * Advances cumulative focusedMs / unfocusedMs up to the current instant.
 */
function flushFocusTimers(now = Date.now()) {
  const last = Number.isFinite(state.lastFocusTransitionAt)
    ? state.lastFocusTransitionAt
    : now;
  const elapsed = Math.max(0, Math.min(now - last, 60 * 60 * 1000));
  if (state.examLockActive) {
    if (state.mainWindowFocused) {
      state.focusedMs += elapsed;
    } else {
      state.unfocusedMs += elapsed;
    }
  }
  state.lastFocusTransitionAt = now;
}

/**
 * Safely extracts lowercase hostname from a tab URL without logging paths.
 */
export function extractHostname(rawUrl) {
  if (!rawUrl || typeof rawUrl !== 'string') return '';
  try {
    const parsed = new URL(rawUrl);
    return parsed.hostname.toLowerCase();
  } catch {
    return '';
  }
}

/**
 * Matches a hostname against BANNED_DOMAINS (exact match or subdomain match).
 */
export function matchBannedDomain(hostname) {
  if (!hostname) return null;
  const host = hostname.toLowerCase();
  for (const domain of BANNED_DOMAINS) {
    if (host === domain || host.endsWith(`.${domain}`)) {
      return domain;
    }
  }
  return null;
}

/**
 * Matches an installed browser extension against BANNED_EXTENSION_SIGNATURES.
 */
export function matchBannedExtensionSignature(ext) {
  if (!ext || !ext.enabled) return null;
  const haystack = `${ext.name || ''} ${ext.shortName || ''} ${ext.description || ''}`.toLowerCase();
  for (const sig of BANNED_EXTENSION_SIGNATURES) {
    if (sig.length <= 3) {
      // Short tokens like "ocr" require word boundary matching to prevent false positives
      const rx = new RegExp(`(?:^|[^a-z0-9])${sig}(?:$|[^a-z0-9])`, 'i');
      if (rx.test(haystack)) return sig;
    } else if (haystack.includes(sig)) {
      return sig;
    }
  }
  return null;
}

/**
 * Computes a deterministic SHA-256 hex digest using Web Crypto SubtleCrypto
 * so the VeritasProctor exam page and server can verify extension provenance.
 */
export async function computeAttestationDigest(canonicalPayload) {
  const encoded = new TextEncoder().encode(
    `${ATTESTATION_PROVENANCE_SALT}|${JSON.stringify(canonicalPayload)}`
  );
  const hashBuffer = await crypto.subtle.digest('SHA-256', encoded);
  const bytes = new Uint8Array(hashBuffer);
  let hex = '';
  for (let i = 0; i < bytes.length; i += 1) {
    hex += bytes[i].toString(16).padStart(2, '0');
  }
  return hex;
}

/**
 * Queries Chrome tabs, windows, installed extensions, and physical displays
 * to compute a deterministic, privacy-preserving institutional environment audit.
 */
export async function collectEnvironmentAudit() {
  await ensureStateLoaded();
  flushFocusTimers();

  let tabs = [];
  let windows = [];
  let extensions = [];
  let displays = [];

  try {
    tabs = await chrome.tabs.query({});
  } catch {
    tabs = [];
  }

  try {
    windows = await chrome.windows.getAll({ populate: true });
  } catch {
    windows = [];
  }

  try {
    extensions = await chrome.management.getAll();
  } catch {
    extensions = [];
  }

  try {
    if (chrome.system?.display?.getInfo) {
      displays = await chrome.system.display.getInfo();
    }
  } catch {
    displays = [];
  }

  const selfId = chrome.runtime?.id || '';

  // Evaluate prohibited AI/cheating tabs (benign tabs are NEVER logged or sent)
  const bannedTabsOpen = [];
  for (const tab of tabs) {
    const hostname = extractHostname(tab.url || tab.pendingUrl || '');
    const matchedDomain = matchBannedDomain(hostname);
    if (matchedDomain) {
      bannedTabsOpen.push({
        tabId: tab.id ?? null,
        windowId: tab.windowId ?? null,
        title: String(tab.title || hostname).slice(0, 120),
        domain: hostname,
        matchedDomain,
        active: Boolean(tab.active),
      });
    }
  }

  // Evaluate enabled prohibited extensions (excluding Browser Guard itself)
  const bannedExtensions = [];
  for (const ext of extensions) {
    if (!ext || ext.id === selfId || ext.type !== 'extension' || !ext.enabled) {
      continue;
    }
    const matchedSignature = matchBannedExtensionSignature(ext);
    if (matchedSignature) {
      bannedExtensions.push({
        id: ext.id,
        name: ext.name || 'Unnamed Extension',
        version: ext.version || 'unknown',
        matchedSignature,
        installType: ext.installType || 'normal',
      });
    }
  }

  // Determine real-time focus status across windows
  const normalWindows = windows.filter((w) => w.type === 'normal' || w.type === 'popup');
  const openWindowCount = windows.length;
  const openTabCount = tabs.length;
  const displayCount = displays.length > 0 ? displays.length : 1;
  const splitScreenDetected = openWindowCount > 1;

  let mainWindowFocused = state.mainWindowFocused;
  if (state.activeExamWindowId !== null) {
    const examWin = windows.find((w) => w.id === state.activeExamWindowId);
    if (examWin) {
      mainWindowFocused = Boolean(examWin.focused);
    }
  } else if (normalWindows.length > 0) {
    mainWindowFocused = normalWindows.some((w) => Boolean(w.focused));
  }
  state.mainWindowFocused = mainWindowFocused;

  const totalTrackedMs = state.focusedMs + state.unfocusedMs;
  const focusRatio =
    totalTrackedMs > 0
      ? Number((state.focusedMs / totalTrackedMs).toFixed(4))
      : mainWindowFocused
      ? 1.0
      : 0.0;

  const timestamp = new Date().toISOString();

  const coreAudit = {
    agent: 'veritas-browser-guard',
    extensionVersion: EXTENSION_VERSION,
    extensionId: selfId || 'unpacked-local',
    institution: 'Southern College',
    examLockActive: Boolean(state.examLockActive),
    activeSessionId: state.activeSessionId,
    activeExamCode: state.activeExamCode,
    openTabCount,
    openWindowCount,
    displayCount,
    bannedTabsOpen,
    bannedExtensions,
    splitScreenDetected,
    mainWindowFocused,
    windowFocusLostCount: state.windowFocusLostCount,
    tabSwitchCount: state.tabSwitchCount,
    focusedMs: Math.round(state.focusedMs),
    unfocusedMs: Math.round(state.unfocusedMs),
    focusRatio,
    timestamp,
  };

  const attestationDigest = await computeAttestationDigest({
    extensionVersion: coreAudit.extensionVersion,
    extensionId: coreAudit.extensionId,
    activeSessionId: coreAudit.activeSessionId,
    openTabCount: coreAudit.openTabCount,
    openWindowCount: coreAudit.openWindowCount,
    displayCount: coreAudit.displayCount,
    bannedTabDomains: bannedTabsOpen.map((t) => t.domain).sort(),
    bannedExtensionIds: bannedExtensions.map((e) => e.id).sort(),
    splitScreenDetected: coreAudit.splitScreenDetected,
    mainWindowFocused: coreAudit.mainWindowFocused,
    windowFocusLostCount: coreAudit.windowFocusLostCount,
    focusedMs: coreAudit.focusedMs,
    unfocusedMs: coreAudit.unfocusedMs,
    timestamp: coreAudit.timestamp,
  });

  await persistState();

  return {
    ...coreAudit,
    displays: displays.map((d) => ({
      id: d.id,
      name: d.name || 'Display',
      isPrimary: Boolean(d.isPrimary),
      width: d.bounds?.width ?? null,
      height: d.bounds?.height ?? null,
    })),
    attestationAlgorithm: 'SHA-256',
    attestationDigest,
  };
}

/**
 * Broadcasts a fresh audit payload exclusively to the active VeritasProctor
 * exam tab when an exam session is locked in.
 */
async function broadcastToActiveExamTab(reason = 'state_change') {
  await ensureStateLoaded();
  if (!state.examLockActive || state.activeExamTabId === null) {
    return;
  }
  const audit = await collectEnvironmentAudit();
  try {
    await chrome.tabs.sendMessage(state.activeExamTabId, {
      type: 'AUDIT_BROADCAST',
      reason,
      payload: audit,
    });
  } catch {
    // Exam tab may have navigated or closed; verify existence cleanly
    try {
      await chrome.tabs.get(state.activeExamTabId);
    } catch {
      state.examLockActive = false;
      state.activeExamTabId = null;
      state.activeExamWindowId = null;
      state.activeSessionId = null;
      await clearHeartbeatAlarm();
      await persistState();
    }
  }
}

async function ensureHeartbeatAlarm() {
  try {
    if (chrome.alarms) {
      await chrome.alarms.create(KEEP_ALIVE_ALARM, { periodInMinutes: 0.5 });
    }
  } catch {
    // Alarms optional in some environments
  }
}

async function clearHeartbeatAlarm() {
  try {
    if (chrome.alarms) {
      await chrome.alarms.clear(KEEP_ALIVE_ALARM);
    }
  } catch {
    // Non-fatal
  }
}

function updateActionBadge(examActive, alertCount = 0) {
  try {
    if (!chrome.action) return;
    if (!examActive) {
      chrome.action.setBadgeText({ text: '' });
      return;
    }
    if (alertCount > 0) {
      chrome.action.setBadgeText({ text: String(Math.min(alertCount, 99)) });
      chrome.action.setBadgeBackgroundColor({ color: '#B92B2B' });
    } else {
      chrome.action.setBadgeText({ text: 'ON' });
      chrome.action.setBadgeBackgroundColor({ color: '#16794B' });
    }
  } catch {
    // Ignore badge errors
  }
}

// ============================================================================
// Chrome Extension Runtime & Event Listeners
// ============================================================================
if (typeof chrome !== 'undefined' && chrome.runtime) {
  chrome.runtime.onInstalled?.addListener(async () => {
    await ensureStateLoaded();
    updateActionBadge(state.examLockActive, 0);
  });

  chrome.windows?.onFocusChanged?.addListener(async (windowId) => {
    await ensureStateLoaded();
    flushFocusTimers();

    const wasFocused = state.mainWindowFocused;
    const isNowFocused =
      windowId !== chrome.windows.WINDOW_ID_NONE &&
      (state.activeExamWindowId === null || windowId === state.activeExamWindowId);

    state.mainWindowFocused = isNowFocused;

    if (state.examLockActive && wasFocused && !isNowFocused) {
      state.windowFocusLostCount += 1;
    }

    await persistState();

    if (state.examLockActive) {
      await broadcastToActiveExamTab('window_focus_changed');
    }
  });

  chrome.tabs?.onActivated?.addListener(async (activeInfo) => {
    await ensureStateLoaded();
    if (!state.examLockActive) return;

    flushFocusTimers();
    if (
      state.activeExamTabId !== null &&
      activeInfo.tabId !== state.activeExamTabId
    ) {
      state.tabSwitchCount += 1;
      state.mainWindowFocused = false;
      state.windowFocusLostCount += 1;
    } else if (activeInfo.tabId === state.activeExamTabId) {
      state.mainWindowFocused = true;
    }

    await persistState();
    await broadcastToActiveExamTab('tab_activated');
  });

  chrome.tabs?.onUpdated?.addListener(async (tabId, changeInfo) => {
    await ensureStateLoaded();
    if (!state.examLockActive) return;

    if (changeInfo.url || changeInfo.status === 'complete') {
      const hostname = extractHostname(changeInfo.url || '');
      const matched = matchBannedDomain(hostname);
      if (matched || tabId !== state.activeExamTabId) {
        await broadcastToActiveExamTab(matched ? 'banned_tab_detected' : 'tab_updated');
      }
    }
  });

  chrome.tabs?.onRemoved?.addListener(async (tabId) => {
    await ensureStateLoaded();
    if (state.examLockActive && tabId === state.activeExamTabId) {
      flushFocusTimers();
      state.examLockActive = false;
      state.activeExamTabId = null;
      state.activeExamWindowId = null;
      state.activeSessionId = null;
      await clearHeartbeatAlarm();
      updateActionBadge(false, 0);
      await persistState();
    }
  });

  chrome.windows?.onCreated?.addListener(async () => {
    await ensureStateLoaded();
    if (state.examLockActive) {
      await broadcastToActiveExamTab('window_created');
    }
  });

  chrome.windows?.onRemoved?.addListener(async () => {
    await ensureStateLoaded();
    if (state.examLockActive) {
      await broadcastToActiveExamTab('window_removed');
    }
  });

  chrome.alarms?.onAlarm?.addListener(async (alarm) => {
    if (alarm.name === KEEP_ALIVE_ALARM) {
      await ensureStateLoaded();
      if (state.examLockActive) {
        const audit = await collectEnvironmentAudit();
        const alerts =
          audit.bannedTabsOpen.length +
          audit.bannedExtensions.length +
          (audit.splitScreenDetected ? 1 : 0) +
          (audit.displayCount > 1 ? 1 : 0);
        updateActionBadge(true, alerts);
      }
    }
  });

  chrome.runtime.onMessage?.addListener((message, sender, sendResponse) => {
    (async () => {
      await ensureStateLoaded();

      if (!message || typeof message.type !== 'string') {
        sendResponse({ ok: false, error: 'Invalid message format' });
        return;
      }

      if (message.type === 'SET_EXAM_LOCK_MODE') {
        const active = Boolean(message.active);
        flushFocusTimers();

        if (active) {
          const isNewSession =
            !state.examLockActive ||
            (message.sessionId && message.sessionId !== state.activeSessionId);

          state.examLockActive = true;
          state.activeSessionId = message.sessionId || state.activeSessionId || 'active-exam';
          state.activeExamCode = message.examCode || state.activeExamCode || null;
          state.activeExamTabId = sender?.tab?.id ?? state.activeExamTabId;
          state.activeExamWindowId = sender?.tab?.windowId ?? state.activeExamWindowId;
          state.activeExamOrigin = message.origin || state.activeExamOrigin;

          if (isNewSession) {
            state.focusedMs = 0;
            state.unfocusedMs = 0;
            state.windowFocusLostCount = 0;
            state.tabSwitchCount = 0;
            state.mainWindowFocused = true;
            state.examStartedAt = Date.now();
          }
          state.lastFocusTransitionAt = Date.now();
          await ensureHeartbeatAlarm();
        } else {
          state.examLockActive = false;
          state.activeSessionId = null;
          state.activeExamCode = null;
          state.activeExamTabId = null;
          state.activeExamWindowId = null;
          state.activeExamOrigin = null;
          await clearHeartbeatAlarm();
        }

        await persistState();
        const audit = await collectEnvironmentAudit();
        const alerts =
          audit.bannedTabsOpen.length +
          audit.bannedExtensions.length +
          (audit.splitScreenDetected ? 1 : 0) +
          (audit.displayCount > 1 ? 1 : 0);
        updateActionBadge(state.examLockActive, alerts);
        sendResponse({ ok: true, audit });
        return;
      }

      if (message.type === 'GET_AUDIT') {
        if (message.sessionId && sender?.tab?.id && state.examLockActive) {
          state.activeSessionId = message.sessionId;
          state.activeExamTabId = sender.tab.id;
          state.activeExamWindowId = sender.tab.windowId;
        }
        const audit = await collectEnvironmentAudit();
        const alerts =
          audit.bannedTabsOpen.length +
          audit.bannedExtensions.length +
          (audit.splitScreenDetected ? 1 : 0) +
          (audit.displayCount > 1 ? 1 : 0);
        updateActionBadge(state.examLockActive, alerts);
        sendResponse({ ok: true, audit });
        return;
      }

      if (message.type === 'GET_STATUS') {
        const audit = await collectEnvironmentAudit();
        sendResponse({
          ok: true,
          audit,
          privacyMode: state.examLockActive ? 'exam_active' : 'standby',
          policySummary: {
            bannedExtensionSignatureCount: BANNED_EXTENSION_SIGNATURES.length,
            bannedDomainCount: BANNED_DOMAINS.length,
          },
        });
        return;
      }

      sendResponse({ ok: false, error: `Unknown message type: ${message.type}` });
    })().catch((err) => {
      sendResponse({ ok: false, error: err?.message || 'Audit failure' });
    });

    return true; // Keep MV3 message channel open for async sendResponse
  });
}
