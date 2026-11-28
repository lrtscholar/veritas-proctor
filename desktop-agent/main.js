/**
 * VeritasProctor Sentinel Desktop — Electron Secure Browser & OS Lockdown Launcher
 * ====================================================================================
 * Institution: Southern College — School of Business (MBA Proctored Suite)
 * Version:     7.0.0
 *
 * Next-Gen Secure Browser Security (exceeding Respondus LockDown Browser,
 * ProctorU Guardian, and Safe Exam Browser):
 * - Fullscreen kiosk BrowserWindow (`kiosk: true`, `alwaysOnTop: true`,
 *   `contextIsolation: true`, `nodeIntegration: false`, `sandbox: true`, `devTools: false`).
 * - Production `@electron/fuses` hardening profile (`fuses.config.json`: `RunAsNode: false`,
 *   `EnableCookieEncryption: true`, `EnableNodeOptionsEnvironmentVariable: false`,
 *   `EnableNodeCliInspectArguments: false`, `EnableEmbeddedAsarIntegrityValidation: true`,
 *   `OnlyLoadAppFromAsar: true`) + runtime remote-debugging switch rejection.
 * - Strict origin allowlist (`will-navigate` + `will-redirect` +
 *   `setWindowOpenHandler(() => ({ action: 'deny' }))`) permitting ONLY the
 *   configured Southern College exam origin.
 * - OS-level anti-screenshot / anti-screen-capture flag (`win.setContentProtection(true)`).
 * - Low-level keyboard interception (`before-input-event` + `globalShortcut`) blocking
 *   `PrintScreen`, `F12`, `Ctrl/Cmd+Shift+I/J/C`, `Ctrl/Cmd+P`, `Alt+F4` (during active exam),
 *   `Cmd+Q`, `Ctrl/Cmd+W`, `Alt+Tab`, `Cmd+Shift+3/4/5` and feeding every attempt into
 *   the embedded `DesktopLocalDecisionEngine`.
 * - Pre-Flight Environment Kill-Gate (`runPreFlightSecurityAudit()`) blocking exam launch
 *   until disallowed apps, capture-excluded stealth overlays, live local LLM APIs, or
 *   extra monitors are cleared.
 * - 3-second real-time OS Sentinel tick scanning running processes (53 signatures),
 *   local listening TCP ports, active loopback HTTP Local-LLM APIs (Ollama `/api/tags`,
 *   LM Studio / llama.cpp / vLLM / Jan AI / LocalAI `/v1/models`), technique-based
 *   capture-excluded stealth overlays (`WDA_EXCLUDEFROMCAPTURE` 0x11, macOS
 *   `kCGWindowSharingState === 0` / `windowLayer >= 25`, click-through floating flags),
 *   display/USB hardware hot-plug deltas, and foreground window focus-steal, scored
 *   locally in < 0.3 ms by `DesktopLocalDecisionEngine`.
 * - Periodic OS clipboard wipe (`clipboard.clear()`) with exfiltration counter tracking.
 * - Cryptographic v7 `X-Veritas-Desktop-Attestation` HMAC-SHA256 HTTP header injection
 *   and live IPC telemetry pushes (`veritas:sentinel-update`).
 */

import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  app,
  BrowserWindow,
  clipboard,
  globalShortcut,
  ipcMain,
  Menu,
  screen,
  session,
} from 'electron';
import {
  AGENT_VERSION,
  createDesktopAttestation,
  detectHardwareDelta,
  detectVmEnvironment,
  getActiveForegroundWindow,
  probeLocalLlmHttpEndpoints,
  runPreFlightSecurityAudit,
  scanLocalNetworkPorts,
  scanRunningProcesses,
  scanStealthOverlayWindows,
} from './osSentinel.js';
import { DesktopLocalDecisionEngine } from './localDecisionEngine.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const SENTINEL_TICK_INTERVAL_MS = 3000;
const CLIPBOARD_CLEAR_INTERVAL_MS = 2000;

function parseCliArgs(argv) {
  let targetUrl = process.env.VERITAS_EXAM_URL || 'http://localhost:5173';
  let sessionId = process.env.VERITAS_SESSION_ID || null;
  let devWindow = false;
  let allowVm = process.env.VERITAS_ALLOW_VM === 'true';

  for (const arg of argv) {
    if (arg.startsWith('--url=')) {
      targetUrl = arg.slice('--url='.length).trim();
    } else if (arg.startsWith('--session=')) {
      sessionId = arg.slice('--session='.length).trim();
    } else if (arg === '--dev-window') {
      devWindow = true;
    } else if (arg === '--allow-vm') {
      allowVm = true;
    }
  }

  let parsedOrigin = null;
  try {
    parsedOrigin = new URL(targetUrl).origin;
  } catch {
    targetUrl = 'http://localhost:5173';
    parsedOrigin = 'http://localhost:5173';
  }

  return { targetUrl, parsedOrigin, sessionId, devWindow, allowVm };
}

const config = parseCliArgs(process.argv.slice(1));

// Runtime anti-debug hardening complementing `@electron/fuses` (fuses.config.json):
// Refuse Chromium/V8 remote debugging or inspector flags when launched in kiosk mode.
const PROHIBITED_DEBUG_FLAGS = [
  'remote-debugging-port',
  'remote-debugging-pipe',
  'inspect',
  'inspect-brk',
  'inspect-port',
];
if (!config.devWindow) {
  const hasDebugSwitch =
    PROHIBITED_DEBUG_FLAGS.some((flag) => app.commandLine.hasSwitch(flag)) ||
    process.argv.some((arg) =>
      /^--(?:remote-debugging-(?:port|pipe)|inspect(?:-brk|-port)?)(?:=|$)/i.test(arg)
    );
  if (hasDebugSwitch) {
    app.exit(78);
  }
}

const decisionEngine = new DesktopLocalDecisionEngine({
  baselineDisplayCount: 1,
});

let mainWindow = null;
let sentinelTimer = null;
let clipboardTimer = null;

const runtimeState = {
  sessionId: config.sessionId,
  examUrl: config.targetUrl,
  allowedOrigin: config.parsedOrigin,
  allowVm: config.allowVm,
  examActive: true,
  allowExit: false,
  kioskActive: !config.devWindow,
  contentProtectionActive: false,
  baselineDisplayCount: 1,
  displayCount: 1,
  displays: [],
  prevHardwareList: [],
  hardwareDeltaCount: 0,
  lastHardwareDelta: null,
  foregroundHijackCount: 0,
  lastForegroundCheck: null,
  vmInfo: detectVmEnvironment(),
  lastScan: null,
  lastPortScan: null,
  lastStealthOverlayScan: null,
  lastLoopbackLlmProbe: null,
  lastPreFlightAudit: null,
  lastDecision: null,
  pageRiskHint: 0,
  lastAttestation: null,
  lastAttestationHeader: '',
};

function encodeHeaderToken(attestation) {
  return Buffer.from(JSON.stringify(attestation), 'utf8').toString('base64url');
}

function captureDisplayTopology() {
  try {
    const allDisplays = screen.getAllDisplays() || [];
    runtimeState.displayCount = allDisplays.length || 1;
    runtimeState.displays = allDisplays.map((d) => ({
      id: String(d.id),
      type: 'display',
      label: d.label || (d.internal ? 'Built-in Display' : 'External Display'),
      bounds: d.bounds,
      scaleFactor: d.scaleFactor,
      internal: Boolean(d.internal),
    }));
  } catch {
    runtimeState.displayCount = 1;
    runtimeState.displays = [];
  }
  return runtimeState.displayCount;
}

function evaluateDisplayHardwareDelta() {
  const currList = runtimeState.displays;
  if (runtimeState.prevHardwareList.length === 0 && currList.length > 0) {
    runtimeState.prevHardwareList = currList.map((d) => ({ ...d }));
    runtimeState.lastHardwareDelta = detectHardwareDelta(currList, currList);
    return runtimeState.lastHardwareDelta;
  }

  const delta = detectHardwareDelta(runtimeState.prevHardwareList, currList);
  runtimeState.lastHardwareDelta = delta;
  if (delta.addedCount > 0) {
    runtimeState.hardwareDeltaCount += delta.addedCount;
  }
  if (delta.hasDelta) {
    runtimeState.prevHardwareList = currList.map((d) => ({ ...d }));
  }
  return delta;
}

function buildLocalDecisionSummary(decision) {
  if (!decision) return undefined;
  const summary = {
    dominantClass: decision.dominantClass,
    osRiskScore: decision.osRiskScore,
    osTrustScore: decision.osTrustScore,
    osRiskTier: decision.osRiskTier,
    recommendedAction: decision.recommendedAction,
    triggerCount: Array.isArray(decision.deterministicTriggers)
      ? decision.deterministicTriggers.length
      : 0,
    engine: decision.engine,
  };
  if (decision.stealthOverlayCount > 0) {
    summary.stealthOverlayCount = decision.stealthOverlayCount;
  }
  if (decision.loopbackLlmCount > 0) {
    summary.loopbackLlmCount = decision.loopbackLlmCount;
  }
  return summary;
}

function refreshAttestation() {
  const decision = runtimeState.lastDecision;
  const attestation = createDesktopAttestation({
    sessionId: runtimeState.sessionId,
    examUrl: runtimeState.examUrl,
    processFindings: runtimeState.lastScan?.findings || [],
    stealthOverlayFindings: runtimeState.lastStealthOverlayScan?.findings || [],
    loopbackLlmFindings: runtimeState.lastLoopbackLlmProbe?.findings || [],
    displayCount: runtimeState.displayCount,
    kioskActive: runtimeState.kioskActive,
    contentProtectionActive: runtimeState.contentProtectionActive,
    vmInfo: runtimeState.vmInfo,
    osRiskScore: decision ? decision.osRiskScore : 0,
    osRiskTier: decision ? decision.osRiskTier : 'LOW',
    suspiciousPorts: runtimeState.lastPortScan?.findings || [],
    hardwareDeltaCount: runtimeState.hardwareDeltaCount,
    foregroundHijackCount: runtimeState.foregroundHijackCount,
    localDecisionSummary: buildLocalDecisionSummary(decision),
  });
  runtimeState.lastAttestation = attestation;
  runtimeState.lastAttestationHeader = encodeHeaderToken(attestation);
  return attestation;
}

function pushSentinelUpdate(reason = 'periodic_scan') {
  if (!mainWindow || mainWindow.isDestroyed()) return;
  const attestation = refreshAttestation();
  const decision = runtimeState.lastDecision || decisionEngine.getLastDecision();

  const warnings = [];
  if (decision?.deterministicTriggers?.length > 0) {
    for (const trig of decision.deterministicTriggers) {
      warnings.push({
        id: trig.id,
        severity: trig.severity,
        label: trig.label,
        detail: trig.detail,
      });
    }
  }

  mainWindow.webContents.send('veritas:sentinel-update', {
    reason,
    agentVersion: AGENT_VERSION,
    platform: process.platform,
    timestamp: new Date().toISOString(),
    kioskActive: runtimeState.kioskActive,
    contentProtectionActive: runtimeState.contentProtectionActive,
    displayCount: runtimeState.displayCount,
    baselineDisplayCount: runtimeState.baselineDisplayCount,
    displays: runtimeState.displays,
    multiMonitorDetected: runtimeState.displayCount > 1,
    hardwareDelta: runtimeState.lastHardwareDelta,
    hardwareDeltaCount: runtimeState.hardwareDeltaCount,
    foregroundWindow: runtimeState.lastForegroundCheck,
    foregroundHijackCount: runtimeState.foregroundHijackCount,
    vmEnvironment: runtimeState.vmInfo,
    processScan: runtimeState.lastScan,
    portScan: runtimeState.lastPortScan,
    stealthOverlayScan: runtimeState.lastStealthOverlayScan,
    loopbackLlmProbe: runtimeState.lastLoopbackLlmProbe,
    preFlightAudit: runtimeState.lastPreFlightAudit,
    localDecision: decision,
    osRiskScore: decision?.osRiskScore ?? 0,
    osTrustScore: decision?.osTrustScore ?? 100,
    osRiskTier: decision?.osRiskTier ?? 'LOW',
    recommendedAction: decision?.recommendedAction ?? 'ALLOW',
    warnings,
    attestation,
  });
}

async function runSentinelTick(reason = 'periodic_scan') {
  captureDisplayTopology();
  const hardwareDelta = evaluateDisplayHardwareDelta();

  const [processScan, portScan, foregroundCheck, stealthOverlayScan, loopbackLlmProbe] =
    await Promise.all([
      scanRunningProcesses(),
      scanLocalNetworkPorts(),
      getActiveForegroundWindow({
        expectedHostOrTitle: runtimeState.examUrl || 'VeritasProctor',
      }),
      scanStealthOverlayWindows({ selfPid: process.pid }),
      probeLocalLlmHttpEndpoints(),
    ]);

  runtimeState.lastScan = processScan;
  runtimeState.lastPortScan = portScan;
  runtimeState.lastForegroundCheck = foregroundCheck;
  runtimeState.lastStealthOverlayScan = stealthOverlayScan;
  runtimeState.lastLoopbackLlmProbe = loopbackLlmProbe;

  if (foregroundCheck?.supported && foregroundCheck?.classification?.suspicious) {
    runtimeState.foregroundHijackCount += 1;
  }

  const decision = decisionEngine.evaluateTick({
    processScan,
    portScan,
    stealthOverlayScan,
    loopbackLlmProbe,
    vmCheck: runtimeState.vmInfo,
    displayCount: runtimeState.displayCount,
    baselineDisplayCount: runtimeState.baselineDisplayCount,
    foregroundCheck,
    hardwareDelta,
    pageRiskHint: runtimeState.pageRiskHint,
  });
  runtimeState.lastDecision = decision;

  const attestation = refreshAttestation();
  pushSentinelUpdate(reason);

  return {
    processScan,
    portScan,
    stealthOverlayScan,
    loopbackLlmProbe,
    foregroundWindow: foregroundCheck,
    hardwareDelta,
    vmEnvironment: runtimeState.vmInfo,
    displayCount: runtimeState.displayCount,
    localDecision: decision,
    attestation,
  };
}

function reevaluateImmediateEvent(reason) {
  const decision = decisionEngine.evaluateTick({
    processScan: runtimeState.lastScan,
    portScan: runtimeState.lastPortScan,
    stealthOverlayScan: runtimeState.lastStealthOverlayScan,
    loopbackLlmProbe: runtimeState.lastLoopbackLlmProbe,
    vmCheck: runtimeState.vmInfo,
    displayCount: runtimeState.displayCount,
    baselineDisplayCount: runtimeState.baselineDisplayCount,
    foregroundCheck: null,
    hardwareDelta: null,
    pageRiskHint: runtimeState.pageRiskHint,
  });
  runtimeState.lastDecision = decision;
  pushSentinelUpdate(reason);
  return decision;
}

function isOriginAllowed(rawUrl) {
  try {
    const u = new URL(rawUrl);
    if (u.protocol !== 'http:' && u.protocol !== 'https:') {
      return false;
    }
    if (u.origin === runtimeState.allowedOrigin) return true;
    // Allow local VeritasProctor API port ONLY when configured exam origin is localhost
    const allowedParsed = new URL(runtimeState.allowedOrigin);
    const allowedIsLocal =
      allowedParsed.hostname === 'localhost' || allowedParsed.hostname === '127.0.0.1';
    const targetIsLocal = u.hostname === 'localhost' || u.hostname === '127.0.0.1';
    if (allowedIsLocal && targetIsLocal) {
      return true;
    }
    return false;
  } catch {
    return false;
  }
}

function configureAttestationHeaderInjection() {
  session.defaultSession.webRequest.onBeforeSendHeaders((details, callback) => {
    const requestHeaders = { ...details.requestHeaders };
    if (isOriginAllowed(details.url)) {
      if (!runtimeState.lastAttestationHeader) {
        refreshAttestation();
      }
      requestHeaders['X-Veritas-Desktop-Attestation'] =
        runtimeState.lastAttestationHeader;
      requestHeaders['X-Veritas-Desktop-Version'] = AGENT_VERSION;
    }
    callback({ requestHeaders });
  });
}

function registerLockdownShortcuts() {
  const blockedAccelerators = [
    'F12',
    'PrintScreen',
    'CommandOrControl+Shift+I',
    'CommandOrControl+Shift+J',
    'CommandOrControl+Shift+C',
    'CommandOrControl+Alt+I',
    'CommandOrControl+P',
    ...(process.platform === 'darwin'
      ? ['Command+Shift+3', 'Command+Shift+4', 'Command+Shift+5']
      : []),
  ];

  for (const accel of blockedAccelerators) {
    try {
      globalShortcut.register(accel, () => {
        decisionEngine.recordBlockedShortcut(accel);
        reevaluateImmediateEvent(`shortcut_blocked:${accel}`);
      });
    } catch {
      // Some OS window managers reserve PrintScreen/Cmd+Shift+3/4/5;
      // handled in parallel via setContentProtection(true) + before-input-event.
    }
  }
}

function attachDisplayWatchers() {
  const initialCount = captureDisplayTopology();
  runtimeState.baselineDisplayCount = initialCount;
  decisionEngine.setBaselineDisplayCount(initialCount);
  runtimeState.prevHardwareList = runtimeState.displays.map((d) => ({ ...d }));

  const onDisplayChanged = (changeType) => {
    const prevCount = runtimeState.displayCount;
    const nextCount = captureDisplayTopology();
    const delta = evaluateDisplayHardwareDelta();
    if (delta.addedCount > 0) {
      decisionEngine.recordHardwareDelta(delta);
    }
    reevaluateImmediateEvent(
      nextCount > prevCount
        ? 'external_display_hotplugged'
        : `display_${changeType}`
    );
  };

  screen.on('display-added', () => onDisplayChanged('added'));
  screen.on('display-removed', () => onDisplayChanged('removed'));
  screen.on('display-metrics-changed', () => onDisplayChanged('metrics_changed'));
}

function startBackgroundGuards() {
  // Real-time OS Sentinel + Local Decision Engine tick every 3 seconds
  if (sentinelTimer) clearInterval(sentinelTimer);
  sentinelTimer = setInterval(() => {
    runSentinelTick('periodic_scan').catch(() => {});
  }, SENTINEL_TICK_INTERVAL_MS);

  // Periodic OS clipboard wipe during active exams to block copy/paste leaks
  if (clipboardTimer) clearInterval(clipboardTimer);
  clipboardTimer = setInterval(() => {
    if (runtimeState.examActive) {
      try {
        const existingText = clipboard.readText();
        if (existingText && existingText.length > 0) {
          decisionEngine.recordClipboardAttempt('os_clipboard_nonempty_wiped');
          clipboard.clear();
          reevaluateImmediateEvent('clipboard_content_wiped');
        } else {
          clipboard.clear();
        }
      } catch {
        // Ignore platform clipboard lock errors
      }
    }
  }, CLIPBOARD_CLEAR_INTERVAL_MS);
}

function createKioskWindow() {
  Menu.setApplicationMenu(null);

  const isKiosk = !config.devWindow;
  runtimeState.kioskActive = isKiosk;

  mainWindow = new BrowserWindow({
    title: 'VeritasProctor Sentinel — Southern College Exam Kiosk',
    width: 1440,
    height: 900,
    kiosk: isKiosk,
    fullscreen: isKiosk,
    alwaysOnTop: isKiosk,
    frame: !isKiosk,
    minimizable: !isKiosk,
    maximizable: !isKiosk,
    closable: !isKiosk,
    autoHideMenuBar: true,
    backgroundColor: '#0F2342',
    webPreferences: {
      preload: path.join(__dirname, 'preload.js'),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
      devTools: false,
      spellcheck: false,
      webviewTag: false,
      allowRunningInsecureContent: false,
    },
  });

  // OS-level anti-screenshot / anti-screen-recording flag (Windows & macOS)
  try {
    mainWindow.setContentProtection(true);
    runtimeState.contentProtectionActive = true;
  } catch {
    runtimeState.contentProtectionActive = false;
  }

  if (isKiosk) {
    try {
      mainWindow.setAlwaysOnTop(true, 'screen-saver');
      mainWindow.setVisibleOnAllWorkspaces(true, { visibleOnFullScreen: true });
    } catch {
      // Non-fatal on Linux window managers without workspace pinning
    }
  }

  // Strictly block ALL popup windows / new-tab escape routes
  mainWindow.webContents.setWindowOpenHandler(() => {
    decisionEngine.recordBlockedShortcut('window_open_denied');
    reevaluateImmediateEvent('blocked_popup_window');
    return { action: 'deny' };
  });

  // Restrict top-level navigation strictly to Southern College exam origin allowlist
  mainWindow.webContents.on('will-navigate', (event, navigationUrl) => {
    if (!isOriginAllowed(navigationUrl)) {
      event.preventDefault();
      decisionEngine.recordBlockedShortcut('external_navigation_blocked');
      reevaluateImmediateEvent('blocked_external_navigation');
    }
  });

  // Restrict HTTP/JS redirects strictly to the allowed exam origin
  mainWindow.webContents.on('will-redirect', (event, redirectUrl) => {
    if (!isOriginAllowed(redirectUrl)) {
      event.preventDefault();
      decisionEngine.recordBlockedShortcut('external_redirect_blocked');
      reevaluateImmediateEvent('blocked_external_redirect');
    }
  });

  // Low-level keyboard interception feeding every blocked attempt into DesktopLocalDecisionEngine
  mainWindow.webContents.on('before-input-event', (event, input) => {
    if (input.type && input.type !== 'keyDown') return;

    const key = String(input.key || '').toLowerCase();
    const code = String(input.code || '');
    const ctrlOrMeta = Boolean(input.control || input.meta);

    const isDevToolsKey =
      key === 'f12' ||
      (ctrlOrMeta && input.shift && ['i', 'j', 'c'].includes(key)) ||
      (input.meta && input.alt && ['i', 'j', 'c'].includes(key)) ||
      (ctrlOrMeta && key === 'u');

    const isPrintScreen = key === 'printscreen' || code === 'PrintScreen';

    const isMacScreenshot =
      input.meta &&
      input.shift &&
      (['3', '4', '5', '#', '$', '%'].includes(key) ||
        ['Digit3', 'Digit4', 'Digit5'].includes(code));

    const isPrintPage = ctrlOrMeta && key === 'p';

    const isEscapeClose =
      runtimeState.examActive &&
      ((input.alt && key === 'f4') ||
        (input.meta && key === 'q') ||
        (ctrlOrMeta && key === 'w') ||
        (input.alt && key === 'tab'));

    const isClipboardShortcut =
      runtimeState.examActive &&
      ctrlOrMeta &&
      !input.shift &&
      !input.alt &&
      ['c', 'v', 'x'].includes(key);

    if (isDevToolsKey || isPrintScreen || isMacScreenshot || isPrintPage || isEscapeClose) {
      event.preventDefault();
      const label = isPrintScreen
        ? 'PrintScreen'
        : isMacScreenshot
        ? `Cmd+Shift+${code.replace('Digit', '') || key}`
        : isPrintPage
        ? 'Ctrl/Cmd+P'
        : isEscapeClose
        ? input.alt && key === 'f4'
          ? 'Alt+F4'
          : input.alt && key === 'tab'
          ? 'Alt+Tab'
          : `Escape+${key.toUpperCase()}`
        : `DevTools:${key || code}`;
      decisionEngine.recordBlockedShortcut(label);
      reevaluateImmediateEvent(`input_blocked:${label}`);
      return;
    }

    if (isClipboardShortcut) {
      event.preventDefault();
      decisionEngine.recordClipboardAttempt(`shortcut:${key.toUpperCase()}`);
      reevaluateImmediateEvent(`clipboard_blocked:${key.toUpperCase()}`);
    }
  });

  // Prevent window close while an exam session is actively locked
  mainWindow.on('close', (event) => {
    if (runtimeState.examActive && !runtimeState.allowExit) {
      event.preventDefault();
      decisionEngine.recordBlockedShortcut('window_close_attempt');
      reevaluateImmediateEvent('kiosk_close_blocked');
    }
  });

  mainWindow.on('blur', () => {
    if (runtimeState.examActive) {
      runtimeState.foregroundHijackCount += 1;
      decisionEngine.recordFocusHijack('kiosk_window_blur');
      reevaluateImmediateEvent('kiosk_window_blur');
      if (runtimeState.kioskActive && !mainWindow.isDestroyed()) {
        // Reclaim focus immediately in strict kiosk mode
        mainWindow.focus();
      }
    }
  });

  mainWindow.webContents.on('did-finish-load', () => {
    runPreFlightSecurityAudit({
      expectedHostOrTitle: runtimeState.examUrl,
      displayCount: runtimeState.displayCount,
      allowVm: runtimeState.allowVm,
      selfPid: process.pid,
    })
      .then((audit) => {
        runtimeState.lastPreFlightAudit = audit;
        runtimeState.lastStealthOverlayScan = audit.stealthOverlayScan || null;
        runtimeState.lastLoopbackLlmProbe = audit.loopbackLlmProbe || null;
        return runSentinelTick('initial_load');
      })
      .catch(() => {
        runSentinelTick('initial_load').catch(() => {});
      });
  });

  mainWindow.loadURL(runtimeState.examUrl);
}

// ============================================================================
// Secure IPC Handlers
// ============================================================================
ipcMain.handle('veritas:get-attestation', async (_event, options = {}) => {
  if (options?.sessionId) runtimeState.sessionId = options.sessionId;
  if (options?.examUrl) runtimeState.examUrl = options.examUrl;
  captureDisplayTopology();
  if (!runtimeState.lastScan || !runtimeState.lastDecision) {
    await runSentinelTick('attestation_request');
  }
  return refreshAttestation();
});

ipcMain.handle('veritas:request-process-scan', async () => {
  return runSentinelTick('on_demand_scan');
});

ipcMain.handle('veritas:run-preflight-audit', async (_event, options = {}) => {
  captureDisplayTopology();
  const audit = await runPreFlightSecurityAudit({
    expectedHostOrTitle: options?.expectedHostOrTitle || runtimeState.examUrl || 'VeritasProctor',
    displayCount: runtimeState.displayCount,
    excludePorts: Array.isArray(options?.excludePorts) ? options.excludePorts : [],
    allowVm: options?.allowVm !== undefined ? Boolean(options.allowVm) : runtimeState.allowVm,
    selfPid: process.pid,
  });
  runtimeState.lastPreFlightAudit = audit;
  runtimeState.lastScan = audit.processScan;
  runtimeState.lastPortScan = audit.portScan;
  runtimeState.lastForegroundCheck = audit.foregroundCheck;
  runtimeState.lastStealthOverlayScan = audit.stealthOverlayScan || null;
  runtimeState.lastLoopbackLlmProbe = audit.loopbackLlmProbe || null;

  runtimeState.lastDecision = decisionEngine.evaluateTick({
    processScan: audit.processScan,
    portScan: audit.portScan,
    stealthOverlayScan: audit.stealthOverlayScan,
    loopbackLlmProbe: audit.loopbackLlmProbe,
    vmCheck: audit.vmCheck,
    displayCount: runtimeState.displayCount,
    baselineDisplayCount: runtimeState.baselineDisplayCount,
    foregroundCheck: audit.foregroundCheck,
    hardwareDelta: runtimeState.lastHardwareDelta,
    pageRiskHint: runtimeState.pageRiskHint,
  });

  pushSentinelUpdate('preflight_audit');
  return audit;
});

ipcMain.handle('veritas:get-local-decision', async () => {
  if (!runtimeState.lastDecision) {
    await runSentinelTick('decision_request');
  }
  return runtimeState.lastDecision || decisionEngine.getLastDecision();
});

ipcMain.handle('veritas:set-exam-context', async (_event, context = {}) => {
  runtimeState.sessionId = context?.sessionId ?? runtimeState.sessionId;
  const wasActive = runtimeState.examActive;
  runtimeState.examActive = Boolean(context?.examActive);
  if (context?.examUrl) {
    runtimeState.examUrl = context.examUrl;
    try {
      runtimeState.allowedOrigin = new URL(context.examUrl).origin;
    } catch {
      // Retain existing allowedOrigin on malformed input
    }
  }
  if (Number.isFinite(Number(context?.pageRiskHint))) {
    runtimeState.pageRiskHint = Number(context.pageRiskHint);
  }
  if (runtimeState.examActive && !wasActive) {
    const displays = captureDisplayTopology();
    runtimeState.baselineDisplayCount = displays;
    decisionEngine.setBaselineDisplayCount(displays);
    runtimeState.allowExit = false;
  }
  if (!runtimeState.examActive) {
    runtimeState.allowExit = true;
  }
  const attestation = refreshAttestation();
  return {
    ok: true,
    examActive: runtimeState.examActive,
    localDecision: runtimeState.lastDecision,
    attestation,
  };
});

ipcMain.handle('veritas:exit-kiosk', async (_event, options = {}) => {
  runtimeState.examActive = false;
  runtimeState.allowExit = true;
  runtimeState.kioskActive = false;

  if (mainWindow && !mainWindow.isDestroyed()) {
    try {
      mainWindow.setKiosk(false);
      mainWindow.setAlwaysOnTop(false);
      mainWindow.setClosable(true);
    } catch {
      // Proceed to quit cleanly
    }
  }

  setTimeout(() => {
    app.quit();
  }, 150);

  return { ok: true, reason: options?.reason || 'kiosk_exited' };
});

// ============================================================================
// Electron Application Lifecycle
// ============================================================================
const gotSingleInstanceLock = app.requestSingleInstanceLock();
if (!gotSingleInstanceLock) {
  app.quit();
} else {
  app.on('second-instance', () => {
    if (mainWindow && !mainWindow.isDestroyed()) {
      if (mainWindow.isMinimized()) mainWindow.restore();
      mainWindow.focus();
    }
  });

  app.whenReady().then(() => {
    decisionEngine.initOnnxAccelerator().catch(() => {});
    configureAttestationHeaderInjection();
    attachDisplayWatchers();
    createKioskWindow();
    registerLockdownShortcuts();
    startBackgroundGuards();
  });

  app.on('will-quit', () => {
    globalShortcut.unregisterAll();
    if (sentinelTimer) clearInterval(sentinelTimer);
    if (clipboardTimer) clearInterval(clipboardTimer);
  });

  app.on('window-all-closed', () => {
    if (runtimeState.allowExit || !runtimeState.examActive) {
      app.quit();
    }
  });
}
