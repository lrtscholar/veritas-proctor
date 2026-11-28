/**
 * VeritasProctor Sentinel Desktop — Electron Kiosk & OS Lockdown Launcher
 * ============================================================================
 * Institution: Southern College — School of Business (MBA Proctored Suite)
 * Version:     4.0.0
 *
 * Parity with ProctorU Guardian + Respondus LockDown Browser + ExamSoft Examplify:
 * - Fullscreen kiosk BrowserWindow (`kiosk: true`, `alwaysOnTop: true`,
 *   `contextIsolation: true`, `nodeIntegration: false`, `devTools: false`).
 * - OS-level anti-screenshot / anti-screen-capture flag (`win.setContentProtection(true)`).
 * - Keyboard escape & DevTools interception (`F12`, `Ctrl+Shift+I`, `Alt+F4`,
 *   `PrintScreen`, `Cmd+Option+I`, `Cmd+Q` during active exam).
 * - Real-time multi-monitor & hot-plug HDMI detection via `screen.getAllDisplays()`.
 * - Periodic OS clipboard wipe (`clipboard.clear()`) while an exam is active.
 * - Cryptographic `X-Veritas-Desktop-Attestation` HTTP header injection for
 *   requests targeting the Southern College VeritasProctor origin.
 * - 5-second background OS process sentinel (`osSentinel.scanRunningProcesses()`)
 *   pushing structured telemetry over IPC to the exam window.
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
  detectVmEnvironment,
  scanRunningProcesses,
} from './osSentinel.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PROCESS_SCAN_INTERVAL_MS = 5000;
const CLIPBOARD_CLEAR_INTERVAL_MS = 2000;

function parseCliArgs(argv) {
  let targetUrl = process.env.VERITAS_EXAM_URL || 'http://localhost:5173';
  let sessionId = process.env.VERITAS_SESSION_ID || null;
  let devWindow = false;

  for (const arg of argv) {
    if (arg.startsWith('--url=')) {
      targetUrl = arg.slice('--url='.length).trim();
    } else if (arg.startsWith('--session=')) {
      sessionId = arg.slice('--session='.length).trim();
    } else if (arg === '--dev-window') {
      devWindow = true;
    }
  }

  let parsedOrigin = null;
  try {
    parsedOrigin = new URL(targetUrl).origin;
  } catch {
    targetUrl = 'http://localhost:5173';
    parsedOrigin = 'http://localhost:5173';
  }

  return { targetUrl, parsedOrigin, sessionId, devWindow };
}

const config = parseCliArgs(process.argv.slice(1));

let mainWindow = null;
let processScanTimer = null;
let clipboardTimer = null;

const runtimeState = {
  sessionId: config.sessionId,
  examUrl: config.targetUrl,
  allowedOrigin: config.parsedOrigin,
  examActive: true,
  allowExit: false,
  kioskActive: !config.devWindow,
  contentProtectionActive: false,
  displayCount: 1,
  displays: [],
  vmInfo: detectVmEnvironment(),
  lastScan: null,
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
      id: d.id,
      label: d.label || 'Display',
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

function refreshAttestation() {
  const attestation = createDesktopAttestation({
    sessionId: runtimeState.sessionId,
    examUrl: runtimeState.examUrl,
    processFindings: runtimeState.lastScan?.findings || [],
    displayCount: runtimeState.displayCount,
    kioskActive: runtimeState.kioskActive,
    contentProtectionActive: runtimeState.contentProtectionActive,
    vmInfo: runtimeState.vmInfo,
  });
  runtimeState.lastAttestation = attestation;
  runtimeState.lastAttestationHeader = encodeHeaderToken(attestation);
  return attestation;
}

function pushSentinelUpdate(reason = 'periodic_scan') {
  if (!mainWindow || mainWindow.isDestroyed()) return;
  const attestation = refreshAttestation();

  mainWindow.webContents.send('veritas:sentinel-update', {
    reason,
    agentVersion: AGENT_VERSION,
    platform: process.platform,
    timestamp: new Date().toISOString(),
    kioskActive: runtimeState.kioskActive,
    contentProtectionActive: runtimeState.contentProtectionActive,
    displayCount: runtimeState.displayCount,
    displays: runtimeState.displays,
    multiMonitorDetected: runtimeState.displayCount > 1,
    vmEnvironment: runtimeState.vmInfo,
    processScan: runtimeState.lastScan,
    attestation,
  });
}

async function runProcessAudit(reason = 'periodic_scan') {
  captureDisplayTopology();
  runtimeState.lastScan = await scanRunningProcesses();
  const attestation = refreshAttestation();
  pushSentinelUpdate(reason);
  return {
    processScan: runtimeState.lastScan,
    vmEnvironment: runtimeState.vmInfo,
    displayCount: runtimeState.displayCount,
    attestation,
  };
}

function isOriginAllowed(rawUrl) {
  try {
    const u = new URL(rawUrl);
    if (u.origin === runtimeState.allowedOrigin) return true;
    // Also allow local VeritasProctor API port during localhost development
    if (
      (u.hostname === 'localhost' || u.hostname === '127.0.0.1') &&
      (runtimeState.allowedOrigin.includes('localhost') ||
        runtimeState.allowedOrigin.includes('127.0.0.1'))
    ) {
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
  ];

  for (const accel of blockedAccelerators) {
    try {
      globalShortcut.register(accel, () => {
        // Intentionally swallowed to enforce exam lockdown
        pushSentinelUpdate(`shortcut_blocked:${accel}`);
      });
    } catch {
      // Some OS window managers reserve PrintScreen; handled via contentProtection
    }
  }
}

function attachDisplayWatchers() {
  captureDisplayTopology();

  const onDisplayChanged = (changeType) => {
    const prevCount = runtimeState.displayCount;
    const nextCount = captureDisplayTopology();
    pushSentinelUpdate(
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
  // Periodic OS process threat scan every 5 seconds
  if (processScanTimer) clearInterval(processScanTimer);
  processScanTimer = setInterval(() => {
    runProcessAudit('periodic_scan').catch(() => {});
  }, PROCESS_SCAN_INTERVAL_MS);

  // Periodic OS clipboard wipe during active exams to block copy/paste leaks
  if (clipboardTimer) clearInterval(clipboardTimer);
  clipboardTimer = setInterval(() => {
    if (runtimeState.examActive) {
      try {
        clipboard.clear();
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

  // Block popup windows / external escape routes
  mainWindow.webContents.setWindowOpenHandler(() => ({ action: 'deny' }));

  // Restrict top-level navigation strictly to Southern College VeritasProctor origin
  mainWindow.webContents.on('will-navigate', (event, navigationUrl) => {
    if (!isOriginAllowed(navigationUrl)) {
      event.preventDefault();
      pushSentinelUpdate('blocked_external_navigation');
    }
  });

  // Intercept DevTools, PrintScreen, and Alt+F4 / Cmd+Q escape sequences
  mainWindow.webContents.on('before-input-event', (event, input) => {
    const key = String(input.key || '').toLowerCase();
    const ctrlOrMeta = Boolean(input.control || input.meta);

    const isDevToolsKey =
      key === 'f12' ||
      (ctrlOrMeta && input.shift && ['i', 'j', 'c'].includes(key)) ||
      (input.meta && input.alt && ['i', 'j', 'c'].includes(key)) ||
      (ctrlOrMeta && key === 'u');

    const isPrintScreen = key === 'printscreen' || input.code === 'PrintScreen';

    const isEscapeClose =
      runtimeState.examActive &&
      ((input.alt && key === 'f4') ||
        (input.meta && key === 'q') ||
        (ctrlOrMeta && key === 'w'));

    if (isDevToolsKey || isPrintScreen || isEscapeClose) {
      event.preventDefault();
      pushSentinelUpdate(`input_blocked:${key || input.code}`);
    }
  });

  // Prevent window close while an exam session is actively locked
  mainWindow.on('close', (event) => {
    if (runtimeState.examActive && !runtimeState.allowExit) {
      event.preventDefault();
      pushSentinelUpdate('kiosk_close_blocked');
    }
  });

  mainWindow.on('blur', () => {
    if (runtimeState.examActive) {
      pushSentinelUpdate('kiosk_window_blur');
      if (runtimeState.kioskActive && !mainWindow.isDestroyed()) {
        // Reclaim focus immediately in strict kiosk mode
        mainWindow.focus();
      }
    }
  });

  mainWindow.webContents.on('did-finish-load', () => {
    runProcessAudit('initial_load').catch(() => {});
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
  if (!runtimeState.lastScan) {
    runtimeState.lastScan = await scanRunningProcesses();
  }
  return refreshAttestation();
});

ipcMain.handle('veritas:request-process-scan', async () => {
  return runProcessAudit('on_demand_scan');
});

ipcMain.handle('veritas:set-exam-context', async (_event, context = {}) => {
  runtimeState.sessionId = context?.sessionId ?? runtimeState.sessionId;
  runtimeState.examActive = Boolean(context?.examActive);
  if (context?.examUrl) {
    runtimeState.examUrl = context.examUrl;
  }
  if (!runtimeState.examActive) {
    runtimeState.allowExit = true;
  }
  const attestation = refreshAttestation();
  return { ok: true, examActive: runtimeState.examActive, attestation };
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
    configureAttestationHeaderInjection();
    attachDisplayWatchers();
    createKioskWindow();
    registerLockdownShortcuts();
    startBackgroundGuards();
  });

  app.on('will-quit', () => {
    globalShortcut.unregisterAll();
    if (processScanTimer) clearInterval(processScanTimer);
    if (clipboardTimer) clearInterval(clipboardTimer);
  });

  app.on('window-all-closed', () => {
    if (runtimeState.allowExit || !runtimeState.examActive) {
      app.quit();
    }
  });
}
