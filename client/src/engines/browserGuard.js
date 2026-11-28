/**
 * VeritasProctor — Browser, System, Behavioral & Anti-Overlay Integrity Guard
 * ============================================================================
 * Implements pre-exam system diagnostics, continuous lockdown monitoring,
 * keystroke cadence biometrics, and behavioral anti-overlay detection:
 *   - Virtual camera detection (`VIRTUAL_CAMERA_PATTERNS`: OBS, ManyCam, DroidCam, Snap, etc.)
 *   - Multi-monitor check (`window.screen.isExtended`)
 *   - WebGL VM / software renderer check (SwiftShader, VMware, VirtualBox, llvmpipe, QEMU)
 *   - Safe Exam Browser (SEB) detection & camera/mic/fullscreen readiness checks
 *   - Continuous lockdown listeners: `visibilitychange`, `window.blur`, `fullscreenchange`,
 *     clipboard (`copy`/`cut`/`paste`), `contextmenu`, DevTools shortcuts & viewport-delta
 *     heuristic, `PrintScreen`, and synthetic bot input (`event.isTrusted === false`)
 *   - Optional Screen Share Guard (`getDisplayMedia` surface verification + `ended` tamper alert)
 *   - Answer-timing anomaly evaluator (`evaluateAnswerLatency`)
 *   - `KeystrokeBiometricTracker`: dwell/flight cadence biometrics detecting zero-variance
 *     scripted typing, <15ms burst paste-emulation across >10 keys, and untrusted synthetic keys
 *   - `GazeDomOverlayDetector`: behavioral defense against `WDA_EXCLUDEFROMCAPTURE` invisible
 *     AI overlays (Cluely, Interview Coder, etc.) correlating off-DOM corner gaze fixations,
 *     pointer/scroll idleness, and post-fixation rapid answer selection
 */

import { VIRTUAL_CAMERA_PATTERNS } from '../../../shared/constants.js';

const VM_RENDERER_PATTERNS = [
  /swiftshader/i,
  /vmware/i,
  /virtualbox/i,
  /vbox/i,
  /llvmpipe/i,
  /softpipe/i,
  /parallels/i,
  /qemu/i,
  /hyper-v/i,
  /microsoft\s*basic\s*render/i,
  /mesa\s*offscreen/i,
];

const EXAM_CONTENT_SELECTORS = '.exam-question-card, .question-panel, .question-card, main';

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function clamp01(v) {
  if (!Number.isFinite(v)) return 0;
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function computeStats(values) {
  const n = values.length;
  if (n === 0) {
    return { count: 0, mean: 0, std: 0, cv: 0, min: 0, max: 0 };
  }
  let sum = 0;
  let min = Infinity;
  let max = -Infinity;
  for (let i = 0; i < n; i += 1) {
    const v = values[i];
    sum += v;
    if (v < min) min = v;
    if (v > max) max = v;
  }
  const mean = sum / n;
  let varSum = 0;
  for (let i = 0; i < n; i += 1) {
    const d = values[i] - mean;
    varSum += d * d;
  }
  const std = Math.sqrt(varSum / n);
  const cv = mean > 1e-6 ? std / mean : 0;
  return { count: n, mean, std, cv, min, max };
}

function getWebGLInfo() {
  try {
    if (typeof document === 'undefined') {
      return { vendor: 'unavailable', renderer: 'unavailable', vmRendererDetected: false };
    }
    const canvas = document.createElement('canvas');
    const gl = canvas.getContext('webgl') || canvas.getContext('experimental-webgl');
    if (!gl) {
      return { vendor: 'none', renderer: 'none', vmRendererDetected: false };
    }
    const debugExt = gl.getExtension('WEBGL_debug_renderer_info');
    const vendor = debugExt
      ? String(gl.getParameter(debugExt.UNMASKED_VENDOR_WEBGL) || '')
      : String(gl.getParameter(gl.VENDOR) || '');
    const renderer = debugExt
      ? String(gl.getParameter(debugExt.UNMASKED_RENDERER_WEBGL) || '')
      : String(gl.getParameter(gl.RENDERER) || '');

    const vmRendererDetected = VM_RENDERER_PATTERNS.some(
      (rx) => rx.test(renderer) || rx.test(vendor)
    );

    return { vendor, renderer, vmRendererDetected };
  } catch {
    return { vendor: 'restricted', renderer: 'restricted', vmRendererDetected: false };
  }
}

async function queryPermissionState(name) {
  try {
    if (!navigator?.permissions?.query) return 'unknown';
    const res = await navigator.permissions.query({ name });
    return res?.state || 'unknown';
  } catch {
    return 'unknown';
  }
}

/**
 * Lightweight probe for VeritasProctor companion lockdown agents:
 *   1. Electron Desktop Sentinel Kiosk (`window.__VERITAS_DESKTOP_AGENT__`)
 *   2. Chrome MV3 Browser Guard Extension (`window.postMessage` ping with 300ms timeout)
 *
 * @param {number} [timeoutMs=300]
 * @returns {Promise<{
 *   extensionDetected: boolean,
 *   extensionVersion: string | null,
 *   desktopAgentDetected: boolean,
 *   desktopAgentVersion: string | null
 * }>}
 */
export async function detectCompanionAgents(timeoutMs = 300) {
  if (typeof window === 'undefined') {
    return {
      extensionDetected: false,
      extensionVersion: null,
      desktopAgentDetected: false,
      desktopAgentVersion: null,
    };
  }

  const desktopAgent = window.__VERITAS_DESKTOP_AGENT__;
  const desktopAgentDetected = Boolean(desktopAgent);
  const desktopAgentVersion =
    desktopAgent && typeof desktopAgent === 'object'
      ? desktopAgent.version || desktopAgent.agentVersion || null
      : null;

  // Immediate hit if the MV3 content script already injected a marker object
  if (window.__VERITAS_BROWSER_GUARD_EXT__) {
    const ext = window.__VERITAS_BROWSER_GUARD_EXT__;
    return {
      extensionDetected: true,
      extensionVersion: typeof ext === 'object' ? ext.version || ext.extensionVersion || null : null,
      desktopAgentDetected,
      desktopAgentVersion,
    };
  }

  if (typeof window.addEventListener !== 'function' || typeof window.postMessage !== 'function') {
    return {
      extensionDetected: false,
      extensionVersion: null,
      desktopAgentDetected,
      desktopAgentVersion,
    };
  }

  const waitMs = Math.max(0, Number(timeoutMs) || 300);

  return new Promise((resolve) => {
    let settled = false;
    let timer = null;

    const finish = (extensionDetected, extensionVersion = null) => {
      if (settled) return;
      settled = true;
      if (timer) clearTimeout(timer);
      try {
        window.removeEventListener('message', onMessage);
      } catch {
        // Ignore
      }
      resolve({
        extensionDetected: Boolean(extensionDetected),
        extensionVersion,
        desktopAgentDetected,
        desktopAgentVersion,
      });
    };

    const onMessage = (ev) => {
      const data = ev?.data;
      if (!data || typeof data !== 'object') return;
      if (data.source !== 'veritas-browser-guard-ext') return;
      const version =
        data.extensionVersion ||
        data.version ||
        data.payload?.extensionVersion ||
        data.payload?.version ||
        null;
      finish(true, version ? String(version) : null);
    };

    window.addEventListener('message', onMessage);
    timer = setTimeout(() => finish(false, null), waitMs);

    try {
      window.postMessage(
        { source: 'veritas-proctor-page', type: 'VERITAS_EXT_PING', ts: Date.now() },
        '*'
      );
    } catch {
      finish(false, null);
    }
  });
}

/**
 * Runs comprehensive pre-exam hardware, virtual camera, multi-monitor, WebGL VM,
 * permissions, companion agent, and Safe Exam Browser diagnostics.
 */
export async function runEnvironmentDiagnostics() {
  if (typeof window === 'undefined') {
    return {
      overallStatus: 'pass',
      environmentSpoofFlag: 0,
      cameras: [],
      microphones: [],
      virtualCameras: [],
      virtualCameraDetected: false,
      multiMonitorDetected: false,
      vmRendererDetected: false,
      safeExamBrowserDetected: false,
      extensionDetected: false,
      desktopAgentDetected: false,
      companionAgents: {
        extensionDetected: false,
        extensionVersion: null,
        desktopAgentDetected: false,
        desktopAgentVersion: null,
      },
      fullscreenSupported: false,
      screenShareSupported: false,
      permissions: { camera: 'unknown', microphone: 'unknown' },
      webgl: { vendor: 'node', renderer: 'node' },
      checks: [],
    };
  }

  let devices = [];
  try {
    if (navigator?.mediaDevices?.enumerateDevices) {
      devices = await navigator.mediaDevices.enumerateDevices();
    }
  } catch {
    devices = [];
  }

  const cameras = devices
    .filter((d) => d.kind === 'videoinput')
    .map((d) => ({ deviceId: d.deviceId, label: d.label || 'Camera Device' }));
  const microphones = devices
    .filter((d) => d.kind === 'audioinput')
    .map((d) => ({ deviceId: d.deviceId, label: d.label || 'Microphone Device' }));

  const virtualCameras = cameras.filter((cam) =>
    VIRTUAL_CAMERA_PATTERNS.some((rx) => rx.test(cam.label))
  );
  const virtualCameraDetected = virtualCameras.length > 0;

  const screenObj = window.screen || {};
  const multiMonitorDetected = Boolean(screenObj.isExtended === true);

  const webgl = getWebGLInfo();
  const vmRendererDetected = Boolean(webgl.vmRendererDetected);

  const ua = navigator?.userAgent || '';
  const safeExamBrowserDetected =
    /SEB|SafeExamBrowser/i.test(ua) || Boolean(window.SafeExamBrowser);

  const docEl = document.documentElement;
  const fullscreenSupported = Boolean(
    docEl?.requestFullscreen ||
      docEl?.webkitRequestFullscreen ||
      docEl?.mozRequestFullScreen ||
      docEl?.msRequestFullscreen
  );
  const screenShareSupported = Boolean(navigator?.mediaDevices?.getDisplayMedia);

  const [cameraPerm, micPerm, companionAgents] = await Promise.all([
    queryPermissionState('camera'),
    queryPermissionState('microphone'),
    detectCompanionAgents(300),
  ]);

  const extensionDetected = Boolean(companionAgents.extensionDetected);
  const desktopAgentDetected = Boolean(companionAgents.desktopAgentDetected);

  const checks = [
    {
      id: 'camera',
      label: 'Primary Webcam Hardware',
      status: cameras.length > 0 ? 'pass' : 'fail',
      detail: cameras.length > 0 ? `${cameras.length} camera(s) detected` : 'No webcam detected',
    },
    {
      id: 'microphone',
      label: 'Microphone Audio Input',
      status: microphones.length > 0 ? 'pass' : 'warning',
      detail:
        microphones.length > 0
          ? `${microphones.length} microphone(s) detected`
          : 'No microphone detected',
    },
    {
      id: 'virtual_camera',
      label: 'Virtual Camera / Video Injection Check',
      status: virtualCameraDetected ? 'flagged' : 'pass',
      detail: virtualCameraDetected
        ? `Suspicious virtual camera detected: ${virtualCameras.map((c) => c.label).join(', ')}`
        : 'No virtual camera drivers detected',
    },
    {
      id: 'multi_monitor',
      label: 'Single-Display Verification',
      status: multiMonitorDetected ? 'flagged' : 'pass',
      detail: multiMonitorDetected
        ? 'Extended multi-monitor desktop detected (screen.isExtended = true)'
        : 'Single active display confirmed',
    },
    {
      id: 'vm_renderer',
      label: 'GPU / Virtual Machine Renderer Check',
      status: vmRendererDetected ? 'warning' : 'pass',
      detail: vmRendererDetected
        ? `Software/VM WebGL renderer detected (${webgl.renderer})`
        : `Hardware GPU verified (${webgl.renderer || 'WebGL active'})`,
    },
    {
      id: 'fullscreen',
      label: 'Browser Lockdown & Fullscreen API',
      status: fullscreenSupported ? 'pass' : 'warning',
      detail: safeExamBrowserDetected
        ? 'Safe Exam Browser (SEB) environment detected'
        : fullscreenSupported
        ? 'Fullscreen lockdown API ready'
        : 'Fullscreen API restricted by browser',
    },
    {
      id: 'companion_agents',
      label: 'Browser Extension / Desktop Sentinel Bridge',
      status: 'pass',
      detail:
        desktopAgentDetected && extensionDetected
          ? 'Desktop Sentinel & Chrome MV3 Guard attested'
          : desktopAgentDetected
          ? `Desktop Sentinel attested${companionAgents.desktopAgentVersion ? ` (v${companionAgents.desktopAgentVersion})` : ''}`
          : extensionDetected
          ? `Chrome MV3 Browser Guard attested${companionAgents.extensionVersion ? ` (v${companionAgents.extensionVersion})` : ''}`
          : 'Browser-native WebGuard active (optional extension/sentinel not installed)',
    },
  ];

  const environmentSpoofFlag =
    virtualCameraDetected || multiMonitorDetected || vmRendererDetected ? 1 : 0;

  let overallStatus = 'pass';
  if (virtualCameraDetected || multiMonitorDetected || cameras.length === 0) {
    overallStatus = 'flagged';
  } else if (vmRendererDetected || microphones.length === 0 || !fullscreenSupported) {
    overallStatus = 'warning';
  }

  return {
    overallStatus,
    environmentSpoofFlag,
    cameras,
    microphones,
    virtualCameras,
    virtualCameraDetected,
    multiMonitorDetected,
    vmRendererDetected,
    safeExamBrowserDetected,
    extensionDetected,
    desktopAgentDetected,
    companionAgents,
    fullscreenSupported,
    screenShareSupported,
    permissions: { camera: cameraPerm, microphone: micPerm },
    webgl: { vendor: webgl.vendor, renderer: webgl.renderer },
    userAgent: ua,
    viewport: {
      width: window.innerWidth,
      height: window.innerHeight,
      screenWidth: screenObj.width || 0,
      screenHeight: screenObj.height || 0,
      devicePixelRatio: window.devicePixelRatio || 1,
    },
    checks,
    timestamp: new Date().toISOString(),
  };
}

/**
 * Evaluates whether an answer was submitted implausibly fast relative to
 * question text complexity (e.g., burst-answering from an external cheat sheet or AI).
 */
export function evaluateAnswerLatency(dwellMs, questionWordCount = 35) {
  const safeDwell = Math.max(0, Number(dwellMs) || 0);
  const words = Math.max(8, Number(questionWordCount) || 35);
  // Graduate MBA reading + comprehension lower bound (~520 WPM upper reading ceiling)
  const expectedMinMs = Math.max(3500, Math.round(words * 115));

  if (safeDwell >= expectedMinMs) {
    return {
      anomalyScore: 0,
      flagged: false,
      severity: 'info',
      dwellMs: safeDwell,
      expectedMinMs,
      reason: 'Normal reading and response latency.',
    };
  }

  const ratio = safeDwell / expectedMinMs;
  const anomalyScore = Number(clamp01(1 - ratio).toFixed(3));
  const flagged = safeDwell < 4000 || anomalyScore >= 0.62;
  const severity = safeDwell < 2200 ? 'high' : flagged ? 'medium' : 'low';

  return {
    anomalyScore,
    flagged,
    severity,
    dwellMs: safeDwell,
    expectedMinMs,
    reason: flagged
      ? `Answer submitted in ${(safeDwell / 1000).toFixed(1)}s for a ${words}-word MBA question (minimum expected ~${(expectedMinMs / 1000).toFixed(1)}s).`
      : 'Slightly brisk response time.',
  };
}

/* ============================================================================
 * KEYSTROKE BIOMETRIC TRACKER
 * ============================================================================ */

/**
 * Tracks keydown/keyup dwell times (ms held) and flight times (ms between keystrokes)
 * during honor-pledge typing, scratchpad notes, and keyboard navigation.
 *
 * Computes `keystrokeAnomalyScore` (`0..1`) detecting:
 *   1. Synthetic programmatic inputs (`event.isTrusted === false`)
 *   2. Inhumanly fast burst paste-emulation (`< 15 ms` flight times across `> 10` keys)
 *   3. Automated/scripted zero-variance typing cadence (unnatural sub-5ms rhythmic jitter)
 */
export class KeystrokeBiometricTracker {
  constructor(options = {}) {
    this.maxHistory = options.maxHistory || 120;
    this.burstFlightThresholdMs = options.burstFlightThresholdMs ?? 15;
    this.burstMinKeys = options.burstMinKeys ?? 10;
    this.minSamplesForVariance = options.minSamplesForVariance ?? 8;
    this.maxFlightPauseMs = options.maxFlightPauseMs ?? 5000;
    this.maxDwellMs = options.maxDwellMs ?? 2000;
    this.onAnomaly = typeof options.onAnomaly === 'function' ? options.onAnomaly : null;
    this.reset();
  }

  reset() {
    this.dwellTimes = [];
    this.flightTimes = [];
    this._activeKeys = new Map();
    this._lastKeyDownAt = null;
    this.totalKeystrokes = 0;
    this.syntheticKeystrokes = 0;
    this.fastFlightCount = 0;
    this._currentBurstStreak = 0;
    this.maxBurstStreak = 0;
    this.keystrokeAnomalyScore = 0;
    this._lastEvaluation = this._buildEvaluation();
  }

  recordKeyDown(evOrData = {}, now = undefined) {
    if (evOrData?.repeat) {
      return this._lastEvaluation;
    }

    const ts =
      now !== undefined
        ? Number(now)
        : Number.isFinite(evOrData?.timestamp)
        ? Number(evOrData.timestamp)
        : Date.now();
    const keyId = String(evOrData?.code || evOrData?.key || 'unknown');

    this.totalKeystrokes += 1;

    if (evOrData && evOrData.isTrusted === false) {
      this.syntheticKeystrokes += 1;
    }

    if (this._lastKeyDownAt !== null) {
      const flightMs = ts - this._lastKeyDownAt;
      if (flightMs >= 0 && flightMs <= this.maxFlightPauseMs) {
        this.flightTimes.push(flightMs);
        if (this.flightTimes.length > this.maxHistory) {
          this.flightTimes.shift();
        }
        if (flightMs < this.burstFlightThresholdMs) {
          this.fastFlightCount += 1;
          this._currentBurstStreak += 1;
          if (this._currentBurstStreak > this.maxBurstStreak) {
            this.maxBurstStreak = this._currentBurstStreak;
          }
        } else {
          this._currentBurstStreak = 0;
        }
      } else if (flightMs > this.maxFlightPauseMs) {
        this._currentBurstStreak = 0;
      }
    }

    this._lastKeyDownAt = ts;
    if (!this._activeKeys.has(keyId)) {
      this._activeKeys.set(keyId, ts);
    }

    return this._recompute();
  }

  recordKeyUp(evOrData = {}, now = undefined) {
    const ts =
      now !== undefined
        ? Number(now)
        : Number.isFinite(evOrData?.timestamp)
        ? Number(evOrData.timestamp)
        : Date.now();
    const keyId = String(evOrData?.code || evOrData?.key || 'unknown');

    if (evOrData && evOrData.isTrusted === false) {
      this.syntheticKeystrokes += 1;
    }

    const downTs = this._activeKeys.get(keyId);
    if (downTs !== undefined) {
      this._activeKeys.delete(keyId);
      const dwellMs = ts - downTs;
      if (dwellMs >= 0 && dwellMs <= this.maxDwellMs) {
        this.dwellTimes.push(dwellMs);
        if (this.dwellTimes.length > this.maxHistory) {
          this.dwellTimes.shift();
        }
      }
    }

    return this._recompute();
  }

  _buildEvaluation() {
    const dwellStats = computeStats(this.dwellTimes);
    const flightStats = computeStats(this.flightTimes);
    const reasons = [];

    // 1. Untrusted / synthetic input check (DOM event.isTrusted === false)
    let syntheticScore = 0;
    if (this.syntheticKeystrokes > 0) {
      syntheticScore = this.syntheticKeystrokes >= 2 ? 0.98 : 0.88;
      reasons.push('synthetic_untrusted_input');
    }

    // 2. Burst paste-emulation check (<15ms flight times across >10 keys)
    const recentFastFlights = this.flightTimes.filter(
      (ms) => ms < this.burstFlightThresholdMs
    ).length;
    const effectiveBurst = Math.max(this.maxBurstStreak, recentFastFlights);
    let burstScore = 0;
    if (effectiveBurst > this.burstMinKeys) {
      // > 10 ultra-fast keys: immediate high anomaly (0.86 .. 1.0)
      burstScore = clamp01(0.86 + Math.min(0.14, (effectiveBurst - this.burstMinKeys) * 0.02));
      reasons.push('burst_paste_emulation');
    } else if (effectiveBurst >= Math.ceil(this.burstMinKeys * 0.5)) {
      burstScore = clamp01((effectiveBurst / (this.burstMinKeys + 1)) * 0.65);
    }

    // 3. Automated / scripted zero-variance cadence check
    let roboticScore = 0;
    const hasEnoughFlights = flightStats.count >= this.minSamplesForVariance;
    const hasEnoughDwells = dwellStats.count >= this.minSamplesForVariance;

    if (hasEnoughFlights) {
      const flightZeroVar = flightStats.std < 5.0 || flightStats.cv < 0.05;
      const flightLowVar = flightStats.std < 9.0 && flightStats.cv < 0.08;
      if (flightZeroVar) {
        roboticScore = Math.max(
          roboticScore,
          clamp01(0.82 + (1 - Math.min(flightStats.std / 5.0, 1)) * 0.14)
        );
      } else if (flightLowVar) {
        roboticScore = Math.max(roboticScore, 0.55);
      }
    }

    if (hasEnoughDwells) {
      const dwellZeroVar = dwellStats.std < 3.5 || dwellStats.cv < 0.045;
      if (dwellZeroVar) {
        roboticScore = Math.max(
          roboticScore,
          clamp01(0.76 + (1 - Math.min(dwellStats.std / 3.5, 1)) * 0.16)
        );
      }
    }

    if (roboticScore >= 0.7) {
      reasons.push('zero_variance_scripted_cadence');
    }

    const combinedScore = clamp01(
      Math.max(syntheticScore, burstScore, roboticScore, burstScore * 0.55 + roboticScore * 0.55)
    );
    const keystrokeAnomalyScore = Number(combinedScore.toFixed(3));
    const flagged = keystrokeAnomalyScore >= 0.65;

    return {
      keystrokeAnomalyScore,
      flagged,
      reasons,
      totalKeystrokes: this.totalKeystrokes,
      syntheticKeystrokes: this.syntheticKeystrokes,
      fastBurstCount: recentFastFlights,
      maxBurstStreak: this.maxBurstStreak,
      dwellMeanMs: Number(dwellStats.mean.toFixed(1)),
      dwellStdMs: Number(dwellStats.std.toFixed(2)),
      dwellCv: Number(dwellStats.cv.toFixed(3)),
      flightMeanMs: Number(flightStats.mean.toFixed(1)),
      flightStdMs: Number(flightStats.std.toFixed(2)),
      flightCv: Number(flightStats.cv.toFixed(3)),
      components: {
        syntheticScore: Number(syntheticScore.toFixed(3)),
        burstScore: Number(burstScore.toFixed(3)),
        roboticScore: Number(roboticScore.toFixed(3)),
      },
    };
  }

  _recompute() {
    const prevFlagged = this._lastEvaluation?.flagged || false;
    const evaluation = this._buildEvaluation();
    this.keystrokeAnomalyScore = evaluation.keystrokeAnomalyScore;
    this._lastEvaluation = evaluation;

    if (evaluation.flagged && !prevFlagged && this.onAnomaly) {
      try {
        this.onAnomaly(evaluation);
      } catch {
        // Ignore callback error
      }
    }
    return evaluation;
  }

  evaluate() {
    return this._buildEvaluation();
  }

  getMetrics() {
    return this._lastEvaluation;
  }
}

/* ============================================================================
 * GAZE-DOM OVERLAY DETECTOR (ANTI-CLUELY / WDA_EXCLUDEFROMCAPTURE DEFENSE)
 * ============================================================================ */

/**
 * Behavioral defense against 2025–2026 invisible OS AI overlays (`WDA_EXCLUDEFROMCAPTURE`
 * tools such as Cluely and Interview Coder) that are invisible to `getDisplayMedia`.
 *
 * Tracks the normalized viewport bounding box of the active exam question/options container
 * and correlates periodic gaze samples `(gazeNormX, gazeNormY, pointerActive, timestamp)`:
 *   - Repeated or sustained gaze fixations OUTSIDE the exam content DOM region
 *     (especially top-right, top-left, and bottom-margin overlay docking corners)
 *   - Coupled with pointer/scroll idleness (reading an overlay without UI interaction)
 *   - Reinforced when an off-DOM idle fixation is rapidly followed by answer selection
 *
 * Outputs `overlayGazeDomMismatch` (`0..1`) and triggers `overlay_gaze_fixation_anomaly`.
 */
export class GazeDomOverlayDetector {
  constructor(options = {}) {
    this.windowMs = options.windowMs || 30_000;
    this.pointerIdleThresholdMs = options.pointerIdleThresholdMs ?? 1500;
    this.sustainedFixationMsThreshold = options.sustainedFixationMsThreshold ?? 1800;
    this.rapidAnswerAfterFixationMs = options.rapidAnswerAfterFixationMs ?? 3500;
    this.domMarginTolerance = options.domMarginTolerance ?? 0.02;
    this.selector = options.selector || EXAM_CONTENT_SELECTORS;
    this.onAnomaly = typeof options.onAnomaly === 'function' ? options.onAnomaly : null;

    // Default normalized central MBA question card bounding box (overridden by DOM or setExamContentRect)
    this._customRectSet = false;
    this.examContentRect = { left: 0.14, top: 0.16, right: 0.80, bottom: 0.84 };
    this.reset();
  }

  reset() {
    this.samples = [];
    this._lastPointerActivityAt = null;
    this._offDomStreakStartAt = null;
    this._lastOffDomFixationEndAt = null;
    this._lastOffDomFixationDurationMs = 0;
    this._lastOffDomZone = null;
    this._fixationVisits = []; // [{ ts, x, y, zone, durationMs }]
    this._postFixationRapidAnswers = []; // timestamps of answers clicked right after off-DOM idle gaze
    this.overlayGazeDomMismatch = 0;
    this._lastEvaluation = this._buildEvaluation(Date.now());
  }

  /**
   * Sets the active exam question/options bounding box.
   * Accepts either normalized `[0, 1]` coordinates (`{ left, top, right, bottom }` or
   * `{ x, y, width, height }`) or pixel coordinates (auto-normalized using `viewport` or `window`).
   */
  setExamContentRect(rect, viewport = null) {
    if (!rect || typeof rect !== 'object') return this.examContentRect;

    const rawLeft = Number(rect.left ?? rect.x ?? 0);
    const rawTop = Number(rect.top ?? rect.y ?? 0);
    const rawRight =
      rect.right !== undefined
        ? Number(rect.right)
        : rawLeft + Number(rect.width ?? 0);
    const rawBottom =
      rect.bottom !== undefined
        ? Number(rect.bottom)
        : rawTop + Number(rect.height ?? 0);

    const looksLikePixels =
      rawRight > 1.05 || rawBottom > 1.05 || Number(rect.width ?? 0) > 1.05;

    let left = rawLeft;
    let top = rawTop;
    let right = rawRight;
    let bottom = rawBottom;

    if (looksLikePixels) {
      const vw = Math.max(
        1,
        Number(viewport?.width) || (typeof window !== 'undefined' ? window.innerWidth : 1280)
      );
      const vh = Math.max(
        1,
        Number(viewport?.height) || (typeof window !== 'undefined' ? window.innerHeight : 800)
      );
      left = rawLeft / vw;
      top = rawTop / vh;
      right = rawRight / vw;
      bottom = rawBottom / vh;
    }

    left = clamp01(left);
    top = clamp01(top);
    right = clamp01(right);
    bottom = clamp01(bottom);

    if (right > left + 0.05 && bottom > top + 0.05) {
      this.examContentRect = {
        left: Number(left.toFixed(4)),
        top: Number(top.toFixed(4)),
        right: Number(right.toFixed(4)),
        bottom: Number(bottom.toFixed(4)),
      };
      this._customRectSet = true;
    }
    return this.examContentRect;
  }

  /**
   * Auto-queries the DOM for `.exam-question-card, .question-panel, .question-card, main`
   * and normalizes its bounding box against the current browser viewport.
   */
  refreshExamContentRect() {
    if (typeof document === 'undefined' || typeof window === 'undefined') {
      return this.examContentRect;
    }
    const el = document.querySelector(this.selector);
    if (!el || typeof el.getBoundingClientRect !== 'function') {
      return this.examContentRect;
    }
    const box = el.getBoundingClientRect();
    if (!box || box.width < 40 || box.height < 40) {
      return this.examContentRect;
    }
    const vw = Math.max(1, window.innerWidth || document.documentElement.clientWidth || 1280);
    const vh = Math.max(1, window.innerHeight || document.documentElement.clientHeight || 800);
    this.examContentRect = {
      left: Number(clamp01(box.left / vw).toFixed(4)),
      top: Number(clamp01(box.top / vh).toFixed(4)),
      right: Number(clamp01(box.right / vw).toFixed(4)),
      bottom: Number(clamp01(box.bottom / vh).toFixed(4)),
    };
    return this.examContentRect;
  }

  recordPointerActivity(timestamp = Date.now()) {
    this._lastPointerActivityAt = Number(timestamp);
  }

  /**
   * Records an exam answer selection. If it occurs immediately (<= 3.5s) after a sustained
   * off-DOM idle gaze fixation (classic "read invisible AI overlay -> click answer" loop),
   * boosts the correlation score.
   */
  recordAnswerSelection(timestamp = Date.now()) {
    const ts = Number(timestamp);
    this._prune(ts);

    let recentDuration = 0;
    if (this._offDomStreakStartAt !== null) {
      recentDuration = ts - this._offDomStreakStartAt;
    } else if (
      this._lastOffDomFixationEndAt !== null &&
      ts - this._lastOffDomFixationEndAt <= this.rapidAnswerAfterFixationMs
    ) {
      recentDuration = this._lastOffDomFixationDurationMs;
    }

    if (recentDuration >= 1000) {
      this._postFixationRapidAnswers.push({
        ts,
        precedingFixationMs: recentDuration,
        zone: this._lastOffDomZone || 'outside_dom',
      });
    }

    return this._recompute(ts);
  }

  _classifyZone(gx, gy, rect) {
    const tol = this.domMarginTolerance;
    const insideDom =
      gx >= rect.left - tol &&
      gx <= rect.right + tol &&
      gy >= rect.top - tol &&
      gy <= rect.bottom + tol;

    if (insideDom) {
      return { outsideDom: false, zone: 'exam_content', isOverlayCorner: false };
    }

    // Classic floating transparent AI overlay docking zones (Cluely / Interview Coder)
    if (gx >= 0.72 && gy <= 0.32) {
      return { outsideDom: true, zone: 'top_right_corner', isOverlayCorner: true };
    }
    if (gx <= 0.28 && gy <= 0.32) {
      return { outsideDom: true, zone: 'top_left_corner', isOverlayCorner: true };
    }
    if (gy >= 0.82) {
      return { outsideDom: true, zone: 'bottom_margin', isOverlayCorner: true };
    }
    if (gx >= 0.82 || gx <= 0.18) {
      return { outsideDom: true, zone: 'side_margin', isOverlayCorner: true };
    }
    return { outsideDom: true, zone: 'outside_dom', isOverlayCorner: false };
  }

  /**
   * Records a periodic gaze sample.
   * Supports both positional `(gazeNormX, gazeNormY, pointerActive, timestamp)` and object
   * `{ gazeNormX, gazeNormY, x, y, pointerActive, timestamp }` (converting VisionEngine's
   * centered `[-1, +1]` gaze coordinates automatically when `gazeNormX` is omitted).
   */
  recordSample(gazeOrX, gazeNormY = undefined, pointerActive = undefined, timestamp = undefined) {
    let gx;
    let gy;
    let pActive;
    let ts;

    if (gazeOrX && typeof gazeOrX === 'object') {
      const g = gazeOrX.gaze && typeof gazeOrX.gaze === 'object' ? gazeOrX.gaze : gazeOrX;
      if (g.gazeNormX !== undefined || g.normX !== undefined) {
        gx = clamp01(Number(g.gazeNormX ?? g.normX ?? 0.5));
        gy = clamp01(Number(g.gazeNormY ?? g.normY ?? 0.5));
      } else {
        // VisionEngine centered gaze vector x,y in [-1, 1] -> viewport normalized [0, 1]
        const rawX = Number(g.x ?? 0);
        const rawY = Number(g.y ?? 0);
        gx = clamp01(0.5 + rawX * 0.5);
        gy = clamp01(0.5 + rawY * 0.5);
      }
      pActive = pointerActive !== undefined ? Boolean(pointerActive) : g.pointerActive;
      ts =
        timestamp !== undefined
          ? Number(timestamp)
          : Number.isFinite(gazeOrX.timestamp)
          ? Number(gazeOrX.timestamp)
          : Date.now();
    } else {
      gx = clamp01(Number(gazeOrX ?? 0.5));
      gy = clamp01(Number(gazeNormY ?? 0.5));
      pActive = pointerActive;
      ts = timestamp !== undefined ? Number(timestamp) : Date.now();
    }

    if (!this._customRectSet && typeof document !== 'undefined') {
      this.refreshExamContentRect();
    }

    if (pActive === true) {
      this._lastPointerActivityAt = ts;
    }

    const pointerIdle =
      pActive === true
        ? false
        : pActive === false
        ? true
        : this._lastPointerActivityAt === null ||
          ts - this._lastPointerActivityAt >= this.pointerIdleThresholdMs;

    const { outsideDom, zone, isOverlayCorner } = this._classifyZone(gx, gy, this.examContentRect);
    const offDomIdle = outsideDom && pointerIdle;

    if (offDomIdle) {
      if (this._offDomStreakStartAt === null) {
        this._offDomStreakStartAt = ts;
      }
      this._lastOffDomZone = zone;
    } else {
      if (this._offDomStreakStartAt !== null) {
        const dur = Math.max(0, ts - this._offDomStreakStartAt);
        if (dur >= 800) {
          const prevSample = this.samples[this.samples.length - 1];
          this._fixationVisits.push({
            ts,
            x: prevSample ? prevSample.x : gx,
            y: prevSample ? prevSample.y : gy,
            zone: this._lastOffDomZone || 'outside_dom',
            durationMs: dur,
          });
          this._lastOffDomFixationEndAt = ts;
          this._lastOffDomFixationDurationMs = dur;
        }
        this._offDomStreakStartAt = null;
      }
    }

    this.samples.push({
      ts,
      x: gx,
      y: gy,
      outsideDom,
      pointerIdle,
      offDomIdle,
      zone,
      isOverlayCorner,
    });

    this._prune(ts);
    return this._recompute(ts);
  }

  _prune(now) {
    const cutoff = now - this.windowMs;
    while (this.samples.length && this.samples[0].ts < cutoff) {
      this.samples.shift();
    }
    while (this._fixationVisits.length && this._fixationVisits[0].ts < cutoff) {
      this._fixationVisits.shift();
    }
    while (
      this._postFixationRapidAnswers.length &&
      this._postFixationRapidAnswers[0].ts < cutoff
    ) {
      this._postFixationRapidAnswers.shift();
    }
  }

  _buildEvaluation(now) {
    this._prune(now);

    const total = this.samples.length;
    const latest = total > 0 ? this.samples[total - 1] : null;
    const offDomIdleSamples = this.samples.filter((s) => s.offDomIdle);
    const cornerIdleSamples = offDomIdleSamples.filter((s) => s.isOverlayCorner);

    const sustainedFixationMs =
      this._offDomStreakStartAt !== null ? Math.max(0, now - this._offDomStreakStartAt) : 0;

    // Count dominant repeated off-DOM corner zone visits (active streak counts as +1 visit if >= 800ms)
    const zoneCounts = {};
    for (const v of this._fixationVisits) {
      zoneCounts[v.zone] = (zoneCounts[v.zone] || 0) + 1;
    }
    if (sustainedFixationMs >= 800 && this._lastOffDomZone) {
      zoneCounts[this._lastOffDomZone] = (zoneCounts[this._lastOffDomZone] || 0) + 1;
    }

    let dominantZone = latest?.outsideDom ? latest.zone : 'exam_content';
    let maxZoneVisits = 0;
    for (const [z, cnt] of Object.entries(zoneCounts)) {
      if (cnt > maxZoneVisits) {
        maxZoneVisits = cnt;
        dominantZone = z;
      }
    }

    // Measure tight spatial clustering of off-DOM idle gaze samples (reading a fixed overlay box!)
    let clusterTightness = 0;
    if (offDomIdleSamples.length >= 3) {
      let meanX = 0;
      let meanY = 0;
      for (const s of offDomIdleSamples) {
        meanX += s.x;
        meanY += s.y;
      }
      meanX /= offDomIdleSamples.length;
      meanY /= offDomIdleSamples.length;
      let distSum = 0;
      for (const s of offDomIdleSamples) {
        distSum += Math.hypot(s.x - meanX, s.y - meanY);
      }
      const meanRadius = distSum / offDomIdleSamples.length;
      // Tightly clustered gaze (radius < 0.12) strongly indicates reading a fixed floating panel
      clusterTightness = clamp01(1 - meanRadius / 0.18);
    }

    const offDomIdleRatio = total > 0 ? offDomIdleSamples.length / total : 0;
    const cornerFraction =
      offDomIdleSamples.length > 0 ? cornerIdleSamples.length / offDomIdleSamples.length : 0;

    const sustainedScore =
      sustainedFixationMs >= this.sustainedFixationMsThreshold
        ? clamp01((sustainedFixationMs - 900) / 3600)
        : sustainedFixationMs >= 1000
        ? clamp01((sustainedFixationMs - 900) / 4500)
        : 0;

    const repeatedVisitScore =
      maxZoneVisits >= 2 ? clamp01(0.35 + (maxZoneVisits - 2) * 0.25) : 0;

    const rapidAnswerBonus =
      this._postFixationRapidAnswers.length > 0
        ? clamp01(0.24 + (this._postFixationRapidAnswers.length - 1) * 0.14)
        : 0;

    const cornerBonus =
      cornerIdleSamples.length >= 2 ? 0.18 * cornerFraction * (0.5 + 0.5 * clusterTightness) : 0;

    // Require minimum evidence (>= 2 off-DOM idle samples) to prevent single-frame jitter triggers
    let rawMismatch = 0;
    if (offDomIdleSamples.length >= 2) {
      rawMismatch = clamp01(
        Math.max(sustainedScore * 0.72, repeatedVisitScore * 0.75) +
          offDomIdleRatio * 0.24 +
          cornerBonus +
          rapidAnswerBonus
      );
    }

    const overlayGazeDomMismatch = Number(rawMismatch.toFixed(3));
    const flagged =
      overlayGazeDomMismatch >= 0.55 &&
      (offDomIdleSamples.length >= 3 || sustainedFixationMs >= this.sustainedFixationMsThreshold);

    return {
      overlayGazeDomMismatch,
      flagged,
      outsideDom: Boolean(latest?.outsideDom),
      pointerIdle: Boolean(latest?.pointerIdle),
      zone: dominantZone,
      sustainedFixationMs,
      offDomIdleSamples: offDomIdleSamples.length,
      totalWindowSamples: total,
      repeatedZoneVisits: maxZoneVisits,
      clusterTightness: Number(clusterTightness.toFixed(3)),
      postFixationRapidAnswers: this._postFixationRapidAnswers.length,
      examContentRect: { ...this.examContentRect },
    };
  }

  _recompute(now) {
    const prevFlagged = this._lastEvaluation?.flagged || false;
    const evaluation = this._buildEvaluation(now);
    this.overlayGazeDomMismatch = evaluation.overlayGazeDomMismatch;
    this._lastEvaluation = evaluation;

    if (evaluation.flagged && !prevFlagged && this.onAnomaly) {
      try {
        this.onAnomaly(evaluation);
      } catch {
        // Ignore callback error
      }
    }
    return evaluation;
  }

  getMetrics(now = Date.now()) {
    return this._buildEvaluation(now);
  }
}

/* ============================================================================
 * BROWSER INTEGRITY GUARD
 * ============================================================================ */

export class BrowserIntegrityGuard {
  constructor(options = {}) {
    this.onEvent = typeof options.onEvent === 'function' ? options.onEvent : null;
    this.blockClipboard = options.blockClipboard ?? true;
    this.blockContextMenu = options.blockContextMenu ?? true;
    this.blockDevToolsShortcuts = options.blockDevToolsShortcuts ?? true;
    this.requireEntireScreenShare = Boolean(options.requireEntireScreenShare);

    this.active = false;
    this.screenStream = null;
    this.screenSurface = null;
    this.metrics = {
      tabSwitches: 0,
      windowBlurs: 0,
      fullscreenExits: 0,
      clipboardAttempts: 0,
      devtoolsAlerts: 0,
      syntheticInputs: 0,
      overlayAlerts: 0,
      keystrokeAlerts: 0,
      keystrokeAnomalyScore: 0,
      overlayGazeDomMismatch: 0,
      screenShareActive: false,
      isFullscreen: false,
    };

    this.keystrokeTracker = new KeystrokeBiometricTracker(options.keystrokeOptions || {});
    this.overlayDetector = new GazeDomOverlayDetector(options.overlayOptions || {});

    this._lastVisibilityHiddenAt = 0;
    this._lastDevToolsAlertAt = 0;
    this._lastSyntheticAlertAt = 0;
    this._lastOverlayAlertAt = 0;
    this._lastKeystrokeAlertAt = 0;
    this._lastPointerTrackAt = 0;
    this._lastAnswerLatency = null;
    this._devToolsTimer = null;
    this._boundHandlers = null;
  }

  async runEnvironmentDiagnostics() {
    const diag = await runEnvironmentDiagnostics();
    if (diag.virtualCameraDetected) {
      this._emit(
        'browser_virtual_camera_detected',
        'critical',
        0.96,
        `Virtual camera device found: ${diag.virtualCameras.map((c) => c.label).join(', ')}`,
        { virtualCameras: diag.virtualCameras }
      );
    }
    if (diag.multiMonitorDetected) {
      this._emit(
        'browser_multi_monitor_detected',
        'high',
        0.95,
        'Multi-monitor extended display configuration detected.',
        { isExtended: true }
      );
    }
    if (diag.vmRendererDetected) {
      this._emit(
        'browser_vm_renderer_detected',
        'medium',
        0.82,
        `Virtual machine or software WebGL renderer detected (${diag.webgl.renderer}).`,
        { webgl: diag.webgl }
      );
    }
    return diag;
  }

  isFullscreen() {
    if (typeof document === 'undefined') return false;
    return Boolean(
      document.fullscreenElement ||
        document.webkitFullscreenElement ||
        document.mozFullScreenElement ||
        document.msFullscreenElement
    );
  }

  async enterFullscreen(targetEl = null) {
    if (typeof document === 'undefined') return false;
    const el = targetEl || document.documentElement;
    const req =
      el.requestFullscreen ||
      el.webkitRequestFullscreen ||
      el.mozRequestFullScreen ||
      el.msRequestFullscreen;
    if (!req) return false;
    try {
      await req.call(el);
      this.metrics.isFullscreen = true;
      return true;
    } catch {
      return false;
    }
  }

  async exitFullscreen() {
    if (typeof document === 'undefined' || !this.isFullscreen()) return;
    const exit =
      document.exitFullscreen ||
      document.webkitExitFullscreen ||
      document.mozCancelFullScreen ||
      document.msExitFullscreen;
    if (exit) {
      try {
        await exit.call(document);
      } catch {
        // Ignore
      }
    }
  }

  setExamContentRect(rect, viewport = null) {
    return this.overlayDetector.setExamContentRect(rect, viewport);
  }

  recordAnswerSelection(timestamp = Date.now()) {
    const evalRes = this.overlayDetector.recordAnswerSelection(timestamp);
    this.metrics.overlayGazeDomMismatch = evalRes.overlayGazeDomMismatch;
    this._maybeEmitOverlayAlert(evalRes, timestamp);
    return evalRes;
  }

  /**
   * Feeds a periodic gaze sample into `GazeDomOverlayDetector` and emits
   * `overlay_gaze_fixation_anomaly` when invisible-overlay reading patterns emerge.
   */
  recordGazeSample(gaze, pointerActive = undefined, timestamp = undefined) {
    const evalRes = this.overlayDetector.recordSample(gaze, undefined, pointerActive, timestamp);
    this.metrics.overlayGazeDomMismatch = evalRes.overlayGazeDomMismatch;
    this._maybeEmitOverlayAlert(
      evalRes,
      timestamp !== undefined ? Number(timestamp) : Date.now()
    );
    return evalRes;
  }

  recordKeystrokeDown(evOrData, timestamp = undefined) {
    const evalRes = this.keystrokeTracker.recordKeyDown(evOrData, timestamp);
    this.metrics.keystrokeAnomalyScore = evalRes.keystrokeAnomalyScore;
    this._maybeEmitKeystrokeAlert(
      evalRes,
      timestamp !== undefined ? Number(timestamp) : Date.now()
    );
    return evalRes;
  }

  recordKeystrokeUp(evOrData, timestamp = undefined) {
    const evalRes = this.keystrokeTracker.recordKeyUp(evOrData, timestamp);
    this.metrics.keystrokeAnomalyScore = evalRes.keystrokeAnomalyScore;
    this._maybeEmitKeystrokeAlert(
      evalRes,
      timestamp !== undefined ? Number(timestamp) : Date.now()
    );
    return evalRes;
  }

  /**
   * Returns consolidated behavioral integrity telemetry for Tier 2 ONNX fusion and HUDs.
   */
  getBehavioralTelemetry(now = Date.now()) {
    const keystroke = this.keystrokeTracker.getMetrics();
    const overlay = this.overlayDetector.getMetrics(now);
    return {
      keystrokeAnomalyScore: keystroke.keystrokeAnomalyScore,
      overlayGazeDomMismatch: overlay.overlayGazeDomMismatch,
      answerLatencyAnomalyScore: this._lastAnswerLatency?.anomalyScore ?? 0,
      keystroke,
      overlay,
      answerLatency: this._lastAnswerLatency,
    };
  }

  start() {
    if (this.active || typeof window === 'undefined') return;
    this.active = true;
    this.metrics.isFullscreen = this.isFullscreen();
    this.overlayDetector.refreshExamContentRect();

    const onVisibilityChange = () => {
      if (!this.active) return;
      if (document.hidden) {
        this._lastVisibilityHiddenAt = Date.now();
        this.metrics.tabSwitches += 1;
        this._emit(
          'browser_tab_switch',
          'high',
          0.98,
          `Candidate switched browser tab or minimized exam window (count: ${this.metrics.tabSwitches}).`,
          { tabSwitches: this.metrics.tabSwitches }
        );
      }
    };

    const onWindowBlur = () => {
      if (!this.active) return;
      const now = Date.now();
      // Deduplicate blur firing milliseconds before/after visibilitychange
      if (now - this._lastVisibilityHiddenAt < 400) return;
      this.metrics.windowBlurs += 1;
      this._emit(
        'browser_window_blur',
        this.metrics.windowBlurs >= 2 ? 'high' : 'medium',
        0.92,
        `Exam window lost OS focus (possible external app or AI overlay; count: ${this.metrics.windowBlurs}).`,
        { windowBlurs: this.metrics.windowBlurs }
      );
    };

    const onFullscreenChange = () => {
      if (!this.active) return;
      const fs = this.isFullscreen();
      const wasFs = this.metrics.isFullscreen;
      this.metrics.isFullscreen = fs;
      if (wasFs && !fs) {
        this.metrics.fullscreenExits += 1;
        this._emit(
          'browser_fullscreen_exit',
          'high',
          0.99,
          `Candidate exited locked fullscreen mode during exam (count: ${this.metrics.fullscreenExits}).`,
          { fullscreenExits: this.metrics.fullscreenExits }
        );
      }
    };

    const onClipboard = (ev) => {
      if (!this.active) return;
      this._checkSyntheticEvent(ev);
      if (this.blockClipboard) {
        ev.preventDefault();
      }
      this.metrics.clipboardAttempts += 1;
      const action = ev.type; // 'copy' | 'cut' | 'paste'
      this._emit(
        `browser_clipboard_${action}`,
        action === 'paste' ? 'high' : 'medium',
        0.95,
        `Blocked clipboard "${action}" attempt during locked examination.`,
        { action, clipboardAttempts: this.metrics.clipboardAttempts }
      );
    };

    const onContextMenu = (ev) => {
      if (!this.active) return;
      if (this.blockContextMenu) {
        ev.preventDefault();
      }
      this.metrics.clipboardAttempts += 1;
      this._emit(
        'browser_context_menu',
        'low',
        0.85,
        'Right-click context menu blocked during exam.',
        { x: ev.clientX, y: ev.clientY }
      );
    };

    const onKeyDown = (ev) => {
      if (!this.active) return;
      this._checkSyntheticEvent(ev);
      this.recordKeystrokeDown(ev, Date.now());

      const mod = ev.ctrlKey || ev.metaKey;
      const key = String(ev.key || '').toLowerCase();

      // DevTools & View-Source shortcuts
      const isDevToolsShortcut =
        ev.key === 'F12' ||
        (mod && ev.shiftKey && ['i', 'j', 'c', 'k'].includes(key)) ||
        (mod && key === 'u');

      if (isDevToolsShortcut) {
        if (this.blockDevToolsShortcuts) ev.preventDefault();
        this.metrics.devtoolsAlerts += 1;
        this._emit(
          'browser_devtools_shortcut',
          'critical',
          0.97,
          `Blocked developer tools shortcut (${ev.key}).`,
          { key: ev.key, ctrlOrMeta: mod, shift: ev.shiftKey }
        );
        return;
      }

      // PrintScreen / Screenshot shortcut
      if (ev.key === 'PrintScreen' || (mod && ev.shiftKey && ['3', '4', '5', 's'].includes(key))) {
        this._emit(
          'browser_screenshot_attempt',
          'high',
          0.9,
          'Screen capture keystroke detected during exam.',
          { key: ev.key }
        );
        return;
      }

      // Clipboard / Save / Print shortcuts
      if (mod && ['c', 'v', 'x', 'p', 's'].includes(key)) {
        if (this.blockClipboard) ev.preventDefault();
        this.metrics.clipboardAttempts += 1;
        this._emit(
          'browser_clipboard_shortcut',
          key === 'v' ? 'high' : 'medium',
          0.94,
          `Blocked restricted keyboard shortcut (Ctrl/Cmd+${key.toUpperCase()}).`,
          { key }
        );
      }
    };

    const onKeyUp = (ev) => {
      if (!this.active) return;
      this.recordKeystrokeUp(ev, Date.now());
    };

    const onPointerClick = (ev) => {
      if (!this.active) return;
      const now = Date.now();
      this._checkSyntheticEvent(ev);
      this.overlayDetector.recordPointerActivity(now);

      // Detect rapid exam option selection following off-DOM corner gaze fixation
      if (
        ev?.target &&
        typeof ev.target.closest === 'function' &&
        ev.target.closest('.option-row, [role="radio"], [data-exam-option]')
      ) {
        this.recordAnswerSelection(now);
      }
    };

    const onPointerMoveOrScroll = () => {
      if (!this.active) return;
      const now = Date.now();
      if (now - this._lastPointerTrackAt < 200) return;
      this._lastPointerTrackAt = now;
      this.overlayDetector.recordPointerActivity(now);
    };

    const onResize = () => {
      if (!this.active) return;
      this.overlayDetector.refreshExamContentRect();
    };

    this._boundHandlers = {
      onVisibilityChange,
      onWindowBlur,
      onFullscreenChange,
      onClipboard,
      onContextMenu,
      onKeyDown,
      onKeyUp,
      onPointerClick,
      onPointerMoveOrScroll,
      onResize,
    };

    document.addEventListener('visibilitychange', onVisibilityChange);
    window.addEventListener('blur', onWindowBlur);
    document.addEventListener('fullscreenchange', onFullscreenChange);
    document.addEventListener('webkitfullscreenchange', onFullscreenChange);
    document.addEventListener('copy', onClipboard);
    document.addEventListener('cut', onClipboard);
    document.addEventListener('paste', onClipboard);
    document.addEventListener('contextmenu', onContextMenu);
    window.addEventListener('keydown', onKeyDown, true);
    window.addEventListener('keyup', onKeyUp, true);
    window.addEventListener('click', onPointerClick, true);
    window.addEventListener('mousemove', onPointerMoveOrScroll, { passive: true });
    window.addEventListener('wheel', onPointerMoveOrScroll, { passive: true });
    window.addEventListener('scroll', onPointerMoveOrScroll, { passive: true });
    window.addEventListener('resize', onResize, { passive: true });

    // Periodic DevTools docked-panel heuristic (desktop viewports only)
    this._devToolsTimer = setInterval(() => {
      if (!this.active || window.innerWidth < 768) return;
      const widthGap = Math.abs(window.outerWidth - window.innerWidth);
      const heightGap = Math.abs(window.outerHeight - window.innerHeight);
      if (widthGap > 180 || heightGap > 200) {
        const now = Date.now();
        if (now - this._lastDevToolsAlertAt > 12_000) {
          this._lastDevToolsAlertAt = now;
          this.metrics.devtoolsAlerts += 1;
          this._emit(
            'browser_devtools_open',
            'critical',
            0.88,
            `Possible DevTools pane open (viewport delta ${widthGap}×${heightGap}px).`,
            { widthGap, heightGap }
          );
        }
      }
    }, 2500);
  }

  /**
   * Optional Screen Share Guard using `getDisplayMedia`.
   * Checks display surface type and triggers a critical/high alert if stopped mid-exam.
   */
  async startScreenShare() {
    if (!navigator?.mediaDevices?.getDisplayMedia) {
      throw new Error('Screen sharing (getDisplayMedia) is not supported in this browser.');
    }

    const stream = await navigator.mediaDevices.getDisplayMedia({
      video: {
        displaySurface: 'monitor',
        cursor: 'always',
      },
      audio: false,
    });

    this.screenStream = stream;
    const videoTrack = stream.getVideoTracks()[0];
    const settings = videoTrack?.getSettings ? videoTrack.getSettings() : {};
    this.screenSurface = settings.displaySurface || 'unknown';
    this.metrics.screenShareActive = true;

    if (
      this.requireEntireScreenShare &&
      this.screenSurface !== 'monitor' &&
      this.screenSurface !== 'unknown'
    ) {
      this._emit(
        'screen_share_partial_surface',
        'medium',
        0.92,
        `Candidate shared a single "${this.screenSurface}" instead of their entire desktop monitor.`,
        { displaySurface: this.screenSurface }
      );
    }

    if (videoTrack) {
      videoTrack.addEventListener('ended', () => {
        this.metrics.screenShareActive = false;
        this.screenStream = null;
        if (this.active) {
          this._emit(
            'screen_share_stopped',
            'critical',
            1.0,
            'Candidate stopped active screen sharing during an in-progress examination.',
            { previousSurface: this.screenSurface }
          );
        }
      });
    }

    return {
      stream,
      displaySurface: this.screenSurface,
      isFullMonitor: this.screenSurface === 'monitor',
    };
  }

  stopScreenShare() {
    if (this.screenStream) {
      for (const track of this.screenStream.getTracks()) {
        try {
          track.stop();
        } catch {
          // Ignore
        }
      }
      this.screenStream = null;
    }
    this.metrics.screenShareActive = false;
  }

  evaluateAnswerLatency(dwellMs, questionWordCount = 35) {
    const evaluation = evaluateAnswerLatency(dwellMs, questionWordCount);
    this._lastAnswerLatency = evaluation;
    if (evaluation.flagged) {
      this._emit(
        'behavioral_answer_latency_anomaly',
        evaluation.severity,
        evaluation.anomalyScore,
        evaluation.reason,
        {
          dwellMs: evaluation.dwellMs,
          expectedMinMs: evaluation.expectedMinMs,
          anomalyScore: evaluation.anomalyScore,
        }
      );
    }
    return evaluation;
  }

  getMetrics() {
    return {
      ...this.metrics,
      keystrokeAnomalyScore: this.keystrokeTracker.keystrokeAnomalyScore,
      overlayGazeDomMismatch: this.overlayDetector.overlayGazeDomMismatch,
      isFullscreen: this.isFullscreen(),
      screenSurface: this.screenSurface,
    };
  }

  stop() {
    this.active = false;
    if (this._devToolsTimer) {
      clearInterval(this._devToolsTimer);
      this._devToolsTimer = null;
    }
    if (this._boundHandlers && typeof window !== 'undefined') {
      const h = this._boundHandlers;
      document.removeEventListener('visibilitychange', h.onVisibilityChange);
      window.removeEventListener('blur', h.onWindowBlur);
      document.removeEventListener('fullscreenchange', h.onFullscreenChange);
      document.removeEventListener('webkitfullscreenchange', h.onFullscreenChange);
      document.removeEventListener('copy', h.onClipboard);
      document.removeEventListener('cut', h.onClipboard);
      document.removeEventListener('paste', h.onClipboard);
      document.removeEventListener('contextmenu', h.onContextMenu);
      window.removeEventListener('keydown', h.onKeyDown, true);
      window.removeEventListener('keyup', h.onKeyUp, true);
      window.removeEventListener('click', h.onPointerClick, true);
      window.removeEventListener('mousemove', h.onPointerMoveOrScroll);
      window.removeEventListener('wheel', h.onPointerMoveOrScroll);
      window.removeEventListener('scroll', h.onPointerMoveOrScroll);
      window.removeEventListener('resize', h.onResize);
      this._boundHandlers = null;
    }
    this.stopScreenShare();
  }

  _maybeEmitOverlayAlert(evalRes, now) {
    if (!evalRes?.flagged) return;
    if (now - this._lastOverlayAlertAt < 8000) return;
    this._lastOverlayAlertAt = now;
    this.metrics.overlayAlerts += 1;
    this._emit(
      'overlay_gaze_fixation_anomaly',
      'high',
      evalRes.overlayGazeDomMismatch,
      `Sustained/repeated off-DOM gaze fixation in ${evalRes.zone} while pointer remained idle (score ${evalRes.overlayGazeDomMismatch.toFixed(2)} — possible WDA_EXCLUDEFROMCAPTURE invisible AI overlay).`,
      {
        overlayGazeDomMismatch: evalRes.overlayGazeDomMismatch,
        zone: evalRes.zone,
        sustainedFixationMs: evalRes.sustainedFixationMs,
        repeatedZoneVisits: evalRes.repeatedZoneVisits,
        postFixationRapidAnswers: evalRes.postFixationRapidAnswers,
      }
    );
  }

  _maybeEmitKeystrokeAlert(evalRes, now) {
    if (!evalRes?.flagged) return;
    if (now - this._lastKeystrokeAlertAt < 6000) return;
    this._lastKeystrokeAlertAt = now;
    this.metrics.keystrokeAlerts += 1;
    const isSynthetic = evalRes.reasons.includes('synthetic_untrusted_input');
    this._emit(
      'behavioral_keystroke_anomaly',
      isSynthetic ? 'critical' : 'high',
      evalRes.keystrokeAnomalyScore,
      `Abnormal keystroke biometric cadence detected (${evalRes.reasons.join(', ')}; score ${evalRes.keystrokeAnomalyScore.toFixed(2)}).`,
      {
        keystrokeAnomalyScore: evalRes.keystrokeAnomalyScore,
        reasons: evalRes.reasons,
        flightMeanMs: evalRes.flightMeanMs,
        flightStdMs: evalRes.flightStdMs,
        dwellMeanMs: evalRes.dwellMeanMs,
        dwellStdMs: evalRes.dwellStdMs,
        maxBurstStreak: evalRes.maxBurstStreak,
        syntheticKeystrokes: evalRes.syntheticKeystrokes,
      }
    );
  }

  _checkSyntheticEvent(ev) {
    if (ev && ev.isTrusted === false) {
      const now = Date.now();
      if (now - this._lastSyntheticAlertAt < 3000) return;
      this._lastSyntheticAlertAt = now;
      this.metrics.syntheticInputs += 1;
      this._emit(
        'browser_synthetic_input',
        'critical',
        0.99,
        `Synthetic / programmatic "${ev.type}" event detected (isTrusted=false — possible automation extension or script).`,
        { eventType: ev.type, syntheticInputs: this.metrics.syntheticInputs }
      );
    }
  }

  _emit(eventType, severity, confidence, description, metadata = {}) {
    if (!this.onEvent) return;
    try {
      this.onEvent({
        source: 'browser',
        eventType,
        severity,
        confidence,
        description,
        metadata,
        timestamp: new Date().toISOString(),
      });
    } catch (err) {
      console.error('[BrowserIntegrityGuard] onEvent error:', err);
    }
  }
}

export default BrowserIntegrityGuard;
