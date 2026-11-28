/**
 * VeritasProctor — Mobile Peripheral Companion Camera Engine
 * ==========================================================
 * Dual-purpose smartphone peripheral proctoring engine (`CompanionMonitorEngine`):
 *   1. Captures a 45°–90° side/rear view of the candidate's desk, hands, screen,
 *      and room periphery via the rear camera (falling back to front/default cam
 *      for laptop or simulator testing).
 *   2. Neutralizes the smartphone as a cheating device using:
 *      - Screen Wake Lock API (`navigator.wakeLock.request('screen')`)
 *      - `deviceorientation` + `devicemotion` gyroscope/accelerometer tamper guard
 *        (auto-calibrates resting angle; flags `companion_phone_moved` if delta > 18°)
 *      - `visibilitychange` monitor (flags `companion_app_backgrounded` if candidate
 *        switches away from VeritasProctor to ChatGPT / browser / messaging)
 *      - Lens-obstruction / dark-frame monitor (`lightLevel < 12`)
 *   3. Runs periodic peripheral frame-difference motion analysis + optional edge
 *      MediaPipe ObjectDetector scanning, emitting `companion_telemetry` payloads
 *      with compressed JPEG thumbnails over `VeritasSocket`.
 */

import { PROHIBITED_OBJECT_MAP } from '../../../shared/constants.js';

const MEDIAPIPE_WASM_LOCAL = '/mediapipe';
const MEDIAPIPE_WASM_CDN = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35/wasm';
const OBJECT_MODEL_LOCAL = '/models/efficientdet_lite0.tflite';
const OBJECT_MODEL_CDN =
  'https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/float16/1/efficientdet_lite0.tflite';

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function angularDelta(a, b) {
  const diff = Math.abs((a ?? 0) - (b ?? 0)) % 360;
  return diff > 180 ? 360 - diff : diff;
}

function parseBridgeJson(raw) {
  if (raw == null) return null;
  if (typeof raw === 'object') return raw;
  if (typeof raw === 'string') {
    const trimmed = raw.trim();
    if (!trimmed) return null;
    try {
      return JSON.parse(trimmed);
    } catch {
      return null;
    }
  }
  return null;
}

function readNativeAndroidTelemetry(bridge) {
  if (!bridge || (typeof bridge !== 'object' && typeof bridge !== 'function')) return null;
  try {
    let raw = null;
    if (typeof bridge.getNativeTelemetryJson === 'function') {
      raw = bridge.getNativeTelemetryJson();
    } else if (typeof bridge.getTelemetryJson === 'function') {
      raw = bridge.getTelemetryJson();
    }
    const parsed = parseBridgeJson(raw);
    return parsed && typeof parsed === 'object' ? parsed : null;
  } catch {
    return null;
  }
}

/**
 * Detects whether the Mobile Companion is running inside the VeritasProctor
 * Native Android Companion APK (`window.__VERITAS_ANDROID_COMPANION__`).
 */
export function detectAndroidCompanionBridge() {
  if (typeof window === 'undefined') {
    return {
      available: false,
      detected: false,
      nativeAndroidApk: false,
      bridge: null,
      version: null,
      flagSecureActive: false,
      screenPinned: false,
      displayCount: 1,
      backgroundSwitchCount: 0,
      multiWindowDetected: false,
      telemetry: null,
    };
  }

  const bridge = window.__VERITAS_ANDROID_COMPANION__;
  if (!bridge || (typeof bridge !== 'object' && typeof bridge !== 'function')) {
    return {
      available: false,
      detected: false,
      nativeAndroidApk: false,
      bridge: null,
      version: null,
      flagSecureActive: false,
      screenPinned: false,
      displayCount: 1,
      backgroundSwitchCount: 0,
      multiWindowDetected: false,
      telemetry: null,
    };
  }

  const telemetry = readNativeAndroidTelemetry(bridge);
  let version = telemetry?.appVersion || telemetry?.agentVersion || telemetry?.version || null;
  if (!version && typeof bridge.getVersion === 'function') {
    try {
      version = String(bridge.getVersion() || '') || null;
    } catch {
      version = null;
    }
  }
  if (!version && typeof bridge.version === 'string') {
    version = bridge.version;
  }

  const flagSecureActive =
    telemetry?.flagSecureActive !== undefined
      ? Boolean(telemetry.flagSecureActive)
      : typeof bridge.isFlagSecureActive === 'function'
      ? Boolean(bridge.isFlagSecureActive())
      : true;

  const screenPinned =
    telemetry?.screenPinned !== undefined
      ? Boolean(telemetry.screenPinned)
      : telemetry?.lockTaskActive !== undefined
      ? Boolean(telemetry.lockTaskActive)
      : typeof bridge.isScreenPinned === 'function'
      ? Boolean(bridge.isScreenPinned())
      : false;

  const displayCount = Math.max(1, Number(telemetry?.displayCount) || 1);
  const backgroundSwitchCount = Math.max(0, Number(telemetry?.backgroundSwitchCount) || 0);
  const multiWindowDetected = Boolean(
    telemetry?.multiWindowDetected ?? telemetry?.inMultiWindowMode ?? false
  );

  return {
    available: true,
    detected: true,
    nativeAndroidApk: true,
    bridge,
    version: version || '8.0.0',
    flagSecureActive,
    screenPinned,
    displayCount,
    backgroundSwitchCount,
    multiWindowDetected,
    telemetry,
  };
}

/**
 * Triggers Android LockTask / Screen Pinning via native APK bridge.
 */
export function requestNativeScreenPinning() {
  const { available, bridge } = detectAndroidCompanionBridge();
  if (!available || !bridge) {
    return { supported: false, ok: false, screenPinned: false };
  }
  try {
    let ok = false;
    if (typeof bridge.requestScreenPinning === 'function') {
      const res = bridge.requestScreenPinning();
      ok = res === undefined ? true : Boolean(res);
    } else if (typeof bridge.startLockTask === 'function') {
      const res = bridge.startLockTask();
      ok = res === undefined ? true : Boolean(res);
    } else if (typeof bridge.requestLockTask === 'function') {
      const res = bridge.requestLockTask();
      ok = res === undefined ? true : Boolean(res);
    }
    const telemetry = readNativeAndroidTelemetry(bridge);
    const screenPinned =
      telemetry?.screenPinned !== undefined
        ? Boolean(telemetry.screenPinned)
        : telemetry?.lockTaskActive !== undefined
        ? Boolean(telemetry.lockTaskActive)
        : ok;
    return { supported: true, ok, screenPinned };
  } catch (err) {
    return {
      supported: true,
      ok: false,
      screenPinned: false,
      error: err?.message || 'Unable to initiate Android LockTask screen pinning.',
    };
  }
}

/**
 * Exits Android LockTask / Screen Pinning via native APK bridge.
 */
export function stopNativeScreenPinning() {
  const { available, bridge } = detectAndroidCompanionBridge();
  if (!available || !bridge) {
    return { supported: false, ok: false, screenPinned: false };
  }
  try {
    let ok = false;
    if (typeof bridge.stopScreenPinning === 'function') {
      const res = bridge.stopScreenPinning();
      ok = res === undefined ? true : Boolean(res);
    } else if (typeof bridge.stopLockTask === 'function') {
      const res = bridge.stopLockTask();
      ok = res === undefined ? true : Boolean(res);
    }
    const telemetry = readNativeAndroidTelemetry(bridge);
    const screenPinned =
      telemetry?.screenPinned !== undefined
        ? Boolean(telemetry.screenPinned)
        : false;
    return { supported: true, ok, screenPinned };
  } catch (err) {
    return {
      supported: true,
      ok: false,
      screenPinned: false,
      error: err?.message || 'Unable to release Android LockTask screen pinning.',
    };
  }
}

/**
 * Requests a cryptographically signed HMAC-SHA256 Android Companion attestation
 * envelope from the native Android APK bridge.
 */
export function getSignedAndroidAttestation(sessionId = '', code = '') {
  const { available, bridge } = detectAndroidCompanionBridge();
  if (!available || !bridge) return null;
  const sid = String(sessionId || '');
  const pairingCode = String(code || '');
  try {
    let raw = null;
    if (typeof bridge.getSignedAttestationJson === 'function') {
      raw = bridge.getSignedAttestationJson(sid, pairingCode);
    } else if (typeof bridge.getSignedAndroidAttestation === 'function') {
      raw = bridge.getSignedAndroidAttestation(sid, pairingCode);
    } else if (typeof bridge.getAttestationJson === 'function') {
      raw = bridge.getAttestationJson(sid, pairingCode);
    } else if (typeof bridge.signAttestation === 'function') {
      raw = bridge.signAttestation(sid, pairingCode);
    }
    return parseBridgeJson(raw);
  } catch {
    return null;
  }
}

export class CompanionMonitorEngine {
  constructor(options = {}) {
    this.tiltThresholdDeg = options.tiltThresholdDeg ?? 18;
    this.captureIntervalMs = options.captureIntervalMs ?? 3000;
    this.thumbnailWidth = options.thumbnailWidth ?? 320;
    this.thumbnailQuality = options.thumbnailQuality ?? 0.52;
    this.enableEdgeObjects = options.enableEdgeObjects ?? true;
    this.socket = options.socket || null;
    this.onTelemetry = typeof options.onTelemetry === 'function' ? options.onTelemetry : null;
    this.onAlert = typeof options.onAlert === 'function' ? options.onAlert : null;

    this.stream = null;
    this.videoEl = null;
    this.facingMode = 'environment';
    this.wakeLock = null;
    this.wakeLockActive = false;
    this.running = false;

    // Orientation / motion calibration state
    this.baselineOrientation = null;
    this.currentOrientation = null;
    this._calibrationSamples = [];
    this.tiltDelta = 0;
    this.shakeMagnitude = 0;
    this.phoneMoved = false;
    this.backgrounded = false;
    this.cameraCovered = false;

    // Optional lightweight MediaPipe ObjectDetector for peripheral desk scanning
    this.objectDetector = null;
    this.objectDetectorReady = false;
    this.objectModelSource = null; // 'local' | 'cdn'

    // Smartphone Battery Monitor state (v3.0)
    this._batteryManager = null;
    this._batteryListeners = null;
    this._lowBatteryAlertEmitted = false;
    this.battery = {
      level: null,
      charging: null,
      lowBatteryWarning: false,
      supported: false,
    };

    // Camera track interruption & exponential backoff auto-recovery (v3.0)
    this.cameraRetryBackoffsMs =
      Array.isArray(options.cameraRetryBackoffsMs) && options.cameraRetryBackoffsMs.length > 0
        ? [...options.cameraRetryBackoffsMs]
        : [1500, 3000, 6000];
    this.cameraInterrupted = false;
    this._cameraRecoveryInProgress = false;
    this._cameraRecoveryAttempt = 0;
    this._cameraRecoveryTimer = null;
    this._videoTrack = null;
    this._videoTrackListeners = null;
    this._stoppingCameraManually = false;

    // Native Android Companion APK Bridge state (v8.0)
    const androidInfo = detectAndroidCompanionBridge();
    this.androidBridge = androidInfo.bridge;
    this.nativeAndroidApk = androidInfo.available;
    this.androidAppVersion = androidInfo.version;
    this.flagSecureActive = androidInfo.flagSecureActive;
    this.screenPinned = androidInfo.screenPinned;
    this.displayCount = androidInfo.displayCount;
    this.backgroundSwitchCount = androidInfo.backgroundSwitchCount;
    this.multiWindowDetected = androidInfo.multiWindowDetected;
    this._nativeCalibrated = false;
    this._lastKnownBgSwitchCount = androidInfo.backgroundSwitchCount;

    // Offscreen sampling buffers
    this._sampleCanvas = null;
    this._sampleCtx = null;
    this._prevLuma = null;
    this._thumbCanvas = null;
    this._thumbCtx = null;
    this._captureTimer = null;
    this._lastAlertAt = {};
    this._boundListeners = null;
  }

  _syncAndroidBridge() {
    const info = detectAndroidCompanionBridge();
    this.androidBridge = info.bridge;
    this.nativeAndroidApk = info.available;
    if (info.available) {
      this.androidAppVersion = info.version || this.androidAppVersion || '8.0.0';
    }
    return info;
  }

  _pollNativeAndroidTelemetry({ emitAlerts = true } = {}) {
    const info = this._syncAndroidBridge();
    if (!info.available || !info.bridge) return null;

    const native = readNativeAndroidTelemetry(info.bridge);
    if (!native) return null;

    // 1. Authoritative hardware SensorManager tilt delta (supports tiltDelta or HardwareSentinel's tiltDeltaDeg)
    const rawTilt = native.tiltDelta ?? native.tiltDeltaDeg;
    if (rawTilt != null && Number.isFinite(Number(rawTilt))) {
      this.tiltDelta = Number(Number(rawTilt).toFixed(1));
      if (this.tiltDelta > this.tiltThresholdDeg || native.phoneMoved === true) {
        this.phoneMoved = true;
        if (emitAlerts) {
          this._emitAlert(
            'companion_phone_moved',
            'high',
            0.97,
            `Android hardware SensorManager detected companion phone tilt/pickup (Δ${this.tiltDelta}°).`,
            { tiltDelta: this.tiltDelta, nativeAndroidApk: true }
          );
        }
      } else {
        this.phoneMoved = false;
      }
    }

    // 2. Authoritative Android BatteryManager state
    const rawBat = native.battery && typeof native.battery === 'object' ? native.battery : null;
    const rawLevel = rawBat?.level ?? native.batteryLevel ?? native.batteryPct ?? null;
    if (rawLevel != null && Number.isFinite(Number(rawLevel))) {
      const numericLevel = Number(rawLevel);
      const normalizedLevel =
        numericLevel > 0 && numericLevel < 1
          ? Math.round(clamp(numericLevel * 100, 0, 100))
          : Math.round(clamp(numericLevel, 0, 100));
      const charging = Boolean(rawBat?.charging ?? native.batteryCharging ?? native.charging ?? false);
      const lowBatteryWarning =
        rawBat?.lowBatteryWarning !== undefined
          ? Boolean(rawBat.lowBatteryWarning)
          : native.lowBatteryWarning !== undefined
          ? Boolean(native.lowBatteryWarning)
          : normalizedLevel < 20 && !charging;

      this.battery = {
        level: normalizedLevel,
        charging,
        lowBatteryWarning,
        supported: true,
      };

      if (emitAlerts && lowBatteryWarning && !this._lowBatteryAlertEmitted) {
        this._lowBatteryAlertEmitted = true;
        this._emitAlert(
          'companion_low_battery',
          'medium',
          1.0,
          `Companion smartphone battery is low (${normalizedLevel}%, unplugged). Please plug in a charger to keep peripheral monitoring online.`,
          { battery: { ...this.battery }, nativeAndroidApk: true, nonPunitiveWarning: true }
        );
      }
    }

    // 3. Hardware security flags, display count, LockTask & app-switch counters
    if (native.flagSecureActive !== undefined) {
      this.flagSecureActive = Boolean(native.flagSecureActive);
    } else {
      this.flagSecureActive = true;
    }

    if (native.screenPinned !== undefined || native.lockTaskActive !== undefined) {
      this.screenPinned = Boolean(native.screenPinned ?? native.lockTaskActive);
    }

    if (native.displayCount != null && Number.isFinite(Number(native.displayCount))) {
      this.displayCount = Math.max(1, Number(native.displayCount));
    }

    const prevBgCount = this._lastKnownBgSwitchCount;
    if (native.backgroundSwitchCount != null && Number.isFinite(Number(native.backgroundSwitchCount))) {
      this.backgroundSwitchCount = Math.max(
        this.backgroundSwitchCount,
        Math.max(0, Number(native.backgroundSwitchCount))
      );
    }
    this._lastKnownBgSwitchCount = this.backgroundSwitchCount;

    if (native.multiWindowDetected !== undefined || native.inMultiWindowMode !== undefined) {
      this.multiWindowDetected = Boolean(native.multiWindowDetected ?? native.inMultiWindowMode);
    }

    if (native.calibrated !== undefined) {
      this._nativeCalibrated = Boolean(native.calibrated);
    }

    if (emitAlerts && this.backgroundSwitchCount > prevBgCount) {
      this.backgrounded = true;
      this._emitAlert(
        'companion_app_backgrounded',
        'high',
        1.0,
        `Android Native Companion left foreground (background switch count: ${this.backgroundSwitchCount}).`,
        {
          nativeAndroidApk: true,
          backgroundSwitchCount: this.backgroundSwitchCount,
          displayCount: this.displayCount,
          multiWindowDetected: this.multiWindowDetected,
        }
      );
    }

    if (emitAlerts && this.multiWindowDetected) {
      this._emitAlert(
        'companion_app_backgrounded',
        'high',
        1.0,
        'Android Native Companion entered split-screen / multi-window mode during active examination.',
        {
          nativeAndroidApk: true,
          reason: 'multi_window',
          multiWindowDetected: true,
          backgroundSwitchCount: this.backgroundSwitchCount,
          displayCount: this.displayCount,
        }
      );
    }

    return native;
  }

  requestNativeScreenPinning() {
    const res = requestNativeScreenPinning();
    if (res.supported) {
      this.screenPinned = Boolean(res.screenPinned);
      if (this.running) {
        this.captureAndEmitTelemetry();
      }
    }
    return res;
  }

  stopNativeScreenPinning() {
    const res = stopNativeScreenPinning();
    if (res.supported) {
      this.screenPinned = Boolean(res.screenPinned);
      if (this.running) {
        this.captureAndEmitTelemetry();
      }
    }
    return res;
  }

  getSignedAndroidAttestation(sessionId = '', code = '') {
    return getSignedAndroidAttestation(sessionId, code);
  }

  setSocket(socket) {
    this.socket = socket;
  }

  /**
   * Requests iOS 13+ motion/orientation permission if required (must be called
   * from a user click/tap gesture on iOS Safari).
   */
  async requestMotionPermissions() {
    const results = { orientation: 'granted', motion: 'granted' };
    try {
      if (
        typeof DeviceOrientationEvent !== 'undefined' &&
        typeof DeviceOrientationEvent.requestPermission === 'function'
      ) {
        results.orientation = await DeviceOrientationEvent.requestPermission();
      }
    } catch {
      results.orientation = 'denied';
    }
    try {
      if (
        typeof DeviceMotionEvent !== 'undefined' &&
        typeof DeviceMotionEvent.requestPermission === 'function'
      ) {
        results.motion = await DeviceMotionEvent.requestPermission();
      }
    } catch {
      results.motion = 'denied';
    }
    return results;
  }

  /**
   * Starts rear camera (`facingMode: { ideal: 'environment' }`) with fallback to
   * front / default webcam for laptop/simulator testing, and wires OS track-loss
   * (`onended` / `onmute`) auto-recovery.
   */
  async startCamera(videoEl) {
    if (!navigator?.mediaDevices?.getUserMedia) {
      throw new Error('Camera API (getUserMedia) is unavailable in this browser.');
    }

    const targetVideoEl = videoEl ?? this.videoEl;
    this._stoppingCameraManually = false;
    this._releaseCurrentStream();

    let stream = null;
    let facingMode = 'environment';

    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: { ideal: 'environment' },
          width: { ideal: 640 },
          height: { ideal: 480 },
        },
        audio: false,
      });
    } catch {
      facingMode = 'user';
      stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 } },
        audio: false,
      });
    }

    this.stream = stream;
    this.videoEl = targetVideoEl || null;
    this.cameraInterrupted = false;
    const track = stream.getVideoTracks()[0];
    const settings = track?.getSettings ? track.getSettings() : {};
    this.facingMode = settings.facingMode || facingMode;
    this._attachCameraTrackListeners(track);

    if (this.videoEl) {
      this.videoEl.srcObject = stream;
      this.videoEl.playsInline = true;
      this.videoEl.muted = true;
      try {
        await this.videoEl.play();
      } catch {
        // Autoplay may wait for gesture
      }
    }

    return {
      stream,
      facingMode: this.facingMode,
      label: track?.label || 'Peripheral Camera',
    };
  }

  _releaseCurrentStream() {
    this._detachCameraTrackListeners();
    if (this.stream) {
      for (const track of this.stream.getTracks()) {
        try {
          track.stop();
        } catch {
          // Ignore
        }
      }
      this.stream = null;
    }
    if (this.videoEl) {
      this.videoEl.srcObject = null;
    }
  }

  _clearCameraRecoveryTimer() {
    if (this._cameraRecoveryTimer) {
      clearTimeout(this._cameraRecoveryTimer);
      this._cameraRecoveryTimer = null;
    }
  }

  _attachCameraTrackListeners(track) {
    this._detachCameraTrackListeners();
    if (!track) return;

    this._videoTrack = track;

    const onEnded = () => this._handleCameraInterrupted('ended');
    const onMute = () => this._handleCameraInterrupted('mute');
    const onUnmute = () => {
      if (this._stoppingCameraManually || !this.cameraInterrupted) return;
      if (track.readyState === 'ended') return;
      this._clearCameraRecoveryTimer();
      this.cameraInterrupted = false;
      this._cameraRecoveryInProgress = false;
      this._cameraRecoveryAttempt = 0;
      this._emitAlert(
        'companion_camera_restored',
        'info',
        1.0,
        'Companion peripheral camera stream resumed automatically.',
        { attempts: 0, reason: 'unmute', facingMode: this.facingMode }
      );
      if (this.running) {
        this.captureAndEmitTelemetry({ forceStatus: 'ok' });
      }
    };

    try {
      track.onended = onEnded;
      track.onmute = onMute;
      track.onunmute = onUnmute;
    } catch {
      // Some read-only mock tracks may only expose addEventListener
    }

    if (typeof track.addEventListener === 'function') {
      track.addEventListener('ended', onEnded);
      track.addEventListener('mute', onMute);
      track.addEventListener('unmute', onUnmute);
    }

    this._videoTrackListeners = { track, onEnded, onMute, onUnmute };
  }

  _detachCameraTrackListeners() {
    if (this._videoTrackListeners) {
      const { track, onEnded, onMute, onUnmute } = this._videoTrackListeners;
      if (track) {
        try {
          if (track.onended === onEnded) track.onended = null;
          if (track.onmute === onMute) track.onmute = null;
          if (track.onunmute === onUnmute) track.onunmute = null;
        } catch {
          // Ignore
        }
        if (typeof track.removeEventListener === 'function') {
          try {
            track.removeEventListener('ended', onEnded);
            track.removeEventListener('mute', onMute);
            track.removeEventListener('unmute', onUnmute);
          } catch {
            // Ignore
          }
        }
      }
      this._videoTrackListeners = null;
    }
    this._videoTrack = null;
  }

  _handleCameraInterrupted(reason) {
    if (this._stoppingCameraManually || this._cameraRecoveryInProgress) return;

    this.cameraInterrupted = true;
    this._cameraRecoveryInProgress = true;
    this._cameraRecoveryAttempt = 0;

    this._emitAlert(
      'companion_camera_interrupted',
      'high',
      0.95,
      `Companion peripheral camera stream interrupted (${reason}). Attempting automatic recovery...`,
      { reason, maxAttempts: this.cameraRetryBackoffsMs.length }
    );

    if (this.running) {
      this.captureAndEmitTelemetry({ forceStatus: 'interrupted', skipFrame: true });
    }

    this._scheduleCameraRetry(0, reason);
  }

  _scheduleCameraRetry(attemptIndex, reason) {
    this._clearCameraRecoveryTimer();
    if (this._stoppingCameraManually) {
      this._cameraRecoveryInProgress = false;
      return;
    }

    if (attemptIndex >= this.cameraRetryBackoffsMs.length) {
      this._cameraRecoveryInProgress = false;
      if (this.running) {
        this.captureAndEmitTelemetry({ forceStatus: 'disconnected', skipFrame: true });
      }
      return;
    }

    const delayMs = this.cameraRetryBackoffsMs[attemptIndex];
    this._cameraRecoveryTimer = setTimeout(async () => {
      this._cameraRecoveryTimer = null;
      if (this._stoppingCameraManually) {
        this._cameraRecoveryInProgress = false;
        return;
      }

      this._cameraRecoveryAttempt = attemptIndex + 1;
      try {
        await this.startCamera(this.videoEl);
        this.cameraInterrupted = false;
        this._cameraRecoveryInProgress = false;
        this._emitAlert(
          'companion_camera_restored',
          'info',
          1.0,
          `Companion peripheral camera restored automatically after ${attemptIndex + 1} retry attempt(s).`,
          { attempts: attemptIndex + 1, reason, facingMode: this.facingMode }
        );
        if (this.running) {
          this.captureAndEmitTelemetry({ forceStatus: 'ok' });
        }
      } catch {
        this._scheduleCameraRetry(attemptIndex + 1, reason);
      }
    }, delayMs);
  }

  stopCamera() {
    this._stoppingCameraManually = true;
    this._clearCameraRecoveryTimer();
    this._cameraRecoveryInProgress = false;
    this.cameraInterrupted = false;
    this._releaseCurrentStream();
  }

  syncNativeAndroidState({ emitAlerts = false } = {}) {
    return this._pollNativeAndroidTelemetry({ emitAlerts });
  }

  /**
   * Monitors smartphone battery via native Android BatteryManager (when inside APK)
   * or `navigator.getBattery()` (graceful no-op on Safari / unsupported browsers).
   * Emits `companion_low_battery` once when unplugged battery drops below 20%.
   */
  async initBatteryMonitor() {
    this._pollNativeAndroidTelemetry({ emitAlerts: false });
    if (this.nativeAndroidApk && this.battery?.supported) {
      return { ...this.battery };
    }

    if (typeof navigator === 'undefined' || typeof navigator.getBattery !== 'function') {
      this.battery = {
        level: null,
        charging: null,
        lowBatteryWarning: false,
        supported: false,
      };
      return { ...this.battery };
    }

    try {
      this._detachBatteryMonitor();
      const manager = await navigator.getBattery();
      if (!manager) {
        return { ...this.battery };
      }

      this._batteryManager = manager;
      const syncBattery = () => {
        const rawLevel = Number(manager.level);
        const level = Number.isFinite(rawLevel)
          ? Math.round(clamp(rawLevel * 100, 0, 100))
          : 100;
        const charging = Boolean(manager.charging);
        const lowBatteryWarning = level < 20 && !charging;

        this.battery = {
          level,
          charging,
          lowBatteryWarning,
          supported: true,
        };

        if (lowBatteryWarning && !this._lowBatteryAlertEmitted) {
          this._lowBatteryAlertEmitted = true;
          this._emitAlert(
            'companion_low_battery',
            'medium',
            1.0,
            `Companion smartphone battery is low (${level}%, unplugged). Please plug in a charger to keep peripheral monitoring online.`,
            { battery: { ...this.battery }, nonPunitiveWarning: true }
          );
        }
      };

      if (typeof manager.addEventListener === 'function') {
        manager.addEventListener('levelchange', syncBattery);
        manager.addEventListener('chargingchange', syncBattery);
      }
      this._batteryListeners = { manager, syncBattery };
      syncBattery();
      return { ...this.battery };
    } catch {
      this.battery = {
        level: null,
        charging: null,
        lowBatteryWarning: false,
        supported: false,
      };
      return { ...this.battery };
    }
  }

  _detachBatteryMonitor() {
    if (this._batteryListeners) {
      const { manager, syncBattery } = this._batteryListeners;
      if (manager && typeof manager.removeEventListener === 'function') {
        try {
          manager.removeEventListener('levelchange', syncBattery);
          manager.removeEventListener('chargingchange', syncBattery);
        } catch {
          // Ignore
        }
      }
      this._batteryListeners = null;
    }
    this._batteryManager = null;
  }

  async acquireWakeLock() {
    try {
      if (typeof navigator === 'undefined' || !navigator.wakeLock?.request) {
        this.wakeLockActive = false;
        return false;
      }
      this.wakeLock = await navigator.wakeLock.request('screen');
      this.wakeLockActive = true;
      this.wakeLock.addEventListener('release', () => {
        this.wakeLockActive = false;
      });
      return true;
    } catch {
      this.wakeLockActive = false;
      return false;
    }
  }

  async releaseWakeLock() {
    if (this.wakeLock) {
      try {
        await this.wakeLock.release();
      } catch {
        // Ignore
      }
      this.wakeLock = null;
    }
    this.wakeLockActive = false;
  }

  /**
   * Optional edge MediaPipe ObjectDetector for peripheral desk scanning.
   * Loads locally bundled `/models/efficientdet_lite0.tflite` FIRST and only
   * falls back to CDN if the local fetch fails (zero mandatory CDN dependency).
   */
  async initEdgeObjectDetector() {
    if (!this.enableEdgeObjects || this.objectDetectorReady || typeof window === 'undefined') {
      return this.objectDetectorReady;
    }
    try {
      const { FilesetResolver, ObjectDetector } = await import('@mediapipe/tasks-vision');
      let fileset;
      try {
        fileset = await FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_LOCAL);
      } catch {
        fileset = await FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_CDN);
      }

      try {
        this.objectDetector = await ObjectDetector.createFromOptions(fileset, {
          baseOptions: { modelAssetPath: OBJECT_MODEL_LOCAL, delegate: 'CPU' },
          runningMode: 'IMAGE',
          scoreThreshold: 0.4,
          maxResults: 6,
        });
        this.objectModelSource = 'local';
      } catch {
        this.objectDetector = await ObjectDetector.createFromOptions(fileset, {
          baseOptions: { modelAssetPath: OBJECT_MODEL_CDN, delegate: 'CPU' },
          runningMode: 'IMAGE',
          scoreThreshold: 0.4,
          maxResults: 6,
        });
        this.objectModelSource = 'cdn';
      }

      this.objectDetectorReady = true;
    } catch {
      this.objectDetector = null;
      this.objectDetectorReady = false;
      this.objectModelSource = null;
    }
    return this.objectDetectorReady;
  }

  calibrateBaseline() {
    const info = this._syncAndroidBridge();
    let nativeCalibrated = false;
    if (info.available && info.bridge && typeof info.bridge.calibrateBaseline === 'function') {
      try {
        const res = info.bridge.calibrateBaseline();
        nativeCalibrated = res === undefined ? true : Boolean(res);
        this._nativeCalibrated = true;
        this.tiltDelta = 0;
        this.phoneMoved = false;
      } catch {
        nativeCalibrated = false;
      }
    }

    if (this.currentOrientation) {
      this.baselineOrientation = { ...this.currentOrientation };
      this.tiltDelta = 0;
      this.phoneMoved = false;
      return true;
    }
    this.baselineOrientation = null;
    this._calibrationSamples = [];
    return nativeCalibrated;
  }

  calibrateOrientation() {
    return this.calibrateBaseline();
  }

  /**
   * Begins Wake Lock, gyroscope/accelerometer tamper guards, visibility tracking,
   * and periodic peripheral telemetry emission.
   */
  async start(videoEl = null) {
    if (videoEl) this.videoEl = videoEl;
    if (this.running) return;
    this.running = true;
    this.backgrounded = false;
    this.phoneMoved = false;
    this.tiltDelta = 0;
    this._calibrationSamples = [];
    this.baselineOrientation = null;

    await this.acquireWakeLock();
    // Initialize battery monitor & lightweight local-first edge object detector asynchronously
    this.initBatteryMonitor().catch(() => {});
    this.initEdgeObjectDetector().catch(() => {});

    const onDeviceOrientation = (ev) => {
      if (!this.running) return;
      if (ev.beta === null && ev.gamma === null && ev.alpha === null) return;

      const sample = {
        alpha: Number(ev.alpha ?? 0),
        beta: Number(ev.beta ?? 0),
        gamma: Number(ev.gamma ?? 0),
      };
      this.currentOrientation = sample;

      if (!this.baselineOrientation) {
        this._calibrationSamples.push(sample);
        if (this._calibrationSamples.length >= 5) {
          const len = this._calibrationSamples.length;
          this.baselineOrientation = {
            alpha: this._calibrationSamples.reduce((s, o) => s + o.alpha, 0) / len,
            beta: this._calibrationSamples.reduce((s, o) => s + o.beta, 0) / len,
            gamma: this._calibrationSamples.reduce((s, o) => s + o.gamma, 0) / len,
          };
        }
        return;
      }

      const dBeta = angularDelta(sample.beta, this.baselineOrientation.beta);
      const dGamma = angularDelta(sample.gamma, this.baselineOrientation.gamma);
      const dAlpha = angularDelta(sample.alpha, this.baselineOrientation.alpha);
      // Tilt delta dominated by pitch/roll (beta/gamma) + gentle yaw weighting
      this.tiltDelta = Number(Math.max(dBeta, dGamma, dAlpha * 0.65).toFixed(1));

      if (this.tiltDelta > this.tiltThresholdDeg) {
        this.phoneMoved = true;
        this._emitAlert(
          'companion_phone_moved',
          'high',
          0.95,
          `Peripheral companion smartphone was moved or tilted by ${this.tiltDelta}° from calibrated desk position.`,
          { tiltDelta: this.tiltDelta, orientation: sample }
        );
        this.captureAndEmitTelemetry({ forceStatus: 'moved' });
      } else {
        this.phoneMoved = false;
      }
    };

    const onDeviceMotion = (ev) => {
      if (!this.running) return;
      const acc = ev.acceleration;
      if (!acc || (acc.x === null && acc.y === null && acc.z === null)) return;
      const mag = Math.hypot(acc.x || 0, acc.y || 0, acc.z || 0);
      this.shakeMagnitude = Number(mag.toFixed(2));
      if (mag > 2.8) {
        this.phoneMoved = true;
        this.tiltDelta = Math.max(this.tiltDelta, Math.round(this.tiltThresholdDeg + mag * 3));
        this._emitAlert(
          'companion_phone_moved',
          'high',
          0.92,
          `Sudden pickup / acceleration (${this.shakeMagnitude} m/s²) detected on peripheral companion smartphone.`,
          { shakeMagnitude: this.shakeMagnitude, tiltDelta: this.tiltDelta }
        );
      }
    };

    const onVisibilityChange = () => {
      if (!this.running) return;
      if (document.hidden) {
        this.backgrounded = true;
        this._emitAlert(
          'companion_app_backgrounded',
          'critical',
          1.0,
          'Companion smartphone left VeritasProctor (switched app, browser, or locked screen during active exam).',
          { hidden: true }
        );
        this.captureAndEmitTelemetry({ forceStatus: 'backgrounded', skipFrame: true });
      } else {
        this.backgrounded = false;
        this.acquireWakeLock().catch(() => {});
        this.captureAndEmitTelemetry({ forceStatus: 'ok' });
      }
    };

    const onPageHide = () => {
      if (!this.running) return;
      this.backgrounded = true;
      this.captureAndEmitTelemetry({ forceStatus: 'disconnected', skipFrame: true });
    };

    const onAndroidTamper = (ev) => {
      const detail = ev?.detail && typeof ev.detail === 'object' ? ev.detail : {};
      const rawType = String(detail.eventType || detail.type || '').toLowerCase();
      const reason = String(detail.reason || detail.type || detail.eventType || 'onUserLeaveHint');
      const isMultiWindow =
        rawType.includes('multi_window') ||
        reason.toLowerCase().includes('multi') ||
        reason.toLowerCase().includes('split') ||
        Boolean(detail.multiWindowDetected || detail.inMultiWindowMode);

      if (isMultiWindow) {
        this.multiWindowDetected = true;
      }
      if (detail.displayCount != null && Number.isFinite(Number(detail.displayCount))) {
        this.displayCount = Math.max(1, Number(detail.displayCount));
      }
      if (detail.tiltDeltaDeg != null && Number.isFinite(Number(detail.tiltDeltaDeg))) {
        this.tiltDelta = Number(Number(detail.tiltDeltaDeg).toFixed(1));
      }

      // Handle non-backgrounding hardware sentinel push notifications without conflating them with app-switching
      if (rawType === 'companion_low_battery') {
        this._pollNativeAndroidTelemetry({ emitAlerts: false });
        this._emitAlert(
          'companion_low_battery',
          'medium',
          1.0,
          detail.description || 'Android companion battery is low (<20%, unplugged).',
          { nativeAndroidApk: true, battery: { ...this.battery }, detail }
        );
        this.captureAndEmitTelemetry({ skipFrame: true });
        return;
      }

      if (rawType === 'companion_phone_moved') {
        this.phoneMoved = true;
        this._emitAlert(
          'companion_phone_moved',
          'high',
          0.97,
          detail.description || `Android hardware gyroscope detected phone movement (Δ${this.tiltDelta}°).`,
          { nativeAndroidApk: true, tiltDelta: this.tiltDelta, detail }
        );
        this.captureAndEmitTelemetry({ forceStatus: 'moved' });
        return;
      }

      if (detail.backgroundSwitchCount != null && Number.isFinite(Number(detail.backgroundSwitchCount))) {
        this.backgroundSwitchCount = Math.max(
          this.backgroundSwitchCount,
          Number(detail.backgroundSwitchCount)
        );
      } else {
        this.backgroundSwitchCount += 1;
      }
      this._lastKnownBgSwitchCount = this.backgroundSwitchCount;
      this.backgrounded = true;

      const description =
        detail.description ||
        detail.message ||
        (isMultiWindow
          ? 'Android Native Companion entered split-screen / multi-window mode during active examination.'
          : `Android Native Companion left foreground (${reason}; switches: ${this.backgroundSwitchCount}).`);

      // Immediately emit high-severity companion_app_backgrounded alert (bypass 4s throttle)
      this._lastAlertAt.companion_app_backgrounded = 0;
      this._emitAlert('companion_app_backgrounded', 'high', 1.0, description, {
        nativeAndroidApk: true,
        reason,
        rawEventType: rawType || 'companion_app_backgrounded',
        multiWindowDetected: this.multiWindowDetected,
        backgroundSwitchCount: this.backgroundSwitchCount,
        displayCount: this.displayCount,
        flagSecureActive: this.flagSecureActive,
        screenPinned: this.screenPinned,
        detail,
      });

      this.captureAndEmitTelemetry({
        forceStatus: isMultiWindow ? 'multi_window' : 'backgrounded',
        skipFrame: true,
      });
    };

    this._boundListeners = {
      onDeviceOrientation,
      onDeviceMotion,
      onVisibilityChange,
      onPageHide,
      onAndroidTamper,
    };

    window.addEventListener('deviceorientation', onDeviceOrientation);
    window.addEventListener('devicemotion', onDeviceMotion);
    document.addEventListener('visibilitychange', onVisibilityChange);
    window.addEventListener('pagehide', onPageHide);
    window.addEventListener('veritas-android-tamper', onAndroidTamper);

    // Emit initial telemetry frame right away, then periodically
    this.captureAndEmitTelemetry();
    this._captureTimer = setInterval(() => {
      if (this.running) {
        this.captureAndEmitTelemetry();
      }
    }, this.captureIntervalMs);
  }

  /**
   * Simulator helper for laptop/demo testing when testing Companion tamper without
   * physical smartphone gyroscope hardware.
   */
  simulateTamper(mode = 'moved') {
    if (mode === 'reset') {
      this.phoneMoved = false;
      this.backgrounded = false;
      this.tiltDelta = 0;
      this.captureAndEmitTelemetry({ forceStatus: 'ok' });
      return;
    }
    if (mode === 'moved') {
      this.phoneMoved = true;
      this.tiltDelta = 34.5;
      this._emitAlert(
        'companion_phone_moved',
        'high',
        0.96,
        'Peripheral smartphone tilted 34.5° from resting angle (simulated tamper verification).',
        { tiltDelta: 34.5, simulated: true }
      );
      this.captureAndEmitTelemetry({ forceStatus: 'moved' });
    } else if (mode === 'backgrounded') {
      this.backgrounded = true;
      this._emitAlert(
        'companion_app_backgrounded',
        'critical',
        1.0,
        'Companion smartphone backgrounded / switched to another app (simulated tamper verification).',
        { backgrounded: true, simulated: true }
      );
      this.captureAndEmitTelemetry({ forceStatus: 'backgrounded' });
    }
  }

  captureAndEmitTelemetry({ forceStatus = null, skipFrame = false } = {}) {
    // Poll authoritative Android native hardware sensors/flags if running inside APK
    this._pollNativeAndroidTelemetry({ emitAlerts: true });

    let lightLevel = 0;
    let motionScore = 0;
    let thumbnailDataUrl = null;
    let objects = [];

    if (!skipFrame && this.videoEl && this.videoEl.readyState >= 2) {
      const frameStats = this._analyzePeripheralFrame(this.videoEl);
      lightLevel = frameStats.lightLevel;
      motionScore = frameStats.motionScore;
      this.cameraCovered = lightLevel < 12;

      if (this.cameraCovered) {
        this._emitAlert(
          'companion_camera_obstructed',
          'high',
          0.9,
          `Companion peripheral camera appears covered or pitch-dark (luminance ${lightLevel}/255).`,
          { lightLevel }
        );
      }

      if (this.objectDetectorReady && this.objectDetector) {
        objects = this._scanPeripheralObjects(this.videoEl);
        if (objects.length > 0) {
          const top = objects[0];
          this._emitAlert(
            `companion_object_${top.category}`,
            top.severity,
            top.confidence,
            `Peripheral room camera detected: ${top.label} (${Math.round(top.confidence * 100)}%).`,
            { object: top }
          );
        }
      }

      thumbnailDataUrl = this._captureThumbnail(this.videoEl);
    }

    const status =
      forceStatus ||
      (this.multiWindowDetected
        ? 'multi_window'
        : this.backgrounded
        ? 'backgrounded'
        : this.phoneMoved
        ? 'moved'
        : this.cameraInterrupted
        ? 'interrupted'
        : this.cameraCovered
        ? 'obstructed'
        : 'ok');

    const payload = {
      tiltDelta: this.tiltDelta,
      lightLevel,
      motionScore,
      objects,
      status,
      thumbnailDataUrl,
      wakeLockActive: Boolean(this.wakeLockActive || this.nativeAndroidApk),
      backgrounded: this.backgrounded,
      cameraCovered: this.cameraCovered,
      cameraInterrupted: this.cameraInterrupted,
      facingMode: this.facingMode,
      calibrated: Boolean(this.baselineOrientation || this._nativeCalibrated),
      battery: {
        level: this.battery.level,
        charging: this.battery.charging,
        lowBatteryWarning: this.battery.lowBatteryWarning,
        supported: this.battery.supported,
      },
      nativeAndroidApk: this.nativeAndroidApk,
      ...(this.nativeAndroidApk
        ? {
            androidAppVersion: this.androidAppVersion || '8.0.0',
            flagSecureActive: this.flagSecureActive,
            screenPinned: this.screenPinned,
            displayCount: this.displayCount,
            backgroundSwitchCount: this.backgroundSwitchCount,
            multiWindowDetected: this.multiWindowDetected,
          }
        : {}),
      timestamp: new Date().toISOString(),
    };

    if (this.socket && typeof this.socket.send === 'function') {
      this.socket.send('companion_telemetry', payload);
    }
    if (this.onTelemetry) {
      try {
        this.onTelemetry(payload);
      } catch (err) {
        console.error('[CompanionMonitorEngine] onTelemetry error:', err);
      }
    }

    return payload;
  }

  _analyzePeripheralFrame(videoEl) {
    const w = 80;
    const h = 60;
    if (!this._sampleCanvas) {
      this._sampleCanvas = document.createElement('canvas');
      this._sampleCanvas.width = w;
      this._sampleCanvas.height = h;
      this._sampleCtx = this._sampleCanvas.getContext('2d', { willReadFrequently: true });
    }
    this._sampleCtx.drawImage(videoEl, 0, 0, w, h);
    const pixels = this._sampleCtx.getImageData(0, 0, w, h).data;
    const total = w * h;
    const luma = new Uint8Array(total);
    let lumaSum = 0;
    let diffSum = 0;

    for (let i = 0; i < total; i += 1) {
      const p = i * 4;
      const y = (pixels[p] * 77 + pixels[p + 1] * 150 + pixels[p + 2] * 29) >> 8;
      luma[i] = y;
      lumaSum += y;
      if (this._prevLuma) {
        diffSum += Math.abs(y - this._prevLuma[i]);
      }
    }

    const motionScore = this._prevLuma ? clamp(diffSum / (total * 30), 0, 1) : 0;
    this._prevLuma = luma;

    return {
      lightLevel: Math.round(lumaSum / total),
      motionScore: Number(motionScore.toFixed(3)),
    };
  }

  _scanPeripheralObjects(videoEl) {
    try {
      const res = this.objectDetector.detect(videoEl);
      const found = [];
      let personCount = 0;

      for (const det of res?.detections || []) {
        const cat = det.categories?.[0];
        if (!cat) continue;
        const name = String(cat.categoryName || '').toLowerCase();
        if (name === 'person') {
          personCount += 1;
          continue;
        }
        const mapped = PROHIBITED_OBJECT_MAP[name];
        if (mapped) {
          found.push({
            rawLabel: name,
            label: mapped.label,
            category: mapped.category,
            severity: mapped.severity,
            confidence: Number(clamp(cat.score, 0, 1).toFixed(3)),
          });
        }
      }

      if (personCount >= 2) {
        found.unshift({
          rawLabel: 'person',
          label: `Second Person Detected in Room (${personCount} people)`,
          category: 'multi_person',
          severity: 'critical',
          confidence: 0.9,
        });
      }

      return found;
    } catch {
      return [];
    }
  }

  _captureThumbnail(videoEl) {
    const srcW = videoEl.videoWidth || videoEl.width;
    const srcH = videoEl.videoHeight || videoEl.height;
    if (!srcW || !srcH) return null;

    const scale = Math.min(1, this.thumbnailWidth / srcW);
    const outW = Math.max(1, Math.round(srcW * scale));
    const outH = Math.max(1, Math.round(srcH * scale));

    if (!this._thumbCanvas) {
      this._thumbCanvas = document.createElement('canvas');
      this._thumbCtx = this._thumbCanvas.getContext('2d');
    }
    this._thumbCanvas.width = outW;
    this._thumbCanvas.height = outH;
    this._thumbCtx.drawImage(videoEl, 0, 0, outW, outH);
    try {
      return this._thumbCanvas.toDataURL('image/jpeg', this.thumbnailQuality);
    } catch {
      return null;
    }
  }

  _emitAlert(eventType, severity, confidence, description, metadata = {}) {
    const now = Date.now();
    if (now - (this._lastAlertAt[eventType] || 0) < 4000) return;
    this._lastAlertAt[eventType] = now;

    const alert = {
      source: 'companion_cam',
      eventType,
      severity,
      confidence,
      description,
      metadata,
      timestamp: new Date().toISOString(),
    };

    if (this.socket && typeof this.socket.send === 'function') {
      this.socket.send('telemetry_alert', alert);
    }
    if (this.onAlert) {
      try {
        this.onAlert(alert);
      } catch (err) {
        console.error('[CompanionMonitorEngine] onAlert error:', err);
      }
    }
  }

  stop() {
    this.running = false;
    if (this._captureTimer) {
      clearInterval(this._captureTimer);
      this._captureTimer = null;
    }
    if (this._boundListeners && typeof window !== 'undefined') {
      const l = this._boundListeners;
      window.removeEventListener('deviceorientation', l.onDeviceOrientation);
      window.removeEventListener('devicemotion', l.onDeviceMotion);
      document.removeEventListener('visibilitychange', l.onVisibilityChange);
      window.removeEventListener('pagehide', l.onPageHide);
      if (l.onAndroidTamper) {
        window.removeEventListener('veritas-android-tamper', l.onAndroidTamper);
      }
      this._boundListeners = null;
    }
    this._detachBatteryMonitor();
    this._lowBatteryAlertEmitted = false;
    this.releaseWakeLock();
    this.stopCamera();
    if (this.objectDetector && typeof this.objectDetector.close === 'function') {
      try {
        this.objectDetector.close();
      } catch {
        // Ignore
      }
      this.objectDetector = null;
      this.objectDetectorReady = false;
    }
  }
}

export default CompanionMonitorEngine;
