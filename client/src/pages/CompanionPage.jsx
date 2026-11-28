import React, { useState, useEffect, useRef } from 'react';
import {
  Smartphone,
  Lock,
  Compass,
  Wifi,
  AlertTriangle,
  CheckCircle2,
  Camera,
  ShieldAlert,
  Activity,
  Battery,
  BatteryCharging,
  BatteryWarning,
  RefreshCw,
  LogOut,
  ShieldCheck,
  Pin,
  Download,
  Monitor,
  Share,
} from 'lucide-react';
import { api, VeritasSocket } from '../engines/apiClient.js';
import {
  CompanionMonitorEngine,
  detectAndroidCompanionBridge,
  requestNativeScreenPinning,
  stopNativeScreenPinning,
  getSignedAndroidAttestation,
} from '../engines/companionEngine.js';

const COMPANION_CODE_STORAGE_KEY = 'veritas_companion_code';

function readStoredPairingCode() {
  try {
    if (typeof window !== 'undefined' && window.sessionStorage) {
      return (window.sessionStorage.getItem(COMPANION_CODE_STORAGE_KEY) || '').trim().toUpperCase();
    }
  } catch {
    // Ignore storage access errors in private mode
  }
  return '';
}

function saveStoredPairingCode(code) {
  try {
    if (typeof window !== 'undefined' && window.sessionStorage) {
      if (code) {
        window.sessionStorage.setItem(COMPANION_CODE_STORAGE_KEY, String(code).trim().toUpperCase());
      } else {
        window.sessionStorage.removeItem(COMPANION_CODE_STORAGE_KEY);
      }
    }
  } catch {
    // Ignore
  }
}

function createSimulatedPeripheralFrame(frameNum, tiltDelta) {
  const canvas = document.createElement('canvas');
  canvas.width = 360;
  canvas.height = 240;
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = '#111B2B';
  ctx.fillRect(0, 0, 360, 240);

  // Subtle desk silhouette illustration
  ctx.strokeStyle = 'rgba(247,245,240,0.28)';
  ctx.lineWidth = 1.5;
  ctx.strokeRect(20, 125, 320, 92); // Desk plane
  ctx.strokeRect(195, 36, 128, 80); // Monitor silhouette

  ctx.fillStyle = tiltDelta > 20 ? '#E87373' : '#6FD4A2';
  ctx.font = '600 12px monospace';
  ctx.fillText(`SIDE PERIPHERAL CAM (SIM) · #${frameNum}`, 18, 24);
  ctx.fillStyle = '#C7D3E3';
  ctx.font = '11px monospace';
  ctx.fillText(`TILT DELTA: ${tiltDelta.toFixed(1)} deg`, 18, 44);
  ctx.fillText('DESK / HANDS / MONITOR IN VIEW', 32, 172);
  ctx.fillText(new Date().toLocaleTimeString(), 250, 226);
  return canvas.toDataURL('image/jpeg', 0.65);
}

export default function CompanionPage({ initialCode = '' }) {
  const [codeInput, setCodeInput] = useState(() => {
    const cleanInit = (initialCode || '').trim().toUpperCase();
    return cleanInit || readStoredPairingCode();
  });
  const [sessionInfo, setSessionInfo] = useState(null);
  const [connecting, setConnecting] = useState(false);
  const [error, setError] = useState('');

  const [wsStatus, setWsStatus] = useState('disconnected');
  const [cameraReady, setCameraReady] = useState(false);
  const [demoSimMode, setDemoSimMode] = useState(false);
  const [calibrated, setCalibrated] = useState(false);
  const [wakeLockActive, setWakeLockActive] = useState(false);

  const [telemetry, setTelemetry] = useState({
    tiltDelta: 0,
    motionScore: 0,
    lightLevel: 0.72,
    objects: [],
    status: 'standby',
  });
  const [battery, setBattery] = useState({
    level: null,
    charging: null,
    lowBatteryWarning: false,
    supported: false,
  });
  const [cameraRecovery, setCameraRecovery] = useState(null); // { status: 'interrupted' | 'restored', message: string }
  const [retryingCamera, setRetryingCamera] = useState(false);
  const [heartbeatCount, setHeartbeatCount] = useState(0);
  const [tamperAlert, setTamperAlert] = useState('');

  // v8.0 Native Android Companion APK Bridge & Mobile PWA Install State
  const [androidBridge, setAndroidBridge] = useState(() => detectAndroidCompanionBridge());
  const [screenPinned, setScreenPinned] = useState(() => Boolean(detectAndroidCompanionBridge().screenPinned));
  const [pinNotice, setPinNotice] = useState('');
  const [androidAttested, setAndroidAttested] = useState(false);
  const [deferredPwaPrompt, setDeferredPwaPrompt] = useState(null);
  const [pwaInstalled, setPwaInstalled] = useState(() => {
    try {
      if (typeof window === 'undefined') return false;
      return Boolean(
        window.matchMedia?.('(display-mode: standalone)')?.matches ||
          window.navigator?.standalone === true
      );
    } catch {
      return false;
    }
  });

  const videoRef = useRef(null);
  const socketRef = useRef(null);
  const engineRef = useRef(null);
  const streamRef = useRef(null);
  const simTimerRef = useRef(null);
  const recoveryDismissTimerRef = useRef(null);
  const frameCounterRef = useRef(0);
  const autoPairedRef = useRef(false);

  const isNativeAndroidApk = Boolean(androidBridge?.available || telemetry?.nativeAndroidApk);
  const flagSecureActive = Boolean(
    telemetry?.flagSecureActive ?? androidBridge?.flagSecureActive ?? isNativeAndroidApk
  );
  const nativeDisplayCount = Math.max(
    1,
    Number(telemetry?.displayCount ?? androidBridge?.displayCount ?? 1) || 1
  );
  const nativeBackgroundSwitches = Math.max(
    0,
    Number(telemetry?.backgroundSwitchCount ?? androidBridge?.backgroundSwitchCount ?? 0) || 0
  );
  const nativeMultiWindow = Boolean(
    telemetry?.multiWindowDetected ?? androidBridge?.multiWindowDetected ?? false
  );
  const isIosBrowser =
    typeof navigator !== 'undefined' &&
    /iPad|iPhone|iPod/i.test(navigator.userAgent || '');

  const stopAll = () => {
    if (simTimerRef.current) {
      clearInterval(simTimerRef.current);
      simTimerRef.current = null;
    }
    if (recoveryDismissTimerRef.current) {
      clearTimeout(recoveryDismissTimerRef.current);
      recoveryDismissTimerRef.current = null;
    }
    try {
      engineRef.current?.stop?.();
    } catch {
      // ignore
    }
    engineRef.current = null;

    try {
      socketRef.current?.close?.();
    } catch {
      // ignore
    }
    socketRef.current = null;

    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
  };

  useEffect(() => {
    // Re-check Android bridge after mount (handles delayed WebView JS injection)
    const detected = detectAndroidCompanionBridge();
    if (detected.available) {
      setAndroidBridge(detected);
      setScreenPinned(Boolean(detected.screenPinned));
      const rawB = detected.telemetry?.battery || {};
      const lvl =
        rawB.level ??
        detected.telemetry?.batteryLevel ??
        detected.telemetry?.batteryPct ??
        null;
      if (lvl != null && Number.isFinite(Number(lvl))) {
        const chg = Boolean(
          rawB.charging ??
            detected.telemetry?.batteryCharging ??
            detected.telemetry?.charging ??
            false
        );
        setBattery({
          level: Math.round(Number(lvl)),
          charging: chg,
          lowBatteryWarning: Number(lvl) < 20 && !chg,
          supported: true,
        });
      }
    }

    const onAndroidReady = () => {
      const next = detectAndroidCompanionBridge();
      if (next.available) {
        setAndroidBridge(next);
        setScreenPinned(Boolean(next.screenPinned));
      }
    };
    const onAndroidCalibrated = () => {
      setCalibrated(true);
      setTamperAlert('');
      setTelemetry((prev) => ({ ...prev, tiltDelta: 0, status: 'calibrated_locked' }));
    };

    const onBeforeInstall = (ev) => {
      ev.preventDefault();
      setDeferredPwaPrompt(ev);
    };
    const onAppInstalled = () => {
      setDeferredPwaPrompt(null);
      setPwaInstalled(true);
    };
    window.addEventListener('veritas-android-ready', onAndroidReady);
    window.addEventListener('veritas-android-calibrated', onAndroidCalibrated);
    window.addEventListener('beforeinstallprompt', onBeforeInstall);
    window.addEventListener('appinstalled', onAppInstalled);

    return () => {
      window.removeEventListener('veritas-android-ready', onAndroidReady);
      window.removeEventListener('veritas-android-calibrated', onAndroidCalibrated);
      window.removeEventListener('beforeinstallprompt', onBeforeInstall);
      window.removeEventListener('appinstalled', onAppInstalled);
      stopAll();
    };
  }, []);

  // Ensure live stream binds to video element whenever active monitor mounts or recovers camera
  useEffect(() => {
    const activeStream = engineRef.current?.stream || streamRef.current;
    if (videoRef.current && activeStream) {
      if (engineRef.current) {
        engineRef.current.videoEl = videoRef.current;
      }
      if (videoRef.current.srcObject !== activeStream) {
        videoRef.current.srcObject = activeStream;
        videoRef.current.play?.().catch(() => {});
      }
    }
  }, [sessionInfo, cameraReady]);

  // Auto-connect if arrived via QR code URL `/companion/:code` OR restored from sessionStorage after refresh
  useEffect(() => {
    if (autoPairedRef.current || sessionInfo) return;
    const urlCode = (initialCode || '').trim().toUpperCase();
    const storedCode = readStoredPairingCode();
    const targetCode = urlCode.length >= 4 ? urlCode : storedCode.length >= 4 ? storedCode : '';
    if (targetCode) {
      autoPairedRef.current = true;
      setCodeInput(targetCode);
      handlePairLookup(targetCode, { isAutoRestore: !urlCode && Boolean(storedCode) });
    }
  }, [initialCode]);

  const startCameraAndMonitor = async (sess, pairingCode) => {
    stopAll();

    const bridgeNow = detectAndroidCompanionBridge();
    if (bridgeNow.available) {
      setAndroidBridge(bridgeNow);
      setScreenPinned(Boolean(bridgeNow.screenPinned));
    }

    // 1. Open WebSocket as companion
    const ws = new VeritasSocket({
      role: 'companion',
      sessionId: sess.id,
      code: pairingCode,
    });
    ws.on('status', ({ status }) => setWsStatus(status));
    ws.on('open', () => {
      ws.send('companion_paired', {
        pairingCode,
        nativeAndroidApk: Boolean(bridgeNow.available),
        flagSecureActive: Boolean(bridgeNow.flagSecureActive),
        deviceLabel: bridgeNow.available
          ? `Android Native Companion APK v${bridgeNow.version || '8.0.0'}`
          : /Mobile|Android|iPhone|iPad/i.test(navigator.userAgent)
          ? 'Smartphone Peripheral'
          : 'Secondary Browser Companion',
      });
    });
    ws.connect();
    socketRef.current = ws;

    // Submit cryptographic Android Companion HMAC-SHA256 attestation if running inside native APK
    if (bridgeNow.available) {
      const signedEnv = getSignedAndroidAttestation(sess.id, pairingCode);
      if (signedEnv && typeof signedEnv === 'object') {
        api
          .post('/api/downloads/verify-attestation', {
            ...signedEnv,
            sessionId: signedEnv.sessionId || sess.id,
          })
          .then((res) => {
            if (res?.verified) setAndroidAttested(true);
          })
          .catch(() => {
            // Non-blocking: pairing continues even if attestation endpoint rejects/offline
          });
      }
    }

    // 2. Instantiate CompanionMonitorEngine (handles native Android bridge, battery monitor, wake lock, gyro guard & camera auto-recovery)
    const monitor = new CompanionMonitorEngine({
      socket: ws,
      onTelemetry: (data) => {
        setTelemetry((prev) => ({
          ...prev,
          ...data,
          status: data?.status || 'locked',
        }));
        if (data?.battery) {
          setBattery(data.battery);
        }
        if (data?.screenPinned !== undefined) {
          setScreenPinned(Boolean(data.screenPinned));
        }
        if (data?.nativeAndroidApk) {
          setAndroidBridge((prev) => ({
            ...prev,
            available: true,
            nativeAndroidApk: true,
            flagSecureActive: data.flagSecureActive ?? prev.flagSecureActive,
            screenPinned: data.screenPinned ?? prev.screenPinned,
            displayCount: data.displayCount ?? prev.displayCount,
            backgroundSwitchCount: data.backgroundSwitchCount ?? prev.backgroundSwitchCount,
            multiWindowDetected: data.multiWindowDetected ?? prev.multiWindowDetected,
          }));
        }
        setHeartbeatCount((c) => c + 1);
      },
      onAlert: (alert) => {
        const evType = alert?.eventType || '';
        if (evType === 'companion_camera_interrupted') {
          if (recoveryDismissTimerRef.current) {
            clearTimeout(recoveryDismissTimerRef.current);
            recoveryDismissTimerRef.current = null;
          }
          setCameraReady(false);
          setCameraRecovery({
            status: 'interrupted',
            message:
              alert?.description ||
              'Peripheral camera stream interrupted. Attempting automatic recovery...',
          });
          return;
        }
        if (evType === 'companion_camera_restored') {
          setCameraReady(true);
          if (monitor.stream) {
            streamRef.current = monitor.stream;
          }
          setCameraRecovery({
            status: 'restored',
            message:
              alert?.description ||
              'Peripheral camera stream restored automatically.',
          });
          if (recoveryDismissTimerRef.current) clearTimeout(recoveryDismissTimerRef.current);
          recoveryDismissTimerRef.current = setTimeout(() => {
            setCameraRecovery((prev) => (prev?.status === 'restored' ? null : prev));
          }, 5000);
          return;
        }
        if (evType === 'companion_low_battery') {
          if (alert?.metadata?.battery) {
            setBattery(alert.metadata.battery);
          }
          return;
        }
        const msg =
          alert?.description ||
          alert?.reason ||
          'Smartphone orientation shift or background tamper detected!';
        setTamperAlert(msg);
      },
    });
    engineRef.current = monitor;

    // Initialize Battery Status API monitor immediately (safe no-op if unsupported)
    monitor
      .initBatteryMonitor()
      .then((bat) => {
        if (bat) setBattery(bat);
      })
      .catch(() => {});

    // 3. Request rear camera via CompanionMonitorEngine.startCamera() so OS track-loss auto-recovery is active
    let startedCam = null;
    try {
      startedCam = await monitor.startCamera(videoRef.current);
    } catch {
      startedCam = null;
    }

    if (startedCam?.stream) {
      streamRef.current = startedCam.stream;
      setCameraReady(true);
      setDemoSimMode(false);
      setCameraRecovery(null);

      setTimeout(() => {
        if (videoRef.current && monitor.stream && videoRef.current.srcObject !== monitor.stream) {
          videoRef.current.srcObject = monitor.stream;
          videoRef.current.play?.().catch(() => {});
        }
        monitor
          .start(videoRef.current)
          .then(() => {
            if (monitor.wakeLockActive) setWakeLockActive(true);
          })
          .catch(() => {});
      }, 250);
    } else {
      // Simulation peripheral stream for single-device headless/no-camera evaluation
      setDemoSimMode(true);
      setCameraReady(false);
      // If inside Native Android APK without camera (e.g. emulator), still start sensor & tamper bridge listeners
      if (bridgeNow.available) {
        monitor.start(null).catch(() => {});
      }
      simTimerRef.current = setInterval(() => {
        frameCounterRef.current += 1;
        if (bridgeNow.available) {
          monitor.syncNativeAndroidState({ emitAlerts: true });
        }
        const tilt = bridgeNow.available
          ? Number(monitor.tiltDelta || 0)
          : Number((Math.random() * 1.4).toFixed(1));
        const motion = Number((0.03 + Math.random() * 0.05).toFixed(2));
        const thumb = createSimulatedPeripheralFrame(frameCounterRef.current, tilt);
        const currentBat = monitor.battery || {
          level: null,
          charging: null,
          lowBatteryWarning: false,
          supported: false,
        };
        const packet = {
          tiltDelta: tilt,
          motionScore: motion,
          lightLevel: 0.78,
          objects: [],
          status: monitor.multiWindowDetected
            ? 'multi_window'
            : monitor.backgrounded
            ? 'backgrounded'
            : 'active',
          battery: { ...currentBat },
          thumbnailDataUrl: thumb,
          nativeAndroidApk: Boolean(monitor.nativeAndroidApk),
          ...(monitor.nativeAndroidApk
            ? {
                flagSecureActive: monitor.flagSecureActive,
                screenPinned: monitor.screenPinned,
                displayCount: monitor.displayCount,
                backgroundSwitchCount: monitor.backgroundSwitchCount,
                multiWindowDetected: monitor.multiWindowDetected,
              }
            : {}),
        };
        setTelemetry(packet);
        if (monitor.nativeAndroidApk) {
          setScreenPinned(Boolean(monitor.screenPinned));
        }
        if (currentBat.supported) setBattery({ ...currentBat });
        setHeartbeatCount((c) => c + 1);
        socketRef.current?.send('companion_telemetry', packet);
      }, 2400);
    }
  };

  const handlePairLookup = async (codeOverride, { isAutoRestore = false } = {}) => {
    const cleanCode = (codeOverride ?? codeInput).trim().toUpperCase();
    if (cleanCode.length < 4) {
      setError('Please enter the 6-character pairing code shown on your exam screen.');
      return;
    }
    setConnecting(true);
    setError('');
    try {
      const res = await api.get(`/api/sessions/by-code/${encodeURIComponent(cleanCode)}`);
      const sess = res?.session || res;
      if (!sess?.id) throw new Error('Pairing code not found or session closed.');
      saveStoredPairingCode(cleanCode);
      setSessionInfo({
        ...sess,
        studentName: res?.user?.name || sess.studentName || sess.user_name || 'MBA Candidate',
        examTitle: res?.exam?.title || sess.examTitle || sess.exam_title || 'Southern College MBA Examination',
        examCode: res?.exam?.code || sess.examCode || '',
        pairingCode: cleanCode,
      });
      await startCameraAndMonitor(sess, cleanCode);
    } catch (err) {
      if (isAutoRestore) {
        // Clear stale stored code silently so candidate can enter a fresh code cleanly
        saveStoredPairingCode('');
        setCodeInput('');
      } else {
        setError(err?.message || 'Unable to locate an active exam session with that pairing code.');
      }
    } finally {
      setConnecting(false);
    }
  };

  const handleManualCameraRetry = async () => {
    if (!engineRef.current || retryingCamera) return;
    setRetryingCamera(true);
    try {
      const cam = await engineRef.current.startCamera(videoRef.current);
      if (cam?.stream) {
        streamRef.current = cam.stream;
        setCameraReady(true);
        setCameraRecovery({
          status: 'restored',
          message: 'Peripheral camera reconnected cleanly.',
        });
        if (recoveryDismissTimerRef.current) clearTimeout(recoveryDismissTimerRef.current);
        recoveryDismissTimerRef.current = setTimeout(() => {
          setCameraRecovery((prev) => (prev?.status === 'restored' ? null : prev));
        }, 4500);
      }
    } catch {
      setCameraRecovery({
        status: 'interrupted',
        message: 'Camera still unavailable. Close other camera apps or keep browser in foreground and retry.',
      });
    } finally {
      setRetryingCamera(false);
    }
  };

  const handleDisconnectCompanion = () => {
    stopAll();
    saveStoredPairingCode('');
    setSessionInfo(null);
    setCameraReady(false);
    setDemoSimMode(false);
    setCalibrated(false);
    setCameraRecovery(null);
    setTamperAlert('');
    setHeartbeatCount(0);
    setCodeInput('');
  };

  const handleToggleScreenPinning = () => {
    setPinNotice('');
    if (screenPinned) {
      const res = engineRef.current?.stopNativeScreenPinning
        ? engineRef.current.stopNativeScreenPinning()
        : stopNativeScreenPinning();
      setScreenPinned(Boolean(res?.screenPinned));
      setPinNotice(
        res?.ok
          ? 'Android LockTask screen pinning released.'
          : res?.error || 'Hold Back + Overview to unpin if managed by Android OS.'
      );
      return;
    }

    const res = engineRef.current?.requestNativeScreenPinning
      ? engineRef.current.requestNativeScreenPinning()
      : requestNativeScreenPinning();
    setScreenPinned(Boolean(res?.screenPinned || res?.ok));
    setPinNotice(
      res?.ok
        ? 'Android LockTask screen pinning requested — accept the OS pin dialog to lock this screen.'
        : res?.error || 'Enable Screen Pinning in Android Settings → Security if prompted.'
    );
  };

  const handleInstallPwa = async () => {
    if (!deferredPwaPrompt) return;
    try {
      deferredPwaPrompt.prompt();
      const choice = await deferredPwaPrompt.userChoice;
      if (choice?.outcome === 'accepted') {
        setPwaInstalled(true);
      }
      setDeferredPwaPrompt(null);
    } catch {
      setDeferredPwaPrompt(null);
    }
  };

  const handleCalibrateLock = async () => {
    setTamperAlert('');
    try {
      if (engineRef.current?.requestMotionPermissions) {
        await engineRef.current.requestMotionPermissions();
      }
      if (engineRef.current?.calibrateBaseline) {
        await engineRef.current.calibrateBaseline();
      } else if (engineRef.current?.calibrateOrientation) {
        await engineRef.current.calibrateOrientation();
      }
      if (engineRef.current?.acquireWakeLock) {
        const ok = await engineRef.current.acquireWakeLock();
        if (ok) setWakeLockActive(true);
      } else if ('wakeLock' in navigator && navigator.wakeLock?.request) {
        try {
          await navigator.wakeLock.request('screen');
          setWakeLockActive(true);
        } catch {
          // ignore wake lock rejection on desktop
        }
      }
    } catch {
      // non-fatal
    }
    setCalibrated(true);
    setTelemetry((prev) => ({ ...prev, tiltDelta: 0, status: 'calibrated_locked' }));
    socketRef.current?.send('companion_telemetry', {
      tiltDelta: 0,
      motionScore: 0.02,
      lightLevel: telemetry.lightLevel || 0.75,
      objects: [],
      status: 'calibrated_locked',
      nativeAndroidApk: isNativeAndroidApk,
      ...(isNativeAndroidApk
        ? {
            flagSecureActive,
            screenPinned,
            displayCount: nativeDisplayCount,
            backgroundSwitchCount: nativeBackgroundSwitches,
            multiWindowDetected: nativeMultiWindow,
          }
        : {}),
      thumbnailDataUrl: demoSimMode ? createSimulatedPeripheralFrame(frameCounterRef.current + 1, 0) : undefined,
    });
  };

  const handleSimulateTamper = () => {
    const tilt = 44.5;
    const msg = `Smartphone peripheral camera lifted/tilted Δ${tilt}° from calibrated orientation.`;
    setTamperAlert(msg);
    setTelemetry((prev) => ({ ...prev, tiltDelta: tilt, motionScore: 0.86, status: 'tamper_detected' }));
    const thumb = demoSimMode ? createSimulatedPeripheralFrame(frameCounterRef.current + 1, tilt) : undefined;
    socketRef.current?.send('companion_telemetry', {
      tiltDelta: tilt,
      motionScore: 0.86,
      lightLevel: 0.65,
      objects: [],
      status: 'tamper_detected',
      tamper: true,
      thumbnailDataUrl: thumb,
    });
    socketRef.current?.send('telemetry_alert', {
      source: 'companion_cam',
      eventType: 'companion_tilted',
      severity: 'high',
      confidence: 0.94,
      description: msg,
      snapshotData: thumb,
    });
  };

  const hasBatteryLevel = battery && battery.level != null;
  const isLowBattery = Boolean(
    hasBatteryLevel && (battery.lowBatteryWarning || (Number(battery.level) < 20 && !battery.charging))
  );

  return (
    <div className="stack-md">
      {/* Compact Mobile Header */}
      <div className="surface-panel surface-panel--compact surface-panel--gold-top">
        <div className="row-between">
          <div>
            <div className="page-eyebrow" style={{ marginBottom: '2px' }}>
              Dual-Use Peripheral Guard
            </div>
            <h1 style={{ fontSize: '1.35rem' }}>Mobile Companion Camera</h1>
          </div>
          <div className="row" style={{ gap: '6px', flexWrap: 'wrap', justifyContent: 'flex-end' }}>
            {hasBatteryLevel && (
              <span
                className={`battery-pill mono ${isLowBattery ? 'battery-pill--low' : ''}`}
                role="status"
                title={
                  battery.charging
                    ? `Battery ${battery.level}% (Charging)`
                    : isLowBattery
                    ? `Low battery (${battery.level}%) — plug in charger`
                    : `Battery ${battery.level}%`
                }
              >
                {battery.charging ? (
                  <BatteryCharging size={12} />
                ) : isLowBattery ? (
                  <BatteryWarning size={12} />
                ) : (
                  <Battery size={12} />
                )}
                {battery.level}%{battery.charging ? ' · CHG' : ''}
              </span>
            )}
            {isNativeAndroidApk && (
              <span
                className="badge badge--clear mono android-apk-badge"
                role="status"
                title="Running inside VeritasProctor Native Android Companion APK with hardware FLAG_SECURE screenshot & screen-recording protection"
              >
                <ShieldCheck size={12} />{' '}
                {flagSecureActive
                  ? 'Android Native APK · FLAG_SECURE Active'
                  : 'Android Native APK'}
              </span>
            )}
            {!isNativeAndroidApk && pwaInstalled && (
              <span className="badge badge--navy mono" role="status">
                PWA Standalone
              </span>
            )}
            <span
              className={`badge ${
                wsStatus === 'connected'
                  ? 'badge--clear'
                  : wsStatus === 'reconnecting'
                  ? 'badge--elevated'
                  : 'badge--navy'
              }`}
            >
              <Wifi size={12} /> {wsStatus === 'connected' ? 'LIVE SYNC' : wsStatus.toUpperCase()}
            </span>
          </div>
        </div>

        {/* Native Android APK LockTask Screen Pinning & Hardware Status Strip */}
        {isNativeAndroidApk && (
          <div className="android-native-bar">
            <div className="row-wrap" style={{ gap: '8px' }}>
              <span className="v3-pill v3-pill--clear mono">
                <ShieldCheck size={11} /> FLAG_SECURE {flagSecureActive ? 'ON' : 'OFF'}
              </span>
              <span
                className={`v3-pill mono ${
                  nativeDisplayCount > 1 ? 'v3-pill--warn' : 'v3-pill--worker'
                }`}
              >
                <Monitor size={11} /> Displays: {nativeDisplayCount}
              </span>
              <span
                className={`v3-pill mono ${
                  nativeBackgroundSwitches > 0 || nativeMultiWindow ? 'v3-pill--warn' : ''
                }`}
              >
                App Switches: {nativeBackgroundSwitches}
                {nativeMultiWindow ? ' · SPLIT-SCREEN' : ''}
              </span>
              {androidAttested && (
                <span className="v3-pill v3-pill--clear mono">HMAC-SHA256 Attested</span>
              )}
            </div>
            <button
              type="button"
              className={`btn btn--sm ${screenPinned ? 'btn--clear-outline' : 'btn--primary'}`}
              onClick={handleToggleScreenPinning}
            >
              <Pin size={13} />{' '}
              {screenPinned ? 'Screen Pinned (Unpin LockTask)' : 'Pin Screen (LockTask)'}
            </button>
          </div>
        )}
        {pinNotice && (
          <div className="text-xs text-muted" style={{ marginTop: '6px' }} role="status">
            {pinNotice}
          </div>
        )}
      </div>

      {/* Pairing Gate */}
      {!sessionInfo ? (
        <div className="surface-panel stack-md">
          <div className="stack-sm">
            <h2>Pair with Your Desktop Examination</h2>
            <p className="text-sm text-muted">
              Enter the 6-character pairing code shown in Step 5 of your Southern College exam onboarding screen, or scan the QR code directly with your phone camera.
            </p>
          </div>

          <form
            className="stack-md"
            onSubmit={(e) => {
              e.preventDefault();
              handlePairLookup();
            }}
          >
            <div className="form-group">
              <label className="form-label" htmlFor="pairing-code-input">
                6-Character Session Pairing Code
              </label>
              <input
                id="pairing-code-input"
                type="text"
                className="input mono"
                style={{ fontSize: '1.45rem', letterSpacing: '0.24em', textAlign: 'center', padding: '14px' }}
                placeholder="ABC123"
                maxLength={8}
                value={codeInput}
                onChange={(e) => setCodeInput(e.target.value.toUpperCase())}
                autoComplete="off"
                autoCapitalize="characters"
              />
            </div>

            {error && (
              <div className="callout callout--danger text-sm" role="alert">
                <AlertTriangle size={16} style={{ flexShrink: 0 }} />
                <span>{error}</span>
              </div>
            )}

            <button
              type="submit"
              className="btn btn--primary btn--lg btn--block"
              disabled={connecting || codeInput.trim().length < 4}
            >
              <Smartphone size={17} />
              {connecting ? 'Connecting to Exam Session...' : 'Connect Smartphone Peripheral Camera'}
            </button>
          </form>

          <div className="callout callout--navy text-xs">
            <div>
              <strong>Placement Guidelines:</strong> Prop your smartphone 45°–90° to your left or right side so your desk surface, hands, keyboard, and computer display are visible in frame. Keep this screen awake for the duration of the exam.
            </div>
          </div>

          {/* Regular Browser Tip: Native Android APK Download + iOS/Android PWA Install Prompt */}
          {!isNativeAndroidApk && (
            <div className="companion-install-tip stack-sm">
              <div className="row-between" style={{ gap: '8px' }}>
                <div>
                  <div className="form-label" style={{ marginBottom: '2px' }}>
                    Enhanced Mobile App &amp; Full-Screen PWA
                  </div>
                  <p className="text-xs text-muted" style={{ lineHeight: 1.5 }}>
                    This browser page works instantly on iOS and Android. For OS-enforced{' '}
                    <span className="mono">FLAG_SECURE</span> screenshot blocking,{' '}
                    <span className="mono">LockTask</span> screen pinning, and native{' '}
                    <span className="mono">SensorManager</span> tilt guard on Android, install the institutional APK.
                  </p>
                </div>
              </div>

              <div className="row-wrap" style={{ gap: '8px' }}>
                <a
                  href="/api/downloads/companion.apk"
                  download="veritas-proctor-companion.apk"
                  className="btn btn--secondary btn--sm"
                >
                  <Download size={14} /> Download Android Companion (.apk)
                </a>
                {deferredPwaPrompt && !pwaInstalled && (
                  <button
                    type="button"
                    className="btn btn--gold btn--sm"
                    onClick={handleInstallPwa}
                  >
                    <Smartphone size={14} /> Install Web App (PWA)
                  </button>
                )}
              </div>

              {!pwaInstalled && (
                <div className="companion-ios-hint text-xs">
                  <Share size={13} style={{ flexShrink: 0, marginTop: '1px', color: 'var(--accent-navy)' }} />
                  <span>
                    <strong>iOS Safari {isIosBrowser ? '(Detected)' : '(iPhone / iPad)'}:</strong> Tap the{' '}
                    <strong>Share</strong> icon and choose <strong>Add to Home Screen (PWA)</strong> for full-screen standalone proctoring with zero App Store download.
                  </span>
                </div>
              )}
            </div>
          )}
        </div>
      ) : (
        /* Active Companion Monitor View */
        <div className="stack-md">
          {/* Session Identity Bar */}
          <div className="surface-panel surface-panel--compact">
            <div className="row-between">
              <div>
                <div className="text-xs text-muted">Paired Candidate</div>
                <strong style={{ color: 'var(--ink-primary)' }}>{sessionInfo.studentName}</strong>
                <div className="text-xs text-muted">
                  {sessionInfo.examCode ? `${sessionInfo.examCode} · ` : ''}{sessionInfo.examTitle}
                </div>
              </div>
              <div className="row" style={{ gap: '8px' }}>
                <div className="badge badge--gold mono">{sessionInfo.pairingCode}</div>
                <button
                  type="button"
                  className="btn btn--ghost btn--sm"
                  onClick={handleDisconnectCompanion}
                  title="Disconnect and clear saved pairing code"
                  aria-label="Disconnect companion"
                >
                  <LogOut size={14} />
                </button>
              </div>
            </div>
          </div>

          {/* v3.0 Low-Battery Warning Banner (< 20% unplugged) */}
          {isLowBattery && (
            <div className="callout callout--warn text-sm" role="status">
              <BatteryWarning size={18} style={{ flexShrink: 0, marginTop: '2px' }} />
              <div>
                <strong>Low Smartphone Battery ({battery.level}%, Unplugged):</strong> Please connect a charger so your peripheral camera stays online for the entire examination.
              </div>
            </div>
          )}

          {/* v3.0 Camera Stream Auto-Recovery Banner */}
          {cameraRecovery && (
            <div
              className={`callout ${cameraRecovery.status === 'restored' ? 'callout--clear' : 'callout--warn'} text-sm`}
              role="status"
            >
              {cameraRecovery.status === 'restored' ? (
                <CheckCircle2 size={18} style={{ flexShrink: 0, marginTop: '2px' }} />
              ) : (
                <RefreshCw size={18} style={{ flexShrink: 0, marginTop: '2px' }} />
              )}
              <div style={{ flex: 1 }}>
                <strong>
                  {cameraRecovery.status === 'restored'
                    ? 'Camera Stream Restored'
                    : 'Camera Stream Interrupted — Auto-Recovery Active'}
                </strong>
                <div className="text-xs" style={{ marginTop: '2px' }}>
                  {cameraRecovery.message}
                </div>
                {cameraRecovery.status === 'interrupted' && (
                  <button
                    type="button"
                    className="btn btn--gold btn--sm"
                    style={{ marginTop: '8px' }}
                    onClick={handleManualCameraRetry}
                    disabled={retryingCamera}
                  >
                    <RefreshCw size={13} /> {retryingCamera ? 'Reconnecting...' : 'Retry Camera Now'}
                  </button>
                )}
              </div>
            </div>
          )}

          {/* Rear Camera Viewfinder */}
          <div className="camera-viewport camera-viewport--portrait">
            <video
              ref={videoRef}
              autoPlay
              playsInline
              muted
              style={{ display: cameraReady ? 'block' : 'none' }}
            />
            {!cameraReady && (
              <div className="camera-placeholder">
                <Camera size={32} />
                <strong>
                  {cameraRecovery?.status === 'interrupted'
                    ? 'Recovering Rear Camera Feed...'
                    : demoSimMode
                    ? 'Simulated Peripheral Viewfinder Active'
                    : 'Starting Rear Camera...'}
                </strong>
                <span>
                  {cameraRecovery?.status === 'interrupted'
                    ? 'Attempting automatic exponential-backoff camera reconnection.'
                    : 'Streaming synthetic side-desk telemetry frames to desktop & proctor console.'}
                </span>
              </div>
            )}
            <span className="camera-hud-tag">
              {calibrated ? 'GYRO LOCKED' : 'ALIGN DESK 45°–90°'}
            </span>
            <span className="camera-hud-tag camera-hud-tag--right">
              HB #{heartbeatCount}
            </span>
            <div className="camera-guide-frame">
              <span className="camera-guide-label">
                Position phone 45°–90° to side showing desk, hands &amp; monitor
              </span>
            </div>
          </div>

          {tamperAlert && (
            <div className="callout callout--danger" role="alert">
              <ShieldAlert size={18} style={{ flexShrink: 0 }} />
              <div className="text-sm">
                <strong>Orientation Tamper Logged:</strong> {tamperAlert}
              </div>
            </div>
          )}

          {/* Primary Touch Action: Calibrate & Lock */}
          <button
            type="button"
            className={`btn btn--lg btn--block ${calibrated ? 'btn--clear-outline' : 'btn--primary'}`}
            onClick={handleCalibrateLock}
          >
            {calibrated ? (
              <>
                <CheckCircle2 size={18} /> Orientation Locked (Re-Calibrate Baseline)
              </>
            ) : (
              <>
                <Lock size={18} /> Calibrate &amp; Lock Orientation
              </>
            )}
          </button>

          {/* Precision Mobile Telemetry Tiles */}
          <div className="companion-metrics-grid">
            <div className="companion-metric-tile">
              <div className="telemetry-stat-label">
                <Compass size={11} style={{ marginRight: '4px', verticalAlign: '-1px' }} />
                Gyro Tilt Delta
              </div>
              <div
                className="mono"
                style={{
                  fontSize: '1.25rem',
                  fontWeight: 700,
                  marginTop: '4px',
                  color: (telemetry.tiltDelta || 0) > 15 ? 'var(--status-high)' : 'var(--status-clear)',
                }}
              >
                Δ {Number(telemetry.tiltDelta || 0).toFixed(1)}°
              </div>
              <div className="text-xs text-muted">Threshold: 18°</div>
            </div>

            <div className="companion-metric-tile">
              <div className="telemetry-stat-label">
                <Activity size={11} style={{ marginRight: '4px', verticalAlign: '-1px' }} />
                Periphery Motion
              </div>
              <div className="mono" style={{ fontSize: '1.25rem', fontWeight: 700, marginTop: '4px', color: 'var(--ink-primary)' }}>
                {Math.round((telemetry.motionScore || 0) * 100)}%
              </div>
              <div className="text-xs text-muted">
                {telemetry.objects?.length ? `${telemetry.objects.length} obj flagged` : 'Desk clear'}
              </div>
            </div>

            <div className="companion-metric-tile">
              <div className="telemetry-stat-label">Screen Wake Lock</div>
              <div className="mono text-sm" style={{ fontWeight: 600, marginTop: '6px', color: wakeLockActive ? 'var(--status-clear)' : 'var(--ink-primary)' }}>
                {wakeLockActive ? 'ACTIVE' : calibrated ? 'GUARDED' : 'STANDBY'}
              </div>
            </div>

            <div className="companion-metric-tile">
              <div className="telemetry-stat-label">Link Heartbeats</div>
              <div className="mono text-sm" style={{ fontWeight: 600, marginTop: '6px', color: 'var(--ink-primary)' }}>
                {heartbeatCount} frames synced
              </div>
            </div>

            {isNativeAndroidApk && (
              <>
                <div className="companion-metric-tile">
                  <div className="telemetry-stat-label">Native Displays &amp; Pinning</div>
                  <div
                    className="mono text-sm"
                    style={{
                      fontWeight: 600,
                      marginTop: '6px',
                      color: nativeDisplayCount > 1 ? 'var(--status-high)' : 'var(--status-clear)',
                    }}
                  >
                    {nativeDisplayCount} display{nativeDisplayCount === 1 ? '' : 's'} ·{' '}
                    {screenPinned ? 'PINNED' : 'UNPINNED'}
                  </div>
                  <div className="text-xs text-muted">
                    FLAG_SECURE: {flagSecureActive ? 'Active' : 'Inactive'}
                  </div>
                </div>

                <div className="companion-metric-tile">
                  <div className="telemetry-stat-label">Background / Split-Screen</div>
                  <div
                    className="mono text-sm"
                    style={{
                      fontWeight: 600,
                      marginTop: '6px',
                      color:
                        nativeBackgroundSwitches > 0 || nativeMultiWindow
                          ? 'var(--status-high)'
                          : 'var(--status-clear)',
                    }}
                  >
                    {nativeBackgroundSwitches} switch{nativeBackgroundSwitches === 1 ? '' : 'es'}
                  </div>
                  <div className="text-xs text-muted">
                    {nativeMultiWindow ? 'Multi-window violation!' : 'Foreground locked'}
                  </div>
                </div>
              </>
            )}
          </div>

          {/* Evaluator Tamper Test Control */}
          <div className="surface-panel--linen stack-sm">
            <div className="row-between">
              <span className="text-xs text-muted">Evaluation &amp; Tamper Guard Verification</span>
              <button
                type="button"
                className="btn btn--danger-outline btn--sm"
                onClick={handleSimulateTamper}
              >
                <AlertTriangle size={13} /> Test Pickup / Tilt Tamper
              </button>
            </div>
          </div>

          {!isNativeAndroidApk && (
            <div className="companion-install-tip companion-install-tip--compact row-between">
              <span className="text-xs text-muted">
                <strong>Android?</strong> Optional native APK adds <span className="mono">FLAG_SECURE</span> &amp; LockTask pinning.{' '}
                {!pwaInstalled && 'On iOS Safari, tap Share → Add to Home Screen (PWA).'}
              </span>
              <a
                href="/api/downloads/companion.apk"
                download="veritas-proctor-companion.apk"
                className="btn btn--ghost btn--xs"
              >
                <Download size={12} /> Download Android Companion (.apk)
              </a>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
