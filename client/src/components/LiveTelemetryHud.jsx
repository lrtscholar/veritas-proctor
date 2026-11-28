import React, { useState, useRef } from 'react';
import {
  Camera,
  Smartphone,
  Mic,
  Cpu,
  ShieldCheck,
  Eye,
  EyeOff,
  FlaskConical,
  ChevronDown,
  ChevronUp,
  Upload,
  AlertTriangle,
  Volume2,
  MonitorOff,
  Compass,
  Sun,
  Wifi,
  WifiOff,
  ScanFace,
  Users,
  Crosshair,
  QrCode,
  MicOff,
  Gauge,
  Battery,
  BatteryCharging,
  BatteryWarning,
  RefreshCw,
  AppWindow,
  MousePointer,
  ShieldAlert,
  Shield,
  ArrowRightLeft,
  Hand,
  Video,
  Download,
  Scale,
  Activity,
  Terminal,
  CheckCircle2,
} from 'lucide-react';
import { RISK_CLASS_LABELS } from '@shared/constants.js';
import TcnAttentionSparkline from './TcnAttentionSparkline.jsx';

function riskBadgeClass(riskLevel) {
  switch (riskLevel) {
    case 'LOW':
      return 'badge badge--clear';
    case 'ELEVATED':
      return 'badge badge--elevated';
    case 'HIGH':
      return 'badge badge--high';
    case 'CRITICAL':
      return 'badge badge--critical';
    default:
      return 'badge badge--navy';
  }
}

export default function LiveTelemetryHud({
  videoRef,
  overlayCanvasRef,
  cameraActive,
  demoMode,
  showOverlay,
  onToggleOverlay,
  companionConnected,
  companionReconnecting = false,
  companionGraceMs = 12000,
  companionBattery = null,
  companionThumbnail,
  companionTilt = 0,
  gazeCalibrated = false,
  liveAudioActive = false,
  audioStats = {
    level: 0,
    speechActive: false,
    lipsyncMismatch: false,
    vadEngine: 'spectral-vad',
    voiceprintEnrolled: false,
    speakerVoiceprintDrift: 0,
    secondSpeakerDetected: false,
    micHealth: 'ok',
  },
  visionStats = null,
  loadedModels = null,
  onnxResult = null,
  onnxBackend = 'initializing',
  offlineStatus = { online: true, pendingCount: 0, flushing: false, simulatedOffline: false, storageBackend: 'indexeddb' },
  watermarkInspectMode = false,
  onToggleWatermarkInspect,
  onSimulateOfflineDrop,
  onRedTeamTrigger,
  onUploadYoloModel,
  yoloStatus = null,
  deterministicMetrics = null,
  poseWarnings = [],
  bodyVisibility = null,
  recorderStatus = null,
  recordingMode = 'flagged_clips_only',
  onToggleRecordingMode,
  onSaveEncryptedBackup,
  backupSaving = false,
  backupConfirmMsg = '',
}) {
  const [redTeamOpen, setRedTeamOpen] = useState(false);
  const [lastTriggerMsg, setLastTriggerMsg] = useState('');
  const fileInputRef = useRef(null);

  const trustScore = onnxResult?.trustScore ?? 98;
  const riskLevel = onnxResult?.riskLevel ?? 'LOW';
  const latencyMs = onnxResult?.latencyMs != null ? `${Number(onnxResult.latencyMs).toFixed(1)} ms` : '—';
  const dominantLabel = RISK_CLASS_LABELS[onnxResult?.dominantRisk] || 'Normal Exam Behavior';
  const rawAudio = Number(audioStats.level || 0);
  const audioPct = Math.min(100, Math.round(rawAudio <= 1 ? rawAudio * 100 : rawAudio));

  const activeModels = visionStats?.activeModels || loadedModels || {};
  const lightingDeficit = Number(visionStats?.lighting?.lightingDeficit ?? 0);
  const claheFairnessActive = lightingDeficit > 0.45 || Boolean(visionStats?.lighting?.lowLightWarning);
  const suppressedStaticCount = Number(visionStats?.suppressedStaticCount ?? 0);

  // v3.0 Adaptive PerformanceGovernor, ONNX Worker thread badge, Gaze Calibration, Mic Health & Companion Battery
  const perfGovernor = visionStats?.performance || null;
  const perfTier = perfGovernor?.tier || 'FULL_FIDELITY';
  const perfP90Val =
    perfGovernor?.p90Ms != null && Number.isFinite(Number(perfGovernor.p90Ms))
      ? Math.round(Number(perfGovernor.p90Ms))
      : onnxResult?.latencyMs != null
      ? Math.round(Number(onnxResult.latencyMs))
      : null;
  const perfIsThrottled = perfTier === 'LOW_POWER_EDGE' || perfTier === 'SURVIVAL_FALLBACK';
  const perfIsBalanced = perfTier === 'BALANCED';

  const backendStr = String(onnxResult?.inferenceEngine || onnxBackend || '').toLowerCase();
  const isOnnxWorker = backendStr.includes('worker');
  const isOnnxWebGpu = backendStr.includes('webgpu');
  const isJsFallback = backendStr.includes('js-fallback');
  const onnxRuntimeLabel = isOnnxWorker
    ? 'ONNX Worker'
    : isOnnxWebGpu
    ? 'ONNX WebGPU'
    : isJsFallback
    ? 'ONNX JS Parity'
    : 'ONNX WASM';

  const isGazeCalibrated = Boolean(visionStats?.gazeCalibrated || gazeCalibrated);
  const effectiveLiveAudio = Boolean(liveAudioActive || (cameraActive && !demoMode));
  const micHealth = audioStats?.micHealth || 'ok';
  const hasMicWarning = effectiveLiveAudio && micHealth !== 'ok';
  const micWarningLabel =
    micHealth === 'disconnected'
      ? 'Mic Disconnected'
      : micHealth === 'zero_signal'
      ? 'Mic Muted / Check (0 Signal)'
      : 'Mic Muted / Check';

  const hasBatteryData = companionBattery && companionBattery.level != null;
  const isLowBattery = Boolean(
    hasBatteryData &&
      (companionBattery.lowBatteryWarning ||
        (Number(companionBattery.level) < 20 && !companionBattery.charging))
  );
  const graceSeconds = Math.max(1, Math.round((companionGraceMs || 12000) / 1000));

  // v4.0 Deterministic Behavioral Telemetry & Companion Guard Status
  const detWindowActivePct = Number(deterministicMetrics?.activeDutyCyclePct ?? 100);
  const detOnScreenPct = Number(deterministicMetrics?.onScreenFocusPct ?? 100);
  const detCursorExits = Number(deterministicMetrics?.cursorExitCount ?? 0);
  const detDomExitEdge = deterministicMetrics?.dominantExitEdge || null;
  const detPostLeaveFlips = Number(deterministicMetrics?.postLeaveAnswerFlips ?? 0);
  const detExtConnected = Boolean(deterministicMetrics?.extensionConnected);
  const detDesktopConnected = Boolean(deterministicMetrics?.desktopAgentConnected);
  const detBannedCount =
    (deterministicMetrics?.bannedExtensions?.length || 0) +
    (deterministicMetrics?.suspiciousProcesses?.length || 0);

  const guardChipLabel =
    detDesktopConnected && detExtConnected
      ? 'Desktop Sentinel + Browser Guard'
      : detDesktopConnected
      ? 'Desktop Sentinel'
      : detExtConnected
      ? 'Browser Guard MV3'
      : 'Web-Only Mode';

  const guardChipClass =
    detBannedCount > 0
      ? 'badge badge--critical mono'
      : detDesktopConnected || detExtConnected
      ? 'v3-pill v3-pill--clear mono'
      : 'v3-pill mono';

  const windowPillClass =
    detWindowActivePct < 82
      ? 'badge badge--high mono'
      : detWindowActivePct < 92
      ? 'v3-pill v3-pill--warn mono'
      : 'v3-pill v3-pill--clear mono';

  const onScreenPillClass =
    detOnScreenPct < 72
      ? 'badge badge--high mono'
      : detOnScreenPct < 84
      ? 'v3-pill v3-pill--warn mono'
      : 'v3-pill v3-pill--clear mono';

  const cursorExitsPillClass =
    detCursorExits >= 5
      ? 'badge badge--high mono'
      : detCursorExits >= 1
      ? 'v3-pill v3-pill--warn mono'
      : 'v3-pill mono';

  // v6.0 Upper-Body / Arms Pose Visibility & Video Recorder Status
  const effectivePose = bodyVisibility || visionStats?.pose || null;
  const effectivePoseWarnings =
    Array.isArray(poseWarnings) && poseWarnings.length > 0
      ? poseWarnings
      : Array.isArray(effectivePose?.activeWarnings)
      ? effectivePose.activeWarnings
      : [];
  const hasFormalPoseWarn = effectivePoseWarnings.some((w) => w.tier === 'warning');
  const hasAnyPoseWarn = effectivePoseWarnings.length > 0;
  const missingPartLabel = hasAnyPoseWarn
    ? effectivePoseWarnings
        .map((w) => String(w.part || w.code || 'upper_body').replace(/_/g, ' '))
        .slice(0, 2)
        .join(', ')
    : '';
  const bodyVisPct =
    effectivePose?.bodyVisibilityScore != null
      ? Math.round(Number(effectivePose.bodyVisibilityScore) * 100)
      : 100;

  const isFullRecMode = recordingMode === 'full_session_recording';
  const uploadedClipsCount = Number(recorderStatus?.uploadedClipsCount ?? 0);
  const isActivelyRecording = Boolean(recorderStatus?.recording);
  const recorderPillLabel = isFullRecMode
    ? `Full Rec · ${uploadedClipsCount} clip${uploadedClipsCount === 1 ? '' : 's'}`
    : uploadedClipsCount > 0
    ? `Clip Buffer · ${uploadedClipsCount} clip${uploadedClipsCount === 1 ? '' : 's'}`
    : 'Clip Buffer';

  // v7.0 Neuro-Symbolic TCN (30x32), One-Euro Filter & GDPR Art. 22 Symbolic Rule Trace
  const isV7NeuroSym =
    onnxResult?.modelArch === 'neuro-symbolic-tcn-30x32' ||
    Boolean(onnxResult?.neuroSymbolicFusion);
  const gdprTrace = onnxResult?.gdprArt22Trace || null;
  const triggeredSymbolicRules = Array.isArray(gdprTrace?.triggeredSymbolicRules)
    ? gdprTrace.triggeredSymbolicRules
    : Array.isArray(onnxResult?.symbolicRules)
    ? onnxResult.symbolicRules
    : [];
  const fusionAlpha = Number(onnxResult?.neuroSymbolicFusion?.alpha ?? 0);
  const oneEuroSmoothed = Boolean(visionStats?.smoothingApplied);

  const modelBadges = [
    {
      id: 'pose33',
      label: 'Pose-33',
      active: Boolean(activeModels.poseLandmarker || effectivePose?.detected),
      detail: effectivePose?.detected
        ? `MediaPipe 33-Landmark Upper-Body & Arms Tracker (${bodyVisPct}% visible)`
        : 'MediaPipe 33-Landmark Upper-Body Tracker Ready',
    },
    {
      id: 'yolox',
      label: 'YOLOX-Nano',
      active: Boolean(activeModels.yoloxNano || activeModels.customYolo || activeModels.efficientDet),
      detail: activeModels.yoloxNano ? 'ONNX 416×416 Active' : 'Local Edge Detector Ready',
    },
    {
      id: 'facex',
      label: 'FaceX-Nano 256D',
      active: Boolean(activeModels.faceXNano || visionStats?.biometric?.enrolled),
      detail: visionStats?.biometric?.enrolled ? '256-D Identity Vector Active' : 'Biometric Verifier Ready',
    },
    {
      id: 'minifas',
      label: 'MiniFASNetV2',
      active: Boolean(activeModels.miniFasNetV2 || visionStats?.liveness?.engine === 'minifasnet-v2-onnx'),
      detail:
        visionStats?.liveness?.isReal === false
          ? 'Spoof Alert Triggered'
          : 'Passive Anti-Spoof Liveness Active',
    },
    {
      id: 'silero',
      label: 'Silero VAD v5',
      active: audioStats.vadEngine === 'silero-onnx' || Boolean(audioStats.voiceprintEnrolled),
      detail:
        audioStats.vadEngine === 'silero-onnx'
          ? 'Silero 16kHz ONNX + 26-D MFCC'
          : 'Spectral Parity + 26-D MFCC',
    },
    {
      id: 'tcn',
      label: onnxResult?.modelArch === 'tcn-attention-30x24' ? 'TCN-30×24' : 'Neuro-Sym 30×32',
      active:
        isV7NeuroSym ||
        onnxResult?.modelArch === 'tcn-attention-30x24' ||
        Boolean(onnxResult?.attentionWeights),
      detail: `${onnxRuntimeLabel} · ${latencyMs}${
        fusionAlpha > 0
          ? ` · Symbolic α=${Math.round(fusionAlpha * 100)}%`
          : ' · Özseven (2026) Guardrails Armed'
      }`,
    },
  ];

  const isOfflineOrBuffered = !offlineStatus.online || (offlineStatus.pendingCount ?? 0) > 0;

  const fireSim = (type, label) => {
    setLastTriggerMsg(`Injected: ${label} (${new Date().toLocaleTimeString()})`);
    onRedTeamTrigger?.(type);
  };

  const handleOfflineSimClick = () => {
    setLastTriggerMsg(`Simulating 6s Wi-Fi drop — answers & telemetry buffered locally (${new Date().toLocaleTimeString()})`);
    onSimulateOfflineDrop?.(6000);
  };

  const handleWatermarkToggle = () => {
    const nextState = !watermarkInspectMode;
    setLastTriggerMsg(
      nextState
        ? 'Forensic Micro-Dot Watermark visibility boosted for inspection.'
        : 'Forensic Micro-Dot Watermark returned to imperceptible background mode.'
    );
    onToggleWatermarkInspect?.();
  };

  const handleYoloFile = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setLastTriggerMsg(`Loading custom ONNX model: ${file.name}...`);
    try {
      await onUploadYoloModel?.(file);
      setLastTriggerMsg(`Loaded custom ONNX object detector: ${file.name}`);
    } catch (err) {
      setLastTriggerMsg(`Custom ONNX load notice: ${err?.message || 'Check model format'}`);
    }
    e.target.value = '';
  };

  const audioAlertActive = Boolean(audioStats.lipsyncMismatch || audioStats.secondSpeakerDetected);

  return (
    <section className="telemetry-hud" aria-label="Edge Integrity Monitoring Status">
      <div className="telemetry-hud-row">
        {/* Left: Primary + Companion Feed Thumbnails */}
        <div className="telemetry-feeds-group">
          <div className="camera-viewport camera-viewport--compact">
            <video
              ref={videoRef}
              autoPlay
              playsInline
              muted
              style={{ display: cameraActive ? 'block' : 'none' }}
            />
            <canvas
              ref={overlayCanvasRef}
              className="camera-overlay-canvas"
              style={{ display: showOverlay && cameraActive ? 'block' : 'none' }}
            />
            {!cameraActive && (
              <div className="camera-placeholder">
                <Camera size={18} />
                <span>{demoMode ? 'Simulation Cam Active' : 'Camera Standby'}</span>
              </div>
            )}
            <span className="camera-hud-tag">
              PRIMARY {visionStats?.faceCount != null ? `· ${visionStats.faceCount}F` : ''}
            </span>
          </div>

          <div className="stack-sm" style={{ minWidth: '150px', maxWidth: '195px' }}>
            <div className="row" style={{ gap: '6px' }}>
              <ShieldCheck size={15} color="var(--status-clear)" />
              <strong className="text-xs" style={{ color: 'var(--ink-primary)' }}>
                Edge-Local Processing
              </strong>
            </div>
            <span className="text-xs text-muted">
              100% browser WASM/ONNX analysis; encrypted frames shared only on alert or live pop-in.
            </span>
            <div className="row" style={{ gap: '8px', marginTop: '2px' }}>
              <button
                type="button"
                className="btn btn--secondary btn--sm"
                onClick={onToggleOverlay}
                aria-pressed={showOverlay}
              >
                {showOverlay ? <Eye size={13} /> : <EyeOff size={13} />}
                <span>{showOverlay ? 'Hide AI Mesh' : 'Show AI Mesh'}</span>
              </button>
            </div>
          </div>

          {/* Mobile Peripheral Cam Mini Preview */}
          <div
            className="row"
            style={{
              gap: '10px',
              padding: '8px 10px',
              borderRadius: 'var(--radius-sm)',
              border: '1px solid var(--border-hairline)',
              background: 'var(--bg-subtle)',
            }}
          >
            {companionThumbnail ? (
              <img
                src={companionThumbnail}
                alt="Mobile peripheral camera preview"
                style={{
                  width: '74px',
                  height: '48px',
                  objectFit: 'cover',
                  borderRadius: '4px',
                  background: 'var(--bg-camera)',
                  border: '1px solid var(--border-hairline)',
                }}
              />
            ) : (
              <div
                style={{
                  width: '44px',
                  height: '44px',
                  borderRadius: '4px',
                  background: companionConnected ? 'var(--status-clear-wash)' : 'var(--bg-elevated)',
                  color: companionConnected ? 'var(--status-clear)' : 'var(--ink-muted)',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                }}
              >
                <Smartphone size={18} />
              </div>
            )}
            <div className="stack-sm" style={{ gap: '3px' }}>
              <span className="telemetry-stat-label">Peripheral Cam</span>
              <div className="row" style={{ gap: '5px', flexWrap: 'wrap' }}>
                {companionReconnecting ? (
                  <span
                    className="badge badge--elevated mono"
                    role="status"
                    title={`Transient smartphone reconnect grace window (${graceSeconds}s) — zero penalty while reconnecting`}
                  >
                    <RefreshCw size={11} /> Companion Reconnecting (Grace)
                  </span>
                ) : (
                  <span className={`badge ${companionConnected ? 'badge--clear' : 'badge--elevated'}`}>
                    {companionConnected ? `Paired · Δ${Number(companionTilt).toFixed(0)}°` : 'Unpaired / Optional'}
                  </span>
                )}
                {hasBatteryData && (
                  <span
                    className={`battery-pill mono ${isLowBattery ? 'battery-pill--low' : ''}`}
                    title={
                      isLowBattery
                        ? `Companion smartphone battery low (${companionBattery.level}%, unplugged) — plug in charger`
                        : `Companion smartphone battery ${companionBattery.level}%${companionBattery.charging ? ' (Charging)' : ''}`
                    }
                  >
                    {companionBattery.charging ? (
                      <BatteryCharging size={12} />
                    ) : isLowBattery ? (
                      <BatteryWarning size={12} />
                    ) : (
                      <Battery size={12} />
                    )}
                    {companionBattery.level}%
                  </span>
                )}
              </div>
            </div>
          </div>
        </div>

        {/* Right: Precision Telemetry Metrics, 30s TCN Attention & Evaluator Toggle */}
        <div className="telemetry-metrics-group">
          <div className="telemetry-stat" style={{ minWidth: '116px' }}>
            <span className="telemetry-stat-label">
              <Mic size={11} style={{ verticalAlign: '-1px', marginRight: '3px' }} />
              Audio / MFCC
            </span>
            <div className="audio-meter-track" style={{ marginTop: '4px', height: '6px' }}>
              <div
                className="audio-meter-fill"
                style={{
                  width: `${audioPct}%`,
                  background: audioAlertActive
                    ? 'var(--status-high)'
                    : audioStats.speechActive
                    ? 'var(--status-elevated)'
                    : 'var(--status-clear)',
                }}
              />
            </div>
            <span
              className="text-xs mono"
              style={{
                marginTop: '2px',
                color: audioAlertActive
                  ? 'var(--status-high)'
                  : hasMicWarning
                  ? 'var(--status-elevated)'
                  : 'var(--ink-muted)',
              }}
            >
              {hasMicWarning
                ? micHealth === 'disconnected'
                  ? 'MIC OFFLINE'
                  : 'MIC MUTED'
                : audioStats.secondSpeakerDetected
                ? '2ND SPEAKER'
                : audioStats.lipsyncMismatch
                ? 'LIP MISMATCH'
                : audioStats.speechActive
                ? 'Speech'
                : audioStats.voiceprintEnrolled
                ? 'Quiet · VP OK'
                : 'Quiet'}
            </span>
          </div>

          {/* 30-Second TCN Temporal Attention Sparkline + CheatBench State */}
          <TcnAttentionSparkline
            attentionWeights={onnxResult?.attentionWeights}
            peakSecondOffset={onnxResult?.peakSecondOffset}
            cheatBenchState={onnxResult?.cheatBenchState || 'benign'}
            compact
          />

          <div className="telemetry-stat">
            <span className="telemetry-stat-label">
              <Cpu size={11} style={{ verticalAlign: '-1px', marginRight: '3px' }} />
              Trust · {onnxRuntimeLabel} ({latencyMs})
            </span>
            <div className="row" style={{ gap: '6px' }}>
              <span className="telemetry-stat-val" style={{ fontSize: '0.98rem' }}>
                {trustScore}/100
              </span>
              <span className={riskBadgeClass(riskLevel)}>{riskLevel}</span>
            </div>
            <span
              className="text-xs text-muted"
              style={{ maxWidth: '175px', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}
            >
              {dominantLabel}
            </span>
          </div>

          <button
            type="button"
            className="btn btn--secondary btn--sm"
            onClick={() => setRedTeamOpen((v) => !v)}
            aria-expanded={redTeamOpen}
            title="IT & Faculty Evaluation Simulator"
          >
            <FlaskConical size={14} />
            <span>Red-Team Eval</span>
            {redTeamOpen ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
          </button>
        </div>
      </div>

      {/* v2.0 Sub-Strip: Local Edge AI Model Badges + CLAHE Lighting Fairness + Offline Resilience Pill */}
      <div className="telemetry-substrip">
        <div className="model-badge-strip" aria-label="Active Local Edge AI Models">
          <span className="telemetry-stat-label" style={{ marginRight: '2px' }}>
            Local Edge AI:
          </span>
          {modelBadges.map((m) => (
            <span key={m.id} className="model-chip mono" title={m.detail}>
              <span
                className={`model-chip-dot ${m.active ? 'model-chip-dot--active' : ''}`}
                aria-hidden="true"
              />
              {m.label}
            </span>
          ))}
          {oneEuroSmoothed && (
            <span
              className="v3-pill v3-pill--clear mono"
              title="One-Euro adaptive low-pass filter active on gaze and head-pose kinematics (reduces webcam jitter)"
            >
              <Activity size={11} /> One-Euro Smoothed
            </span>
          )}
          {suppressedStaticCount > 0 && (
            <span
              className="model-chip mono"
              title="Static background objects masked during Step 4 calibration to prevent false alarms"
            >
              BG Mask: {suppressedStaticCount}
            </span>
          )}
        </div>

        {/* v3.0 Resilience Telemetry Pills: ONNX Worker, PerformanceGovernor, Gaze Calibrated, Mic Health, CLAHE, Offline */}
        <div className="v3-resilience-strip">
          {/* Off-main-thread ONNX Worker vs ONNX WASM badge */}
          <span
            className={`v3-pill mono ${isOnnxWorker ? 'v3-pill--worker' : ''}`}
            title={
              isOnnxWorker
                ? 'Tier 2 ONNX inference running off-main-thread in a dedicated Web Worker (zero UI jank)'
                : `Tier 2 ONNX inference running on ${onnxRuntimeLabel}`
            }
          >
            <Cpu size={11} />
            {onnxRuntimeLabel}
          </span>

          {/* Adaptive PerformanceGovernor Tier & rolling p90 latency */}
          <span
            className={`v3-pill mono ${
              perfIsThrottled
                ? 'v3-pill--warn'
                : perfIsBalanced
                ? 'v3-pill--gold'
                : 'v3-pill--clear'
            }`}
            title={
              perfGovernor
                ? `Adaptive PerformanceGovernor: ${perfTier} · p50 ${Math.round(perfGovernor.p50Ms ?? 0)}ms · p90 ${Math.round(perfGovernor.p90Ms ?? 0)}ms`
                : `Adaptive PerformanceGovernor: ${perfTier}`
            }
          >
            <Gauge size={11} />
            {perfTier}
            {perfP90Val != null ? ` · ${perfP90Val}ms` : ''}
          </span>

          {/* Personal Monitor-Angle Gaze Calibration Chip */}
          {isGazeCalibrated && (
            <span
              className="v3-pill v3-pill--clear mono"
              title="Personal monitor-angle center-screen gaze offset calibrated"
            >
              <Crosshair size={11} /> Gaze Calibrated
            </span>
          )}

          {/* Non-Punitive Mic Health Amber Warning Pill */}
          {hasMicWarning && (
            <span
              className="badge badge--elevated mono"
              role="status"
              title="Hardware microphone muted, zero-signal, or disconnected — non-punitive check"
            >
              <MicOff size={12} /> {micWarningLabel}
            </span>
          )}

          {/* Companion Low Battery Warning Pill in Sub-Strip if unplugged < 20% */}
          {isLowBattery && (
            <span
              className="badge badge--elevated mono"
              role="status"
              title="Companion smartphone battery is below 20% and unplugged"
            >
              <BatteryWarning size={12} /> Phone {companionBattery.level}%
            </span>
          )}

          {/* Yoder-Himes (2022) CLAHE Low-Light Fairness Notice — NEVER accusatory */}
          {claheFairnessActive && (
            <span
              className="badge badge--gold"
              title={`Room luminance deficit ${(lightingDeficit * 100).toFixed(0)}%. Adaptive CLAHE normalization active to prevent unfair low-light penalties.`}
            >
              <Sun size={12} /> Low-Light CLAHE Fairness Active
            </span>
          )}

          {/* v4.0 Deterministic Behavioral Telemetry Pills */}
          <span
            className={windowPillClass}
            title={`Main exam window active duty cycle: ${detWindowActivePct.toFixed(1)}% (${deterministicMetrics?.blurCount ?? 0} focus blur event(s))`}
          >
            <AppWindow size={11} /> Window Active {detWindowActivePct.toFixed(1)}%
          </span>

          <span
            className={onScreenPillClass}
            title={`24-zone spatial screen eye-focus rate: ${detOnScreenPct.toFixed(1)}% on-screen`}
          >
            <Eye size={11} /> On-Screen {detOnScreenPct.toFixed(1)}%
          </span>

          <span
            className={cursorExitsPillClass}
            title={
              detDomExitEdge
                ? `Viewport pointer exits: ${detCursorExits} (dominant edge: ${detDomExitEdge.toUpperCase()})${detPostLeaveFlips > 0 ? ` · ${detPostLeaveFlips} post-leave answer flip(s)` : ''}`
                : `Viewport pointer exits: ${detCursorExits}`
            }
          >
            <MousePointer size={11} /> Cursor Exits {detCursorExits}
            {detPostLeaveFlips > 0 ? ` · ${detPostLeaveFlips} Flip${detPostLeaveFlips === 1 ? '' : 's'}` : ''}
          </span>

          <span
            className={guardChipClass}
            title={
              detBannedCount > 0
                ? `Prohibited environment agent detected (${[
                    ...(deterministicMetrics?.bannedExtensions || []),
                    ...(deterministicMetrics?.suspiciousProcesses || []),
                  ].join(', ')})`
                : detDesktopConnected || detExtConnected
                ? `Cryptographic companion lockdown guard active (${guardChipLabel})`
                : 'Standard browser WebGuard active (optional Browser Guard MV3 / Desktop Sentinel not detected)'
            }
          >
            {detBannedCount > 0 ? <ShieldAlert size={11} /> : <Shield size={11} />}
            {guardChipLabel}
            {detBannedCount > 0 ? ` · ${detBannedCount} VIOLATION` : ''}
          </span>

          {/* v6.0 Upper-Body & Arms Visibility Pill */}
          <span
            className={
              hasFormalPoseWarn
                ? 'badge badge--high mono'
                : hasAnyPoseWarn
                ? 'v3-pill v3-pill--warn mono'
                : 'v3-pill v3-pill--clear mono'
            }
            role="status"
            title={
              hasAnyPoseWarn
                ? effectivePoseWarnings[0]?.message || 'Body part out of camera view'
                : `Upper-body & arms visibility: ${bodyVisPct}% (Pose-33 + HandLandmarker corroborated)`
            }
          >
            <Hand size={11} />
            {hasAnyPoseWarn ? `Out of Sight: ${missingPartLabel}` : 'Arms & Torso: Visible'}
          </span>

          {/* v6.0 Real Browser Video Recording Policy Pill & Mode Toggle */}
          <button
            type="button"
            className={`rec-toggle-pill mono ${
              isFullRecMode ? 'rec-toggle-pill--full' : ''
            }`}
            onClick={() => onToggleRecordingMode?.()}
            aria-pressed={isFullRecMode}
            title={
              isFullRecMode
                ? `Full Session Recording active (10s WebM review segments + incident clips). Click to switch to privacy-first Flagged Clips Buffer.`
                : `Privacy-first Flagged Clips rolling 30s buffer active${
                    recorderStatus?.bufferedSeconds ? ` (${recorderStatus.bufferedSeconds}s buffered)` : ''
                  }. Click to switch to Full Session Recording.`
            }
          >
            <span
              className={`rec-dot ${
                isActivelyRecording
                  ? isFullRecMode
                    ? 'rec-dot--full'
                    : 'rec-dot--live'
                  : ''
              }`}
              aria-hidden="true"
            />
            <Video size={11} />
            <span>{recorderPillLabel}</span>
          </button>

          {/* v7.0 EU AI Act Art. 5(1)(f) Compliance Badge (Zero Emotion Inference) */}
          <span
            className="v3-pill v3-pill--clear mono"
            title="EU AI Act Article 5(1)(f) Compliant — Emotion & Stress Inference Permanently Disabled"
          >
            <ShieldCheck size={11} /> EU AI Act Art.5 ✓
          </span>

          {/* ExamSoft-Parity Offline Resilience Pill + AES-256-GCM Encrypted Recovery Backup */}
          <span
            className={`badge mono ${isOfflineOrBuffered ? 'badge--elevated' : 'badge--clear'}`}
            role="status"
            title={`ExamSoft-Parity Offline Sync Queue (${offlineStatus.storageBackend || 'indexeddb'})`}
          >
            {isOfflineOrBuffered ? <WifiOff size={12} /> : <Wifi size={12} />}
            {!offlineStatus.online
              ? `Offline Buffered (${offlineStatus.pendingCount ?? 0} queued)`
              : (offlineStatus.pendingCount ?? 0) > 0
              ? `Syncing (${offlineStatus.pendingCount} queued)`
              : 'Online · Synced'}
          </span>

          {onSaveEncryptedBackup && (
            <button
              type="button"
              className="btn btn--secondary btn--xs mono"
              onClick={onSaveEncryptedBackup}
              disabled={backupSaving}
              title="Export AES-256-GCM encrypted offline recovery file (.veritas.json) for zero-loss Wi-Fi outage backup"
            >
              <Download size={11} />
              <span>{backupSaving ? 'Encrypting...' : 'Save Encrypted Backup'}</span>
            </button>
          )}

          {backupConfirmMsg && (
            <span className="badge badge--clear mono" role="status" aria-live="polite">
              <CheckCircle2 size={11} /> {backupConfirmMsg}
            </span>
          )}
        </div>
      </div>

      {/* v7.0 Live GDPR Art. 22 Symbolic Rule Trace Callout */}
      {triggeredSymbolicRules.length > 0 && (
        <div
          className="gdpr-trace-callout"
          role="status"
          aria-live="polite"
          aria-label="GDPR Article 22 Symbolic Rule Trace"
        >
          <div className="row-between" style={{ gap: '8px' }}>
            <div className="row-wrap" style={{ gap: '6px' }}>
              <Scale size={14} color="var(--accent-navy)" />
              <strong className="text-xs" style={{ color: 'var(--ink-primary)' }}>
                GDPR Art. 22 Symbolic Rule Trace
              </strong>
              <span className="badge badge--navy mono" style={{ fontSize: '0.64rem', padding: '1px 6px' }}>
                Neuro-Sym 30×32
                {fusionAlpha > 0
                  ? ` · Neural ${Math.round((1 - fusionAlpha) * 100)}% / Sym ${Math.round(fusionAlpha * 100)}%`
                  : ''}
              </span>
              <span className="badge badge--clear mono" style={{ fontSize: '0.64rem', padding: '1px 6px' }}>
                No Emotion AI (Art. 5)
              </span>
              {gdprTrace?.humanReviewRequired && (
                <span className="badge badge--gold mono" style={{ fontSize: '0.64rem', padding: '1px 6px' }}>
                  Human Review Required
                </span>
              )}
            </div>
          </div>
          <div className="gdpr-rule-list">
            {triggeredSymbolicRules.map((rule) => (
              <div key={rule.id} className="gdpr-rule-chip">
                <span className="mono gdpr-rule-id">{rule.id}</span>
                <span className="mono gdpr-rule-conf">
                  {Math.round(Number(rule.confidence ?? 0) * 100)}%
                </span>
                {Array.isArray(rule.literals) && rule.literals.length > 0 && (
                  <span className="mono gdpr-rule-literals">
                    {rule.literals.join(' AND ')}
                  </span>
                )}
              </div>
            ))}
          </div>
          {gdprTrace?.humanReadableRationale && (
            <p className="text-xs text-muted" style={{ marginTop: '4px', lineHeight: 1.45 }}>
              {gdprTrace.humanReadableRationale}
            </p>
          )}
        </div>
      )}

      {/* Expandable IT / Faculty Red-Team Evaluation Simulator */}
      {redTeamOpen && (
        <div className="redteam-drawer" role="region" aria-label="Red-Team Evaluation Simulator">
          <div className="row-between">
            <div>
              <strong className="text-xs" style={{ color: 'var(--ink-primary)', letterSpacing: '0.04em', textTransform: 'uppercase' }}>
                IT &amp; Faculty Red-Team Evaluation Simulator (v7.0 Neuro-Symbolic Verification)
              </strong>
              <p className="text-xs text-muted">
                Inject realistic multimodal signals into the live 30×32 Neuro-Symbolic TCN-Attention ONNX model, WebSocket proctor stream, Offline Sync Queue, and Dual-Layer Forensic Watermark without physical props.
              </p>
            </div>
            {yoloStatus && <span className="badge badge--navy mono">{yoloStatus}</span>}
          </div>

          <div className="redteam-btn-grid">
            <button
              type="button"
              className="btn btn--danger-outline btn--sm"
              onClick={() => fireSim('phone_detected', 'Cell Phone in Periphery (0.94)')}
            >
              <AlertTriangle size={13} /> Simulate Cell Phone in Periphery
            </button>

            <button
              type="button"
              className="btn btn--danger-outline btn--sm"
              onClick={() => fireSim('face_spoof', 'Face Spoof / Photo Replay (MiniFASNetV2)')}
            >
              <ScanFace size={13} /> Simulate Face Spoof / Photo Replay
            </button>

            <button
              type="button"
              className="btn btn--danger-outline btn--sm"
              onClick={() => fireSim('second_speaker', 'Second Speaker Voiceprint Drift (MFCC)')}
            >
              <Users size={13} /> Simulate Second Speaker Voiceprint Drift
            </button>

            <button
              type="button"
              className="btn btn--danger-outline btn--sm"
              onClick={() => fireSim('invisible_overlay', 'Invisible AI Overlay Gaze Pattern (Off-DOM)')}
            >
              <Crosshair size={13} /> Simulate Invisible AI Overlay Gaze Pattern
            </button>

            <button
              type="button"
              className="btn btn--danger-outline btn--sm"
              onClick={() => fireSim('audio_lipsync_mismatch', 'External Voice / Lip-Sync Mismatch')}
            >
              <Volume2 size={13} /> Simulate External Voice / Lip-Sync Mismatch
            </button>

            <button
              type="button"
              className="btn btn--secondary btn--sm"
              onClick={() => fireSim('sustained_gaze_away', 'Sustained Off-Screen Gaze (5.2s)')}
            >
              <EyeOff size={13} /> Simulate Sustained Off-Screen Gaze
            </button>

            <button
              type="button"
              className="btn btn--secondary btn--sm"
              onClick={() => fireSim('companion_tilted', 'Companion Phone Tilted / Picked Up (Δ42°)')}
            >
              <Compass size={13} /> Simulate Companion Phone Tilted
            </button>

            <button
              type="button"
              className="btn btn--secondary btn--sm"
              onClick={() => fireSim('tab_switch_copy', 'Tab Switch & Clipboard Copy Attempt')}
            >
              <MonitorOff size={13} /> Simulate Tab Switch / Copy Attempt
            </button>

            <button
              type="button"
              className="btn btn--danger-outline btn--sm"
              onClick={() =>
                fireSim('behavioral_flip', 'Right-Edge Cursor Exits + Window Blur + Post-Blur Answer Flip')
              }
            >
              <ArrowRightLeft size={13} /> Simulate Behavioral Flip &amp; Right-Edge Exits
            </button>

            <button
              type="button"
              className="btn btn--danger-outline btn--sm"
              onClick={() =>
                fireSim('banned_agent_process', 'Banned AI Extension (ChatGPT Sidebar) + Cluely Overlay')
              }
            >
              <ShieldAlert size={13} /> Simulate Banned Extension &amp; Cluely Process
            </button>

            <button
              type="button"
              className="btn btn--danger-outline btn--sm"
              onClick={() =>
                fireSim('arm_out_of_sight', 'Left Arm & Hand Out of Sight + Annotated Evidence Snapshot & Clip')
              }
            >
              <Hand size={13} /> Simulate Arm Out-of-Sight + Evidence Snapshot &amp; Clip
            </button>

            <button
              type="button"
              className="btn btn--danger-outline btn--sm"
              onClick={() =>
                fireSim(
                  'os_llm_overlay',
                  'Renamed Stealth Overlay (WDA_EXCLUDEFROMCAPTURE) + Ollama :11434'
                )
              }
            >
              <Terminal size={13} /> Simulate Renamed Stealth Overlay + Ollama :11434
            </button>

            <button
              type="button"
              className="btn btn--secondary btn--sm"
              onClick={handleOfflineSimClick}
              disabled={offlineStatus.simulatedOffline}
            >
              <WifiOff size={13} />{' '}
              {offlineStatus.simulatedOffline
                ? 'Wi-Fi Drop Active (Buffering...)'
                : 'Simulate 6s Wi-Fi Drop & Offline Queue Recovery'}
            </button>

            <button
              type="button"
              className={`btn btn--sm ${watermarkInspectMode ? 'btn--primary' : 'btn--secondary'}`}
              onClick={handleWatermarkToggle}
              aria-pressed={watermarkInspectMode}
            >
              <QrCode size={13} />{' '}
              {watermarkInspectMode ? 'Hide Forensic Micro-Dot Watermark' : 'Reveal Forensic Micro-Dot Watermark'}
            </button>

            <button
              type="button"
              className="btn btn--gold btn--sm"
              onClick={() => fileInputRef.current?.click()}
            >
              <Upload size={13} /> Upload Custom YOLOv8 .onnx Model
            </button>
            <input
              ref={fileInputRef}
              type="file"
              accept=".onnx"
              style={{ display: 'none' }}
              onChange={handleYoloFile}
            />
          </div>

          {lastTriggerMsg && (
            <div className="text-xs mono" style={{ marginTop: '8px', color: 'var(--accent-navy)' }}>
              → {lastTriggerMsg}
            </div>
          )}
        </div>
      )}
    </section>
  );
}
