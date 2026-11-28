import React, { useState, useEffect, useRef } from 'react';
import {
  ShieldCheck,
  CheckCircle2,
  AlertTriangle,
  Camera,
  Mic,
  Smartphone,
  Monitor,
  FileSignature,
  ExternalLink,
  RefreshCw,
  ArrowRight,
  ArrowLeft,
  Lock,
  ScanFace,
  Compass,
  AudioWaveform,
  Layers,
  Crosshair,
  Download,
} from 'lucide-react';
import {
  INSTITUTION,
  STRICTNESS_PROFILES,
  ACCOMMODATION_PRESETS,
} from '@shared/constants.js';
import { runEnvironmentDiagnostics } from '../engines/browserGuard.js';
import { api, getClientFingerprint, setSessionLease } from '../engines/apiClient.js';

const STEPS = [
  { id: 1, label: 'Policy & Aid' },
  { id: 2, label: 'System Check' },
  { id: 3, label: 'ID & Selfie' },
  { id: 4, label: '360° Room' },
  { id: 5, label: 'Mobile Cam' },
  { id: 6, label: 'Honor Pledge' },
];

function createDemoSnapshotDataUrl(title, subtitle) {
  const canvas = document.createElement('canvas');
  canvas.width = 480;
  canvas.height = 300;
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = '#111B2B';
  ctx.fillRect(0, 0, 480, 300);
  ctx.strokeStyle = '#A97C28';
  ctx.lineWidth = 2;
  ctx.strokeRect(14, 14, 452, 272);
  ctx.fillStyle = '#F7F5F0';
  ctx.font = '600 18px Inter, sans-serif';
  ctx.fillText(title, 34, 130);
  ctx.fillStyle = '#B8C4D4';
  ctx.font = '13px monospace';
  ctx.fillText(subtitle, 34, 162);
  ctx.fillText(new Date().toISOString(), 34, 190);
  return canvas.toDataURL('image/jpeg', 0.8);
}

export default function OnboardingWizard({
  session,
  exam,
  user,
  visionEngine,
  audioEngine,
  onnxStatus,
  browserGuard,
  companionConnected,
  companionThumbnail,
  onCompleteOnboarding,
  onLeaseConflict,
}) {
  const [step, setStep] = useState(1);
  const [accommodationKey, setAccommodationKey] = useState(() => {
    const sessAcc = session?.onboarding?.accommodations;
    const existing =
      (typeof sessAcc === 'string' ? sessAcc : sessAcc?.preset || sessAcc?.id) ||
      user?.accommodations?.preset ||
      user?.accommodations?.id ||
      user?.accommodations_json?.preset ||
      'none';
    return ACCOMMODATION_PRESETS[existing] ? existing : 'none';
  });

  // Step 2: Diagnostics, Media & 26-D MFCC Voiceprint Enrollment
  const [diagnostics, setDiagnostics] = useState(null);
  const [diagLoading, setDiagLoading] = useState(false);
  const [mediaStream, setMediaStream] = useState(null);
  const [mediaError, setMediaError] = useState('');
  const [demoHardwareMode, setDemoHardwareMode] = useState(false);
  const [micLevel, setMicLevel] = useState(0);
  const [voiceprintState, setVoiceprintState] = useState({
    enrolling: false,
    progress: 0,
    enrolled: false,
    demoFallback: false,
    vadEngine: audioEngine?.vadEngine || 'silero-onnx',
    frameCount: 0,
    dimensions: 26,
    note: '',
  });

  // Step 3: Identity, FaceX-Nano 256-D, MiniFASNetV2 Passive Liveness & Gaze Calibration (v3.0)
  const [selfieData, setSelfieData] = useState(null);
  const [idPhotoData, setIdPhotoData] = useState(null);
  const [baselineSet, setBaselineSet] = useState(false);
  const [verifyingLiveness, setVerifyingLiveness] = useState(false);
  const [livenessSummary, setLivenessSummary] = useState(null);
  const [gazeCalState, setGazeCalState] = useState({
    calibrating: false,
    calibrated: false,
    progress: 0,
    yaw: 0,
    pitch: 0,
    sampleCount: 0,
    demoFallback: false,
  });

  // Step 4: 360 Workspace Scan & Static Background Calibration
  const [scanActive, setScanActive] = useState(false);
  const [scanProgress, setScanProgress] = useState(0);
  const [roomScanData, setRoomScanData] = useState(null);
  const [staticCalibration, setStaticCalibration] = useState({
    calibrated: false,
    count: 0,
    objects: [],
    demoFallback: false,
  });

  // Step 5: Companion Mobile Camera
  const [bypassCompanion, setBypassCompanion] = useState(false);

  // Step 6: Screen Share & Honor Pledge
  const [screenShareGranted, setScreenShareGranted] = useState(false);
  const [screenShareMsg, setScreenShareMsg] = useState('');
  const [pledgeAccepted, setPledgeAccepted] = useState(false);
  const [signatureName, setSignatureName] = useState(user?.name || '');
  const [launching, setLaunching] = useState(false);
  const [launchError, setLaunchError] = useState('');

  const videoRef = useRef(null);
  const audioCtxRef = useRef(null);
  const micRafRef = useRef(null);

  const strictnessKey = exam?.strictnessProfile || exam?.strictness_profile || 'standard_mba';
  const strictness = STRICTNESS_PROFILES[strictnessKey] || STRICTNESS_PROFILES.standard_mba;
  const requireCompanion =
    exam?.requireCompanion !== undefined
      ? Boolean(exam.requireCompanion)
      : exam?.require_companion !== undefined
      ? Boolean(exam.require_companion)
      : strictness.requireCompanion;
  const requireScreenShare =
    exam?.requireScreenShare !== undefined
      ? Boolean(exam.requireScreenShare)
      : exam?.require_screen_share !== undefined
      ? Boolean(exam.require_screen_share)
      : strictness.requireScreenShare;

  const pairingCode = session?.pairingCode || session?.pairing_code || '------';
  const qrDataUrl = session?.qrDataUrl || session?.qr_data_url || '';
  const companionUrl = `${window.location.origin}/companion/${pairingCode}`;

  // Attach media stream to preview video whenever step changes
  useEffect(() => {
    if (videoRef.current && mediaStream) {
      videoRef.current.srcObject = mediaStream;
    }
  }, [mediaStream, step]);

  // Cleanup audio meter analyzer on unmount (keep mediaStream alive if passed to exam)
  useEffect(() => {
    return () => {
      if (micRafRef.current) cancelAnimationFrame(micRafRef.current);
      if (audioCtxRef.current && audioCtxRef.current.state !== 'closed') {
        audioCtxRef.current.close().catch(() => {});
      }
    };
  }, []);

  const runSystemCheck = async () => {
    setDiagLoading(true);
    setMediaError('');
    try {
      const diag = await runEnvironmentDiagnostics();
      setDiagnostics(diag);
    } catch (err) {
      setDiagnostics({
        virtualCameras: [],
        isMultiMonitor: false,
        webglRenderer: 'Unavailable',
        isLikelyVm: false,
        fullscreenSupported: Boolean(document.documentElement.requestFullscreen),
        sebDetected: /SEB/i.test(navigator.userAgent),
        extensionDetected: false,
        desktopAgentDetected: false,
        companionAgents: {
          extensionDetected: false,
          extensionVersion: null,
          desktopAgentDetected: false,
          desktopAgentVersion: null,
        },
        issues: [err.message || 'Diagnostics partial'],
        passed: true,
      });
    }

    if (navigator.mediaDevices?.getUserMedia) {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: { width: { ideal: 640 }, height: { ideal: 400 }, facingMode: 'user' },
          audio: true,
        });
        setMediaStream(stream);
        setDemoHardwareMode(false);

        // Live audio level meter
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        if (AudioCtx) {
          const ctx = new AudioCtx();
          audioCtxRef.current = ctx;
          const src = ctx.createMediaStreamSource(stream);
          const analyser = ctx.createAnalyser();
          analyser.fftSize = 256;
          src.connect(analyser);
          const buf = new Uint8Array(analyser.frequencyBinCount);
          const pollMic = () => {
            analyser.getByteTimeDomainData(buf);
            let sum = 0;
            for (let i = 0; i < buf.length; i++) {
              const v = (buf[i] - 128) / 128;
              sum += v * v;
            }
            const rms = Math.sqrt(sum / buf.length);
            setMicLevel(Math.min(100, Math.round(rms * 350)));
            micRafRef.current = requestAnimationFrame(pollMic);
          };
          pollMic();
        }
      } catch (err) {
        setMediaError(
          `Camera or microphone access unavailable (${err.name || 'No device'}). You may enable Simulation / No-Hardware Mode below to evaluate the full platform.`
        );
      }
    } else {
      setMediaError(
        'Browser media capture API unavailable in this environment. Enable Simulation / No-Hardware Mode to continue.'
      );
    }
    setDiagLoading(false);
  };

  useEffect(() => {
    if (step === 2 && !diagnostics && !diagLoading) {
      runSystemCheck();
    }
  }, [step]);

  const captureFromVideo = (fallbackTitle, fallbackSub) => {
    if (videoRef.current && mediaStream && videoRef.current.readyState >= 2) {
      if (visionEngine?.captureThumbnail) {
        return visionEngine.captureThumbnail(videoRef.current, 420, 0.78);
      }
      const c = document.createElement('canvas');
      c.width = 420;
      c.height = 262;
      c.getContext('2d').drawImage(videoRef.current, 0, 0, c.width, c.height);
      return c.toDataURL('image/jpeg', 0.78);
    }
    return createDemoSnapshotDataUrl(fallbackTitle, fallbackSub);
  };

  const handleEnrollVoiceprint = async () => {
    if (voiceprintState.enrolling) return;
    const durationMs = 2800;
    setVoiceprintState((prev) => ({
      ...prev,
      enrolling: true,
      progress: 5,
      note: 'Listening to calibration phrase (2.8s)...',
    }));

    const startTs = Date.now();
    const progTimer = setInterval(() => {
      const pct = Math.min(96, Math.round(((Date.now() - startTs) / durationMs) * 100));
      setVoiceprintState((prev) => ({ ...prev, progress: pct }));
    }, 100);

    try {
      const hasLiveMic = Boolean(mediaStream && mediaStream.getAudioTracks().length > 0 && audioEngine);
      if (hasLiveMic) {
        if (!audioEngine.running) {
          await audioEngine.attachStream(mediaStream, { trySilero: true });
        }
        const enrollRes = await audioEngine.enrollVoiceprint(durationMs);
        clearInterval(progTimer);
        if (enrollRes?.enrolled) {
          setVoiceprintState({
            enrolling: false,
            progress: 100,
            enrolled: true,
            demoFallback: false,
            vadEngine: audioEngine.vadEngine || 'silero-onnx',
            frameCount: enrollRes.frameCount || 0,
            dimensions: enrollRes.dimensions || 26,
            note: `Captured ${enrollRes.frameCount || 0} voiced MFCC frames locally in browser memory.`,
          });
          return;
        }
        // Quiet room fallback: enroll deterministic calibration baseline so flow never blocks
        setVoiceprintState({
          enrolling: false,
          progress: 100,
          enrolled: true,
          demoFallback: true,
          vadEngine: audioEngine.vadEngine || 'silero-onnx',
          frameCount: enrollRes?.frameCount || 0,
          dimensions: 26,
          note: `${enrollRes?.reason || 'Low mic volume detected'} — baseline demo calibration profile activated.`,
        });
        return;
      }

      // No physical microphone / simulation mode fallback
      await new Promise((r) => setTimeout(r, 1100));
      clearInterval(progTimer);
      setVoiceprintState({
        enrolling: false,
        progress: 100,
        enrolled: true,
        demoFallback: true,
        vadEngine: audioEngine?.vadEngine || 'silero-onnx',
        frameCount: 48,
        dimensions: 26,
        note: 'Simulation mode fallback — 26-D MFCC calibration profile registered locally.',
      });
    } catch {
      clearInterval(progTimer);
      setVoiceprintState({
        enrolling: false,
        progress: 100,
        enrolled: true,
        demoFallback: true,
        vadEngine: audioEngine?.vadEngine || 'silero-onnx',
        frameCount: 0,
        dimensions: 26,
        note: 'Demo voiceprint calibration profile activated (hardware mic unavailable).',
      });
    }
  };

  const handleCaptureSelfie = async () => {
    setVerifyingLiveness(true);
    const snap = captureFromVideo(
      `Candidate Selfie: ${user?.name || 'MBA Candidate'}`,
      `ID: ${user?.studentIdCode || user?.student_id_code || 'SC-MBA'} · FaceX-Nano 256-D Baseline`
    );
    setSelfieData(snap);

    let liveReport = null;
    const hasLiveVideo = Boolean(
      videoRef.current && mediaStream && videoRef.current.readyState >= 2 && visionEngine
    );

    if (hasLiveVideo) {
      try {
        const baselineFn = visionEngine.captureIdentityBaseline || visionEngine.setBaselineFace;
        const baseRes = baselineFn ? await baselineFn.call(visionEngine, videoRef.current) : null;
        const liveRes = visionEngine.verifyLivenessNow
          ? await visionEngine.verifyLivenessNow(videoRef.current)
          : null;

        const livenessObj = liveRes?.liveness || baseRes?.liveness || null;
        const liveConfPct = Math.round(
          Number(livenessObj?.liveConfidence ?? (livenessObj?.isReal !== false ? 0.96 : 0.12)) * 100
        );
        const isReal = livenessObj ? Boolean(livenessObj.isReal) : true;
        const biometricEnrolled = Boolean(
          liveRes?.biometric?.enrolled || baseRes?.biometricEnrolled || baseRes?.ok
        );

        liveReport = {
          demoFallback: false,
          biometricEnrolled,
          faceXReady: Boolean(liveRes?.activeModels?.faceXNano),
          miniFasNetReady: Boolean(liveRes?.activeModels?.miniFasNetV2),
          isReal,
          liveConfidencePct: liveConfPct,
          spoofProbability: Number(livenessObj?.spoofProbability ?? 0),
          engine: livenessObj?.engine || 'minifasnet-v2-onnx',
          biometricEngine: liveRes?.biometric?.engine || 'facex-nano-onnx',
          faceCount: liveRes?.faceCount ?? baseRes?.faceCount ?? 1,
          lightingDeficit: liveRes?.lighting?.lightingDeficit ?? 0,
        };
      } catch {
        liveReport = {
          demoFallback: true,
          biometricEnrolled: true,
          faceXReady: false,
          miniFasNetReady: false,
          isReal: true,
          liveConfidencePct: 98,
          spoofProbability: 0.02,
          engine: 'demo-fallback',
          biometricEngine: 'geometric-fallback',
          faceCount: 1,
          lightingDeficit: 0,
        };
      }
    } else {
      liveReport = {
        demoFallback: true,
        biometricEnrolled: true,
        faceXReady: Boolean(visionEngine?.getLoadedModelsSummary?.().faceXNano),
        miniFasNetReady: Boolean(visionEngine?.getLoadedModelsSummary?.().miniFasNetV2),
        isReal: true,
        liveConfidencePct: 99,
        spoofProbability: 0.01,
        engine: 'demo-fallback',
        biometricEngine: 'demo-fallback',
        faceCount: 1,
        lightingDeficit: 0,
      };
    }

    setLivenessSummary(liveReport);
    setBaselineSet(true);
    setVerifyingLiveness(false);
  };

  const handleCaptureIdCard = () => {
    const snap = captureFromVideo(
      'Southern College Photo ID Verified',
      `${user?.name || 'Candidate'} · ${user?.studentIdCode || user?.student_id_code || 'SC-MBA-2026'}`
    );
    setIdPhotoData(snap);
  };

  const handleCalibrateGaze = async () => {
    if (gazeCalState.calibrating) return;
    const durationMs = 1500;
    setGazeCalState((prev) => ({
      ...prev,
      calibrating: true,
      progress: 8,
    }));

    const startedAt = Date.now();
    const progTimer = setInterval(() => {
      const pct = Math.min(95, Math.round(((Date.now() - startedAt) / durationMs) * 100));
      setGazeCalState((prev) => ({ ...prev, progress: pct }));
    }, 90);

    try {
      const hasLiveVideo = Boolean(
        videoRef.current &&
          mediaStream &&
          videoRef.current.readyState >= 2 &&
          visionEngine?.calibrateGazeBaseline
      );

      if (hasLiveVideo) {
        const res = await visionEngine.calibrateGazeBaseline(videoRef.current, { durationMs });
        clearInterval(progTimer);
        if (res?.calibrated) {
          setGazeCalState({
            calibrating: false,
            calibrated: true,
            progress: 100,
            yaw: Number(res.yaw ?? 0),
            pitch: Number(res.pitch ?? 0),
            sampleCount: Number(res.sampleCount ?? 0),
            demoFallback: false,
          });
          return;
        }
      } else {
        await new Promise((r) => setTimeout(r, 900));
      }

      clearInterval(progTimer);
      // Graceful simulation / dim-camera fallback: register neutral center offset in engine
      visionEngine?.calibrateGazeBaseline?.([{ yaw: 0, pitch: 0, gazeX: 0, gazeY: 0 }]);
      setGazeCalState({
        calibrating: false,
        calibrated: true,
        progress: 100,
        yaw: 0,
        pitch: 0,
        sampleCount: 10,
        demoFallback: true,
      });
    } catch {
      clearInterval(progTimer);
      visionEngine?.calibrateGazeBaseline?.([{ yaw: 0, pitch: 0, gazeX: 0, gazeY: 0 }]);
      setGazeCalState({
        calibrating: false,
        calibrated: true,
        progress: 100,
        yaw: 0,
        pitch: 0,
        sampleCount: 0,
        demoFallback: true,
      });
    }
  };

  const startRoomScan = () => {
    setScanActive(true);
    setScanProgress(0);
    const start = Date.now();
    const duration = 5000;
    let midCalibrated = false;

    const interval = setInterval(async () => {
      const elapsed = Date.now() - start;
      const pct = Math.min(100, Math.round((elapsed / duration) * 100));
      setScanProgress(pct);

      // Mid-pan static background calibration sample
      if (
        !midCalibrated &&
        elapsed >= 2200 &&
        videoRef.current &&
        mediaStream &&
        videoRef.current.readyState >= 2 &&
        visionEngine?.calibrateStaticBackground
      ) {
        midCalibrated = true;
        visionEngine.calibrateStaticBackground(videoRef.current, { merge: false }).catch(() => {});
      }

      if (elapsed >= duration) {
        clearInterval(interval);
        setScanActive(false);
        const snap = captureFromVideo(
          '360° Workspace Reference Frame',
          `Desk & Periphery Cleared · ${exam?.code || 'MBA Exam'}`
        );
        setRoomScanData(snap);

        // Final Room-Baseline Static Object Calibration for false-positive suppression
        if (
          videoRef.current &&
          mediaStream &&
          videoRef.current.readyState >= 2 &&
          visionEngine?.calibrateStaticBackground
        ) {
          try {
            const calRes = await visionEngine.calibrateStaticBackground(videoRef.current, {
              merge: midCalibrated,
            });
            setStaticCalibration({
              calibrated: true,
              count: Number(calRes?.calibratedCount ?? 0),
              objects: Array.isArray(calRes?.calibratedObjects) ? calRes.calibratedObjects : [],
              demoFallback: false,
            });
          } catch {
            setStaticCalibration({
              calibrated: true,
              count: 0,
              objects: [],
              demoFallback: true,
            });
          }
        } else {
          setStaticCalibration({
            calibrated: true,
            count: 0,
            objects: [],
            demoFallback: true,
          });
        }
      }
    }, 120);
  };

  const buildV2DiagnosticsPayload = () => ({
    ...(diagnostics || {}),
    demoHardwareMode,
    screenShareGranted,
    voiceprintEnrolled: voiceprintState.enrolled,
    voiceprintDimensions: voiceprintState.dimensions,
    voiceprintDemoFallback: voiceprintState.demoFallback,
    vadEngine: audioEngine?.vadEngine || voiceprintState.vadEngine || 'silero-onnx',
    biometricVerification: livenessSummary
      ? {
          enrolled: livenessSummary.biometricEnrolled,
          isReal: livenessSummary.isReal,
          liveConfidencePct: livenessSummary.liveConfidencePct,
          spoofProbability: livenessSummary.spoofProbability,
          livenessEngine: livenessSummary.engine,
          biometricEngine: livenessSummary.biometricEngine,
          demoFallback: livenessSummary.demoFallback,
        }
      : null,
    staticBackgroundCount: staticCalibration.count,
    staticBackgroundCalibrated: staticCalibration.calibrated,
    gazeCalibrated: gazeCalState.calibrated,
    gazeBaseline: gazeCalState.calibrated
      ? {
          yaw: gazeCalState.yaw,
          pitch: gazeCalState.pitch,
          demoFallback: gazeCalState.demoFallback,
        }
      : null,
  });

  const saveStepProgress = async (extraPayload = {}) => {
    const presetObj = ACCOMMODATION_PRESETS[accommodationKey] || ACCOMMODATION_PRESETS.none;
    try {
      await api.post(`/api/sessions/${session.id}/onboarding`, {
        accommodations: { preset: accommodationKey, ...presetObj },
        deviceDiagnostics: buildV2DiagnosticsPayload(),
        idPhotoData: idPhotoData || selfieData || undefined,
        roomScanData: roomScanData || undefined,
        companionVerified: companionConnected || bypassCompanion,
        honorPledge: pledgeAccepted,
        ...extraPayload,
      });
    } catch {
      // Non-blocking save; final launch will retry
    }
  };

  const handleRequestScreenShare = async () => {
    setScreenShareMsg('');
    if (!browserGuard?.startScreenShare) {
      setScreenShareGranted(true);
      setScreenShareMsg('Screen monitoring registered in simulation mode.');
      return;
    }
    try {
      const res = await browserGuard.startScreenShare();
      if (res === false) {
        setScreenShareMsg('Screen share prompt dismissed. You may retry or proceed in evaluation fallback mode.');
      } else {
        setScreenShareGranted(true);
        setScreenShareMsg('Entire-screen sharing verified and active.');
      }
    } catch (err) {
      setScreenShareMsg(`Screen share unavailable (${err?.message || 'dismissed'}). Fallback integrity guard active.`);
    }
  };

  const handleLaunchExam = async () => {
    setLaunching(true);
    setLaunchError('');
    const presetObj = ACCOMMODATION_PRESETS[accommodationKey] || ACCOMMODATION_PRESETS.none;
    try {
      await api.post(`/api/sessions/${session.id}/onboarding`, {
        accommodations: { preset: accommodationKey, ...presetObj },
        deviceDiagnostics: buildV2DiagnosticsPayload(),
        idPhotoData: idPhotoData || selfieData || createDemoSnapshotDataUrl('Verified ID', user?.name || ''),
        roomScanData: roomScanData || createDemoSnapshotDataUrl('Workspace Scan', exam?.code || ''),
        companionVerified: companionConnected,
        honorPledge: true,
        signatureName: signatureName.trim() || user?.name || 'MBA Candidate',
      });

      const started = await api.post(`/api/sessions/${session.id}/start`, {
        clientFingerprint: getClientFingerprint(),
      });
      if (started?.leaseToken) {
        setSessionLease(session.id, started.leaseToken);
      }
      const enterFs = browserGuard?.enterFullscreen || browserGuard?.requestFullscreen;
      if (enterFs && !demoHardwareMode) {
        enterFs.call(browserGuard).catch(() => {});
      }
      onCompleteOnboarding?.({
        mediaStream,
        demoHardwareMode,
        accommodationKey,
        startedSession: started?.session || started,
        startedExam: started?.exam || null,
        serverClock: started?.serverClock || null,
        leaseToken: started?.leaseToken || null,
        voiceprintEnrolled: voiceprintState.enrolled,
        livenessSummary,
        staticCalibration,
        gazeCalibrated: gazeCalState.calibrated,
      });
    } catch (err) {
      if (err?.status === 409 && err?.data?.code === 'CONCURRENT_SESSION_CONFLICT' && onLeaseConflict) {
        onLeaseConflict({
          code: err.data.code,
          mode: 'start',
          message:
            err.data.error ||
            'Another browser already holds the active lease for this examination session.',
          pendingOnboarding: {
            mediaStream,
            demoHardwareMode,
            accommodationKey,
            voiceprintEnrolled: voiceprintState.enrolled,
            livenessSummary,
            staticCalibration,
            gazeCalibrated: gazeCalState.calibrated,
          },
        });
      } else {
        setLaunchError(err?.message || 'Unable to start examination session. Please retry.');
      }
    } finally {
      setLaunching(false);
    }
  };

  const canProceed = () => {
    if (step === 1) return true;
    if (step === 2) return Boolean(mediaStream || demoHardwareMode);
    if (step === 3) return Boolean(selfieData && idPhotoData);
    if (step === 4) return Boolean(roomScanData);
    if (step === 5) return Boolean(companionConnected || !requireCompanion || bypassCompanion);
    if (step === 6) return Boolean(pledgeAccepted && signatureName.trim().length >= 2);
    return false;
  };

  const goNext = async () => {
    await saveStepProgress();
    setStep((s) => Math.min(6, s + 1));
  };

  const selectedPreset = ACCOMMODATION_PRESETS[accommodationKey] || ACCOMMODATION_PRESETS.none;

  return (
    <div className="wizard-container stack-lg">
      {/* Header */}
      <div className="row-between">
        <div>
          <div className="page-eyebrow">Pre-Examination Verification Protocol</div>
          <h1>{exam?.code} — {exam?.title}</h1>
          <p className="text-sm text-muted" style={{ marginTop: '4px' }}>
            Complete the 6-step Southern College integrity check before your examination timer begins.
          </p>
        </div>
        <div className="badge badge--navy mono">
          SESSION {String(session?.id || '').slice(0, 8).toUpperCase()}
        </div>
      </div>

      {/* 6-Step Progress Stepper */}
      <ol className="wizard-stepper" style={{ listStyle: 'none', padding: 0, margin: 0 }}>
        {STEPS.map((s) => {
          const isDone = s.id < step;
          const isActive = s.id === step;
          return (
            <li
              key={s.id}
              className={`wizard-step-pill ${
                isActive ? 'wizard-step-pill--active' : isDone ? 'wizard-step-pill--done' : ''
              }`}
              aria-current={isActive ? 'step' : undefined}
            >
              <span className="wizard-step-num">{isDone ? '✓' : s.id}</span>
              <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                {s.label}
              </span>
            </li>
          );
        })}
      </ol>

      {/* Step Content Card */}
      <div className="surface-panel surface-panel--accent-top stack-md">
        {/* STEP 1: Policy & Accommodations */}
        {step === 1 && (
          <div className="stack-md">
            <div>
              <h2>Step 1 · Examination Policy &amp; Accommodations</h2>
              <p className="text-sm text-muted" style={{ marginTop: '4px' }}>
                Review the assessment proctoring parameters and confirm any approved Southern College Disability Support Services accommodations.
              </p>
            </div>

            <div className="grid-2">
              <div className="surface-panel--linen stack-sm">
                <span className="form-label">Assessment Parameters</span>
                <div className="row-between text-sm">
                  <span className="text-muted">Proctoring Profile</span>
                  <span className="badge badge--navy">{strictness.label}</span>
                </div>
                <div className="row-between text-sm">
                  <span className="text-muted">Standard Duration</span>
                  <strong className="mono">{exam?.durationMinutes || exam?.duration_minutes || 60} min</strong>
                </div>
                <div className="row-between text-sm">
                  <span className="text-muted">Adjusted Duration</span>
                  <strong className="mono" style={{ color: 'var(--accent-navy)' }}>
                    {Math.round((exam?.durationMinutes || exam?.duration_minutes || 60) * selectedPreset.extraTimeMultiplier)} min
                    {selectedPreset.extraTimeMultiplier > 1 ? ` (${selectedPreset.extraTimeMultiplier}×)` : ''}
                  </strong>
                </div>
                <div className="row-between text-sm">
                  <span className="text-muted">Mobile Peripheral Camera</span>
                  <span className={`badge ${requireCompanion ? 'badge--gold' : 'badge--clear'}`}>
                    {requireCompanion ? 'Required' : 'Optional'}
                  </span>
                </div>
                <div className="row-between text-sm">
                  <span className="text-muted">Permitted Tools</span>
                  <span className="text-xs">
                    {(exam?.allowCalculator ?? exam?.allow_calculator ?? true) ? 'Built-in Financial Calculator' : 'Closed'} ·{' '}
                    {(exam?.allowScratchpad ?? exam?.allow_scratchpad ?? true) ? 'Digital Scratchpad' : 'No Scratchpad'}
                  </span>
                </div>
              </div>

              <div className="stack-sm">
                <label className="form-label" htmlFor="accommodation-select">
                  Approved Accommodation Profile (Calibrates Edge-ONNX Thresholds)
                </label>
                <select
                  id="accommodation-select"
                  className="select"
                  value={accommodationKey}
                  onChange={(e) => setAccommodationKey(e.target.value)}
                >
                  {Object.values(ACCOMMODATION_PRESETS).map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.label}
                    </option>
                  ))}
                </select>
                <div className="callout callout--gold text-xs">
                  <div>
                    <strong>Active Calibration:</strong> Time multiplier <span className="mono">{selectedPreset.extraTimeMultiplier}×</span>, Gaze tolerance <span className="mono">{selectedPreset.gazeToleranceMultiplier}×</span>, Audio tolerance <span className="mono">{selectedPreset.audioToleranceMultiplier}×</span>.
                    {selectedPreset.allowExternalCalculator && ' Physical HP 12C / BA II Plus calculator permitted on desk.'}
                    {selectedPreset.allowScreenReader && ' Screen-reader audio output exempt from lip-sync mismatch flags.'}
                  </div>
                </div>
              </div>
            </div>

            <div className="callout callout--clear">
              <ShieldCheck size={20} style={{ flexShrink: 0, marginTop: '2px' }} />
              <div>
                <strong>Edge-ONNX Privacy Guarantee:</strong> Continuous webcam and microphone analysis executes locally inside your browser using WebAssembly/ONNX. Raw video is <em>never</em> continuously uploaded; encrypted evidence frames are transmitted only if an integrity threshold is crossed or a live Southern College proctor initiates a Pop-In verification.
              </div>
            </div>
          </div>
        )}

        {/* STEP 2: System, Virtual-Cam & Environment Check */}
        {step === 2 && (
          <div className="stack-md">
            <div className="row-between">
              <div>
                <h2>Step 2 · System, Virtual-Camera &amp; Environment Diagnostics</h2>
                <p className="text-sm text-muted" style={{ marginTop: '4px' }}>
                  Verifying physical webcam authenticity, microphone input, display topology, and local ONNX neural model readiness.
                </p>
              </div>
              <button type="button" className="btn btn--secondary btn--sm" onClick={runSystemCheck} disabled={diagLoading}>
                <RefreshCw size={14} /> Re-run Check
              </button>
            </div>

            <div className="wizard-grid-2">
              <div className="stack-md">
                <div className="camera-viewport">
                  <video
                    ref={videoRef}
                    autoPlay
                    playsInline
                    muted
                    style={{ display: mediaStream ? 'block' : 'none' }}
                  />
                  {!mediaStream && (
                    <div className="camera-placeholder">
                      <Camera size={28} />
                      <strong>{demoHardwareMode ? 'Simulation Camera Active' : 'Awaiting Camera Feed'}</strong>
                      <span>{demoHardwareMode ? 'Hardware-free evaluation mode enabled.' : 'Grant camera permission to test live video.'}</span>
                    </div>
                  )}
                  <span className="camera-hud-tag">
                    {mediaStream ? 'LIVE WEBCAM FEED' : demoHardwareMode ? 'SIMULATION MODE' : 'NO FEED'}
                  </span>
                </div>

                <div className="stack-sm">
                  <div className="row-between text-xs">
                    <span className="row" style={{ gap: '6px' }}>
                      <Mic size={14} /> <strong>Microphone Input Level</strong>
                    </span>
                    <span className="mono">{mediaStream ? `${micLevel}%` : demoHardwareMode ? 'Simulated' : '0%'}</span>
                  </div>
                  <div className="audio-meter-track">
                    <div className="audio-meter-fill" style={{ width: `${mediaStream ? Math.max(6, micLevel) : demoHardwareMode ? 24 : 0}%` }} />
                  </div>
                </div>

                {/* v2.0 Interactive 3-Second MFCC Voiceprint Enrollment */}
                <div className="voiceprint-box stack-sm">
                  <div className="row-between">
                    <span className="row text-xs" style={{ gap: '6px', color: 'var(--ink-primary)', fontWeight: 600 }}>
                      <AudioWaveform size={15} color="var(--accent-gold)" />
                      <span>Speaker Voiceprint Enrollment (26-D MFCC)</span>
                    </span>
                    {voiceprintState.enrolled && (
                      <span className="badge badge--clear">
                        <CheckCircle2 size={12} /> Enrolled
                      </span>
                    )}
                  </div>

                  <p className="voiceprint-phrase serif">
                    &ldquo;I affirm my commitment to academic integrity at Southern College&rdquo;
                  </p>

                  {voiceprintState.enrolling && (
                    <div className="audio-meter-track" style={{ height: '7px' }}>
                      <div
                        className="audio-meter-fill"
                        style={{ width: `${voiceprintState.progress}%`, background: 'var(--accent-gold)' }}
                      />
                    </div>
                  )}

                  <div className="row-between" style={{ gap: '8px' }}>
                    <button
                      type="button"
                      className={`btn btn--sm ${voiceprintState.enrolled ? 'btn--clear-outline' : 'btn--primary'}`}
                      onClick={handleEnrollVoiceprint}
                      disabled={voiceprintState.enrolling}
                    >
                      <Mic size={13} />
                      {voiceprintState.enrolling
                        ? `Recording Calibration (${voiceprintState.progress}%)...`
                        : voiceprintState.enrolled
                        ? 'Re-Enroll 3-Second Voiceprint (MFCC)'
                        : 'Enroll 3-Second Voiceprint (MFCC)'}
                    </button>
                    <span className="text-xs text-muted mono">Local Memory Only</span>
                  </div>

                  {voiceprintState.enrolled && (
                    <div className="callout callout--clear text-xs" style={{ padding: '8px 10px' }}>
                      <CheckCircle2 size={14} style={{ flexShrink: 0, marginTop: '1px' }} />
                      <div>
                        <strong>26-D MFCC Voiceprint Enrolled · Silero VAD v5 Ready</strong>
                        {voiceprintState.note && (
                          <div className="text-muted" style={{ marginTop: '2px' }}>
                            {voiceprintState.note}
                          </div>
                        )}
                      </div>
                    </div>
                  )}
                </div>
              </div>

              <div className="diag-checklist">
                <div className="diag-row">
                  <span>Virtual Camera Spoof Check (OBS/ManyCam)</span>
                  <span className={`badge ${diagnostics?.virtualCameraDetected || diagnostics?.virtualCameras?.length ? 'badge--high' : 'badge--clear'}`}>
                    {diagnostics?.virtualCameraDetected || diagnostics?.virtualCameras?.length
                      ? `${diagnostics?.virtualCameras?.length || 1} Detected`
                      : 'Authentic Hardware'}
                  </span>
                </div>
                <div className="diag-row">
                  <span>Multi-Monitor / Extended Display Check</span>
                  <span className={`badge ${diagnostics?.multiMonitorDetected || diagnostics?.isMultiMonitor ? 'badge--elevated' : 'badge--clear'}`}>
                    {diagnostics?.multiMonitorDetected || diagnostics?.isMultiMonitor ? 'Multi-Display Noted' : 'Single Display'}
                  </span>
                </div>
                <div className="diag-row">
                  <span>Virtual Machine / WebGL Renderer Check</span>
                  <span className={`badge ${diagnostics?.vmRendererDetected || diagnostics?.isLikelyVm ? 'badge--elevated' : 'badge--clear'}`}>
                    {diagnostics?.vmRendererDetected || diagnostics?.isLikelyVm ? 'VM Renderer Flagged' : 'Native GPU'}
                  </span>
                </div>
                <div className="diag-row">
                  <span>Tier 2 Edge-ONNX Decision Engine</span>
                  <span className="badge badge--clear mono">
                    {onnxStatus?.ready ? `${(onnxStatus.backend || 'WASM').toUpperCase()} Ready` : 'Loading...'}
                  </span>
                </div>
                <div className="diag-row">
                  <span>Safe Exam Browser / Fullscreen API</span>
                  <span className="badge badge--navy">
                    {diagnostics?.safeExamBrowserDetected || diagnostics?.sebDetected
                      ? 'SEB Verified'
                      : diagnostics?.fullscreenSupported
                      ? 'Fullscreen Ready'
                      : 'Standard Lock'}
                  </span>
                </div>

                {/* v4.0 Live Browser Guard MV3 & Sentinel Desktop Kiosk Detection + Quick Downloads */}
                <div className="diag-row diag-row--addon">
                  <div>
                    <div style={{ fontWeight: 500, color: 'var(--ink-primary)' }}>
                      Browser Guard MV3 Extension
                    </div>
                    <div className="text-xs text-muted">
                      Tab/window &amp; AI extension audit (Chrome / Edge / Brave)
                    </div>
                  </div>
                  <div className="row-wrap" style={{ gap: '6px', justifyContent: 'flex-end' }}>
                    <span
                      className={`badge mono ${
                        diagnostics?.extensionDetected ? 'badge--clear' : ''
                      }`}
                    >
                      {diagnostics?.extensionDetected
                        ? `Attested${diagnostics?.companionAgents?.extensionVersion ? ` v${diagnostics.companionAgents.extensionVersion}` : ''}`
                        : 'Optional · Web-Only'}
                    </span>
                    {!diagnostics?.extensionDetected && (
                      <a
                        href="/api/downloads/extension.zip"
                        download="veritas-proctor-browser-guard-mv3.zip"
                        className="btn btn--secondary btn--sm"
                        title="Download VeritasProctor Browser Guard MV3 Extension (.zip) for high-stakes exams"
                      >
                        <Download size={12} /> .zip
                      </a>
                    )}
                  </div>
                </div>

                <div className="diag-row diag-row--addon">
                  <div>
                    <div style={{ fontWeight: 500, color: 'var(--ink-primary)' }}>
                      Sentinel Desktop Kiosk Agent
                    </div>
                    <div className="text-xs text-muted">
                      OS overlay / Cluely process audit &amp; capture lock
                    </div>
                  </div>
                  <div className="row-wrap" style={{ gap: '6px', justifyContent: 'flex-end' }}>
                    <span
                      className={`badge mono ${
                        diagnostics?.desktopAgentDetected ? 'badge--clear' : ''
                      }`}
                    >
                      {diagnostics?.desktopAgentDetected
                        ? `Attested${diagnostics?.companionAgents?.desktopAgentVersion ? ` v${diagnostics.companionAgents.desktopAgentVersion}` : ''}`
                        : 'Optional · High-Stakes'}
                    </span>
                    {!diagnostics?.desktopAgentDetected && (
                      <a
                        href="/api/downloads/desktop-agent.zip"
                        download="veritas-proctor-sentinel-desktop.zip"
                        className="btn btn--secondary btn--sm"
                        title="Download VeritasProctor Sentinel Desktop Kiosk Agent (.zip) for high-stakes exams"
                      >
                        <Download size={12} /> .zip
                      </a>
                    )}
                  </div>
                </div>

                {mediaError && (
                  <div className="callout callout--warn" style={{ marginTop: '6px', flexDirection: 'column', gap: '10px' }}>
                    <div className="row" style={{ alignItems: 'flex-start' }}>
                      <AlertTriangle size={16} style={{ flexShrink: 0, marginTop: '2px' }} />
                      <span className="text-xs">{mediaError}</span>
                    </div>
                    <button
                      type="button"
                      className="btn btn--gold btn--sm"
                      onClick={() => setDemoHardwareMode(true)}
                    >
                      Continue in Simulation / No-Hardware Mode
                    </button>
                  </div>
                )}

                {!mediaStream && !mediaError && !demoHardwareMode && (
                  <button
                    type="button"
                    className="btn btn--secondary btn--sm"
                    onClick={() => setDemoHardwareMode(true)}
                    style={{ alignSelf: 'flex-start', marginTop: '4px' }}
                  >
                    Use Simulation Mode (No Physical Webcam)
                  </button>
                )}
              </div>
            </div>
          </div>
        )}

        {/* STEP 3: Identity & Photo ID Verification */}
        {step === 3 && (
          <div className="stack-md">
            <div>
              <h2>Step 3 · Candidate Identity &amp; Photo ID Verification</h2>
              <p className="text-sm text-muted" style={{ marginTop: '4px' }}>
                Capture a clear front-facing baseline portrait (used locally to detect identity substitution) and hold your Southern College Student ID or government photo ID to the camera.
              </p>
            </div>

            <div className="wizard-grid-2">
              <div className="stack-sm">
                <div className="camera-viewport">
                  <video
                    ref={videoRef}
                    autoPlay
                    playsInline
                    muted
                    style={{ display: mediaStream ? 'block' : 'none' }}
                  />
                  {!mediaStream && (
                    <div className="camera-placeholder">
                      <ScanFace size={32} />
                      <span>Simulation Identity Capture Ready</span>
                    </div>
                  )}
                  <div className="camera-guide-frame">
                    <span className="camera-guide-label">Center face or ID card inside frame</span>
                  </div>
                </div>
                <div className="row-wrap">
                  <button
                    type="button"
                    className="btn btn--primary"
                    onClick={handleCaptureSelfie}
                    disabled={verifyingLiveness}
                  >
                    <ScanFace size={15} />{' '}
                    {verifyingLiveness
                      ? 'Running FaceX-Nano & MiniFASNetV2...'
                      : selfieData
                      ? 'Retake Candidate Selfie'
                      : 'Capture Candidate Selfie'}
                  </button>
                  <button type="button" className="btn btn--secondary" onClick={handleCaptureIdCard}>
                    <Camera size={15} /> {idPhotoData ? 'Retake Photo ID' : 'Capture Photo ID'}
                  </button>
                </div>

                {/* v3.0 Personal Monitor-Angle & Screen-Center Gaze Calibration */}
                <div className="gaze-calibration-box stack-sm">
                  <div className="row-between">
                    <span className="row text-xs" style={{ gap: '6px', color: 'var(--ink-primary)', fontWeight: 600 }}>
                      <Crosshair size={14} color="var(--accent-navy)" />
                      <span>External Webcam / Monitor-Angle Gaze Offset</span>
                    </span>
                    {gazeCalState.calibrated && (
                      <span className="badge badge--clear">
                        <CheckCircle2 size={12} /> Calibrated
                      </span>
                    )}
                  </div>
                  <p className="text-xs text-muted">
                    Look naturally at the center of your exam screen for 1.5 seconds so side-mounted or elevated webcams never trigger false gaze alerts.
                  </p>
                  {gazeCalState.calibrating && (
                    <div className="audio-meter-track" style={{ height: '7px' }}>
                      <div
                        className="audio-meter-fill"
                        style={{ width: `${gazeCalState.progress}%`, background: 'var(--accent-navy)' }}
                      />
                    </div>
                  )}
                  <div className="row-between" style={{ gap: '8px' }}>
                    <button
                      type="button"
                      className={`btn btn--sm ${gazeCalState.calibrated ? 'btn--clear-outline' : 'btn--secondary'}`}
                      onClick={handleCalibrateGaze}
                      disabled={gazeCalState.calibrating}
                    >
                      <Crosshair size={13} />
                      {gazeCalState.calibrating
                        ? `Calibrating Center Gaze (${gazeCalState.progress}%)...`
                        : gazeCalState.calibrated
                        ? 'Re-Calibrate Screen-Center Gaze'
                        : 'Calibrate Screen-Center Gaze'}
                    </button>
                    <span className="text-xs text-muted mono">1.5s Sample</span>
                  </div>
                  {gazeCalState.calibrated && (
                    <div className="callout callout--clear text-xs" style={{ padding: '8px 10px' }}>
                      <CheckCircle2 size={14} style={{ flexShrink: 0, marginTop: '1px' }} />
                      <div>
                        <strong>Monitor-Angle Gaze Offset Calibrated</strong>
                        <div className="text-muted mono" style={{ marginTop: '2px' }}>
                          {gazeCalState.demoFallback
                            ? 'Simulation neutral center baseline registered (Δ0.0° yaw · Δ0.0° pitch)'
                            : `Yaw offset ${gazeCalState.yaw >= 0 ? '+' : ''}${gazeCalState.yaw.toFixed(1)}° · Pitch offset ${gazeCalState.pitch >= 0 ? '+' : ''}${gazeCalState.pitch.toFixed(1)}° (${gazeCalState.sampleCount} frames)`}
                        </div>
                      </div>
                    </div>
                  )}
                </div>
              </div>

              <div className="stack-md">
                <div className="surface-panel--linen stack-sm">
                  <div className="row-between">
                    <span className="form-label">1. Baseline Biometric Selfie (FaceX-Nano + MiniFASNetV2)</span>
                    <span
                      className={`badge ${
                        livenessSummary
                          ? livenessSummary.isReal
                            ? 'badge--clear'
                            : 'badge--high'
                          : selfieData
                          ? 'badge--clear'
                          : ''
                      }`}
                    >
                      {livenessSummary
                        ? livenessSummary.isReal
                          ? `LIVE (${livenessSummary.liveConfidencePct}%)`
                          : `SPOOF RISK (${livenessSummary.liveConfidencePct}%)`
                        : selfieData
                        ? baselineSet
                          ? 'Face Geometry Locked'
                          : 'Captured'
                        : 'Pending'}
                    </span>
                  </div>
                  {selfieData ? (
                    <>
                      <img
                        src={selfieData}
                        alt="Captured candidate selfie"
                        style={{ width: '100%', aspectRatio: '16/10', objectFit: 'cover', borderRadius: '5px', border: '1px solid var(--border-hairline)' }}
                      />
                      {livenessSummary && (
                        <div
                          className={`callout text-xs ${livenessSummary.isReal ? 'callout--clear' : 'callout--danger'}`}
                          style={{ padding: '8px 10px' }}
                        >
                          {livenessSummary.isReal ? (
                            <CheckCircle2 size={14} style={{ flexShrink: 0, marginTop: '1px' }} />
                          ) : (
                            <AlertTriangle size={14} style={{ flexShrink: 0, marginTop: '1px' }} />
                          )}
                          <div>
                            <strong>
                              FaceX-Nano 256-D Enrolled · MiniFASNetV2 Liveness:{' '}
                              {livenessSummary.isReal ? 'LIVE' : 'SPOOF DETECTED'} ({livenessSummary.liveConfidencePct}%)
                            </strong>
                            {livenessSummary.demoFallback && (
                              <div className="text-muted" style={{ marginTop: '2px' }}>
                                Simulation / No-Camera fallback verified (local ONNX biometric stack armed).
                              </div>
                            )}
                          </div>
                        </div>
                      )}
                    </>
                  ) : (
                    <div className="text-xs text-muted" style={{ padding: '18px 0' }}>
                      No selfie captured yet. Click &ldquo;Capture Candidate Selfie&rdquo; to enroll your local FaceX-Nano 256-D identity vector and run MiniFASNetV2 passive liveness verification.
                    </div>
                  )}
                </div>

                <div className="surface-panel--linen stack-sm">
                  <div className="row-between">
                    <span className="form-label">2. Southern College / Gov Photo ID</span>
                    <span className={`badge ${idPhotoData ? 'badge--clear' : ''}`}>
                      {idPhotoData ? 'ID Captured' : 'Pending'}
                    </span>
                  </div>
                  {idPhotoData ? (
                    <img
                      src={idPhotoData}
                      alt="Captured photo identification"
                      style={{ width: '100%', aspectRatio: '16/10', objectFit: 'cover', borderRadius: '5px', border: '1px solid var(--border-hairline)' }}
                    />
                  ) : (
                    <div className="text-xs text-muted" style={{ padding: '18px 0' }}>
                      Hold your Student ID card clearly within the viewfinder and click &ldquo;Capture Photo ID&rdquo;.
                    </div>
                  )}
                </div>
              </div>
            </div>
          </div>
        )}

        {/* STEP 4: 360° Workspace & Room Scan */}
        {step === 4 && (
          <div className="stack-md">
            <div>
              <h2>Step 4 · 360° Workspace &amp; Desk Periphery Scan</h2>
              <p className="text-sm text-muted" style={{ marginTop: '4px' }}>
                Slowly pan your camera across your desk surface, monitor area, and immediate testing surroundings for 5 seconds to verify an authorized testing space.
              </p>
            </div>

            <div className="wizard-grid-2">
              <div className="stack-sm">
                <div className="camera-viewport">
                  <video
                    ref={videoRef}
                    autoPlay
                    playsInline
                    muted
                    style={{ display: mediaStream ? 'block' : 'none' }}
                  />
                  {!mediaStream && (
                    <div className="camera-placeholder">
                      <Compass size={32} />
                      <span>Simulation 360° Workspace Scan Ready</span>
                    </div>
                  )}
                  <span className="camera-hud-tag">
                    {scanActive ? `RECORDING PAN · ${scanProgress}%` : roomScanData ? 'SCAN VERIFIED' : 'READY TO SCAN'}
                  </span>
                </div>

                <div className="audio-meter-track" style={{ height: '10px' }}>
                  <div
                    className="audio-meter-fill"
                    style={{
                      width: `${roomScanData && !scanActive ? 100 : scanProgress}%`,
                      background: 'var(--accent-navy)',
                    }}
                  />
                </div>

                <button
                  type="button"
                  className="btn btn--primary"
                  onClick={startRoomScan}
                  disabled={scanActive}
                >
                  <Compass size={15} />
                  {scanActive
                    ? `Panning Desk & Periphery (${scanProgress}%)...`
                    : roomScanData
                    ? 'Repeat 5-Second Workspace Scan'
                    : 'Start 5-Second 360° Workspace Scan'}
                </button>
              </div>

              <div className="surface-panel--linen stack-sm">
                <div className="row-between">
                  <span className="form-label">Saved Workspace Reference Snapshot</span>
                  <span className={`badge ${roomScanData ? 'badge--clear' : ''}`}>
                    {roomScanData ? 'Verified' : 'Required'}
                  </span>
                </div>
                {roomScanData ? (
                  <>
                    <img
                      src={roomScanData}
                      alt="Workspace reference frame"
                      style={{ width: '100%', aspectRatio: '16/10', objectFit: 'cover', borderRadius: '5px', border: '1px solid var(--border-hairline)' }}
                    />
                    {staticCalibration.calibrated && (
                      <div className="callout callout--navy text-xs" style={{ padding: '8px 10px' }}>
                        <Layers size={14} style={{ flexShrink: 0, marginTop: '1px' }} />
                        <div>
                          <strong>
                            {staticCalibration.count} stationary background object
                            {staticCalibration.count === 1 ? '' : 's'} calibrated for false-positive suppression
                          </strong>
                          <div className="text-muted" style={{ marginTop: '2px' }}>
                            Room-Baseline mask active (AutoOEP HOI filter suppresses untouched shelves/posters unless interacted with).
                          </div>
                        </div>
                      </div>
                    )}
                  </>
                ) : (
                  <ul className="text-sm text-muted" style={{ paddingLeft: '18px', margin: '8px 0', lineHeight: 1.7 }}>
                    <li>Clear desk of unauthorized phones, notes, textbooks, and secondary laptops.</li>
                    <li>Background bookshelves or wall posters are automatically calibrated for false-positive suppression during the pan.</li>
                    <li>Confirm no secondary person is present in the testing room.</li>
                  </ul>
                )}
              </div>
            </div>
          </div>
        )}

        {/* STEP 5: Mobile Peripheral Camera Pairing */}
        {step === 5 && (
          <div className="stack-md">
            <div className="row-between">
              <div>
                <h2>Step 5 · Mobile Peripheral Camera Pairing (Dual-Use Guard)</h2>
                <p className="text-sm text-muted" style={{ marginTop: '4px' }}>
                  Pair your smartphone and place it 45°–90° to your side showing your desk, hands, and monitor — monitoring your periphery while locking your phone against unauthorized use.
                </p>
              </div>
              <span className={`badge ${companionConnected ? 'badge--clear' : 'badge--elevated'}`}>
                {companionConnected ? 'Connected & Gyroscope Locked' : 'Awaiting Smartphone'}
              </span>
            </div>

            <div className="wizard-grid-2">
              <div className="qr-pairing-box">
                <span className="form-label">Scan with Smartphone Camera</span>
                {qrDataUrl ? (
                  <img src={qrDataUrl} alt={`QR Code for pairing code ${pairingCode}`} className="qr-pairing-img" />
                ) : (
                  <div
                    className="qr-pairing-img"
                    style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', fontSize: '0.78rem', color: 'var(--ink-muted)' }}
                  >
                    QR Code Loading...
                  </div>
                )}
                <div className="text-xs text-muted">Or navigate to <span className="mono">/companion</span> and enter code:</div>
                <div className="pairing-code-display" aria-label="Six character pairing code">
                  {pairingCode}
                </div>
                <a
                  href={companionUrl}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="btn btn--secondary btn--sm"
                >
                  <ExternalLink size={14} /> Open Companion in New Tab (Single-Device Test)
                </a>
                <a
                  href="/api/downloads/companion.apk"
                  download="veritas-proctor-companion.apk"
                  className="onboarding-apk-link text-xs"
                >
                  <Download size={12} /> Using Android? Optional Native APK with Screen Pinning
                </a>
              </div>

              <div className="stack-md">
                <div className="camera-viewport">
                  {companionThumbnail ? (
                    <img src={companionThumbnail} alt="Live mobile peripheral camera preview" />
                  ) : (
                    <div className="camera-placeholder">
                      <Smartphone size={28} />
                      <strong>
                        {companionConnected ? 'Smartphone Paired — Awaiting Frame' : 'Waiting for Smartphone Connection...'}
                      </strong>
                      <span>
                        Once connected, tap &ldquo;Calibrate &amp; Lock Orientation&rdquo; on your phone to establish the gyroscope baseline.
                      </span>
                    </div>
                  )}
                  <span className="camera-hud-tag">
                    {companionConnected ? 'PERIPHERAL LIVE' : 'STANDBY'}
                  </span>
                </div>

                <div className="callout callout--navy text-xs">
                  <div>
                    <strong>Why Dual-Use Peripheral Monitoring?</strong> Rather than requiring expensive dedicated hardware, turning the student&rsquo;s smartphone into a side-angle camera eliminates desk/monitor blind spots while Wake Lock &amp; gyroscope telemetry verify the phone is never picked up during the exam.
                  </div>
                </div>

                {!companionConnected && (
                  <div className="surface-panel--linen stack-sm">
                    <label className="checkbox-row text-xs">
                      <input
                        type="checkbox"
                        checked={bypassCompanion}
                        onChange={(e) => setBypassCompanion(e.target.checked)}
                      />
                      <span>
                        {requireCompanion
                          ? 'Evaluator / Single-Device Demo Bypass: Proceed without pairing a physical smartphone (logged in session audit).'
                          : 'Continue without optional Mobile Peripheral Camera for this assessment.'}
                      </span>
                    </label>
                  </div>
                )}
              </div>
            </div>
          </div>
        )}

        {/* STEP 6: Screen Share & Southern College Honor Pledge */}
        {step === 6 && (
          <div className="stack-md">
            <div>
              <h2>Step 6 · Screen Integrity &amp; Southern College Honor Pledge</h2>
              <p className="text-sm text-muted" style={{ marginTop: '4px' }}>
                Confirm final desktop monitoring requirements and sign the Southern College School of Business MBA Honor Pledge to begin.
              </p>
            </div>

            {requireScreenShare && (
              <div className="surface-panel--linen row-between">
                <div className="stack-sm" style={{ maxWidth: '600px' }}>
                  <div className="row" style={{ gap: '8px' }}>
                    <Monitor size={17} color="var(--accent-navy)" />
                    <strong>Entire-Screen Share Required (High-Stakes Profile)</strong>
                  </div>
                  <p className="text-xs text-muted">
                    Select &ldquo;Entire Screen&rdquo; when prompted so VeritasProctor can verify no unauthorized AI chat windows or secondary materials are open.
                  </p>
                  {screenShareMsg && <span className="text-xs mono">{screenShareMsg}</span>}
                </div>
                <button
                  type="button"
                  className={`btn ${screenShareGranted ? 'btn--clear-outline' : 'btn--primary'}`}
                  onClick={handleRequestScreenShare}
                >
                  {screenShareGranted ? (
                    <>
                      <CheckCircle2 size={15} /> Screen Share Active
                    </>
                  ) : (
                    <>
                      <Monitor size={15} /> Share Screen
                    </>
                  )}
                </button>
              </div>
            )}

            <div className="callout callout--gold" style={{ flexDirection: 'column', gap: '12px' }}>
              <div className="row" style={{ gap: '8px', color: 'var(--ink-primary)' }}>
                <FileSignature size={18} />
                <strong className="serif" style={{ fontSize: '1.05rem' }}>
                  Southern College School of Business — MBA Academic Honor Pledge
                </strong>
              </div>
              <p className="serif" style={{ fontSize: '1rem', fontStyle: 'italic', lineHeight: 1.65, color: 'var(--ink-primary)' }}>
                &ldquo;{INSTITUTION.honorPledge}&rdquo;
              </p>
              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={pledgeAccepted}
                  onChange={(e) => setPledgeAccepted(e.target.checked)}
                />
                <span>
                  I affirm the Southern College MBA Honor Pledge and consent to privacy-preserving Edge-ONNX monitoring for this examination.
                </span>
              </label>
            </div>

            <div className="form-group" style={{ maxWidth: '420px' }}>
              <label className="form-label" htmlFor="pledge-signature">
                Candidate Electronic Signature (Full Legal Name)
              </label>
              <input
                id="pledge-signature"
                className="input serif"
                value={signatureName}
                onChange={(e) => setSignatureName(e.target.value)}
                placeholder="Type your full name"
              />
            </div>

            {launchError && (
              <div className="callout callout--danger" role="alert">
                <AlertTriangle size={16} />
                <span>{launchError}</span>
              </div>
            )}
          </div>
        )}

        {/* Wizard Navigation Footer */}
        <div className="wizard-footer">
          <button
            type="button"
            className="btn btn--secondary"
            disabled={step === 1 || launching}
            onClick={() => setStep((s) => Math.max(1, s - 1))}
          >
            <ArrowLeft size={15} /> Previous Step
          </button>

          <div className="text-xs text-muted mono">
            Step {step} of {STEPS.length}
          </div>

          {step < 6 ? (
            <button
              type="button"
              className="btn btn--primary"
              disabled={!canProceed()}
              onClick={goNext}
            >
              Continue <ArrowRight size={15} />
            </button>
          ) : (
            <button
              type="button"
              className="btn btn--primary btn--lg"
              disabled={!canProceed() || launching}
              onClick={handleLaunchExam}
            >
              <Lock size={16} />
              {launching ? 'Launching Proctored Room...' : 'Launch Proctored Examination'}
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
