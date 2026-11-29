import React, { useState, useEffect, useRef, useCallback } from 'react';
import {
  Clock,
  Flag,
  Calculator,
  MessageSquare,
  ChevronLeft,
  ChevronRight,
  CheckCircle2,
  Send,
  AlertTriangle,
  ShieldCheck,
  Award,
  ArrowRight,
  BookOpen,
  Coffee,
  KeyRound,
  RefreshCw,
  VideoOff,
  Scale,
  ScanFace,
  ShieldAlert,
  FileText,
  Hand,
  X,
  Highlighter,
  Eraser,
  TrendingUp,
  Target,
  Lightbulb,
  Headphones,
  Volume2,
  VolumeX,
} from 'lucide-react';
import {
  ACCOMMODATION_PRESETS,
  STRICTNESS_PROFILES,
  RISK_CLASS_LABELS,
} from '@shared/constants.js';
import {
  api,
  VeritasSocket,
  getClientFingerprint,
  setSessionLease,
  clearSessionLease,
} from '../engines/apiClient.js';
import { OnnxDecisionEngine, TemporalRiskAggregator } from '../engines/onnxDecisionEngine.js';
import { VisionProctoringEngine } from '../engines/visionEngine.js';
import { ExamVideoRecorder, RECORDING_MODES } from '../engines/videoRecorder.js';
import { AudioMonitorEngine } from '../engines/audioEngine.js';
import { BrowserIntegrityGuard, evaluateAnswerLatency } from '../engines/browserGuard.js';
import { DeterministicTelemetryCollector } from '../engines/telemetryCollector.js';
import { offlineSyncQueue, downloadRecoveryBundleFile } from '../engines/offlineQueue.js';
import { VoiceProctorEngine, captureFrameDataUrl } from '../engines/voiceProctorEngine.js';
import OnboardingWizard from '../components/OnboardingWizard.jsx';
import LiveTelemetryHud from '../components/LiveTelemetryHud.jsx';
import FinancialCalculator from '../components/FinancialCalculator.jsx';
import ProctorChatDrawer from '../components/ProctorChatDrawer.jsx';
import AiVoiceProctorDrawer from '../components/AiVoiceProctorDrawer.jsx';
import ForensicWatermarkOverlay from '../components/ForensicWatermarkOverlay.jsx';
import SpreadsheetQuestion from '../components/SpreadsheetQuestion.jsx';
import EssayQuestion from '../components/EssayQuestion.jsx';

const OPTION_LETTERS = ['A', 'B', 'C', 'D', 'E', 'F'];
const ZERO_WIDTH_REGEX = /[\u200B-\u200F\u2060\uFEFF]/g;

const DEFAULT_AI_PROCTOR_CAPABILITIES = {
  tier: 'basic_local',
  provider: 'local_expert_engine',
  providerLabel: 'Local Expert Engine',
  activeSceneModel: 'local-edge-scene-v9',
  activeVoiceModel: 'kokoro-82m-onnx',
  liveSceneMonitoringEnabled: true,
  liveSceneIntervalSec: 30,
  liveVoiceEnabled: true,
  liveVoiceMode: 'kokoro_onnx',
  ttsVoice: 'af_heart',
  proactiveSpokenCoaching: true,
  strictAntiHintGuard: true,
  realtimeSupported: false,
  kokoroOnnxWeightsLocal: false,
  kokoroVoices: ['af_heart', 'af_bella', 'am_michael', 'bf_emma', 'bm_george'],
  externalApiConfigured: false,
};

function escapeRegexChar(ch) {
  return ch.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

/**
 * Renders highlighted phrase occurrences in soft warm gold (`<mark className="stem-highlight">`)
 * while slicing ONLY from the original `rawStem` so embedded zero-width steganographic
 * watermarks remain 100% unmutated and intact character-for-character.
 */
function renderHighlightedStem(rawStem, phrases) {
  if (!rawStem || typeof rawStem !== 'string' || !Array.isArray(phrases) || phrases.length === 0) {
    return rawStem;
  }

  const intervals = [];
  for (const rawPhrase of phrases) {
    if (!rawPhrase || typeof rawPhrase !== 'string') continue;
    let foundDirect = false;
    let searchFrom = 0;
    while (searchFrom < rawStem.length) {
      const idx = rawStem.indexOf(rawPhrase, searchFrom);
      if (idx === -1) break;
      foundDirect = true;
      intervals.push([idx, idx + rawPhrase.length]);
      searchFrom = idx + Math.max(1, rawPhrase.length);
    }

    if (!foundDirect) {
      const visibleChars = Array.from(rawPhrase.replace(ZERO_WIDTH_REGEX, ''));
      if (visibleChars.length >= 2 && visibleChars.length <= 240) {
        const pattern = visibleChars
          .map((ch) => escapeRegexChar(ch))
          .join('[\\u200B-\\u200F\\u2060\\uFEFF]*');
        try {
          const rx = new RegExp(pattern, 'g');
          let match;
          while ((match = rx.exec(rawStem)) !== null) {
            if (match[0].length === 0) break;
            intervals.push([match.index, match.index + match[0].length]);
          }
        } catch {
          // ignore malformed regex fallback
        }
      }
    }
  }

  if (intervals.length === 0) return rawStem;

  intervals.sort((a, b) => a[0] - b[0] || b[1] - a[1]);
  const merged = [];
  for (const [start, end] of intervals) {
    if (merged.length === 0 || start > merged[merged.length - 1][1]) {
      merged.push([start, end]);
    } else if (end > merged[merged.length - 1][1]) {
      merged[merged.length - 1][1] = end;
    }
  }

  const nodes = [];
  let cursor = 0;
  for (let i = 0; i < merged.length; i += 1) {
    const [start, end] = merged[i];
    if (start > cursor) {
      nodes.push(rawStem.slice(cursor, start));
    }
    nodes.push(
      <mark key={`hl-${i}-${start}`} className="stem-highlight">
        {rawStem.slice(start, end)}
      </mark>
    );
    cursor = end;
  }
  if (cursor < rawStem.length) {
    nodes.push(rawStem.slice(cursor));
  }
  return nodes;
}

function countTextWords(text) {
  const trimmed = String(text || '').trim();
  return trimmed ? trimmed.split(/\s+/).filter(Boolean).length : 0;
}

function isQuestionAnswered(question, ans) {
  if (!question || ans === undefined || ans === null) return false;
  const qType = String(question.type || 'mcq').toLowerCase();
  if (qType === 'essay') {
    const text = typeof ans === 'string' ? ans : (ans?.essayText ?? ans?.text ?? '');
    return String(text).trim().length > 0;
  }
  if (qType === 'spreadsheet') {
    const cells = ans?.spreadsheetCells || ans?.cells || (typeof ans === 'object' ? ans : {});
    if (!cells || typeof cells !== 'object') return false;
    return Object.values(cells).some((v) => v !== null && v !== undefined && String(v).trim() !== '');
  }
  return ans !== undefined && ans !== null && ans !== '';
}

function getQuestionDisplayOptions(question) {
  if (!question) return [];
  if (Array.isArray(question.displayOptions) && question.displayOptions.length > 0) {
    return question.displayOptions.map((opt, idx) => ({
      displayIndex: opt.displayIndex ?? idx,
      canonicalIndex: opt.canonicalIndex ?? idx,
      text: opt.text ?? '',
    }));
  }
  const raw = Array.isArray(question.options) ? question.options : [];
  const canonMap = Array.isArray(question.optionCanonicalMap) ? question.optionCanonicalMap : null;
  return raw.map((text, idx) => ({
    displayIndex: idx,
    canonicalIndex: canonMap && canonMap[idx] !== undefined ? Number(canonMap[idx]) : idx,
    text,
  }));
}

function formatCountdown(totalSec) {
  const s = Math.max(0, Math.floor(totalSec));
  const hrs = Math.floor(s / 3600);
  const mins = Math.floor((s % 3600) / 60);
  const secs = s % 60;
  if (hrs > 0) {
    return `${String(hrs).padStart(2, '0')}:${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
  }
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
}

function createSyntheticPrimaryFrame(trustScore, riskLevel, label) {
  const canvas = document.createElement('canvas');
  canvas.width = 360;
  canvas.height = 225;
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = '#111B2B';
  ctx.fillRect(0, 0, 360, 225);
  ctx.strokeStyle = riskLevel === 'LOW' ? '#2FA36B' : riskLevel === 'ELEVATED' ? '#D68E2E' : '#D94343';
  ctx.lineWidth = 2;
  ctx.strokeRect(10, 10, 340, 205);
  ctx.fillStyle = '#F7F5F0';
  ctx.font = '600 13px monospace';
  ctx.fillText(`PRIMARY CAM (SIM) · TRUST ${trustScore}`, 22, 36);
  ctx.fillStyle = '#B8C6D8';
  ctx.font = '12px Inter, sans-serif';
  ctx.fillText(label || 'Edge-ONNX Simulation Telemetry Active', 22, 118);
  ctx.font = '11px monospace';
  ctx.fillText(new Date().toLocaleTimeString(), 22, 198);
  return canvas.toDataURL('image/jpeg', 0.65);
}

// Minimal valid WebM EBML header fallback for headless / camera-less Red-Team clip demos
const FALLBACK_DEMO_WEBM_BASE64 =
  'GkXfo59ChoEBQveBAULygQRC84EIQoKEd2VibUKHgQRChYECGFOAZwH/////////FUmpZpkq17GDD0JATYCGQ2hyb21lV0GGQ2hyb21lFlSua7+uvdeBAXPFh7o5nyc1kHqDgQKGhkFfT1BVU2Oik09wdXNIZWFkAQIAAIC7AAAAAADhjbWERzuAAJ+BAmJkgSAfQ7Z1Af/////////ngQCjQZSBAACA';

async function createDemoIncidentWebmBase64(label = 'LEFT ARM & HAND OUT OF SIGHT') {
  if (
    typeof document !== 'undefined' &&
    typeof MediaRecorder !== 'undefined' &&
    typeof HTMLCanvasElement !== 'undefined'
  ) {
    try {
      const canvas = document.createElement('canvas');
      canvas.width = 480;
      canvas.height = 300;
      const ctx = canvas.getContext('2d');
      if (ctx && typeof canvas.captureStream === 'function') {
        const stream = canvas.captureStream(10);
        const mime = MediaRecorder.isTypeSupported('video/webm;codecs=vp8')
          ? 'video/webm;codecs=vp8'
          : MediaRecorder.isTypeSupported('video/webm')
          ? 'video/webm'
          : '';
        const recorder = mime ? new MediaRecorder(stream, { mimeType: mime }) : new MediaRecorder(stream);
        const chunks = [];
        recorder.ondataavailable = (ev) => {
          if (ev.data && ev.data.size > 0) chunks.push(ev.data);
        };

        let frame = 0;
        const drawFrame = () => {
          ctx.fillStyle = '#111B2B';
          ctx.fillRect(0, 0, 480, 300);
          ctx.strokeStyle = '#B92B2B';
          ctx.lineWidth = 3;
          ctx.strokeRect(10, 10, 460, 250);
          ctx.fillStyle = '#F7F5F0';
          ctx.font = '600 13px monospace';
          ctx.fillText(`VERITASPROCTOR INCIDENT CLIP · ${label}`, 22, 38);
          ctx.fillStyle = '#FCA5A5';
          ctx.font = '600 12px monospace';
          ctx.fillText('POSE-33 ALERT: LEFT ARM / WRIST OUT OF CAMERA VIEW', 22, 132);
          ctx.fillStyle = '#CBD5E1';
          ctx.font = '11px monospace';
          ctx.fillText(`FRAME #${frame + 1} · ${new Date().toISOString()}`, 22, 162);
          ctx.fillStyle = '#0F172A';
          ctx.fillRect(0, 270, 480, 30);
          ctx.fillStyle = '#F8FAFC';
          ctx.font = '600 10px monospace';
          ctx.fillText(`VeritasProctor Evidence · Red-Team Incident Video`, 16, 289);
          frame += 1;
        };

        drawFrame();
        const intervalId = setInterval(drawFrame, 100);

        const blob = await new Promise((resolve) => {
          recorder.onstop = () => {
            clearInterval(intervalId);
            stream.getTracks().forEach((t) => t.stop());
            resolve(new Blob(chunks, { type: recorder.mimeType || 'video/webm' }));
          };
          recorder.start();
          setTimeout(() => {
            if (recorder.state !== 'inactive') recorder.stop();
          }, 850);
        });

        if (blob && blob.size > 0) {
          const buf = new Uint8Array(await blob.arrayBuffer());
          const CHUNK = 0x8000;
          const parts = [];
          for (let i = 0; i < buf.length; i += CHUNK) {
            parts.push(String.fromCharCode.apply(null, buf.subarray(i, Math.min(i + CHUNK, buf.length))));
          }
          return { dataBase64: btoa(parts.join('')), mimeType: blob.type || 'video/webm' };
        }
      }
    } catch {
      // Fall back cleanly below
    }
  }
  return { dataBase64: FALLBACK_DEMO_WEBM_BASE64, mimeType: 'video/webm' };
}

function countQuestionWords(question) {
  if (!question) return 45;
  const stem = String(question.stem || question.prompt || question.text || '').trim();
  const opts = Array.isArray(question.options)
    ? question.options.map((o) => String(o || '')).join(' ')
    : '';
  const combined = `${stem} ${opts}`.trim();
  return combined ? combined.split(/\s+/).filter(Boolean).length : 45;
}

function extractCompactDeterministicMetrics(snapshot) {
  if (!snapshot) return null;
  const win = snapshot.windowFocus || {};
  const gaze = snapshot.gaze || {};
  const cur = snapshot.cursor || {};
  const att = snapshot.environmentAttestation || {};
  const inf = snapshot.inference || {};
  const caus = snapshot.causality || {};
  return {
    activeDutyCyclePct: Number(win.activeDutyCyclePct ?? 100),
    blurCount: Number(win.blurCount ?? 0),
    longestBlurMs: Number(win.longestBlurMs ?? 0),
    onScreenFocusPct: Number(gaze.onScreenFocusPct ?? 100),
    gazeEntropyBits: Number(gaze.gazeEntropyBits ?? 0),
    cursorExitCount: Number(cur.cursorExitCount ?? 0),
    cursorOutsidePct: Number(cur.cursorOutsidePct ?? 0),
    edgeBiasRatio: Number(cur.edgeBiasRatio ?? 0),
    dominantExitEdge: cur.dominantExitEdge || null,
    postLeaveAnswerFlips: Number(caus.postLeaveAnswerFlips ?? 0),
    suspiciousPostLeaveSelections: Number(caus.suspiciousPostLeaveSelections ?? 0),
    behavioralAnomalyScore: Number(inf.behavioralAnomalyScore ?? 0),
    riskTier: inf.riskTier || 'LOW',
    extensionConnected: Boolean(att.extensionConnected),
    extensionVersion: att.extensionVersion || null,
    desktopAgentConnected: Boolean(att.desktopAgentConnected),
    desktopAgentVersion: att.desktopAgentVersion || null,
    bannedExtensions: Array.isArray(att.bannedExtensions) ? att.bannedExtensions : [],
    suspiciousProcesses: Array.isArray(att.suspiciousProcesses) ? att.suspiciousProcesses : [],
  };
}

function buildServerTelemetryPayload(snapshot) {
  if (!snapshot) return null;
  const gaze = snapshot.gaze || {};
  const win = snapshot.windowFocus || {};
  const cur = snapshot.cursor || {};
  const caus = snapshot.causality || {};
  const att = snapshot.environmentAttestation || {};
  const rawQuestions =
    snapshot.questions && typeof snapshot.questions === 'object'
      ? Object.values(snapshot.questions)
      : [];

  const questionTimeline = rawQuestions.map((q) => {
    const changes = Array.isArray(q.answerChanges) ? q.answerChanges : [];
    let postLeaveFlips = 0;
    let minAfterLeaveMs = null;
    for (const c of changes) {
      if (c?.suspiciousPostLeave) {
        if (c.isAnswerFlip) postLeaveFlips += 1;
        const delays = [c.msSinceLastBlur, c.msSinceLastCursorExit, c.msSinceLastOffScreenGaze]
          .filter((v) => v !== null && v !== undefined && Number.isFinite(Number(v)))
          .map((v) => Number(v));
        if (delays.length > 0) {
          const best = Math.min(...delays);
          if (minAfterLeaveMs === null || best < minAfterLeaveMs) {
            minAfterLeaveMs = best;
          }
        }
      }
    }

    return {
      questionId: q.questionId,
      topic: q.topic || null,
      difficulty: q.difficulty || 'medium',
      wordCount: Number(q.wordCount || 0),
      totalDwellMs: Number(q.totalDwellMs || 0),
      firstReadToAnswerMs:
        q.firstReadToAnswerMs !== null && q.firstReadToAnswerMs !== undefined
          ? Number(q.firstReadToAnswerMs)
          : Number(q.totalDwellMs || 0),
      answerChangesCount: changes.length,
      impliedWpm: Number(q.impliedWpm || 0),
      gazeOffScreenMs: Number(q.gazeOffScreenMs || 0),
      cursorOutMs: Number(q.cursorOutMs || 0),
      windowBlurMs: Number(q.windowBlurMs || 0),
      audioSpeechMs: Number(q.audioSpeechMs || 0),
      calculatorMs: Number(q.calculatorMs || 0),
      selectedOption: q.currentAnswer !== undefined ? q.currentAnswer : null,
      postLeaveAnswerFlips: postLeaveFlips,
      postLeaveAnswerFlip:
        postLeaveFlips > 0 || (minAfterLeaveMs !== null && minAfterLeaveMs <= 6000),
      selectedAfterLeaveMs: minAfterLeaveMs,
    };
  });

  return {
    version: snapshot.version || '4.0.0',
    capturedAt: snapshot.capturedAt || new Date().toISOString(),
    eyeFocus: {
      heatmapMs: Array.isArray(gaze.heatmapMs) ? gaze.heatmapMs : [],
      offScreenMs: gaze.offScreenMs || { left: 0, right: 0, top: 0, bottom: 0 },
      onScreenMs: Number(gaze.onScreenFocusMs ?? 0),
      onScreenFocusPct: Number(gaze.onScreenFocusPct ?? 100),
      saccadesPerMinute: Number(gaze.saccadesPerMinute ?? 0),
      saccadeCount: Number(gaze.saccadeOutCount ?? 0),
      gazeEntropyBits: Number(gaze.gazeEntropyBits ?? 0),
    },
    windowActivity: {
      mainWindowActiveMs: Number(win.mainWindowActiveMs ?? 0),
      mainWindowBlurredMs: Number(win.mainWindowBlurredMs ?? 0),
      tabHiddenMs: Number(win.tabHiddenMs ?? 0),
      activeDutyCyclePct: Number(win.activeDutyCyclePct ?? 100),
      blurCount: Number(win.blurCount ?? 0),
      longestBlurMs: Number(win.longestBlurMs ?? 0),
      blurEvents: Array.isArray(win.blurEvents) ? win.blurEvents : [],
    },
    cursor: {
      ...cur,
      suspiciousPostLeaveSelections: Number(caus.suspiciousPostLeaveSelections ?? 0),
    },
    causality: caus,
    suspiciousPostLeaveSelections: Number(caus.suspiciousPostLeaveSelections ?? 0),
    postLeaveAnswerFlips: Number(caus.postLeaveAnswerFlips ?? 0),
    questionTimeline,
    environment: {
      extensionConnected: Boolean(att.extensionConnected),
      extensionVersion: att.extensionVersion || null,
      desktopAgentConnected: Boolean(att.desktopAgentConnected),
      desktopAgentVersion: att.desktopAgentVersion || null,
      attestationVerified: Boolean(att.extensionConnected || att.desktopAgentConnected),
      openTabCount: Number(att.openTabCount ?? 1),
      openWindowCount: Number(att.openWindowCount ?? 1),
      displayCount: Number(att.displayCount ?? 1),
      bannedExtensions: Array.isArray(att.bannedExtensions) ? att.bannedExtensions : [],
      suspiciousProcesses: Array.isArray(att.suspiciousProcesses) ? att.suspiciousProcesses : [],
      lastAttestedAt: att.lastAttestationTs
        ? new Date(att.lastAttestationTs).toISOString()
        : null,
      attestationSignature: att.attestationSignature || null,
    },
    totals: snapshot.totals || {},
    inference: snapshot.inference || null,
  };
}

export default function ExamSessionPage({ sessionId, currentUser, navigate }) {
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [session, setSession] = useState(null);
  const [exam, setExam] = useState(null);
  const [questions, setQuestions] = useState([]);
  const [studentUser, setStudentUser] = useState(currentUser);

  // Exam Progress State
  const [currentIdx, setCurrentIdx] = useState(0);
  const [answers, setAnswers] = useState({});
  const [flagged, setFlagged] = useState({});
  const [eliminatedOptions, setEliminatedOptions] = useState({});
  const [remainingSec, setRemainingSec] = useState(3600);
  const [submitting, setSubmitting] = useState(false);
  const [submitConfirmOpen, setSubmitConfirmOpen] = useState(false);
  const [submissionResult, setSubmissionResult] = useState(null);

  // UI Drawers & Live Pop-In (Chat + WebRTC Video)
  const [calcOpen, setCalcOpen] = useState(false);
  const [chatOpen, setChatOpen] = useState(false);
  const [chatMessages, setChatMessages] = useState([]);
  const [unreadChat, setUnreadChat] = useState(0);
  const [intervention, setIntervention] = useState(null);
  const [webrtcCall, setWebrtcCall] = useState(null);
  const [watermarkInspectMode, setWatermarkInspectMode] = useState(false);

  // Hardware & Edge AI Telemetry State
  const [mediaStream, setMediaStream] = useState(null);
  const [demoHardwareMode, setDemoHardwareMode] = useState(false);
  const [showOverlay, setShowOverlay] = useState(true);
  const [loadedModels, setLoadedModels] = useState(null);
  const [onnxStatus, setOnnxStatus] = useState({ ready: false, backend: 'initializing' });
  const [onnxResult, setOnnxResult] = useState({
    trustScore: 98,
    riskLevel: 'LOW',
    dominantRisk: 'benign',
    probabilities: { benign: 0.98 },
    attentionWeights: new Array(30).fill(1 / 30),
    peakSecondOffset: 29,
    peakSecondsAgo: 0,
    cheatBenchState: 'benign',
    modelArch: 'neuro-symbolic-tcn-30x32',
    symbolicRules: [],
    gdprArt22Trace: {
      emotionInferenceUsed: false,
      euAiActArt5Compliant: true,
      humanReviewRequired: false,
      triggeredSymbolicRules: [],
    },
    neuroSymbolicFusion: {
      alpha: 0,
      neuralWeight: 1,
      neuralEntropy: 0,
    },
    latencyMs: 1.2,
  });
  const [visionStats, setVisionStats] = useState(null);
  const [audioStats, setAudioStats] = useState({
    level: 0,
    speechActive: false,
    lipsyncMismatch: false,
    sileroProb: null,
    speakerVoiceprintDrift: 0,
    secondSpeakerDetected: false,
    voiceprintEnrolled: false,
    vadEngine: 'spectral-vad',
    micHealth: 'ok',
  });
  const [offlineStatus, setOfflineStatus] = useState(() => offlineSyncQueue.getStatus());
  const [companionConnected, setCompanionConnected] = useState(false);
  const [companionReconnecting, setCompanionReconnecting] = useState(false);
  const [companionGraceMs, setCompanionGraceMs] = useState(12000);
  const [companionBattery, setCompanionBattery] = useState(null);
  const [companionThumbnail, setCompanionThumbnail] = useState(null);
  const [companionTilt, setCompanionTilt] = useState(0);
  const [yoloStatus, setYoloStatus] = useState('');
  const [accommodationKey, setAccommodationKey] = useState('none');
  const [gazeCalibrated, setGazeCalibrated] = useState(false);

  // v3.0 Lease Lock, Hardware Auto-Healing, Supervised Break & Due-Process Appeal State
  const [leaseConflict, setLeaseConflict] = useState(null);
  const [recoveringLease, setRecoveringLease] = useState(false);
  const [securityNotice, setSecurityNotice] = useState('');
  const [hardwareIssue, setHardwareIssue] = useState(null);
  const [reconnectingHardware, setReconnectingHardware] = useState(false);
  const [breakBusy, setBreakBusy] = useState(false);
  const [breakElapsedSec, setBreakElapsedSec] = useState(0);
  const [appealStatement, setAppealStatement] = useState('');
  const [appealSubmitting, setAppealSubmitting] = useState(false);
  const [appealError, setAppealError] = useState('');
  const [submittedAppeal, setSubmittedAppeal] = useState(null);

  // v4.0 Deterministic Behavioral Forensics Telemetry State
  const [deterministicMetrics, setDeterministicMetrics] = useState({
    activeDutyCyclePct: 100,
    blurCount: 0,
    longestBlurMs: 0,
    onScreenFocusPct: 100,
    gazeEntropyBits: 0,
    cursorExitCount: 0,
    cursorOutsidePct: 0,
    edgeBiasRatio: 0,
    dominantExitEdge: null,
    postLeaveAnswerFlips: 0,
    suspiciousPostLeaveSelections: 0,
    behavioralAnomalyScore: 0,
    riskTier: 'LOW',
    extensionConnected: false,
    extensionVersion: null,
    desktopAgentConnected: false,
    desktopAgentVersion: null,
    bannedExtensions: [],
    suspiciousProcesses: [],
  });

  // v6.0 Upper-Body / Arms Pose Coaching Warnings & Real Browser Video Recording State
  const [poseWarnings, setPoseWarnings] = useState([]);
  const [bodyVisibility, setBodyVisibility] = useState(null);
  const [proctorBodyWarning, setProctorBodyWarning] = useState(null);
  const [recordingMode, setRecordingMode] = useState(RECORDING_MODES.FLAGGED_CLIPS_ONLY);
  const [recorderStatus, setRecorderStatus] = useState({
    status: 'idle',
    recording: false,
    supported: typeof MediaRecorder !== 'undefined',
    mode: RECORDING_MODES.FLAGGED_CLIPS_ONLY,
    uploadedClipsCount: 0,
    uploadedIncidentClipsCount: 0,
    bufferedSeconds: 0,
  });

  // v7.0 ExamSoft-Style Vignette Highlighter, AES-256-GCM Encrypted Recovery Backup & Competency Strengths Report
  const [stemHighlights, setStemHighlights] = useState({});
  const [highlightNotice, setHighlightNotice] = useState('');
  const [backupSaving, setBackupSaving] = useState(false);
  const [backupConfirmMsg, setBackupConfirmMsg] = useState('');
  const [strengthsReport, setStrengthsReport] = useState(null);
  const [strengthsLoading, setStrengthsLoading] = useState(false);

  // v9.0 Tiered Live Multimodal Scene Monitor + Kokoro-82M ONNX Neural TTS + Interactive AI Voice Proctor State
  const [aiDrawerOpen, setAiDrawerOpen] = useState(false);
  const [aiCapabilities, setAiCapabilities] = useState(DEFAULT_AI_PROCTOR_CAPABILITIES);
  const [voiceState, setVoiceState] = useState({
    isSpeaking: false,
    isListening: false,
    realtimeStatus: 'idle',
    activeTtsEngine: 'browser_speech_kokoro_ready',
    kokoroLocalWeightsReady: false,
    muted: false,
    currentCaption: '',
    lastError: null,
  });
  const [lastSceneScan, setLastSceneScan] = useState(null);
  const [proctorVoiceBanner, setProctorVoiceBanner] = useState(null);
  const [realtimeTranscripts, setRealtimeTranscripts] = useState([]);

  // Refs for persistent engines
  const stemContainerRef = useRef(null);
  const backupTimerRef = useRef(null);
  const highlightNoticeTimerRef = useRef(null);
  const videoRef = useRef(null);
  const breakVideoRef = useRef(null);
  const overlayCanvasRef = useRef(null);
  const onnxEngineRef = useRef(null);
  const aggregatorRef = useRef(null);
  const visionEngineRef = useRef(null);
  const audioEngineRef = useRef(null);
  const voiceEngineRef = useRef(null);
  const aiCapabilitiesRef = useRef(aiCapabilities);
  const companionThumbnailRef = useRef(null);
  const companionConnectedRef = useRef(false);
  const currentIdxRef = useRef(0);
  const bodyVisibilityRef = useRef(null);
  const sceneCheckInFlightRef = useRef(false);
  const runLiveSceneCheckRef = useRef(null);
  const browserGuardRef = useRef(null);
  if (!browserGuardRef.current) {
    browserGuardRef.current = new BrowserIntegrityGuard({});
  }
  const telemetryCollectorRef = useRef(null);
  if (!telemetryCollectorRef.current) {
    telemetryCollectorRef.current = new DeterministicTelemetryCollector({ sessionId });
  }
  const calcOpenRef = useRef(false);
  const calcOpenedAtRef = useRef(null);
  const socketRef = useRef(null);
  const questionEnterTsRef = useRef(Date.now());
  const lastAlertTsRef = useRef(0);
  const chatOpenRef = useRef(false);
  const onnxResultRef = useRef(onnxResult);
  const visionStatsRef = useRef(visionStats);
  const audioStatsRef = useRef(audioStats);
  const sessionStatusRef = useRef(null);
  const submitExamRef = useRef(null);
  const mediaStreamRef = useRef(null);
  const showOverlayRef = useRef(showOverlay);
  const intentionalStreamStopRef = useRef(false);
  const reconnectHardwareRef = useRef(null);

  // Refs for WebRTC Callee RTCPeerConnection
  const rtcPcRef = useRef(null);
  const rtcCallIdRef = useRef(null);
  const rtcPendingOfferRef = useRef(null);
  const rtcPendingIceRef = useRef([]);
  const rtcOwnedStreamRef = useRef(null);
  const answersRef = useRef(answers);
  const spreadsheetSyncTimerRef = useRef(null);
  const pendingSpreadsheetPayloadRef = useRef(null);
  const lastSavedDwellTsRef = useRef(Date.now());
  const videoRecorderRef = useRef(null);
  const recordingModeRef = useRef(RECORDING_MODES.FLAGGED_CLIPS_ONLY);
  const lastPoseWarningEmitTsRef = useRef(0);
  const simPoseOverrideUntilRef = useRef(0);
  const examStartWallMsRef = useRef(Date.now());

  useEffect(() => {
    recordingModeRef.current = recordingMode;
  }, [recordingMode]);

  useEffect(() => {
    if (session?.startedAt || session?.started_at) {
      const parsed = new Date(session.startedAt || session.started_at).getTime();
      if (Number.isFinite(parsed) && parsed > 0) {
        examStartWallMsRef.current = parsed;
      }
    }
  }, [session?.startedAt, session?.started_at]);

  useEffect(() => {
    answersRef.current = answers;
  }, [answers]);

  useEffect(() => {
    chatOpenRef.current = chatOpen;
  }, [chatOpen]);

  useEffect(() => {
    showOverlayRef.current = showOverlay;
  }, [showOverlay]);

  useEffect(() => {
    onnxResultRef.current = onnxResult;
  }, [onnxResult]);

  useEffect(() => {
    visionStatsRef.current = visionStats;
  }, [visionStats]);

  useEffect(() => {
    audioStatsRef.current = audioStats;
  }, [audioStats]);

  useEffect(() => {
    mediaStreamRef.current = mediaStream;
  }, [mediaStream]);

  useEffect(() => {
    sessionStatusRef.current = session?.status || null;
  }, [session?.status]);

  useEffect(() => {
    calcOpenRef.current = calcOpen;
  }, [calcOpen]);

  useEffect(() => {
    aiCapabilitiesRef.current = aiCapabilities;
  }, [aiCapabilities]);

  useEffect(() => {
    companionThumbnailRef.current = companionThumbnail;
  }, [companionThumbnail]);

  useEffect(() => {
    companionConnectedRef.current = companionConnected;
  }, [companionConnected]);

  useEffect(() => {
    currentIdxRef.current = currentIdx;
  }, [currentIdx]);

  useEffect(() => {
    bodyVisibilityRef.current = bodyVisibility;
  }, [bodyVisibility]);

  // v9.0 Fetch public AI Proctor capabilities & initialize VoiceProctorEngine (Kokoro-82M ONNX / Realtime / Web Speech)
  useEffect(() => {
    let active = true;

    const engine = new VoiceProctorEngine({
      preferredEngine: 'kokoro_onnx',
      voiceId: 'af_heart',
      onStateChange: (nextState) => {
        if (active) setVoiceState(nextState);
      },
      onTranscript: (entry) => {
        if (!active || !entry?.isFinal || !entry?.text) return;
        // Only capture live realtime transport turns here (Push-to-Talk turns are handled directly by the drawer)
        if (engine.realtimeStatus === 'connected') {
          setRealtimeTranscripts((prev) => [
            ...prev.slice(-30),
            {
              id: `rt-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
              role: entry.role === 'assistant' ? 'assistant' : 'student',
              text: String(entry.text).trim(),
              provider: aiCapabilitiesRef.current?.provider || 'realtime',
              model: aiCapabilitiesRef.current?.activeVoiceModel || 'realtime',
              createdAt: new Date().toISOString(),
            },
          ]);
        }
      },
    });
    voiceEngineRef.current = engine;
    setVoiceState(engine.getState());

    api
      .getAiProctorCapabilities()
      .then((caps) => {
        if (!active || !caps || typeof caps !== 'object') return;
        const merged = { ...DEFAULT_AI_PROCTOR_CAPABILITIES, ...caps };
        setAiCapabilities(merged);
        aiCapabilitiesRef.current = merged;
        engine.setPreferredEngine(
          merged.liveVoiceMode === 'browser_speech' ? 'browser_speech' : 'kokoro_onnx'
        );
        engine.setVoiceId(merged.ttsVoice || 'af_heart');
        engine.setKokoroWeightsHint?.(Boolean(merged.kokoroOnnxWeightsLocal));
        if (merged.liveVoiceMode !== 'browser_speech' && merged.kokoroOnnxWeightsLocal) {
          engine.probeKokoroWeights().catch(() => {});
        }
      })
      .catch(() => {
        // Keep safe DEFAULT_AI_PROCTOR_CAPABILITIES fallback cleanly
      });

    return () => {
      active = false;
      engine.destroy();
      if (voiceEngineRef.current === engine) {
        voiceEngineRef.current = null;
      }
    };
  }, []);

  const capturePrimaryFrame = useCallback(() => {
    return captureFrameDataUrl(videoRef.current, { maxWidth: 512, quality: 0.72 });
  }, []);

  const runLiveSceneCheck = useCallback(
    async (triggerReason = 'scheduled') => {
      const sid = session?.id || sessionId;
      if (!sid || sceneCheckInFlightRef.current) return null;

      sceneCheckInFlightRef.current = true;
      try {
        const primaryFrameDataUrl = capturePrimaryFrame();
        const companionFrameDataUrl = companionThumbnailRef.current || null;
        const v = visionStatsRef.current || {};
        const a = audioStatsRef.current || {};
        const d = onnxResultRef.current || {};
        const pose = bodyVisibilityRef.current || v.pose || null;
        const missingParts = Array.isArray(pose?.missingParts) ? pose.missingParts : [];

        const telemetrySummary = {
          faceCount: v.faceCount ?? 1,
          faceVisible: v.faceCount !== undefined ? Number(v.faceCount) > 0 : true,
          multiFace: Number(v.faceCount ?? 1) >= 2,
          armsVisible: missingParts.length === 0,
          gazeOffScreen: Boolean(v.gaze?.lookingAway),
          speechDetected: Boolean(
            a.speechActive && (a.lipsyncMismatch || a.secondSpeakerDetected)
          ),
          prohibitedObjects: Array.isArray(v.objects) ? v.objects : [],
          companionConnected: Boolean(companionConnectedRef.current),
          trustScore: d.trustScore ?? 98,
          riskScore: Math.max(0, 100 - Number(d.trustScore ?? 98)),
          riskLevel: d.riskLevel || 'LOW',
        };

        const res = await api.analyzeLiveScene(sid, {
          primaryFrameDataUrl,
          companionFrameDataUrl,
          triggerReason,
          telemetrySummary,
          activeQuestionIndex: currentIdxRef.current,
        });

        const scannedAt = res?.log?.createdAt || new Date().toISOString();
        setLastSceneScan({ ...res, scannedAt });

        if (
          res?.anomalyDetected &&
          res?.spokenGuidance &&
          aiCapabilitiesRef.current?.proactiveSpokenCoaching &&
          voiceEngineRef.current
        ) {
          const spokenRes = await voiceEngineRef.current.speakCoaching(res.spokenGuidance, {
            category: `scene_${res.anomalyCategory || 'workspace'}`,
            cooldownMs: 25000,
          });
          if (spokenRes?.spoken) {
            api
              .logSpokenCoaching(sid, {
                message: res.spokenGuidance,
                category: res.anomalyCategory || 'scene_monitor',
                voiceEngine:
                  spokenRes.engineUsed ||
                  voiceEngineRef.current.activeTtsEngine ||
                  'kokoro_onnx',
                voiceId:
                  voiceEngineRef.current.voiceId ||
                  aiCapabilitiesRef.current?.ttsVoice ||
                  'af_heart',
                triggerReason,
              })
              .catch(() => {});
          }
        }

        return res;
      } catch {
        return null;
      } finally {
        sceneCheckInFlightRef.current = false;
      }
    },
    [session?.id, sessionId, capturePrimaryFrame]
  );

  useEffect(() => {
    runLiveSceneCheckRef.current = runLiveSceneCheck;
  }, [runLiveSceneCheck]);

  // v9.0 Non-overlapping background Live Dual-Camera Scene Monitor loop during active exam
  useEffect(() => {
    if (
      session?.status !== 'in_progress' ||
      !session?.id ||
      !aiCapabilities.liveSceneMonitoringEnabled ||
      leaseConflict
    ) {
      return;
    }

    let cancelled = false;
    let sweepTimer = null;
    const intervalMs = Math.max(15, Number(aiCapabilities.liveSceneIntervalSec) || 30) * 1000;

    const scheduleNext = () => {
      if (cancelled) return;
      sweepTimer = setTimeout(async () => {
        if (cancelled) return;
        if (sessionStatusRef.current === 'in_progress') {
          await runLiveSceneCheckRef.current?.('scheduled');
        }
        scheduleNext();
      }, intervalMs);
    };

    scheduleNext();

    return () => {
      cancelled = true;
      if (sweepTimer) clearTimeout(sweepTimer);
    };
  }, [
    session?.id,
    session?.status,
    aiCapabilities.liveSceneMonitoringEnabled,
    aiCapabilities.liveSceneIntervalSec,
    leaseConflict,
  ]);

  // Periodically feed live webcam JPEG frame into an active Realtime Voice & Vision session
  useEffect(() => {
    if (voiceState.realtimeStatus !== 'connected' || session?.status !== 'in_progress') return;
    const frameTimer = setInterval(() => {
      try {
        const frame = capturePrimaryFrame();
        if (frame) voiceEngineRef.current?.sendRealtimeVideoFrame(frame);
      } catch {
        // non-fatal
      }
    }, 4500);
    return () => clearInterval(frameTimer);
  }, [voiceState.realtimeStatus, session?.status, capturePrimaryFrame]);

  // v4.0 Reset DeterministicTelemetryCollector cleanly if sessionId changes & stop on unmount
  useEffect(() => {
    const existing = telemetryCollectorRef.current;
    if (existing && existing.sessionId !== sessionId) {
      existing.stop();
      telemetryCollectorRef.current = new DeterministicTelemetryCollector({ sessionId });
    } else if (existing) {
      existing.sessionId = sessionId;
    }
    return () => {
      telemetryCollectorRef.current?.stop?.();
    };
  }, [sessionId]);

  const refreshDeterministicHud = useCallback(() => {
    const collector = telemetryCollectorRef.current;
    if (!collector) return null;
    const snap = collector.getSnapshot();
    const compact = extractCompactDeterministicMetrics(snap);
    if (compact) setDeterministicMetrics(compact);
    return snap;
  }, []);

  const syncTelemetrySummary = useCallback(
    async (explicitSnapshot = null) => {
      const sid = session?.id || sessionId;
      if (!sid) return null;
      const collector = telemetryCollectorRef.current;
      const snap = explicitSnapshot || collector?.getSnapshot?.();
      if (!snap) return null;
      const payload = buildServerTelemetryPayload(snap);
      if (!payload) return null;
      try {
        return await api.post(`/api/sessions/${encodeURIComponent(sid)}/telemetry-summary`, payload);
      } catch {
        // Gracefully ignore transient offline errors; next 15s cycle or pre-submit sync will push
        return null;
      }
    },
    [session?.id, sessionId]
  );

  // v4.0 Lifecycle: Start DeterministicTelemetryCollector ONLY when session is in_progress
  // (automatically stops during on_break / paused / submitted / terminated / unmount)
  useEffect(() => {
    const collector = telemetryCollectorRef.current;
    if (!collector || !session?.id) return;

    if (session.status !== 'in_progress') {
      collector.stop();
      return;
    }

    collector.sessionId = session.id;
    collector.start();

    // Update exam content DOM bounding box for accurate on-content gaze focus
    const cardEl = document.querySelector('.question-card');
    if (cardEl && typeof cardEl.getBoundingClientRect === 'function') {
      collector.setExamContentRect(cardEl.getBoundingClientRect());
    }

    refreshDeterministicHud();

    // Refresh HUD metrics smoothly every 2s & sync summary to backend every 15s
    const hudTimer = setInterval(() => {
      if (sessionStatusRef.current === 'in_progress') {
        refreshDeterministicHud();
      }
    }, 2000);

    const syncTimer = setInterval(() => {
      if (sessionStatusRef.current === 'in_progress') {
        syncTelemetrySummary();
      }
    }, 15000);

    return () => {
      clearInterval(hudTimer);
      clearInterval(syncTimer);
      collector.stop();
    };
  }, [session?.id, session?.status, refreshDeterministicHud, syncTelemetrySummary]);

  // v4.0 Track active question entry whenever currentIdx or questions changes
  useEffect(() => {
    if (session?.status !== 'in_progress') return;
    const q = questions[currentIdx];
    const collector = telemetryCollectorRef.current;
    if (!q?.id || !collector) return;

    collector.enterQuestion(q.id, {
      wordCount: countQuestionWords(q),
      difficulty: q.difficulty || 'medium',
      topic: q.topic || null,
    });

    const cardEl = document.querySelector('.question-card');
    if (cardEl && typeof cardEl.getBoundingClientRect === 'function') {
      collector.setExamContentRect(cardEl.getBoundingClientRect());
    }
    refreshDeterministicHud();
  }, [currentIdx, questions, session?.status, refreshDeterministicHud]);

  // v4.0 Track Financial Calculator & Scratchpad dwell duration per active question
  useEffect(() => {
    if (session?.status !== 'in_progress') {
      calcOpenedAtRef.current = null;
      return;
    }
    if (calcOpen) {
      calcOpenedAtRef.current = Date.now();
      return () => {
        if (calcOpenedAtRef.current) {
          const deltaMs = Math.max(0, Date.now() - calcOpenedAtRef.current);
          if (deltaMs > 0) {
            telemetryCollectorRef.current?.recordCalculatorUsage?.(deltaMs);
          }
          calcOpenedAtRef.current = null;
        }
      };
    }
    calcOpenedAtRef.current = null;
  }, [calcOpen, session?.status]);

  // 1. Load Session Details
  useEffect(() => {
    let active = true;
    async function fetchSession() {
      setLoading(true);
      setError('');
      try {
        const res = await api.get(`/api/sessions/${encodeURIComponent(sessionId)}?role=student`);
        if (!active) return;
        const rawSess = res?.session || res;
        let sess = {
          ...rawSess,
          qrDataUrl: res?.qrDataUrl || rawSess?.qrDataUrl || rawSess?.qr_data_url || '',
          companionUrl: res?.companionUrl || rawSess?.companionUrl || '',
          visualWatermark: res?.visualWatermark || rawSess?.visualWatermark || null,
        };
        const ex = res?.exam || sess?.exam || null;
        const usr = res?.user || sess?.user || currentUser;
        const qs = res?.questions || ex?.questions || [];
        const chats = res?.chatMessages || res?.chat_messages || sess?.chatMessages || [];

        setExam(ex);
        setStudentUser(usr);
        setQuestions(Array.isArray(qs) ? qs : []);
        setChatMessages(Array.isArray(chats) ? chats : []);
        setCompanionConnected(Boolean(sess?.companionConnected ?? sess?.companion_connected));
        if (sess?.companionStatus?.status === 'reconnecting') {
          setCompanionReconnecting(true);
          if (sess?.companionStatus?.graceMs) setCompanionGraceMs(sess.companionStatus.graceMs);
        }
        if (sess?.companionStatus?.battery && sess.companionStatus.battery.level != null) {
          setCompanionBattery(sess.companionStatus.battery);
        }
        if (sess?.deviceDiagnostics?.gazeCalibrated) {
          setGazeCalibrated(true);
        }
        if (sess?.studentAppeal) {
          setSubmittedAppeal(sess.studentAppeal);
        }

        // Restore saved canonical answers if resuming
        const savedAns = sess?.answers || sess?.answers_json || {};
        if (savedAns && typeof savedAns === 'object') {
          setAnswers(savedAns);
        }

        // Resolve accommodation preset
        const sessAcc = sess?.onboarding?.accommodations || usr?.accommodations;
        const accId =
          (typeof sessAcc === 'string' ? sessAcc : sessAcc?.preset || sessAcc?.id) || 'none';
        const validAcc = ACCOMMODATION_PRESETS[accId] ? accId : 'none';
        setAccommodationKey(validAcc);

        // v3.0 Server-Authoritative Clock initialization (zero pause loss!)
        let resolvedClock = res?.serverClock || null;
        const applyServerClock = (clockObj) => {
          if (clockObj?.remainingSec != null && Number.isFinite(Number(clockObj.remainingSec))) {
            setRemainingSec(Math.max(0, Math.floor(Number(clockObj.remainingSec))));
            return true;
          }
          return false;
        };

        // v3.0 Single-Active-Session Lease Claim / Crash Recovery on active reload
        if (['in_progress', 'paused', 'on_break'].includes(sess?.status)) {
          try {
            const leaseRes = await api.post(`/api/sessions/${encodeURIComponent(sessionId)}/lease`, {
              clientFingerprint: getClientFingerprint(),
            });
            if (!active) return;
            if (leaseRes?.leaseToken) {
              setSessionLease(sessionId, leaseRes.leaseToken);
            }
            if (leaseRes?.session) {
              sess = {
                ...sess,
                ...leaseRes.session,
                qrDataUrl: sess.qrDataUrl,
                companionUrl: sess.companionUrl,
                visualWatermark: sess.visualWatermark,
              };
            }
            if (leaseRes?.serverClock) {
              resolvedClock = leaseRes.serverClock;
            }
          } catch (leaseErr) {
            if (!active) return;
            if (
              leaseErr?.status === 409 &&
              (leaseErr?.data?.code === 'CONCURRENT_SESSION_CONFLICT' ||
                leaseErr?.data?.code === 'STALE_SESSION_LEASE')
            ) {
              setLeaseConflict({
                code: leaseErr.data.code,
                mode: 'lease',
                message:
                  leaseErr.data.error ||
                  'Another browser window currently holds the active lease for this examination session.',
              });
            }
          }
        }

        setSession(sess);

        if (!applyServerClock(resolvedClock)) {
          const baseMins = ex?.durationMinutes ?? ex?.duration_minutes ?? 60;
          const mult = ACCOMMODATION_PRESETS[validAcc]?.extraTimeMultiplier || 1.0;
          const totalSec = Math.round(baseMins * 60 * mult);
          if (sess?.startedAt || sess?.started_at) {
            const pauseMs = Number(sess?.accumulatedPauseMs || 0);
            const elapsed = Math.floor(
              Math.max(0, Date.now() - new Date(sess.startedAt || sess.started_at).getTime() - pauseMs) / 1000
            );
            setRemainingSec(Math.max(0, totalSec - Math.max(0, elapsed)));
          } else {
            setRemainingSec(totalSec);
          }
        }

        if (sess?.status === 'paused') {
          setIntervention({
            action: 'pause',
            message: 'Your examination is currently paused by a Southern College live proctor.',
          });
        } else if (sess?.status === 'submitted' || sess?.status === 'terminated') {
          setSubmissionResult({
            scorePercent: sess.scorePercent ?? sess.score_percent ?? 0,
            trustScore: sess.trustScore ?? sess.trust_score ?? 100,
            riskLevel: sess.riskLevel ?? sess.risk_level ?? 'LOW',
            adjudication: sess.llmAdjudication || sess.llm_adjudication || null,
            status: sess.status,
          });
        }
      } catch (err) {
        if (!active) return;
        setError(err?.message || 'Unable to load examination session.');
      } finally {
        if (active) setLoading(false);
      }
    }
    fetchSession();
    return () => {
      active = false;
    };
  }, [sessionId]);

  // 2. Initialize ONNX Engine (v7.0 Neuro-Symbolic 30x32), Vision Engine, Shared Audio Engine & Offline Sync Queue early
  useEffect(() => {
    let mounted = true;
    const onnx = new OnnxDecisionEngine({ preferV7: true });
    onnxEngineRef.current = onnx;

    onnx
      .init({ preferV7: true })
      .then((status) => {
        if (!mounted) return;
        setOnnxStatus({
          ready: Boolean(status?.ready ?? true),
          backend: status?.inferenceEngine || status?.backend || 'onnx-wasm',
          modelArch: status?.modelArch || 'neuro-symbolic-tcn-30x32',
        });
      })
      .catch(() => {
        if (mounted) {
          setOnnxStatus({
            ready: true,
            backend: 'js-fallback',
            modelArch: 'neuro-symbolic-tcn-30x32',
          });
        }
      });

    const vision = new VisionProctoringEngine();
    visionEngineRef.current = vision;
    vision
      .init?.()
      .then(() => {
        if (mounted && vision.getLoadedModelsSummary) {
          setLoadedModels(vision.getLoadedModelsSummary());
        }
      })
      .catch(() => {});

    const audio = new AudioMonitorEngine({});
    audioEngineRef.current = audio;

    // ExamSoft-Parity Offline Resilience Sync Queue
    const unsubOffline = offlineSyncQueue.subscribe((st) => {
      if (mounted) setOfflineStatus(st);
    });
    offlineSyncQueue.startAutoSync(api, { intervalMs: 3000 });

    return () => {
      mounted = false;
      unsubOffline();
      offlineSyncQueue.stopAutoSync();
      onnx.dispose?.();
      vision.dispose?.();
      audio.dispose?.();
      browserGuardRef.current?.stop?.();
    };
  }, []);

  // Helper to emit Tier 2 TCN Temporal Attention + Biometric/Voiceprint state over WS
  const emitTcnAttentionUpdate = useCallback((decision, vSnap = null, aSnap = null) => {
    if (!decision || !socketRef.current) return;
    const v = vSnap || visionStatsRef.current;
    const a = aSnap || audioStatsRef.current;
    socketRef.current.send(
      'tcn_attention_update',
      {
        attentionWeights: decision.attentionWeights || new Array(30).fill(1 / 30),
        peakSecondOffset: decision.peakSecondOffset ?? 29,
        peakSecondsAgo: decision.peakSecondsAgo ?? 0,
        cheatBenchState: decision.cheatBenchState || 'benign',
        trustScore: decision.trustScore ?? 98,
        riskLevel: decision.riskLevel || 'LOW',
        dominantRisk: decision.dominantRisk || 'benign',
        probabilities: decision.probabilities || {},
        modelArch: decision.modelArch || 'neuro-symbolic-tcn-30x32',
        symbolicRules: decision.symbolicRules || [],
        gdprArt22Trace: decision.gdprArt22Trace || null,
        neuroSymbolicFusion: decision.neuroSymbolicFusion || null,
        liveness: v?.liveness || null,
        biometric: v?.biometric || null,
        lighting: v?.lighting || null,
        audio: a
          ? {
              vadEngine: a.vadEngine || 'spectral-vad',
              sileroProb: a.sileroProb ?? null,
              voiceprintEnrolled: Boolean(a.voiceprintEnrolled),
              speakerVoiceprintDrift: Number(a.speakerVoiceprintDrift ?? 0),
              secondSpeakerDetected: Boolean(a.secondSpeakerDetected),
            }
          : null,
      },
      { queueIfDisconnected: false }
    );
  }, []);

  // Helper to run Tier 2 30x24 TCN-Attention ONNX evaluation
  const runOnnxEvaluation = useCallback(async () => {
    const agg = aggregatorRef.current;
    const onnx = onnxEngineRef.current;
    if (!agg || !onnx) return null;
    // Pass TemporalRiskAggregator directly so v2.0 OnnxDecisionEngine runs the [1, 30, 24] TCN + Attention graph
    const res = onnx.evaluate ? await onnx.evaluate(agg) : await onnx.predict(agg.buildFeatureVector());
    if (res) {
      setOnnxResult(res);
      setOnnxStatus((prev) => ({
        ...prev,
        ready: true,
        backend: res.inferenceEngine || res.backend || prev.backend,
        modelArch: res.modelArch || prev.modelArch,
      }));
    }
    return res;
  }, []);

  const computeSessionOffsetSec = useCallback(() => {
    return Math.max(0, Number(((Date.now() - examStartWallMsRef.current) / 1000).toFixed(1)));
  }, []);

  // v6.0 Capture annotated real-time evidence snapshot (live video + AI overlays + forensic footer bar)
  const captureForensicSnapshot = useCallback((alertLabel, visionOverride = null) => {
    const vData = visionOverride || visionStatsRef.current || null;
    const videoEl =
      videoRef.current && mediaStreamRef.current && videoRef.current.readyState >= 2
        ? videoRef.current
        : null;
    if (visionEngineRef.current?.captureAnnotatedSnapshot) {
      return visionEngineRef.current.captureAnnotatedSnapshot(videoEl, vData, {
        alertLabel: alertLabel || 'Integrity Evidence Snapshot',
        maxWidth: 480,
        quality: 0.72,
      });
    }
    const decision = onnxResultRef.current;
    return createSyntheticPrimaryFrame(
      decision?.trustScore ?? 65,
      decision?.riskLevel ?? 'ELEVATED',
      alertLabel || 'Integrity Evidence Snapshot'
    );
  }, []);

  // Helper to log & broadcast telemetry event through ExamSoft-Parity OfflineSyncQueue
  // v6.0: Automatically attaches annotated real-time snapshots & triggers incident video clip on medium/high/critical alerts
  const recordAndEmitEvent = useCallback(
    async ({
      source,
      eventType,
      severity = 'medium',
      confidence = 0.85,
      description,
      metadata = {},
      snapshotData = null,
      decision = null,
      visionOverride = null,
      skipIncidentClip = false,
    }) => {
      if (!session?.id) return null;
      const latestDecision = decision || onnxResultRef.current;
      const normalizedSev = String(severity || 'medium').toLowerCase();
      const isQuestionable =
        normalizedSev === 'medium' || normalizedSev === 'high' || normalizedSev === 'critical';

      let effectiveSnapshot = snapshotData;
      if (!effectiveSnapshot && isQuestionable) {
        effectiveSnapshot = captureForensicSnapshot(
          `${String(eventType || 'ALERT').replace(/_/g, ' ').toUpperCase()}`,
          visionOverride
        );
      }

      const payload = {
        source,
        eventType,
        severity: normalizedSev,
        confidence,
        description,
        metadata,
        snapshotData: effectiveSnapshot,
        trustScore: latestDecision?.trustScore,
        riskLevel: latestDecision?.riskLevel,
        riskBreakdown: latestDecision?.probabilities,
      };

      let createdEventId = null;
      try {
        const sendRes = await offlineSyncQueue.sendOrEnqueueEvent(session.id, payload, api);
        createdEventId = sendRes?.response?.event?.id || null;
      } catch {
        socketRef.current?.send('telemetry_alert', payload);
      }

      if (
        isQuestionable &&
        !skipIncidentClip &&
        videoRecorderRef.current &&
        videoRecorderRef.current.getStatus?.().recording
      ) {
        videoRecorderRef.current
          .triggerIncidentClip({
            eventId: createdEventId,
            reason: description || `Flagged integrity event: ${eventType}`,
            severity: normalizedSev,
            startOffsetSec: computeSessionOffsetSec(),
          })
          .catch(() => {});
      }

      return createdEventId;
    },
    [session?.id, captureForensicSnapshot, computeSessionOffsetSec]
  );

  // v6.0 Real Browser Video Recording Lifecycle (ExamVideoRecorder)
  useEffect(() => {
    if (session?.status !== 'in_progress' || !session?.id || !mediaStream) {
      if (videoRecorderRef.current) {
        const prevRec = videoRecorderRef.current;
        videoRecorderRef.current = null;
        prevRec.flushAndStop?.().catch(() => {});
      }
      return;
    }

    const recorder = new ExamVideoRecorder({ mode: recordingModeRef.current });
    videoRecorderRef.current = recorder;
    recorder.start(mediaStream, {
      sessionId: session.id,
      mode: recordingModeRef.current,
      apiClient: api,
      onStatusChange: (st) => setRecorderStatus(st),
      onClipUploaded: () => setRecorderStatus(recorder.getStatus()),
      onError: () => setRecorderStatus(recorder.getStatus()),
    });

    return () => {
      if (videoRecorderRef.current === recorder) {
        videoRecorderRef.current = null;
      }
      recorder.flushAndStop?.().catch(() => {});
    };
  }, [session?.id, session?.status, mediaStream]);

  const handleToggleRecordingMode = useCallback(() => {
    setRecordingMode((prev) => {
      const next =
        prev === RECORDING_MODES.FULL_SESSION_RECORDING
          ? RECORDING_MODES.FLAGGED_CLIPS_ONLY
          : RECORDING_MODES.FULL_SESSION_RECORDING;
      recordingModeRef.current = next;
      if (videoRecorderRef.current?.setMode) {
        videoRecorderRef.current.setMode(next);
        setRecorderStatus(videoRecorderRef.current.getStatus());
      } else {
        setRecorderStatus((st) => ({ ...st, mode: next }));
      }
      return next;
    });
  }, []);

  // WebRTC Callee Cleanup & Teardown Helper (never stops primary exam mediaStream!)
  const cleanupWebrtcPeer = useCallback(() => {
    if (rtcPcRef.current) {
      try {
        rtcPcRef.current.ontrack = null;
        rtcPcRef.current.onicecandidate = null;
        rtcPcRef.current.onconnectionstatechange = null;
        rtcPcRef.current.close();
      } catch {
        // ignore
      }
      rtcPcRef.current = null;
    }
    if (rtcOwnedStreamRef.current) {
      rtcOwnedStreamRef.current.getTracks().forEach((t) => {
        try {
          t.stop();
        } catch {
          // ignore
        }
      });
      rtcOwnedStreamRef.current = null;
    }
    rtcPendingOfferRef.current = null;
    rtcPendingIceRef.current = [];
  }, []);

  const handleHangupWebrtcCall = useCallback(
    (notifyPeer = true, reasonMessage = 'Live Proctor Video Pop-In ended.') => {
      const cid = rtcCallIdRef.current;
      if (notifyPeer && cid && socketRef.current) {
        socketRef.current.send('webrtc_hangup', { callId: cid, reason: 'student_hangup' });
      }
      cleanupWebrtcPeer();
      rtcCallIdRef.current = null;
      setWebrtcCall({
        callId: null,
        status: 'ended',
        statusMessage: reasonMessage,
        remoteStream: null,
        localStream: null,
      });
      setTimeout(() => {
        setWebrtcCall((prev) => (prev?.status === 'ended' ? null : prev));
      }, 4500);
    },
    [cleanupWebrtcPeer]
  );

  const handleAcceptWebrtcCall = useCallback(async () => {
    const cid = rtcCallIdRef.current;
    if (!cid) return;

    if (typeof RTCPeerConnection === 'undefined') {
      setWebrtcCall((prev) => ({
        ...(prev || {}),
        status: 'error',
        statusMessage: 'WebRTC RTCPeerConnection is not supported in this browser.',
      }));
      return;
    }

    const savedOffer = rtcPendingOfferRef.current;
    const savedIce = [...rtcPendingIceRef.current];
    cleanupWebrtcPeer();
    rtcPendingOfferRef.current = savedOffer;
    rtcPendingIceRef.current = savedIce;

    let localFeed = mediaStreamRef.current;
    let hardwareNotice = '';
    if (!localFeed && navigator.mediaDevices?.getUserMedia) {
      try {
        localFeed = await navigator.mediaDevices.getUserMedia({ video: true, audio: true });
        rtcOwnedStreamRef.current = localFeed;
      } catch {
        hardwareNotice =
          'Camera/microphone hardware unavailable — connected in receive-only mode to view and hear your proctor.';
      }
    } else if (!localFeed) {
      hardwareNotice =
        'No physical camera/mic attached — connected in receive-only mode so you can receive proctor video/audio.';
    }

    const pc = new RTCPeerConnection({
      iceServers: [{ urls: 'stun:stun.l.google.com:19302' }],
    });
    rtcPcRef.current = pc;

    if (localFeed) {
      localFeed.getTracks().forEach((track) => {
        pc.addTrack(track, localFeed);
      });
    } else {
      try {
        pc.addTransceiver('video', { direction: 'recvonly' });
        pc.addTransceiver('audio', { direction: 'recvonly' });
      } catch {
        // ignore older browser transceiver fallback
      }
    }

    pc.onicecandidate = (ev) => {
      if (ev.candidate && socketRef.current) {
        socketRef.current.send('webrtc_ice_candidate', {
          callId: cid,
          candidate: ev.candidate,
        });
      }
    };

    pc.ontrack = (ev) => {
      const incomingStream = ev.streams?.[0] || new MediaStream([ev.track]);
      setWebrtcCall((prev) => ({
        ...(prev || {}),
        callId: cid,
        status: 'connected',
        remoteStream: incomingStream,
        statusMessage: 'Live peer-to-peer WebRTC stream connected with Southern College proctor.',
      }));
    };

    pc.onconnectionstatechange = () => {
      const st = pc.connectionState;
      if (st === 'connected') {
        setWebrtcCall((prev) => ({
          ...(prev || {}),
          status: 'connected',
          statusMessage: 'Live peer-to-peer WebRTC stream connected with Southern College proctor.',
        }));
      } else if (st === 'failed' || st === 'disconnected' || st === 'closed') {
        setWebrtcCall((prev) =>
          prev && prev.callId === cid && prev.status !== 'ended'
            ? { ...prev, status: 'ended', statusMessage: 'Live Video Pop-In connection closed.' }
            : prev
        );
      }
    };

    setWebrtcCall((prev) => ({
      ...(prev || {}),
      callId: cid,
      status: 'connecting',
      localStream: localFeed || null,
      hardwareNotice,
      statusMessage: 'Establishing encrypted peer-to-peer WebRTC stream...',
    }));

    const pendingOffer = rtcPendingOfferRef.current;
    if (pendingOffer && pendingOffer.sdp) {
      try {
        await pc.setRemoteDescription(new RTCSessionDescription(pendingOffer.sdp));
        for (const cand of rtcPendingIceRef.current) {
          try {
            await pc.addIceCandidate(new RTCIceCandidate(cand));
          } catch {
            // ignore stale ICE
          }
        }
        rtcPendingIceRef.current = [];

        const answer = await pc.createAnswer();
        await pc.setLocalDescription(answer);
        socketRef.current?.send('webrtc_answer', {
          callId: cid,
          sdp: answer,
        });
      } catch (err) {
        setWebrtcCall((prev) => ({
          ...(prev || {}),
          status: 'error',
          statusMessage: `WebRTC negotiation notice: ${err?.message || 'Unable to complete handshake.'}`,
        }));
      }
    }
  }, [cleanupWebrtcPeer]);

  // 3. Connect WebSocket as student (during both onboarding for companion pairing & active exam!)
  useEffect(() => {
    if (!session?.id) return;
    const pairingCode = session.pairingCode || session.pairing_code || '';
    const ws = new VeritasSocket({
      role: 'student',
      sessionId: session.id,
      code: pairingCode,
    });

    ws.on('session_joined', (payload) => {
      if (payload?.presence?.companionConnected || payload?.companionConnected) {
        setCompanionConnected(true);
      }
    });

    ws.on('companion_paired', () => {
      setCompanionReconnecting(false);
      setCompanionConnected(true);
    });

    ws.on('companion_reconnecting', (payload) => {
      setCompanionReconnecting(true);
      if (payload?.graceMs) setCompanionGraceMs(Number(payload.graceMs));
    });

    ws.on('companion_reconnected', () => {
      setCompanionReconnecting(false);
      setCompanionConnected(true);
    });

    ws.on('companion_disconnected', () => {
      setCompanionReconnecting(false);
      setCompanionConnected(false);
      // Note: Server wsHub already logs the authoritative companion_disconnected DB event
      // when an exam is in_progress; update local temporal aggregator & ONNX score only.
      if (aggregatorRef.current) {
        const pushComp = aggregatorRef.current.pushCompanionSample || aggregatorRef.current.recordCompanion;
        pushComp?.call(aggregatorRef.current, { status: 'disconnected', disconnected: true });
        runOnnxEvaluation().catch(() => {});
      }
    });

    ws.on('companion_telemetry', (payload) => {
      setCompanionReconnecting(false);
      setCompanionConnected(true);
      if (payload?.thumbnailDataUrl) setCompanionThumbnail(payload.thumbnailDataUrl);
      if (payload?.tiltDelta != null) setCompanionTilt(Number(payload.tiltDelta));
      if (payload?.battery && payload.battery.level != null) {
        setCompanionBattery(payload.battery);
      }
      if (aggregatorRef.current) {
        const pushComp = aggregatorRef.current.pushCompanionSample || aggregatorRef.current.recordCompanion;
        pushComp?.call(aggregatorRef.current, payload);
      }
    });

    ws.on('concurrent_login_attempt', (payload) => {
      setSecurityNotice(
        payload?.message ||
          'Security Alert: Another browser attempted to access your active examination session and was blocked by VeritasProctor.'
      );
    });

    ws.on('session_lease_revoked', (payload) => {
      clearSessionLease(session.id);
      setLeaseConflict({
        code: 'SESSION_LEASE_REVOKED',
        mode: 'lease',
        message:
          payload?.message ||
          'Your examination session lease was transferred to another browser via crash recovery.',
      });
    });

    ws.on('proctor_chat', (payload) => {
      const incoming = {
        id: payload?.id || `ws-${Date.now()}`,
        senderRole: payload?.senderRole || payload?.sender_role || 'proctor',
        senderName: payload?.senderName || payload?.sender_name || 'Live Proctor',
        message: payload?.message || '',
        createdAt: payload?.createdAt || new Date().toISOString(),
      };
      setChatMessages((prev) => {
        if (prev.some((m) => m.id === incoming.id)) return prev;
        // Replace optimistic local message echoed back from server
        const optIdx = prev.findIndex(
          (m) =>
            String(m.id || '').startsWith('local-') &&
            m.senderRole === incoming.senderRole &&
            m.message === incoming.message
        );
        if (optIdx !== -1) {
          const next = [...prev];
          next[optIdx] = incoming;
          return next;
        }
        return [...prev, incoming];
      });
      if (incoming.senderRole !== 'student' && !chatOpenRef.current) {
        setUnreadChat((c) => c + 1);
      }
    });

    ws.on('proctor_control', (payload) => {
      const action = payload?.action;
      if (payload?.serverClock?.remainingSec != null && Number.isFinite(Number(payload.serverClock.remainingSec))) {
        setRemainingSec(Math.max(0, Math.floor(Number(payload.serverClock.remainingSec))));
      }
      if (action === 'resume') {
        setIntervention(null);
        setSession((s) => (s ? { ...s, status: 'in_progress', pausedAt: null } : s));
        setChatMessages((prev) => [
          ...prev,
          {
            id: `sys-${Date.now()}`,
            senderRole: 'system',
            senderName: 'VeritasProctor',
            message: payload?.message || 'Proctor resumed your examination session (zero time lost).',
            createdAt: new Date().toISOString(),
          },
        ]);
      } else if (action === 'pause' || action === 'terminate' || action === 'warn') {
        setIntervention({
          action,
          message: payload?.message,
        });
        if (action === 'pause') {
          setSession((s) => (s ? { ...s, status: 'paused' } : s));
        } else if (action === 'terminate') {
          setSession((s) => (s ? { ...s, status: 'terminated' } : s));
        }
      }
    });

    // v6.0 Live Proctor Body-Visibility Warning (e.g., "Warn: Keep Arms Visible")
    ws.on('body_part_warning', (payload) => {
      const msg =
        payload?.message ||
        'Your arms or hands moved out of camera view. Please keep both hands visibly on your workspace.';
      setProctorBodyWarning({
        message: msg,
        proctorName: payload?.proctorName || 'Southern College Proctor',
        timestamp: new Date().toISOString(),
      });
      if (aiCapabilitiesRef.current?.proactiveSpokenCoaching && voiceEngineRef.current) {
        voiceEngineRef.current
          .speakCoaching(msg, { category: 'pose_warning', cooldownMs: 25000 })
          .catch(() => {});
      }
    });

    // v9.0 Live Proctor Direct Spoken Announcement (Kokoro-82M ONNX / Web Speech)
    ws.on('proctor_speak', (payload) => {
      const msg = String(payload?.message || '').trim();
      if (!msg) return;
      const proctorName = payload?.proctorName || 'Southern College Proctor';
      setProctorVoiceBanner({
        message: msg,
        proctorName,
        timestamp: new Date().toISOString(),
      });
      voiceEngineRef.current
        ?.speak(msg, {
          voiceId: payload?.voice || aiCapabilitiesRef.current?.ttsVoice || 'af_heart',
          interrupt: payload?.priority === 'urgent',
        })
        .catch(() => {});
    });

    // v9.0 On-Demand Live Dual-Camera Scene Scan Requested by Proctor
    ws.on('request_live_scene_scan', () => {
      runLiveSceneCheckRef.current?.('proctor_requested_scan');
    });

    // v9.0 Keep student's mini-status bar in sync when server broadcasts a scene analysis
    ws.on('ai_scene_analysis', (payload) => {
      if (payload?.sceneSummary) {
        setLastSceneScan({
          ...payload,
          scannedAt: payload?.log?.createdAt || new Date().toISOString(),
        });
      }
    });

    // WebRTC Live Pop-In Signaling (Callee: Student Exam Room)
    ws.on('webrtc_call_request', (payload) => {
      const cid = payload?.callId || `call-${Date.now()}`;
      rtcCallIdRef.current = cid;
      rtcPendingIceRef.current = [];
      setWebrtcCall({
        callId: cid,
        proctorName: payload?.proctorName || 'Southern College Proctor',
        status: 'incoming',
        remoteStream: null,
        localStream: mediaStreamRef.current || null,
        statusMessage: 'Incoming peer-to-peer live video/audio pop-in from your Southern College proctor.',
        hardwareNotice: '',
      });
    });

    ws.on('webrtc_offer', async (payload) => {
      const cid = payload?.callId || rtcCallIdRef.current;
      if (!cid || !payload?.sdp) return;
      rtcCallIdRef.current = cid;
      rtcPendingOfferRef.current = { callId: cid, sdp: payload.sdp };

      // If student already clicked Answer before the SDP offer arrived, complete handshake immediately
      const pc = rtcPcRef.current;
      if (pc && pc.signalingState !== 'closed' && !pc.remoteDescription) {
        try {
          await pc.setRemoteDescription(new RTCSessionDescription(payload.sdp));
          for (const cand of rtcPendingIceRef.current) {
            try {
              await pc.addIceCandidate(new RTCIceCandidate(cand));
            } catch {
              // ignore
            }
          }
          rtcPendingIceRef.current = [];
          const answer = await pc.createAnswer();
          await pc.setLocalDescription(answer);
          ws.send('webrtc_answer', { callId: cid, sdp: answer });
        } catch {
          // ignore
        }
      } else if (!pc) {
        setWebrtcCall((prev) =>
          prev
            ? prev
            : {
                callId: cid,
                proctorName: payload?.proctorName || 'Southern College Proctor',
                status: 'incoming',
                remoteStream: null,
                localStream: mediaStreamRef.current || null,
                statusMessage: 'Incoming live video pop-in ready to answer.',
                hardwareNotice: '',
              }
        );
      }
    });

    ws.on('webrtc_ice_candidate', async (payload) => {
      if (!payload?.candidate) return;
      const pc = rtcPcRef.current;
      if (pc && pc.remoteDescription) {
        try {
          await pc.addIceCandidate(new RTCIceCandidate(payload.candidate));
        } catch {
          // ignore
        }
      } else {
        rtcPendingIceRef.current.push(payload.candidate);
      }
    });

    ws.on('webrtc_hangup', () => {
      cleanupWebrtcPeer();
      rtcCallIdRef.current = null;
      setWebrtcCall({
        callId: null,
        status: 'ended',
        statusMessage: 'Live Proctor Video Pop-In closed by proctor.',
        remoteStream: null,
        localStream: null,
      });
      setTimeout(() => {
        setWebrtcCall((prev) => (prev?.status === 'ended' ? null : prev));
      }, 4000);
    });

    ws.connect();
    socketRef.current = ws;

    return () => {
      cleanupWebrtcPeer();
      ws.close();
      socketRef.current = null;
    };
  }, [session?.id, cleanupWebrtcPeer]);

  // 4. Active Exam Monitoring Loop (Vision + Audio + Browser Guard + ONNX Decision + Proctor Stream)
  const isExamActive =
    session?.status === 'in_progress' ||
    session?.status === 'paused' ||
    session?.status === 'on_break';

  useEffect(() => {
    if (!isExamActive || !session?.id) return;

    const strictnessKey = exam?.strictnessProfile || exam?.strictness_profile || 'standard_mba';
    const accPreset = ACCOMMODATION_PRESETS[accommodationKey] || ACCOMMODATION_PRESETS.none;
    const agg = new TemporalRiskAggregator({
      accommodation: accommodationKey,
      strictness: strictnessKey,
    });
    aggregatorRef.current = agg;

    // Attach stream to HUD video element
    let activeStream = mediaStream;
    let audioEngine = null;
    let browserGuard = null;
    let cancelled = false;

    const startSensors = async () => {
      if (!activeStream && !demoHardwareMode && navigator.mediaDevices?.getUserMedia) {
        try {
          activeStream = await navigator.mediaDevices.getUserMedia({ video: true, audio: true });
          if (!cancelled) setMediaStream(activeStream);
        } catch {
          if (!cancelled) setDemoHardwareMode(true);
        }
      }

      if (videoRef.current && activeStream) {
        videoRef.current.srcObject = activeStream;
      }

      // Reuse shared AudioMonitorEngine so Step 2 26-D MFCC voiceprint stays enrolled!
      if (activeStream && activeStream.getAudioTracks().length > 0) {
        try {
          audioEngine = audioEngineRef.current || new AudioMonitorEngine({});
          audioEngine.allowScreenReader = Boolean(accPreset.allowScreenReader);
          audioEngine.setAccommodation?.(accPreset);
          audioEngine.onEvent = (evt) => {
            if (sessionStatusRef.current === 'paused' || sessionStatusRef.current === 'on_break') return;
            const isMicHealthEvt = evt?.eventType === 'audio_mic_muted_or_disconnected';
            if (isMicHealthEvt || !accPreset.allowScreenReader) {
              recordAndEmitEvent({
                source: 'audio',
                eventType: evt?.eventType || 'audio_lipsync_mismatch',
                severity: evt?.severity || 'high',
                confidence: evt?.confidence ?? 0.88,
                description: evt?.description || 'Room speech detected while candidate lips remained stationary.',
                metadata: evt?.metadata || {},
              });
            }
          };
          audioEngineRef.current = audioEngine;
          if (!audioEngine.running) {
            await audioEngine.attachStream(activeStream, { trySilero: true });
          }
          audioEngine.calibrateNoiseFloor?.(1000).catch(() => {});
          if (!cancelled) {
            setAudioStats((prev) => ({
              ...prev,
              vadEngine: audioEngine.vadEngine || prev.vadEngine,
              voiceprintEnrolled: Boolean(audioEngine.voiceprintEnrolled || prev.voiceprintEnrolled),
              micHealth: audioEngine.micHealth || 'ok',
            }));
          }
        } catch {
          // non-fatal
        }
      }

      // Reuse persistent BrowserIntegrityGuard (preserving any Step 6 screenShare stream!)
      try {
        const prevGuard = browserGuardRef.current;
        browserGuard = prevGuard || new BrowserIntegrityGuard({});
        browserGuard.requireEntireScreenShare = strictnessKey === 'high_stakes';
        browserGuard.onEvent = async (violation) => {
          if (sessionStatusRef.current === 'paused' || sessionStatusRef.current === 'on_break') return;
          const evType = violation?.eventType || violation?.type || 'tab_switch';
          const pushBrowser = agg.pushBrowserEvent || agg.recordBrowserEvent;
          pushBrowser?.call(agg, evType, violation?.metadata || violation);
          const decision = await runOnnxEvaluation();
          emitTcnAttentionUpdate(decision);
          await recordAndEmitEvent({
            source: 'browser',
            eventType: evType,
            severity: violation?.severity || 'high',
            confidence: violation?.confidence ?? 0.96,
            description: violation?.description || `Browser integrity violation: ${evType}`,
            metadata: violation?.metadata || violation,
            decision,
          });
        };
        browserGuardRef.current = browserGuard;
        browserGuard.start?.();
      } catch {
        // non-fatal
      }
    };

    startSensors();

    // Periodic Edge AI sampling (non-overlapping sequential scheduler — zero tick pile-up on slow CPUs!)
    let tickCount = 0;
    let loopTimer = null;

    const runMonitoringTick = async () => {
      if (cancelled) return;
      let nextDelayMs = 1500;

      if (
        sessionStatusRef.current !== 'paused' &&
        sessionStatusRef.current !== 'on_break'
      ) {
        tickCount += 1;

        let vRes = null;
        let aRes = null;

        const liveStream = mediaStreamRef.current || activeStream;
        if (videoRef.current && liveStream && videoRef.current.readyState >= 2 && visionEngineRef.current?.analyzeFrame) {
          try {
            vRes = await visionEngineRef.current.analyzeFrame(videoRef.current);
            if (!cancelled) {
              setVisionStats(vRes);
              if (vRes?.activeModels) {
                setLoadedModels(vRes.activeModels);
              }
              if (showOverlayRef.current && overlayCanvasRef.current && visionEngineRef.current.drawOverlay) {
                visionEngineRef.current.drawOverlay(overlayCanvasRef.current, vRes);
              }
              // Feed gaze sample into Anti-Overlay GazeDomOverlayDetector
              if (vRes?.gaze && browserGuardRef.current?.recordGazeSample) {
                browserGuardRef.current.recordGazeSample(vRes.gaze);
              }

              // v6.0 Track Upper-Body / Arms Coaching & Formal Warnings (MediaPipe Pose-33)
              const poseData = vRes?.pose || null;
              if (poseData && Date.now() > simPoseOverrideUntilRef.current) {
                const activePoseWarns = Array.isArray(poseData.activeWarnings)
                  ? poseData.activeWarnings
                  : [];
                setBodyVisibility(poseData);
                setPoseWarnings(activePoseWarns);

                const formalWarns = activePoseWarns.filter(
                  (w) => w.tier === 'warning' || w.severity === 'warning'
                );
                if (
                  formalWarns.length > 0 &&
                  Date.now() - lastPoseWarningEmitTsRef.current >= 10000
                ) {
                  lastPoseWarningEmitTsRef.current = Date.now();
                  const primaryWarn = formalWarns[0];
                  if (
                    aiCapabilitiesRef.current?.proactiveSpokenCoaching &&
                    primaryWarn?.message &&
                    voiceEngineRef.current
                  ) {
                    voiceEngineRef.current
                      .speakCoaching(primaryWarn.message, {
                        category: 'pose_warning',
                        cooldownMs: 25000,
                      })
                      .then((spokenRes) => {
                        if (spokenRes?.spoken && session?.id) {
                          api
                            .logSpokenCoaching(session.id, {
                              message: primaryWarn.message,
                              category: 'pose_warning',
                              voiceEngine:
                                spokenRes.engineUsed ||
                                voiceEngineRef.current?.activeTtsEngine ||
                                'kokoro_onnx',
                              voiceId:
                                voiceEngineRef.current?.voiceId ||
                                aiCapabilitiesRef.current?.ttsVoice ||
                                'af_heart',
                              triggerReason: 'pose_warning',
                            })
                            .catch(() => {});
                        }
                      })
                      .catch(() => {});
                  }
                  const poseSnap = captureForensicSnapshot(
                    `BODY OUT OF SIGHT: ${String(primaryWarn.part || 'UPPER BODY')
                      .replace(/_/g, ' ')
                      .toUpperCase()}`,
                    vRes
                  );
                  recordAndEmitEvent({
                    source: 'primary_cam',
                    eventType: 'body_part_out_of_sight',
                    severity: 'high',
                    confidence: 0.91,
                    description: primaryWarn.message,
                    metadata: {
                      code: primaryWarn.code,
                      part: primaryWarn.part,
                      tier: primaryWarn.tier,
                      missingMs: primaryWarn.missingMs,
                      missingParts: poseData.missingParts || [],
                      bodyVisibilityScore: poseData.bodyVisibilityScore,
                      shoulderTiltDeg: poseData.shoulderTiltDeg,
                    },
                    snapshotData: poseSnap,
                    decision: onnxResultRef.current,
                  }).catch(() => {});
                }
              }
            }
          } catch {
            // ignore transient frame error
          }
        }

        if (cancelled) return;

        // Adapt polling interval cleanly when PerformanceGovernor steps down on thermally throttled CPUs
        const govTier = vRes?.performance?.tier;
        if (govTier === 'SURVIVAL_FALLBACK') nextDelayMs = 3500;
        else if (govTier === 'LOW_POWER_EDGE') nextDelayMs = 2400;
        else if (govTier === 'BALANCED') nextDelayMs = 1800;

        // Read behavioral anti-overlay & keystroke biometric telemetry
        const behavioral = browserGuardRef.current?.getBehavioralTelemetry?.() || null;
        if (behavioral?.keystrokeAnomalyScore > 0.15) {
          agg.pushKeystrokeAnomaly?.(behavioral.keystrokeAnomalyScore);
        }

        if (vRes) {
          const pushVis = agg.pushVisionSample || agg.recordVision;
          pushVis?.call(agg, {
            ...vRes,
            identityDrift: vRes?.biometric?.identityDrift ?? vRes?.identityDrift ?? 0,
            liveness: vRes?.liveness,
            lighting: vRes?.lighting,
            handObjectInteraction: vRes?.handObjectInteraction ?? 0,
            overlayGazeDomMismatch: behavioral?.overlayGazeDomMismatch ?? 0,
          });
          // v7.0 Explicitly feed PoseLandmarker upper-body telemetry into 32-feature Neuro-Symbolic TCN
          if (vRes?.pose) {
            agg.pushPose?.(vRes.pose);
          }
          // v4.0 Feed live gaze & head-pose frame into 24-Zone DeterministicTelemetryCollector
          telemetryCollectorRef.current?.recordGazeFrame?.({
            gaze: vRes.gaze,
            headPose: vRes.headPose,
            lookingAway: Boolean(vRes.gaze?.lookingAway),
            timestamp: Date.now(),
          });
        } else {
          // Normal benign heartbeat sample in simulation mode
          const pushVis = agg.pushVisionSample || agg.recordVision;
          pushVis?.call(agg, {
            faceCount: 1,
            gaze: { lookingAway: false },
            headPose: { yaw: 2, pitch: -3, roll: 0 },
            objects: [],
            overlayGazeDomMismatch: behavioral?.overlayGazeDomMismatch ?? 0,
          });
          // v4.0 Record natural center reading scanpath sample in demo/no-camera mode
          const simSx = 0.36 + ((tickCount % 3) * 0.14);
          const simSy = 0.34 + ((tickCount % 2) * 0.18);
          telemetryCollectorRef.current?.recordGazeFrame?.({
            gaze: { sx: simSx, sy: simSy, lookingAway: false },
            headPose: { yaw: 1, pitch: -2, roll: 0 },
            lookingAway: false,
            timestamp: Date.now(),
            dtMs: nextDelayMs,
          });
        }

        if (audioEngineRef.current?.sample) {
          try {
            aRes = await audioEngineRef.current.sample({
              lipsMoving: Boolean(vRes?.lipsMoving),
              mouthOpenRatio: vRes?.mouthOpenRatio,
              faceCount: vRes?.faceCount ?? 1,
              allowScreenReader: Boolean(accPreset.allowScreenReader),
            });
            if (!cancelled) {
              setAudioStats({
                level: aRes?.level ?? 0,
                speechActive: Boolean(aRes?.speechActive),
                lipsyncMismatch: Boolean(aRes?.lipSyncMismatch ?? aRes?.lipsyncMismatch),
                sileroProb: aRes?.sileroProb ?? null,
                speakerVoiceprintDrift: Number(aRes?.speakerVoiceprintDrift ?? 0),
                secondSpeakerDetected: Boolean(aRes?.secondSpeakerDetected),
                voiceprintEnrolled: Boolean(aRes?.voiceprintEnrolled),
                vadEngine: aRes?.vadEngine || 'spectral-vad',
                micHealth: aRes?.micHealth || 'ok',
              });
            }
            const pushAud = agg.pushAudioSample || agg.recordAudio;
            pushAud?.call(agg, aRes);
            if (aRes?.speechActive) {
              telemetryCollectorRef.current?.recordAudioSpeechOnQuestion?.(nextDelayMs);
            }
          } catch {
            // ignore
          }
        }

        // Flush live calculator dwell incrementally when open
        if (calcOpenRef.current && calcOpenedAtRef.current) {
          const nowCalcTs = Date.now();
          const calcDelta = Math.max(0, nowCalcTs - calcOpenedAtRef.current);
          if (calcDelta > 0) {
            telemetryCollectorRef.current?.recordCalculatorUsage?.(calcDelta);
            calcOpenedAtRef.current = nowCalcTs;
          }
        }

        // Push fresh v4.0 deterministic telemetry metrics to HUD & feed v7.0 Neuro-Symbolic TCN (30x32)
        const collectorSnapshot = !cancelled
          ? refreshDeterministicHud()
          : telemetryCollectorRef.current?.getSnapshot?.() || null;
        if (collectorSnapshot) {
          agg.pushBehavioral?.(collectorSnapshot);
          const envAtt = collectorSnapshot.environmentAttestation;
          if (
            envAtt &&
            (envAtt.desktopAgentConnected ||
              (envAtt.suspiciousProcesses && envAtt.suspiciousProcesses.length > 0) ||
              (envAtt.suspiciousPorts && envAtt.suspiciousPorts.length > 0))
          ) {
            agg.pushOsSentinel?.(envAtt);
          }
        }

        if (cancelled) return;

        const decision = await runOnnxEvaluation();
        if (cancelled) return;

        // Stream live 30-second TCN Attention Localization, Neuro-Symbolic Rules & CheatBench state to Proctor Dashboard
        if (decision) {
          emitTcnAttentionUpdate(decision, vRes, aRes);
        }

        // Capture & send throttled preview frame to Proctor Command Center every 2nd tick (~3s)
        if (tickCount % 2 === 0 && socketRef.current) {
          let thumb = null;
          if (videoRef.current && liveStream && videoRef.current.readyState >= 2 && visionEngineRef.current?.captureThumbnail) {
            thumb = visionEngineRef.current.captureThumbnail(videoRef.current, 320, 0.65);
          } else {
            thumb = createSyntheticPrimaryFrame(
              decision?.trustScore ?? 98,
              decision?.riskLevel ?? 'LOW',
              `${studentUser?.name || 'Candidate'} · ${exam?.code || 'MBA'}`
            );
          }
          socketRef.current.send('primary_frame', {
            thumbnailDataUrl: thumb,
            trustScore: decision?.trustScore ?? 98,
            riskLevel: decision?.riskLevel ?? 'LOW',
            riskBreakdown: decision?.probabilities || {},
            dominantRisk: decision?.dominantRisk || 'benign',
            cheatBenchState: decision?.cheatBenchState || 'benign',
            latencyMs: decision?.latencyMs ?? 1.0,
          });
        }

        // Auto-emit ONNX decision alert if trust drops into HIGH/CRITICAL (debounced 15s)
        if (decision && decision.trustScore < 62 && Date.now() - lastAlertTsRef.current > 15000) {
          lastAlertTsRef.current = Date.now();
          const snap = captureForensicSnapshot(
            `${String(decision.dominantRisk || 'ONNX ALERT').replace(/_/g, ' ').toUpperCase()} (TRUST ${decision.trustScore})`,
            vRes
          );
          const archLabel =
            decision.modelArch === 'neuro-symbolic-tcn-30x32' ? 'Neuro-Sym 30×32' : 'TCN-30×24';
          await recordAndEmitEvent({
            source: 'onnx_decision',
            eventType: decision.dominantRisk || 'onnx_risk_threshold',
            severity: decision.trustScore < 40 ? 'critical' : 'high',
            confidence: Number((1 - (decision.probabilities?.benign ?? 0.5)).toFixed(2)),
            description: `Edge-ONNX ${archLabel} model flagged ${RISK_CLASS_LABELS[decision.dominantRisk] || decision.dominantRisk} (Trust Score: ${decision.trustScore}/100 · CheatBench: ${String(decision.cheatBenchState || 'attempt').toUpperCase()}).`,
            metadata: {
              topFactors: decision.topContributingFactors || decision.topFactors,
              peakSecondOffset: decision.peakSecondOffset,
              cheatBenchState: decision.cheatBenchState,
              modelArch: decision.modelArch,
              symbolicRules: decision.symbolicRules || [],
              gdprArt22Trace: decision.gdprArt22Trace || null,
              neuroSymbolicFusion: decision.neuroSymbolicFusion || null,
            },
            snapshotData: snap,
            decision,
          });
        }
      }

      if (!cancelled) {
        loopTimer = setTimeout(runMonitoringTick, nextDelayMs);
      }
    };

    loopTimer = setTimeout(runMonitoringTick, 1500);

    return () => {
      cancelled = true;
      if (loopTimer) clearTimeout(loopTimer);
      audioEngine?.stop?.();
      browserGuard?.stop?.();
    };
  }, [isExamActive, session?.id, accommodationKey, emitTcnAttentionUpdate, recordAndEmitEvent, runOnnxEvaluation]);

  // 4b. Hardware Camera Track Health Monitor & Auto-Healing (v3.0)
  const handleReconnectHardware = useCallback(
    async ({ auto = false } = {}) => {
      if (!navigator?.mediaDevices?.getUserMedia) {
        setHardwareIssue({
          type: 'camera',
          reason: 'Browser media capture API is unavailable on this workstation.',
          recovering: false,
        });
        return;
      }
      setReconnectingHardware(true);
      setHardwareIssue((prev) => (prev ? { ...prev, recovering: true } : prev));
      intentionalStreamStopRef.current = true;

      try {
        if (mediaStreamRef.current) {
          mediaStreamRef.current.getTracks().forEach((t) => {
            try {
              t.stop();
            } catch {
              // ignore
            }
          });
        }

        let newStream = null;
        try {
          newStream = await navigator.mediaDevices.getUserMedia({
            video: { width: { ideal: 640 }, height: { ideal: 400 }, facingMode: 'user' },
            audio: true,
          });
        } catch {
          newStream = await navigator.mediaDevices.getUserMedia({ video: true, audio: true });
        }

        mediaStreamRef.current = newStream;
        setMediaStream(newStream);
        setDemoHardwareMode(false);

        if (videoRef.current) {
          videoRef.current.srcObject = newStream;
          videoRef.current.play?.().catch(() => {});
        }
        if (breakVideoRef.current) {
          breakVideoRef.current.srcObject = newStream;
          breakVideoRef.current.play?.().catch(() => {});
        }
        if (audioEngineRef.current && newStream.getAudioTracks().length > 0) {
          await audioEngineRef.current.attachStream(newStream, { trySilero: true }).catch(() => {});
        }

        setAudioStats((prev) => ({ ...prev, micHealth: 'ok' }));
        setHardwareIssue(null);

        await recordAndEmitEvent({
          source: 'primary_cam',
          eventType: 'camera_stream_restored',
          severity: 'info',
          confidence: 1.0,
          description: auto
            ? 'Candidate primary webcam and microphone automatically reconnected after transient hardware interruption.'
            : 'Candidate manually reconnected webcam and microphone hardware mid-exam.',
          metadata: { auto, nonPunitiveWarning: true },
        });
      } catch (err) {
        setHardwareIssue({
          type: 'camera',
          reason:
            err?.message ||
            'Unable to reconnect camera/microphone automatically. Ensure no other app is locking the webcam and click Reconnect Hardware.',
          recovering: false,
        });
      } finally {
        setTimeout(() => {
          intentionalStreamStopRef.current = false;
        }, 400);
        setReconnectingHardware(false);
      }
    },
    [recordAndEmitEvent]
  );

  reconnectHardwareRef.current = handleReconnectHardware;

  useEffect(() => {
    if (!isExamActive || demoHardwareMode || !mediaStream) return;
    const videoTrack = mediaStream.getVideoTracks?.()[0];
    if (!videoTrack) return;

    let autoRetryTimer = null;

    const handleInterrupted = (reason) => {
      if (intentionalStreamStopRef.current) return;
      if (sessionStatusRef.current === 'submitted' || sessionStatusRef.current === 'terminated') return;
      setHardwareIssue({
        type: 'camera',
        reason:
          reason === 'ended'
            ? 'Webcam stream ended or USB camera unplugged.'
            : 'Webcam stream temporarily muted by operating system.',
        recovering: reason === 'ended',
      });
      recordAndEmitEvent({
        source: 'primary_cam',
        eventType: 'camera_stream_interrupted',
        severity: 'medium',
        confidence: 1.0,
        description: `Primary webcam track interrupted (${reason}); non-punitive hardware recovery banner displayed.`,
        metadata: { reason, nonPunitiveWarning: true },
      }).catch(() => {});

      if (reason === 'ended') {
        autoRetryTimer = setTimeout(() => {
          reconnectHardwareRef.current?.({ auto: true });
        }, 1500);
      }
    };

    const onEnded = () => handleInterrupted('ended');
    const onMute = () => handleInterrupted('mute');
    const onUnmute = () => {
      if (intentionalStreamStopRef.current || videoTrack.readyState === 'ended') return;
      setHardwareIssue((prev) => {
        if (!prev) return null;
        recordAndEmitEvent({
          source: 'primary_cam',
          eventType: 'camera_stream_restored',
          severity: 'info',
          confidence: 1.0,
          description: 'Primary webcam video track resumed cleanly after transient OS mute.',
          metadata: { reason: 'unmute', nonPunitiveWarning: true },
        }).catch(() => {});
        return null;
      });
    };

    videoTrack.addEventListener?.('ended', onEnded);
    videoTrack.addEventListener?.('mute', onMute);
    videoTrack.addEventListener?.('unmute', onUnmute);

    return () => {
      if (autoRetryTimer) clearTimeout(autoRetryTimer);
      videoTrack.removeEventListener?.('ended', onEnded);
      videoTrack.removeEventListener?.('mute', onMute);
      videoTrack.removeEventListener?.('unmute', onUnmute);
    };
  }, [isExamActive, demoHardwareMode, mediaStream, recordAndEmitEvent]);

  // 5. Server-Authoritative Exam Countdown Timer (pauses cleanly on proctor pause, supervised break, or lease conflict)
  useEffect(() => {
    if (session?.status !== 'in_progress' || leaseConflict) return;
    const t = setInterval(() => {
      setRemainingSec((prev) => {
        if (prev <= 1) {
          clearInterval(t);
          return 0;
        }
        return prev - 1;
      });
    }, 1000);
    return () => clearInterval(t);
  }, [session?.status, leaseConflict]);

  // 5b. Supervised Break Elapsed Duration Ticker & Break Camera Preview Binding
  useEffect(() => {
    if (session?.status !== 'on_break') {
      setBreakElapsedSec(0);
      return;
    }
    const pausedMs = session?.pausedAt ? new Date(session.pausedAt).getTime() : Date.now();
    const updateElapsed = () => {
      setBreakElapsedSec(Math.max(0, Math.floor((Date.now() - pausedMs) / 1000)));
    };
    updateElapsed();
    const timer = setInterval(updateElapsed, 1000);
    return () => clearInterval(timer);
  }, [session?.status, session?.pausedAt]);

  useEffect(() => {
    if (session?.status === 'on_break' && breakVideoRef.current && mediaStream) {
      breakVideoRef.current.srcObject = mediaStream;
      breakVideoRef.current.play?.().catch(() => {});
    }
  }, [session?.status, mediaStream]);

  // Auto-submit cleanly when countdown reaches 0 (uses latest answers via ref)
  useEffect(() => {
    if (remainingSec === 0 && session?.status === 'in_progress' && !submitting && !leaseConflict) {
      submitExamRef.current?.();
    }
  }, [remainingSec, session?.status, submitting, leaseConflict]);

  // v3.0 Single-Session Lease Force Takeover Recovery Handler
  const handleForceTakeoverLease = async () => {
    if (!leaseConflict || recoveringLease) return;
    setRecoveringLease(true);
    setError('');
    try {
      const endpoint =
        leaseConflict.mode === 'start'
          ? `/api/sessions/${encodeURIComponent(sessionId)}/start`
          : `/api/sessions/${encodeURIComponent(sessionId)}/lease`;
      const res = await api.post(endpoint, {
        clientFingerprint: getClientFingerprint(),
        forceTakeover: true,
      });

      if (res?.leaseToken) {
        setSessionLease(sessionId, res.leaseToken);
      }
      if (res?.serverClock?.remainingSec != null && Number.isFinite(Number(res.serverClock.remainingSec))) {
        setRemainingSec(Math.max(0, Math.floor(Number(res.serverClock.remainingSec))));
      }
      if (res?.exam) {
        setExam(res.exam);
        if (Array.isArray(res.exam.questions)) {
          setQuestions(res.exam.questions);
        }
      }

      const pending = leaseConflict.pendingOnboarding;
      if (pending) {
        if (pending.mediaStream) setMediaStream(pending.mediaStream);
        if (pending.demoHardwareMode !== undefined) setDemoHardwareMode(pending.demoHardwareMode);
        if (pending.accommodationKey) setAccommodationKey(pending.accommodationKey);
        if (pending.voiceprintEnrolled) {
          setAudioStats((prev) => ({ ...prev, voiceprintEnrolled: true }));
        }
        if (pending.gazeCalibrated) setGazeCalibrated(true);
      }

      if (res?.session) {
        setSession((prev) => ({
          ...(prev || {}),
          ...res.session,
          visualWatermark: prev?.visualWatermark || res.session.visualWatermark || null,
        }));
      }
      questionEnterTsRef.current = Date.now();
      setLeaseConflict(null);
    } catch (err) {
      setError(err?.message || 'Unable to recover active examination lease.');
    } finally {
      setRecoveringLease(false);
    }
  };

  // v3.0 Supervised Accommodation Break Start / End Handlers
  const handleStartBreak = async () => {
    if (!session?.id || breakBusy || session.status !== 'in_progress') return;
    setBreakBusy(true);
    setError('');
    try {
      const res = await api.post(`/api/sessions/${encodeURIComponent(session.id)}/break/start`, {
        reason: 'Approved ADA supervised accommodation break',
      });
      if (res?.serverClock?.remainingSec != null) {
        setRemainingSec(Math.max(0, Math.floor(Number(res.serverClock.remainingSec))));
      }
      if (res?.session) {
        setSession((prev) => ({ ...(prev || {}), ...res.session }));
      }
    } catch (err) {
      setError(err?.message || 'Unable to initiate supervised accommodation break.');
    } finally {
      setBreakBusy(false);
    }
  };

  const handleEndBreak = async () => {
    if (!session?.id || breakBusy || session.status !== 'on_break') return;
    setBreakBusy(true);
    setError('');
    try {
      let reverifyPhotoData = null;
      let livenessVerified = false;
      const activeVideoEl =
        (breakVideoRef.current && breakVideoRef.current.readyState >= 2 && breakVideoRef.current) ||
        (videoRef.current && videoRef.current.readyState >= 2 && videoRef.current) ||
        null;

      if (activeVideoEl && mediaStream) {
        if (visionEngineRef.current?.captureThumbnail) {
          reverifyPhotoData = visionEngineRef.current.captureThumbnail(activeVideoEl, 360, 0.78);
        } else {
          const c = document.createElement('canvas');
          c.width = 360;
          c.height = 225;
          c.getContext('2d').drawImage(activeVideoEl, 0, 0, c.width, c.height);
          reverifyPhotoData = c.toDataURL('image/jpeg', 0.78);
        }

        if (visionEngineRef.current?.verifyLivenessNow) {
          try {
            const liveCheck = await visionEngineRef.current.verifyLivenessNow(activeVideoEl);
            livenessVerified = Boolean(liveCheck?.liveness?.isReal ?? liveCheck?.ok);
          } catch {
            livenessVerified = true;
          }
        } else {
          livenessVerified = true;
        }
      }

      const res = await api.post(`/api/sessions/${encodeURIComponent(session.id)}/break/end`, {
        reverifyPhotoData,
        livenessVerified,
      });

      if (res?.serverClock?.remainingSec != null) {
        setRemainingSec(Math.max(0, Math.floor(Number(res.serverClock.remainingSec))));
      }
      if (res?.session) {
        setSession((prev) => ({ ...(prev || {}), ...res.session }));
      }
      questionEnterTsRef.current = Date.now();
    } catch (err) {
      setError(err?.message || 'Unable to resume from supervised break.');
    } finally {
      setBreakBusy(false);
    }
  };

  // v3.0 Post-Submission Due-Process Appeal Submission Handler
  const handleSubmitAppeal = async (e) => {
    e.preventDefault();
    if (!session?.id || appealSubmitting || !appealStatement.trim()) return;
    setAppealSubmitting(true);
    setAppealError('');
    try {
      const res = await api.post(`/api/sessions/${encodeURIComponent(session.id)}/appeal`, {
        statement: appealStatement.trim(),
        referencedEventIds: [],
      });
      const savedAppeal = res?.appeal || res?.session?.studentAppeal || null;
      setSubmittedAppeal(savedAppeal);
      if (res?.session) {
        setSession((prev) => ({ ...(prev || {}), ...res.session }));
      }
      setAppealStatement('');
    } catch (err) {
      setAppealError(err?.message || 'Unable to submit due-process statement. Please retry.');
    } finally {
      setAppealSubmitting(false);
    }
  };

  // Question Selection & Answer Saving (with Deterministic Per-Session Shuffled Option Mapping!)
  const currentQuestion = questions[currentIdx] || null;
  const currentDisplayOptions = getQuestionDisplayOptions(currentQuestion);

  const flushPendingSpreadsheetSync = useCallback(() => {
    if (spreadsheetSyncTimerRef.current) {
      clearTimeout(spreadsheetSyncTimerRef.current);
      spreadsheetSyncTimerRef.current = null;
    }
    const pending = pendingSpreadsheetPayloadRef.current;
    pendingSpreadsheetPayloadRef.current = null;
    if (pending && pending.sessionId) {
      offlineSyncQueue
        .sendOrEnqueueAnswer(pending.sessionId, pending.payload, api)
        .catch(() => {});
    }
  }, []);

  useEffect(() => {
    return () => {
      flushPendingSpreadsheetSync();
    };
  }, [flushPendingSpreadsheetSync]);

  const navigateQuestion = (nextIdx) => {
    if (nextIdx < 0 || nextIdx >= questions.length) return;
    flushPendingSpreadsheetSync();
    const nowTs = Date.now();
    questionEnterTsRef.current = nowTs;
    lastSavedDwellTsRef.current = nowTs;
    setCurrentIdx(nextIdx);
  };

  const handleSelectOption = async (canonicalIdx, displayIdx = canonicalIdx) => {
    if (!currentQuestion || session?.status !== 'in_progress' || leaseConflict) return;
    const qId = currentQuestion.id;
    const nowTs = Date.now();
    const dwellMs = Math.max(500, nowTs - questionEnterTsRef.current);

    // Store canonical option index locally & submit both canonical selectedOption and displayOption
    setAnswers((prev) => {
      const next = { ...prev, [qId]: canonicalIdx };
      answersRef.current = next;
      return next;
    });

    // v4.0 Record answer change & post-leave causality in DeterministicTelemetryCollector
    try {
      telemetryCollectorRef.current?.recordAnswerChange?.(qId, canonicalIdx, displayIdx, nowTs);
      refreshDeterministicHud();
    } catch {
      // non-fatal
    }

    // Wire post-fixation answer correlation into GazeDomOverlayDetector
    try {
      browserGuardRef.current?.recordAnswerSelection?.(nowTs);
    } catch {
      // non-fatal
    }

    // Evaluate behavioral answer latency
    try {
      const stemText = currentQuestion.stem || currentQuestion.prompt || '';
      const wordCount = stemText.trim().split(/\s+/).filter(Boolean).length || 35;
      const latEval = evaluateAnswerLatency?.(dwellMs, wordCount);
      const anomalyScore = typeof latEval === 'number' ? latEval : latEval?.anomalyScore ?? latEval?.score ?? 0;
      if (aggregatorRef.current && anomalyScore > 0) {
        const pushLat = aggregatorRef.current.pushAnswerLatency || aggregatorRef.current.recordAnswerLatency;
        pushLat?.call(aggregatorRef.current, anomalyScore);
      }
    } catch {
      // non-fatal
    }

    // ExamSoft-Parity Offline Resilience: sends immediately (with X-Veritas-Lease via apiClient) or persists FIFO locally
    try {
      await offlineSyncQueue.sendOrEnqueueAnswer(
        session.id,
        {
          questionId: qId,
          type: 'mcq',
          selectedOption: canonicalIdx,
          displayOption: displayIdx,
          dwellMs,
        },
        api
      );
    } catch {
      // retry silently on submit
    }
  };

  const handleSpreadsheetChange = useCallback(
    (question, { spreadsheetCells, computedValues }) => {
      if (!question || !session?.id || session?.status !== 'in_progress' || leaseConflict) return;
      const qId = question.id;
      const nowTs = Date.now();
      const dwellMs = Math.max(250, nowTs - (lastSavedDwellTsRef.current || questionEnterTsRef.current));

      const answerObj = {
        type: 'spreadsheet',
        spreadsheetCells: spreadsheetCells || {},
        cells: spreadsheetCells || {},
        computedValues: computedValues || {},
      };

      setAnswers((prev) => {
        const next = { ...prev, [qId]: answerObj };
        answersRef.current = next;
        return next;
      });

      try {
        browserGuardRef.current?.recordAnswerSelection?.(nowTs);
      } catch {
        // non-fatal
      }

      pendingSpreadsheetPayloadRef.current = {
        sessionId: session.id,
        payload: {
          questionId: qId,
          type: 'spreadsheet',
          spreadsheetCells: spreadsheetCells || {},
          computedValues: computedValues || {},
          dwellMs,
        },
      };

      if (spreadsheetSyncTimerRef.current) {
        clearTimeout(spreadsheetSyncTimerRef.current);
      }
      spreadsheetSyncTimerRef.current = setTimeout(() => {
        spreadsheetSyncTimerRef.current = null;
        const pending = pendingSpreadsheetPayloadRef.current;
        pendingSpreadsheetPayloadRef.current = null;
        if (pending && pending.sessionId) {
          lastSavedDwellTsRef.current = Date.now();
          offlineSyncQueue
            .sendOrEnqueueAnswer(pending.sessionId, pending.payload, api)
            .catch(() => {});
        }
      }, 320);
    },
    [session?.id, session?.status, leaseConflict]
  );

  const handleEssayChange = useCallback(
    async (question, { essayText, essayForensics }) => {
      if (!question || !session?.id || session?.status !== 'in_progress' || leaseConflict) return;
      const qId = question.id;
      const nowTs = Date.now();
      const dwellMs = Math.max(250, nowTs - (lastSavedDwellTsRef.current || questionEnterTsRef.current));
      lastSavedDwellTsRef.current = nowTs;

      const answerObj = {
        type: 'essay',
        essayText: essayText ?? '',
        text: essayText ?? '',
        wordCount: countTextWords(essayText ?? ''),
        essayForensics: essayForensics || null,
        forensics: essayForensics || null,
      };

      setAnswers((prev) => {
        const next = { ...prev, [qId]: answerObj };
        answersRef.current = next;
        return next;
      });

      try {
        browserGuardRef.current?.recordAnswerSelection?.(nowTs);
      } catch {
        // non-fatal
      }

      try {
        await offlineSyncQueue.sendOrEnqueueAnswer(
          session.id,
          {
            questionId: qId,
            type: 'essay',
            essayText: essayText ?? '',
            essayForensics: essayForensics || null,
            dwellMs,
          },
          api
        );
      } catch {
        // retry silently on submit
      }
    },
    [session?.id, session?.status, leaseConflict]
  );

  const toggleFlagQuestion = () => {
    if (!currentQuestion) return;
    setFlagged((prev) => ({ ...prev, [currentQuestion.id]: !prev[currentQuestion.id] }));
  };

  // v6.0 ExamSoft-Loved Answer Choice Strikethrough Toggle (never selects the choice)
  const toggleEliminateOption = (e, questionId, canonicalIdx) => {
    e.stopPropagation();
    e.preventDefault();
    if (!questionId) return;
    setEliminatedOptions((prev) => {
      const qMap = { ...(prev[questionId] || {}) };
      if (qMap[canonicalIdx]) {
        delete qMap[canonicalIdx];
      } else {
        qMap[canonicalIdx] = true;
      }
      return { ...prev, [questionId]: qMap };
    });
  };

  // v7.0 ExamSoft-Loved Question Vignette Highlighter (Preserves Watermarked String Verbatim)
  const handleHighlightSelection = () => {
    if (!currentQuestion?.id || typeof window === 'undefined') return;
    const rawStem = currentQuestion.stem || currentQuestion.prompt || currentQuestion.text || '';
    const sel = window.getSelection?.();
    const rawSelected = sel ? sel.toString() : '';
    const trimmedPhrase = rawSelected.replace(/^[ \t\r\n]+|[ \t\r\n]+$/g, '');
    const visibleLength = trimmedPhrase.replace(ZERO_WIDTH_REGEX, '').length;

    const showHint = (msg) => {
      setHighlightNotice(msg);
      if (highlightNoticeTimerRef.current) clearTimeout(highlightNoticeTimerRef.current);
      highlightNoticeTimerRef.current = setTimeout(() => setHighlightNotice(''), 3200);
    };

    if (visibleLength < 2) {
      showHint('Select a phrase inside the question vignette first, then click Highlight Selection.');
      return;
    }

    // Confirm selection intersects the stem container when anchor/focus nodes exist
    if (
      sel &&
      stemContainerRef.current &&
      sel.anchorNode &&
      !stemContainerRef.current.contains(sel.anchorNode) &&
      (!sel.focusNode || !stemContainerRef.current.contains(sel.focusNode))
    ) {
      showHint('Highlight applies only to text selected inside the case vignette.');
      return;
    }

    const visibleStem = rawStem.replace(ZERO_WIDTH_REGEX, '');
    const visiblePhrase = trimmedPhrase.replace(ZERO_WIDTH_REGEX, '');
    if (!rawStem.includes(trimmedPhrase) && !visibleStem.includes(visiblePhrase)) {
      showHint('Select a contiguous phrase inside the case vignette to highlight.');
      return;
    }

    setStemHighlights((prev) => {
      const existing = Array.isArray(prev[currentQuestion.id]) ? prev[currentQuestion.id] : [];
      if (existing.includes(trimmedPhrase)) return prev;
      return {
        ...prev,
        [currentQuestion.id]: [...existing, trimmedPhrase],
      };
    });
    setHighlightNotice('');
    try {
      sel?.removeAllRanges?.();
    } catch {
      // ignore selection clear errors
    }
  };

  const handleClearHighlights = () => {
    if (!currentQuestion?.id) return;
    setStemHighlights((prev) => {
      if (!prev[currentQuestion.id]?.length) return prev;
      const next = { ...prev };
      delete next[currentQuestion.id];
      return next;
    });
    setHighlightNotice('');
  };

  // v7.0 AES-256-GCM Encrypted Offline Exam Recovery Export (.veritas.json)
  const handleSaveEncryptedBackup = async () => {
    if (!session?.id || backupSaving) return;
    setBackupSaving(true);
    setBackupConfirmMsg('');
    try {
      const snap = telemetryCollectorRef.current?.getSnapshot?.() || null;
      const timings = { ...(session.questionTimings || {}) };
      if (snap?.questions && typeof snap.questions === 'object') {
        for (const [qId, qData] of Object.entries(snap.questions)) {
          const dwell = Number(qData?.totalDwellMs || 0);
          if (Number.isFinite(dwell) && dwell > 0) {
            timings[qId] = Math.round(dwell);
          }
        }
      }

      const bundle = await offlineSyncQueue.createEncryptedRecoveryBundle({
        sessionId: session.id,
        examId: exam?.id || session.examId || null,
        studentCode: studentUser?.studentIdCode || studentUser?.id || 'STUDENT',
        answers: answersRef.current,
        questionTimings: timings,
        behavioralSnapshot: snap,
      });

      downloadRecoveryBundleFile(bundle);
      setBackupConfirmMsg('AES-256-GCM Encrypted Recovery File Saved');
      if (backupTimerRef.current) clearTimeout(backupTimerRef.current);
      backupTimerRef.current = setTimeout(() => setBackupConfirmMsg(''), 7000);
    } catch (err) {
      setError(err?.message || 'Unable to generate encrypted recovery backup.');
    } finally {
      setBackupSaving(false);
    }
  };

  // v7.0 Load ExamSoft-Style MBA Competency Strengths & Opportunities Report after submission
  useEffect(() => {
    const isFinished = Boolean(
      session?.id &&
        (session.status === 'submitted' || session.status === 'terminated' || submissionResult)
    );
    if (!isFinished) {
      setStrengthsReport(null);
      return;
    }
    let active = true;
    setStrengthsLoading(true);
    api
      .get(`/api/sessions/${encodeURIComponent(session.id)}/strengths-report?role=student`)
      .then((report) => {
        if (active) setStrengthsReport(report);
      })
      .catch(() => {
        if (active) setStrengthsReport(null);
      })
      .finally(() => {
        if (active) setStrengthsLoading(false);
      });
    return () => {
      active = false;
    };
  }, [session?.id, session?.status, submissionResult]);

  useEffect(() => {
    return () => {
      if (backupTimerRef.current) clearTimeout(backupTimerRef.current);
      if (highlightNoticeTimerRef.current) clearTimeout(highlightNoticeTimerRef.current);
    };
  }, []);

  // ExamSoft-Parity Offline Failover Demo Trigger
  const handleSimulateOfflineDrop = async (durationMs = 6000) => {
    offlineSyncQueue.simulateOfflineDrop(durationMs);
    if (session?.id) {
      await offlineSyncQueue.sendOrEnqueueEvent(
        session.id,
        {
          source: 'browser',
          eventType: 'offline_buffer_verification',
          severity: 'info',
          confidence: 1.0,
          description: `ExamSoft-Parity Offline Queue verified: buffered locally during ${(durationMs / 1000).toFixed(0)}s simulated Wi-Fi drop and drained FIFO upon recovery.`,
          metadata: { simulated: true, durationMs },
        },
        api
      );
    }
  };

  // Red-Team Evaluation Trigger Handler (v2.0: 8 Multimodal Scenarios)
  const handleRedTeamTrigger = async (triggerType) => {
    const agg = aggregatorRef.current;
    if (!agg) return;

    const scenarioMap = {
      phone_detected: {
        scenario: 'phone_detected',
        source: 'primary_cam',
        eventType: 'phone_detected',
        severity: 'critical',
        confidence: 0.94,
        description: 'Red-Team Eval: Unauthorized cell phone detected in lower desk periphery (YOLOX-Nano ONNX conf 0.94, AutoOEP HOI active).',
      },
      face_spoof: {
        scenario: 'face_spoof',
        source: 'primary_cam',
        eventType: 'face_spoof_detected',
        severity: 'critical',
        confidence: 0.92,
        description: 'Red-Team Eval: MiniFASNetV2 passive liveness classifier detected printed photo / phone replay attack (spoof prob 0.92) + FaceX-Nano 256-D identity drift (0.84).',
      },
      second_speaker: {
        scenario: 'second_speaker',
        source: 'audio',
        eventType: 'audio_second_speaker_detected',
        severity: 'high',
        confidence: 0.91,
        description: 'Red-Team Eval: Sustained speech MFCC voiceprint diverged from enrolled candidate (drift 0.88 > 0.42) — second speaker coaching detected.',
      },
      invisible_overlay: {
        scenario: 'invisible_overlay',
        source: 'browser',
        eventType: 'overlay_gaze_fixation_anomaly',
        severity: 'high',
        confidence: 0.89,
        description: 'Red-Team Eval: Repeated off-DOM top-right corner gaze fixation while pointer stayed idle followed by rapid answer bursts (WDA_EXCLUDEFROMCAPTURE AI overlay pattern).',
      },
      audio_lipsync_mismatch: {
        scenario: 'external_voice',
        source: 'audio',
        eventType: 'audio_lipsync_mismatch',
        severity: 'high',
        confidence: 0.91,
        description: 'Red-Team Eval: Silero VAD v5 detected active external speech while candidate lips/MAR remained stationary (Audio-Lip-Sync mismatch).',
      },
      sustained_gaze_away: {
        scenario: 'gaze_notes',
        source: 'primary_cam',
        eventType: 'gaze_away',
        severity: 'medium',
        confidence: 0.86,
        description: 'Red-Team Eval: Sustained off-screen gaze and head pitch toward desk notes (5.2s continuous window).',
      },
      companion_tilted: {
        scenario: 'companion_tamper',
        source: 'companion_cam',
        eventType: 'companion_tilted',
        severity: 'high',
        confidence: 0.93,
        description: 'Red-Team Eval: Mobile peripheral smartphone tilted Δ42° and moved from calibrated orientation.',
      },
      tab_switch_copy: {
        scenario: 'tab_switch',
        source: 'browser',
        eventType: 'tab_switch',
        severity: 'high',
        confidence: 0.98,
        description: 'Red-Team Eval: Browser tab switch, fullscreen exit, and clipboard copy shortcut intercepted.',
      },
      behavioral_flip: {
        scenario: 'tab_switch',
        source: 'browser',
        eventType: 'behavioral_post_leave_answer_flip',
        severity: 'high',
        confidence: 0.95,
        description:
          'Red-Team Eval (v4.0): 6 right-edge cursor exits, sustained off-screen right gaze burst, 4.2s window blur, and causal post-blur answer flip within 1.2s of returning.',
      },
      banned_agent_process: {
        scenario: 'invisible_overlay',
        source: 'browser',
        eventType: 'attestation_violation_detected',
        severity: 'critical',
        confidence: 0.99,
        description:
          'Red-Team Eval (v4.0): Companion cryptographic attestation detected prohibited AI extension (ChatGPT Sidebar) and stealth OS overlay process (Cluely) across 2 active displays.',
      },
      arm_out_of_sight: {
        scenario: 'arm_out_of_sight',
        source: 'primary_cam',
        eventType: 'body_part_out_of_sight',
        severity: 'high',
        confidence: 0.93,
        description:
          'Left arm and hand are no longer visible — please keep both arms and wrists inside the camera view.',
      },
      os_llm_overlay: {
        scenario: 'os_llm_overlay',
        source: 'browser',
        eventType: 'os_llm_overlay_detected',
        severity: 'critical',
        confidence: 0.96,
        description:
          'Red-Team Eval (v7.0): Technique-based WDA_EXCLUDEFROMCAPTURE scanner caught a renamed stealth AI overlay + active loopback HTTP probe confirmed local Ollama LLM on :11434 (Rule R1_OS_OVERLAY_OR_LLM_PORT).',
      },
    };

    const cfg = scenarioMap[triggerType];
    if (!cfg) return;

    // v4.0 Deterministic Behavioral Forensics Red-Team Injections
    const collector = telemetryCollectorRef.current;
    if (triggerType === 'behavioral_flip' && collector) {
      const activeQ = questions[currentIdx];
      const qId = activeQ?.id || 'q-sim-1';
      collector.enterQuestion(qId, {
        wordCount: countQuestionWords(activeQ),
        difficulty: activeQ?.difficulty || 'hard',
        topic: activeQ?.topic || 'MBA Case',
      });

      let t = Math.max(Date.now(), (collector._lastAccountingTs || 0) + 120);
      // Seed initial answer prior to excursion if collector has none recorded yet (including post-reload)
      const existingAns = answers[qId];
      const firstChoice =
        typeof existingAns === 'number' && Number.isFinite(existingAns) ? existingAns : 0;
      const collectorQ = collector._questions?.get?.(qId);
      if (!collectorQ || collectorQ.currentAnswer === null || collectorQ.currentAnswer === undefined) {
        collector.recordAnswerChange(qId, firstChoice, firstChoice, t);
      }

      // Inject 6 right-edge cursor exits (strong second-monitor side bias)
      for (let i = 0; i < 6; i += 1) {
        t += 180;
        collector.recordPointerMove({ x: 1250, y: 360 + i * 18, timestamp: t, viewportWidth: 1280, viewportHeight: 800 });
        t += 60;
        collector.recordPointerLeave({ x: 1279, y: 360 + i * 18, timestamp: t, viewportWidth: 1280, viewportHeight: 800 });
        t += 950;
        collector.recordPointerEnter({ x: 1245, y: 365 + i * 18, timestamp: t });
      }

      // Inject sustained right-side off-screen gaze burst (6.4s)
      for (let g = 0; g < 4; g += 1) {
        t += 1600;
        collector.recordGazeFrame({
          gaze: { sx: 1.28, sy: 0.46, direction: 'right', lookingAway: true },
          headPose: { yaw: 34, pitch: -4, roll: 0 },
          lookingAway: true,
          timestamp: t,
          dtMs: 1600,
        });
      }

      // Inject qualifying window blur (4.2s) followed by immediate post-blur answer flip (1.1s after focus return)
      t += 200;
      collector.recordWindowBlur(t);
      t += 4200;
      collector.recordWindowFocus(t);
      t += 1100;
      const flippedChoice = (firstChoice + 1) % 4;
      collector.recordAnswerChange(qId, flippedChoice, flippedChoice, t);

      // Second quick blur (2.8s) + causal flip so multi-flip critical rule fires deterministically
      t += 300;
      collector.recordWindowBlur(t);
      t += 2800;
      collector.recordWindowFocus(t);
      t += 900;
      const secondFlip = (flippedChoice + 1) % 4;
      collector.recordAnswerChange(qId, secondFlip, secondFlip, t);

      // Return gaze to screen so off-screen streak closes cleanly
      t += 200;
      collector.recordGazeFrame({
        gaze: { sx: 0.52, sy: 0.45, lookingAway: false },
        headPose: { yaw: 0, pitch: 0, roll: 0 },
        lookingAway: false,
        timestamp: t,
        dtMs: 250,
      });

      const snap = refreshDeterministicHud();
      await syncTelemetrySummary(snap);
    }

    if (triggerType === 'banned_agent_process' && collector) {
      collector.injectSimulatedAgentTelemetry({
        extensionConnected: true,
        extensionVersion: '4.0.0',
        desktopAgentConnected: true,
        desktopAgentVersion: '7.0.0',
        openTabCount: 3,
        openWindowCount: 2,
        displayCount: 2,
        bannedExtensions: ['ChatGPT Sidebar'],
        suspiciousProcesses: ['Cluely'],
        attestationSignature: `sim-redteam-${Date.now()}`,
      });
      const snap = refreshDeterministicHud();
      await syncTelemetrySummary(snap);
    }

    if (triggerType === 'os_llm_overlay' && collector) {
      collector.injectSimulatedAgentTelemetry({
        extensionConnected: true,
        extensionVersion: '4.0.0',
        desktopAgentConnected: true,
        desktopAgentVersion: '7.0.0',
        openTabCount: 1,
        openWindowCount: 2,
        displayCount: 1,
        bannedExtensions: [],
        suspiciousProcesses: ['RuntimeBroker (WDA_EXCLUDEFROMCAPTURE Overlay)', 'Ollama (:11434)'],
        attestationSignature: `sim-v7-os-llm-${Date.now()}`,
      });
      const snap = refreshDeterministicHud();
      await syncTelemetrySummary(snap);
    }

    if (agg.injectDemoScenario) {
      agg.injectDemoScenario(cfg.scenario);
    }

    let simulatedVision = visionStatsRef.current;
    let simulatedAudio = audioStatsRef.current;

    if (triggerType === 'arm_out_of_sight') {
      const simPose = {
        detected: true,
        landmarks: null,
        visibilityMap: {
          head_face: { visible: true, visibility: 0.96, inFrame: true, missingMs: 0, tier: 'ok' },
          left_shoulder: { visible: true, visibility: 0.91, inFrame: true, missingMs: 0, tier: 'ok' },
          right_shoulder: { visible: true, visibility: 0.93, inFrame: true, missingMs: 0, tier: 'ok' },
          left_arm_elbow: { visible: false, visibility: 0.14, inFrame: false, missingMs: 6800, tier: 'warning' },
          left_hand_wrist: { visible: false, visibility: 0.08, inFrame: false, missingMs: 6800, tier: 'warning' },
          right_arm_elbow: { visible: true, visibility: 0.89, inFrame: true, missingMs: 0, tier: 'ok' },
          right_hand_wrist: { visible: true, visibility: 0.87, inFrame: true, missingMs: 0, tier: 'ok' },
        },
        missingParts: ['left_arm_elbow', 'left_hand_wrist'],
        activeWarnings: [
          {
            code: 'left_arm_hand_missing',
            part: 'left_arm_hand',
            tier: 'warning',
            message:
              'Left arm and hand are no longer visible — please keep both arms and wrists inside the camera view.',
            missingMs: 6800,
          },
        ],
        postureAnomaly: false,
        bodyVisibilityScore: 0.74,
        shoulderTiltDeg: 5.4,
      };
      simPoseOverrideUntilRef.current = Date.now() + 14000;
      setBodyVisibility(simPose);
      setPoseWarnings(simPose.activeWarnings);
      if (aiCapabilitiesRef.current?.proactiveSpokenCoaching && voiceEngineRef.current) {
        const warnMsg = simPose.activeWarnings[0]?.message;
        if (warnMsg) {
          voiceEngineRef.current
            .speakCoaching(warnMsg, { category: 'pose_warning', cooldownMs: 25000 })
            .then((spokenRes) => {
              if (spokenRes?.spoken && session?.id) {
                api
                  .logSpokenCoaching(session.id, {
                    message: warnMsg,
                    category: 'pose_warning',
                    voiceEngine: spokenRes.engineUsed || 'kokoro_onnx',
                    voiceId: voiceEngineRef.current?.voiceId || 'af_heart',
                    triggerReason: 'pose_warning',
                  })
                  .catch(() => {});
              }
            })
            .catch(() => {});
        }
      }
      simulatedVision = {
        ...(visionStatsRef.current || {
          faceCount: 1,
          headPose: { yaw: 4, pitch: -8, roll: 1 },
          gaze: { x: 0.1, y: 0.15, direction: 'down', lookingAway: false },
          hands: { count: 1 },
          objects: [],
        }),
        pose: simPose,
      };
      setVisionStats(simulatedVision);
    }

    if (triggerType === 'companion_tilted') {
      setCompanionTilt(42);
    }
    if (triggerType === 'audio_lipsync_mismatch') {
      simulatedAudio = {
        ...audioStatsRef.current,
        level: 62,
        speechActive: true,
        lipsyncMismatch: true,
        sileroProb: 0.92,
      };
      setAudioStats(simulatedAudio);
    }
    if (triggerType === 'second_speaker') {
      simulatedAudio = {
        ...audioStatsRef.current,
        level: 68,
        speechActive: true,
        sileroProb: 0.91,
        speakerVoiceprintDrift: 0.88,
        secondSpeakerDetected: true,
        voiceprintEnrolled: true,
      };
      setAudioStats(simulatedAudio);
    }
    if (triggerType === 'face_spoof') {
      simulatedVision = {
        ...(visionStatsRef.current || {}),
        liveness: { isReal: false, liveConfidence: 0.08, spoofProbability: 0.92, engine: 'minifasnet-v2-onnx' },
        biometric: { similarity: 0.16, identityDrift: 0.84, matched: false, enrolled: true, engine: 'facex-nano-onnx' },
      };
      setVisionStats(simulatedVision);
    }

    const decision = await runOnnxEvaluation();
    emitTcnAttentionUpdate(decision, simulatedVision, simulatedAudio);

    const snapLabel =
      triggerType === 'arm_out_of_sight'
        ? 'LEFT ARM & HAND OUT OF SIGHT (6.8s)'
        : `${String(cfg.eventType || triggerType).replace(/_/g, ' ').toUpperCase()}`;
    const snap = captureForensicSnapshot(snapLabel, simulatedVision);

    const hasActiveRecorder = Boolean(videoRecorderRef.current?.getStatus?.().recording);
    const createdEventId = await recordAndEmitEvent({
      source: cfg.source,
      eventType: cfg.eventType,
      severity: cfg.severity,
      confidence: cfg.confidence,
      description: cfg.description,
      metadata: {
        simulated: true,
        triggerType,
        ...(triggerType === 'arm_out_of_sight'
          ? {
              code: 'left_arm_hand_missing',
              part: 'left_arm_hand',
              tier: 'warning',
              missingParts: ['left_arm_elbow', 'left_hand_wrist'],
              missingMs: 6800,
              bodyVisibilityScore: 0.74,
            }
          : {}),
        cheatBenchState: decision?.cheatBenchState,
        peakSecondOffset: decision?.peakSecondOffset,
        modelArch: decision?.modelArch,
        symbolicRules: decision?.symbolicRules || [],
        gdprArt22Trace: decision?.gdprArt22Trace || null,
        neuroSymbolicFusion: decision?.neuroSymbolicFusion || null,
      },
      snapshotData: snap,
      decision,
      visionOverride: simulatedVision,
    });

    // If running arm_out_of_sight without a live MediaRecorder camera stream, upload a real demo incident WebM clip
    if (triggerType === 'arm_out_of_sight' && !hasActiveRecorder && session?.id) {
      try {
        const { dataBase64, mimeType } = await createDemoIncidentWebmBase64('ARM OUT OF SIGHT');
        await api.post(`/api/sessions/${encodeURIComponent(session.id)}/media/chunks`, {
          clipType: 'incident_clip',
          source: 'primary_cam',
          mimeType,
          dataBase64,
          durationSec: 5,
          startOffsetSec: computeSessionOffsetSec(),
          eventId: createdEventId,
          reason:
            'Red-Team Eval: Left arm and hand moved out of camera view (6.8s) — annotated evidence snapshot & incident clip uploaded.',
        });
        setRecorderStatus((prev) => ({
          ...prev,
          uploadedClipsCount: Number(prev.uploadedClipsCount || 0) + 1,
          uploadedIncidentClipsCount: Number(prev.uploadedIncidentClipsCount || 0) + 1,
        }));
      } catch {
        // non-fatal
      }
    }

    socketRef.current?.send('primary_frame', {
      thumbnailDataUrl: snap,
      trustScore: decision?.trustScore ?? 45,
      riskLevel: decision?.riskLevel ?? 'HIGH',
      riskBreakdown: decision?.probabilities || {},
      dominantRisk: decision?.dominantRisk || cfg.eventType,
      cheatBenchState: decision?.cheatBenchState || 'confirmed',
      latencyMs: decision?.latencyMs ?? 1.2,
    });
  };

  const handleUploadYoloModel = async (file) => {
    const loader = visionEngineRef.current?.loadCustomYoloModel || visionEngineRef.current?.loadCustomYoloOnnx;
    if (!loader) {
      setYoloStatus(`Registered ${file.name}`);
      return;
    }
    const res = await loader.call(visionEngineRef.current, file);
    setYoloStatus(res?.ready || res?.loaded ? `YOLOv8 ONNX Active: ${file.name}` : `Loaded: ${file.name}`);
  };

  // Send Live Chat Message as Student
  const handleSendStudentChat = (message) => {
    const msgObj = {
      id: `local-${Date.now()}`,
      senderRole: 'student',
      senderName: studentUser?.name || 'MBA Candidate',
      message,
      createdAt: new Date().toISOString(),
    };
    setChatMessages((prev) => [...prev, msgObj]);
    socketRef.current?.send('proctor_chat', msgObj);
  };

  // Submit Examination
  const handleSubmitExam = async () => {
    if (submitting || !session?.id) return;
    setSubmitting(true);
    setSubmitConfirmOpen(false);
    try {
      // v4.0 Finalize and sync deterministic behavioral telemetry immediately prior to grading/adjudication
      if (calcOpenRef.current && calcOpenedAtRef.current) {
        const calcDelta = Math.max(0, Date.now() - calcOpenedAtRef.current);
        if (calcDelta > 0) {
          telemetryCollectorRef.current?.recordCalculatorUsage?.(calcDelta);
        }
        calcOpenedAtRef.current = null;
      }
      const finalTelemetrySnap = telemetryCollectorRef.current?.getSnapshot?.() || null;
      telemetryCollectorRef.current?.stop?.();
      if (finalTelemetrySnap) {
        await syncTelemetrySummary(finalTelemetrySnap).catch(() => {});
      }

      // v6.0 Flush & stop ExamVideoRecorder cleanly BEFORE releasing camera/mic tracks
      if (videoRecorderRef.current?.flushAndStop) {
        const rec = videoRecorderRef.current;
        videoRecorderRef.current = null;
        await rec.flushAndStop().catch(() => {});
      }

      // Flush any debounced spreadsheet edits & drain locally buffered offline answers/events prior to final grading
      flushPendingSpreadsheetSync();
      await offlineSyncQueue.flush(api).catch(() => {});
      const res = await api.post(`/api/sessions/${encodeURIComponent(session.id)}/submit`, {
        answers: answersRef.current,
        trustScore: onnxResult?.trustScore,
        riskLevel: onnxResult?.riskLevel,
        riskBreakdown: onnxResult?.probabilities,
      });

      // Stop any active AI Voice Proctor speech / realtime session cleanly on submit
      voiceEngineRef.current?.cancelSpeech?.();
      voiceEngineRef.current?.stopListening?.();
      voiceEngineRef.current?.stopRealtimeSession?.().catch(() => {});

      // Exit fullscreen cleanly if active & release single-session lease
      clearSessionLease(session.id);
      if (document.fullscreenElement && document.exitFullscreen) {
        document.exitFullscreen().catch(() => {});
      }
      if (mediaStream) {
        intentionalStreamStopRef.current = true;
        mediaStream.getTracks().forEach((t) => t.stop());
        setMediaStream(null);
      }

      const updatedSess = res?.session || res;
      const grading = res?.grading || {};
      setSession((prev) => ({ ...(prev || {}), ...(updatedSess || {}), status: 'submitted' }));
      setSubmissionResult({
        scorePercent: grading.scorePercent ?? res?.scorePercent ?? updatedSess?.scorePercent ?? updatedSess?.score_percent ?? 0,
        correctCount: grading.correctCount ?? res?.correctCount ?? res?.correct ?? null,
        totalQuestions: grading.totalQuestions ?? res?.totalQuestions ?? questions.length,
        autoGradedPoints: grading.autoGradedPoints ?? grading.earnedAutoPoints ?? null,
        maxAutoPoints: grading.maxAutoPoints ?? null,
        pendingRubricCount:
          grading.pendingRubricCount ??
          grading.pendingManualCount ??
          (Array.isArray(grading.questionBreakdown)
            ? grading.questionBreakdown.filter(
                (b) =>
                  b.pendingManualReview ||
                  b.pendingRubric ||
                  b.status === 'pending_rubric' ||
                  (b.type === 'essay' && b.earnedPoints == null && b.awardedPoints == null)
              ).length
            : 0),
        pendingManualPoints: grading.pendingManualPoints ?? null,
        trustScore: res?.trustScore ?? updatedSess?.trustScore ?? updatedSess?.trust_score ?? onnxResult?.trustScore ?? 95,
        riskLevel: res?.riskLevel ?? updatedSess?.riskLevel ?? updatedSess?.risk_level ?? onnxResult?.riskLevel ?? 'LOW',
        adjudication: res?.adjudication || res?.llmAdjudication || updatedSess?.llmAdjudication || updatedSess?.llm_adjudication || null,
        breakdown: grading.questionBreakdown || res?.breakdown || res?.questionResults || null,
        status: 'submitted',
      });
    } catch (err) {
      setError(err?.message || 'Submission failed. Please try again.');
    } finally {
      setSubmitting(false);
    }
  };

  submitExamRef.current = handleSubmitExam;

  if (loading) {
    return (
      <div className="surface-panel" style={{ textAlign: 'center', padding: '56px' }}>
        <h2>Preparing Proctored Examination Environment...</h2>
        <p className="text-sm text-muted" style={{ marginTop: '8px' }}>
          Loading Southern College MBA assessment, cryptographic watermarks, and local ONNX runtime.
        </p>
      </div>
    );
  }

  if (error && !session) {
    return (
      <div className="surface-panel stack-md" style={{ maxWidth: '640px', margin: '0 auto' }}>
        <div className="callout callout--danger">
          <AlertTriangle size={18} />
          <span>{error}</span>
        </div>
        <button type="button" className="btn btn--primary" onClick={() => navigate('/')}>
          Return to Assessment Portal
        </button>
      </div>
    );
  }

  // Shared Institutional Single-Active-Session Lease Conflict Modal
  const renderLeaseConflictModal = () =>
    leaseConflict ? (
      <div className="modal-overlay" role="dialog" aria-modal="true" aria-labelledby="lease-conflict-title">
        <div className="modal-card lease-conflict-card stack-md">
          <div className="row" style={{ gap: '10px' }}>
            <KeyRound size={22} color="var(--status-high)" style={{ flexShrink: 0 }} />
            <div>
              <div className="page-eyebrow" style={{ marginBottom: '2px' }}>
                Single-Active-Session Concurrency Lock
              </div>
              <h2 id="lease-conflict-title" style={{ fontSize: '1.25rem' }}>
                Active Session Lease Conflict
              </h2>
            </div>
          </div>

          <p className="text-sm text-muted" style={{ lineHeight: 1.6 }}>
            {leaseConflict.message ||
              'Another browser tab or workstation currently holds the active lease for this Southern College MBA examination session.'}
          </p>

          <div className="callout callout--warn text-xs">
            <ShieldAlert size={16} style={{ flexShrink: 0, marginTop: '1px' }} />
            <div>
              <strong>Anti-Impersonation &amp; Crash Recovery Policy:</strong> Only one browser may submit examination answers at a time. If your previous browser crashed or froze, you may safely recover the session on this device — the transfer is permanently recorded in your cryptographic audit chain and prior tabs are immediately revoked.
            </div>
          </div>

          {error && (
            <div className="callout callout--danger text-xs" role="alert">
              <AlertTriangle size={15} style={{ flexShrink: 0 }} />
              <span>{error}</span>
            </div>
          )}

          <div className="row-between" style={{ gap: '10px', marginTop: '4px' }}>
            <button
              type="button"
              className="btn btn--secondary"
              onClick={() => navigate('/')}
              disabled={recoveringLease}
            >
              Return to Portal
            </button>
            <button
              type="button"
              className="btn btn--gold"
              onClick={handleForceTakeoverLease}
              disabled={recoveringLease}
            >
              <RefreshCw size={14} />
              {recoveringLease
                ? 'Recovering Session Lease...'
                : 'Recover Session on This Device (Logs Audit Event)'}
            </button>
          </div>
        </div>
      </div>
    ) : null;

  // STAGE 1: 6-Step Onboarding Wizard
  if (session?.status === 'onboarding') {
    return (
      <>
        <OnboardingWizard
          session={session}
          exam={exam}
          user={studentUser}
          visionEngine={visionEngineRef.current}
          audioEngine={audioEngineRef.current}
          onnxStatus={onnxStatus}
          browserGuard={browserGuardRef.current}
          companionConnected={companionConnected}
          companionThumbnail={companionThumbnail}
          onLeaseConflict={(conflict) => setLeaseConflict(conflict)}
          onCompleteOnboarding={({
            mediaStream: stream,
            demoHardwareMode: demo,
            accommodationKey: accKey,
            startedSession,
            startedExam,
            serverClock,
            leaseToken,
            voiceprintEnrolled,
            gazeCalibrated: calDone,
          }) => {
            if (leaseToken) {
              setSessionLease(sessionId, leaseToken);
            }
            setMediaStream(stream);
            setDemoHardwareMode(demo);
            setAccommodationKey(accKey);
            if (voiceprintEnrolled) {
              setAudioStats((prev) => ({ ...prev, voiceprintEnrolled: true }));
            }
            if (calDone) {
              setGazeCalibrated(true);
            }
            if (startedExam) {
              setExam(startedExam);
              if (Array.isArray(startedExam.questions)) {
                setQuestions(startedExam.questions);
              }
            }
            if (serverClock?.remainingSec != null && Number.isFinite(Number(serverClock.remainingSec))) {
              setRemainingSec(Math.max(0, Math.floor(Number(serverClock.remainingSec))));
            } else {
              const baseMins = exam?.durationMinutes ?? exam?.duration_minutes ?? 60;
              const mult = ACCOMMODATION_PRESETS[accKey]?.extraTimeMultiplier || 1.0;
              setRemainingSec(Math.round(baseMins * 60 * mult));
            }
            questionEnterTsRef.current = Date.now();
            setSession((prev) => ({
              ...(prev || {}),
              ...(startedSession || {}),
              visualWatermark: prev?.visualWatermark || startedSession?.visualWatermark || null,
              status: 'in_progress',
            }));
          }}
        />
        {renderLeaseConflictModal()}
      </>
    );
  }

  // STAGE 3: Post-Submission Official Receipt & Tier 3 Adjudication Summary
  if (session?.status === 'submitted' || session?.status === 'terminated' || submissionResult) {
    const res = submissionResult || {};
    const adj = res.adjudication || session?.llmAdjudication || session?.llm_adjudication;
    const score = Math.round(res.scorePercent ?? session?.scorePercent ?? session?.score_percent ?? 0);
    const trust = Math.round(res.trustScore ?? session?.trustScore ?? session?.trust_score ?? 98);
    const risk = res.riskLevel ?? session?.riskLevel ?? session?.risk_level ?? 'LOW';
    const letterGrade = score >= 93 ? 'A' : score >= 90 ? 'A-' : score >= 87 ? 'B+' : score >= 83 ? 'B' : score >= 80 ? 'B-' : score >= 70 ? 'C' : 'Review';
    const essayQuestions = questions.filter((q) => q.type === 'essay');
    const savedRubricGrades = session?.rubricGrades || {};
    const inferredPendingRubricCount =
      res.pendingRubricCount != null
        ? Number(res.pendingRubricCount)
        : essayQuestions.filter((q) => !savedRubricGrades[q.id]).length;
    const hasPendingRubric = inferredPendingRubricCount > 0;
    const hasMixedTypes = questions.some((q) => q.type === 'spreadsheet' || q.type === 'essay');

    return (
      <div className="wizard-container stack-lg">
        <div className="surface-panel surface-panel--accent-top stack-md">
          <div className="row-between">
            <div>
              <div className="page-eyebrow">Official Examination Receipt · Southern College MBA</div>
              <h1>{exam?.code} — {exam?.title}</h1>
              <p className="text-sm text-muted" style={{ marginTop: '4px' }}>
                Candidate: <strong>{studentUser?.name}</strong> · Session <span className="mono">{String(session?.id || '').slice(0, 8).toUpperCase()}</span>
              </p>
            </div>
            <div className="row-wrap" style={{ gap: '8px' }}>
              {hasPendingRubric && (
                <span className="badge badge--gold mono">
                  FACULTY RUBRIC PENDING ({inferredPendingRubricCount})
                </span>
              )}
              <span className={`badge ${session?.status === 'terminated' ? 'badge--high' : 'badge--clear'}`}>
                <CheckCircle2 size={14} /> {(session?.status || 'submitted').toUpperCase()}
              </span>
            </div>
          </div>

          <div className="grid-3">
            <div className="surface-panel--linen">
              <div className="kpi-label">
                {hasPendingRubric ? 'Provisional Auto-Graded Score' : 'MBA Assessment Score'}
              </div>
              <div className="kpi-value">{score}%</div>
              <div className="kpi-sub">
                {hasPendingRubric ? (
                  <>
                    Auto-graded portion · <strong>{inferredPendingRubricCount} essay{inferredPendingRubricCount === 1 ? '' : 's'} pending faculty rubric</strong>
                    {res.autoGradedPoints != null && res.maxAutoPoints != null
                      ? ` (${res.autoGradedPoints}/${res.maxAutoPoints} auto pts)`
                      : ''}
                  </>
                ) : (
                  <>
                    Provisional Grade: <strong>{letterGrade}</strong>
                    {res.correctCount != null ? ` (${res.correctCount}/${res.totalQuestions} correct)` : ''}
                  </>
                )}
              </div>
            </div>

            <div className="surface-panel--linen">
              <div className="kpi-label">Composite Integrity Trust</div>
              <div className="kpi-value">{trust}/100</div>
              <div className="kpi-sub">
                Risk Tier: <strong>{risk}</strong>
              </div>
            </div>

            <div className="surface-panel--linen">
              <div className="kpi-label">Tier 3 AI Adjudication</div>
              <div className="kpi-value" style={{ fontSize: '1.15rem', marginTop: '10px' }}>
                {adj?.verdict || 'CLEAR'}
              </div>
              <div className="kpi-sub">
                {adj?.falsePositivesFiltered
                  ? `${adj.falsePositivesFiltered} false positive(s) auto-filtered`
                  : 'Automated contextual review complete'}
              </div>
            </div>
          </div>

          {adj && (
            <div className="callout callout--navy" style={{ flexDirection: 'column', gap: '8px' }}>
              <div className="row" style={{ gap: '8px' }}>
                <ShieldCheck size={18} />
                <strong>Tier 3 Contextual Adjudication Summary ({adj.mode || 'Expert Engine'})</strong>
              </div>
              <p className="text-sm">{adj.executiveSummary}</p>
              {adj.accommodationNotes && (
                <p className="text-xs text-muted">
                  <strong>Accommodation Context:</strong> {adj.accommodationNotes}
                </p>
              )}
              {adj.facultyRecommendation && (
                <p className="text-xs" style={{ fontWeight: 600 }}>
                  Faculty Recommendation: {adj.facultyRecommendation}
                </p>
              )}
            </div>
          )}

          {/* v7.0 ExamSoft-Style MBA Competency Strengths & Growth Opportunities Report */}
          <section
            className="strengths-report-card stack-md"
            aria-label="MBA Competency Strengths and Growth Opportunities"
          >
            <div className="row-between">
              <div>
                <div className="page-eyebrow">
                  ExamSoft-Style Competency Analytics · Answer Keys Redacted
                </div>
                <h3 style={{ fontSize: '1.15rem' }}>
                  MBA Competency Strengths &amp; Growth Opportunities
                </h3>
                <p className="text-xs text-muted" style={{ marginTop: '2px' }}>
                  Per-topic performance benchmarked against the Southern College MBA cohort mean (Strength ≥80% · Proficient 65–79% · Opportunity &lt;65%).
                </p>
              </div>
              {strengthsReport && (
                <div className="row-wrap" style={{ gap: '6px' }}>
                  {strengthsReport.cohortOverallMeanPercent != null && (
                    <span className="badge badge--navy mono">
                      Cohort Mean: {strengthsReport.cohortOverallMeanPercent}%
                    </span>
                  )}
                  {strengthsReport.overallDeltaVsCohort != null && (
                    <span
                      className={`badge mono ${
                        strengthsReport.overallDeltaVsCohort >= 0 ? 'badge--clear' : 'badge--elevated'
                      }`}
                    >
                      <TrendingUp size={12} />{' '}
                      {strengthsReport.overallDeltaVsCohort >= 0 ? '+' : ''}
                      {strengthsReport.overallDeltaVsCohort} pts vs. Cohort
                    </span>
                  )}
                </div>
              )}
            </div>

            {strengthsLoading ? (
              <div className="text-xs text-muted">
                Computing per-competency MBA mastery against Southern College cohort benchmarks...
              </div>
            ) : !strengthsReport ? (
              <div className="text-xs text-muted">
                Competency strengths &amp; growth opportunities breakdown is unavailable for this session.
              </div>
            ) : (
              <>
                <div className="strengths-summary-strip">
                  <div className="strengths-summary-pill strengths-summary-pill--strength">
                    <span className="telemetry-stat-label">Strengths (≥80%)</span>
                    <strong className="mono">{strengthsReport.strengths?.length ?? 0}</strong>
                  </div>
                  <div className="strengths-summary-pill strengths-summary-pill--proficient">
                    <span className="telemetry-stat-label">Proficient (65–79%)</span>
                    <strong className="mono">{strengthsReport.proficient?.length ?? 0}</strong>
                  </div>
                  <div className="strengths-summary-pill strengths-summary-pill--opportunity">
                    <span className="telemetry-stat-label">Opportunities (&lt;65%)</span>
                    <strong className="mono">{strengthsReport.opportunities?.length ?? 0}</strong>
                  </div>
                </div>

                {Array.isArray(strengthsReport.competencyBreakdown) &&
                  strengthsReport.competencyBreakdown.length > 0 && (
                    <div className="competency-list">
                      {strengthsReport.competencyBreakdown.map((comp) => {
                        const cls = comp.classification || 'pending_review';
                        const badgeClass =
                          cls === 'strength'
                            ? 'badge badge--clear'
                            : cls === 'proficient'
                            ? 'badge badge--gold'
                            : cls === 'opportunity'
                            ? 'badge badge--high'
                            : 'badge';
                        const badgeLabel =
                          cls === 'strength'
                            ? 'Strength'
                            : cls === 'proficient'
                            ? 'Proficient'
                            : cls === 'opportunity'
                            ? 'Opportunity'
                            : 'Pending Rubric';
                        const barColor =
                          cls === 'strength'
                            ? 'var(--status-clear)'
                            : cls === 'proficient'
                            ? 'var(--accent-gold)'
                            : cls === 'opportunity'
                            ? 'var(--status-high)'
                            : 'var(--ink-subtle)';
                        const studentPct = comp.studentScorePercent;
                        const cohortPct = comp.cohortMeanPercent;
                        return (
                          <div key={comp.topic} className="competency-row">
                            <div className="row-between" style={{ gap: '8px' }}>
                              <div className="row-wrap" style={{ gap: '6px' }}>
                                <strong className="text-sm" style={{ color: 'var(--ink-primary)' }}>
                                  {comp.topic}
                                </strong>
                                {comp.domain && (
                                  <span className="v3-pill mono">{comp.domain}</span>
                                )}
                              </div>
                              <div className="row-wrap" style={{ gap: '6px' }}>
                                <span className={`${badgeClass} mono`}>{badgeLabel}</span>
                              </div>
                            </div>

                            <div className="competency-bar-wrap">
                              <div className="competency-bar-track">
                                {studentPct != null && (
                                  <div
                                    className="competency-bar-fill"
                                    style={{
                                      width: `${Math.max(2, Math.min(100, studentPct))}%`,
                                      background: barColor,
                                    }}
                                  />
                                )}
                                {cohortPct != null && (
                                  <span
                                    className="competency-cohort-marker"
                                    style={{ left: `${Math.max(1, Math.min(99, cohortPct))}%` }}
                                    title={`Southern College Cohort Mean: ${cohortPct}%`}
                                  />
                                )}
                              </div>
                              <div className="row-between text-xs mono text-muted">
                                <span>
                                  Your Score:{' '}
                                  <strong style={{ color: 'var(--ink-primary)' }}>
                                    {studentPct != null ? `${studentPct}%` : 'Pending Rubric'}
                                  </strong>
                                  {' · '}
                                  {comp.questionCount} item{comp.questionCount === 1 ? '' : 's'}
                                </span>
                                <span>
                                  Cohort Mean:{' '}
                                  <strong>{cohortPct != null ? `${cohortPct}%` : '—'}</strong>
                                  {comp.deltaVsCohort != null && (
                                    <span
                                      style={{
                                        marginLeft: '6px',
                                        fontWeight: 600,
                                        color:
                                          comp.deltaVsCohort >= 0
                                            ? 'var(--status-clear)'
                                            : 'var(--status-high)',
                                      }}
                                    >
                                      ({comp.deltaVsCohort >= 0 ? '+' : ''}
                                      {comp.deltaVsCohort} pts)
                                    </span>
                                  )}
                                </span>
                              </div>
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  )}

                {Array.isArray(strengthsReport.studyRecommendations) &&
                  strengthsReport.studyRecommendations.length > 0 && (
                    <div className="stack-sm">
                      <div className="row" style={{ gap: '6px' }}>
                        <Lightbulb size={15} color="var(--accent-gold)" />
                        <strong className="text-xs" style={{ color: 'var(--ink-primary)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                          Tailored MBA Study Recommendations
                        </strong>
                      </div>
                      <div className="study-rec-list">
                        {strengthsReport.studyRecommendations.map((rec, rIdx) => (
                          <div
                            key={`${rec.topic}-${rIdx}`}
                            className={`study-rec-item study-rec-item--${rec.priority || 'medium'}`}
                          >
                            <div className="row-between" style={{ gap: '8px', marginBottom: '4px' }}>
                              <div className="row-wrap" style={{ gap: '6px' }}>
                                <Target size={13} color="var(--accent-navy)" />
                                <strong className="text-xs" style={{ color: 'var(--ink-primary)' }}>
                                  {rec.topic}
                                </strong>
                                {rec.domain && <span className="text-xs text-muted">({rec.domain})</span>}
                              </div>
                              <span
                                className={`badge mono ${
                                  rec.priority === 'high'
                                    ? 'badge--high'
                                    : rec.priority === 'low'
                                    ? 'badge--clear'
                                    : 'badge--gold'
                                }`}
                                style={{ fontSize: '0.62rem', padding: '1px 6px' }}
                              >
                                {rec.priority === 'high'
                                  ? 'HIGH PRIORITY'
                                  : rec.priority === 'low'
                                  ? 'STRENGTH'
                                  : 'TARGETED REVIEW'}
                              </span>
                            </div>
                            <p className="text-xs" style={{ color: 'var(--ink-body)', lineHeight: 1.5 }}>
                              {rec.recommendation}
                            </p>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
              </>
            )}
          </section>

          {Array.isArray(res.breakdown) && res.breakdown.length > 0 && (
            <div className="stack-sm">
              <div className="row-between">
                <h3>Question-by-Question Summary</h3>
                {hasMixedTypes && (
                  <span className="text-xs text-muted">
                    Auto-graded MCQ &amp; Financial Model items + Faculty Rubric essays
                  </span>
                )}
              </div>
              <div className="data-table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>#</th>
                      <th>Topic &amp; Format</th>
                      <th>Your Submission</th>
                      <th>Grading Status</th>
                    </tr>
                  </thead>
                  <tbody>
                    {res.breakdown.map((item, i) => {
                      const matchedQ = questions.find((q) => q.id === item.questionId);
                      const qType = String(item.type || matchedQ?.type || 'mcq').toLowerCase();
                      const rubricGrade = savedRubricGrades[item.questionId] || item.rubricGrade || null;

                      if (qType === 'essay') {
                        const localAns = answers[item.questionId];
                        const essayStr =
                          typeof localAns === 'string'
                            ? localAns
                            : localAns?.essayText ?? localAns?.text ?? item.essayText ?? '';
                        const wCount = item.wordCount ?? countTextWords(essayStr);
                        const authScore =
                          item.authorshipIntegrityScore ??
                          item.forensics?.authorshipIntegrityScore ??
                          item.essayForensics?.authorshipIntegrityScore ??
                          localAns?.essayForensics?.authorshipIntegrityScore ??
                          localAns?.forensics?.authorshipIntegrityScore ??
                          null;
                        const isGraded = Boolean(
                          rubricGrade ||
                            (!item.pendingManualReview &&
                              !item.pendingRubric &&
                              item.status !== 'pending_rubric' &&
                              (item.earnedPoints != null || item.awardedPoints != null))
                        );
                        const ptsEarned = rubricGrade?.awardedPoints ?? item.earnedPoints ?? item.awardedPoints;
                        const ptsMax = rubricGrade?.maxPoints ?? item.maxPoints ?? matchedQ?.maxPoints ?? 30;
                        return (
                          <tr key={item.questionId || i}>
                            <td className="mono">{i + 1}</td>
                            <td>
                              <div className="row-wrap" style={{ gap: '6px' }}>
                                <span>{item.topic || matchedQ?.topic || `Executive Memo ${i + 1}`}</span>
                                <span className="badge badge--gold mono" style={{ fontSize: '0.64rem', padding: '1px 6px' }}>
                                  ESSAY
                                </span>
                              </div>
                            </td>
                            <td className="mono text-xs">
                              {wCount > 0 ? `${wCount} words` : 'Empty'}
                              {authScore != null ? ` · Authorship ${authScore}/100` : ''}
                            </td>
                            <td>
                              {isGraded ? (
                                <span className="badge badge--clear mono">
                                  Rubric Graded ({ptsEarned}/{ptsMax} pts)
                                </span>
                              ) : (
                                <span className="badge badge--gold mono">
                                  Pending Faculty Rubric ({ptsMax} pts)
                                </span>
                              )}
                            </td>
                          </tr>
                        );
                      }

                      if (qType === 'spreadsheet') {
                        const matchedTargets = item.matchedCells ?? item.matchedTargets ?? item.passedTargets ?? null;
                        const totalTargets = item.totalTargets ?? null;
                        const ptsEarned = item.earnedPoints ?? item.awardedPoints ?? null;
                        const ptsMax = item.maxPoints ?? matchedQ?.maxPoints ?? null;
                        const passedAll =
                          Boolean(item.isCorrect ?? item.correct) ||
                          (totalTargets > 0 && matchedTargets === totalTargets);
                        const partial =
                          !passedAll &&
                          ((matchedTargets != null && matchedTargets > 0) ||
                            (ptsEarned != null && ptsEarned > 0));
                        return (
                          <tr key={item.questionId || i}>
                            <td className="mono">{i + 1}</td>
                            <td>
                              <div className="row-wrap" style={{ gap: '6px' }}>
                                <span>{item.topic || matchedQ?.topic || `Financial Model ${i + 1}`}</span>
                                <span className="badge badge--navy mono" style={{ fontSize: '0.64rem', padding: '1px 6px' }}>
                                  MODEL
                                </span>
                              </div>
                            </td>
                            <td className="mono text-xs">
                              {matchedTargets != null && totalTargets != null
                                ? `${matchedTargets}/${totalTargets} target cells matched`
                                : ptsEarned != null && ptsMax != null
                                ? `${ptsEarned}/${ptsMax} pts`
                                : 'Financial grid submitted'}
                            </td>
                            <td>
                              <span
                                className={`badge mono ${
                                  passedAll ? 'badge--clear' : partial ? 'badge--elevated' : 'badge--high'
                                }`}
                              >
                                {passedAll
                                  ? ptsEarned != null && ptsMax != null
                                    ? `Verified (${ptsEarned}/${ptsMax} pts)`
                                    : 'Verified'
                                  : partial
                                  ? ptsEarned != null && ptsMax != null
                                    ? `Partial (${ptsEarned}/${ptsMax} pts)`
                                    : 'Partial Credit'
                                  : 'Incorrect'}
                              </span>
                            </td>
                          </tr>
                        );
                      }

                      return (
                        <tr key={item.questionId || i}>
                          <td className="mono">{i + 1}</td>
                          <td>
                            <div className="row-wrap" style={{ gap: '6px' }}>
                              <span>{item.topic || matchedQ?.topic || `Case Question ${i + 1}`}</span>
                              {hasMixedTypes && (
                                <span className="badge mono" style={{ fontSize: '0.64rem', padding: '1px 6px' }}>
                                  MCQ
                                </span>
                              )}
                            </div>
                          </td>
                          <td className="mono">
                            {item.selectedOption != null ? OPTION_LETTERS[item.selectedOption] : 'Unanswered'}
                          </td>
                          <td>
                            <span className={`badge ${(item.isCorrect ?? item.correct) ? 'badge--clear' : 'badge--high'}`}>
                              {(item.isCorrect ?? item.correct) ? 'Correct' : 'Incorrect'}
                            </span>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* v3.0 Academic Integrity Due-Process Statement / Appeal Panel */}
          {(() => {
            const activeAppeal = submittedAppeal || session?.studentAppeal || null;
            return (
              <section className="appeal-panel stack-sm" aria-label="Academic Integrity Due-Process Statement">
                <div className="row-between">
                  <div className="row" style={{ gap: '8px' }}>
                    <Scale size={18} color="var(--accent-navy)" />
                    <div>
                      <h3 style={{ fontSize: '1.05rem' }}>Academic Integrity Due-Process Statement / Appeal</h3>
                      <p className="text-xs text-muted">
                        Southern College guarantees human-in-the-loop faculty review before any academic action. Composite Trust: <strong className="mono">{trust}/100 ({risk})</strong>.
                      </p>
                    </div>
                  </div>
                  {activeAppeal && (
                    <span className="badge badge--gold mono">
                      APPEAL ATTACHED · PENDING FACULTY REVIEW
                    </span>
                  )}
                </div>

                {activeAppeal ? (
                  <div className="appeal-statement-box stack-sm">
                    <div className="row-between text-xs text-muted">
                      <span>
                        <strong>Formal Candidate Statement Recorded</strong>
                      </span>
                      <span className="mono">
                        Submitted {activeAppeal.submittedAt ? new Date(activeAppeal.submittedAt).toLocaleString() : 'Just now'}
                      </span>
                    </div>
                    <p className="text-sm" style={{ color: 'var(--ink-primary)', whiteSpace: 'pre-wrap' }}>
                      {activeAppeal.statement}
                    </p>
                    <div className="text-xs text-muted">
                      This statement has been sealed into your cryptographic audit dossier and surfaced to Southern College MBA faculty reviewers.
                    </div>
                  </div>
                ) : (
                  <form className="stack-sm" onSubmit={handleSubmitAppeal}>
                    <label className="form-label" htmlFor="student-appeal-statement">
                      Optional Contextual Explanation or Due-Process Appeal
                    </label>
                    <textarea
                      id="student-appeal-statement"
                      className="textarea"
                      rows={3}
                      value={appealStatement}
                      onChange={(e) => setAppealStatement(e.target.value)}
                      placeholder="Explain any environmental interruption, hardware disconnect, lighting issue, or accommodation context you want faculty reviewers to consider alongside your session timeline..."
                    />
                    {appealError && (
                      <div className="callout callout--danger text-xs" role="alert">
                        <AlertTriangle size={14} style={{ flexShrink: 0 }} />
                        <span>{appealError}</span>
                      </div>
                    )}
                    <div className="row-between">
                      <span className="text-xs text-muted">
                        Attached directly to your immutable audit dossier for Dr. Arthur Reynolds &amp; MBA Faculty review.
                      </span>
                      <button
                        type="submit"
                        className="btn btn--secondary btn--sm"
                        disabled={appealSubmitting || !appealStatement.trim()}
                      >
                        <FileText size={14} />
                        {appealSubmitting ? 'Submitting Statement...' : 'Submit Due-Process Statement'}
                      </button>
                    </div>
                  </form>
                )}
              </section>
            );
          })()}

          <div className="row-between" style={{ paddingTop: '8px' }}>
            <button type="button" className="btn btn--secondary" onClick={() => navigate('/')}>
              <BookOpen size={15} /> Return to Student Portal
            </button>
            <button type="button" className="btn btn--primary" onClick={() => navigate('/proctor')}>
              <Award size={15} /> Inspect Full Audit Dossier in Proctor Command <ArrowRight size={15} />
            </button>
          </div>
        </div>
      </div>
    );
  }

  // STAGE 2: Active Locked-Down MBA Examination Room
  const answeredCount = questions.filter((q) => isQuestionAnswered(q, answers[q.id])).length;
  const allowCalculator = exam?.allowCalculator ?? exam?.allow_calculator ?? true;
  const allowScratchpad = exam?.allowScratchpad ?? exam?.allow_scratchpad ?? true;
  const preset = ACCOMMODATION_PRESETS[accommodationKey] || ACCOMMODATION_PRESETS.none;
  const allowBreaks = Boolean(
    preset.allowBreaks ||
      session?.onboarding?.accommodations?.allowBreaks ||
      studentUser?.accommodations?.allowBreaks
  );
  const micHasIssue = Boolean(!demoHardwareMode && mediaStream && audioStats.micHealth && audioStats.micHealth !== 'ok');
  const showHardwareRecoveryBanner = Boolean(!demoHardwareMode && (hardwareIssue || micHasIssue));

  return (
    <div className="stack-md">
      {/* Dual-Layer Layer 2 Canvas Micro-Dot Visual Watermark (Defeats Smartphone Screen Photography) */}
      <ForensicWatermarkOverlay
        visualWatermark={session.visualWatermark}
        sessionId={session.id}
        studentCode={studentUser?.studentIdCode}
        inspectMode={watermarkInspectMode}
      />

      {/* Exam Top Header Bar */}
      <div className="exam-topbar">
        <div>
          <div className="row-wrap" style={{ gap: '8px' }}>
            <span className="badge badge--navy mono">{exam?.code || 'MBA'}</span>
            <h1 style={{ fontSize: '1.15rem' }}>{exam?.title}</h1>
            {preset.id !== 'none' && (
              <span className="badge badge--gold">{preset.label}</span>
            )}
          </div>
          <div className="text-xs text-muted" style={{ marginTop: '3px' }}>
            Candidate: {studentUser?.name} · {answeredCount} of {questions.length} answered · Dual-Layer Watermark{' '}
            <span className="mono">{session.visualWatermark?.code || 'ACTIVE'}</span>
          </div>
        </div>

        <div className="row-wrap">
          <div
            className={`exam-timer-box ${
              session?.status === 'on_break' || session?.status === 'paused'
                ? 'exam-timer-box--frozen'
                : remainingSec < 300
                ? 'exam-timer-box--urgent'
                : ''
            }`}
            aria-label="Time remaining"
          >
            <Clock size={16} />
            <span>{formatCountdown(remainingSec)}</span>
            {(session?.status === 'on_break' || session?.status === 'paused') && (
              <span className="text-xs mono" style={{ opacity: 0.85 }}>
                {session.status === 'on_break' ? '· BREAK FROZEN' : '· PAUSED'}
              </span>
            )}
          </div>

          {allowBreaks && session?.status === 'in_progress' && (
            <button
              type="button"
              className="btn btn--secondary btn--sm"
              onClick={handleStartBreak}
              disabled={breakBusy}
              title="Take an approved ADA supervised accommodation break with zero exam clock loss"
            >
              <Coffee size={15} />
              <span>{breakBusy ? 'Starting Break...' : 'Supervised Break'}</span>
            </button>
          )}

          {(allowCalculator || allowScratchpad) && (
            <button type="button" className="btn btn--secondary btn--sm" onClick={() => setCalcOpen(true)}>
              <Calculator size={15} /> Calculator &amp; Notes
            </button>
          )}

          {/* v9.0 Live AI Voice Proctor Trigger & Quick Mute Toggle */}
          {aiCapabilities.liveVoiceEnabled !== false && (
            <div className="ai-voice-topbar-group">
              <button
                type="button"
                className={`btn btn--sm ${aiDrawerOpen ? 'btn--primary' : 'btn--secondary'}`}
                data-testid="open-ai-voice-proctor-btn"
                onClick={() => setAiDrawerOpen(true)}
                title="Open VeritasProctor Live AI Voice & Scene Assistant"
              >
                <Headphones size={15} />
                <span>Ask AI Proctor</span>
                <span
                  className={`voice-pulse-dot ${
                    voiceState.isListening
                      ? 'voice-pulse-dot--listening'
                      : voiceState.isSpeaking
                      ? 'voice-pulse-dot--speaking'
                      : voiceState.realtimeStatus === 'connected'
                      ? 'voice-pulse-dot--realtime'
                      : 'voice-pulse-dot--ready'
                  }`}
                  aria-hidden="true"
                />
              </button>
              <button
                type="button"
                className={`btn btn--sm ${voiceState.muted ? 'btn--danger-outline' : 'btn--secondary'}`}
                data-testid="toggle-ai-voice-mute-btn"
                onClick={() => voiceEngineRef.current?.setMuted(!voiceState.muted)}
                aria-pressed={Boolean(voiceState.muted)}
                aria-label={voiceState.muted ? 'Unmute AI Proctor Voice' : 'Mute AI Proctor Voice'}
                title={voiceState.muted ? 'Voice Muted — Click to Unmute' : 'Mute AI Proctor Voice'}
              >
                {voiceState.muted ? <VolumeX size={15} /> : <Volume2 size={15} />}
              </button>
            </div>
          )}

          <button
            type="button"
            className="btn btn--secondary btn--sm"
            onClick={() => {
              setChatOpen(true);
              setUnreadChat(0);
            }}
          >
            <MessageSquare size={15} />
            <span>Proctor Chat</span>
            {unreadChat > 0 && (
              <span className="badge badge--high mono" style={{ padding: '1px 6px' }}>
                {unreadChat}
              </span>
            )}
          </button>

          <button
            type="button"
            className="btn btn--primary btn--sm"
            onClick={() => setSubmitConfirmOpen(true)}
            disabled={submitting}
          >
            <Send size={14} /> Submit Exam
          </button>
        </div>
      </div>

      {/* v9.0 Live Proctor Spoken Voice Announcement Banner (proctor_speak) */}
      {proctorVoiceBanner && (
        <div
          className="proctor-voice-banner row-between"
          data-testid="proctor-voice-banner"
          role="status"
          aria-live="polite"
        >
          <div className="row" style={{ gap: '10px', alignItems: 'flex-start' }}>
            <Volume2 size={18} color="var(--accent-navy)" style={{ flexShrink: 0, marginTop: '2px' }} />
            <div>
              <div className="row-wrap" style={{ gap: '8px' }}>
                <strong className="text-sm" style={{ color: 'var(--ink-primary)' }}>
                  Spoken Announcement · {proctorVoiceBanner.proctorName}
                </strong>
                <span className="badge badge--gold mono" style={{ fontSize: '0.64rem', padding: '1px 6px' }}>
                  LIVE VOICE
                </span>
              </div>
              <p className="text-sm" style={{ color: 'var(--ink-body)', marginTop: '2px' }}>
                {proctorVoiceBanner.message}
              </p>
            </div>
          </div>
          <div className="row" style={{ gap: '6px' }}>
            <button
              type="button"
              className="btn btn--secondary btn--sm"
              onClick={() =>
                voiceEngineRef.current?.speak(proctorVoiceBanner.message, {
                  voiceId: aiCapabilities.ttsVoice || 'af_heart',
                  ignoreMute: true,
                })
              }
            >
              <Volume2 size={13} /> Replay
            </button>
            <button
              type="button"
              className="btn btn--ghost btn--sm"
              onClick={() => setProctorVoiceBanner(null)}
              aria-label="Dismiss spoken announcement"
            >
              <X size={15} />
            </button>
          </div>
        </div>
      )}

      {/* v3.0 Concurrent Login Security Alert Banner (active lease holder notification) */}
      {securityNotice && (
        <div className="callout callout--danger row-between" role="alert">
          <div className="row" style={{ gap: '10px' }}>
            <ShieldAlert size={18} style={{ flexShrink: 0 }} />
            <span className="text-sm">{securityNotice}</span>
          </div>
          <button
            type="button"
            className="btn btn--secondary btn--sm"
            onClick={() => setSecurityNotice('')}
          >
            Dismiss
          </button>
        </div>
      )}

      {/* v3.0 Non-Punitive Hardware Camera / Microphone Auto-Healing Recovery Banner */}
      {showHardwareRecoveryBanner && (
        <div className="hardware-recovery-banner" role="status">
          <div className="row" style={{ gap: '12px', alignItems: 'flex-start' }}>
            <VideoOff size={18} color="var(--status-elevated)" style={{ flexShrink: 0, marginTop: '2px' }} />
            <div>
              <strong className="text-sm" style={{ color: '#794709' }}>
                Webcam / Microphone Interrupted — Attempting Auto-Recovery
              </strong>
              <p className="text-xs" style={{ color: '#794709', marginTop: '2px' }}>
                {hardwareIssue?.reason ||
                  (audioStats.micHealth === 'disconnected'
                    ? 'Microphone track disconnected or unplugged.'
                    : audioStats.micHealth === 'zero_signal'
                    ? 'No microphone audio signal detected for 10+ seconds (check OS/hardware mute switch).'
                    : 'Microphone appears muted at the OS or hardware level.')}{' '}
                No integrity penalty is applied while troubleshooting hardware.
              </p>
            </div>
          </div>
          <button
            type="button"
            className="btn btn--gold btn--sm"
            onClick={() => handleReconnectHardware({ auto: false })}
            disabled={reconnectingHardware}
          >
            <RefreshCw size={14} />
            {reconnectingHardware ? 'Reconnecting Hardware...' : 'Reconnect Hardware'}
          </button>
        </div>
      )}

      {/* Proctor Warnings, Live WebRTC Video Pop-In Banner, Chat Drawer & Pause Modal */}
      <ProctorChatDrawer
        open={chatOpen}
        onClose={(arg) => {
          if (arg === 'open-chat') {
            setChatOpen(true);
            setUnreadChat(0);
          } else {
            setChatOpen(false);
          }
        }}
        messages={chatMessages}
        onSendMessage={handleSendStudentChat}
        senderRole="student"
        intervention={intervention}
        onDismissWarning={() => setIntervention(null)}
        onReturnPortal={() => navigate('/')}
        webrtcCall={webrtcCall}
        onAcceptWebrtcCall={handleAcceptWebrtcCall}
        onHangupWebrtcCall={() => handleHangupWebrtcCall(true)}
      />

      {/* Calm Edge-ONNX Telemetry Transparency Bar + TCN-30x24 Attention + Red-Team Eval Drawer */}
      <LiveTelemetryHud
        videoRef={videoRef}
        overlayCanvasRef={overlayCanvasRef}
        cameraActive={Boolean(mediaStream)}
        demoMode={demoHardwareMode}
        showOverlay={showOverlay}
        onToggleOverlay={() => setShowOverlay((v) => !v)}
        companionConnected={companionConnected}
        companionReconnecting={companionReconnecting}
        companionGraceMs={companionGraceMs}
        companionBattery={companionBattery}
        companionThumbnail={companionThumbnail}
        companionTilt={companionTilt}
        gazeCalibrated={gazeCalibrated}
        liveAudioActive={Boolean(mediaStream && !demoHardwareMode)}
        audioStats={audioStats}
        visionStats={visionStats}
        loadedModels={loadedModels}
        onnxResult={onnxResult}
        onnxBackend={onnxStatus.backend}
        offlineStatus={offlineStatus}
        watermarkInspectMode={watermarkInspectMode}
        onToggleWatermarkInspect={() => setWatermarkInspectMode((v) => !v)}
        onSimulateOfflineDrop={handleSimulateOfflineDrop}
        onRedTeamTrigger={handleRedTeamTrigger}
        onUploadYoloModel={handleUploadYoloModel}
        yoloStatus={yoloStatus}
        deterministicMetrics={deterministicMetrics}
        poseWarnings={poseWarnings}
        bodyVisibility={bodyVisibility}
        recorderStatus={recorderStatus}
        recordingMode={recordingMode}
        onToggleRecordingMode={handleToggleRecordingMode}
        onSaveEncryptedBackup={handleSaveEncryptedBackup}
        backupSaving={backupSaving}
        backupConfirmMsg={backupConfirmMsg}
      />

      {error && (
        <div className="callout callout--danger" role="alert">
          <AlertTriangle size={16} />
          <span>{error}</span>
        </div>
      )}

      {/* Main Split Workspace: Case Question Canvas + Navigator Palette */}
      <div className="exam-workspace">
        <div className="exam-question-col stack-md">
          {/* v6.0 Real-Time Upper-Body / Arms Coaching & Warning Banner (Right Above Question Card) */}
          {(poseWarnings.length > 0 || proctorBodyWarning) && (() => {
            const topPoseWarn = poseWarnings[0] || null;
            const isFormalTier = Boolean(
              proctorBodyWarning || poseWarnings.some((w) => w.tier === 'warning')
            );
            const bannerMsg =
              proctorBodyWarning?.message ||
              topPoseWarn?.message ||
              'Please keep your upper body, arms, and hands visible inside the camera view.';
            const visScorePct =
              bodyVisibility?.bodyVisibilityScore != null
                ? Math.round(Number(bodyVisibility.bodyVisibilityScore) * 100)
                : null;
            return (
              <div
                className={`body-warning-banner ${
                  isFormalTier
                    ? 'body-warning-banner--warning'
                    : 'body-warning-banner--coaching'
                }`}
                role={isFormalTier ? 'alert' : 'status'}
                aria-live="polite"
              >
                <div className="row" style={{ gap: '12px', alignItems: 'flex-start', flex: 1 }}>
                  <Hand
                    size={19}
                    color={isFormalTier ? 'var(--status-high)' : 'var(--status-elevated)'}
                    style={{ flexShrink: 0, marginTop: '2px' }}
                  />
                  <div className="stack-sm" style={{ gap: '4px' }}>
                    <div className="row-wrap" style={{ gap: '8px' }}>
                      <strong
                        className="text-sm"
                        style={{ color: isFormalTier ? '#7c1c1c' : '#794709' }}
                      >
                        {proctorBodyWarning
                          ? `Live Proctor Framing Notice (${proctorBodyWarning.proctorName})`
                          : isFormalTier
                          ? 'Camera Framing Warning — Upper Body / Arms Out of Sight'
                          : 'Camera Framing Guidance — Keep Arms & Hands Visible'}
                      </strong>
                      {topPoseWarn?.missingMs > 0 && (
                        <span
                          className={`badge mono ${
                            isFormalTier ? 'badge--high' : 'badge--elevated'
                          }`}
                        >
                          {(topPoseWarn.missingMs / 1000).toFixed(1)}s out of view
                        </span>
                      )}
                      {visScorePct != null && (
                        <span className="v3-pill mono">Body Visibility: {visScorePct}%</span>
                      )}
                    </div>
                    <p
                      className="text-sm"
                      style={{
                        color: isFormalTier ? '#7c1c1c' : '#6c410c',
                        lineHeight: 1.5,
                      }}
                    >
                      {bannerMsg}
                    </p>
                    {poseWarnings.length > 1 && (
                      <div className="text-xs" style={{ color: isFormalTier ? '#8e1b1b' : '#794709' }}>
                        Additional notice: {poseWarnings.slice(1).map((w) => w.message).join(' ')}
                      </div>
                    )}
                  </div>
                </div>
                {(proctorBodyWarning || Date.now() < simPoseOverrideUntilRef.current) && (
                  <button
                    type="button"
                    className="btn btn--secondary btn--sm"
                    onClick={() => {
                      setProctorBodyWarning(null);
                      if (Date.now() < simPoseOverrideUntilRef.current) {
                        simPoseOverrideUntilRef.current = 0;
                        setPoseWarnings([]);
                      }
                    }}
                  >
                    <X size={13} /> Acknowledge
                  </button>
                )}
              </div>
            );
          })()}

          {currentQuestion ? (
            <article className="question-card" aria-label={`Question ${currentIdx + 1}`}>
              <div className="question-header">
                <div className="row-wrap">
                  <span className="badge badge--navy mono">
                    QUESTION {currentIdx + 1} OF {questions.length}
                  </span>
                  {currentQuestion.type === 'spreadsheet' && (
                    <span className="badge badge--navy mono">FINANCIAL MODEL</span>
                  )}
                  {currentQuestion.type === 'essay' && (
                    <span className="badge badge--gold mono">EXECUTIVE MEMO</span>
                  )}
                  {currentQuestion.topic && (
                    <span className="badge badge--gold">{currentQuestion.topic}</span>
                  )}
                  {currentQuestion.maxPoints != null && (
                    <span className="text-xs text-muted mono">
                      {currentQuestion.maxPoints} pts
                    </span>
                  )}
                  {currentQuestion.difficulty && (
                    <span className="text-xs text-muted mono">
                      Level: {currentQuestion.difficulty}
                    </span>
                  )}
                </div>

                <button
                  type="button"
                  className={`btn btn--sm ${flagged[currentQuestion.id] ? 'btn--gold' : 'btn--secondary'}`}
                  onClick={toggleFlagQuestion}
                  aria-pressed={Boolean(flagged[currentQuestion.id])}
                >
                  <Flag size={14} />
                  <span>{flagged[currentQuestion.id] ? 'Flagged for Review' : 'Flag for Review'}</span>
                </button>
              </div>

              {/* v7.0 ExamSoft-Loved Question Vignette Highlighter Bar */}
              {(() => {
                const rawStem = currentQuestion.stem || currentQuestion.prompt || currentQuestion.text || '';
                const activeHighlights = stemHighlights[currentQuestion.id] || [];
                return (
                  <>
                    <div className="stem-highlighter-bar">
                      <div className="row-wrap" style={{ gap: '6px' }}>
                        <button
                          type="button"
                          className="btn btn--secondary btn--xs"
                          onMouseDown={(e) => e.preventDefault()}
                          onClick={handleHighlightSelection}
                          title="Select key facts or numbers in the case vignette, then click to highlight in warm gold"
                        >
                          <Highlighter size={12} /> Highlight Selection
                        </button>
                        <button
                          type="button"
                          className="btn btn--ghost btn--xs"
                          onClick={handleClearHighlights}
                          disabled={activeHighlights.length === 0}
                          title="Clear all highlights on this question"
                        >
                          <Eraser size={12} /> Clear Highlights
                          {activeHighlights.length > 0 ? ` (${activeHighlights.length})` : ''}
                        </button>
                      </div>
                      {highlightNotice ? (
                        <span className="text-xs" style={{ color: 'var(--accent-gold-hover)' }} role="status">
                          {highlightNotice}
                        </span>
                      ) : (
                        <span className="text-xs text-muted">
                          Select text in the vignette &amp; click Highlight · Watermark preserved
                        </span>
                      )}
                    </div>

                    {/* Watermarked MBA Case Stem — Zero-width steganographic watermark preserved verbatim */}
                    <div className="question-stem" ref={stemContainerRef}>
                      {renderHighlightedStem(rawStem, activeHighlights)}
                    </div>
                  </>
                );
              })()}

              {/* Question Input Surface: Spreadsheet Model | Executive Memo Essay | Shuffled MCQ */}
              {currentQuestion.type === 'spreadsheet' ? (
                <SpreadsheetQuestion
                  question={currentQuestion}
                  value={answers[currentQuestion.id]}
                  disabled={session?.status !== 'in_progress' || Boolean(leaseConflict)}
                  onChange={(payload) => handleSpreadsheetChange(currentQuestion, payload)}
                />
              ) : currentQuestion.type === 'essay' ? (
                <EssayQuestion
                  question={currentQuestion}
                  value={answers[currentQuestion.id]}
                  disabled={session?.status !== 'in_progress' || Boolean(leaseConflict)}
                  onChange={(payload) => handleEssayChange(currentQuestion, payload)}
                />
              ) : (
                /* Multiple-Choice Options (Deterministic Per-Session Shuffled Order + ExamSoft Answer Strikethrough) */
                <div className="option-list" role="radiogroup" aria-label="Answer choices">
                  {currentDisplayOptions.map((opt) => {
                    const savedVal = answers[currentQuestion.id];
                    const selected =
                      savedVal !== undefined &&
                      savedVal !== null &&
                      Number(savedVal) === Number(opt.canonicalIndex);
                    const isEliminated = Boolean(
                      eliminatedOptions[currentQuestion.id]?.[opt.canonicalIndex]
                    );
                    const optLetter = OPTION_LETTERS[opt.displayIndex] || opt.displayIndex + 1;
                    return (
                      <div
                        key={`${currentQuestion.id}-${opt.displayIndex}-${opt.canonicalIndex}`}
                        className={`option-row-wrap ${selected ? 'option-row--selected' : ''} ${
                          isEliminated ? 'option-row--eliminated' : ''
                        }`}
                      >
                        <button
                          type="button"
                          role="radio"
                          aria-checked={selected}
                          className="option-row-main"
                          onClick={() => handleSelectOption(opt.canonicalIndex, opt.displayIndex)}
                        >
                          <span className="option-letter">{optLetter}</span>
                          <span className="option-text" style={{ lineHeight: 1.5 }}>
                            {opt.text}
                          </span>
                        </button>
                        <button
                          type="button"
                          className={`option-strike-btn ${
                            isEliminated ? 'option-strike-btn--active' : ''
                          }`}
                          aria-pressed={isEliminated}
                          aria-label={
                            isEliminated
                              ? `Restore choice ${optLetter}`
                              : `Strike through choice ${optLetter}`
                          }
                          title={
                            isEliminated
                              ? 'Restore eliminated answer choice'
                              : 'Strike through answer choice'
                          }
                          onClick={(e) =>
                            toggleEliminateOption(e, currentQuestion.id, opt.canonicalIndex)
                          }
                        >
                          <span className="option-strike-glyph" aria-hidden="true">
                            S
                          </span>
                          <span className="option-strike-label">
                            {isEliminated ? 'Undo' : 'Strike'}
                          </span>
                        </button>
                      </div>
                    );
                  })}
                </div>
              )}

            <div className="question-nav-footer">
              <button
                type="button"
                className="btn btn--secondary"
                disabled={currentIdx === 0}
                onClick={() => navigateQuestion(currentIdx - 1)}
              >
                <ChevronLeft size={15} /> Previous Case
              </button>

              <span className="text-xs text-muted mono">
                {(() => {
                  const savedVal = answers[currentQuestion.id];
                  if (currentQuestion.type === 'spreadsheet') {
                    const cells = savedVal?.spreadsheetCells || savedVal?.cells || {};
                    const filledCount = Object.values(cells).filter(
                      (v) => v !== null && v !== undefined && String(v).trim() !== ''
                    ).length;
                    return filledCount > 0
                      ? `Model auto-saved (${filledCount} cell${filledCount === 1 ? '' : 's'})`
                      : 'Enter values or formulas to auto-save';
                  }
                  if (currentQuestion.type === 'essay') {
                    const txt =
                      typeof savedVal === 'string'
                        ? savedVal
                        : savedVal?.essayText ?? savedVal?.text ?? '';
                    const wc = countTextWords(txt);
                    return wc > 0
                      ? `Executive memo auto-saved (${wc} word${wc === 1 ? '' : 's'})`
                      : 'Begin drafting memo to auto-save';
                  }
                  if (savedVal === undefined || savedVal === null) {
                    return 'Select an option to auto-save';
                  }
                  const matched = currentDisplayOptions.find(
                    (o) => Number(o.canonicalIndex) === Number(savedVal)
                  );
                  const letter = matched
                    ? OPTION_LETTERS[matched.displayIndex] || matched.displayIndex + 1
                    : OPTION_LETTERS[savedVal] || savedVal;
                  return `Saved Option ${letter}`;
                })()}
              </span>

              {currentIdx < questions.length - 1 ? (
                <button
                  type="button"
                  className="btn btn--primary"
                  onClick={() => navigateQuestion(currentIdx + 1)}
                >
                  Next Case <ChevronRight size={15} />
                </button>
              ) : (
                <button
                  type="button"
                  className="btn btn--primary"
                  onClick={() => setSubmitConfirmOpen(true)}
                >
                  Review &amp; Submit <Send size={14} />
                </button>
              )}
            </div>
          </article>
        ) : (
          <div className="surface-panel">No questions loaded for this examination.</div>
        )}
        </div>

        {/* Right Sidebar: Question Palette & Progress */}
        <aside className="surface-panel surface-panel--compact stack-md" aria-label="Question Navigator">
          <div>
            <div className="row-between">
              <h4>Question Navigator</h4>
              <span className="mono text-xs text-muted">
                {answeredCount}/{questions.length}
              </span>
            </div>
            <div className="audio-meter-track" style={{ marginTop: '8px', height: '7px' }}>
              <div
                className="audio-meter-fill"
                style={{
                  width: `${questions.length ? Math.round((answeredCount / questions.length) * 100) : 0}%`,
                  background: 'var(--accent-navy)',
                }}
              />
            </div>
          </div>

          <div className="palette-grid">
            {questions.map((q, idx) => {
              const isCurr = idx === currentIdx;
              const isAns = isQuestionAnswered(q, answers[q.id]);
              const isFlg = Boolean(flagged[q.id]);
              const typeLabel =
                q.type === 'spreadsheet'
                  ? 'Financial Model'
                  : q.type === 'essay'
                  ? 'Executive Memo'
                  : 'Multiple Choice';
              return (
                <button
                  key={q.id || idx}
                  type="button"
                  className={`palette-btn ${
                    isCurr ? 'palette-btn--current' : isAns ? 'palette-btn--answered' : ''
                  }`}
                  onClick={() => navigateQuestion(idx)}
                  title={`Q${idx + 1} (${typeLabel})`}
                  aria-label={`Question ${idx + 1} (${typeLabel})${isAns ? ', answered' : ''}${isFlg ? ', flagged' : ''}`}
                >
                  {idx + 1}
                  {isFlg && <span className="palette-flag-dot" title="Flagged for review" />}
                </button>
              );
            })}
          </div>

          <div className="stack-sm text-xs text-muted" style={{ borderTop: '1px solid var(--border-hairline)', paddingTop: '12px' }}>
            <div className="row" style={{ gap: '8px' }}>
              <span style={{ width: '12px', height: '12px', borderRadius: '3px', background: 'var(--accent-navy)', display: 'inline-block' }} />
              <span>Current Question</span>
            </div>
            <div className="row" style={{ gap: '8px' }}>
              <span style={{ width: '12px', height: '12px', borderRadius: '3px', background: 'var(--accent-navy-wash)', border: '1px solid var(--border-navy-tint)', display: 'inline-block' }} />
              <span>Answered ({answeredCount})</span>
            </div>
            <div className="row" style={{ gap: '8px' }}>
              <span style={{ width: '10px', height: '10px', borderRadius: '50%', background: 'var(--accent-gold)', display: 'inline-block' }} />
              <span>Flagged ({Object.values(flagged).filter(Boolean).length})</span>
            </div>
          </div>

          <button
            type="button"
            className="btn btn--primary btn--block"
            onClick={() => setSubmitConfirmOpen(true)}
            disabled={submitting}
          >
            <Send size={14} /> Finish &amp; Submit Exam
          </button>
        </aside>
      </div>

      {/* Permitted Financial Calculator & Scratchpad Drawer */}
      <FinancialCalculator
        open={calcOpen}
        onClose={() => setCalcOpen(false)}
        sessionId={session.id}
        allowCalculator={allowCalculator}
        allowScratchpad={allowScratchpad}
      />

      {/* v9.0 Real-Time Two-Way AI Voice Proctor & Live Scene Monitor Drawer */}
      <AiVoiceProctorDrawer
        open={aiDrawerOpen}
        onClose={() => setAiDrawerOpen(false)}
        sessionId={session.id}
        exam={exam}
        session={{ ...session, companionConnected }}
        capabilities={aiCapabilities}
        voiceEngine={voiceEngineRef.current}
        voiceState={voiceState}
        lastSceneScan={lastSceneScan}
        onRunSceneCheck={runLiveSceneCheck}
        capturePrimaryFrame={capturePrimaryFrame}
        activeQuestionIndex={currentIdx}
        remainingSeconds={remainingSec}
        realtimeTranscripts={realtimeTranscripts}
      />

      {/* Submit Confirmation Modal */}
      {submitConfirmOpen && (
        <div className="modal-overlay" role="dialog" aria-modal="true" aria-labelledby="submit-confirm-title">
          <div className="modal-card stack-md" style={{ borderTopColor: 'var(--accent-navy)' }}>
            <h2 id="submit-confirm-title">Submit MBA Examination?</h2>
            <p className="text-sm text-muted">
              You have answered <strong className="mono">{answeredCount}</strong> of{' '}
              <strong className="mono">{questions.length}</strong> case questions
              {Object.values(flagged).filter(Boolean).length > 0
                ? ` (${Object.values(flagged).filter(Boolean).length} flagged for review)`
                : ''}
              . Once submitted, your answers will be graded and your session will undergo Tier 3 contextual integrity verification.
            </p>
            {answeredCount < questions.length && (
              <div className="callout callout--warn text-xs">
                <AlertTriangle size={15} style={{ flexShrink: 0 }} />
                <span>You still have {questions.length - answeredCount} unanswered question(s).</span>
              </div>
            )}
            <div className="row-between">
              <button type="button" className="btn btn--secondary" onClick={() => setSubmitConfirmOpen(false)}>
                Return to Exam
              </button>
              <button
                type="button"
                className="btn btn--primary"
                onClick={handleSubmitExam}
                disabled={submitting}
              >
                {submitting ? 'Grading & Adjudicating...' : 'Confirm Final Submission'}
              </button>
            </div>
          </div>
        </div>
      )}

      {/* v3.0 Supervised Accommodation Break Active Overlay (Zero Clock Loss + Identity Re-Verification) */}
      {session?.status === 'on_break' && (
        <div className="modal-overlay" role="dialog" aria-modal="true" aria-labelledby="supervised-break-title">
          <div className="modal-card break-overlay-card stack-md">
            <div className="row-between">
              <div>
                <div className="page-eyebrow">Approved ADA Accommodation · Zero Clock Loss</div>
                <h2 id="supervised-break-title" style={{ fontSize: '1.3rem' }}>
                  Supervised Accommodation Break Active
                </h2>
              </div>
              <span className="badge badge--gold mono">
                <Coffee size={13} /> BREAK #{session.breakCount || 1}
              </span>
            </div>

            <div className="break-timer-readout">
              <div>
                <div className="telemetry-stat-label">Elapsed Break Duration</div>
                <div className="mono" style={{ fontSize: '1.85rem', fontWeight: 700, color: 'var(--ink-primary)' }}>
                  {formatCountdown(breakElapsedSec)}
                </div>
              </div>
              <div style={{ textAlign: 'right' }}>
                <div className="telemetry-stat-label">Server Exam Clock (Frozen)</div>
                <div className="mono" style={{ fontSize: '1.25rem', fontWeight: 600, color: 'var(--status-clear)' }}>
                  {formatCountdown(remainingSec)} remaining
                </div>
                <span className="text-xs text-muted">100% break duration credited back</span>
              </div>
            </div>

            <p className="text-sm text-muted" style={{ lineHeight: 1.55 }}>
              Examination questions are concealed and edge-violation alerts are paused while you take your approved break. When you return to your desk, center your face in frame and click below to re-verify your identity and resume.
            </p>

            {mediaStream && (
              <div className="camera-viewport" style={{ maxHeight: '185px' }}>
                <video ref={breakVideoRef} autoPlay playsInline muted />
                <span className="camera-hud-tag">IDENTITY RE-VERIFICATION READY</span>
              </div>
            )}

            <button
              type="button"
              className="btn btn--primary btn--lg btn--block"
              onClick={handleEndBreak}
              disabled={breakBusy}
            >
              <ScanFace size={17} />
              {breakBusy ? 'Re-Verifying Identity & Resuming...' : 'Return & Re-Verify Identity'}
            </button>
          </div>
        </div>
      )}

      {/* v3.0 Single-Active-Session Lease Conflict Modal */}
      {renderLeaseConflictModal()}
    </div>
  );
}
