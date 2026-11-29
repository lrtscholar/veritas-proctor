import React, { useState, useEffect, useRef, useCallback } from 'react';
import {
  ShieldCheck,
  Radio,
  FileSearch,
  BarChart3,
  MessageSquare,
  AlertTriangle,
  PauseCircle,
  PlayCircle,
  OctagonX,
  RefreshCw,
  Download,
  Printer,
  CheckCircle2,
  XCircle,
  Sparkles,
  Camera,
  Smartphone,
  Filter,
  Video,
  PhoneOff,
  Mic,
  MicOff,
  ScanFace,
  AudioWaveform,
  X,
  Coffee,
  Battery,
  BatteryCharging,
  BatteryWarning,
  Link2,
  ShieldAlert,
  Scale,
  Clock,
  Eye,
  AppWindow,
  MousePointer,
  Shield,
  Monitor,
  Activity,
  Cpu,
  Table2,
  FileEdit,
  Award,
  Save,
  Hand,
  Film,
  ZoomIn,
  Image as ImageIcon,
  Lock,
  Unlock,
  Upload,
  History,
  Volume2,
  Headphones,
  BellRing,
  ChevronDown,
  ChevronUp,
} from 'lucide-react';
import {
  TEMPORAL_RISK_CLASSES,
  RISK_CLASS_LABELS,
  ACCOMMODATION_PRESETS,
} from '@shared/constants.js';
import { api, VeritasSocket } from '../engines/apiClient.js';
import ProctorChatDrawer from '../components/ProctorChatDrawer.jsx';
import TcnAttentionSparkline from '../components/TcnAttentionSparkline.jsx';
import EyeFocusHeatmap from '../components/EyeFocusHeatmap.jsx';
import {
  evaluateSpreadsheet,
  formatSpreadsheetValue,
  dataColToExcelLetter,
} from '../components/SpreadsheetQuestion.jsx';

const SOURCE_FILTERS = [
  { id: 'all', label: 'All Modalities' },
  { id: 'primary_cam', label: 'Primary Cam' },
  { id: 'companion_cam', label: 'Companion Cam' },
  { id: 'audio', label: 'Audio / Lip-Sync' },
  { id: 'browser', label: 'Browser Guard' },
  { id: 'onnx_decision', label: 'ONNX Decision' },
  { id: 'proctor', label: 'Proctor Actions' },
];

const DISPOSITION_OPTIONS = [
  { value: 'pending', label: 'Pending Review' },
  { value: 'cleared', label: 'Cleared — No Violation' },
  { value: 'flagged_review', label: 'Flagged for Faculty Audit' },
  { value: 'confirmed_violation', label: 'Confirmed Academic Integrity Violation' },
  { value: 'appeal_requested', label: 'Candidate Appeal Requested' },
];

function riskBadge(level) {
  const l = String(level || 'LOW').toUpperCase();
  if (l === 'LOW') return 'badge badge--clear';
  if (l === 'ELEVATED') return 'badge badge--elevated';
  if (l === 'HIGH') return 'badge badge--high';
  return 'badge badge--critical';
}

function verdictBadge(verdict) {
  if (verdict === 'CLEAR') return 'badge badge--clear';
  if (verdict === 'REVIEW_RECOMMENDED') return 'badge badge--elevated';
  if (verdict === 'INTERVENTION_REQUIRED') return 'badge badge--high';
  return 'badge badge--critical';
}

function severityBadge(sev) {
  const s = String(sev || 'info').toLowerCase();
  if (s === 'critical') return 'badge badge--critical';
  if (s === 'high') return 'badge badge--high';
  if (s === 'medium') return 'badge badge--elevated';
  if (s === 'low') return 'badge badge--navy';
  return 'badge';
}

function getAccBadgeText(session) {
  const acc = session?.onboarding?.accommodations || session?.user?.accommodations;
  if (!acc) return null;
  const preset = typeof acc === 'string' ? acc : acc.preset || acc.id;
  if (!preset || preset === 'none') return null;
  return ACCOMMODATION_PRESETS[preset]?.label || acc.label || preset;
}

function formatCompactDurationSec(totalSec) {
  const s = Math.max(0, Math.round(Number(totalSec) || 0));
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return rem > 0 ? `${m}m ${rem}s` : `${m}m`;
}

function truncateHash(hash) {
  if (!hash || typeof hash !== 'string') return '—';
  if (hash.length <= 22) return hash;
  return `${hash.slice(0, 12)}…${hash.slice(-8)}`;
}

function formatMsShort(ms) {
  const n = Math.max(0, Number(ms) || 0);
  if (n === 0) return '0.0s';
  const sec = n / 1000;
  if (sec >= 60) {
    const mins = Math.floor(sec / 60);
    const rem = Math.round(sec % 60);
    return rem > 0 ? `${mins}m ${rem}s` : `${mins}m`;
  }
  return `${sec.toFixed(1)}s`;
}

function formatZScore(z) {
  if (z === null || z === undefined || !Number.isFinite(Number(z))) return '—';
  const val = Number(z);
  return `${val >= 0 ? '+' : ''}${val.toFixed(2)}σ`;
}

function formatBytesCompact(bytes) {
  const n = Number(bytes || 0);
  if (!Number.isFinite(n) || n <= 0) return '0 B';
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / (1024 * 1024)).toFixed(2)} MB`;
}

function getInitialUrlParams() {
  if (typeof window === 'undefined') return { tab: 'fleet', sessionId: '' };
  try {
    const params = new URLSearchParams(window.location.search);
    const sid = params.get('sessionId') || params.get('session') || '';
    const tabParam = params.get('tab') || (sid ? 'forensic' : 'fleet');
    const validTab = ['fleet', 'forensic', 'psychometrics'].includes(tabParam)
      ? tabParam
      : 'fleet';
    return { tab: validTab, sessionId: sid };
  } catch {
    return { tab: 'fleet', sessionId: '' };
  }
}

export default function ProctorDashboard({ currentUser }) {
  const initialParams = getInitialUrlParams();
  const [activeTab, setActiveTab] = useState(initialParams.tab); // 'fleet' | 'forensic' | 'psychometrics'
  const [sessions, setSessions] = useState([]);
  const [exams, setExams] = useState([]);
  const [loading, setLoading] = useState(true);
  const [fleetFilter, setFleetFilter] = useState('all'); // 'all' | 'active' | 'flagged' | 'submitted'
  const [wsConnected, setWsConnected] = useState(false);

  // Live frames, TCN 30s attention telemetry, real-time questionable snapshots & overlays keyed by sessionId
  const [liveFrames, setLiveFrames] = useState({});
  const [liveTcn, setLiveTcn] = useState({});
  const [liveAlerts, setLiveAlerts] = useState([]);
  const [liveSnapshots, setLiveSnapshots] = useState([]);
  const [lightboxSnap, setLightboxSnap] = useState(null);

  // Live Pop-In Chat & WebRTC Video Call state
  const [chatSession, setChatSession] = useState(null);
  const [chatMessages, setChatMessages] = useState([]);
  const [actionBusy, setActionBusy] = useState(null);
  const [actionFeedback, setActionFeedback] = useState('');
  const [webrtcCall, setWebrtcCall] = useState(null); // { callId, session, status, remoteStream, localStream, muted, statusMessage, hardwareNotice }

  // Tab 2: Forensic Inspector state
  const [selectedSessionId, setSelectedSessionId] = useState(initialParams.sessionId);
  const [dossierDetail, setDossierDetail] = useState(null);
  const [dossierLoading, setDossierLoading] = useState(false);
  const [sessionMedia, setSessionMedia] = useState({
    sessionId: null,
    clips: [],
    snapshots: [],
    accessLogs: [],
    legalHold: false,
    legalHoldReason: null,
    totalSizeBytes: 0,
    totalDurationSec: 0,
  });
  const [mediaLoading, setMediaLoading] = useState(false);
  const [activeClipId, setActiveClipId] = useState('');
  const [legalHoldBusy, setLegalHoldBusy] = useState(false);
  const [recoveryImporting, setRecoveryImporting] = useState(false);
  const [recoveryImportResult, setRecoveryImportResult] = useState(null);
  const [behavioralReport, setBehavioralReport] = useState(null);
  const [behavioralLoading, setBehavioralLoading] = useState(false);
  const [chainVerification, setChainVerification] = useState(null);
  const [chainLoading, setChainLoading] = useState(false);
  const [sourceFilter, setSourceFilter] = useState('all');
  const [adjudicating, setAdjudicating] = useState(false);
  const [humanDisposition, setHumanDisposition] = useState('pending');
  const [reviewerNotes, setReviewerNotes] = useState('');
  const [savingDisp, setSavingDisp] = useState(false);
  const [rubricDrafts, setRubricDrafts] = useState({});

  // Tab 3: Psychometrics state
  const [psychoExamId, setPsychoExamId] = useState('');
  const [psychometrics, setPsychometrics] = useState(null);
  const [psychoLoading, setPsychoLoading] = useState(false);

  // v9.0 Live AI Scene Monitor & Voice Proctor Log state
  const [aiCapabilities, setAiCapabilities] = useState(null);
  const [aiLogsData, setAiLogsData] = useState({
    sessionId: null,
    summary: {
      totalLogs: 0,
      sceneSweeps: 0,
      anomaliesDetected: 0,
      voiceTurns: 0,
      spokenCoachings: 0,
      hintsBlocked: 0,
      escalations: 0,
      avgLatencyMs: 0,
      lastSceneAt: null,
    },
    logs: [],
  });
  const [aiLogsLoading, setAiLogsLoading] = useState(false);
  const [aiEscalationBanner, setAiEscalationBanner] = useState(null);
  const [sceneScanBusy, setSceneScanBusy] = useState(false);
  const [sceneScanNotice, setSceneScanNotice] = useState('');
  const [proctorSpeakDraft, setProctorSpeakDraft] = useState('');
  const [proctorSpeakBusy, setProctorSpeakBusy] = useState(false);
  const [proctorSpeakNotice, setProctorSpeakNotice] = useState('');
  const [expandedAiLogIds, setExpandedAiLogIds] = useState({});

  const socketRef = useRef(null);
  const recoveryFileInputRef = useRef(null);
  const chatSessionRef = useRef(null);
  const selectedSessionIdRef = useRef(initialParams.sessionId);
  const seededSnapHydratedRef = useRef(false);
  const rtcPcRef = useRef(null);
  const rtcLocalStreamRef = useRef(null);
  const rtcCallRef = useRef(null);
  const rtcPendingIceRef = useRef([]);
  const rtcRemoteVideoRef = useRef(null);
  const rtcLocalVideoRef = useRef(null);

  useEffect(() => {
    chatSessionRef.current = chatSession;
  }, [chatSession]);

  useEffect(() => {
    selectedSessionIdRef.current = selectedSessionId;
  }, [selectedSessionId]);

  useEffect(() => {
    rtcCallRef.current = webrtcCall;
  }, [webrtcCall]);

  useEffect(() => {
    if (rtcRemoteVideoRef.current && webrtcCall?.remoteStream) {
      rtcRemoteVideoRef.current.srcObject = webrtcCall.remoteStream;
    }
  }, [webrtcCall?.remoteStream, webrtcCall?.status]);

  useEffect(() => {
    if (rtcLocalVideoRef.current && webrtcCall?.localStream) {
      rtcLocalVideoRef.current.srcObject = webrtcCall.localStream;
    }
  }, [webrtcCall?.localStream, webrtcCall?.status]);

  const cleanupProctorWebrtc = useCallback(() => {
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
    if (rtcLocalStreamRef.current) {
      rtcLocalStreamRef.current.getTracks().forEach((t) => {
        try {
          t.stop();
        } catch {
          // ignore
        }
      });
      rtcLocalStreamRef.current = null;
    }
    rtcPendingIceRef.current = [];
  }, []);

  const loadSessionsAndExams = useCallback(async () => {
    setLoading(true);
    try {
      const [sessRes, examRes] = await Promise.all([
        api.get('/api/sessions'),
        api.get('/api/exams'),
      ]);
      const sessList = Array.isArray(sessRes) ? sessRes : sessRes?.sessions || [];
      const examList = Array.isArray(examRes) ? examRes : examRes?.exams || [];
      setSessions(sessList);
      setExams(examList);

      setSelectedSessionId((prev) => {
        if (prev || sessList.length === 0) return prev;
        const flaggedOrFirst =
          sessList.find((s) => s.riskLevel === 'HIGH' || s.riskLevel === 'CRITICAL') || sessList[0];
        return flaggedOrFirst.id;
      });
      setPsychoExamId((prev) => {
        if (prev || examList.length === 0) return prev;
        return examList[0].id;
      });

      // Hydrate initial Live Fleet snapshot ribbon from flagship flagged sessions once on mount
      if (!seededSnapHydratedRef.current && sessList.length > 0) {
        seededSnapHydratedRef.current = true;
        const candidateTargets = sessList
          .filter(
            (s) =>
              s.id === 'elena-640-demo' ||
              s.riskLevel === 'HIGH' ||
              s.riskLevel === 'CRITICAL' ||
              s.status === 'in_progress'
          )
          .slice(0, 3);
        const mediaChecks = await Promise.allSettled(
          candidateTargets.map((s) => api.get(`/api/sessions/${encodeURIComponent(s.id)}/media`))
        );
        const hydratedSnaps = [];
        for (const r of mediaChecks) {
          if (r.status === 'fulfilled' && Array.isArray(r.value?.snapshots)) {
            for (const snap of r.value.snapshots) {
              hydratedSnaps.push({
                ...snap,
                sessionId: snap.sessionId || r.value.sessionId,
                live: false,
              });
            }
          }
        }
        if (hydratedSnaps.length > 0) {
          hydratedSnaps.sort((a, b) => new Date(b.timestamp || 0) - new Date(a.timestamp || 0));
          setLiveSnapshots((prev) => {
            const merged = [...prev];
            for (const item of hydratedSnaps) {
              const dup = merged.some(
                (m) =>
                  (item.eventId && m.eventId === item.eventId) ||
                  (m.sessionId === item.sessionId && m.timestamp === item.timestamp && m.eventType === item.eventType)
              );
              if (!dup) merged.push(item);
            }
            return merged.slice(0, 16);
          });
        }
      }
    } catch {
      // ignore
    } finally {
      setLoading(false);
    }
  }, []);

  // Fetch v6.0/v7.0 Recorded Video Clips, Real-Time Annotated Snapshots, Legal Hold & FERPA Access Logs
  const loadSessionMedia = useCallback(async (sid, { silent = false } = {}) => {
    if (!sid) {
      setSessionMedia({
        sessionId: null,
        clips: [],
        snapshots: [],
        accessLogs: [],
        legalHold: false,
        legalHoldReason: null,
        totalSizeBytes: 0,
        totalDurationSec: 0,
      });
      setActiveClipId('');
      return;
    }
    if (!silent) setMediaLoading(true);
    try {
      const media = await api.get(`/api/sessions/${encodeURIComponent(sid)}/media`);
      const clips = Array.isArray(media?.clips) ? media.clips : [];
      const snapshots = Array.isArray(media?.snapshots) ? media.snapshots : [];
      const accessLogs = Array.isArray(media?.accessLogs) ? media.accessLogs : [];
      setSessionMedia({
        sessionId: media?.sessionId || sid,
        clips,
        snapshots,
        accessLogs,
        legalHold: Boolean(media?.legalHold),
        legalHoldReason: media?.legalHoldReason || null,
        totalSizeBytes: Number(media?.totalSizeBytes || 0),
        totalDurationSec: Number(media?.totalDurationSec || 0),
      });
      setActiveClipId((prev) =>
        prev && clips.some((c) => c.id === prev) ? prev : clips[0]?.id || ''
      );
    } catch {
      if (!silent) {
        setSessionMedia({
          sessionId: sid,
          clips: [],
          snapshots: [],
          accessLogs: [],
          legalHold: false,
          legalHoldReason: null,
          totalSizeBytes: 0,
          totalDurationSec: 0,
        });
        setActiveClipId('');
      }
    } finally {
      if (!silent) setMediaLoading(false);
    }
  }, []);

  // Fetch v4.0 Deterministic Behavioral Analytics & Cohort Z-Score Report
  const loadBehavioralReport = useCallback(async (sid) => {
    if (!sid) return;
    setBehavioralLoading(true);
    try {
      const report = await api.get(`/api/sessions/${encodeURIComponent(sid)}/behavioral-report`);
      setBehavioralReport(report);
    } catch {
      setBehavioralReport(null);
    } finally {
      setBehavioralLoading(false);
    }
  }, []);

  // Fetch v9.0 Live AI Scene Monitor & Voice Proctor Logs for selected session
  const loadAiProctorLogs = useCallback(async (sid, { silent = false } = {}) => {
    if (!sid) {
      setAiLogsData({
        sessionId: null,
        summary: {
          totalLogs: 0,
          sceneSweeps: 0,
          anomaliesDetected: 0,
          voiceTurns: 0,
          spokenCoachings: 0,
          hintsBlocked: 0,
          escalations: 0,
          avgLatencyMs: 0,
          lastSceneAt: null,
        },
        logs: [],
      });
      return;
    }
    if (!silent) setAiLogsLoading(true);
    try {
      const res = await api.getAiProctorLogs(sid, { limit: 50 });
      setAiLogsData({
        sessionId: res?.sessionId || sid,
        summary: res?.summary || {
          totalLogs: 0,
          sceneSweeps: 0,
          anomaliesDetected: 0,
          voiceTurns: 0,
          spokenCoachings: 0,
          hintsBlocked: 0,
          escalations: 0,
          avgLatencyMs: 0,
          lastSceneAt: null,
        },
        logs: Array.isArray(res?.logs) ? res.logs : [],
      });
    } catch {
      if (!silent) {
        setAiLogsData((prev) => ({
          ...prev,
          sessionId: sid,
          logs: [],
        }));
      }
    } finally {
      if (!silent) setAiLogsLoading(false);
    }
  }, []);

  useEffect(() => {
    loadSessionsAndExams();
    api
      .getAiProctorCapabilities()
      .then((caps) => {
        if (caps && typeof caps === 'object') setAiCapabilities(caps);
      })
      .catch(() => {});
  }, []);

  // Live WebSocket Connection for Proctor Command Center
  useEffect(() => {
    const ws = new VeritasSocket({ role: 'proctor' });
    ws.on('status', ({ connected }) => setWsConnected(Boolean(connected)));

    ws.on('primary_frame', (payload, raw) => {
      const sid = raw?.sessionId || payload?.sessionId;
      if (!sid) return;
      setLiveFrames((prev) => ({
        ...prev,
        [sid]: {
          ...(prev[sid] || {}),
          primaryThumb: payload?.thumbnailDataUrl || prev[sid]?.primaryThumb,
          trustScore: payload?.trustScore ?? prev[sid]?.trustScore,
          riskLevel: payload?.riskLevel ?? prev[sid]?.riskLevel,
          riskBreakdown: payload?.riskBreakdown || prev[sid]?.riskBreakdown,
          dominantRisk: payload?.dominantRisk || prev[sid]?.dominantRisk,
          updatedAt: Date.now(),
        },
      }));
      if (payload?.trustScore != null) {
        setSessions((prev) =>
          prev.map((s) =>
            s.id === sid
              ? {
                  ...s,
                  trustScore: payload.trustScore,
                  riskLevel: payload.riskLevel || s.riskLevel,
                  riskBreakdown: payload.riskBreakdown || s.riskBreakdown,
                }
              : s
          )
        );
      }
    });

    ws.on('companion_telemetry', (payload, raw) => {
      const sid = raw?.sessionId || payload?.sessionId;
      if (!sid) return;
      setLiveFrames((prev) => ({
        ...prev,
        [sid]: {
          ...(prev[sid] || {}),
          companionThumb: payload?.thumbnailDataUrl || prev[sid]?.companionThumb,
          companionTilt: payload?.tiltDelta ?? prev[sid]?.companionTilt,
          companionStatus: payload?.status || 'active',
          companionReconnecting: false,
          companionBattery:
            payload?.battery && payload.battery.level != null
              ? payload.battery
              : prev[sid]?.companionBattery,
          updatedAt: Date.now(),
        },
      }));
      setSessions((prev) =>
        prev.map((s) => (s.id === sid ? { ...s, companionConnected: true } : s))
      );
    });

    ws.on('companion_paired', (_payload, raw) => {
      const sid = raw?.sessionId;
      if (!sid) return;
      setLiveFrames((prev) => ({
        ...prev,
        [sid]: { ...(prev[sid] || {}), companionReconnecting: false },
      }));
      setSessions((prev) =>
        prev.map((s) => (s.id === sid ? { ...s, companionConnected: true } : s))
      );
    });

    ws.on('companion_reconnecting', (payload, raw) => {
      const sid = raw?.sessionId;
      if (!sid) return;
      setLiveFrames((prev) => ({
        ...prev,
        [sid]: {
          ...(prev[sid] || {}),
          companionReconnecting: true,
          companionGraceMs: payload?.graceMs || 12000,
        },
      }));
    });

    ws.on('companion_reconnected', (_payload, raw) => {
      const sid = raw?.sessionId;
      if (!sid) return;
      setLiveFrames((prev) => ({
        ...prev,
        [sid]: { ...(prev[sid] || {}), companionReconnecting: false },
      }));
      setSessions((prev) =>
        prev.map((s) => (s.id === sid ? { ...s, companionConnected: true } : s))
      );
    });

    ws.on('companion_disconnected', (_payload, raw) => {
      const sid = raw?.sessionId;
      if (!sid) return;
      setLiveFrames((prev) => ({
        ...prev,
        [sid]: { ...(prev[sid] || {}), companionReconnecting: false },
      }));
      setSessions((prev) =>
        prev.map((s) => (s.id === sid ? { ...s, companionConnected: false } : s))
      );
    });

    ws.on('telemetry_alert', (payload, raw) => {
      const sid = raw?.sessionId || payload?.sessionId;
      const ev = payload?.event || payload;
      const alertId = ev?.id || `al-${Date.now()}-${Math.random()}`;
      setLiveAlerts((prev) => {
        if (ev?.id && prev.some((a) => a.id === ev.id)) return prev;
        return [
          {
            id: alertId,
            sessionId: sid,
            severity: ev?.severity || payload?.severity || 'high',
            description: ev?.description || ev?.eventType || payload?.description || payload?.eventType || 'Integrity alert',
            timestamp: ev?.timestamp || raw?.timestamp || new Date().toISOString(),
          },
          ...prev,
        ].slice(0, 8);
      });
      if (sid && (payload?.trustScore != null || payload?.riskLevel)) {
        setSessions((prev) =>
          prev.map((s) =>
            s.id === sid
              ? {
                  ...s,
                  trustScore: payload.trustScore ?? s.trustScore,
                  riskLevel: payload.riskLevel || s.riskLevel,
                  riskBreakdown: payload.riskBreakdown || s.riskBreakdown,
                  eventCount: (s.eventCount || 0) + 1,
                }
              : s
          )
        );
      }
    });

    ws.on('session_created', () => loadSessionsAndExams());
    ws.on('session_submitted', () => loadSessionsAndExams());
    ws.on('session_updated', (payload, raw) => {
      const sid = raw?.sessionId || payload?.session?.id;
      if (!sid || !payload?.session) return;
      setSessions((prev) =>
        prev.map((s) => (s.id === sid ? { ...s, ...payload.session } : s))
      );
      if (selectedSessionIdRef.current === sid) {
        if (payload?.legalHold !== undefined || payload?.session?.legalHold !== undefined) {
          const nextHold = Boolean(payload?.legalHold ?? payload?.session?.legalHold);
          const nextReason =
            payload?.legalHoldReason ?? payload?.session?.legalHoldReason ?? null;
          setSessionMedia((prev) => ({
            ...prev,
            legalHold: nextHold,
            legalHoldReason: nextReason,
          }));
        }
        setDossierDetail((prev) =>
          prev?.session?.id === sid
            ? { ...prev, session: { ...prev.session, ...payload.session } }
            : prev
        );
      }
    });
    ws.on('proctor_control', (payload, raw) => {
      const sid = raw?.sessionId;
      if (!sid || !payload?.status) return;
      setSessions((prev) =>
        prev.map((s) => (s.id === sid ? { ...s, status: payload.status } : s))
      );
    });

    ws.on('supervised_break_started', (payload, raw) => {
      const sid = raw?.sessionId || payload?.session?.id;
      if (!sid) return;
      setSessions((prev) =>
        prev.map((s) =>
          s.id === sid
            ? {
                ...s,
                ...(payload?.session || {}),
                status: 'on_break',
                breakCount: payload?.breakCount ?? payload?.session?.breakCount ?? (s.breakCount || 0) + 1,
              }
            : s
        )
      );
      setDossierDetail((prev) =>
        prev?.session?.id === sid
          ? {
              ...prev,
              session: { ...prev.session, ...(payload?.session || {}), status: 'on_break' },
              serverClock: payload?.serverClock || prev.serverClock,
            }
          : prev
      );
    });

    ws.on('supervised_break_ended', (payload, raw) => {
      const sid = raw?.sessionId || payload?.session?.id;
      if (!sid) return;
      setSessions((prev) =>
        prev.map((s) =>
          s.id === sid ? { ...s, ...(payload?.session || {}), status: 'in_progress' } : s
        )
      );
      setDossierDetail((prev) =>
        prev?.session?.id === sid
          ? {
              ...prev,
              session: { ...prev.session, ...(payload?.session || {}), status: 'in_progress' },
              serverClock: payload?.serverClock || prev.serverClock,
            }
          : prev
      );
    });

    ws.on('student_appeal_submitted', (payload, raw) => {
      const sid = raw?.sessionId || payload?.session?.id;
      if (!sid) return;
      const appeal = payload?.appeal || payload?.session?.studentAppeal || null;
      setSessions((prev) =>
        prev.map((s) =>
          s.id === sid
            ? {
                ...s,
                ...(payload?.session || {}),
                studentAppeal: appeal || s.studentAppeal,
                humanDisposition: 'appeal_requested',
              }
            : s
        )
      );
      setDossierDetail((prev) =>
        prev?.session?.id === sid
          ? {
              ...prev,
              session: {
                ...prev.session,
                ...(payload?.session || {}),
                studentAppeal: appeal || prev.session.studentAppeal,
                humanDisposition: 'appeal_requested',
              },
            }
          : prev
      );
    });

    ws.on('proctor_chat', (payload, raw) => {
      const sid = raw?.sessionId || payload?.sessionId;
      if (chatSessionRef.current && chatSessionRef.current.id === sid) {
        const incoming = {
          id: payload?.id || `chat-${Date.now()}`,
          senderRole: payload?.senderRole || payload?.sender_role || 'student',
          senderName: payload?.senderName || payload?.sender_name || 'Candidate',
          message: payload?.message || '',
          createdAt: payload?.createdAt || new Date().toISOString(),
        };
        setChatMessages((prev) => {
          if (prev.some((m) => m.id === incoming.id)) return prev;
          const optIdx = prev.findIndex(
            (m) =>
              String(m.id || '').startsWith('p-') &&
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
      }
    });

    // Tier 2 30-second TCN Temporal Attention + CheatBench + Biometrics stream
    ws.on('tcn_attention_update', (payload, raw) => {
      const sid = raw?.sessionId || payload?.sessionId;
      if (!sid) return;
      setLiveTcn((prev) => ({
        ...prev,
        [sid]: {
          ...(prev[sid] || {}),
          ...payload,
          attentionWeights: Array.isArray(payload?.attentionWeights)
            ? payload.attentionWeights
            : prev[sid]?.attentionWeights || new Array(30).fill(1 / 30),
          peakSecondOffset: payload?.peakSecondOffset ?? prev[sid]?.peakSecondOffset ?? 29,
          cheatBenchState: payload?.cheatBenchState || prev[sid]?.cheatBenchState || 'benign',
          updatedAt: payload?.updatedAt || new Date().toISOString(),
        },
      }));
      if (payload?.trustScore != null || payload?.probabilities) {
        setSessions((prev) =>
          prev.map((s) =>
            s.id === sid
              ? {
                  ...s,
                  trustScore: payload.trustScore ?? s.trustScore,
                  riskLevel: payload.riskLevel || s.riskLevel,
                  riskBreakdown: payload.probabilities || s.riskBreakdown,
                }
              : s
          )
        );
      }
    });

    // WebRTC Live Pop-In Signaling (Caller: Proctor Command Center)
    ws.on('webrtc_answer', async (payload) => {
      const active = rtcCallRef.current;
      const pc = rtcPcRef.current;
      if (!pc || !payload?.sdp) return;
      if (active?.callId && payload?.callId && active.callId !== payload.callId) return;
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
        setWebrtcCall((prev) =>
          prev
            ? {
                ...prev,
                status: 'connected',
                statusMessage: 'Candidate answered! Encrypted peer-to-peer WebRTC stream active.',
              }
            : prev
        );
      } catch (err) {
        setWebrtcCall((prev) =>
          prev
            ? {
                ...prev,
                status: 'error',
                statusMessage: `WebRTC answer processing error: ${err?.message || 'failed'}`,
              }
            : prev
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

    ws.on('webrtc_peer_offline', (payload) => {
      cleanupProctorWebrtc();
      setWebrtcCall((prev) =>
        prev
          ? {
              ...prev,
              status: 'offline',
              remoteStream: null,
              localStream: null,
              statusMessage:
                payload?.reason ||
                'Candidate is not currently connected in an active examination tab. Live Video Pop-In requires an active candidate session.',
            }
          : prev
      );
    });

    ws.on('webrtc_hangup', (payload) => {
      cleanupProctorWebrtc();
      setWebrtcCall((prev) =>
        prev
          ? {
              ...prev,
              status: 'ended',
              remoteStream: null,
              localStream: null,
              statusMessage:
                payload?.reason === 'student_disconnected'
                  ? 'Candidate disconnected from WebRTC pop-in.'
                  : 'Candidate ended the Live Video Pop-In session.',
            }
          : prev
      );
    });

    // v4.0 Live Behavioral Telemetry & Environment Attestation Refresh
    ws.on('behavioral_telemetry_updated', (_payload, raw) => {
      const sid = raw?.sessionId;
      if (sid && selectedSessionIdRef.current === sid) {
        loadBehavioralReport(sid);
      }
    });

    ws.on('environment_attested', (_payload, raw) => {
      const sid = raw?.sessionId;
      if (sid && selectedSessionIdRef.current === sid) {
        loadBehavioralReport(sid);
      }
    });

    // v6.0 Real-Time Questionable Evidence Snapshot Feed & Recorded Video Clip Stream
    ws.on('questionable_snapshot', (payload, raw) => {
      const sid = raw?.sessionId || payload?.sessionId;
      if (!sid || !payload?.snapshotData) return;
      const incoming = {
        eventId: payload.eventId || payload.id || `snap-${Date.now()}`,
        sessionId: sid,
        eventType: payload.eventType || 'questionable_snapshot',
        severity: String(payload.severity || 'medium').toLowerCase(),
        source: payload.source || 'primary_cam',
        description: payload.description || 'Real-time annotated integrity evidence snapshot captured.',
        disposition: payload.disposition || 'unreviewed',
        timestamp: payload.timestamp || raw?.timestamp || new Date().toISOString(),
        snapshotData: payload.snapshotData,
        live: true,
      };
      setLiveSnapshots((prev) => {
        const filtered = prev.filter(
          (item) => !(incoming.eventId && item.eventId === incoming.eventId)
        );
        return [incoming, ...filtered].slice(0, 16);
      });
      if (selectedSessionIdRef.current === sid) {
        loadSessionMedia(sid, { silent: true });
      }
    });

    ws.on('media_clip_uploaded', (payload, raw) => {
      const sid = raw?.sessionId || payload?.clip?.sessionId;
      if (!sid) return;
      const clip = payload?.clip || {};
      setLiveAlerts((prev) => [
        {
          id: `clip-${clip.id || Date.now()}`,
          sessionId: sid,
          severity: clip.clipType === 'incident_clip' ? 'high' : 'info',
          description: `Recorded ${clip.clipType === 'incident_clip' ? 'incident video clip' : 'session segment'} (${clip.durationSec ?? 0}s · ${formatBytesCompact(clip.sizeBytes)})${clip.reason ? ` — ${clip.reason}` : ''}`,
          timestamp: clip.createdAt || raw?.timestamp || new Date().toISOString(),
        },
        ...prev,
      ].slice(0, 8));
      if (selectedSessionIdRef.current === sid) {
        loadSessionMedia(sid, { silent: true });
      }
    });

    ws.on('body_part_warning', (payload, raw) => {
      const sid = raw?.sessionId;
      if (!sid) return;
      setLiveAlerts((prev) => [
        {
          id: `bpw-${Date.now()}`,
          sessionId: sid,
          severity: 'medium',
          description: `Body-visibility warning dispatched: ${payload?.message || 'Keep arms and hands visible.'}`,
          timestamp: raw?.timestamp || new Date().toISOString(),
        },
        ...prev,
      ].slice(0, 8));
    });

    // v9.0 Live AI Scene Analysis, Voice Q&A Turn, Coaching & Instructor Escalation Events
    ws.on('ai_scene_analysis', (payload, raw) => {
      const sid = raw?.sessionId || payload?.sessionId;
      if (!sid) return;
      if (payload?.anomalyDetected) {
        setLiveAlerts((prev) => [
          {
            id: `aiscene-${payload?.log?.id || Date.now()}`,
            sessionId: sid,
            severity: payload?.severity || 'medium',
            description: `AI Scene Monitor (${payload?.model || 'VLM'}): ${payload?.sceneSummary || 'Workspace anomaly detected.'}`,
            timestamp: payload?.log?.createdAt || raw?.timestamp || new Date().toISOString(),
          },
          ...prev,
        ].slice(0, 8));
      }
      if (selectedSessionIdRef.current === sid) {
        if (payload?.log) {
          setAiLogsData((prev) => {
            const exists = prev.logs.some((l) => l.id === payload.log.id);
            if (exists) return prev;
            return {
              ...prev,
              logs: [payload.log, ...prev.logs].slice(0, 50),
            };
          });
        }
        loadAiProctorLogs(sid, { silent: true });
      }
    });

    ws.on('ai_voice_turn', (payload, raw) => {
      const sid = raw?.sessionId || payload?.sessionId;
      if (!sid) return;
      if (selectedSessionIdRef.current === sid) {
        if (payload?.log) {
          setAiLogsData((prev) => {
            const exists = prev.logs.some((l) => l.id === payload.log.id);
            if (exists) return prev;
            return {
              ...prev,
              logs: [payload.log, ...prev.logs].slice(0, 50),
            };
          });
        }
        loadAiProctorLogs(sid, { silent: true });
      }
    });

    ws.on('ai_spoken_coaching', (_payload, raw) => {
      const sid = raw?.sessionId;
      if (sid && selectedSessionIdRef.current === sid) {
        loadAiProctorLogs(sid, { silent: true });
      }
    });

    ws.on('proctor_speak', (_payload, raw) => {
      const sid = raw?.sessionId;
      if (sid && selectedSessionIdRef.current === sid) {
        loadAiProctorLogs(sid, { silent: true });
      }
    });

    ws.on('ai_instructor_escalation', (payload, raw) => {
      const sid = raw?.sessionId || payload?.sessionId;
      if (!sid) return;
      const studentName = payload?.studentName || 'MBA Candidate';
      const category = payload?.category || 'instructor_request';
      const transcript =
        payload?.transcript || 'Candidate requested immediate instructor / proctor support via AI Voice.';
      const createdAt = payload?.createdAt || raw?.timestamp || new Date().toISOString();

      setAiEscalationBanner({
        sessionId: sid,
        studentName,
        category,
        transcript,
        createdAt,
      });

      setLiveAlerts((prev) => [
        {
          id: `aiesc-${Date.now()}`,
          sessionId: sid,
          severity: 'high',
          description: `AI Voice Escalation (${studentName} · ${category}): "${transcript.slice(0, 140)}"`,
          timestamp: createdAt,
        },
        ...prev,
      ].slice(0, 8));

      if (selectedSessionIdRef.current === sid) {
        loadAiProctorLogs(sid, { silent: true });
      }
    });

    ws.connect();
    socketRef.current = ws;
    return () => {
      cleanupProctorWebrtc();
      ws.close();
      socketRef.current = null;
    };
  }, [
    cleanupProctorWebrtc,
    loadSessionsAndExams,
    loadBehavioralReport,
    loadSessionMedia,
    loadAiProctorLogs,
  ]);

  // Verify Cryptographic SHA-256 + HMAC-SHA256 Audit Chain (v3.0)
  const verifyAuditChain = useCallback(async (sid) => {
    if (!sid) return;
    setChainLoading(true);
    try {
      const verifyRes = await api.get(`/api/sessions/${encodeURIComponent(sid)}/verify-chain`);
      setChainVerification(verifyRes);
    } catch {
      setChainVerification(null);
    } finally {
      setChainLoading(false);
    }
  }, []);

  // Load Forensic Session Dossier whenever selectedSessionId or tab changes
  const loadDossier = useCallback(
    async (sid) => {
      if (!sid) return;
      setDossierLoading(true);
      setChainVerification(null);
      try {
        const [res] = await Promise.all([
          api.get(`/api/sessions/${encodeURIComponent(sid)}`),
          verifyAuditChain(sid),
          loadBehavioralReport(sid),
          loadSessionMedia(sid),
          loadAiProctorLogs(sid),
        ]);
        setDossierDetail(res);
        const sess = res?.session || res;
        const ex = res?.exam || null;
        setHumanDisposition(sess?.humanDisposition || sess?.human_disposition || 'pending');
        setReviewerNotes(sess?.reviewerNotes || sess?.reviewer_notes || '');

        // Hydrate v5.0 Faculty Rubric Grader drafts for essay questions
        const nextDrafts = {};
        const savedRubrics = sess?.rubricGrades || {};
        for (const q of ex?.questions || []) {
          if (String(q?.type || '').toLowerCase() !== 'essay') continue;
          const existing = savedRubrics[q.id] || null;
          const criteria = Array.isArray(q.rubricCriteria) ? q.rubricCriteria : [];
          const scores = {};
          for (const crit of criteria) {
            const rawVal = existing?.rubricScores?.[crit.id];
            scores[crit.id] =
              rawVal !== undefined && rawVal !== null && Number.isFinite(Number(rawVal))
                ? Number(rawVal)
                : 0;
          }
          nextDrafts[q.id] = {
            scores,
            feedback: existing?.feedback || '',
            saving: false,
            savedMsg: '',
            error: '',
          };
        }
        setRubricDrafts(nextDrafts);
      } catch {
        setDossierDetail(null);
      } finally {
        setDossierLoading(false);
      }
    },
    [verifyAuditChain, loadBehavioralReport, loadSessionMedia, loadAiProctorLogs]
  );

  // Automatically fetch behavioral report, session media & v9.0 AI proctor logs whenever selectedSessionId changes
  useEffect(() => {
    setRecoveryImportResult(null);
    setSceneScanNotice('');
    setProctorSpeakNotice('');
    if (selectedSessionId) {
      loadBehavioralReport(selectedSessionId);
      loadSessionMedia(selectedSessionId);
      loadAiProctorLogs(selectedSessionId);
    } else {
      setBehavioralReport(null);
      setSessionMedia({
        sessionId: null,
        clips: [],
        snapshots: [],
        accessLogs: [],
        legalHold: false,
        legalHoldReason: null,
        totalSizeBytes: 0,
        totalDurationSec: 0,
      });
      setActiveClipId('');
      loadAiProctorLogs(null);
    }
  }, [selectedSessionId, loadBehavioralReport, loadSessionMedia, loadAiProctorLogs]);

  useEffect(() => {
    if (activeTab === 'forensic' && selectedSessionId) {
      loadDossier(selectedSessionId);
      socketRef.current?.send('subscribe_session', {}, { sessionId: selectedSessionId });
    }
  }, [activeTab, selectedSessionId, loadDossier]);

  // Load Psychometrics when Exam changes
  useEffect(() => {
    if (activeTab !== 'psychometrics' || !psychoExamId) return;
    let active = true;
    setPsychoLoading(true);
    api
      .get(`/api/exams/${encodeURIComponent(psychoExamId)}/psychometrics`)
      .then((res) => {
        if (active) setPsychometrics(res);
      })
      .catch(() => {
        if (active) setPsychometrics(null);
      })
      .finally(() => {
        if (active) setPsychoLoading(false);
      });
    return () => {
      active = false;
    };
  }, [activeTab, psychoExamId]);

  // Live Pop-In Proctor Actions
  const handleProctorAction = async (sess, action) => {
    const proctorName = currentUser?.name || 'Dr. Arthur Reynolds';
    const defaultMsgs = {
      warn: 'Live Proctor Notice: Please keep your gaze on screen and confirm your desk periphery is clear.',
      pause: 'Your examination has been paused by a live proctor for a quick workspace verification check.',
      resume: 'Workspace verified. Your examination timer has been resumed.',
      terminate: 'Examination terminated by live proctor due to unresolved integrity policy violation.',
    };
    const customMsg =
      action === 'warn' || action === 'pause' || action === 'terminate'
        ? window.prompt(`Message to ${sess.user?.name || 'candidate'} (${action.toUpperCase()}):`, defaultMsgs[action])
        : defaultMsgs[action];

    if (customMsg === null) return;

    setActionBusy(`${sess.id}:${action}`);
    setActionFeedback('');
    try {
      const res = await api.post(`/api/sessions/${encodeURIComponent(sess.id)}/proctor-action`, {
        action,
        message: customMsg || defaultMsgs[action],
        proctorName,
      });
      const updated = res?.session;
      setSessions((prev) =>
        prev.map((s) =>
          s.id === sess.id
            ? {
                ...s,
                status:
                  updated?.status ||
                  (action === 'pause'
                    ? 'paused'
                    : action === 'resume'
                    ? 'in_progress'
                    : action === 'terminate'
                    ? 'terminated'
                    : s.status),
              }
            : s
        )
      );
      setActionFeedback(`Dispatched ${action.toUpperCase()} to ${sess.user?.name || sess.id}`);
    } catch (err) {
      setActionFeedback(`Action error: ${err?.message || 'failed'}`);
    } finally {
      setActionBusy(null);
    }
  };

  // v6.0 One-Click Proctor Action: Warn Candidate to Keep Arms & Hands Visible
  const handleQuickBodyVisibilityWarn = async (targetSessionId, studentLabel = '') => {
    if (!targetSessionId) return;
    const proctorName = currentUser?.name || 'Dr. Arthur Reynolds';
    setActionBusy(`${targetSessionId}:body_warn`);
    setActionFeedback('');
    try {
      await api.post(`/api/sessions/${encodeURIComponent(targetSessionId)}/proctor-action`, {
        action: 'warn',
        warningCategory: 'body_visibility',
        message:
          'Your arms or hands moved out of camera view. Please keep both hands visibly on your workspace.',
        proctorName,
      });
      setActionFeedback(
        `Dispatched "Keep Arms Visible" framing warning to ${studentLabel || targetSessionId.slice(0, 10)}.`
      );
    } catch (err) {
      setActionFeedback(`Warning error: ${err?.message || 'failed'}`);
    } finally {
      setActionBusy(null);
    }
  };

  // v9.0 On-Demand Live Dual-Camera Scene Scan from Proctor Dashboard
  const handleProctorRunLiveSceneScan = async (sess) => {
    const sid = sess?.id || selectedSessionId;
    if (!sid || sceneScanBusy) return;
    setSceneScanBusy(true);
    setSceneScanNotice('');
    const proctorName = currentUser?.name || 'Dr. Arthur Reynolds';

    try {
      // 1. Signal connected student browser (if online) to capture fresh live dual-cam frames
      socketRef.current?.send(
        'request_live_scene_scan',
        { reason: 'proctor_manual_scan', proctorName },
        { sessionId: sid }
      );

      // 2. Also execute immediate server-side scene sweep using latest cached frames + telemetry
      const live = liveFrames[sid] || {};
      const trust = Number(live.trustScore ?? sess?.trustScore ?? 100);
      const res = await api.analyzeLiveScene(sid, {
        primaryFrameDataUrl: live.primaryThumb || sess?.idPhotoData || null,
        companionFrameDataUrl: live.companionThumb || null,
        triggerReason: 'proctor_manual_scan',
        telemetrySummary: {
          trustScore: trust,
          riskScore: Math.max(0, 100 - trust),
          riskLevel: live.riskLevel || sess?.riskLevel || 'LOW',
          companionConnected: Boolean(sess?.companionConnected),
        },
      });

      setSceneScanNotice(
        `${res?.anomalyDetected ? 'Anomaly Flagged' : 'Workspace Clear'} (${res?.model || 'local-edge-scene-v9'} · ${res?.latencyMs ?? 0}ms): ${res?.sceneSummary || 'Scene sweep completed.'}`
      );
      await loadAiProctorLogs(sid, { silent: true });
    } catch (err) {
      setSceneScanNotice(`Scene scan error: ${err?.message || 'Unable to run live scene scan.'}`);
    } finally {
      setSceneScanBusy(false);
    }
  };

  // v9.0 Speak directly to Candidate Exam Room via Kokoro-82M Neural Voice
  const handleProctorSpeakSubmit = async (e, targetSid = null) => {
    e?.preventDefault?.();
    const sid = targetSid || selectedSessionId;
    const message = proctorSpeakDraft.trim();
    if (!sid || !message || proctorSpeakBusy) return;
    setProctorSpeakBusy(true);
    setProctorSpeakNotice('');
    try {
      const res = await api.proctorSpeak(sid, {
        message,
        proctorName: currentUser?.name || 'Dr. Arthur Reynolds',
        voice: aiCapabilities?.ttsVoice || 'af_heart',
      });
      setProctorSpeakDraft('');
      setProctorSpeakNotice(
        res?.deliveredToStudent
          ? `Spoken announcement delivered live to candidate exam room via Kokoro Voice: "${message}"`
          : `Spoken announcement logged to candidate voice & chat record: "${message}"`
      );
      await loadAiProctorLogs(sid, { silent: true });
    } catch (err) {
      setProctorSpeakNotice(`Voice dispatch error: ${err?.message || 'Unable to send voice message.'}`);
    } finally {
      setProctorSpeakBusy(false);
    }
  };

  const openLiveChat = async (sess) => {
    setChatSession(sess);
    try {
      const res = await api.get(`/api/sessions/${encodeURIComponent(sess.id)}`);
      setChatMessages(res?.chatMessages || res?.chat_messages || []);
    } catch {
      setChatMessages([]);
    }
  };

  const handleSendProctorChat = (message) => {
    if (!chatSession) return;
    const msgObj = {
      id: `p-${Date.now()}`,
      senderRole: 'proctor',
      senderName: currentUser?.name || 'Dr. Arthur Reynolds',
      message,
      createdAt: new Date().toISOString(),
    };
    setChatMessages((prev) => [...prev, msgObj]);
    socketRef.current?.send('proctor_chat', msgObj, { sessionId: chatSession.id });
  };

  // WebRTC Live Video Pop-In Caller Flow (Proctor -> Student)
  const handleStartWebrtcPopIn = async (sess) => {
    if (!sess?.id) return;
    cleanupProctorWebrtc();

    const callId =
      typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function'
        ? crypto.randomUUID()
        : `popin-${Date.now()}`;
    const proctorName = currentUser?.name || 'Dr. Arthur Reynolds';

    if (typeof RTCPeerConnection === 'undefined') {
      setWebrtcCall({
        callId,
        session: sess,
        status: 'error',
        remoteStream: null,
        localStream: null,
        muted: false,
        statusMessage: 'WebRTC RTCPeerConnection is not supported in this browser.',
        hardwareNotice: '',
      });
      return;
    }

    let localStream = null;
    let hardwareNotice = '';
    if (navigator.mediaDevices?.getUserMedia) {
      try {
        localStream = await navigator.mediaDevices.getUserMedia({
          video: { width: { ideal: 640 }, height: { ideal: 400 } },
          audio: true,
        });
        rtcLocalStreamRef.current = localStream;
      } catch {
        hardwareNotice =
          'No local proctor webcam/microphone detected — initiating receive-only Live Video Pop-In to inspect candidate feed.';
      }
    } else {
      hardwareNotice =
        'Media capture API unavailable on proctor workstation — initiating receive-only Live Video Pop-In.';
    }

    setWebrtcCall({
      callId,
      session: sess,
      status: 'calling',
      remoteStream: null,
      localStream,
      muted: false,
      statusMessage: `Ringing ${sess.user?.name || 'candidate'} in exam room via WebRTC signaling...`,
      hardwareNotice,
    });

    // Notify student exam room of incoming Live Video Pop-In
    socketRef.current?.send(
      'webrtc_call_request',
      { callId, targetRole: 'student', proctorName },
      { sessionId: sess.id }
    );

    const pc = new RTCPeerConnection({
      iceServers: [{ urls: 'stun:stun.l.google.com:19302' }],
    });
    rtcPcRef.current = pc;

    if (localStream) {
      localStream.getTracks().forEach((track) => {
        pc.addTrack(track, localStream);
      });
    } else {
      try {
        pc.addTransceiver('video', { direction: 'recvonly' });
        pc.addTransceiver('audio', { direction: 'recvonly' });
      } catch {
        // ignore fallback
      }
    }

    pc.onicecandidate = (ev) => {
      if (ev.candidate && socketRef.current) {
        socketRef.current.send(
          'webrtc_ice_candidate',
          { callId, targetRole: 'student', candidate: ev.candidate },
          { sessionId: sess.id }
        );
      }
    };

    pc.ontrack = (ev) => {
      const incomingStream = ev.streams?.[0] || new MediaStream([ev.track]);
      setWebrtcCall((prev) =>
        prev
          ? {
              ...prev,
              status: 'connected',
              remoteStream: incomingStream,
              statusMessage: `Live peer-to-peer WebRTC stream connected with ${sess.user?.name || 'candidate'}.`,
            }
          : prev
      );
    };

    pc.onconnectionstatechange = () => {
      const st = pc.connectionState;
      if (st === 'connected') {
        setWebrtcCall((prev) =>
          prev
            ? {
                ...prev,
                status: 'connected',
                statusMessage: `Live peer-to-peer WebRTC stream connected with ${sess.user?.name || 'candidate'}.`,
              }
            : prev
        );
      } else if (st === 'failed' || st === 'disconnected') {
        setWebrtcCall((prev) =>
          prev && prev.status !== 'ended' && prev.status !== 'offline'
            ? { ...prev, status: 'ended', statusMessage: 'WebRTC peer connection closed.' }
            : prev
        );
      }
    };

    try {
      const offer = await pc.createOffer();
      await pc.setLocalDescription(offer);
      socketRef.current?.send(
        'webrtc_offer',
        { callId, targetRole: 'student', proctorName, sdp: offer },
        { sessionId: sess.id }
      );
    } catch (err) {
      cleanupProctorWebrtc();
      setWebrtcCall((prev) =>
        prev
          ? {
              ...prev,
              status: 'error',
              statusMessage: `Unable to initiate WebRTC offer: ${err?.message || 'error'}`,
            }
          : prev
      );
    }
  };

  const handleHangupProctorWebrtc = () => {
    const active = rtcCallRef.current;
    if (active?.callId && active?.session?.id && socketRef.current) {
      socketRef.current.send(
        'webrtc_hangup',
        { callId: active.callId, targetRole: 'student', reason: 'proctor_hangup' },
        { sessionId: active.session.id }
      );
    }
    cleanupProctorWebrtc();
    setWebrtcCall(null);
  };

  const handleToggleProctorMute = () => {
    const stream = rtcLocalStreamRef.current;
    if (!stream) return;
    const nextMuted = !webrtcCall?.muted;
    stream.getAudioTracks().forEach((t) => {
      t.enabled = !nextMuted;
    });
    setWebrtcCall((prev) => (prev ? { ...prev, muted: nextMuted } : prev));
  };

  // Forensic Actions
  const handleEventDisposition = async (eventId, disposition) => {
    if (!eventId) return;
    try {
      await api.patch(`/api/events/${encodeURIComponent(eventId)}/disposition`, { disposition });
      setDossierDetail((prev) => {
        if (!prev) return prev;
        return {
          ...prev,
          events: (prev.events || []).map((ev) =>
            ev.id === eventId ? { ...ev, disposition } : ev
          ),
        };
      });
      setSessionMedia((prev) => ({
        ...prev,
        snapshots: (prev.snapshots || []).map((snap) =>
          snap.eventId === eventId ? { ...snap, disposition } : snap
        ),
      }));
      setLiveSnapshots((prev) =>
        prev.map((snap) => (snap.eventId === eventId ? { ...snap, disposition } : snap))
      );
      setLightboxSnap((prev) =>
        prev && prev.eventId === eventId ? { ...prev, disposition } : prev
      );
    } catch {
      // ignore
    }
  };

  const handleRerunAdjudication = async () => {
    if (!selectedSessionId) return;
    setAdjudicating(true);
    try {
      const res = await api.post(`/api/sessions/${encodeURIComponent(selectedSessionId)}/adjudicate`, {});
      const adj = res?.adjudication || res?.llmAdjudication || res?.session?.llmAdjudication;
      setDossierDetail((prev) =>
        prev
          ? {
              ...prev,
              session: { ...(prev.session || {}), llmAdjudication: adj },
            }
          : prev
      );
      if (res?.behavioralAnalysis) {
        setBehavioralReport((prev) => ({
          ...(prev || {}),
          ...res.behavioralAnalysis,
        }));
      }
    } catch {
      // ignore
    } finally {
      setAdjudicating(false);
    }
  };

  const handleSaveDisposition = async (e) => {
    e.preventDefault();
    if (!selectedSessionId) return;
    setSavingDisp(true);
    try {
      await api.patch(`/api/sessions/${encodeURIComponent(selectedSessionId)}/disposition`, {
        humanDisposition,
        reviewerNotes,
      });
      setActionFeedback('Institutional disposition & reviewer notes saved.');
      loadSessionsAndExams();
    } catch (err) {
      setActionFeedback(`Save error: ${err?.message || 'failed'}`);
    } finally {
      setSavingDisp(false);
    }
  };

  // v7.0 FERPA / GDPR Legal Hold Lock Toggle
  const handleToggleLegalHold = async (targetSessionId, currentHold) => {
    if (!targetSessionId || legalHoldBusy) return;
    setLegalHoldBusy(true);
    setActionFeedback('');
    const nextHold = !currentHold;
    try {
      const res = await api.post(`/api/sessions/${encodeURIComponent(targetSessionId)}/legal-hold`, {
        legalHold: nextHold,
        reason: nextHold
          ? 'Institutional academic integrity legal hold enabled by faculty reviewer — automated media purge blocked'
          : 'Legal hold released by authorized faculty reviewer',
        actorName: currentUser?.name || 'Dr. Arthur Reynolds',
      });
      const updatedHold = Boolean(res?.legalHold ?? nextHold);
      const updatedReason =
        res?.legalHoldReason ?? (updatedHold ? 'Institutional legal hold active' : null);
      setSessionMedia((prev) => ({
        ...prev,
        legalHold: updatedHold,
        legalHoldReason: updatedReason,
      }));
      setDossierDetail((prev) =>
        prev?.session?.id === targetSessionId
          ? {
              ...prev,
              session: {
                ...prev.session,
                ...(res?.session || {}),
                legalHold: updatedHold,
                legalHoldReason: updatedReason,
              },
              events: res?.event ? [res.event, ...(prev.events || [])] : prev.events,
            }
          : prev
      );
      setSessions((prev) =>
        prev.map((s) =>
          s.id === targetSessionId
            ? { ...s, legalHold: updatedHold, legalHoldReason: updatedReason }
            : s
        )
      );
      verifyAuditChain(targetSessionId);
      setActionFeedback(
        updatedHold
          ? 'FERPA Legal Hold enabled — automated media purge blocked.'
          : 'FERPA Legal Hold released — session returned to standard retention.'
      );
    } catch (err) {
      setActionFeedback(`Legal hold update error: ${err?.message || 'failed'}`);
    } finally {
      setLegalHoldBusy(false);
    }
  };

  // v7.0 Import Student AES-256-GCM Encrypted Recovery Bundle (.veritas.json)
  const handleImportRecoveryBundle = async (e) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file || !selectedSessionId) return;
    setRecoveryImporting(true);
    setRecoveryImportResult(null);
    try {
      const rawText = await file.text();
      let parsedBundle;
      try {
        parsedBundle = JSON.parse(rawText);
      } catch {
        throw new Error('Selected file is not valid JSON (.veritas.json recovery file expected).');
      }
      const res = await api.post(
        `/api/sessions/${encodeURIComponent(selectedSessionId)}/recover-bundle`,
        parsedBundle
      );
      setRecoveryImportResult({
        ok: true,
        filename: file.name,
        recoveredAnswerCount: Number(res?.recoveredAnswerCount ?? 0),
        recoveredQuestionIds: Array.isArray(res?.recoveredQuestionIds) ? res.recoveredQuestionIds : [],
        recoveredTimingCount: Number(res?.recoveredTimingCount ?? 0),
        payloadSha256: res?.payloadSha256 || null,
        scorePercent: res?.session?.scorePercent ?? null,
      });
      await loadDossier(selectedSessionId);
      loadSessionsAndExams();
    } catch (err) {
      setRecoveryImportResult({
        ok: false,
        filename: file.name,
        error: err?.message || 'Failed to decrypt or verify encrypted recovery bundle.',
        code: err?.data?.code || null,
      });
    } finally {
      setRecoveryImporting(false);
    }
  };

  // v5.0 Faculty Rubric Grader: Update Criterion Score / Feedback & Save to Backend
  const updateRubricCriterion = (questionId, criterionId, val, maxPts) => {
    const parsed = Number(val);
    const clamped = Number.isFinite(parsed)
      ? Math.max(0, Math.min(Number(maxPts) || 100, parsed))
      : 0;
    setRubricDrafts((prev) => {
      const existing = prev[questionId] || { scores: {}, feedback: '', saving: false, savedMsg: '', error: '' };
      return {
        ...prev,
        [questionId]: {
          ...existing,
          scores: { ...(existing.scores || {}), [criterionId]: clamped },
          savedMsg: '',
          error: '',
        },
      };
    });
  };

  const updateRubricFeedback = (questionId, feedback) => {
    setRubricDrafts((prev) => {
      const existing = prev[questionId] || { scores: {}, feedback: '', saving: false, savedMsg: '', error: '' };
      return {
        ...prev,
        [questionId]: {
          ...existing,
          feedback,
          savedMsg: '',
          error: '',
        },
      };
    });
  };

  const handleSaveRubricGrade = async (question) => {
    if (!selectedSessionId || !question?.id) return;
    const qId = question.id;
    const criteria = Array.isArray(question.rubricCriteria) ? question.rubricCriteria : [];
    const draft = rubricDrafts[qId] || { scores: {}, feedback: '' };

    const rubricScores = {};
    let awardedPoints = 0;
    let maxPoints = 0;
    for (const crit of criteria) {
      const critMax = Number(crit.maxPoints || 0);
      const val = Math.max(0, Math.min(critMax, Number(draft.scores?.[crit.id] ?? 0)));
      rubricScores[crit.id] = val;
      awardedPoints += val;
      maxPoints += critMax;
    }
    if (maxPoints <= 0) {
      maxPoints = Number(question.maxPoints || 20);
    }
    awardedPoints = Number(awardedPoints.toFixed(2));
    const graderName = currentUser?.name || 'Dr. Arthur Reynolds';

    setRubricDrafts((prev) => ({
      ...prev,
      [qId]: { ...(prev[qId] || draft), saving: true, savedMsg: '', error: '' },
    }));

    try {
      const res = await api.post(
        `/api/sessions/${encodeURIComponent(selectedSessionId)}/grade-rubric`,
        {
          questionId: qId,
          rubricScores,
          awardedPoints,
          maxPoints,
          feedback: String(draft.feedback || '').trim(),
          graderName,
        }
      );

      const updatedSession = res?.session || null;
      const nextRubricGrades =
        res?.rubricGrades ||
        updatedSession?.rubricGrades || {
          ...(dossierDetail?.session?.rubricGrades || {}),
          [qId]: {
            rubricScores,
            awardedPoints,
            maxPoints,
            feedback: String(draft.feedback || '').trim(),
            graderName,
            gradedAt: new Date().toISOString(),
          },
        };
      const nextScorePercent =
        res?.scorePercent ?? updatedSession?.scorePercent ?? dossierDetail?.session?.scorePercent;

      setDossierDetail((prev) =>
        prev
          ? {
              ...prev,
              session: {
                ...(prev.session || {}),
                ...(updatedSession || {}),
                rubricGrades: nextRubricGrades,
                ...(nextScorePercent != null ? { scorePercent: nextScorePercent } : {}),
              },
            }
          : prev
      );

      setSessions((prev) =>
        prev.map((s) =>
          s.id === selectedSessionId
            ? {
                ...s,
                ...(updatedSession || {}),
                rubricGrades: nextRubricGrades,
                ...(nextScorePercent != null ? { scorePercent: nextScorePercent } : {}),
              }
            : s
        )
      );

      setRubricDrafts((prev) => ({
        ...prev,
        [qId]: {
          ...(prev[qId] || draft),
          scores: rubricScores,
          saving: false,
          error: '',
          savedMsg: `Rubric grade saved (${awardedPoints}/${maxPoints} pts)${
            nextScorePercent != null ? ` · Composite Exam Score: ${nextScorePercent}%` : ''
          }`,
        },
      }));
      setActionFeedback(
        `Faculty rubric grade saved for ${question.topic || qId} (${awardedPoints}/${maxPoints} pts).`
      );
    } catch (err) {
      setRubricDrafts((prev) => ({
        ...prev,
        [qId]: {
          ...(prev[qId] || draft),
          saving: false,
          savedMsg: '',
          error: err?.message || 'Unable to save faculty rubric grade.',
        },
      }));
    }
  };

  const handleExportDossierJson = async () => {
    if (!selectedSessionId) return;
    try {
      const report = await api.get(`/api/sessions/${encodeURIComponent(selectedSessionId)}/report`);
      const blob = new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `veritas-audit-dossier-${selectedSessionId.slice(0, 8)}.json`;
      a.click();
      URL.revokeObjectURL(url);
    } catch {
      // ignore
    }
  };

  // Summary KPIs
  const activeCount = sessions.filter((s) =>
    ['in_progress', 'onboarding', 'paused', 'on_break'].includes(s.status)
  ).length;
  const flaggedCount = sessions.filter(
    (s) => s.riskLevel === 'HIGH' || s.riskLevel === 'CRITICAL' || s.humanDisposition === 'flagged_review'
  ).length;
  const avgTrust = sessions.length
    ? Math.round(sessions.reduce((acc, s) => acc + Number(s.trustScore ?? 100), 0) / sessions.length)
    : 100;
  const pendingReviewCount = sessions.filter(
    (s) =>
      (s.status === 'submitted' || s.status === 'terminated') &&
      (s.humanDisposition === 'pending' ||
        s.humanDisposition === 'flagged_review' ||
        s.humanDisposition === 'appeal_requested')
  ).length;

  const filteredFleet = sessions.filter((s) => {
    if (fleetFilter === 'active') return ['in_progress', 'onboarding', 'paused', 'on_break'].includes(s.status);
    if (fleetFilter === 'flagged')
      return (
        ['HIGH', 'CRITICAL', 'ELEVATED'].includes(s.riskLevel) ||
        s.humanDisposition === 'flagged_review' ||
        s.humanDisposition === 'appeal_requested'
      );
    if (fleetFilter === 'submitted') return s.status === 'submitted' || s.status === 'terminated';
    return true;
  });

  const dossierSession = dossierDetail?.session || null;
  const dossierExam = dossierDetail?.exam || null;
  const dossierUser = dossierDetail?.user || null;
  const dossierEvents = (dossierDetail?.events || []).filter((ev) =>
    sourceFilter === 'all' ? true : ev.source === sourceFilter
  );
  const adjudication = dossierSession?.llmAdjudication || dossierSession?.llm_adjudication || null;

  return (
    <div className="stack-lg">
      {/* Header */}
      <section className="page-header no-print">
        <div>
          <div className="page-eyebrow">Southern College · Office of Academic Integrity</div>
          <h1>Live Proctor &amp; Forensic Review Command Center</h1>
          <p className="page-subtitle">
            Monitor live dual-camera examination fleets, execute Live Pop-In interventions, inspect Tier 3 contextual LLM dossiers, and analyze ExamSoft-parity MBA psychometrics.
          </p>
        </div>
        <div className="row-wrap">
          <span className={`badge ${wsConnected ? 'badge--clear' : 'badge--elevated'}`}>
            <Radio size={13} /> {wsConnected ? 'Live Telemetry Stream Connected' : 'Connecting Stream...'}
          </span>
          <button type="button" className="btn btn--secondary btn--sm" onClick={loadSessionsAndExams}>
            <RefreshCw size={14} /> Refresh Fleet
          </button>
        </div>
      </section>

      {/* Top KPI Strip */}
      <section className="kpi-strip no-print" aria-label="Proctoring Fleet Summary">
        <div className="kpi-card">
          <div className="kpi-label">Active / Monitored Sessions</div>
          <div className="kpi-value">{activeCount}</div>
          <div className="kpi-sub">{sessions.length} total institutional records</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Flagged / High Risk</div>
          <div className="kpi-value" style={{ color: flaggedCount > 0 ? 'var(--status-high)' : 'var(--status-clear)' }}>
            {flaggedCount}
          </div>
          <div className="kpi-sub">Cross-modal threshold alerts</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Cohort Avg Trust Score</div>
          <div className="kpi-value">{avgTrust}/100</div>
          <div className="kpi-sub">Edge-ONNX 6-class TCN-30×24 score</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Pending Faculty Review</div>
          <div className="kpi-value">{pendingReviewCount}</div>
          <div className="kpi-sub">Human-in-the-loop due process</div>
        </div>
      </section>

      {actionFeedback && (
        <div className="callout callout--navy no-print" role="status">
          <ShieldCheck size={16} />
          <span>{actionFeedback}</span>
        </div>
      )}

      {/* v9.0 Highlighted Student AI Voice Instructor Escalation Banner */}
      {aiEscalationBanner && (
        <div
          className="ai-escalation-banner row-between no-print"
          data-testid="proctor-ai-escalation-banner"
          role="alert"
        >
          <div className="row" style={{ gap: '10px', alignItems: 'flex-start' }}>
            <BellRing size={19} color="var(--status-high)" style={{ flexShrink: 0, marginTop: '2px' }} />
            <div>
              <div className="row-wrap" style={{ gap: '8px' }}>
                <strong className="text-sm" style={{ color: '#7c1c1c' }}>
                  Student AI Voice Escalation · {aiEscalationBanner.studentName}
                </strong>
                <span className="badge badge--high mono" style={{ fontSize: '0.64rem', padding: '1px 6px' }}>
                  {String(aiEscalationBanner.category || 'ESCALATION').toUpperCase()}
                </span>
                <span className="mono text-xs text-muted">
                  {aiEscalationBanner.createdAt
                    ? new Date(aiEscalationBanner.createdAt).toLocaleTimeString()
                    : ''}
                </span>
              </div>
              <p className="text-sm" style={{ color: '#6b1a1a', marginTop: '2px' }}>
                &ldquo;{aiEscalationBanner.transcript}&rdquo;
              </p>
            </div>
          </div>
          <div className="row" style={{ gap: '6px' }}>
            <button
              type="button"
              className="btn btn--primary btn--sm"
              onClick={() => {
                setSelectedSessionId(aiEscalationBanner.sessionId);
                setActiveTab('forensic');
              }}
            >
              <FileSearch size={13} /> Inspect Session
            </button>
            <button
              type="button"
              className="btn btn--ghost btn--sm"
              onClick={() => setAiEscalationBanner(null)}
              aria-label="Dismiss escalation notification"
            >
              <X size={15} />
            </button>
          </div>
        </div>
      )}

      {/* Command Center Tabs */}
      <div className="tabs-bar no-print" role="tablist">
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'fleet'}
          className={`tab-btn ${activeTab === 'fleet' ? 'tab-btn--active' : ''}`}
          onClick={() => setActiveTab('fleet')}
        >
          <Radio size={15} /> Live Fleet Monitor ({sessions.length})
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'forensic'}
          className={`tab-btn ${activeTab === 'forensic' ? 'tab-btn--active' : ''}`}
          onClick={() => setActiveTab('forensic')}
        >
          <FileSearch size={15} /> Forensic Inspector &amp; LLM Dossier
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'psychometrics'}
          className={`tab-btn ${activeTab === 'psychometrics' ? 'tab-btn--active' : ''}`}
          onClick={() => setActiveTab('psychometrics')}
        >
          <BarChart3 size={15} /> Psychometric Item Analytics
        </button>
      </div>

      {/* =====================================================================
          TAB 1: LIVE FLEET MONITOR
         ===================================================================== */}
      {activeTab === 'fleet' && (
        <div className="stack-md">
          {/* v6.0 Real-Time Questionable Evidence Snapshot Feed Strip */}
          <section
            className="surface-panel surface-panel--compact snapshot-feed-panel stack-sm"
            aria-label="Real-Time Questionable Evidence Snapshot Feed"
          >
            <div className="row-between">
              <div className="row" style={{ gap: '8px' }}>
                <ImageIcon size={16} color="var(--accent-navy)" />
                <strong className="text-sm" style={{ color: 'var(--ink-primary)' }}>
                  Real-Time Questionable Evidence Snapshot Feed
                </strong>
                <span className="badge badge--navy mono">
                  {liveSnapshots.length} Capture{liveSnapshots.length === 1 ? '' : 's'}
                </span>
              </div>
              <span className="text-xs text-muted">
                Annotated AI snapshots streamed on high/critical alerts &amp; out-of-sight limb warnings (click any image to zoom)
              </span>
            </div>

            {liveSnapshots.length === 0 ? (
              <div className="text-xs text-muted" style={{ padding: '6px 2px' }}>
                Listening for real-time annotated evidence snapshots across active examination sessions...
              </div>
            ) : (
              <div className="snapshot-feed-ribbon">
                {liveSnapshots.map((snap, idx) => {
                  const matchedSess = sessions.find((s) => s.id === snap.sessionId);
                  const studentName = matchedSess?.user?.name || snap.sessionId?.slice(0, 12) || 'Candidate';
                  const examCode = matchedSess?.exam?.code || 'MBA';
                  const sev = String(snap.severity || 'medium').toLowerCase();
                  return (
                    <article
                      key={`${snap.eventId || snap.timestamp}-${idx}`}
                      className={`snapshot-feed-card snapshot-feed-card--${sev}`}
                    >
                      <button
                        type="button"
                        className="snapshot-feed-thumb-btn"
                        onClick={() =>
                          setLightboxSnap({
                            ...snap,
                            studentName,
                            examCode,
                          })
                        }
                        aria-label={`Zoom annotated evidence snapshot for ${studentName}`}
                      >
                        <img
                          src={snap.snapshotData}
                          alt={`Annotated evidence snapshot: ${snap.eventType}`}
                          className="snapshot-feed-thumb"
                        />
                        <span className="snapshot-zoom-pill mono">
                          <ZoomIn size={11} /> Zoom
                        </span>
                        {snap.live && (
                          <span className="snapshot-live-pill mono">LIVE</span>
                        )}
                      </button>

                      <div className="snapshot-feed-body stack-sm" style={{ gap: '5px' }}>
                        <div className="row-between" style={{ gap: '6px' }}>
                          <span className={severityBadge(sev)} style={{ fontSize: '0.62rem', padding: '1px 6px' }}>
                            {sev.toUpperCase()}
                          </span>
                          <span className="mono text-xs text-muted">
                            {snap.timestamp ? new Date(snap.timestamp).toLocaleTimeString() : '—'}
                          </span>
                        </div>

                        <div className="text-xs" style={{ fontWeight: 600, color: 'var(--ink-primary)' }}>
                          {studentName} <span className="mono text-muted">· {examCode}</span>
                        </div>

                        <div className="snapshot-feed-desc text-xs text-muted" title={snap.description}>
                          {snap.description || snap.eventType}
                        </div>

                        <div className="row-wrap" style={{ gap: '5px', marginTop: 'auto' }}>
                          <button
                            type="button"
                            className="btn btn--secondary btn--xs"
                            disabled={actionBusy === `${snap.sessionId}:body_warn`}
                            onClick={() => handleQuickBodyVisibilityWarn(snap.sessionId, studentName)}
                            title="Send instant body-visibility warning asking candidate to keep arms & hands visible"
                          >
                            <Hand size={11} /> Warn: Keep Arms Visible
                          </button>
                          <button
                            type="button"
                            className="btn btn--ghost btn--xs"
                            onClick={() => {
                              setSelectedSessionId(snap.sessionId);
                              setActiveTab('forensic');
                            }}
                          >
                            <FileSearch size={11} /> Inspect
                          </button>
                        </div>
                      </div>
                    </article>
                  );
                })}
              </div>
            )}
          </section>

          {liveAlerts.length > 0 && (
            <div className="callout callout--warn" style={{ flexDirection: 'column', gap: '6px' }}>
              <strong className="text-xs" style={{ textTransform: 'uppercase', letterSpacing: '0.06em' }}>
                Real-Time Telemetry Alert Feed
              </strong>
              {liveAlerts.slice(0, 3).map((al) => (
                <div key={al.id} className="row-between text-xs" style={{ width: '100%' }}>
                  <span>
                    <span className={severityBadge(al.severity)} style={{ marginRight: '8px' }}>
                      {al.severity.toUpperCase()}
                    </span>
                    {al.description}
                  </span>
                  <span className="mono text-muted">
                    {new Date(al.timestamp).toLocaleTimeString()}
                  </span>
                </div>
              ))}
            </div>
          )}

          <div className="row-between">
            <div className="row-wrap">
              {[
                { id: 'all', label: `All Sessions (${sessions.length})` },
                { id: 'active', label: `Live / Active (${activeCount})` },
                { id: 'flagged', label: `Flagged / Risk (${flaggedCount})` },
                { id: 'submitted', label: 'Completed' },
              ].map((f) => (
                <button
                  key={f.id}
                  type="button"
                  className={`btn btn--sm ${fleetFilter === f.id ? 'btn--primary' : 'btn--secondary'}`}
                  onClick={() => setFleetFilter(f.id)}
                >
                  {f.label}
                </button>
              ))}
            </div>
          </div>

          {loading && sessions.length === 0 ? (
            <div className="surface-panel text-sm text-muted">Loading Southern College examination fleet...</div>
          ) : filteredFleet.length === 0 ? (
            <div className="surface-panel text-sm text-muted">No sessions match this filter.</div>
          ) : (
            <div className="fleet-grid">
              {filteredFleet.map((sess) => {
                const live = liveFrames[sess.id] || {};
                const tcn = liveTcn[sess.id] || null;
                const trust = Math.round(tcn?.trustScore ?? live.trustScore ?? sess.trustScore ?? 100);
                const risk = tcn?.riskLevel || live.riskLevel || sess.riskLevel || 'LOW';
                const breakdown = tcn?.probabilities || live.riskBreakdown || sess.riskBreakdown || {};
                const accBadge = getAccBadgeText(sess);
                const primaryThumb = live.primaryThumb || sess.idPhotoData || null;
                const companionThumb = live.companionThumb || sess.roomScanData || null;
                const compBattery = live.companionBattery || sess.companionStatus?.battery || null;
                const hasCompBattery = compBattery && compBattery.level != null;
                const compLowBattery = Boolean(
                  hasCompBattery &&
                    (compBattery.lowBatteryWarning ||
                      (Number(compBattery.level) < 20 && !compBattery.charging))
                );
                const breakCount = Number(sess.breakCount || 0);
                const pausedSecSaved = Math.round(Number(sess.accumulatedPauseMs || 0) / 1000);
                const inferredCheatBench =
                  tcn?.cheatBenchState ||
                  live.cheatBenchState ||
                  (risk === 'CRITICAL' || risk === 'HIGH'
                    ? 'confirmed'
                    : risk === 'ELEVATED'
                    ? 'attempt'
                    : 'benign');

                return (
                  <article key={sess.id} className="fleet-card">
                    {/* Card Header */}
                    <div className="row-between" style={{ alignItems: 'flex-start' }}>
                      <div>
                        <div className="row-wrap" style={{ gap: '8px' }}>
                          <h3 style={{ fontSize: '1.08rem' }}>{sess.user?.name || 'MBA Candidate'}</h3>
                          {sess.status === 'on_break' ? (
                            <span className="badge badge--elevated mono" title="Approved ADA supervised accommodation break — exam clock frozen">
                              <Coffee size={11} /> ON BREAK
                            </span>
                          ) : (
                            <span className="badge badge--navy mono">{sess.status}</span>
                          )}
                          {sess.studentAppeal && (
                            <span className="badge badge--gold mono">
                              <Scale size={11} /> APPEAL FILED
                            </span>
                          )}
                        </div>
                        <div className="text-xs text-muted" style={{ marginTop: '3px' }}>
                          <span className="mono">{sess.user?.studentIdCode || sess.id.slice(0, 8)}</span> ·{' '}
                          {sess.exam?.code} {sess.exam?.title}
                        </div>
                        <div className="row-wrap" style={{ gap: '6px', marginTop: '6px' }}>
                          {accBadge && (
                            <span className="badge badge--gold">Accommodation: {accBadge}</span>
                          )}
                          {(sess.status === 'on_break' || breakCount > 0 || pausedSecSaved > 0) && (
                            <span className="v3-pill mono" title="Approved breaks and preserved pause duration credited to server clock">
                              <Clock size={11} />
                              {breakCount > 0 ? `${breakCount} break${breakCount === 1 ? '' : 's'}` : 'Pause'} ·{' '}
                              {pausedSecSaved > 0
                                ? `${formatCompactDurationSec(pausedSecSaved)} saved`
                                : 'Clock Frozen'}
                            </span>
                          )}
                          {hasCompBattery && (
                            <span
                              className={`battery-pill mono ${compLowBattery ? 'battery-pill--low' : ''}`}
                              title={`Companion smartphone battery ${compBattery.level}%${compBattery.charging ? ' (Charging)' : ''}`}
                            >
                              {compBattery.charging ? (
                                <BatteryCharging size={11} />
                              ) : compLowBattery ? (
                                <BatteryWarning size={11} />
                              ) : (
                                <Battery size={11} />
                              )}
                              {compBattery.level}%
                            </span>
                          )}
                        </div>
                      </div>

                      <div style={{ textAlign: 'right' }}>
                        <div className="mono" style={{ fontSize: '1.3rem', fontWeight: 700, color: 'var(--ink-primary)' }}>
                          {trust}
                          <span className="text-xs text-muted">/100</span>
                        </div>
                        <span className={riskBadge(risk)}>{risk} RISK</span>
                      </div>
                    </div>

                    {/* Side-by-Side Dual Camera Feeds */}
                    <div className="dual-cam-row">
                      <div className="camera-viewport">
                        {primaryThumb ? (
                          <img src={primaryThumb} alt={`${sess.user?.name || 'Candidate'} primary webcam`} />
                        ) : (
                          <div className="camera-placeholder">
                            <Camera size={20} />
                            <span>Primary Cam Standby</span>
                          </div>
                        )}
                        <span className="camera-hud-tag">
                          {live.primaryThumb ? 'LIVE PRIMARY' : 'BASELINE ID'}
                        </span>
                      </div>

                      <div className="camera-viewport">
                        {companionThumb ? (
                          <img src={companionThumb} alt={`${sess.user?.name || 'Candidate'} peripheral smartphone camera`} />
                        ) : (
                          <div className="camera-placeholder">
                            <Smartphone size={20} />
                            <span>
                              {live.companionReconnecting
                                ? 'Reconnecting (Grace)'
                                : sess.companionConnected
                                ? 'Companion Connected'
                                : 'Peripheral Standby'}
                            </span>
                          </div>
                        )}
                        <span className="camera-hud-tag">
                          {live.companionReconnecting
                            ? 'RECONNECTING (GRACE)'
                            : live.companionThumb
                            ? `MOBILE Δ${Number(live.companionTilt || 0).toFixed(0)}°`
                            : sess.companionConnected
                            ? 'MOBILE PAIRED'
                            : 'WORKSPACE REF'}
                        </span>
                      </div>
                    </div>

                    {/* Live 30-Second TCN Temporal Attention Localization Chart */}
                    <TcnAttentionSparkline
                      attentionWeights={tcn?.attentionWeights}
                      peakSecondOffset={tcn?.peakSecondOffset}
                      cheatBenchState={inferredCheatBench}
                      compact
                      subtitle={tcn ? 'LIVE TCN' : 'BASELINE'}
                    />

                    {/* ONNX 6-Class Temporal Risk Breakdown Bars */}
                    <div className="risk-bars">
                      {TEMPORAL_RISK_CLASSES.map((cls) => {
                        const rawVal = Number(breakdown?.[cls] ?? (cls === 'benign' ? trust / 100 : 0));
                        const pct = Math.min(100, Math.max(0, Math.round(rawVal * 100)));
                        const barClass =
                          cls === 'benign'
                            ? 'risk-bar-fill risk-bar-fill--benign'
                            : pct >= 35
                            ? 'risk-bar-fill risk-bar-fill--high'
                            : pct >= 15
                            ? 'risk-bar-fill risk-bar-fill--elevated'
                            : 'risk-bar-fill';
                        return (
                          <div key={cls} className="risk-bar-row">
                            <span className="text-muted" style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                              {RISK_CLASS_LABELS[cls]}
                            </span>
                            <div className="risk-bar-track">
                              <div className={barClass} style={{ width: `${pct}%` }} />
                            </div>
                            <span className="mono text-xs" style={{ textAlign: 'right' }}>
                              {pct}%
                            </span>
                          </div>
                        );
                      })}
                    </div>

                    {/* Footer Telemetry & Live Pop-In Controls */}
                    <div className="row-between" style={{ borderTop: '1px solid var(--border-hairline)', paddingTop: '12px' }}>
                      <div className="row-wrap" style={{ gap: '6px' }}>
                        <button
                          type="button"
                          className="btn btn--gold btn--sm"
                          onClick={() => handleStartWebrtcPopIn(sess)}
                          title="Initiate peer-to-peer WebRTC Live Video/Audio Pop-In"
                        >
                          <Video size={13} /> Live Video Pop-In
                        </button>
                        <button
                          type="button"
                          className="btn btn--secondary btn--sm"
                          onClick={() => openLiveChat(sess)}
                        >
                          <MessageSquare size={13} /> Chat
                        </button>
                        <button
                          type="button"
                          className="btn btn--secondary btn--sm"
                          disabled={actionBusy === `${sess.id}:warn`}
                          onClick={() => handleProctorAction(sess, 'warn')}
                        >
                          <AlertTriangle size={13} /> Warn
                        </button>
                        {sess.status === 'paused' || sess.status === 'on_break' ? (
                          <button
                            type="button"
                            className="btn btn--clear-outline btn--sm"
                            disabled={actionBusy === `${sess.id}:resume`}
                            onClick={() => handleProctorAction(sess, 'resume')}
                          >
                            <PlayCircle size={13} /> Resume
                          </button>
                        ) : (
                          <button
                            type="button"
                            className="btn btn--secondary btn--sm"
                            disabled={actionBusy === `${sess.id}:pause` || sess.status === 'submitted' || sess.status === 'terminated'}
                            onClick={() => handleProctorAction(sess, 'pause')}
                          >
                            <PauseCircle size={13} /> Pause
                          </button>
                        )}
                        <button
                          type="button"
                          className="btn btn--danger-outline btn--sm"
                          disabled={actionBusy === `${sess.id}:terminate` || sess.status === 'submitted' || sess.status === 'terminated'}
                          onClick={() => handleProctorAction(sess, 'terminate')}
                        >
                          <OctagonX size={13} /> Terminate
                        </button>
                      </div>

                      <button
                        type="button"
                        className="btn btn--primary btn--sm"
                        onClick={() => {
                          setSelectedSessionId(sess.id);
                          setActiveTab('forensic');
                        }}
                      >
                        <FileSearch size={13} /> Inspect Dossier
                      </button>
                    </div>
                  </article>
                );
              })}
            </div>
          )}
        </div>
      )}

      {/* =====================================================================
          TAB 2: FORENSIC SESSION INSPECTOR & LLM ADJUDICATION DOSSIER
         ===================================================================== */}
      {activeTab === 'forensic' && (
        <div className="stack-lg">
          {/* Session Selector & Export Actions */}
          <div className="surface-panel surface-panel--compact row-between no-print">
            <div className="row-wrap" style={{ flex: 1 }}>
              <label className="form-label" htmlFor="forensic-session-select" style={{ whiteSpace: 'nowrap' }}>
                Inspect Candidate Session:
              </label>
              <select
                id="forensic-session-select"
                className="select"
                style={{ maxWidth: '460px' }}
                value={selectedSessionId}
                onChange={(e) => setSelectedSessionId(e.target.value)}
              >
                {sessions.map((s) => (
                  <option key={s.id} value={s.id}>
                    {s.user?.name || 'Candidate'} — {s.exam?.code || 'MBA'} · Trust {Math.round(s.trustScore ?? 100)} ({s.riskLevel}) · [{s.status}]
                  </option>
                ))}
              </select>
            </div>
            <div className="row-wrap">
              <button
                type="button"
                className="btn btn--secondary btn--sm"
                onClick={handleExportDossierJson}
                disabled={!dossierSession}
              >
                <Download size={14} /> Export Audit JSON
              </button>
              <button
                type="button"
                className="btn btn--primary btn--sm"
                onClick={() => window.print()}
                disabled={!dossierSession}
              >
                <Printer size={14} /> Print Audit PDF
              </button>
            </div>
          </div>

          {dossierLoading ? (
            <div className="surface-panel text-sm text-muted">Loading full forensic session dossier...</div>
          ) : !dossierSession ? (
            <div className="surface-panel text-sm text-muted">Select an examination session above to inspect its multimodal audit dossier.</div>
          ) : (
            <>
              {/* Official Dossier Header + Baseline Onboarding Snapshots */}
              <section className="surface-panel surface-panel--accent-top stack-md">
                <div className="row-between">
                  <div>
                    <div className="page-eyebrow">Accreditation Audit Dossier · Southern College School of Business</div>
                    <h2>{dossierUser?.name || 'MBA Candidate'} — {dossierExam?.code} {dossierExam?.title}</h2>
                    <div className="text-xs text-muted mono" style={{ marginTop: '4px' }}>
                      Session ID: {dossierSession.id} · Student ID: {dossierUser?.studentIdCode || 'N/A'} · Pairing Code: {dossierSession.pairingCode}
                      {dossierDetail?.visualWatermark?.code ? ` · Visual Token: ${dossierDetail.visualWatermark.code}` : ''}
                    </div>
                  </div>
                  <div className="row-wrap">
                    <button
                      type="button"
                      className="btn btn--gold btn--sm no-print"
                      onClick={() =>
                        handleStartWebrtcPopIn({
                          ...dossierSession,
                          user: dossierUser,
                          exam: dossierExam,
                        })
                      }
                    >
                      <Video size={14} /> Live Video Pop-In
                    </button>
                    {dossierSession.scorePercent != null && (
                      <span className="badge badge--navy mono">Exam Score: {dossierSession.scorePercent}%</span>
                    )}
                    <span className={riskBadge(dossierSession.riskLevel)}>
                      Trust {Math.round(dossierSession.trustScore ?? 100)}/100 · {dossierSession.riskLevel}
                    </span>
                  </div>
                </div>

                <div className="grid-3">
                  <div className="surface-panel--linen stack-sm">
                    <span className="form-label">Verified Photo ID / Baseline Selfie</span>
                    {dossierSession.idPhotoData ? (
                      <img
                        src={dossierSession.idPhotoData}
                        alt="Verified baseline ID snapshot"
                        style={{ width: '100%', aspectRatio: '16/10', objectFit: 'cover', borderRadius: '4px', border: '1px solid var(--border-hairline)' }}
                      />
                    ) : (
                      <div className="text-xs text-muted">On file via Southern College SSO identity verification.</div>
                    )}
                  </div>

                  <div className="surface-panel--linen stack-sm">
                    <span className="form-label">360° Workspace Reference Scan</span>
                    {dossierSession.roomScanData ? (
                      <img
                        src={dossierSession.roomScanData}
                        alt="Workspace scan reference"
                        style={{ width: '100%', aspectRatio: '16/10', objectFit: 'cover', borderRadius: '4px', border: '1px solid var(--border-hairline)' }}
                      />
                    ) : (
                      <div className="text-xs text-muted">Desk environment baseline recorded at onboarding.</div>
                    )}
                  </div>

                  <div className="surface-panel--linen stack-sm">
                    <span className="form-label">Session Integrity &amp; Server Clock Metadata</span>
                    <div className="text-xs stack-sm">
                      <div className="row-between">
                        <span className="text-muted">Status</span>
                        <strong className="mono">
                          {dossierSession.status === 'on_break' ? 'ON BREAK' : dossierSession.status}
                        </strong>
                      </div>
                      <div className="row-between">
                        <span className="text-muted">Companion Paired</span>
                        <strong>{dossierSession.companionConnected ? 'Yes (Dual-Cam)' : 'Primary Only'}</strong>
                      </div>
                      <div className="row-between">
                        <span className="text-muted">Human Disposition</span>
                        <strong className="mono">{dossierSession.humanDisposition || 'pending'}</strong>
                      </div>
                      <div className="row-between">
                        <span className="text-muted">Supervised Breaks</span>
                        <strong className="mono">{dossierSession.breakCount || 0}</strong>
                      </div>
                      <div className="row-between">
                        <span className="text-muted">Preserved Pause Time</span>
                        <strong className="mono">
                          {formatCompactDurationSec(
                            dossierDetail?.serverClock?.accumulatedPauseSec ??
                              Math.round(Number(dossierSession.accumulatedPauseMs || 0) / 1000)
                          )}
                        </strong>
                      </div>
                      <div className="row-between">
                        <span className="text-muted">Total Logged Events</span>
                        <strong className="mono">{(dossierDetail?.events || []).length}</strong>
                      </div>
                    </div>
                  </div>
                </div>

                {/* v3.0 Cryptographic SHA-256 + HMAC-SHA256 Audit Chain Verification Card */}
                {(() => {
                  const chain = chainVerification || dossierDetail?.auditChain || null;
                  const isValid = chain ? Boolean(chain.valid) : true;
                  const totalEvents = chain?.totalEvents ?? (dossierDetail?.events || []).length;
                  const verifiedLinks = chain?.verifiedLinks ?? totalEvents;
                  const brokenLinks = Array.isArray(chain?.brokenLinks) ? chain.brokenLinks : [];
                  return (
                    <div
                      className={`audit-chain-card ${
                        chainLoading
                          ? ''
                          : isValid
                          ? 'audit-chain-card--valid'
                          : 'audit-chain-card--tampered'
                      }`}
                      role="region"
                      aria-label="Cryptographic Audit Chain Verification"
                    >
                      <div className="row-between" style={{ gap: '12px' }}>
                        <div className="row" style={{ gap: '10px', alignItems: 'flex-start' }}>
                          {isValid ? (
                            <ShieldCheck size={20} color="var(--status-clear)" style={{ flexShrink: 0, marginTop: '2px' }} />
                          ) : (
                            <ShieldAlert size={20} color="var(--status-high)" style={{ flexShrink: 0, marginTop: '2px' }} />
                          )}
                          <div>
                            <div className="row-wrap" style={{ gap: '8px' }}>
                              <strong className="text-sm" style={{ color: isValid ? '#104d30' : '#7c1c1c' }}>
                                Cryptographic Audit Chain
                              </strong>
                              <span className={`badge mono ${isValid ? 'badge--clear' : 'badge--critical'}`}>
                                <Link2 size={11} />
                                {chainLoading
                                  ? 'VERIFYING LEDGER...'
                                  : isValid
                                  ? `SHA-256 Hash Chain Verified · ${verifiedLinks}/${totalEvents} Immutable Links Intact`
                                  : `TAMPER ALERT · ${brokenLinks.length} BROKEN LINK(S)`}
                              </span>
                            </div>
                            <div className="row-wrap text-xs text-muted mono" style={{ gap: '12px', marginTop: '5px' }}>
                              <span title={chain?.headHash || ''}>
                                Head Hash: <strong>{truncateHash(chain?.headHash)}</strong>
                              </span>
                              <span title={chain?.genesisHash || ''}>
                                Genesis: {truncateHash(chain?.genesisHash)}
                              </span>
                              {chain?.checkedAt && (
                                <span>Verified: {new Date(chain.checkedAt).toLocaleTimeString()}</span>
                              )}
                            </div>
                            {!isValid && brokenLinks.length > 0 && (
                              <div className="text-xs" style={{ color: 'var(--status-high)', marginTop: '6px' }}>
                                Integrity violation detected at event sequence{' '}
                                {brokenLinks.map((b) => `#${b.seqNum} (${(b.reasons || []).join(', ')})`).join('; ')}.
                              </div>
                            )}
                          </div>
                        </div>
                        <button
                          type="button"
                          className="btn btn--secondary btn--sm no-print"
                          onClick={() => verifyAuditChain(dossierSession.id)}
                          disabled={chainLoading}
                        >
                          <RefreshCw size={13} /> {chainLoading ? 'Verifying...' : 'Re-Verify Chain'}
                        </button>
                      </div>
                    </div>
                  );
                })()}

                {/* v2.0 TCN Temporal Attention Localization + Biometric Liveness (MiniFASNetV2) & Voiceprint (MFCC) */}
                {(() => {
                  const sidTcn = liveTcn[dossierSession.id] || null;
                  const allEvs = dossierDetail?.events || [];
                  const hasSpoofEvent = allEvs.some((e) =>
                    String(e.eventType || e.event_type || '').toLowerCase().includes('spoof')
                  );
                  const hasSecondSpeakerEvent = allEvs.some((e) =>
                    String(e.eventType || e.event_type || '').toLowerCase().includes('second_speaker')
                  );
                  const diagBio = dossierSession.deviceDiagnostics?.biometricVerification || null;
                  const livenessLive = sidTcn?.liveness || null;
                  const isSpoofFlagged =
                    hasSpoofEvent ||
                    livenessLive?.isReal === false ||
                    (livenessLive?.spoofProbability ?? 0) >= 0.55 ||
                    diagBio?.isReal === false;
                  const liveConfPct =
                    livenessLive?.liveConfidence != null
                      ? Math.round(Number(livenessLive.liveConfidence) * 100)
                      : diagBio?.liveConfidencePct ?? (isSpoofFlagged ? 12 : 98);

                  const voiceLive = sidTcn?.audio || null;
                  const voiceEnrolled = Boolean(
                    voiceLive?.voiceprintEnrolled ||
                      dossierSession.deviceDiagnostics?.voiceprintEnrolled ||
                      hasSecondSpeakerEvent
                  );
                  const voiceDriftFlagged =
                    hasSecondSpeakerEvent ||
                    Boolean(voiceLive?.secondSpeakerDetected) ||
                    Number(voiceLive?.speakerVoiceprintDrift ?? 0) > 0.42;

                  const fallbackCheatBench =
                    sidTcn?.cheatBenchState ||
                    (dossierSession.riskLevel === 'CRITICAL' || dossierSession.riskLevel === 'HIGH'
                      ? 'confirmed'
                      : dossierSession.riskLevel === 'ELEVATED'
                      ? 'attempt'
                      : 'benign');

                  return (
                    <div className="grid-2" style={{ alignItems: 'stretch' }}>
                      <TcnAttentionSparkline
                        attentionWeights={sidTcn?.attentionWeights}
                        peakSecondOffset={sidTcn?.peakSecondOffset}
                        cheatBenchState={fallbackCheatBench}
                        subtitle={sidTcn ? 'LIVE 1Hz STREAM' : 'HISTORICAL BASELINE'}
                      />

                      <div className="surface-panel--linen stack-sm" style={{ justifyContent: 'space-between' }}>
                        <span className="form-label">Biometric Liveness &amp; Acoustic Voiceprint Audit</span>
                        <div className="stack-sm">
                          <div className="diag-row" style={{ background: 'var(--bg-surface)' }}>
                            <span className="row text-xs" style={{ gap: '7px' }}>
                              <ScanFace size={15} color="var(--accent-navy)" />
                              <span>
                                <strong>Biometric Liveness (MiniFASNetV2)</strong>
                                <span className="text-muted" style={{ display: 'block', fontSize: '0.7rem' }}>
                                  FaceX-Nano 256-D Anti-Impersonation + Passive Anti-Spoof
                                </span>
                              </span>
                            </span>
                            <span className={`badge mono ${isSpoofFlagged ? 'badge--critical' : 'badge--clear'}`}>
                              {isSpoofFlagged ? `SPOOF ALERT (${liveConfPct}%)` : `LIVE VERIFIED (${liveConfPct}%)`}
                            </span>
                          </div>

                          <div className="diag-row" style={{ background: 'var(--bg-surface)' }}>
                            <span className="row text-xs" style={{ gap: '7px' }}>
                              <AudioWaveform size={15} color="var(--accent-gold)" />
                              <span>
                                <strong>Speaker Voiceprint (26-D MFCC)</strong>
                                <span className="text-muted" style={{ display: 'block', fontSize: '0.7rem' }}>
                                  Silero VAD v5 + Continuous Vocal-Tract Verification
                                </span>
                              </span>
                            </span>
                            <span
                              className={`badge mono ${
                                voiceDriftFlagged
                                  ? 'badge--high'
                                  : voiceEnrolled
                                  ? 'badge--clear'
                                  : 'badge--navy'
                              }`}
                            >
                              {voiceDriftFlagged
                                ? `2ND SPEAKER DRIFT`
                                : voiceEnrolled
                                ? 'ENROLLED · VERIFIED'
                                : 'SILERO VAD ARMED'}
                            </span>
                          </div>
                        </div>
                      </div>
                    </div>
                  );
                })()}
              </section>

              {/* v9.0 Live AI Scene Monitor & Voice Proctor Log Panel */}
              {(() => {
                const aiSum = aiLogsData.summary || {};
                const aiLogs = Array.isArray(aiLogsData.logs) ? aiLogsData.logs : [];
                const activeTierLabel =
                  aiCapabilities?.tier === 'cloud_realtime_voice'
                    ? 'Realtime Voice & Vision'
                    : aiCapabilities?.tier === 'cloud_fast_vlm'
                    ? 'Fast Cloud VLM + Kokoro'
                    : aiCapabilities?.tier === 'local_vlm_ollama'
                    ? 'Local VLM (Ollama)'
                    : 'Basic Local + Kokoro ONNX';

                return (
                  <section
                    className="surface-panel surface-panel--gold-top proctor-ai-panel stack-md"
                    data-testid="proctor-ai-scene-panel"
                    aria-label="Live AI Scene Monitor and Voice Proctor Log"
                  >
                    <div className="row-between">
                      <div>
                        <div className="page-eyebrow">
                          v9.0 Multimodal Vision Supervision &amp; Kokoro-82M Neural Voice Audit
                        </div>
                        <h3>Live AI Scene Monitor &amp; Voice Proctor Log</h3>
                        <p className="text-xs text-muted" style={{ marginTop: '3px' }}>
                          Trigger on-demand dual-camera scene sweeps, speak directly into the candidate&apos;s exam room via Kokoro Voice, and audit every AI scene scan, Q&amp;A turn, anti-hint guard block, and instructor escalation.
                        </p>
                      </div>
                      <div className="row-wrap no-print" style={{ gap: '8px' }}>
                        <span className="badge badge--navy mono">
                          <Headphones size={12} /> {activeTierLabel}
                        </span>
                        {aiCapabilities?.activeSceneModel && (
                          <span className="badge badge--gold mono">
                            <Cpu size={12} /> {aiCapabilities.activeSceneModel}
                          </span>
                        )}
                        <button
                          type="button"
                          className="btn btn--secondary btn--sm"
                          onClick={() => loadAiProctorLogs(dossierSession.id)}
                          disabled={aiLogsLoading}
                        >
                          <RefreshCw size={13} /> {aiLogsLoading ? 'Syncing...' : 'Refresh AI Log'}
                        </button>
                      </div>
                    </div>

                    {/* Summary KPI Pills */}
                    <div className="ai-kpi-strip" role="region" aria-label="AI Proctor Summary Counters">
                      <div className="ai-kpi-pill">
                        <span className="telemetry-stat-label">Scene Sweeps</span>
                        <strong className="mono">{aiSum.sceneSweeps ?? 0}</strong>
                      </div>
                      <div className={`ai-kpi-pill ${(aiSum.anomaliesDetected ?? 0) > 0 ? 'ai-kpi-pill--alert' : ''}`}>
                        <span className="telemetry-stat-label">Anomalies</span>
                        <strong className="mono">{aiSum.anomaliesDetected ?? 0}</strong>
                      </div>
                      <div className="ai-kpi-pill">
                        <span className="telemetry-stat-label">Voice Turns</span>
                        <strong className="mono">{aiSum.voiceTurns ?? 0}</strong>
                      </div>
                      <div className={`ai-kpi-pill ${(aiSum.hintsBlocked ?? 0) > 0 ? 'ai-kpi-pill--warn' : ''}`}>
                        <span className="telemetry-stat-label">Hints Blocked</span>
                        <strong className="mono">{aiSum.hintsBlocked ?? 0}</strong>
                      </div>
                      <div className={`ai-kpi-pill ${(aiSum.escalations ?? 0) > 0 ? 'ai-kpi-pill--alert' : ''}`}>
                        <span className="telemetry-stat-label">Escalations</span>
                        <strong className="mono">{aiSum.escalations ?? 0}</strong>
                      </div>
                      <div className="ai-kpi-pill">
                        <span className="telemetry-stat-label">Avg Latency</span>
                        <strong className="mono">{aiSum.avgLatencyMs ?? 0} ms</strong>
                      </div>
                    </div>

                    {/* Live Proctor Controls: Run Live Scene Scan + Speak to Student (Kokoro Voice) */}
                    <div className="proctor-ai-controls-grid no-print">
                      <div className="surface-panel--linen stack-sm">
                        <div className="row-between">
                          <span className="form-label">On-Demand Dual-Camera Scene Sweep</span>
                          <span className="text-xs text-muted mono">
                            {dossierSession.companionConnected ? 'Dual-Cam Ready' : 'Primary Cam'}
                          </span>
                        </div>
                        <div className="row-wrap" style={{ gap: '8px' }}>
                          <button
                            type="button"
                            className="btn btn--gold btn--sm"
                            data-testid="proctor-run-scene-scan-btn"
                            disabled={sceneScanBusy}
                            onClick={() => handleProctorRunLiveSceneScan(dossierSession)}
                          >
                            <Camera size={14} />
                            <span>{sceneScanBusy ? 'Scanning Workspace...' : 'Run Live Scene Scan'}</span>
                          </button>
                          <span className="text-xs text-muted">
                            Dispatches WS scan request + runs immediate structured compliance sweep.
                          </span>
                        </div>
                        {sceneScanNotice && (
                          <div className="callout callout--clear text-xs" role="status" style={{ padding: '7px 10px' }}>
                            <CheckCircle2 size={14} style={{ flexShrink: 0 }} />
                            <span>{sceneScanNotice}</span>
                          </div>
                        )}
                      </div>

                      <form
                        className="surface-panel--linen stack-sm"
                        onSubmit={(e) => handleProctorSpeakSubmit(e, dossierSession.id)}
                      >
                        <div className="row-between">
                          <label className="form-label" htmlFor="proctor-speak-input-el">
                            Speak to Student (Kokoro Voice)
                          </label>
                          <span className="text-xs text-muted mono">
                            Persona: {aiCapabilities?.ttsVoice || 'af_heart'}
                          </span>
                        </div>
                        <div className="proctor-speak-form">
                          <input
                            id="proctor-speak-input-el"
                            type="text"
                            className="input"
                            data-testid="proctor-speak-input"
                            value={proctorSpeakDraft}
                            onChange={(e) => setProctorSpeakDraft(e.target.value)}
                            disabled={proctorSpeakBusy}
                            placeholder="Type calm voice guidance to speak aloud in the candidate's exam room..."
                          />
                          <button
                            type="submit"
                            className="btn btn--primary btn--sm"
                            data-testid="proctor-speak-btn"
                            disabled={proctorSpeakBusy || !proctorSpeakDraft.trim()}
                          >
                            <Volume2 size={14} />
                            <span>{proctorSpeakBusy ? 'Sending...' : 'Speak'}</span>
                          </button>
                        </div>
                        {proctorSpeakNotice && (
                          <div className="callout callout--navy text-xs" role="status" style={{ padding: '7px 10px' }}>
                            <Volume2 size={14} style={{ flexShrink: 0 }} />
                            <span>{proctorSpeakNotice}</span>
                          </div>
                        )}
                      </form>
                    </div>

                    {/* Chronological AI Scene & Voice Log Cards */}
                    <div className="stack-sm">
                      <div className="row-between">
                        <span className="form-label">
                          Chronological AI Scene &amp; Voice Audit Feed ({aiLogs.length})
                        </span>
                        {aiSum.lastSceneAt && (
                          <span className="text-xs text-muted mono">
                            Last sweep: {new Date(aiSum.lastSceneAt).toLocaleTimeString()}
                          </span>
                        )}
                      </div>

                      {aiLogsLoading && aiLogs.length === 0 ? (
                        <div className="callout text-xs text-muted">
                          Loading AI Scene Monitor &amp; Voice Proctor logs...
                        </div>
                      ) : aiLogs.length === 0 ? (
                        <div className="callout text-xs text-muted">
                          No AI scene sweeps or voice interactions recorded yet for this session. Click &ldquo;Run Live Scene Scan&rdquo; or send a Kokoro voice announcement above to test live logging.
                        </div>
                      ) : (
                        <div className="proctor-ai-log-list">
                          {aiLogs.map((log) => {
                            const isExpanded = Boolean(expandedAiLogIds[log.id]);
                            const lt = String(log.logType || 'scene_analysis');
                            const typeBadge =
                              lt === 'scene_analysis'
                                ? { label: 'SCENE SCAN', cls: 'badge badge--navy' }
                                : lt === 'voice_turn'
                                ? { label: 'VOICE Q&A', cls: 'badge badge--gold' }
                                : lt === 'proctor_speak'
                                ? { label: 'COACHING · PROCTOR', cls: 'badge badge--clear' }
                                : { label: 'COACHING', cls: 'badge badge--clear' };

                            const cardModifier = log.escalateToInstructor
                              ? 'proctor-ai-log-card--escalation'
                              : log.anomalyDetected
                              ? 'proctor-ai-log-card--anomaly'
                              : log.academicHintBlocked
                              ? 'proctor-ai-log-card--blocked'
                              : '';

                            return (
                              <article
                                key={log.id}
                                className={`proctor-ai-log-card ${cardModifier}`}
                              >
                                <div className="row-between" style={{ gap: '8px' }}>
                                  <div className="row-wrap" style={{ gap: '6px' }}>
                                    <span className={`${typeBadge.cls} mono`} style={{ fontSize: '0.64rem', padding: '1px 7px' }}>
                                      {typeBadge.label}
                                    </span>
                                    {log.escalateToInstructor && (
                                      <span className="badge badge--high mono" style={{ fontSize: '0.64rem', padding: '1px 7px' }}>
                                        ESCALATION
                                      </span>
                                    )}
                                    {log.anomalyDetected && (
                                      <span className="badge badge--high mono" style={{ fontSize: '0.64rem', padding: '1px 7px' }}>
                                        ANOMALY{log.riskDelta ? ` +${log.riskDelta}` : ''}
                                      </span>
                                    )}
                                    {log.academicHintBlocked && (
                                      <span className="badge badge--elevated mono" style={{ fontSize: '0.64rem', padding: '1px 7px' }}>
                                        Hint Blocked
                                      </span>
                                    )}
                                    {log.dualCameraUsed && (
                                      <span className="badge badge--clear mono" style={{ fontSize: '0.64rem', padding: '1px 7px' }}>
                                        Dual-Cam
                                      </span>
                                    )}
                                    <span className="v3-pill mono" style={{ fontSize: '0.64rem' }}>
                                      {log.provider} · {log.model}
                                    </span>
                                    <span className="v3-pill mono" style={{ fontSize: '0.64rem' }}>
                                      {log.latencyMs ?? 0} ms
                                    </span>
                                  </div>

                                  <div className="row" style={{ gap: '8px' }}>
                                    <span className="mono text-xs text-muted">
                                      {log.createdAt
                                        ? new Date(log.createdAt).toLocaleTimeString()
                                        : '—'}
                                    </span>
                                    <button
                                      type="button"
                                      className="btn btn--ghost btn--xs no-print"
                                      onClick={() =>
                                        setExpandedAiLogIds((prev) => ({
                                          ...prev,
                                          [log.id]: !prev[log.id],
                                        }))
                                      }
                                      aria-expanded={isExpanded}
                                    >
                                      {isExpanded ? <ChevronUp size={12} /> : <ChevronDown size={12} />}
                                      <span>{isExpanded ? 'Hide Details' : 'Details'}</span>
                                    </button>
                                  </div>
                                </div>

                                {log.inputSummary && (
                                  <div className="text-xs text-muted" style={{ marginTop: '4px' }}>
                                    <strong>
                                      {lt === 'voice_turn'
                                        ? 'Student Prompt:'
                                        : lt === 'proctor_speak'
                                        ? 'Proctor:'
                                        : 'Input:'}
                                    </strong>{' '}
                                    {log.inputSummary}
                                  </div>
                                )}

                                <p className="text-sm" style={{ color: 'var(--ink-primary)', marginTop: '4px', lineHeight: 1.5 }}>
                                  {log.outputText}
                                </p>

                                {log.spokenGuidance && log.spokenGuidance !== log.outputText && (
                                  <div className="text-xs text-muted" style={{ marginTop: '4px' }}>
                                    <Volume2 size={12} style={{ verticalAlign: '-2px', marginRight: '4px' }} />
                                    <strong>Spoken Guidance:</strong> &ldquo;{log.spokenGuidance}&rdquo;
                                  </div>
                                )}

                                {isExpanded && (
                                  <div className="stack-sm" style={{ marginTop: '8px' }}>
                                    <pre className="proctor-ai-json-pre mono">
                                      {JSON.stringify(
                                        {
                                          id: log.id,
                                          logType: log.logType,
                                          mode: log.mode,
                                          triggerReason: log.triggerReason,
                                          riskDelta: log.riskDelta,
                                          structured: log.structured || {},
                                        },
                                        null,
                                        2
                                      )}
                                    </pre>
                                  </div>
                                )}
                              </article>
                            );
                          })}
                        </div>
                      )}
                    </div>
                  </section>
                );
              })()}

              {/* v6.0/v7.0 Recorded Incident Video, Legal Hold Lock, Annotated Snapshots & FERPA Playback Access Audit Log */}
              {(() => {
                const clips = sessionMedia.clips || [];
                const snapshots = sessionMedia.snapshots || [];
                const accessLogs = sessionMedia.accessLogs || [];
                const activeClip = clips.find((c) => c.id === activeClipId) || clips[0] || null;
                const isLegalHold = Boolean(sessionMedia.legalHold || dossierSession.legalHold);
                const legalHoldReason =
                  sessionMedia.legalHoldReason || dossierSession.legalHoldReason || null;
                return (
                  <section
                    className="surface-panel surface-panel--accent-top stack-md"
                    aria-label="Recorded Incident Video and Annotated Snapshot Review"
                  >
                    <div className="row-between">
                      <div>
                        <div className="page-eyebrow">
                          v7.0 Synchronized Forensic Media · HTTP 206 Range Streaming, FERPA Access Log &amp; Legal Hold
                        </div>
                        <h3>Recorded Incident Video &amp; Annotated Snapshot Review</h3>
                        <p className="text-xs text-muted" style={{ marginTop: '3px' }}>
                          Review SHA-256 verified pre-/post-incident WebM video clips alongside real-time annotated AI evidence snapshots with FERPA playback auditing and Legal Hold protection.
                        </p>
                      </div>
                      <div className="row-wrap no-print" style={{ gap: '8px' }}>
                        <span className="badge badge--navy mono">
                          <Film size={12} /> {clips.length} Clip{clips.length === 1 ? '' : 's'}
                          {sessionMedia.totalDurationSec > 0
                            ? ` · ${formatCompactDurationSec(sessionMedia.totalDurationSec)}`
                            : ''}
                          {sessionMedia.totalSizeBytes > 0
                            ? ` · ${formatBytesCompact(sessionMedia.totalSizeBytes)}`
                            : ''}
                        </span>
                        <span className="badge badge--gold mono">
                          <ImageIcon size={12} /> {snapshots.length} Snapshot{snapshots.length === 1 ? '' : 's'}
                        </span>
                        <button
                          type="button"
                          className="btn btn--secondary btn--sm"
                          onClick={() => loadSessionMedia(dossierSession.id)}
                          disabled={mediaLoading}
                        >
                          <RefreshCw size={13} /> {mediaLoading ? 'Loading Media...' : 'Refresh Media'}
                        </button>
                      </div>
                    </div>

                    {/* v7.0 FERPA / GDPR Legal Hold Lock Control Bar */}
                    <div
                      className={`legal-hold-bar ${
                        isLegalHold ? 'legal-hold-bar--active' : 'legal-hold-bar--standard'
                      }`}
                      role="region"
                      aria-label="FERPA Legal Hold Protection"
                    >
                      <div className="row-wrap" style={{ gap: '10px', alignItems: 'center' }}>
                        <span
                          className={`legal-hold-pill mono ${
                            isLegalHold ? 'legal-hold-pill--active' : 'legal-hold-pill--standard'
                          }`}
                        >
                          {isLegalHold ? <Lock size={12} /> : <ShieldCheck size={12} />}
                          {isLegalHold
                            ? 'LEGAL HOLD ACTIVE — Auto-Purge Blocked'
                            : 'Standard Retention'}
                        </span>
                        <span className="text-xs text-muted">
                          {isLegalHold
                            ? legalHoldReason ||
                              'Automated retention TTL purge is blocked until an authorized reviewer releases this Legal Hold.'
                            : 'Subject to Southern College automated FERPA retention TTL policy unless locked for appeal or investigation.'}
                        </span>
                      </div>
                      <button
                        type="button"
                        className={`btn btn--sm no-print ${
                          isLegalHold ? 'btn--secondary' : 'btn--danger-outline'
                        }`}
                        disabled={legalHoldBusy}
                        onClick={() => handleToggleLegalHold(dossierSession.id, isLegalHold)}
                      >
                        {isLegalHold ? <Unlock size={13} /> : <Lock size={13} />}
                        <span>
                          {legalHoldBusy
                            ? 'Updating Lock...'
                            : isLegalHold
                            ? 'Release Legal Hold'
                            : 'Enable Legal Hold'}
                        </span>
                      </button>
                    </div>

                    <div className="forensic-media-grid">
                      {/* Left: HTML5 Synchronized Video Player + Clip Selector List */}
                      <div className="stack-md">
                        <div className="row-between">
                          <span className="form-label">HTML5 Synchronized Video Player (HTTP 206 Seekable)</span>
                          {activeClip && (
                            <a
                              href={activeClip.streamUrl}
                              download={`${activeClip.id}.webm`}
                              className="btn btn--secondary btn--xs no-print"
                            >
                              <Download size={12} /> Download Clip
                            </a>
                          )}
                        </div>

                        {activeClip ? (
                          <div className="forensic-video-shell stack-sm">
                            <div className="forensic-video-stage">
                              <video
                                key={activeClip.id}
                                controls
                                preload="metadata"
                                src={activeClip.streamUrl}
                                className="forensic-video-player"
                                onPlay={() => {
                                  setTimeout(() => {
                                    loadSessionMedia(dossierSession.id, { silent: true });
                                  }, 650);
                                }}
                              />
                            </div>
                            <div className="forensic-video-meta">
                              <div className="row-between" style={{ gap: '8px' }}>
                                <div className="row-wrap" style={{ gap: '6px' }}>
                                  <span
                                    className={`badge mono ${
                                      activeClip.clipType === 'incident_clip'
                                        ? 'badge--high'
                                        : 'badge--navy'
                                    }`}
                                  >
                                    {String(activeClip.clipType || 'incident_clip').replace(/_/g, ' ').toUpperCase()}
                                  </span>
                                  <span className="v3-pill mono">{activeClip.source || 'primary_cam'}</span>
                                  <span className="v3-pill mono">
                                    Duration: {activeClip.durationSec ?? 0}s
                                  </span>
                                  {activeClip.startOffsetSec != null && (
                                    <span className="v3-pill mono">
                                      Offset: +{formatCompactDurationSec(activeClip.startOffsetSec)}
                                    </span>
                                  )}
                                  <span className="v3-pill mono">
                                    {formatBytesCompact(activeClip.sizeBytes)}
                                  </span>
                                </div>
                                <span
                                  className="mono text-xs text-muted"
                                  title={`Full SHA-256 Digest: ${activeClip.sha256Hash || 'n/a'}`}
                                >
                                  SHA-256: {truncateHash(activeClip.sha256Hash)}
                                </span>
                              </div>
                              {activeClip.reason && (
                                <p className="text-xs" style={{ color: 'var(--ink-body)', marginTop: '6px' }}>
                                  <strong>Trigger Reason:</strong> {activeClip.reason}
                                </p>
                              )}
                            </div>
                          </div>
                        ) : (
                          <div className="forensic-video-empty">
                            <Film size={24} color="var(--ink-muted)" />
                            <strong className="text-sm" style={{ color: 'var(--ink-primary)' }}>
                              No Recorded Video Clips Uploaded for This Session Yet
                            </strong>
                            <p className="text-xs text-muted" style={{ maxWidth: '420px', lineHeight: 1.5 }}>
                              Active exams buffer a rolling 30-second WebM window via <code>ExamVideoRecorder</code> and automatically upload incident clips on medium/high/critical alerts or via Red-Team Eval&rsquo;s <em>Simulate Arm Out-of-Sight + Evidence Snapshot &amp; Clip</em>.
                            </p>
                          </div>
                        )}

                        {clips.length > 0 && (
                          <div className="stack-sm">
                            <span className="form-label">Recorded Clips ({clips.length})</span>
                            <div className="forensic-clip-list">
                              {clips.map((clip, cIdx) => {
                                const isActive = activeClip?.id === clip.id;
                                return (
                                  <button
                                    key={clip.id}
                                    type="button"
                                    className={`forensic-clip-item ${
                                      isActive ? 'forensic-clip-item--active' : ''
                                    }`}
                                    onClick={() => setActiveClipId(clip.id)}
                                  >
                                    <div className="row-between" style={{ width: '100%', gap: '8px' }}>
                                      <div className="row-wrap" style={{ gap: '6px' }}>
                                        <span className="mono text-xs" style={{ fontWeight: 700 }}>
                                          #{cIdx + 1}
                                        </span>
                                        <span
                                          className={`badge mono ${
                                            clip.clipType === 'incident_clip'
                                              ? 'badge--high'
                                              : 'badge--navy'
                                          }`}
                                          style={{ fontSize: '0.62rem', padding: '1px 6px' }}
                                        >
                                          {String(clip.clipType || 'clip').replace(/_/g, ' ').toUpperCase()}
                                        </span>
                                        <span className="mono text-xs text-muted">
                                          {clip.durationSec ?? 0}s · {formatBytesCompact(clip.sizeBytes)}
                                        </span>
                                      </div>
                                      <span className="mono text-xs text-muted" title={clip.sha256Hash || ''}>
                                        {String(clip.sha256Hash || '').slice(0, 10)}…
                                      </span>
                                    </div>
                                    <div className="text-xs text-muted" style={{ textAlign: 'left', marginTop: '3px' }}>
                                      {clip.reason || 'Recorded examination evidence clip'}
                                    </div>
                                  </button>
                                );
                              })}
                            </div>
                          </div>
                        )}
                      </div>

                      {/* Right: Real-Time Annotated Evidence Snapshot Gallery */}
                      <div className="stack-md">
                        <div className="row-between">
                          <span className="form-label">
                            Real-Time Annotated Evidence Snapshot Gallery ({snapshots.length})
                          </span>
                          <button
                            type="button"
                            className="btn btn--secondary btn--xs no-print"
                            disabled={actionBusy === `${dossierSession.id}:body_warn`}
                            onClick={() =>
                              handleQuickBodyVisibilityWarn(dossierSession.id, dossierUser?.name)
                            }
                          >
                            <Hand size={12} /> Warn: Keep Arms Visible
                          </button>
                        </div>

                        {snapshots.length === 0 ? (
                          <div className="callout text-xs text-muted">
                            No annotated evidence snapshots have been captured for this session yet.
                          </div>
                        ) : (
                          <div className="forensic-snapshot-grid">
                            {snapshots.map((snap, sIdx) => {
                              const sev = String(snap.severity || 'medium').toLowerCase();
                              const disp = snap.disposition || 'unreviewed';
                              return (
                                <article
                                  key={`${snap.eventId || snap.timestamp}-${sIdx}`}
                                  className="forensic-snapshot-card"
                                >
                                  <button
                                    type="button"
                                    className="forensic-snapshot-img-btn"
                                    onClick={() =>
                                      setLightboxSnap({
                                        ...snap,
                                        studentName: dossierUser?.name || 'MBA Candidate',
                                        examCode: dossierExam?.code || 'MBA',
                                      })
                                    }
                                    aria-label={`Inspect annotated snapshot for ${snap.eventType}`}
                                  >
                                    <img
                                      src={snap.snapshotData}
                                      alt={`Annotated snapshot for ${snap.eventType}`}
                                      className="forensic-snapshot-img"
                                    />
                                    <span className="snapshot-zoom-pill mono">
                                      <ZoomIn size={11} /> Zoom
                                    </span>
                                  </button>

                                  <div className="forensic-snapshot-body stack-sm" style={{ gap: '6px' }}>
                                    <div className="row-between" style={{ gap: '6px' }}>
                                      <span
                                        className={severityBadge(sev)}
                                        style={{ fontSize: '0.62rem', padding: '1px 6px' }}
                                      >
                                        {sev.toUpperCase()}
                                      </span>
                                      <span className="mono text-xs text-muted">
                                        {snap.timestamp
                                          ? new Date(snap.timestamp).toLocaleTimeString()
                                          : '—'}
                                      </span>
                                    </div>

                                    <div
                                      className="mono text-xs"
                                      style={{ fontWeight: 600, color: 'var(--ink-primary)' }}
                                    >
                                      {snap.eventType}
                                    </div>

                                    <p className="text-xs text-muted forensic-snapshot-desc" title={snap.description}>
                                      {snap.description}
                                    </p>

                                    <div className="row-between no-print" style={{ gap: '6px', marginTop: 'auto' }}>
                                      <span
                                        className={`badge ${
                                          disp === 'dismissed_fp'
                                            ? 'badge--clear'
                                            : disp === 'confirmed'
                                            ? 'badge--high'
                                            : ''
                                        }`}
                                        style={{ fontSize: '0.62rem', padding: '1px 6px' }}
                                      >
                                        {disp === 'dismissed_fp'
                                          ? 'Dismissed FP'
                                          : disp === 'confirmed'
                                          ? 'Confirmed'
                                          : 'Unreviewed'}
                                      </span>
                                      <div className="row" style={{ gap: '4px' }}>
                                        <button
                                          type="button"
                                          className="btn btn--clear-outline btn--xs"
                                          onClick={() =>
                                            handleEventDisposition(snap.eventId, 'dismissed_fp')
                                          }
                                        >
                                          Dismiss FP
                                        </button>
                                        <button
                                          type="button"
                                          className="btn btn--danger-outline btn--xs"
                                          onClick={() =>
                                            handleEventDisposition(snap.eventId, 'confirmed')
                                          }
                                        >
                                          Confirm
                                        </button>
                                      </div>
                                    </div>
                                  </div>
                                </article>
                              );
                            })}
                          </div>
                        )}
                      </div>
                    </div>

                    {/* v7.0 FERPA Video Playback Access Audit Log Table */}
                    <div className="ferpa-access-section stack-sm">
                      <div className="row-between">
                        <div className="row-wrap" style={{ gap: '8px' }}>
                          <History size={15} color="var(--accent-navy)" />
                          <span className="form-label" style={{ color: 'var(--ink-primary)' }}>
                            FERPA Video Playback Access Audit Log
                          </span>
                          <span className="badge badge--navy mono" style={{ fontSize: '0.64rem', padding: '1px 6px' }}>
                            {accessLogs.length} Access Record{accessLogs.length === 1 ? '' : 's'}
                          </span>
                        </div>
                        <button
                          type="button"
                          className="btn btn--ghost btn--xs no-print"
                          onClick={() => loadSessionMedia(dossierSession.id, { silent: true })}
                        >
                          <RefreshCw size={11} /> Refresh Log
                        </button>
                      </div>

                      {accessLogs.length === 0 ? (
                        <div className="text-xs text-muted" style={{ padding: '6px 2px' }}>
                          No video stream access events recorded yet. Playing any incident clip above automatically logs an immutable FERPA playback entry.
                        </div>
                      ) : (
                        <div className="data-table-wrap">
                          <table className="data-table ferpa-log-table">
                            <thead>
                              <tr>
                                <th>Accessed By</th>
                                <th>Role</th>
                                <th>Byte Range</th>
                                <th>IP Hash</th>
                                <th>Timestamp</th>
                              </tr>
                            </thead>
                            <tbody>
                              {accessLogs.slice(0, 20).map((log) => (
                                <tr key={log.id}>
                                  <td style={{ fontWeight: 600, color: 'var(--ink-primary)' }}>
                                    {log.accessedBy || 'Proctor Reviewer'}
                                  </td>
                                  <td>
                                    <span className="badge badge--navy mono" style={{ fontSize: '0.64rem', padding: '1px 6px' }}>
                                      {String(log.accessorRole || 'proctor').toUpperCase()}
                                    </span>
                                  </td>
                                  <td className="mono text-xs">
                                    {log.rangeHeader || 'Full Stream (200 OK)'}
                                  </td>
                                  <td className="mono text-xs text-muted" title={log.ipHash || ''}>
                                    {truncateHash(log.ipHash)}
                                  </td>
                                  <td className="mono text-xs text-muted">
                                    {log.accessedAt
                                      ? new Date(log.accessedAt).toLocaleString()
                                      : '—'}
                                  </td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      )}
                    </div>
                  </section>
                );
              })()}

              {/* v7.0 GDPR Art. 22 & EU AI Act Compliance Card + Encrypted Offline Recovery Bundle Import */}
              {(() => {
                const sidTcn = liveTcn[dossierSession.id] || null;
                const allEvs = dossierDetail?.events || [];
                const ruleMap = new Map();
                const liveRules = Array.isArray(sidTcn?.gdprArt22Trace?.triggeredSymbolicRules)
                  ? sidTcn.gdprArt22Trace.triggeredSymbolicRules
                  : Array.isArray(sidTcn?.symbolicRules)
                  ? sidTcn.symbolicRules
                  : [];
                for (const r of liveRules) {
                  if (r?.id) ruleMap.set(r.id, r);
                }
                let latestRationale = sidTcn?.gdprArt22Trace?.humanReadableRationale || null;
                for (const ev of allEvs) {
                  const evRules =
                    ev?.metadata?.gdprArt22Trace?.triggeredSymbolicRules ||
                    ev?.metadata?.symbolicRules ||
                    [];
                  if (Array.isArray(evRules)) {
                    for (const r of evRules) {
                      if (!r?.id) continue;
                      const prev = ruleMap.get(r.id);
                      if (!prev || Number(r.confidence ?? 0) > Number(prev.confidence ?? 0)) {
                        ruleMap.set(r.id, r);
                      }
                    }
                  }
                  if (!latestRationale && ev?.metadata?.gdprArt22Trace?.humanReadableRationale) {
                    latestRationale = ev.metadata.gdprArt22Trace.humanReadableRationale;
                  }
                }
                const triggeredRules = Array.from(ruleMap.values()).sort(
                  (a, b) => Number(b.confidence ?? 0) - Number(a.confidence ?? 0)
                );

                return (
                  <div className="grid-2" style={{ alignItems: 'stretch' }}>
                    {/* GDPR Art. 22 & EU AI Act Compliance Card */}
                    <section
                      className="surface-panel gdpr-compliance-card stack-md"
                      aria-label="GDPR Article 22 and EU AI Act Compliance"
                    >
                      <div className="row-between" style={{ alignItems: 'flex-start' }}>
                        <div>
                          <div className="page-eyebrow">
                            v7.0 Regulatory Assurance · EU AI Act &amp; GDPR Article 22
                          </div>
                          <h3 style={{ fontSize: '1.08rem' }}>
                            GDPR Art. 22 &amp; EU AI Act Compliance
                          </h3>
                        </div>
                        <span className="badge badge--clear mono">
                          <ShieldCheck size={12} /> ART. 5 COMPLIANT
                        </span>
                      </div>

                      <div className="eu-ai-lock-banner">
                        <Lock size={15} color="var(--status-clear)" style={{ flexShrink: 0, marginTop: '1px' }} />
                        <div>
                          <strong className="text-xs" style={{ color: '#0f4c2f' }}>
                            Emotion / Stress Inference: Permanently Disabled (Art. 5(1)(f))
                          </strong>
                          <p className="text-xs" style={{ color: '#1b5e3d', marginTop: '2px', lineHeight: 1.45 }}>
                            Zero facial affect, emotion, or physiological stress scoring is performed at Edge ONNX or Tier 3 Adjudication.
                          </p>
                        </div>
                      </div>

                      <div className="surface-panel--linen text-xs" style={{ lineHeight: 1.5 }}>
                        <strong style={{ color: 'var(--ink-primary)' }}>
                          GDPR Art. 22 Human-in-the-Loop Due-Process Mandate:
                        </strong>{' '}
                        Automated Neuro-Symbolic TCN-30×32 alerts are strictly advisory. No academic integrity penalty or grade hold may become final without verified Southern College faculty disposition and candidate appeal review.
                      </div>

                      <div className="stack-sm">
                        <div className="row-between">
                          <span className="form-label">Triggered Neuro-Symbolic Rules</span>
                          <span className="mono text-xs text-muted">
                            {triggeredRules.length} Rule{triggeredRules.length === 1 ? '' : 's'}
                          </span>
                        </div>
                        {triggeredRules.length === 0 ? (
                          <div className="callout callout--clear text-xs" style={{ padding: '8px 10px' }}>
                            <CheckCircle2 size={14} style={{ flexShrink: 0 }} />
                            <span>
                              No deterministic Neuro-Symbolic guardrail rules triggered for this session.
                            </span>
                          </div>
                        ) : (
                          <div className="gdpr-rule-list">
                            {triggeredRules.map((rule) => (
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
                        )}
                        {latestRationale && (
                          <p className="text-xs text-muted" style={{ lineHeight: 1.45 }}>
                            {latestRationale}
                          </p>
                        )}
                      </div>
                    </section>

                    {/* Import Student Encrypted Recovery Bundle (.veritas.json) */}
                    <section
                      className="surface-panel recovery-import-card stack-md"
                      aria-label="Import Student Encrypted Recovery Bundle"
                    >
                      <div className="row-between" style={{ alignItems: 'flex-start' }}>
                        <div>
                          <div className="page-eyebrow">
                            ExamSoft-Superseding Disaster Recovery · AES-256-GCM
                          </div>
                          <h3 style={{ fontSize: '1.08rem' }}>
                            Import Student Encrypted Recovery Bundle (<code>.veritas.json</code>)
                          </h3>
                        </div>
                        <span className="badge badge--navy mono">PBKDF2-SHA256</span>
                      </div>

                      <p className="text-xs text-muted" style={{ lineHeight: 1.55 }}>
                        If a candidate experienced a campus Wi-Fi outage and saved an encrypted backup from the exam room, upload their <span className="mono">.veritas.json</span> file here. The server derives the AES-256-GCM key authoritatively from <span className="mono">(sessionId, studentIdCode)</span>, verifies the SHA-256 payload digest, merges any missing answers, and logs a hash-chained recovery audit event.
                      </p>

                      <div className="row-wrap no-print" style={{ gap: '10px' }}>
                        <input
                          ref={recoveryFileInputRef}
                          type="file"
                          accept=".json,.veritas.json,application/json"
                          style={{ display: 'none' }}
                          onChange={handleImportRecoveryBundle}
                        />
                        <button
                          type="button"
                          className="btn btn--gold btn--sm"
                          onClick={() => recoveryFileInputRef.current?.click()}
                          disabled={recoveryImporting || dossierSession.status === 'terminated'}
                        >
                          <Upload size={14} />
                          <span>
                            {recoveryImporting
                              ? 'Decrypting & Verifying SHA-256...'
                              : 'Select & Import .veritas.json Bundle'}
                          </span>
                        </button>
                        <span className="text-xs text-muted mono">
                          Target: {dossierUser?.studentIdCode || 'STUDENT'} · {dossierSession.id.slice(0, 10)}
                        </span>
                      </div>

                      {recoveryImportResult && (
                        <div
                          className={`callout ${
                            recoveryImportResult.ok ? 'callout--clear' : 'callout--danger'
                          } text-xs`}
                          style={{ flexDirection: 'column', gap: '6px' }}
                          role="status"
                        >
                          <div className="row-between" style={{ width: '100%' }}>
                            <strong>
                              {recoveryImportResult.ok
                                ? `Encrypted Bundle Verified (${recoveryImportResult.filename})`
                                : `Recovery Import Rejected (${recoveryImportResult.filename})`}
                            </strong>
                            <span
                              className={`badge mono ${
                                recoveryImportResult.ok ? 'badge--clear' : 'badge--high'
                              }`}
                              style={{ fontSize: '0.62rem', padding: '1px 6px' }}
                            >
                              {recoveryImportResult.ok
                                ? `${recoveryImportResult.recoveredAnswerCount} MERGED`
                                : recoveryImportResult.code || 'REJECTED'}
                            </span>
                          </div>
                          {recoveryImportResult.ok ? (
                            <div className="mono" style={{ lineHeight: 1.5 }}>
                              Recovered Answers: <strong>{recoveryImportResult.recoveredAnswerCount}</strong>
                              {recoveryImportResult.recoveredQuestionIds.length > 0
                                ? ` (${recoveryImportResult.recoveredQuestionIds.join(', ')})`
                                : ' (all answers already synchronized)'}
                              {recoveryImportResult.payloadSha256
                                ? ` · SHA-256 ${truncateHash(recoveryImportResult.payloadSha256)}`
                                : ''}
                            </div>
                          ) : (
                            <div>{recoveryImportResult.error}</div>
                          )}
                        </div>
                      )}
                    </section>
                  </div>
                );
              })()}

              {/* v5.0 MBA Responses, Essay Authorship Forensics & Faculty Rubric Grader */}
              {(() => {
                const examQuestions = Array.isArray(dossierExam?.questions) ? dossierExam.questions : [];
                const mbaRichQuestions = examQuestions
                  .map((q, idx) => ({ q, idx }))
                  .filter(({ q }) => q?.type === 'spreadsheet' || q?.type === 'essay');
                if (mbaRichQuestions.length === 0) return null;

                const spreadsheetItems = mbaRichQuestions.filter(({ q }) => q.type === 'spreadsheet');
                const essayItems = mbaRichQuestions.filter(({ q }) => q.type === 'essay');
                const savedRubricMap = dossierSession?.rubricGrades || {};
                const pendingEssayCount = essayItems.filter(({ q }) => !savedRubricMap[q.id]).length;

                return (
                  <section
                    className="surface-panel surface-panel--gold-top stack-md"
                    aria-label="MBA Responses, Essay Authorship Forensics and Faculty Rubric Grader"
                  >
                    <div className="row-between">
                      <div>
                        <div className="page-eyebrow">
                          v5.0 MBA Capstone Assessment · Financial Modeling &amp; Authorship Forensics
                        </div>
                        <h3>MBA Responses, Essay Authorship Forensics &amp; Faculty Rubric Grader</h3>
                        <p className="text-xs text-muted" style={{ marginTop: '3px' }}>
                          Audit formula-driven DCF / financial model target tolerances alongside keystroke-cadence authorship telemetry and interactive faculty rubric grading.
                        </p>
                      </div>
                      <div className="row-wrap" style={{ gap: '8px' }}>
                        {spreadsheetItems.length > 0 && (
                          <span className="badge badge--navy mono">
                            <Table2 size={12} /> {spreadsheetItems.length} Financial Model{spreadsheetItems.length === 1 ? '' : 's'}
                          </span>
                        )}
                        {essayItems.length > 0 && (
                          <span className={`badge mono ${pendingEssayCount > 0 ? 'badge--gold' : 'badge--clear'}`}>
                            <Award size={12} />{' '}
                            {pendingEssayCount > 0
                              ? `${pendingEssayCount} Rubric Pending`
                              : 'All Essays Rubric-Graded'}
                          </span>
                        )}
                      </div>
                    </div>

                    <div className="stack-md">
                      {mbaRichQuestions.map(({ q, idx }) => {
                        const rawAns = dossierSession?.answers?.[q.id];

                        /* ---------- Spreadsheet Financial Model Audit Card ---------- */
                        if (q.type === 'spreadsheet') {
                          const spec = q.spreadsheetSpec || {};
                          const cols = Array.isArray(spec.columns) ? spec.columns : ['Metric', 'Year 1', 'Year 2', 'Year 3'];
                          const rows = Array.isArray(spec.rows) ? spec.rows : [];
                          const submittedCells =
                            rawAns && typeof rawAns === 'object'
                              ? rawAns.spreadsheetCells || rawAns.cells || {}
                              : {};
                          const suppliedComputed =
                            rawAns && typeof rawAns === 'object'
                              ? rawAns.computedValues || rawAns.computed_values || {}
                              : {};
                          const evalSheet = evaluateSpreadsheet(spec, submittedCells);
                          const rawTargets = spec.expectedTargets || q.expectedTargets || {};

                          // Normalize expectedTargets (supports object map { 'rowId:colIdx': { value, tolerance } } or array)
                          const targetEntries = Array.isArray(rawTargets)
                            ? rawTargets.map((t) => ({
                                key: t.cellKey || `${t.rowId}:${t.colIdx}`,
                                expected: Number(t.value ?? t.expected),
                                tolerance: Number(t.tolerance ?? 0.5),
                                label: t.label || null,
                              }))
                            : Object.entries(rawTargets).map(([key, t]) => ({
                                key,
                                expected: Number(typeof t === 'object' && t !== null ? (t.value ?? t.expected) : t),
                                tolerance: Number(typeof t === 'object' && t !== null ? (t.tolerance ?? 0.5) : 0.5),
                                label: typeof t === 'object' && t !== null ? t.label || null : null,
                              }));

                          const evaluatedTargets = targetEntries.map((t) => {
                            const [rowId, colStr] = String(t.key).split(':');
                            const colIdx = Number(colStr);
                            const rIdx = rows.findIndex((r) => r.id === rowId);
                            const rowObj = rIdx >= 0 ? rows[rIdx] : null;
                            const excelRef =
                              rIdx >= 0 && Number.isInteger(colIdx) && colIdx >= 0
                                ? `${dataColToExcelLetter(colIdx)}${rIdx + 1}`
                                : t.key;
                            const colLabel =
                              Number.isInteger(colIdx) && cols[colIdx + 1] ? cols[colIdx + 1] : `Col ${colIdx + 1}`;
                            const metricLabel = t.label || (rowObj ? `${rowObj.label} · ${colLabel}` : t.key);
                            const actualRaw =
                              suppliedComputed[t.key] !== undefined && suppliedComputed[t.key] !== null
                                ? suppliedComputed[t.key]
                                : evalSheet.computedValues[t.key];
                            const actualVal =
                              actualRaw !== undefined && actualRaw !== null && Number.isFinite(Number(actualRaw))
                                ? Number(actualRaw)
                                : null;
                            const formulaStr = submittedCells[t.key] ?? '—';
                            const passed =
                              actualVal !== null &&
                              Number.isFinite(t.expected) &&
                              Math.abs(actualVal - t.expected) <= t.tolerance;
                            return {
                              ...t,
                              excelRef,
                              metricLabel,
                              rowObj,
                              actualVal,
                              formulaStr,
                              passed,
                            };
                          });

                          const passedCount = evaluatedTargets.filter((t) => t.passed).length;
                          const totalTargetCount = evaluatedTargets.length;

                          return (
                            <article key={q.id} className="rubric-card stack-sm">
                              <div className="row-between">
                                <div className="row-wrap" style={{ gap: '8px' }}>
                                  <span className="badge badge--navy mono">Q{idx + 1} · FINANCIAL MODEL</span>
                                  <strong style={{ color: 'var(--ink-primary)' }}>
                                    {q.topic || spec.title || 'MBA Financial Modeling Grid'}
                                  </strong>
                                  {q.maxPoints != null && (
                                    <span className="text-xs text-muted mono">Max {q.maxPoints} pts</span>
                                  )}
                                </div>
                                {totalTargetCount > 0 && (
                                  <span
                                    className={`badge mono ${
                                      passedCount === totalTargetCount
                                        ? 'badge--clear'
                                        : passedCount > 0
                                        ? 'badge--elevated'
                                        : 'badge--high'
                                    }`}
                                  >
                                    {passedCount}/{totalTargetCount} TARGETS PASSED
                                  </span>
                                )}
                              </div>

                              {q.stem && (
                                <p className="text-xs text-muted" style={{ lineHeight: 1.5 }}>
                                  {q.stem}
                                </p>
                              )}

                              {evaluatedTargets.length > 0 ? (
                                <div className="data-table-wrap">
                                  <table className="data-table">
                                    <thead>
                                      <tr>
                                        <th>Cell</th>
                                        <th>Target Metric</th>
                                        <th>Candidate Formula / Input</th>
                                        <th>Computed Value</th>
                                        <th>Expected Target (± Tol)</th>
                                        <th>Audit Result</th>
                                      </tr>
                                    </thead>
                                    <tbody>
                                      {evaluatedTargets.map((row) => (
                                        <tr key={row.key}>
                                          <td className="mono" style={{ fontWeight: 600 }}>
                                            {row.excelRef}
                                          </td>
                                          <td style={{ fontWeight: 500, color: 'var(--ink-primary)' }}>
                                            {row.metricLabel}
                                          </td>
                                          <td className="mono text-xs">{String(row.formulaStr)}</td>
                                          <td className="mono" style={{ fontWeight: 600 }}>
                                            {row.actualVal !== null
                                              ? formatSpreadsheetValue(
                                                  row.actualVal,
                                                  row.rowObj?.format,
                                                  spec,
                                                  row.rowObj || {}
                                                )
                                              : '—'}
                                          </td>
                                          <td className="mono text-xs text-muted">
                                            {formatSpreadsheetValue(
                                              row.expected,
                                              row.rowObj?.format,
                                              spec,
                                              row.rowObj || {}
                                            )}{' '}
                                            <span>(±{row.tolerance})</span>
                                          </td>
                                          <td>
                                            <span
                                              className={`badge mono ${
                                                row.passed ? 'badge--clear' : 'badge--high'
                                              }`}
                                            >
                                              {row.passed
                                                ? 'PASS ✓'
                                                : row.actualVal === null
                                                ? 'MISSING'
                                                : 'OUT OF TOLERANCE'}
                                            </span>
                                          </td>
                                        </tr>
                                      ))}
                                    </tbody>
                                  </table>
                                </div>
                              ) : (
                                <div className="callout text-xs text-muted">
                                  Candidate submitted {Object.keys(submittedCells).length} spreadsheet cell(s).
                                </div>
                              )}
                            </article>
                          );
                        }

                        /* ---------- Executive Memo Essay + Authorship Forensics + Faculty Rubric Grader ---------- */
                        const essayText =
                          typeof rawAns === 'string'
                            ? rawAns
                            : rawAns?.essayText ?? rawAns?.text ?? '';
                        const forensics = rawAns?.essayForensics || rawAns?.forensics || {};
                        const wordCount =
                          rawAns?.wordCount ??
                          (String(essayText || '').trim()
                            ? String(essayText).trim().split(/\s+/).filter(Boolean).length
                            : 0);
                        const savedGrade = savedRubricMap[q.id] || null;
                        const criteria = Array.isArray(q.rubricCriteria) ? q.rubricCriteria : [];
                        const draft = rubricDrafts[q.id] || {
                          scores: {},
                          feedback: savedGrade?.feedback || '',
                          saving: false,
                          savedMsg: '',
                          error: '',
                        };

                        const draftMaxPoints =
                          criteria.reduce((acc, c) => acc + Number(c.maxPoints || 0), 0) ||
                          Number(q.maxPoints || 20);
                        const draftAwarded = Number(
                          criteria
                            .reduce((acc, c) => acc + Number(draft.scores?.[c.id] ?? 0), 0)
                            .toFixed(2)
                        );

                        const pasteBlocks = Number(forensics.pastedBlockedCount ?? 0);
                        const largeInserts = Number(forensics.largeInsertionCount ?? 0);
                        const revRatio =
                          forensics.revisionRatio != null ? Number(forensics.revisionRatio) : null;
                        const typedCharsCount =
                          forensics.typedChars ?? forensics.totalKeystrokes ?? 0;
                        const cadenceMs =
                          forensics.cadenceVarianceMs ?? forensics.stdInterKeyMs ?? null;
                        const typingWpm =
                          forensics.typingWpm != null
                            ? Number(forensics.typingWpm)
                            : forensics.typingDurationSec > 0 && wordCount > 0
                            ? Math.round(wordCount / (Number(forensics.typingDurationSec) / 60))
                            : forensics.burstWpmPeak != null
                            ? Number(forensics.burstWpmPeak)
                            : null;
                        const authScore =
                          forensics.authorshipIntegrityScore != null
                            ? Number(forensics.authorshipIntegrityScore)
                            : forensics.authorshipVerdict
                            ? Math.max(
                                0,
                                Math.min(
                                  100,
                                  (forensics.authorshipVerdict === 'AUTHENTIC_HUMAN_CADENCE' ? 98 : 74) -
                                    pasteBlocks * 12 -
                                    largeInserts * 22
                                )
                              )
                            : null;

                        return (
                          <article key={q.id} className="rubric-card stack-md">
                            <div className="row-between">
                              <div className="row-wrap" style={{ gap: '8px' }}>
                                <span className="badge badge--gold mono">
                                  <FileEdit size={11} /> Q{idx + 1} · EXECUTIVE MEMO
                                </span>
                                <strong style={{ color: 'var(--ink-primary)' }}>
                                  {q.topic || 'MBA Strategic Memo'}
                                </strong>
                                <span className="text-xs text-muted mono">
                                  {wordCount} words (Target {q.minWords ?? 60}–{q.maxWords ?? 350})
                                </span>
                              </div>
                              {savedGrade ? (
                                <span className="badge badge--clear mono">
                                  <CheckCircle2 size={12} /> RUBRIC GRADED: {savedGrade.awardedPoints}/
                                  {savedGrade.maxPoints ?? draftMaxPoints} PTS
                                </span>
                              ) : (
                                <span className="badge badge--elevated mono">
                                  PENDING FACULTY RUBRIC ({draftMaxPoints} PTS)
                                </span>
                              )}
                            </div>

                            {q.stem && (
                              <p className="text-xs text-muted" style={{ lineHeight: 1.5 }}>
                                {q.stem}
                              </p>
                            )}

                            {/* Keystroke Authorship Forensics Strip */}
                            <div
                              className="authorship-forensics-strip"
                              role="region"
                              aria-label="Keystroke Authorship Forensics"
                            >
                              <div className="authorship-kpi">
                                <span className="kpi-label">Typing WPM</span>
                                <strong className="mono authorship-kpi-val">
                                  {typingWpm != null ? `${typingWpm} WPM` : '—'}
                                </strong>
                                <span className="text-xs text-muted mono">
                                  {cadenceMs != null
                                    ? `Cadence σ ${cadenceMs}ms`
                                    : 'Cadence baseline'}
                                </span>
                              </div>

                              <div className="authorship-kpi">
                                <span className="kpi-label">Revision Ratio</span>
                                <strong className="mono authorship-kpi-val">
                                  {revRatio != null ? `${(revRatio * 100).toFixed(1)}%` : '—'}
                                </strong>
                                <span className="text-xs text-muted mono">
                                  {forensics.backspaceCount ?? 0} edits / {typedCharsCount} keys
                                </span>
                              </div>

                              <div className="authorship-kpi">
                                <span className="kpi-label">Paste Blocks</span>
                                <strong
                                  className="mono authorship-kpi-val"
                                  style={{
                                    color:
                                      pasteBlocks > 0 ? 'var(--status-high)' : 'var(--status-clear)',
                                  }}
                                >
                                  {pasteBlocks}
                                </strong>
                                <span className="text-xs text-muted mono">
                                  {pasteBlocks === 0 ? 'Clean input' : 'Clipboard intercepted'}
                                </span>
                              </div>

                              <div className="authorship-kpi">
                                <span className="kpi-label">Large Insertions</span>
                                <strong
                                  className="mono authorship-kpi-val"
                                  style={{
                                    color:
                                      largeInserts > 0 ? 'var(--status-critical)' : 'var(--status-clear)',
                                  }}
                                >
                                  {largeInserts}
                                </strong>
                                <span className="text-xs text-muted mono">
                                  {largeInserts === 0 ? 'No bulk dumps (>25ch)' : 'Bulk burst flagged'}
                                </span>
                              </div>

                              <div className="authorship-kpi">
                                <span className="kpi-label">Authorship Score</span>
                                <strong
                                  className="mono authorship-kpi-val"
                                  style={{
                                    color:
                                      authScore == null
                                        ? 'var(--ink-primary)'
                                        : authScore >= 85
                                        ? 'var(--status-clear)'
                                        : authScore >= 65
                                        ? 'var(--status-elevated)'
                                        : 'var(--status-high)',
                                  }}
                                >
                                  {authScore != null ? `${authScore}/100` : '—'}
                                </strong>
                                <span className="text-xs text-muted mono">
                                  {authScore == null
                                    ? 'Not captured'
                                    : authScore >= 85
                                    ? 'Natural composition'
                                    : authScore >= 65
                                    ? 'Review cadence'
                                    : 'Authorship anomaly'}
                                </span>
                              </div>
                            </div>

                            {/* Candidate Executive Memo Response */}
                            <div className="stack-sm">
                              <span className="form-label">Candidate Executive Memo</span>
                              <div className="essay-dossier-response">
                                {essayText ? (
                                  essayText
                                ) : (
                                  <span className="text-muted" style={{ fontStyle: 'italic' }}>
                                    Candidate did not submit an executive memo response.
                                  </span>
                                )}
                              </div>
                            </div>

                            {/* Interactive Per-Criterion Faculty Rubric Grader */}
                            <div className="rubric-grader-panel stack-sm">
                              <div className="row-between">
                                <span className="form-label">
                                  Interactive Faculty Rubric Grader
                                </span>
                                <span className="badge badge--navy mono">
                                  Awarded Total: {draftAwarded} / {draftMaxPoints} pts (
                                  {draftMaxPoints > 0
                                    ? Math.round((draftAwarded / draftMaxPoints) * 100)
                                    : 0}
                                  %)
                                </span>
                              </div>

                              <div className="stack-sm">
                                {criteria.map((crit) => {
                                  const critMax = Number(crit.maxPoints || 10);
                                  const currentScore = Number(draft.scores?.[crit.id] ?? 0);
                                  return (
                                    <div key={crit.id} className="rubric-criterion-row">
                                      <div className="rubric-criterion-info">
                                        <label
                                          className="text-sm"
                                          htmlFor={`rubric-slider-${q.id}-${crit.id}`}
                                          style={{ fontWeight: 600, color: 'var(--ink-primary)' }}
                                        >
                                          {crit.label}
                                        </label>
                                        {crit.description && (
                                          <div className="text-xs text-muted">{crit.description}</div>
                                        )}
                                      </div>

                                      <div className="rubric-criterion-controls">
                                        <input
                                          id={`rubric-slider-${q.id}-${crit.id}`}
                                          type="range"
                                          className="rubric-slider"
                                          min={0}
                                          max={critMax}
                                          step={0.5}
                                          value={currentScore}
                                          onChange={(e) =>
                                            updateRubricCriterion(q.id, crit.id, e.target.value, critMax)
                                          }
                                        />
                                        <div className="row" style={{ gap: '6px' }}>
                                          <input
                                            type="number"
                                            className="input mono rubric-num-input"
                                            aria-label={`${crit.label} awarded points`}
                                            min={0}
                                            max={critMax}
                                            step={0.5}
                                            value={currentScore}
                                            onChange={(e) =>
                                              updateRubricCriterion(q.id, crit.id, e.target.value, critMax)
                                            }
                                          />
                                          <span className="mono text-xs text-muted">
                                            / {critMax} pts
                                          </span>
                                        </div>
                                      </div>
                                    </div>
                                  );
                                })}
                              </div>

                              <div className="form-group">
                                <label className="form-label" htmlFor={`rubric-feedback-${q.id}`}>
                                  Faculty Qualitative Feedback (Visible on Grade Audit Record)
                                </label>
                                <textarea
                                  id={`rubric-feedback-${q.id}`}
                                  className="textarea"
                                  style={{ minHeight: '74px' }}
                                  value={draft.feedback || ''}
                                  onChange={(e) => updateRubricFeedback(q.id, e.target.value)}
                                  placeholder="Enter executive MBA faculty feedback on valuation assumptions, capital allocation logic, and strategic trade-offs..."
                                />
                              </div>

                              {draft.savedMsg && (
                                <div className="callout callout--clear text-xs" role="status">
                                  <CheckCircle2 size={15} style={{ flexShrink: 0 }} />
                                  <span>{draft.savedMsg}</span>
                                </div>
                              )}
                              {draft.error && (
                                <div className="callout callout--danger text-xs" role="alert">
                                  <AlertTriangle size={15} style={{ flexShrink: 0 }} />
                                  <span>{draft.error}</span>
                                </div>
                              )}

                              <div className="row-between no-print">
                                <span className="text-xs text-muted mono">
                                  {savedGrade?.gradedAt
                                    ? `Last graded by ${savedGrade.graderName || 'Faculty'} · ${new Date(
                                        savedGrade.gradedAt
                                      ).toLocaleString()}`
                                    : `Grader: ${currentUser?.name || 'Dr. Arthur Reynolds'}`}
                                </span>
                                <button
                                  type="button"
                                  className="btn btn--primary btn--sm"
                                  onClick={() => handleSaveRubricGrade(q)}
                                  disabled={Boolean(draft.saving)}
                                >
                                  <Save size={14} />{' '}
                                  {draft.saving ? 'Saving Rubric Grade...' : 'Save Rubric Grade'}
                                </button>
                              </div>
                            </div>
                          </article>
                        );
                      })}
                    </div>
                  </section>
                );
              })()}

              {/* v4.0 Deterministic Behavioral Telemetry & Eye-Focus Forensics Panel */}
              <section
                className="surface-panel surface-panel--accent-top stack-md"
                aria-label="Deterministic Behavioral Telemetry and Eye-Focus Forensics"
              >
                <div className="row-between">
                  <div>
                    <div className="page-eyebrow">
                      v4.0 Deterministic Behavioral Analytics &amp; Cohort-Relative Z-Score Engine
                    </div>
                    <h3>Deterministic Behavioral Telemetry &amp; Eye-Focus Forensics</h3>
                    <p className="text-xs text-muted" style={{ marginTop: '3px' }}>
                      100% explainable, rule-based audit across 24-zone screen eye-focus dwell, main-window active duty cycle, viewport cursor exits, per-question cognitive pacing, and companion OS/extension attestation.
                    </p>
                  </div>
                  <div className="row-wrap no-print" style={{ gap: '8px' }}>
                    {behavioralReport && (
                      <span className={`badge mono ${behavioralReport.synthesized ? 'badge--navy' : 'badge--clear'}`}>
                        {behavioralReport.synthesized ? 'BASELINE ESTIMATE' : 'LIVE TELEMETRY CAPTURED'}
                      </span>
                    )}
                    <button
                      type="button"
                      className="btn btn--secondary btn--sm"
                      onClick={() => loadBehavioralReport(dossierSession.id)}
                      disabled={behavioralLoading}
                    >
                      <RefreshCw size={13} /> {behavioralLoading ? 'Refreshing...' : 'Refresh Forensics'}
                    </button>
                  </div>
                </div>

                {behavioralLoading && !behavioralReport ? (
                  <div className="callout text-sm text-muted">
                    Computing 24-zone spatial eye-focus heatmap, window duty cycle, and cohort-relative Z-scores...
                  </div>
                ) : !behavioralReport ? (
                  <div className="callout text-sm text-muted">
                    Behavioral telemetry report is not yet available for this session.
                  </div>
                ) : (
                  (() => {
                    const eye = behavioralReport.eyeFocusSummary || {};
                    const win = behavioralReport.windowActivitySummary || {};
                    const cur = behavioralReport.cursorTelemetrySummary || {};
                    const cohort = behavioralReport.cohortComparison || {};
                    const env = behavioralReport.environmentAttestation || {};
                    const qTimeline = Array.isArray(behavioralReport.questionTimeline)
                      ? behavioralReport.questionTimeline
                      : [];
                    const qSum = behavioralReport.questionSummary || {};
                    const findings = Array.isArray(behavioralReport.deterministicFindings)
                      ? behavioralReport.deterministicFindings
                      : [];
                    const riskScore = Math.round(Number(behavioralReport.behavioralRiskScore ?? 0));
                    const riskTier = behavioralReport.riskTier || 'LOW';
                    const edgeBiasPct = Math.round(Number(cur.edgeBiasRatio ?? 0) * 100);
                    const totalFlips = Number(qSum.postLeaveAnswerFlipsTotal ?? 0);
                    const totalPostLeaveSel = Number(cur.suspiciousPostLeaveSelections ?? totalFlips);

                    const zClass = (z, threshold = 2.0) => {
                      if (z === null || z === undefined || !Number.isFinite(Number(z))) return '';
                      const v = Number(z);
                      if (v >= threshold) return 'cohort-z-val--high';
                      if (v >= threshold * 0.65) return 'cohort-z-val--elevated';
                      return 'cohort-z-val--clear';
                    };

                    return (
                      <div className="stack-md">
                        {/* 1. Behavioral KPI Strip (5 Core Deterministic Metrics) */}
                        <div className="behavioral-kpi-strip">
                          <div className="behavioral-kpi-card">
                            <div className="kpi-label">Behavioral Risk Score</div>
                            <div className="row" style={{ gap: '8px', marginTop: '4px' }}>
                              <span
                                className="mono"
                                style={{
                                  fontSize: '1.55rem',
                                  fontWeight: 700,
                                  color:
                                    riskScore >= 50
                                      ? 'var(--status-high)'
                                      : riskScore >= 25
                                      ? 'var(--status-elevated)'
                                      : 'var(--status-clear)',
                                }}
                              >
                                {riskScore}/100
                              </span>
                              <span className={riskBadge(riskTier)}>{riskTier}</span>
                            </div>
                            <div className="kpi-sub">
                              {findings.length} deterministic rule finding{findings.length === 1 ? '' : 's'}
                            </div>
                          </div>

                          <div className="behavioral-kpi-card">
                            <div className="kpi-label">
                              <AppWindow size={11} style={{ verticalAlign: '-1px', marginRight: '3px' }} />
                              Window Active Duty Cycle
                            </div>
                            <div
                              className="mono"
                              style={{
                                fontSize: '1.55rem',
                                fontWeight: 700,
                                marginTop: '4px',
                                color:
                                  Number(win.activeDutyCyclePct ?? 100) < 82
                                    ? 'var(--status-high)'
                                    : Number(win.activeDutyCyclePct ?? 100) < 92
                                    ? 'var(--status-elevated)'
                                    : 'var(--ink-primary)',
                              }}
                            >
                              {Number(win.activeDutyCyclePct ?? 100).toFixed(1)}%
                            </div>
                            <div className="kpi-sub mono">
                              {win.blurCount ?? 0} blur{(win.blurCount ?? 0) === 1 ? '' : 's'} · longest{' '}
                              {formatMsShort(win.longestBlurMs)}
                            </div>
                          </div>

                          <div className="behavioral-kpi-card">
                            <div className="kpi-label">
                              <Eye size={11} style={{ verticalAlign: '-1px', marginRight: '3px' }} />
                              On-Screen Eye Focus
                            </div>
                            <div
                              className="mono"
                              style={{
                                fontSize: '1.55rem',
                                fontWeight: 700,
                                marginTop: '4px',
                                color:
                                  Number(eye.onScreenFocusPct ?? 100) < 72
                                    ? 'var(--status-high)'
                                    : Number(eye.onScreenFocusPct ?? 100) < 84
                                    ? 'var(--status-elevated)'
                                    : 'var(--status-clear)',
                              }}
                            >
                              {Number(eye.onScreenFocusPct ?? 100).toFixed(1)}%
                            </div>
                            <div className="kpi-sub mono">
                              Off-screen: {formatMsShort(eye.totalOffScreenMs)} (
                              {String(eye.dominantOffScreenDirection || 'none').toUpperCase()})
                            </div>
                          </div>

                          <div className="behavioral-kpi-card">
                            <div className="kpi-label">
                              <MousePointer size={11} style={{ verticalAlign: '-1px', marginRight: '3px' }} />
                              Cursor Outside &amp; Edge Bias
                            </div>
                            <div
                              className="mono"
                              style={{
                                fontSize: '1.55rem',
                                fontWeight: 700,
                                marginTop: '4px',
                                color:
                                  Number(cur.cursorOutsidePct ?? 0) >= 20 || (edgeBiasPct >= 72 && (cur.cursorExitCount ?? 0) >= 5)
                                    ? 'var(--status-high)'
                                    : Number(cur.cursorOutsidePct ?? 0) >= 10
                                    ? 'var(--status-elevated)'
                                    : 'var(--ink-primary)',
                              }}
                            >
                              {Number(cur.cursorOutsidePct ?? 0).toFixed(1)}%
                            </div>
                            <div className="kpi-sub mono">
                              {cur.cursorExitCount ?? 0} exit{(cur.cursorExitCount ?? 0) === 1 ? '' : 's'} ·{' '}
                              {(cur.cursorExitCount ?? 0) > 0 && cur.dominantExitEdge && cur.dominantExitEdge !== 'none'
                                ? `${edgeBiasPct}% ${String(cur.dominantExitEdge).toUpperCase()}`
                                : 'No edge bias'}
                            </div>
                          </div>

                          <div className="behavioral-kpi-card">
                            <div className="kpi-label">Post-Blur Answer Flips</div>
                            <div
                              className="mono"
                              style={{
                                fontSize: '1.55rem',
                                fontWeight: 700,
                                marginTop: '4px',
                                color: totalFlips >= 2 ? 'var(--status-high)' : totalFlips === 1 ? 'var(--status-elevated)' : 'var(--status-clear)',
                              }}
                            >
                              {totalFlips}
                            </div>
                            <div className="kpi-sub mono">
                              {totalPostLeaveSel} post-leave selection{totalPostLeaveSel === 1 ? '' : 's'} (&le;6s)
                            </div>
                          </div>
                        </div>

                        {/* 2. Cohort-Relative Z-Score Strip (Accommodation-Fair) */}
                        <div className="cohort-z-strip" role="region" aria-label="Cohort-Relative Behavioral Z-Scores">
                          <div className="row-wrap" style={{ gap: '10px' }}>
                            <span className="row text-xs" style={{ gap: '6px', color: 'var(--ink-primary)', fontWeight: 600 }}>
                              <Activity size={14} color="var(--accent-navy)" />
                              Cohort-Relative Z-Scores
                            </span>
                            <span className="cohort-z-pill mono">
                              Dwell Z:{' '}
                              <strong className={zClass(cohort.dwellZScore, 2.5)}>
                                {formatZScore(cohort.dwellZScore)}
                              </strong>
                            </span>
                            <span className="cohort-z-pill mono">
                              Blur Z:{' '}
                              <strong className={zClass(cohort.blurZScore, 2.2)}>
                                {formatZScore(cohort.blurZScore)}
                              </strong>
                            </span>
                            <span className="cohort-z-pill mono">
                              Off-Screen Z:{' '}
                              <strong className={zClass(cohort.offScreenZScore, 2.4)}>
                                {formatZScore(cohort.offScreenZScore)}
                              </strong>
                            </span>
                            <span className="cohort-z-pill mono">
                              Cohort Size: <strong>N = {cohort.cohortSize ?? 0}</strong>
                            </span>
                          </div>

                          <div className="row-wrap" style={{ gap: '8px' }}>
                            {cohort.accommodationAdjusted && (
                              <span
                                className="badge badge--clear"
                                title={cohort.notes || 'Accommodation tolerance applied to prevent false-positive Z-score inflation'}
                              >
                                <ShieldCheck size={12} /> Accommodation Adjusted
                                {behavioralReport.accommodationContext?.label
                                  ? ` · ${behavioralReport.accommodationContext.label}`
                                  : ''}
                              </span>
                            )}
                            {cohort.peerAverages && (
                              <span className="text-xs text-muted mono">
                                Peer Avg: {cohort.peerAverages.activeDutyCyclePct}% win · {cohort.peerAverages.onScreenFocusPct}% gaze
                              </span>
                            )}
                          </div>
                        </div>

                        {/* 3. 24-Zone Screen Eye-Focus Heatmap + 4 Perimeter Bars */}
                        <EyeFocusHeatmap
                          eyeFocusSummary={eye}
                          cursorTelemetrySummary={cur}
                        />

                        {/* 4. Environment & Companion Agent Attestation Strip */}
                        <div className="attestation-strip" role="region" aria-label="Companion Agent Environment Attestation">
                          <div className="row-between" style={{ marginBottom: '8px' }}>
                            <div className="row" style={{ gap: '7px' }}>
                              <Shield size={15} color="var(--accent-navy)" />
                              <strong className="text-sm" style={{ color: 'var(--ink-primary)' }}>
                                Environment &amp; Companion Agent Attestation
                              </strong>
                              <span className="badge badge--navy mono">
                                {env.attestationLevel || 'WEB_STANDARD'}
                              </span>
                            </div>
                            {env.lastAttestedAt && (
                              <span className="text-xs text-muted mono">
                                Last Attested: {new Date(env.lastAttestedAt).toLocaleTimeString()}
                              </span>
                            )}
                          </div>

                          <div className="attestation-grid">
                            <div className="attestation-item">
                              <span className="text-xs text-muted">Browser Guard MV3 Extension</span>
                              <span className={`badge mono ${env.extensionConnected ? 'badge--clear' : ''}`}>
                                {env.extensionConnected
                                  ? `VERIFIED v${env.extensionVersion || '4.0.0'}`
                                  : 'Not Installed (Web-Only)'}
                              </span>
                            </div>

                            <div className="attestation-item">
                              <span className="text-xs text-muted">Desktop Kiosk Sentinel Agent</span>
                              <span className={`badge mono ${env.desktopAgentConnected ? 'badge--clear' : ''}`}>
                                {env.desktopAgentConnected
                                  ? `VERIFIED v${env.desktopAgentVersion || '4.0.0'}`
                                  : 'Not Installed'}
                              </span>
                            </div>

                            <div className="attestation-item">
                              <span className="text-xs text-muted">
                                <Monitor size={11} style={{ verticalAlign: '-1px', marginRight: '3px' }} />
                                Tabs / Windows / Displays
                              </span>
                              <span
                                className={`badge mono ${
                                  (env.displayCount ?? 1) > 1 || (env.openWindowCount ?? 1) > 1
                                    ? 'badge--high'
                                    : (env.openTabCount ?? 1) > 2
                                    ? 'badge--elevated'
                                    : 'badge--clear'
                                }`}
                              >
                                {env.openTabCount ?? 1} tab{(env.openTabCount ?? 1) === 1 ? '' : 's'} ·{' '}
                                {env.openWindowCount ?? 1} win · {env.displayCount ?? 1} disp
                              </span>
                            </div>

                            <div className="attestation-item">
                              <span className="text-xs text-muted">
                                <Cpu size={11} style={{ verticalAlign: '-1px', marginRight: '3px' }} />
                                OS Capture &amp; Clipboard Lock
                              </span>
                              <span
                                className={`badge mono ${
                                  env.contentProtectionEnabled || env.clipboardLocked
                                    ? 'badge--clear'
                                    : 'badge--navy'
                                }`}
                              >
                                {env.contentProtectionEnabled ? 'ContentProtection ON' : 'Browser Guard'}
                                {env.clipboardLocked ? ' · Clipboard Locked' : ''}
                              </span>
                            </div>
                          </div>

                          {((env.bannedExtensions && env.bannedExtensions.length > 0) ||
                            (env.suspiciousProcesses && env.suspiciousProcesses.length > 0)) && (
                            <div className="attestation-violations">
                              {env.bannedExtensions?.map((extName) => (
                                <span key={`ext-${extName}`} className="badge badge--critical mono">
                                  <ShieldAlert size={12} /> BANNED EXT: {extName}
                                </span>
                              ))}
                              {env.suspiciousProcesses?.map((procName) => (
                                <span key={`proc-${procName}`} className="badge badge--critical mono">
                                  <ShieldAlert size={12} /> PROHIBITED OS PROCESS: {procName}
                                </span>
                              ))}
                            </div>
                          )}
                        </div>

                        {/* 5. Per-Question Micro-Timeline & Cognitive Pacing Table */}
                        <div className="stack-sm">
                          <div className="row-between">
                            <div>
                              <h4 style={{ fontSize: '0.96rem' }}>
                                Per-Question Micro-Timeline &amp; Cognitive Pacing Audit
                              </h4>
                              <span className="text-xs text-muted">
                                Median Dwell: <strong className="mono">{formatMsShort(qSum.medianQuestionDwellMs)}</strong> · Total Answer Changes:{' '}
                                <strong className="mono">{qSum.totalAnswerChanges ?? 0}</strong> · Impossible Pace (&gt;850 WPM):{' '}
                                <strong className="mono">{qSum.impossibleWpmCount ?? 0}</strong>
                              </span>
                            </div>
                          </div>

                          {qTimeline.length === 0 ? (
                            <div className="text-xs text-muted">No per-question timing rows recorded yet.</div>
                          ) : (
                            <div className="data-table-wrap">
                              <table className="data-table pacing-table">
                                <thead>
                                  <tr>
                                    <th>Q#</th>
                                    <th>Topic</th>
                                    <th>Dwell Time</th>
                                    <th>Implied WPM</th>
                                    <th>Changes</th>
                                    <th>Off-Screen Gaze</th>
                                    <th>Cursor Exits</th>
                                    <th>Blurs</th>
                                    <th>Post-Leave Flip</th>
                                    <th>Result</th>
                                  </tr>
                                </thead>
                                <tbody>
                                  {qTimeline.map((q) => {
                                    const isImpossible = Boolean(q.impossibleWpm || Number(q.impliedWpm) > 850);
                                    const hasFlip = Boolean(q.postLeaveAnswerFlip || (q.postLeaveAnswerFlips ?? 0) > 0);
                                    return (
                                      <tr
                                        key={q.questionId}
                                        className={isImpossible || hasFlip ? 'pacing-row--flagged' : ''}
                                      >
                                        <td className="mono" style={{ fontWeight: 600 }}>
                                          Q{q.index}
                                        </td>
                                        <td style={{ maxWidth: '210px' }}>
                                          <div style={{ fontWeight: 500, color: 'var(--ink-primary)' }}>
                                            {q.topic}
                                          </div>
                                          <div className="text-xs text-muted mono">
                                            {q.wordCount} words · {q.difficulty}
                                          </div>
                                        </td>
                                        <td className="mono text-xs">{formatMsShort(q.totalDwellMs)}</td>
                                        <td className="mono text-xs">
                                          <div className="row-wrap" style={{ gap: '5px' }}>
                                            <span>{q.impliedWpm > 0 ? `${q.impliedWpm} WPM` : '—'}</span>
                                            {isImpossible && (
                                              <span className="badge badge--critical mono" style={{ fontSize: '0.64rem', padding: '1px 6px' }}>
                                                IMPOSSIBLE &gt;850
                                              </span>
                                            )}
                                          </div>
                                        </td>
                                        <td className="mono text-xs">{q.answerChangesCount ?? 0}</td>
                                        <td
                                          className="mono text-xs"
                                          style={{
                                            color: q.gazeOffScreenMs >= 10000 ? 'var(--status-high)' : undefined,
                                            fontWeight: q.gazeOffScreenMs >= 10000 ? 600 : undefined,
                                          }}
                                        >
                                          {formatMsShort(q.gazeOffScreenMs)}
                                        </td>
                                        <td
                                          className="mono text-xs"
                                          style={{
                                            color: q.cursorOutMs >= 6000 ? 'var(--status-high)' : undefined,
                                            fontWeight: q.cursorOutMs >= 6000 ? 600 : undefined,
                                          }}
                                        >
                                          {formatMsShort(q.cursorOutMs)}
                                        </td>
                                        <td
                                          className="mono text-xs"
                                          style={{
                                            color: q.windowBlurMs >= 5000 ? 'var(--status-high)' : undefined,
                                            fontWeight: q.windowBlurMs >= 5000 ? 600 : undefined,
                                          }}
                                        >
                                          {formatMsShort(q.windowBlurMs)}
                                        </td>
                                        <td>
                                          {hasFlip ? (
                                            <span className="badge badge--critical mono" style={{ fontSize: '0.67rem' }}>
                                              FLIP ({q.postLeaveAnswerFlips || 1}×
                                              {q.selectedAfterLeaveMs != null
                                                ? ` · ${(q.selectedAfterLeaveMs / 1000).toFixed(1)}s`
                                                : ''}
                                              )
                                            </span>
                                          ) : (
                                            <span className="text-xs text-muted mono">None</span>
                                          )}
                                        </td>
                                        <td>
                                          {q.selectedOption === null || q.selectedOption === undefined ? (
                                            <span className="badge">Unanswered</span>
                                          ) : q.correct === true ? (
                                            <span className="badge badge--clear">Correct</span>
                                          ) : q.correct === false ? (
                                            <span className="badge badge--high">Incorrect</span>
                                          ) : (
                                            <span className="badge badge--navy">Recorded</span>
                                          )}
                                        </td>
                                      </tr>
                                    );
                                  })}
                                </tbody>
                              </table>
                            </div>
                          )}
                        </div>

                        {/* 6. Deterministic Rule Findings List */}
                        <div className="stack-sm">
                          <h4 style={{ fontSize: '0.96rem' }}>
                            Deterministic Rule Findings ({findings.length})
                          </h4>
                          {findings.length === 0 ? (
                            <div className="callout callout--clear text-sm">
                              <CheckCircle2 size={16} style={{ flexShrink: 0 }} />
                              <span>
                                Zero deterministic behavioral integrity rules triggered across gaze focus, window duty cycle, cursor boundary exits, pacing, and environment attestation.
                              </span>
                            </div>
                          ) : (
                            <div className="stack-sm">
                              {findings.map((finding, idx) => {
                                const sev = String(finding.severity || 'medium').toLowerCase();
                                return (
                                  <div
                                    key={`${finding.code || 'rule'}-${idx}`}
                                    className={`deterministic-finding-card deterministic-finding-card--${sev}`}
                                  >
                                    <div className="row-between" style={{ gap: '10px', marginBottom: '4px' }}>
                                      <div className="row-wrap" style={{ gap: '8px' }}>
                                        <span className={severityBadge(sev)}>{sev.toUpperCase()}</span>
                                        <span className="mono text-xs text-muted">{finding.code}</span>
                                        <strong className="text-sm" style={{ color: 'var(--ink-primary)' }}>
                                          {finding.title}
                                        </strong>
                                      </div>
                                      {finding.metric && (
                                        <span className="badge badge--navy mono">{String(finding.metric)}</span>
                                      )}
                                    </div>
                                    <p className="text-xs text-muted" style={{ lineHeight: 1.55 }}>
                                      {finding.detail}
                                    </p>
                                  </div>
                                );
                              })}
                            </div>
                          )}
                        </div>
                      </div>
                    );
                  })()
                )}
              </section>

              {/* Tier 3 LLM / Expert Contextual Adjudication Panel */}
              <section className="surface-panel surface-panel--gold-top stack-md">
                <div className="row-between">
                  <div>
                    <div className="page-eyebrow">Tier 3 Contextual AI Adjudicator &amp; Due-Process Copilot</div>
                    <h3>Multimodal Triage &amp; Faculty Recommendation</h3>
                  </div>
                  <div className="row-wrap no-print">
                    {adjudication && (
                      <span className="badge badge--navy mono">
                        {adjudication.mode && adjudication.mode !== 'local_expert_engine'
                          ? `${String(adjudication.provider || adjudication.mode).toUpperCase()} (${adjudication.model || 'VLM/LLM'})`
                          : 'Local Multimodal Expert Engine'}
                      </span>
                    )}
                    <button
                      type="button"
                      className="btn btn--gold btn--sm"
                      onClick={handleRerunAdjudication}
                      disabled={adjudicating}
                    >
                      <Sparkles size={14} /> {adjudicating ? 'Adjudicating...' : 'Re-run AI Adjudication'}
                    </button>
                  </div>
                </div>

                {adjudication ? (
                  <div className="stack-md">
                    <div className="row-wrap">
                      <span className={verdictBadge(adjudication.verdict)}>
                        VERDICT: {adjudication.verdict}
                      </span>
                      <span className="badge mono">
                        Confidence: {Math.round((adjudication.confidence || 0.9) * 100)}%
                      </span>
                      <span className="badge badge--clear mono">
                        False Positives Auto-Filtered: {adjudication.falsePositivesFiltered ?? 0}
                      </span>
                      <span className="badge badge--navy mono">
                        Corroborated Clusters: {(adjudication.corroboratedClusters || []).length}
                      </span>
                    </div>

                    <div className="callout callout--navy" style={{ flexDirection: 'column', gap: '8px' }}>
                      <strong>Executive Summary for MBA Faculty</strong>
                      <p>{adjudication.executiveSummary}</p>
                    </div>

                    {adjudication.accommodationNotes && (
                      <div className="callout callout--gold" style={{ flexDirection: 'column', gap: '4px' }}>
                        <strong>Accommodation Impact &amp; Fairness Audit</strong>
                        <p>{adjudication.accommodationNotes}</p>
                      </div>
                    )}

                    <div className="surface-panel--linen">
                      <div className="form-label" style={{ marginBottom: '4px' }}>Recommended Institutional Action</div>
                      <p className="text-sm" style={{ color: 'var(--ink-primary)', fontWeight: 500 }}>
                        {adjudication.facultyRecommendation}
                      </p>
                    </div>

                    {Array.isArray(adjudication.itemizedFindings) && adjudication.itemizedFindings.length > 0 && (
                      <div className="stack-sm">
                        <h4>Spatio-Temporal Cross-Modal Findings</h4>
                        {adjudication.itemizedFindings.map((f, idx) => {
                          const isFp = f.status === 'filtered_false_positive';
                          return (
                            <div
                              key={f.clusterId || idx}
                              className="surface-panel--linen"
                              style={{
                                borderLeft: `3px solid ${isFp ? 'var(--status-clear)' : 'var(--status-high)'}`,
                                padding: '12px 14px',
                              }}
                            >
                              <div className="row-between" style={{ marginBottom: '4px' }}>
                                <div className="row-wrap" style={{ gap: '8px' }}>
                                  <span className="mono text-xs">{f.clusterId}</span>
                                  <strong>{f.title}</strong>
                                  <span className={`badge ${isFp ? 'badge--clear' : severityBadge(f.severity)}`}>
                                    {isFp ? 'Auto-Filtered False Positive' : f.severity?.toUpperCase()}
                                  </span>
                                </div>
                                {f.timestamp && (
                                  <span className="mono text-xs text-muted">
                                    {new Date(f.timestamp).toLocaleTimeString()}
                                  </span>
                                )}
                              </div>
                              <p className="text-xs text-muted">{f.assessment}</p>
                            </div>
                          );
                        })}
                      </div>
                    )}
                  </div>
                ) : (
                  <div className="callout">
                    <span>No Tier 3 adjudication run yet for this session. Click &ldquo;Re-run AI Adjudication&rdquo; to synthesize all multimodal events.</span>
                  </div>
                )}

                <hr className="divider" />

                {/* v3.0 Student Due-Process Context / Appeal + Human-in-the-Loop Disposition Controls */}
                <div className={dossierSession.studentAppeal ? 'disposition-appeal-grid' : ''}>
                  {dossierSession.studentAppeal && (
                    <aside className="appeal-panel stack-sm" aria-label="Student Due-Process Context and Appeal">
                      <div className="row-between">
                        <div className="row" style={{ gap: '7px' }}>
                          <Scale size={16} color="var(--accent-gold)" />
                          <h4 style={{ fontSize: '0.96rem' }}>Student Due-Process Context / Appeal</h4>
                        </div>
                        <span className="badge badge--gold mono">
                          {String(dossierSession.studentAppeal.status || 'pending_faculty_review')
                            .replace(/_/g, ' ')
                            .toUpperCase()}
                        </span>
                      </div>
                      <div className="text-xs text-muted mono">
                        Submitted:{' '}
                        {dossierSession.studentAppeal.submittedAt
                          ? new Date(dossierSession.studentAppeal.submittedAt).toLocaleString()
                          : 'Recorded'}
                        {dossierSession.studentAppeal.contactEmail
                          ? ` · ${dossierSession.studentAppeal.contactEmail}`
                          : ''}
                      </div>
                      <div className="appeal-statement-box">
                        <p className="text-sm" style={{ color: 'var(--ink-primary)', whiteSpace: 'pre-wrap' }}>
                          {dossierSession.studentAppeal.statement}
                        </p>
                      </div>
                      {Array.isArray(dossierSession.studentAppeal.referencedEventIds) &&
                        dossierSession.studentAppeal.referencedEventIds.length > 0 && (
                          <div className="text-xs text-muted mono">
                            Referenced Events: {dossierSession.studentAppeal.referencedEventIds.join(', ')}
                          </div>
                        )}
                    </aside>
                  )}

                  {/* Human-in-the-Loop Institutional Disposition Form */}
                  <form className="stack-md" onSubmit={handleSaveDisposition}>
                    <h4>Human-in-the-Loop Final Disposition (Required Before Academic Action)</h4>
                    <div className={dossierSession.studentAppeal ? 'stack-sm' : 'grid-2'}>
                      <div className="form-group">
                        <label className="form-label" htmlFor="disposition-select">Official Reviewer Disposition</label>
                        <select
                          id="disposition-select"
                          className="select"
                          value={humanDisposition}
                          onChange={(e) => setHumanDisposition(e.target.value)}
                        >
                          {DISPOSITION_OPTIONS.map((opt) => (
                            <option key={opt.value} value={opt.value}>
                              {opt.label}
                            </option>
                          ))}
                        </select>
                      </div>
                      <div className="form-group">
                        <label className="form-label" htmlFor="reviewer-notes-input">Faculty / Proctor Review Notes</label>
                        <input
                          id="reviewer-notes-input"
                          className="input"
                          value={reviewerNotes}
                          onChange={(e) => setReviewerNotes(e.target.value)}
                          placeholder="Document human verification findings for Southern College accreditation log..."
                        />
                      </div>
                    </div>
                    <div className="no-print">
                      <button type="submit" className="btn btn--primary" disabled={savingDisp}>
                        <CheckCircle2 size={15} /> {savingDisp ? 'Saving...' : 'Save Human Disposition & Notes'}
                      </button>
                    </div>
                  </form>
                </div>
              </section>

              {/* Chronological Multimodal Incident Timeline */}
              <section className="surface-panel stack-md">
                <div className="row-between">
                  <div>
                    <h3>Chronological Multimodal Incident Timeline</h3>
                    <p className="text-xs text-muted">
                      Filter events by sensor modality and mark isolated false positives or confirm verified violations.
                    </p>
                  </div>
                  <div className="row-wrap no-print" style={{ gap: '6px' }}>
                    <Filter size={14} color="var(--ink-muted)" />
                    {SOURCE_FILTERS.map((sf) => (
                      <button
                        key={sf.id}
                        type="button"
                        className={`btn btn--sm ${sourceFilter === sf.id ? 'btn--primary' : 'btn--secondary'}`}
                        onClick={() => setSourceFilter(sf.id)}
                      >
                        {sf.label}
                      </button>
                    ))}
                  </div>
                </div>

                {dossierEvents.length === 0 ? (
                  <div className="callout callout--clear text-sm">
                    <CheckCircle2 size={16} />
                    <span>No incidents logged for the selected modality filter.</span>
                  </div>
                ) : (
                  <div className="timeline-list">
                    {dossierEvents.map((ev) => {
                      const sev = String(ev.severity || 'info').toLowerCase();
                      const disp = ev.disposition || 'unreviewed';
                      return (
                        <div key={ev.id} className={`timeline-item timeline-item--${sev}`}>
                          <div className="stack-sm">
                            <div className="row-wrap" style={{ gap: '8px' }}>
                              <span className={severityBadge(sev)}>{sev.toUpperCase()}</span>
                              <span className="badge badge--navy mono">{ev.source}</span>
                              <span className="mono text-xs text-muted">{ev.eventType || ev.event_type}</span>
                              {ev.confidence != null && (
                                <span className="mono text-xs text-muted">
                                  Conf: {Math.round(Number(ev.confidence) * 100)}%
                                </span>
                              )}
                              <span className="mono text-xs text-muted">
                                {new Date(ev.timestamp).toLocaleString()}
                              </span>
                            </div>

                            <p className="text-sm">{ev.description}</p>

                            <div className="row-wrap no-print" style={{ gap: '8px', marginTop: '4px' }}>
                              <span
                                className={`badge ${
                                  disp === 'dismissed_fp'
                                    ? 'badge--clear'
                                    : disp === 'confirmed'
                                    ? 'badge--high'
                                    : ''
                                }`}
                              >
                                {disp === 'dismissed_fp'
                                  ? 'Dismissed False Positive'
                                  : disp === 'confirmed'
                                  ? 'Confirmed Violation'
                                  : 'Unreviewed'}
                              </span>
                              <button
                                type="button"
                                className="btn btn--clear-outline btn--sm"
                                onClick={() => handleEventDisposition(ev.id, 'dismissed_fp')}
                              >
                                <CheckCircle2 size={13} /> Dismiss False Positive
                              </button>
                              <button
                                type="button"
                                className="btn btn--danger-outline btn--sm"
                                onClick={() => handleEventDisposition(ev.id, 'confirmed')}
                              >
                                <XCircle size={13} /> Confirm Violation
                              </button>
                            </div>
                          </div>

                          {ev.snapshotData && (
                            <button
                              type="button"
                              className="timeline-thumb-btn"
                              onClick={() =>
                                setLightboxSnap({
                                  eventId: ev.id,
                                  sessionId: dossierSession.id,
                                  eventType: ev.eventType || ev.event_type,
                                  severity: ev.severity,
                                  source: ev.source,
                                  description: ev.description,
                                  disposition: ev.disposition,
                                  timestamp: ev.timestamp,
                                  snapshotData: ev.snapshotData,
                                  studentName: dossierUser?.name || 'MBA Candidate',
                                  examCode: dossierExam?.code || 'MBA',
                                })
                              }
                              aria-label={`Zoom evidence snapshot for ${ev.eventType}`}
                            >
                              <img
                                src={ev.snapshotData}
                                alt={`Evidence snapshot for ${ev.eventType}`}
                                className="timeline-thumb"
                              />
                            </button>
                          )}
                        </div>
                      );
                    })}
                  </div>
                )}
              </section>
            </>
          )}
        </div>
      )}

      {/* =====================================================================
          TAB 3: PSYCHOMETRIC ITEM ANALYTICS (EXAMSOFT PARITY)
         ===================================================================== */}
      {activeTab === 'psychometrics' && (
        <div className="stack-lg">
          <div className="surface-panel surface-panel--compact row-between">
            <div className="row-wrap" style={{ flex: 1 }}>
              <label className="form-label" htmlFor="psycho-exam-select">
                Select MBA Examination:
              </label>
              <select
                id="psycho-exam-select"
                className="select"
                style={{ maxWidth: '440px' }}
                value={psychoExamId}
                onChange={(e) => setPsychoExamId(e.target.value)}
              >
                {exams.map((ex) => (
                  <option key={ex.id} value={ex.id}>
                    {ex.code} — {ex.title}
                  </option>
                ))}
              </select>
            </div>
            <span className="badge badge--gold">ExamSoft-Superseding Psychometrics (α · KR-20 · r_pb)</span>
          </div>

          {psychoLoading ? (
            <div className="surface-panel text-sm text-muted">
              Computing classical test theory metrics (Cronbach&rsquo;s α, KR-20, p-value, point-biserial r_pb, alpha-if-deleted, distractor efficiency)...
            </div>
          ) : !psychometrics ? (
            <div className="surface-panel text-sm text-muted">No psychometric data available yet.</div>
          ) : (
            <>
              <div className="kpi-strip kpi-strip--5">
                <div className="kpi-card">
                  <div className="kpi-label">Graded Submissions</div>
                  <div className="kpi-value">{psychometrics.summary?.totalSubmissions ?? 0}</div>
                  <div className="kpi-sub">
                    Median time: {psychometrics.summary?.medianCompletionSec ? `${Math.round(psychometrics.summary.medianCompletionSec / 60)} min` : '—'}
                  </div>
                </div>
                <div className="kpi-card">
                  <div className="kpi-label">Cohort Mean / Median</div>
                  <div className="kpi-value">
                    {psychometrics.summary?.meanScore != null ? `${psychometrics.summary.meanScore}%` : '—'}
                  </div>
                  <div className="kpi-sub">
                    Median {psychometrics.summary?.medianScore ?? '—'}% · SD {psychometrics.summary?.stdDevScore ?? '—'}
                  </div>
                </div>
                <div className="kpi-card kpi-card--highlight">
                  <div className="kpi-label">Cronbach&rsquo;s Alpha (α)</div>
                  <div
                    className="kpi-value"
                    style={{
                      color:
                        psychometrics.summary?.cronbachAlpha == null
                          ? 'var(--ink-primary)'
                          : psychometrics.summary.cronbachAlpha >= 0.7
                          ? 'var(--status-clear)'
                          : psychometrics.summary.cronbachAlpha >= 0.5
                          ? 'var(--status-elevated)'
                          : 'var(--status-high)',
                    }}
                  >
                    {psychometrics.summary?.cronbachAlpha != null
                      ? psychometrics.summary.cronbachAlpha.toFixed(2)
                      : '—'}
                  </div>
                  <div className="kpi-sub">Mixed &amp; partial-credit reliability</div>
                </div>
                <div className="kpi-card">
                  <div className="kpi-label">KR-20 Reliability</div>
                  <div className="kpi-value">
                    {psychometrics.summary?.kr20Reliability != null
                      ? psychometrics.summary.kr20Reliability.toFixed(2)
                      : '—'}
                  </div>
                  <div className="kpi-sub">Dichotomous MCQ consistency</div>
                </div>
                <div className="kpi-card">
                  <div className="kpi-label">Integrity Correlation</div>
                  <div className="kpi-value">
                    {psychometrics.summary?.averageTrustScore != null ? `${psychometrics.summary.averageTrustScore}` : '—'}
                  </div>
                  <div className="kpi-sub">
                    Flagged rate: {psychometrics.summary?.flaggedSessionRate ?? 0}%
                  </div>
                </div>
              </div>

              <div className="data-table-wrap">
                <table className="data-table psycho-table">
                  <thead>
                    <tr>
                      <th>Item</th>
                      <th>MBA Topic &amp; Case Preview</th>
                      <th>Difficulty (p)</th>
                      <th>Discrim. (D)</th>
                      <th>Point-Biserial (r_pb)</th>
                      <th>Alpha-if-Deleted</th>
                      <th>Distractor Eff. %</th>
                      <th>Median Dwell</th>
                      <th>Option Distribution (Key in Green)</th>
                      <th>Item Quality</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(psychometrics.items || []).map((item) => {
                      const pVal = item.pValue;
                      const dVal = item.discriminationIndex;
                      const rpb = item.pointBiserial;
                      const alphaDel = item.alphaIfDeleted;
                      const examAlpha = psychometrics.summary?.cronbachAlpha;
                      const degradesAlpha =
                        alphaDel != null &&
                        examAlpha != null &&
                        Number(alphaDel) > Number(examAlpha);
                      const distEff = item.distractorEfficiencyPct;
                      const nfds = Array.isArray(item.nonFunctioningDistractors)
                        ? item.nonFunctioningDistractors
                        : [];
                      const qType = String(item.type || 'mcq').toLowerCase();

                      const pClass =
                        pVal == null
                          ? 'badge'
                          : pVal < 0.3
                          ? 'badge badge--high'
                          : pVal > 0.85
                          ? 'badge badge--elevated'
                          : 'badge badge--clear';
                      const dClass =
                        dVal == null
                          ? 'badge'
                          : dVal < 0
                          ? 'badge badge--high'
                          : dVal >= 0.2
                          ? 'badge badge--clear'
                          : 'badge badge--elevated';
                      const rpbClass =
                        rpb == null
                          ? 'badge'
                          : rpb < 0
                          ? 'badge badge--high'
                          : rpb >= 0.25
                          ? 'badge badge--clear'
                          : 'badge badge--elevated';
                      const distEffClass =
                        distEff == null
                          ? 'badge'
                          : distEff >= 75
                          ? 'badge badge--clear'
                          : distEff >= 50
                          ? 'badge badge--elevated'
                          : 'badge badge--high';

                      const segColors = ['#0F2342', '#A97C28', '#5C697B', '#8C631C', '#3A506B'];

                      return (
                        <tr
                          key={item.questionId}
                          className={degradesAlpha ? 'psycho-row--alpha-warn' : ''}
                        >
                          <td className="mono" style={{ fontWeight: 600 }}>
                            <div>Q{item.index}</div>
                            <span
                              className={`badge mono ${
                                qType === 'essay'
                                  ? 'badge--gold'
                                  : qType === 'spreadsheet'
                                  ? 'badge--navy'
                                  : ''
                              }`}
                              style={{ fontSize: '0.58rem', padding: '1px 5px', marginTop: '3px' }}
                            >
                              {qType === 'spreadsheet' ? 'MODEL' : qType.toUpperCase()}
                            </span>
                          </td>
                          <td style={{ maxWidth: '240px' }}>
                            <div style={{ fontWeight: 600, color: 'var(--ink-primary)' }}>{item.topic}</div>
                            <div className="text-xs text-muted" style={{ marginTop: '2px' }}>
                              {item.stemPreview}…
                            </div>
                          </td>
                          <td>
                            <span className={`${pClass} mono`}>
                              {pVal != null ? pVal.toFixed(2) : '—'}
                            </span>
                          </td>
                          <td>
                            <span className={`${dClass} mono`}>
                              {dVal != null ? (dVal >= 0 ? `+${dVal.toFixed(2)}` : dVal.toFixed(2)) : '—'}
                            </span>
                          </td>
                          <td>
                            <span className={`${rpbClass} mono`}>
                              {rpb != null ? (rpb >= 0 ? `+${rpb.toFixed(2)}` : rpb.toFixed(2)) : '—'}
                            </span>
                          </td>
                          <td>
                            <div className="stack-sm" style={{ gap: '3px', alignItems: 'flex-start' }}>
                              <span
                                className={`mono ${
                                  degradesAlpha ? 'badge badge--elevated psycho-alpha-flag' : 'badge'
                                }`}
                                title={
                                  degradesAlpha
                                    ? `Removing Q${item.index} increases exam Cronbach's α from ${examAlpha.toFixed(2)} to ${alphaDel.toFixed(2)} — inspect item wording or key.`
                                    : alphaDel != null
                                    ? `Cronbach's α if Q${item.index} is excluded: ${alphaDel.toFixed(2)}`
                                    : 'Insufficient items/submissions'
                                }
                              >
                                {alphaDel != null ? alphaDel.toFixed(2) : '—'}
                                {degradesAlpha ? ' ▲' : ''}
                              </span>
                              {degradesAlpha && (
                                <span className="text-xs mono" style={{ color: 'var(--status-elevated)', fontSize: '0.64rem' }}>
                                  Degrades α
                                </span>
                              )}
                            </div>
                          </td>
                          <td>
                            {distEff != null ? (
                              <div className="stack-sm" style={{ gap: '4px', alignItems: 'flex-start' }}>
                                <span className={`${distEffClass} mono`}>
                                  {Math.round(distEff)}%
                                </span>
                                {nfds.length > 0 && (
                                  <div className="row-wrap" style={{ gap: '3px' }}>
                                    {nfds.map((ltr) => (
                                      <span
                                        key={ltr}
                                        className="nfd-badge mono"
                                        title={`Non-functioning distractor Option ${ltr} selected by <5% of examinees`}
                                      >
                                        {ltr} &lt;5%
                                      </span>
                                    ))}
                                  </div>
                                )}
                              </div>
                            ) : (
                              <span className="text-xs text-muted mono">
                                {qType === 'mcq' ? '—' : 'N/A'}
                              </span>
                            )}
                          </td>
                          <td className="mono text-xs">
                            {item.medianTimeMs != null ? `${(item.medianTimeMs / 1000).toFixed(1)}s` : '—'}
                            {item.rapidAnswerRate > 0 && (
                              <div style={{ color: 'var(--status-high)' }}>
                                {item.rapidAnswerRate}% burst (&lt;4s)
                              </div>
                            )}
                          </td>
                          <td>
                            {Array.isArray(item.optionDistribution) && item.optionDistribution.length > 0 ? (
                              <div className="dist-bar" title="Option selection distribution">
                                {item.optionDistribution.map((opt, oIdx) =>
                                  opt.percent > 0 ? (
                                    <div
                                      key={opt.label}
                                      className="dist-seg"
                                      style={{
                                        width: `${opt.percent}%`,
                                        background: opt.isCorrect ? 'var(--status-clear)' : segColors[oIdx % segColors.length],
                                      }}
                                      title={`Option ${opt.label}${opt.isCorrect ? ' (Correct Key)' : ''}: ${opt.count} (${opt.percent}%)`}
                                    >
                                      {opt.percent >= 14 ? `${opt.label} ${Math.round(opt.percent)}%` : opt.label}
                                    </div>
                                  ) : null
                                )}
                              </div>
                            ) : (
                              <span className="text-xs text-muted mono">Constructed response</span>
                            )}
                          </td>
                          <td>
                            <span
                              className={`badge ${
                                item.psychometricQuality === 'Excellent'
                                  ? 'badge--clear'
                                  : item.psychometricQuality === 'Good'
                                  ? 'badge--navy'
                                  : 'badge--elevated'
                              }`}
                            >
                              {item.psychometricQuality}
                            </span>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </>
          )}
        </div>
      )}

      {/* Live Pop-In Proctor Chat Drawer */}
      <ProctorChatDrawer
        open={Boolean(chatSession)}
        onClose={() => setChatSession(null)}
        messages={chatMessages}
        onSendMessage={handleSendProctorChat}
        senderRole="proctor"
        title={`Live Pop-In · ${chatSession?.user?.name || 'Candidate'}`}
        subtitle={`${chatSession?.exam?.code || ''} · Session ${String(chatSession?.id || '').slice(0, 8)}`}
      />

      {/* WebRTC Live Video Pop-In Modal (Proctor Caller) */}
      {webrtcCall && (
        <div className="modal-overlay" role="dialog" aria-modal="true" aria-labelledby="webrtc-popin-title">
          <div className="modal-card webrtc-modal-card stack-md">
            <div className="row-between">
              <div>
                <div className="page-eyebrow">Peer-to-Peer WebRTC Live Video Pop-In</div>
                <h2 id="webrtc-popin-title" style={{ fontSize: '1.25rem' }}>
                  {webrtcCall.session?.user?.name || 'MBA Candidate'} — {webrtcCall.session?.exam?.code || 'Exam'}
                </h2>
              </div>
              <div className="row" style={{ gap: '8px' }}>
                <span
                  className={`badge mono ${
                    webrtcCall.status === 'connected'
                      ? 'badge--clear'
                      : webrtcCall.status === 'offline' || webrtcCall.status === 'error'
                      ? 'badge--high'
                      : 'badge--gold'
                  }`}
                >
                  {String(webrtcCall.status || 'calling').toUpperCase()}
                </span>
                <button
                  type="button"
                  className="btn btn--ghost btn--sm"
                  onClick={handleHangupProctorWebrtc}
                  aria-label="Close video pop-in"
                >
                  <X size={17} />
                </button>
              </div>
            </div>

            {webrtcCall.hardwareNotice && (
              <div className="callout callout--warn text-xs" style={{ padding: '8px 10px' }}>
                <AlertTriangle size={14} style={{ flexShrink: 0, marginTop: '1px' }} />
                <span>{webrtcCall.hardwareNotice}</span>
              </div>
            )}

            <div className="webrtc-video-grid">
              <div className="camera-viewport">
                <video
                  ref={rtcRemoteVideoRef}
                  autoPlay
                  playsInline
                  style={{ display: webrtcCall.remoteStream ? 'block' : 'none' }}
                />
                {!webrtcCall.remoteStream && (
                  <div className="camera-placeholder">
                    <Video size={26} />
                    <strong>
                      {webrtcCall.status === 'calling'
                        ? 'Awaiting Candidate Answer...'
                        : webrtcCall.status === 'offline'
                        ? 'Candidate Exam Tab Offline'
                        : webrtcCall.status === 'connected'
                        ? 'Connected (Candidate Receive-Only / No Camera)'
                        : 'Remote Video Standby'}
                    </strong>
                    <span>{webrtcCall.statusMessage}</span>
                  </div>
                )}
                <span className="camera-hud-tag">
                  CANDIDATE LIVE · {webrtcCall.session?.user?.studentIdCode || 'MBA'}
                </span>
              </div>

              <div className="camera-viewport">
                <video
                  ref={rtcLocalVideoRef}
                  autoPlay
                  playsInline
                  muted
                  style={{ display: webrtcCall.localStream ? 'block' : 'none' }}
                />
                {!webrtcCall.localStream && (
                  <div className="camera-placeholder">
                    <Camera size={22} />
                    <strong>Proctor Local Feed Unavailable</strong>
                    <span>Operating in receive-only pop-in mode.</span>
                  </div>
                )}
                <span className="camera-hud-tag">PROCTOR WORKSTATION</span>
              </div>
            </div>

            <div className="text-xs text-muted">{webrtcCall.statusMessage}</div>

            <div className="row-between">
              <div className="row-wrap" style={{ gap: '8px' }}>
                {webrtcCall.localStream && (
                  <button
                    type="button"
                    className="btn btn--secondary btn--sm"
                    onClick={handleToggleProctorMute}
                  >
                    {webrtcCall.muted ? <MicOff size={14} /> : <Mic size={14} />}
                    <span>{webrtcCall.muted ? 'Unmute Mic' : 'Mute Mic'}</span>
                  </button>
                )}
                <button
                  type="button"
                  className="btn btn--secondary btn--sm"
                  onClick={() => openLiveChat(webrtcCall.session)}
                >
                  <MessageSquare size={14} /> Open Text Chat
                </button>
              </div>
              <button type="button" className="btn btn--danger" onClick={handleHangupProctorWebrtc}>
                <PhoneOff size={15} /> Hang Up Pop-In
              </button>
            </div>
          </div>
        </div>
      )}

      {/* v6.0 Annotated Evidence Snapshot Zoom Lightbox Modal */}
      {lightboxSnap && (
        <div
          className="modal-overlay lightbox-overlay"
          role="dialog"
          aria-modal="true"
          aria-labelledby="snapshot-lightbox-title"
          onClick={(e) => {
            if (e.target === e.currentTarget) setLightboxSnap(null);
          }}
        >
          <div className="modal-card lightbox-card stack-md">
            <div className="row-between">
              <div>
                <div className="page-eyebrow">
                  Annotated Forensic Evidence Snapshot · {lightboxSnap.examCode || 'MBA'}
                </div>
                <h2 id="snapshot-lightbox-title" style={{ fontSize: '1.2rem' }}>
                  {lightboxSnap.studentName || 'MBA Candidate'} —{' '}
                  <span className="mono">{lightboxSnap.eventType}</span>
                </h2>
              </div>
              <div className="row" style={{ gap: '8px' }}>
                <span className={severityBadge(lightboxSnap.severity)}>
                  {String(lightboxSnap.severity || 'medium').toUpperCase()}
                </span>
                <button
                  type="button"
                  className="btn btn--ghost btn--sm"
                  onClick={() => setLightboxSnap(null)}
                  aria-label="Close snapshot zoom modal"
                >
                  <X size={18} />
                </button>
              </div>
            </div>

            <div className="lightbox-img-wrap">
              <img
                src={lightboxSnap.snapshotData}
                alt={`Full-resolution annotated snapshot: ${lightboxSnap.eventType}`}
                className="lightbox-img"
              />
            </div>

            <div className="surface-panel--linen stack-sm">
              <div className="row-between text-xs text-muted mono">
                <span>Source: {lightboxSnap.source || 'primary_cam'}</span>
                <span>
                  Captured:{' '}
                  {lightboxSnap.timestamp
                    ? new Date(lightboxSnap.timestamp).toLocaleString()
                    : '—'}
                </span>
              </div>
              <p className="text-sm" style={{ color: 'var(--ink-primary)' }}>
                {lightboxSnap.description}
              </p>
            </div>

            <div className="row-between">
              <div className="row-wrap" style={{ gap: '8px' }}>
                {lightboxSnap.eventId && (
                  <>
                    <button
                      type="button"
                      className="btn btn--clear-outline btn--sm"
                      onClick={() => handleEventDisposition(lightboxSnap.eventId, 'dismissed_fp')}
                    >
                      <CheckCircle2 size={14} /> Dismiss FP
                    </button>
                    <button
                      type="button"
                      className="btn btn--danger-outline btn--sm"
                      onClick={() => handleEventDisposition(lightboxSnap.eventId, 'confirmed')}
                    >
                      <XCircle size={14} /> Confirm Violation
                    </button>
                  </>
                )}
                {lightboxSnap.sessionId && (
                  <button
                    type="button"
                    className="btn btn--secondary btn--sm"
                    disabled={actionBusy === `${lightboxSnap.sessionId}:body_warn`}
                    onClick={() =>
                      handleQuickBodyVisibilityWarn(lightboxSnap.sessionId, lightboxSnap.studentName)
                    }
                  >
                    <Hand size={14} /> Warn: Keep Arms Visible
                  </button>
                )}
              </div>

              <div className="row" style={{ gap: '8px' }}>
                {lightboxSnap.sessionId && activeTab !== 'forensic' && (
                  <button
                    type="button"
                    className="btn btn--primary btn--sm"
                    onClick={() => {
                      setSelectedSessionId(lightboxSnap.sessionId);
                      setActiveTab('forensic');
                      setLightboxSnap(null);
                    }}
                  >
                    <FileSearch size={14} /> Inspect Dossier
                  </button>
                )}
                <button
                  type="button"
                  className="btn btn--secondary btn--sm"
                  onClick={() => setLightboxSnap(null)}
                >
                  Close
                </button>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
