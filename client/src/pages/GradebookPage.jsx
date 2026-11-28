import React, { useState, useEffect, useCallback, useMemo } from 'react';
import {
  GraduationCap,
  RefreshCw,
  Download,
  FileSearch,
  Sliders,
  CheckCircle2,
  AlertTriangle,
  ShieldAlert,
  ShieldCheck,
  Award,
  Search,
  Send,
  X,
  Video,
  History,
  RotateCcw,
  PlusCircle,
  Ban,
  Edit3,
  Copy,
} from 'lucide-react';
import { api, VeritasSocket } from '../engines/apiClient.js';

function getLetterBand(letter) {
  if (!letter) return 'none';
  const ch = String(letter).trim().toUpperCase().charAt(0);
  if (ch === 'A') return 'A';
  if (ch === 'B') return 'B';
  if (ch === 'C') return 'C';
  return 'F';
}

function cellStatusBadgeClass(status) {
  switch (status) {
    case 'Official':
      return 'badge badge--clear';
    case 'Held — Integrity Review':
      return 'badge badge--critical';
    case 'Pending Rubric':
      return 'badge badge--gold';
    case 'Adjusted':
      return 'badge badge--navy';
    case 'In Progress':
      return 'badge badge--elevated';
    default:
      return 'badge';
  }
}

function formatCurveLabel(curve) {
  if (!curve || !curve.mode) return null;
  if (curve.mode === 'flat') {
    const amt = Number(curve.amount ?? 0);
    return `Flat ${amt >= 0 ? '+' : ''}${amt} pts`;
  }
  if (curve.mode === 'sqrt') {
    return 'Square Root (10×√x)';
  }
  if (curve.mode === 'target_mean') {
    return `Target Mean → ${curve.targetMean}%`;
  }
  return curve.mode;
}

function formatAdjustmentSummary(adj, examMap) {
  if (!adj) return '';
  const p = adj.payload || {};
  const examCode = examMap.get(adj.examId)?.code || adj.examId || 'Exam';
  if (adj.adjustmentType === 'curve') {
    return `${examCode} · ${formatCurveLabel(p) || p.mode}`;
  }
  if (adj.adjustmentType === 'curve_reset') {
    return `${examCode} · Curve Reset to Raw`;
  }
  if (adj.adjustmentType === 'item_regrade') {
    const act =
      p.action === 'grant_all'
        ? 'Grant Full Credit'
        : p.action === 'drop_item'
        ? 'Drop Question'
        : 'Restore Scoring';
    return `${examCode} · ${p.questionId || 'Question'} (${act})`;
  }
  if (adj.adjustmentType === 'grade_override') {
    const holdText = p.releaseIntegrityHold ? ' · Integrity Hold Released' : '';
    return `${examCode} · Session ${String(adj.sessionId || '').slice(0, 12)} → ${p.adjustedScorePercent}%${holdText}`;
  }
  return `${examCode} · ${adj.adjustmentType}`;
}

function adjustmentBadgeMeta(type) {
  switch (type) {
    case 'curve':
      return { label: 'CURVE', cls: 'badge badge--navy mono' };
    case 'curve_reset':
      return { label: 'CURVE RESET', cls: 'badge mono' };
    case 'item_regrade':
      return { label: 'ITEM REGRADE', cls: 'badge badge--gold mono' };
    case 'grade_override':
      return { label: 'GRADE OVERRIDE', cls: 'badge badge--clear mono' };
    default:
      return { label: String(type || 'AUDIT').toUpperCase(), cls: 'badge mono' };
  }
}

export default function GradebookPage({ currentUser, navigate }) {
  const [gradebook, setGradebook] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [feedback, setFeedback] = useState('');

  // Matrix Filters
  const [searchQuery, setSearchQuery] = useState('');
  const [statusFilter, setStatusFilter] = useState('all'); // 'all' | 'held' | 'pending_rubric' | 'adjusted'

  // Workbench Selected Exam & Detailed Exam Questions (fetched from GET /api/exams/:examId)
  const [selectedExamId, setSelectedExamId] = useState('');
  const [examQuestionsDetail, setExamQuestionsDetail] = useState([]);
  const [loadingQuestions, setLoadingQuestions] = useState(false);

  // Curve Form State
  const [curveMode, setCurveMode] = useState('flat'); // 'flat' | 'sqrt' | 'target_mean' | 'reset'
  const [curveAmount, setCurveAmount] = useState('4');
  const [curveTargetMean, setCurveTargetMean] = useState('86');
  const [curveReason, setCurveReason] = useState('');
  const [curveSubmitting, setCurveSubmitting] = useState(false);

  // Item Regrade Form State
  const [selectedQuestionId, setSelectedQuestionId] = useState('');
  const [regradeReason, setRegradeReason] = useState('');
  const [regradeSubmitting, setRegradeSubmitting] = useState(false);

  // Override / Release Modal State
  const [overrideTarget, setOverrideTarget] = useState(null); // { user, exam, cell }
  const [overrideScore, setOverrideScore] = useState('');
  const [overrideReleaseHold, setOverrideReleaseHold] = useState(false);
  const [overrideReason, setOverrideReason] = useState('');
  const [overrideAppliedBy, setOverrideAppliedBy] = useState('');
  const [overrideSubmitting, setOverrideSubmitting] = useState(false);
  const [overrideError, setOverrideError] = useState('');

  // Batch LTI AGS 2.0 Preview State
  const [agsExamId, setAgsExamId] = useState('');
  const [agsPreview, setAgsPreview] = useState(null);
  const [agsLoading, setAgsLoading] = useState(false);
  const [agsError, setAgsError] = useState('');
  const [copiedAgs, setCopiedAgs] = useState(false);

  const actorName = currentUser?.name || 'Dr. Arthur Reynolds';

  const loadGradebook = useCallback(async ({ silent = false } = {}) => {
    if (!silent) setLoading(true);
    setError('');
    try {
      const data = await api.get('/api/gradebook');
      setGradebook(data);
      const examsList = Array.isArray(data?.exams) ? data.exams : [];
      if (examsList.length > 0) {
        setSelectedExamId((prev) =>
          prev && examsList.some((e) => e.id === prev) ? prev : examsList[0].id
        );
        setAgsExamId((prev) =>
          prev && examsList.some((e) => e.id === prev) ? prev : examsList[0].id
        );
      }
    } catch (err) {
      setError(err?.message || 'Unable to load Southern College MBA Gradebook.');
    } finally {
      if (!silent) setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadGradebook();
  }, [loadGradebook]);

  // Real-time refresh when gradebook_updated arrives over WebSocket
  useEffect(() => {
    const ws = new VeritasSocket({ role: 'proctor' });
    ws.on('gradebook_updated', () => {
      loadGradebook({ silent: true });
    });
    ws.connect();
    return () => {
      ws.close();
    };
  }, [loadGradebook]);

  // Fetch full exam questions via GET /api/exams/:examId when selectedExamId changes
  useEffect(() => {
    if (!selectedExamId) {
      setExamQuestionsDetail([]);
      setSelectedQuestionId('');
      return;
    }
    let active = true;
    setLoadingQuestions(true);
    api
      .get(`/api/exams/${encodeURIComponent(selectedExamId)}?role=admin`)
      .then((res) => {
        if (!active) return;
        const examObj = res?.exam || res;
        const qs = Array.isArray(examObj?.questions) ? examObj.questions : [];
        setExamQuestionsDetail(qs);
        setSelectedQuestionId((prev) =>
          prev && qs.some((q) => q.id === prev) ? prev : qs[0]?.id || ''
        );
      })
      .catch(() => {
        if (!active) return;
        const fallbackExam = (gradebook?.exams || []).find((e) => e.id === selectedExamId);
        const fallbackQs = Array.isArray(fallbackExam?.questions) ? fallbackExam.questions : [];
        setExamQuestionsDetail(fallbackQs);
        setSelectedQuestionId((prev) =>
          prev && fallbackQs.some((q) => q.id === prev) ? prev : fallbackQs[0]?.id || ''
        );
      })
      .finally(() => {
        if (active) setLoadingQuestions(false);
      });
    return () => {
      active = false;
    };
  }, [selectedExamId]);

  const exams = gradebook?.exams || [];
  const rows = gradebook?.rows || [];
  const summary = gradebook?.summary || {
    totalStudents: 0,
    totalExams: 0,
    cohortMeanPct: null,
    cohortGpa: null,
    heldForIntegrityCount: 0,
    pendingRubricCount: 0,
    gradeDistribution: { A: 0, B: 0, C: 0, F: 0 },
  };
  const recentAdjustments = gradebook?.recentAdjustments || [];

  const examMap = useMemo(() => {
    const m = new Map();
    for (const ex of exams) m.set(ex.id, ex);
    return m;
  }, [exams]);

  const selectedExam = useMemo(
    () => exams.find((e) => e.id === selectedExamId) || exams[0] || null,
    [exams, selectedExamId]
  );

  // Sync curve defaults nicely when switching exam
  useEffect(() => {
    if (!selectedExam) return;
    if (selectedExam.activeCurve?.mode) {
      setCurveMode(selectedExam.activeCurve.mode);
      if (selectedExam.activeCurve.amount != null) {
        setCurveAmount(String(selectedExam.activeCurve.amount));
      }
      if (selectedExam.activeCurve.targetMean != null) {
        setCurveTargetMean(String(selectedExam.activeCurve.targetMean));
      }
    }
  }, [selectedExam?.id]);

  // Filtered student rows
  const filteredRows = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return rows.filter((row) => {
      if (q) {
        const hay = `${row.user?.name || ''} ${row.user?.studentIdCode || ''} ${row.user?.email || ''} ${row.user?.program || ''}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      if (statusFilter === 'held') {
        return Number(row.heldCount || 0) > 0;
      }
      if (statusFilter === 'pending_rubric') {
        return Number(row.pendingRubricCount || 0) > 0;
      }
      if (statusFilter === 'adjusted') {
        return Object.values(row.examGrades || {}).some((c) => c?.status === 'Adjusted');
      }
      return true;
    });
  }, [rows, searchQuery, statusFilter]);

  // Distribution totals
  const dist = summary.gradeDistribution || { A: 0, B: 0, C: 0, F: 0 };
  const totalGradedCells = Number(dist.A || 0) + Number(dist.B || 0) + Number(dist.C || 0) + Number(dist.F || 0);

  // Open Override / Release Modal
  const openOverrideModal = (user, exam, cell) => {
    setOverrideTarget({ user, exam, cell });
    const initialScore =
      cell?.adjustedScore != null
        ? String(cell.adjustedScore)
        : cell?.rawScore != null
        ? String(cell.rawScore)
        : '85';
    setOverrideScore(initialScore);
    setOverrideReleaseHold(cell?.status === 'Held — Integrity Review');
    setOverrideReason(cell?.overrideReason || '');
    setOverrideAppliedBy(actorName);
    setOverrideError('');
  };

  const handleSubmitOverride = async (e) => {
    e.preventDefault();
    if (!overrideTarget?.cell?.sessionId) return;
    const scoreNum = Number(overrideScore);
    if (!Number.isFinite(scoreNum) || scoreNum < 0 || scoreNum > 100) {
      setOverrideError('Please enter a valid percentage score between 0 and 100.');
      return;
    }
    if (!overrideReason.trim()) {
      setOverrideError('An institutional audit reason is mandatory for every score override.');
      return;
    }

    setOverrideSubmitting(true);
    setOverrideError('');
    try {
      await api.post(
        `/api/gradebook/sessions/${encodeURIComponent(overrideTarget.cell.sessionId)}/override`,
        {
          adjustedScorePercent: scoreNum,
          releaseIntegrityHold: Boolean(overrideReleaseHold),
          reason: overrideReason.trim(),
          appliedBy: overrideAppliedBy.trim() || actorName,
        }
      );
      setFeedback(
        `Applied grade override (${scoreNum.toFixed(1)}%)${
          overrideReleaseHold ? ' & released integrity hold' : ''
        } for ${overrideTarget.user?.name} (${overrideTarget.exam?.code}).`
      );
      setOverrideTarget(null);
      await loadGradebook({ silent: true });
    } catch (err) {
      setOverrideError(err?.message || 'Unable to save gradebook override.');
    } finally {
      setOverrideSubmitting(false);
    }
  };

  // Apply Curve
  const handleApplyCurve = async (e) => {
    e.preventDefault();
    if (!selectedExam?.id) return;
    setCurveSubmitting(true);
    setError('');
    setFeedback('');

    const payload = {
      mode: curveMode,
      reason:
        curveReason.trim() ||
        (curveMode === 'reset'
          ? `Reset ${selectedExam.code} curve to raw/regraded scores`
          : `Faculty ${curveMode} curve calibration on ${selectedExam.code}`),
      appliedBy: actorName,
    };

    if (curveMode === 'flat') {
      const amt = Number(curveAmount);
      if (!Number.isFinite(amt) || amt < -50 || amt > 50) {
        setError('Flat curve amount must be a number between -50 and +50 points.');
        setCurveSubmitting(false);
        return;
      }
      payload.amount = amt;
    } else if (curveMode === 'target_mean') {
      const tm = Number(curveTargetMean);
      if (!Number.isFinite(tm) || tm < 0 || tm > 100) {
        setError('Target mean must be between 0 and 100%.');
        setCurveSubmitting(false);
        return;
      }
      payload.targetMean = tm;
    }

    try {
      const res = await api.post(
        `/api/gradebook/exams/${encodeURIComponent(selectedExam.id)}/curve`,
        payload
      );
      if (res?.gradebook) {
        setGradebook(res.gradebook);
      } else {
        await loadGradebook({ silent: true });
      }
      setCurveReason('');
      setFeedback(
        curveMode === 'reset'
          ? `Reset curve on ${selectedExam.code} — restored raw/regraded candidate scores.`
          : `Applied ${curveMode.replace('_', ' ')} curve to ${selectedExam.code} (New Mean: ${
              res?.exam?.adjustedMean != null ? `${res.exam.adjustedMean}%` : 'updated'
            }).`
      );
    } catch (err) {
      setError(err?.message || 'Unable to apply exam curve.');
    } finally {
      setCurveSubmitting(false);
    }
  };

  // Apply Item Regrade / Drop / Restore
  const handleRegradeQuestion = async (action, explicitQuestionId = null) => {
    const qId = explicitQuestionId || selectedQuestionId;
    if (!selectedExam?.id || !qId) return;
    setRegradeSubmitting(true);
    setError('');
    setFeedback('');
    try {
      const defaultReasonMap = {
        grant_all: `Faculty item review: granted full credit to all candidates on ${qId}`,
        drop_item: `Faculty psychometric review: excluded ${qId} from denominator`,
        restore: `Restored original answer-key scoring for ${qId}`,
      };
      const res = await api.post(
        `/api/gradebook/exams/${encodeURIComponent(selectedExam.id)}/regrade-question`,
        {
          questionId: qId,
          action,
          reason: regradeReason.trim() || defaultReasonMap[action],
          appliedBy: actorName,
        }
      );
      setRegradeReason('');
      setFeedback(
        `Applied "${action.replace('_', ' ')}" on ${qId} (${selectedExam.code}) — ${
          res?.affectedStudents?.length ?? 0
        } graded session(s) recalculated.`
      );
      await loadGradebook({ silent: true });
    } catch (err) {
      setError(err?.message || 'Unable to apply per-question item regrade.');
    } finally {
      setRegradeSubmitting(false);
    }
  };

  // Batch LTI 1.3 AGS 2.0 Passback Preview
  const handlePreviewBatchAgs = async () => {
    const targetExamId = agsExamId || selectedExam?.id || exams[0]?.id;
    if (!targetExamId) return;
    setAgsLoading(true);
    setAgsError('');
    setCopiedAgs(false);
    try {
      const res = await api.post('/api/gradebook/batch-ags-preview', {
        examId: targetExamId,
      });
      setAgsPreview(res);
    } catch (err) {
      setAgsError(err?.message || 'Unable to generate LTI 1.3 AGS 2.0 batch passback preview.');
      setAgsPreview(null);
    } finally {
      setAgsLoading(false);
    }
  };

  const handleCopyAgsJson = async () => {
    if (!agsPreview) return;
    try {
      await navigator.clipboard.writeText(JSON.stringify(agsPreview, null, 2));
      setCopiedAgs(true);
      setTimeout(() => setCopiedAgs(false), 2500);
    } catch {
      // ignore
    }
  };

  const activeRegradeMap = useMemo(() => {
    const map = new Map();
    for (const r of selectedExam?.regradedQuestions || []) {
      map.set(r.questionId, r);
    }
    return map;
  }, [selectedExam]);

  const effectiveQuestions =
    examQuestionsDetail.length > 0 ? examQuestionsDetail : selectedExam?.questions || [];
  const activeQuestionObj =
    effectiveQuestions.find((q) => q.id === selectedQuestionId) || effectiveQuestions[0] || null;

  const inspectSessionInProctor = (sessionId) => {
    if (!sessionId) return;
    navigate(`/proctor?tab=forensic&sessionId=${encodeURIComponent(sessionId)}`);
  };

  return (
    <div className="stack-lg">
      {/* Masthead */}
      <section className="page-header">
        <div>
          <div className="page-eyebrow">
            Southern College School of Business · Registrar &amp; Graduate Academic Governance
          </div>
          <h1>MBA Institutional Gradebook</h1>
          <p className="page-subtitle">
            Unified cohort ledger with weighted MBA GPA computation, exam-level curving, psychometric item regrading, academic integrity due-process holds, and Canvas/Blackboard LTI AGS 2.0 passback.
          </p>
        </div>
        <div className="row-wrap">
          <a
            href="/api/gradebook/export.csv"
            download="southern-college-mba-gradebook.csv"
            className="btn btn--secondary btn--sm"
          >
            <Download size={14} /> Export Canvas / Blackboard CSV
          </a>
          <button
            type="button"
            className="btn btn--primary btn--sm"
            onClick={() => loadGradebook()}
            disabled={loading}
          >
            <RefreshCw size={14} /> {loading ? 'Refreshing...' : 'Refresh Gradebook'}
          </button>
        </div>
      </section>

      {error && (
        <div className="callout callout--danger" role="alert">
          <AlertTriangle size={17} style={{ flexShrink: 0 }} />
          <span>{error}</span>
        </div>
      )}

      {feedback && (
        <div className="callout callout--clear row-between" role="status">
          <div className="row" style={{ gap: '8px' }}>
            <CheckCircle2 size={17} style={{ flexShrink: 0 }} />
            <span>{feedback}</span>
          </div>
          <button
            type="button"
            className="btn btn--ghost btn--sm"
            onClick={() => setFeedback('')}
            aria-label="Dismiss status message"
          >
            <X size={14} />
          </button>
        </div>
      )}

      {/* =====================================================================
          1. SUMMARY KPI STRIP & A/B/C/F GRADE DISTRIBUTION
         ===================================================================== */}
      <section className="stack-md" aria-label="Cohort Gradebook Summary Metrics">
        <div className="gb-kpi-strip">
          <div className="kpi-card">
            <div className="kpi-label">Total MBA Candidates</div>
            <div className="kpi-value">{summary.totalStudents ?? 0}</div>
            <div className="kpi-sub">
              Across {summary.totalExams ?? exams.length} graduate examinations
            </div>
          </div>

          <div className="kpi-card">
            <div className="kpi-label">Cohort Mean %</div>
            <div className="kpi-value">
              {summary.cohortMeanPct != null ? `${summary.cohortMeanPct}%` : '—'}
            </div>
            <div className="kpi-sub">Weighted adjusted MBA average</div>
          </div>

          <div className="kpi-card">
            <div className="kpi-label">Cohort MBA GPA</div>
            <div className="kpi-value">
              {summary.cohortGpa != null ? Number(summary.cohortGpa).toFixed(2) : '—'}
            </div>
            <div className="kpi-sub">4.00 Southern College graduate scale</div>
          </div>

          <div className="kpi-card">
            <div className="kpi-label">Held for Integrity Review</div>
            <div
              className="kpi-value"
              style={{
                color:
                  Number(summary.heldForIntegrityCount || 0) > 0
                    ? 'var(--status-high)'
                    : 'var(--status-clear)',
              }}
            >
              {summary.heldForIntegrityCount ?? 0}
            </div>
            <div className="kpi-sub">Blocked from LMS passback until cleared</div>
          </div>

          <div className="kpi-card">
            <div className="kpi-label">Pending Rubric</div>
            <div
              className="kpi-value"
              style={{
                color:
                  Number(summary.pendingRubricCount || 0) > 0
                    ? 'var(--accent-gold-hover)'
                    : 'var(--ink-primary)',
              }}
            >
              {summary.pendingRubricCount ?? 0}
            </div>
            <div className="kpi-sub">Awaiting faculty executive memo grading</div>
          </div>
        </div>

        {/* Grade Distribution Bars (A / B / C / F) */}
        <div className="surface-panel surface-panel--compact gb-dist-panel">
          <div className="row-between" style={{ marginBottom: '10px' }}>
            <div className="row" style={{ gap: '8px' }}>
              <GraduationCap size={16} color="var(--accent-navy)" />
              <strong className="text-sm" style={{ color: 'var(--ink-primary)' }}>
                Cohort Letter Grade Distribution (A / B / C / F)
              </strong>
            </div>
            <span className="text-xs text-muted mono">
              {totalGradedCells} graded assessment cell{totalGradedCells === 1 ? '' : 's'}
            </span>
          </div>

          <div className="gb-dist-bar" role="img" aria-label="Grade distribution across A, B, C, and F bands">
            {['A', 'B', 'C', 'F'].map((band) => {
              const count = Number(dist[band] || 0);
              const pct = totalGradedCells > 0 ? (count / totalGradedCells) * 100 : 0;
              if (count <= 0) return null;
              return (
                <div
                  key={band}
                  className={`gb-dist-seg gb-dist-seg--${band}`}
                  style={{ width: `${pct}%` }}
                  title={`Grade ${band}: ${count} (${pct.toFixed(1)}%)`}
                >
                  {pct >= 11 ? `${band} · ${count} (${Math.round(pct)}%)` : `${band}:${count}`}
                </div>
              );
            })}
            {totalGradedCells === 0 && (
              <div className="gb-dist-empty text-xs text-muted">No graded submissions recorded yet</div>
            )}
          </div>

          <div className="gb-dist-legend">
            {[
              { band: 'A', label: 'A / A- (90–100%)', cls: 'gb-swatch--A' },
              { band: 'B', label: 'B+ / B / B- (80–89.9%)', cls: 'gb-swatch--B' },
              { band: 'C', label: 'C+ / C / C- (70–79.9%)', cls: 'gb-swatch--C' },
              { band: 'F', label: 'F (<70%)', cls: 'gb-swatch--F' },
            ].map((item) => {
              const count = Number(dist[item.band] || 0);
              const pct = totalGradedCells > 0 ? ((count / totalGradedCells) * 100).toFixed(1) : '0.0';
              return (
                <div key={item.band} className="gb-dist-legend-item">
                  <span className={`gb-swatch ${item.cls}`} aria-hidden="true" />
                  <span className="text-xs text-muted">{item.label}</span>
                  <strong className="mono text-xs" style={{ color: 'var(--ink-primary)' }}>
                    {count} ({pct}%)
                  </strong>
                </div>
              );
            })}
          </div>
        </div>
      </section>

      {/* =====================================================================
          2. INTERACTIVE ROSTER MATRIX (STUDENTS × EXAMS)
         ===================================================================== */}
      <section className="surface-panel surface-panel--accent-top stack-md" aria-labelledby="gb-matrix-heading">
        <div className="row-between">
          <div>
            <div className="page-eyebrow">Official Cohort Roster Matrix</div>
            <h2 id="gb-matrix-heading">Students × MBA Examinations</h2>
            <p className="text-xs text-muted" style={{ marginTop: '3px' }}>
              Inspect per-exam scores, letter grades, integrity hold status, and video evidence counts. Use Override / Release to apply audited adjustments or clear due-process holds.
            </p>
          </div>

          <div className="row-wrap" style={{ gap: '8px' }}>
            <div className="gb-search-box">
              <Search size={14} color="var(--ink-muted)" />
              <input
                type="search"
                className="gb-search-input"
                placeholder="Filter candidate or SIS ID..."
                aria-label="Filter MBA candidates"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
              />
            </div>

            {[
              { id: 'all', label: `All (${rows.length})` },
              { id: 'held', label: `Integrity Held (${summary.heldForIntegrityCount ?? 0})` },
              { id: 'pending_rubric', label: `Pending Rubric (${summary.pendingRubricCount ?? 0})` },
              { id: 'adjusted', label: 'Adjusted' },
            ].map((f) => (
              <button
                key={f.id}
                type="button"
                className={`btn btn--sm ${statusFilter === f.id ? 'btn--primary' : 'btn--secondary'}`}
                onClick={() => setStatusFilter(f.id)}
              >
                {f.label}
              </button>
            ))}
          </div>
        </div>

        <div className="data-table-wrap">
          <table className="data-table gb-matrix-table">
            <thead>
              <tr>
                <th className="gb-sticky-col">MBA Candidate</th>
                {exams.map((ex) => (
                  <th key={ex.id}>
                    <div className="gb-exam-th">
                      <span className="mono" style={{ color: 'var(--accent-gold)', fontWeight: 700 }}>
                        {ex.code}
                      </span>
                      <span className="gb-exam-th-title">{ex.title}</span>
                      <div className="row-wrap" style={{ gap: '5px', marginTop: '3px' }}>
                        <span className="mono text-xs text-muted">Weight {ex.weightPct}%</span>
                        {ex.activeCurve && (
                          <span className="badge badge--navy mono" style={{ fontSize: '0.62rem', padding: '1px 6px' }}>
                            {formatCurveLabel(ex.activeCurve)}
                          </span>
                        )}
                      </div>
                    </div>
                  </th>
                ))}
                <th>Weighted MBA Avg</th>
                <th>MBA GPA</th>
              </tr>
            </thead>
            <tbody>
              {loading && rows.length === 0 ? (
                <tr>
                  <td colSpan={exams.length + 3} className="text-muted">
                    Loading Southern College MBA Gradebook matrix...
                  </td>
                </tr>
              ) : filteredRows.length === 0 ? (
                <tr>
                  <td colSpan={exams.length + 3} className="text-muted">
                    No MBA candidates match the current filter.
                  </td>
                </tr>
              ) : (
                filteredRows.map((row) => {
                  const overallBand = getLetterBand(row.overallLetterGrade);
                  return (
                    <tr key={row.user.id}>
                      <td className="gb-sticky-col">
                        <div className="gb-student-cell">
                          <strong style={{ color: 'var(--ink-primary)' }}>{row.user.name}</strong>
                          <span className="mono text-xs text-muted">
                            {row.user.studentIdCode || row.user.id}
                          </span>
                          <span className="text-xs text-muted">
                            {row.user.program || 'Southern College MBA'}
                          </span>
                        </div>
                      </td>

                      {exams.map((ex) => {
                        const cell = row.examGrades?.[ex.id] || { status: 'Not Taken' };
                        const hasScore = cell.adjustedScore !== null && cell.adjustedScore !== undefined;
                        const band = getLetterBand(cell.letterGrade);
                        const hasDelta =
                          hasScore &&
                          cell.rawScore !== null &&
                          cell.rawScore !== undefined &&
                          Math.abs(Number(cell.delta || 0)) >= 0.05;

                        return (
                          <td key={`${row.user.id}-${ex.id}`} className="gb-score-td">
                            {!cell.sessionId ? (
                              <div className="gb-cell gb-cell--empty">
                                <span className="text-xs text-muted mono">Not Taken</span>
                              </div>
                            ) : (
                              <div
                                className={`gb-cell ${
                                  cell.status === 'Held — Integrity Review'
                                    ? 'gb-cell--held'
                                    : cell.status === 'Pending Rubric'
                                    ? 'gb-cell--pending'
                                    : ''
                                }`}
                              >
                                <div className="row-between" style={{ gap: '6px', flexWrap: 'nowrap' }}>
                                  {hasScore ? (
                                    <div className="row" style={{ gap: '6px' }}>
                                      <strong className="mono gb-score-num">
                                        {Number(cell.adjustedScore).toFixed(1)}%
                                      </strong>
                                      {cell.letterGrade && (
                                        <span className={`gb-letter-pill gb-letter-pill--${band} mono`}>
                                          {cell.letterGrade}
                                        </span>
                                      )}
                                    </div>
                                  ) : (
                                    <span className="mono text-xs text-muted">—</span>
                                  )}

                                  {cell.trustScore != null && (
                                    <span
                                      className="mono text-xs text-muted"
                                      title={`Composite Integrity Trust Score: ${Math.round(cell.trustScore)}/100 (${cell.riskLevel})`}
                                    >
                                      T:{Math.round(cell.trustScore)}
                                    </span>
                                  )}
                                </div>

                                {hasDelta && (
                                  <div className="mono gb-raw-delta">
                                    Raw {Number(cell.rawScore).toFixed(1)}% (
                                    {Number(cell.delta) > 0 ? '+' : ''}
                                    {Number(cell.delta).toFixed(1)})
                                  </div>
                                )}

                                <div className="row-wrap" style={{ gap: '4px' }}>
                                  <span
                                    className={cellStatusBadgeClass(cell.status)}
                                    style={{ fontSize: '0.64rem', padding: '1px 7px' }}
                                  >
                                    {cell.status}
                                  </span>
                                  {cell.videoClipCount > 0 && (
                                    <span
                                      className="v3-pill mono"
                                      style={{ fontSize: '0.62rem', padding: '1px 5px' }}
                                      title={`${cell.videoClipCount} recorded video evidence clip(s)`}
                                    >
                                      <Video size={10} /> {cell.videoClipCount}
                                    </span>
                                  )}
                                </div>

                                <div className="gb-cell-actions">
                                  {cell.status !== 'In Progress' && (
                                    <button
                                      type="button"
                                      className="btn btn--secondary btn--xs"
                                      onClick={() => openOverrideModal(row.user, ex, cell)}
                                    >
                                      <Edit3 size={11} /> Override / Release
                                    </button>
                                  )}
                                  <button
                                    type="button"
                                    className="btn btn--ghost btn--xs"
                                    onClick={() => inspectSessionInProctor(cell.sessionId)}
                                    title="Inspect full forensic audit dossier & recorded media"
                                  >
                                    <FileSearch size={11} /> Inspect
                                  </button>
                                </div>
                              </div>
                            )}
                          </td>
                        );
                      })}

                      <td>
                        {row.weightedAverage != null ? (
                          <div className="stack-sm" style={{ gap: '4px' }}>
                            <div className="row" style={{ gap: '6px' }}>
                              <strong className="mono" style={{ fontSize: '0.98rem', color: 'var(--ink-primary)' }}>
                                {Number(row.weightedAverage).toFixed(1)}%
                              </strong>
                              {row.overallLetterGrade && (
                                <span className={`gb-letter-pill gb-letter-pill--${overallBand} mono`}>
                                  {row.overallLetterGrade}
                                </span>
                              )}
                            </div>
                            <span className="text-xs text-muted mono">
                              {row.completedExams}/{exams.length} exams
                            </span>
                          </div>
                        ) : (
                          <span className="text-xs text-muted mono">—</span>
                        )}
                      </td>

                      <td>
                        <strong
                          className="mono"
                          style={{
                            fontSize: '1.05rem',
                            color:
                              row.mbaGpa == null
                                ? 'var(--ink-muted)'
                                : row.mbaGpa >= 3.5
                                ? 'var(--status-clear)'
                                : row.mbaGpa >= 3.0
                                ? 'var(--ink-primary)'
                                : 'var(--status-high)',
                          }}
                        >
                          {row.mbaGpa != null ? Number(row.mbaGpa).toFixed(2) : '—'}
                        </strong>
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </section>

      {/* =====================================================================
          3. EXAM CURVE & PER-QUESTION ITEM REGRADE WORKBENCH
         ===================================================================== */}
      <section className="surface-panel surface-panel--gold-top stack-md" aria-labelledby="gb-workbench-heading">
        <div className="row-between">
          <div>
            <div className="page-eyebrow">Psychometric Calibration &amp; Assessment Governance</div>
            <h2 id="gb-workbench-heading">Exam Curve &amp; Per-Question Item Regrade Workbench</h2>
          </div>

          <div className="row-wrap" style={{ gap: '10px' }}>
            <label className="form-label" htmlFor="gb-workbench-exam-select">
              Target Examination:
            </label>
            <select
              id="gb-workbench-exam-select"
              className="select"
              style={{ minWidth: '280px', maxWidth: '420px' }}
              value={selectedExamId}
              onChange={(e) => setSelectedExamId(e.target.value)}
            >
              {exams.map((ex) => (
                <option key={ex.id} value={ex.id}>
                  {ex.code} — {ex.title} ({ex.submittedCount} graded)
                </option>
              ))}
            </select>
          </div>
        </div>

        {/* Selected Exam Analytics Bar */}
        {selectedExam && (
          <div className="gb-exam-stats-strip">
            <div className="gb-stat-item">
              <span className="kpi-label">Submitted</span>
              <strong className="mono">{selectedExam.submittedCount}</strong>
            </div>
            <div className="gb-stat-item">
              <span className="kpi-label">Raw Mean</span>
              <strong className="mono">
                {selectedExam.rawMean != null ? `${selectedExam.rawMean}%` : '—'}
              </strong>
            </div>
            <div className="gb-stat-item">
              <span className="kpi-label">Adjusted Mean</span>
              <strong className="mono" style={{ color: 'var(--accent-navy)' }}>
                {selectedExam.adjustedMean != null ? `${selectedExam.adjustedMean}%` : '—'}
              </strong>
            </div>
            <div className="gb-stat-item">
              <span className="kpi-label">Median</span>
              <strong className="mono">
                {selectedExam.median != null ? `${selectedExam.median}%` : '—'}
              </strong>
            </div>
            <div className="gb-stat-item">
              <span className="kpi-label">Std Dev (σ)</span>
              <strong className="mono">
                {selectedExam.stdDev != null ? selectedExam.stdDev : '—'}
              </strong>
            </div>
            <div className="gb-stat-item">
              <span className="kpi-label">Pass Rate (≥70%)</span>
              <strong className="mono" style={{ color: 'var(--status-clear)' }}>
                {selectedExam.passRatePct != null ? `${selectedExam.passRatePct}%` : '—'}
              </strong>
            </div>
            <div className="gb-stat-item">
              <span className="kpi-label">Active Curve</span>
              {selectedExam.activeCurve ? (
                <span className="badge badge--navy mono">
                  {formatCurveLabel(selectedExam.activeCurve)}
                </span>
              ) : (
                <span className="text-xs text-muted mono">None (Raw)</span>
              )}
            </div>
          </div>
        )}

        <div className="gb-workbench-grid">
          {/* Left: Exam Curve Controls */}
          <form className="surface-panel--linen stack-md" onSubmit={handleApplyCurve}>
            <div className="row-between">
              <div className="row" style={{ gap: '8px' }}>
                <Sliders size={16} color="var(--accent-navy)" />
                <h3 style={{ fontSize: '1.05rem' }}>Exam Curve Controls</h3>
              </div>
              {selectedExam?.activeCurve && (
                <span className="badge badge--gold mono">CURVE ACTIVE</span>
              )}
            </div>

            <div className="form-group">
              <label className="form-label" htmlFor="gb-curve-mode">
                Curve Methodology
              </label>
              <select
                id="gb-curve-mode"
                className="select"
                value={curveMode}
                onChange={(e) => setCurveMode(e.target.value)}
              >
                <option value="flat">Flat (+pts) — Uniform Additive Shift</option>
                <option value="sqrt">Square Root — 10 × √(score) Compression</option>
                <option value="target_mean">Target Mean — Shift Cohort Mean to Target %</option>
                <option value="reset">Reset Curve — Restore Raw / Regraded Scores</option>
              </select>
            </div>

            {curveMode === 'flat' && (
              <div className="form-group">
                <label className="form-label" htmlFor="gb-curve-amount">
                  Flat Points Adjustment (-50 to +50)
                </label>
                <input
                  id="gb-curve-amount"
                  type="number"
                  step="0.5"
                  min={-50}
                  max={50}
                  className="input mono"
                  value={curveAmount}
                  onChange={(e) => setCurveAmount(e.target.value)}
                />
                <span className="form-hint">
                  Adds a uniform point offset to all completed {selectedExam?.code || 'exam'} attempts (clamped 0–100%).
                </span>
              </div>
            )}

            {curveMode === 'target_mean' && (
              <div className="form-group">
                <label className="form-label" htmlFor="gb-curve-target">
                  Target Class Mean (0 to 100%)
                </label>
                <input
                  id="gb-curve-target"
                  type="number"
                  step="0.5"
                  min={0}
                  max={100}
                  className="input mono"
                  value={curveTargetMean}
                  onChange={(e) => setCurveTargetMean(e.target.value)}
                />
                <span className="form-hint">
                  Shifts each candidate by (Target Mean − Pre-Curve Mean). Current raw mean:{' '}
                  <strong className="mono">
                    {selectedExam?.rawMean != null ? `${selectedExam.rawMean}%` : 'N/A'}
                  </strong>.
                </span>
              </div>
            )}

            {curveMode === 'sqrt' && (
              <div className="callout callout--navy text-xs">
                <span>
                  Square-root grading computes <strong className="mono">10 × √score</strong> (e.g., 64% → 80.0%, 81% → 90.0%, 90% → 94.9%), narrowing tail dispersion while preserving rank order.
                </span>
              </div>
            )}

            {curveMode === 'reset' && (
              <div className="callout callout--warn text-xs">
                <span>
                  Removes the active curve on <strong>{selectedExam?.code}</strong> while preserving any active per-question regrades and individual session overrides.
                </span>
              </div>
            )}

            <div className="form-group">
              <label className="form-label" htmlFor="gb-curve-reason">
                Faculty Governance Audit Reason
              </label>
              <input
                id="gb-curve-reason"
                className="input"
                value={curveReason}
                onChange={(e) => setCurveReason(e.target.value)}
                placeholder={`e.g. Aligning ${selectedExam?.code || 'MBA'} cohort mean to Southern College executive grading guideline`}
              />
            </div>

            <div className="row-between">
              <span className="text-xs text-muted">
                Recorded under: <strong>{actorName}</strong>
              </span>
              <button
                type="submit"
                className="btn btn--primary btn--sm"
                disabled={curveSubmitting || !selectedExam}
              >
                <Award size={14} />{' '}
                {curveSubmitting
                  ? 'Applying Curve...'
                  : curveMode === 'reset'
                  ? 'Reset Curve'
                  : 'Apply Curve'}
              </button>
            </div>
          </form>

          {/* Right: Per-Question Item Regrade / Drop */}
          <div className="surface-panel--linen stack-md">
            <div className="row-between">
              <div className="row" style={{ gap: '8px' }}>
                <ShieldCheck size={16} color="var(--accent-gold-hover)" />
                <h3 style={{ fontSize: '1.05rem' }}>Per-Question Item Regrade / Drop</h3>
              </div>
              <span className="badge badge--navy mono">
                {selectedExam?.regradedQuestions?.length || 0} Active Rule
                {(selectedExam?.regradedQuestions?.length || 0) === 1 ? '' : 's'}
              </span>
            </div>

            <div className="form-group">
              <label className="form-label" htmlFor="gb-regrade-question">
                Select Examination Question ({effectiveQuestions.length} Items)
              </label>
              <select
                id="gb-regrade-question"
                className="select"
                value={selectedQuestionId}
                onChange={(e) => setSelectedQuestionId(e.target.value)}
                disabled={loadingQuestions || effectiveQuestions.length === 0}
              >
                {effectiveQuestions.map((q, idx) => {
                  const activeRule = activeRegradeMap.get(q.id);
                  const ruleTag =
                    activeRule?.action === 'grant_all'
                      ? ' [GRANTED ALL]'
                      : activeRule?.action === 'drop_item'
                      ? ' [DROPPED]'
                      : '';
                  return (
                    <option key={q.id} value={q.id}>
                      Q{q.index ?? idx + 1} · {q.topic || q.id} ({String(q.type || 'mcq').toUpperCase()} · {q.maxPoints ?? 1} pts){ruleTag}
                    </option>
                  );
                })}
              </select>
            </div>

            {activeQuestionObj && (
              <div className="gb-question-preview">
                <div className="row-between" style={{ marginBottom: '4px' }}>
                  <span className="mono text-xs" style={{ fontWeight: 600, color: 'var(--ink-primary)' }}>
                    {activeQuestionObj.id} · {activeQuestionObj.topic || 'MBA Case Item'}
                  </span>
                  {activeRegradeMap.get(activeQuestionObj.id) ? (
                    <span className="badge badge--gold mono">
                      ACTIVE: {activeRegradeMap.get(activeQuestionObj.id).action.replace('_', ' ').toUpperCase()}
                    </span>
                  ) : (
                    <span className="badge badge--clear mono">STANDARD KEY</span>
                  )}
                </div>
                {activeQuestionObj.stem && (
                  <p className="text-xs text-muted" style={{ lineHeight: 1.5 }}>
                    {String(activeQuestionObj.stem).slice(0, 220)}
                    {String(activeQuestionObj.stem).length > 220 ? '…' : ''}
                  </p>
                )}
              </div>
            )}

            <div className="form-group">
              <label className="form-label" htmlFor="gb-regrade-reason">
                Psychometric / Faculty Audit Reason
              </label>
              <input
                id="gb-regrade-reason"
                className="input"
                value={regradeReason}
                onChange={(e) => setRegradeReason(e.target.value)}
                placeholder="e.g. Ambiguous distractor identified during post-exam psychometric audit"
              />
            </div>

            <div className="row-wrap" style={{ gap: '8px' }}>
              <button
                type="button"
                className="btn btn--clear-outline btn--sm"
                disabled={regradeSubmitting || !selectedQuestionId}
                onClick={() => handleRegradeQuestion('grant_all')}
              >
                <PlusCircle size={13} /> Grant Full Credit to All
              </button>
              <button
                type="button"
                className="btn btn--danger-outline btn--sm"
                disabled={regradeSubmitting || !selectedQuestionId}
                onClick={() => handleRegradeQuestion('drop_item')}
              >
                <Ban size={13} /> Drop Question
              </button>
              <button
                type="button"
                className="btn btn--secondary btn--sm"
                disabled={regradeSubmitting || !selectedQuestionId}
                onClick={() => handleRegradeQuestion('restore')}
              >
                <RotateCcw size={13} /> Restore
              </button>
            </div>

            {(selectedExam?.regradedQuestions || []).length > 0 && (
              <div className="stack-sm" style={{ borderTop: '1px solid var(--border-hairline)', paddingTop: '10px' }}>
                <span className="form-label">Active Item Regrade Rules on {selectedExam.code}</span>
                {selectedExam.regradedQuestions.map((rq) => (
                  <div key={rq.questionId} className="diag-row" style={{ background: 'var(--bg-surface)' }}>
                    <div className="text-xs">
                      <strong className="mono">{rq.questionId}</strong>{' '}
                      <span className="badge badge--gold mono" style={{ marginLeft: '4px' }}>
                        {rq.action === 'grant_all' ? 'GRANT FULL CREDIT' : 'DROPPED FROM DENOMINATOR'}
                      </span>
                      {rq.reason && (
                        <div className="text-muted" style={{ marginTop: '2px' }}>
                          {rq.reason}
                        </div>
                      )}
                    </div>
                    <button
                      type="button"
                      className="btn btn--secondary btn--xs"
                      disabled={regradeSubmitting}
                      onClick={() => handleRegradeQuestion('restore', rq.questionId)}
                    >
                      <RotateCcw size={11} /> Restore
                    </button>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </section>

      {/* =====================================================================
          4. LMS EXPORT & BATCH LTI 1.3 AGS 2.0 PASSBACK PREVIEW BAR
         ===================================================================== */}
      <section className="surface-panel stack-md" aria-labelledby="gb-lms-heading">
        <div className="row-between">
          <div>
            <div className="page-eyebrow">IMS Global LTI 1.3 · Canvas / Blackboard / Moodle Integration</div>
            <h2 id="gb-lms-heading">LMS CSV Export &amp; Batch AGS 2.0 Passback Preview</h2>
            <p className="text-xs text-muted" style={{ marginTop: '3px' }}>
              Sessions flagged as <strong>Held — Integrity Review</strong> or <strong>Pending Rubric</strong> are automatically excluded from LMS grade passback until faculty resolution.
            </p>
          </div>
          <a
            href="/api/gradebook/export.csv"
            download="southern-college-mba-gradebook.csv"
            className="btn btn--secondary btn--sm"
          >
            <Download size={14} /> Export Canvas / Blackboard CSV
          </a>
        </div>

        <div className="gb-ags-bar">
          <div className="row-wrap" style={{ gap: '10px', flex: 1 }}>
            <label className="form-label" htmlFor="gb-ags-exam-select">
              AGS 2.0 Line-Item Exam:
            </label>
            <select
              id="gb-ags-exam-select"
              className="select"
              style={{ maxWidth: '380px' }}
              value={agsExamId}
              onChange={(e) => setAgsExamId(e.target.value)}
            >
              {exams.map((ex) => (
                <option key={ex.id} value={ex.id}>
                  {ex.code} — {ex.title}
                </option>
              ))}
            </select>
          </div>

          <button
            type="button"
            className="btn btn--gold btn--sm"
            onClick={handlePreviewBatchAgs}
            disabled={agsLoading || !agsExamId}
          >
            <Send size={14} />{' '}
            {agsLoading ? 'Building AGS 2.0 Batch...' : 'Batch LTI 1.3 AGS 2.0 Passback Preview'}
          </button>
        </div>

        {agsError && (
          <div className="callout callout--danger text-xs" role="alert">
            <AlertTriangle size={15} />
            <span>{agsError}</span>
          </div>
        )}

        {agsPreview && (
          <div className="surface-panel--linen stack-md">
            <div className="row-between">
              <div className="row-wrap" style={{ gap: '8px' }}>
                <span className="badge badge--navy mono">
                  AGS {agsPreview.agsVersion || '2.0'} · {agsPreview.examCode}
                </span>
                <span className="badge badge--clear mono">
                  Eligible for Passback: {agsPreview.eligibleCount ?? 0}
                </span>
                <span
                  className={`badge mono ${
                    (agsPreview.heldExcludedCount ?? 0) > 0 ? 'badge--critical' : 'badge--clear'
                  }`}
                >
                  Held Excluded: {agsPreview.heldExcludedCount ?? 0}
                </span>
                {(agsPreview.pendingRubricExcludedCount ?? 0) > 0 && (
                  <span className="badge badge--gold mono">
                    Pending Rubric Excluded: {agsPreview.pendingRubricExcludedCount}
                  </span>
                )}
              </div>

              <button type="button" className="btn btn--secondary btn--xs" onClick={handleCopyAgsJson}>
                {copiedAgs ? <CheckCircle2 size={12} /> : <Copy size={12} />}
                <span>{copiedAgs ? 'Copied JSON' : 'Copy Preview JSON'}</span>
              </button>
            </div>

            {Array.isArray(agsPreview.excludedSessions) && agsPreview.excludedSessions.length > 0 && (
              <div className="stack-sm">
                <span className="form-label">Excluded Sessions (Due-Process / Rubric Gate)</span>
                {agsPreview.excludedSessions.map((exSess) => (
                  <div key={exSess.sessionId} className="callout callout--warn text-xs" style={{ padding: '8px 12px' }}>
                    <ShieldAlert size={14} style={{ flexShrink: 0 }} />
                    <span>
                      <strong>{exSess.studentName}</strong> ({exSess.studentIdCode}) —{' '}
                      <span className="mono">{exSess.status}</span>: {exSess.reason}
                    </span>
                  </div>
                ))}
              </div>
            )}

            <pre className="code-block" style={{ maxHeight: '300px' }}>
              {JSON.stringify(agsPreview, null, 2)}
            </pre>
          </div>
        )}
      </section>

      {/* =====================================================================
          5. CHRONOLOGICAL GRADEBOOK AUDIT LOG STRIP
         ===================================================================== */}
      <section className="surface-panel stack-md" aria-labelledby="gb-audit-heading">
        <div className="row-between">
          <div className="row" style={{ gap: '8px' }}>
            <History size={17} color="var(--accent-navy)" />
            <div>
              <h2 id="gb-audit-heading" style={{ fontSize: '1.15rem' }}>
                Institutional Gradebook Adjustment Audit Log
              </h2>
              <p className="text-xs text-muted">
                Immutable record of all faculty curves, per-question regrades, score overrides, and integrity hold releases.
              </p>
            </div>
          </div>
          <span className="badge badge--navy mono">
            {recentAdjustments.length} Recorded Entry{recentAdjustments.length === 1 ? '' : ' Entries'}
          </span>
        </div>

        {recentAdjustments.length === 0 ? (
          <div className="callout text-xs text-muted">
            No manual gradebook curves, item regrades, or session score overrides have been recorded yet.
          </div>
        ) : (
          <div className="gb-audit-list">
            {recentAdjustments.map((adj) => {
              const badge = adjustmentBadgeMeta(adj.adjustmentType);
              return (
                <div key={adj.id} className="gb-audit-item">
                  <div className="row-between" style={{ gap: '8px' }}>
                    <div className="row-wrap" style={{ gap: '8px' }}>
                      <span className={badge.cls}>{badge.label}</span>
                      <strong className="text-sm" style={{ color: 'var(--ink-primary)' }}>
                        {formatAdjustmentSummary(adj, examMap)}
                      </strong>
                    </div>
                    <span className="mono text-xs text-muted">
                      {adj.createdAt ? new Date(adj.createdAt).toLocaleString() : '—'}
                    </span>
                  </div>
                  <div className="row-between text-xs text-muted" style={{ marginTop: '4px' }}>
                    <span>Reason: {adj.reason || '—'}</span>
                    <span className="mono">Applied by: {adj.appliedBy || 'Faculty'}</span>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </section>

      {/* =====================================================================
          OVERRIDE / RELEASE INTEGRITY HOLD MODAL
         ===================================================================== */}
      {overrideTarget && (
        <div
          className="modal-overlay"
          role="dialog"
          aria-modal="true"
          aria-labelledby="gb-override-title"
          onClick={(e) => {
            if (e.target === e.currentTarget && !overrideSubmitting) setOverrideTarget(null);
          }}
        >
          <div className="modal-card gb-modal-card stack-md">
            <div className="row-between">
              <div>
                <div className="page-eyebrow">Faculty Grade Override &amp; Due-Process Release</div>
                <h2 id="gb-override-title" style={{ fontSize: '1.25rem' }}>
                  {overrideTarget.user?.name} — {overrideTarget.exam?.code}
                </h2>
              </div>
              <button
                type="button"
                className="btn btn--ghost btn--sm"
                onClick={() => setOverrideTarget(null)}
                disabled={overrideSubmitting}
                aria-label="Close override modal"
              >
                <X size={17} />
              </button>
            </div>

            <div className="surface-panel--linen row-between text-xs">
              <div>
                <span className="text-muted">Raw Score:</span>{' '}
                <strong className="mono">
                  {overrideTarget.cell?.rawScore != null ? `${overrideTarget.cell.rawScore}%` : '—'}
                </strong>
                {' · '}
                <span className="text-muted">Current Adjusted:</span>{' '}
                <strong className="mono">
                  {overrideTarget.cell?.adjustedScore != null ? `${overrideTarget.cell.adjustedScore}%` : '—'}
                </strong>
              </div>
              <span className={cellStatusBadgeClass(overrideTarget.cell?.status)}>
                {overrideTarget.cell?.status}
              </span>
            </div>

            <form className="stack-md" onSubmit={handleSubmitOverride}>
              <div className="grid-2">
                <div className="form-group">
                  <label className="form-label" htmlFor="gb-override-score">
                    Adjusted Score (%) *
                  </label>
                  <input
                    id="gb-override-score"
                    type="number"
                    step="0.1"
                    min={0}
                    max={100}
                    required
                    className="input mono"
                    value={overrideScore}
                    onChange={(e) => setOverrideScore(e.target.value)}
                  />
                </div>

                <div className="form-group">
                  <label className="form-label" htmlFor="gb-override-by">
                    Authorizing Faculty / Dean
                  </label>
                  <input
                    id="gb-override-by"
                    className="input"
                    value={overrideAppliedBy}
                    onChange={(e) => setOverrideAppliedBy(e.target.value)}
                  />
                </div>
              </div>

              <div className="form-group">
                <label className="form-label" htmlFor="gb-override-reason">
                  Mandatory Institutional Audit Reason *
                </label>
                <textarea
                  id="gb-override-reason"
                  className="textarea"
                  rows={3}
                  required
                  value={overrideReason}
                  onChange={(e) => setOverrideReason(e.target.value)}
                  placeholder="Document faculty due-process finding, rubric revision, or accreditation justification (permanently logged to SHA-256 session audit chain)..."
                />
              </div>

              <label
                className={`checkbox-row gb-release-box ${
                  overrideReleaseHold ? 'gb-release-box--active' : ''
                }`}
              >
                <input
                  type="checkbox"
                  checked={overrideReleaseHold}
                  onChange={(e) => setOverrideReleaseHold(e.target.checked)}
                />
                <span className="text-sm">
                  <strong>Release Integrity Hold</strong> — set session human disposition to{' '}
                  <span className="mono">cleared</span> and unlock LMS AGS 2.0 passback eligibility
                </span>
              </label>

              {overrideError && (
                <div className="callout callout--danger text-xs" role="alert">
                  <AlertTriangle size={15} />
                  <span>{overrideError}</span>
                </div>
              )}

              <div className="row-between">
                <button
                  type="button"
                  className="btn btn--secondary"
                  onClick={() => setOverrideTarget(null)}
                  disabled={overrideSubmitting}
                >
                  Cancel
                </button>
                <button type="submit" className="btn btn--primary" disabled={overrideSubmitting}>
                  <CheckCircle2 size={15} />{' '}
                  {overrideSubmitting ? 'Saving Audited Override...' : 'Save Audited Override'}
                </button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  );
}
