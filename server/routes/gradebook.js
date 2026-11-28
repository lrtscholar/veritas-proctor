import { Router } from 'express';
import {
  listUsers,
  listExams,
  getExamById,
  getExamByCode,
  listSessions,
  getSessionById,
  updateSession,
  createEvent,
  gradeExamSession,
  getMediaClipCountsBySession,
  createGradebookAdjustment,
  listGradebookAdjustments,
  deleteExamAdjustmentsByType,
} from '../db.js';
import { INSTITUTION } from '../../shared/constants.js';

const LTI_AGS_SCORE_CONTENT_TYPE = 'application/vnd.ims.lis.v1.score+json';
const VALID_CURVE_MODES = new Set(['flat', 'sqrt', 'target_mean', 'reset']);
const VALID_REGRADE_ACTIONS = new Set(['grant_all', 'drop_item', 'restore']);

const DEFAULT_EXAM_WEIGHT_MAP = {
  'mba-640-midterm': 25,
  'mba-615-strategy': 25,
  'mba-670-econ': 20,
  'mba-690-capstone': 30,
};

function clampScore(value) {
  const num = Number(value);
  if (!Number.isFinite(num)) return 0;
  return Number(Math.max(0, Math.min(100, num)).toFixed(1));
}

function calcMean(values, decimals = 1) {
  if (!values.length) return null;
  const total = values.reduce((sum, v) => sum + v, 0);
  return Number((total / values.length).toFixed(decimals));
}

function calcMedian(values) {
  if (!values.length) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  const val =
    sorted.length % 2 === 0
      ? (sorted[mid - 1] + sorted[mid]) / 2
      : sorted[mid];
  return Number(val.toFixed(1));
}

function calcStdDev(values) {
  if (!values.length) return null;
  if (values.length < 2) return 0;
  const meanVal = values.reduce((sum, v) => sum + v, 0) / values.length;
  const variance =
    values.reduce((sum, v) => sum + (v - meanVal) ** 2, 0) / values.length;
  return Number(Math.sqrt(variance).toFixed(2));
}

/**
 * Pure MBA letter grade & 4.0 GPA scale converter.
 * Southern College School of Business graduate scale:
 * >=93 A (4.0), >=90 A- (3.7), >=87 B+ (3.3), >=83 B (3.0), >=80 B- (2.7),
 * >=77 C+ (2.3), >=73 C (2.0), >=70 C- (1.7), <70 F (0.0).
 */
export function scoreToLetterGrade(pct) {
  if (pct === null || pct === undefined || !Number.isFinite(Number(pct))) {
    return { letter: null, gpaPoints: null, band: null };
  }
  const score = Number(pct);
  if (score >= 93) return { letter: 'A', gpaPoints: 4.0, band: 'A' };
  if (score >= 90) return { letter: 'A-', gpaPoints: 3.7, band: 'A' };
  if (score >= 87) return { letter: 'B+', gpaPoints: 3.3, band: 'B' };
  if (score >= 83) return { letter: 'B', gpaPoints: 3.0, band: 'B' };
  if (score >= 80) return { letter: 'B-', gpaPoints: 2.7, band: 'B' };
  if (score >= 77) return { letter: 'C+', gpaPoints: 2.3, band: 'C' };
  if (score >= 73) return { letter: 'C', gpaPoints: 2.0, band: 'C' };
  if (score >= 70) return { letter: 'C-', gpaPoints: 1.7, band: 'C' };
  return { letter: 'F', gpaPoints: 0.0, band: 'F' };
}

function normalizeAdjustment(adj) {
  if (!adj || typeof adj !== 'object') return null;
  return {
    id: adj.id || null,
    examId: adj.examId ?? adj.exam_id ?? null,
    sessionId: adj.sessionId ?? adj.session_id ?? null,
    adjustmentType: adj.adjustmentType ?? adj.adjustment_type ?? '',
    payload: adj.payload ?? (typeof adj.payload_json === 'string' ? JSON.parse(adj.payload_json) : {}),
    reason: adj.reason || '',
    appliedBy: adj.appliedBy ?? adj.applied_by ?? 'Faculty',
    createdAt: adj.createdAt ?? adj.created_at ?? null,
  };
}

function extractActiveRegrades(examId, adjustments = []) {
  const active = new Map();
  for (const raw of adjustments) {
    const adj = normalizeAdjustment(raw);
    if (!adj || adj.examId !== examId || adj.adjustmentType !== 'item_regrade') continue;
    const questionId = adj.payload?.questionId || adj.payload?.question_id;
    const action = String(adj.payload?.action || '').toLowerCase();
    if (!questionId) continue;
    if (action === 'restore') {
      active.delete(questionId);
    } else if (action === 'grant_all' || action === 'drop_item') {
      active.set(questionId, {
        questionId,
        action,
        reason: adj.reason,
        appliedBy: adj.appliedBy,
        createdAt: adj.createdAt,
        adjustmentId: adj.id,
      });
    }
  }
  return active;
}

function extractActiveCurve(examId, adjustments = []) {
  let latest = null;
  for (const raw of adjustments) {
    const adj = normalizeAdjustment(raw);
    if (!adj || adj.examId !== examId || adj.sessionId) continue;
    if (adj.adjustmentType === 'curve') {
      latest = adj;
    } else if (adj.adjustmentType === 'curve_reset') {
      latest = null;
    }
  }
  if (!latest || latest.payload?.mode === 'reset') {
    return null;
  }
  return latest;
}

function extractLatestSessionOverride(sessionId, adjustments = []) {
  let latest = null;
  for (const raw of adjustments) {
    const adj = normalizeAdjustment(raw);
    if (!adj || adj.sessionId !== sessionId || adj.adjustmentType !== 'grade_override') continue;
    latest = adj;
  }
  return latest;
}

function computeRegradedRawScore({ session, exam, activeRegrades }) {
  const mergedRubricGrades = {
    ...(session?.onboarding?.rubricGrades || {}),
    ...(session?.rubricGrades || {}),
  };
  const baseGrading = exam
    ? gradeExamSession({
        exam,
        answers: session?.answers || {},
        questionTimings: session?.questionTimings || {},
        rubricGrades: mergedRubricGrades,
      })
    : null;

  const isCompleted = session?.status === 'submitted' || session?.status === 'terminated';
  const hasStoredScore =
    session?.scorePercent !== null &&
    session?.scorePercent !== undefined &&
    Number.isFinite(Number(session.scorePercent));

  const rawScore = hasStoredScore
    ? clampScore(session.scorePercent)
    : isCompleted && baseGrading
    ? clampScore(baseGrading.scorePercent)
    : null;

  const pendingManualCount = baseGrading ? Number(baseGrading.pendingManualCount || 0) : 0;

  if (
    rawScore === null ||
    !activeRegrades ||
    activeRegrades.size === 0 ||
    !baseGrading ||
    !Array.isArray(exam?.questions) ||
    exam.questions.length === 0
  ) {
    return {
      rawScore,
      regradedScore: rawScore,
      pendingManualCount,
      baseGrading,
    };
  }

  const questions = exam.questions;
  const allHaveMaxPoints = questions.every((q) => Number(q?.maxPoints) > 0);
  let earnedWeight = 0;
  let gradedWeight = 0;

  for (const item of baseGrading.questionBreakdown) {
    const q = questions[item.index - 1];
    const weight = allHaveMaxPoints ? Number(q?.maxPoints || item.maxPoints || 1) : 1;
    const regrade = activeRegrades.get(item.questionId);

    if (regrade?.action === 'drop_item') {
      // Dropped item excluded from both numerator and denominator
      continue;
    }

    if (regrade?.action === 'grant_all') {
      // Grant full credit to every candidate on this item
      earnedWeight += weight;
      gradedWeight += weight;
      continue;
    }

    if (item.pendingManualReview) {
      continue;
    }

    if (item.type === 'spreadsheet') {
      earnedWeight += Math.max(0, Math.min(1, Number(item.fractionCorrect || 0))) * weight;
      gradedWeight += weight;
    } else if (item.type === 'essay') {
      const maxPts = Number(item.maxPoints || weight);
      const frac = maxPts > 0 ? Number(item.earnedPoints || 0) / maxPts : 0;
      earnedWeight += Math.max(0, Math.min(1, frac)) * weight;
      gradedWeight += weight;
    } else {
      if (item.isCorrect) {
        earnedWeight += weight;
      }
      gradedWeight += weight;
    }
  }

  const regradedScore =
    gradedWeight > 0 ? clampScore((earnedWeight / gradedWeight) * 100) : 0;

  return {
    rawScore,
    regradedScore,
    pendingManualCount,
    baseGrading,
  };
}

/**
 * Pure institutional score adjustment engine:
 * 1. Starts from raw earned score (dynamically recomputing item_regrade adjustments:
 *    'grant_all' grants credit on that question; 'drop_item' excludes it from scoring).
 * 2. Applies active exam-level curve ('flat', 'sqrt', or 'target_mean', clamped 0..100).
 * 3. Applies latest session-level grade_override if present (authoritative precedence).
 */
export function computeAdjustedExamScore({
  session,
  exam,
  adjustments = [],
  rawExamMean = null,
} = {}) {
  if (!session) {
    return {
      rawScore: null,
      regradedScore: null,
      curvedScore: null,
      adjustedScore: null,
      delta: 0,
      hasRegrade: false,
      hasCurve: false,
      overrideApplied: false,
      overrideReason: null,
      overrideBy: null,
      pendingManualCount: 0,
      letterGrade: null,
      gpaPoints: null,
      band: null,
    };
  }

  const examId = exam?.id || session.examId;
  const activeRegrades = extractActiveRegrades(examId, adjustments);
  const activeCurve = extractActiveCurve(examId, adjustments);
  const latestOverride = extractLatestSessionOverride(session.id, adjustments);

  const { rawScore, regradedScore, pendingManualCount } = computeRegradedRawScore({
    session,
    exam,
    activeRegrades,
  });

  // Step 2: Apply active exam-level curve
  let curvedScore = regradedScore;
  const hasCurve = Boolean(activeCurve && regradedScore !== null);
  if (hasCurve) {
    const mode = String(activeCurve.payload?.mode || '').toLowerCase();
    if (mode === 'flat') {
      const amount = Number(activeCurve.payload?.amount ?? 0);
      curvedScore = clampScore(regradedScore + (Number.isFinite(amount) ? amount : 0));
    } else if (mode === 'sqrt') {
      curvedScore = clampScore(10 * Math.sqrt(Math.max(0, regradedScore)));
    } else if (mode === 'target_mean') {
      const targetMean = Number(activeCurve.payload?.targetMean);
      const effectiveRawMean =
        rawExamMean !== null && Number.isFinite(Number(rawExamMean))
          ? Number(rawExamMean)
          : Number.isFinite(Number(activeCurve.payload?.rawExamMean))
          ? Number(activeCurve.payload.rawExamMean)
          : null;
      if (Number.isFinite(targetMean) && effectiveRawMean !== null) {
        curvedScore = clampScore(regradedScore + (targetMean - effectiveRawMean));
      }
    }
  }

  // Step 3: Apply authoritative session-level grade override if present
  let adjustedScore = curvedScore !== null ? clampScore(curvedScore) : null;
  let overrideApplied = false;
  let overrideReason = null;
  let overrideBy = null;

  if (
    latestOverride &&
    latestOverride.payload?.adjustedScorePercent !== undefined &&
    latestOverride.payload?.adjustedScorePercent !== null &&
    Number.isFinite(Number(latestOverride.payload.adjustedScorePercent))
  ) {
    adjustedScore = clampScore(Number(latestOverride.payload.adjustedScorePercent));
    overrideApplied = true;
    overrideReason = latestOverride.reason || '';
    overrideBy = latestOverride.appliedBy || 'Faculty';
  }

  const gradeInfo = scoreToLetterGrade(adjustedScore);
  const delta =
    rawScore !== null && adjustedScore !== null
      ? Number((adjustedScore - rawScore).toFixed(1))
      : 0;

  return {
    rawScore,
    regradedScore,
    curvedScore,
    adjustedScore,
    delta,
    hasRegrade: activeRegrades.size > 0,
    hasCurve,
    overrideApplied,
    overrideReason,
    overrideBy,
    pendingManualCount,
    letterGrade: gradeInfo.letter,
    gpaPoints: gradeInfo.gpaPoints,
    band: gradeInfo.band,
  };
}

function isIntegrityHeldSession(session) {
  if (!session) return false;
  return (
    session.status === 'terminated' ||
    session.humanDisposition === 'flagged_review' ||
    session.humanDisposition === 'confirmed_violation' ||
    session.humanDisposition === 'appeal_requested'
  );
}

function pickAuthoritativeSession(sessions) {
  if (!sessions || sessions.length === 0) return null;
  // Prefer most recent completed session; otherwise most recent active/onboarding session
  const submitted = sessions.filter(
    (s) => s.status === 'submitted' || s.status === 'terminated'
  );
  if (submitted.length > 0) {
    return submitted[0]; // listSessions already orders by created_at DESC
  }
  return sessions[0];
}

function resolveExamWeights(exams) {
  const rawWeights = exams.map((exam) =>
    Number(DEFAULT_EXAM_WEIGHT_MAP[exam.id] ?? 25)
  );
  const totalRaw = rawWeights.reduce((sum, w) => sum + w, 0) || 1;
  const map = new Map();
  exams.forEach((exam, idx) => {
    const normalized = Number((rawWeights[idx] / totalRaw).toFixed(4));
    const weightPct = Number(((rawWeights[idx] / totalRaw) * 100).toFixed(1));
    map.set(exam.id, { weight: normalized, weightPct });
  });
  return map;
}

/**
 * Computes the complete Southern College School of Business MBA Gradebook snapshot.
 */
export function buildGradebookData({ examIdFilter = null } = {}) {
  const allExams = listExams();
  const examsList = examIdFilter
    ? allExams.filter((e) => e.id === examIdFilter || e.code.toUpperCase() === String(examIdFilter).toUpperCase())
    : allExams;

  const students = listUsers('student');
  const allSessions = listSessions();
  const allAdjustments = listGradebookAdjustments();
  const clipCountsBySession = getMediaClipCountsBySession();
  const weightMap = resolveExamWeights(allExams);

  // Index sessions by (userId, examId)
  const sessionsByUserExam = new Map();
  for (const s of allSessions) {
    const key = `${s.userId}::${s.examId}`;
    if (!sessionsByUserExam.has(key)) {
      sessionsByUserExam.set(key, []);
    }
    sessionsByUserExam.get(key).push(s);
  }

  // First pass: compute pre-curve raw/regraded exam mean across authoritative completed student sessions
  const examPreCurveMeans = new Map();
  const examActiveRegrades = new Map();
  const examActiveCurves = new Map();

  for (const exam of examsList) {
    const activeRegrades = extractActiveRegrades(exam.id, allAdjustments);
    const activeCurve = extractActiveCurve(exam.id, allAdjustments);
    examActiveRegrades.set(exam.id, activeRegrades);
    examActiveCurves.set(exam.id, activeCurve);

    const preCurveScores = [];
    for (const student of students) {
      const candidateSessions = sessionsByUserExam.get(`${student.id}::${exam.id}`) || [];
      const session = pickAuthoritativeSession(candidateSessions);
      if (!session || (session.status !== 'submitted' && session.status !== 'terminated')) {
        continue;
      }
      const { regradedScore } = computeRegradedRawScore({
        session,
        exam,
        activeRegrades,
      });
      if (regradedScore !== null) {
        preCurveScores.push(regradedScore);
      }
    }
    examPreCurveMeans.set(exam.id, calcMean(preCurveScores, 2));
  }

  // Second pass: compute every student's row and per-exam grade cells
  const examRawScoresMap = new Map(examsList.map((e) => [e.id, []]));
  const examAdjustedScoresMap = new Map(examsList.map((e) => [e.id, []]));
  const gradeDistribution = { A: 0, B: 0, C: 0, F: 0 };
  let totalHeldForIntegrityCount = 0;
  let totalPendingRubricCount = 0;

  const rows = students.map((student) => {
    const examGrades = {};
    let weightedScoreNumerator = 0;
    let weightedGpaNumerator = 0;
    let totalWeightApplied = 0;
    let completedExams = 0;
    let heldCount = 0;
    let pendingRubricCount = 0;

    for (const exam of examsList) {
      const candidateSessions = sessionsByUserExam.get(`${student.id}::${exam.id}`) || [];
      const session = pickAuthoritativeSession(candidateSessions);
      const weightInfo = weightMap.get(exam.id) || { weight: 0.25, weightPct: 25 };

      if (!session) {
        examGrades[exam.id] = {
          sessionId: null,
          status: 'Not Taken',
          rawScore: null,
          adjustedScore: null,
          delta: 0,
          letterGrade: null,
          gpaPoints: null,
          trustScore: null,
          riskLevel: null,
          humanDisposition: null,
          overrideReason: null,
          hasVideoClips: false,
          videoClipCount: 0,
        };
        continue;
      }

      const clipCount = clipCountsBySession.get(session.id) || 0;
      const isCompleted =
        session.status === 'submitted' || session.status === 'terminated';

      if (!isCompleted) {
        examGrades[exam.id] = {
          sessionId: session.id,
          status: 'In Progress',
          rawScore: null,
          adjustedScore: null,
          delta: 0,
          letterGrade: null,
          gpaPoints: null,
          trustScore: session.trustScore,
          riskLevel: session.riskLevel,
          humanDisposition: session.humanDisposition,
          overrideReason: null,
          hasVideoClips: clipCount > 0,
          videoClipCount: clipCount,
        };
        continue;
      }

      const computed = computeAdjustedExamScore({
        session,
        exam,
        adjustments: allAdjustments,
        rawExamMean: examPreCurveMeans.get(exam.id),
      });

      const isHeld = isIntegrityHeldSession(session);
      const isPendingRubric = computed.pendingManualCount > 0;
      const isAdjusted =
        computed.overrideApplied || computed.hasCurve || computed.hasRegrade;

      let cellStatus = 'Official';
      if (isHeld) {
        cellStatus = 'Held — Integrity Review';
        heldCount += 1;
        totalHeldForIntegrityCount += 1;
      } else if (isPendingRubric) {
        cellStatus = 'Pending Rubric';
        pendingRubricCount += 1;
        totalPendingRubricCount += 1;
      } else if (isAdjusted) {
        cellStatus = 'Adjusted';
      }

      completedExams += 1;

      if (computed.rawScore !== null) {
        examRawScoresMap.get(exam.id).push(computed.rawScore);
      }
      if (computed.adjustedScore !== null) {
        examAdjustedScoresMap.get(exam.id).push(computed.adjustedScore);
        weightedScoreNumerator += computed.adjustedScore * weightInfo.weight;
        if (computed.gpaPoints !== null) {
          weightedGpaNumerator += computed.gpaPoints * weightInfo.weight;
        }
        totalWeightApplied += weightInfo.weight;
        if (computed.band && gradeDistribution[computed.band] !== undefined) {
          gradeDistribution[computed.band] += 1;
        }
      }

      examGrades[exam.id] = {
        sessionId: session.id,
        status: cellStatus,
        rawScore: computed.rawScore,
        adjustedScore: computed.adjustedScore,
        delta: computed.delta,
        letterGrade: computed.letterGrade,
        gpaPoints: computed.gpaPoints,
        trustScore: session.trustScore,
        riskLevel: session.riskLevel,
        humanDisposition: session.humanDisposition,
        overrideReason: computed.overrideReason,
        hasVideoClips: clipCount > 0,
        videoClipCount: clipCount,
        pendingManualCount: computed.pendingManualCount,
        submittedAt: session.submittedAt,
      };
    }

    const weightedAverage =
      totalWeightApplied > 0
        ? Number((weightedScoreNumerator / totalWeightApplied).toFixed(1))
        : null;
    const mbaGpa =
      totalWeightApplied > 0
        ? Number((weightedGpaNumerator / totalWeightApplied).toFixed(2))
        : null;
    const overallGradeInfo = scoreToLetterGrade(weightedAverage);

    return {
      user: {
        id: student.id,
        name: student.name,
        email: student.email,
        studentIdCode: student.studentIdCode,
        program: student.program,
        accommodations: student.accommodations,
      },
      examGrades,
      weightedAverage,
      overallLetterGrade: overallGradeInfo.letter,
      mbaGpa,
      completedExams,
      heldCount,
      pendingRubricCount,
    };
  });

  // Build exam-level statistics array
  const exams = examsList.map((exam) => {
    const rawScores = examRawScoresMap.get(exam.id) || [];
    const adjustedScores = examAdjustedScoresMap.get(exam.id) || [];
    const passedCount = adjustedScores.filter((s) => s >= 70).length;
    const activeCurveRow = examActiveCurves.get(exam.id);
    const activeRegradesMap = examActiveRegrades.get(exam.id);
    const weightInfo = weightMap.get(exam.id) || { weight: 0.25, weightPct: 25 };

    return {
      id: exam.id,
      code: exam.code,
      title: exam.title,
      course: exam.course,
      instructor: exam.instructor,
      weight: weightInfo.weight,
      weightPct: weightInfo.weightPct,
      questionCount: exam.questionCount,
      questions: (exam.questions || []).map((q, idx) => ({
        id: q.id,
        index: idx + 1,
        type: q.type || 'mcq',
        topic: q.topic || 'MBA Core Item',
        difficulty: q.difficulty || 'medium',
        maxPoints: Number(q.maxPoints || 1),
      })),
      submittedCount: adjustedScores.length,
      rawMean: calcMean(rawScores, 1),
      adjustedMean: calcMean(adjustedScores, 1),
      median: calcMedian(adjustedScores),
      stdDev: calcStdDev(adjustedScores),
      passRatePct:
        adjustedScores.length > 0
          ? Number(((passedCount / adjustedScores.length) * 100).toFixed(1))
          : null,
      activeCurve: activeCurveRow
        ? {
            id: activeCurveRow.id,
            mode: activeCurveRow.payload?.mode || null,
            amount: activeCurveRow.payload?.amount ?? null,
            targetMean: activeCurveRow.payload?.targetMean ?? null,
            reason: activeCurveRow.reason,
            appliedBy: activeCurveRow.appliedBy,
            createdAt: activeCurveRow.createdAt,
          }
        : null,
      regradedQuestions: activeRegradesMap ? [...activeRegradesMap.values()] : [],
    };
  });

  const studentAverages = rows
    .map((r) => r.weightedAverage)
    .filter((v) => v !== null && Number.isFinite(v));
  const studentGpas = rows
    .map((r) => r.mbaGpa)
    .filter((v) => v !== null && Number.isFinite(v));

  const summary = {
    totalStudents: students.length,
    totalExams: exams.length,
    cohortMeanPct: calcMean(studentAverages, 1),
    cohortGpa: calcMean(studentGpas, 2),
    heldForIntegrityCount: totalHeldForIntegrityCount,
    pendingRubricCount: totalPendingRubricCount,
    gradeDistribution,
  };

  const recentAdjustments = [...allAdjustments].reverse().slice(0, 50);

  return {
    generatedAt: new Date().toISOString(),
    institution: {
      name: INSTITUTION.name,
      school: INSTITUTION.school,
      platformName: INSTITUTION.platformName,
    },
    exams,
    rows,
    summary,
    recentAdjustments,
  };
}

function escapeCsvCell(value) {
  if (value === null || value === undefined) return '';
  const str = String(value);
  if (/[",\r\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

export function createGradebookRouter(wsHub) {
  const router = Router();

  /**
   * GET /api/gradebook
   * Returns the complete Southern College School of Business MBA Gradebook:
   * per-exam analytics, per-student matrix with status badges, cohort KPI summary,
   * grade distribution, and adjustment audit trail.
   */
  router.get('/', (req, res) => {
    const examIdFilter = req.query.examId ? String(req.query.examId) : null;
    return res.json(buildGradebookData({ examIdFilter }));
  });

  /**
   * POST /api/gradebook/exams/:examId/curve
   * Applies or resets an exam-wide curve ('flat', 'sqrt', 'target_mean', or 'reset'),
   * persists in SQLite `gradebook_adjustments`, and returns refreshed stats & summary.
   */
  router.post('/exams/:examId/curve', (req, res) => {
    const exam = getExamById(req.params.examId) || getExamByCode(req.params.examId);
    if (!exam) {
      return res.status(404).json({ error: `Exam "${req.params.examId}" not found.` });
    }

    const body = req.body || {};
    const mode = String(body.mode || '').trim().toLowerCase();
    if (!VALID_CURVE_MODES.has(mode)) {
      return res.status(400).json({
        error: `Invalid curve mode "${mode}". Expected one of: flat, sqrt, target_mean, reset.`,
      });
    }

    const reason = String(body.reason || '').trim();
    const appliedBy = String(body.appliedBy || body.applied_by || 'Faculty').trim() || 'Faculty';

    const payload = { mode };
    if (mode === 'flat') {
      const amount = Number(body.amount);
      if (!Number.isFinite(amount) || amount < -50 || amount > 50) {
        return res.status(400).json({
          error: 'Flat curve requires a numeric amount between -50 and +50.',
        });
      }
      payload.amount = Number(amount.toFixed(2));
    } else if (mode === 'target_mean') {
      const targetMean = Number(body.targetMean ?? body.target_mean);
      if (!Number.isFinite(targetMean) || targetMean < 0 || targetMean > 100) {
        return res.status(400).json({
          error: 'Target mean curve requires a numeric targetMean between 0 and 100.',
        });
      }
      // Snapshot pre-curve mean for standalone transparency alongside dynamic computation
      const currentSnapshot = buildGradebookData();
      const currentExamStats = currentSnapshot.exams.find((e) => e.id === exam.id);
      payload.targetMean = Number(targetMean.toFixed(1));
      if (currentExamStats?.rawMean !== null && currentExamStats?.rawMean !== undefined) {
        payload.rawExamMean = currentExamStats.rawMean;
      }
    }

    // Replace any prior active curve for this exam
    deleteExamAdjustmentsByType(exam.id, 'curve');

    let adjustment = null;
    if (mode === 'reset') {
      adjustment = createGradebookAdjustment({
        examId: exam.id,
        sessionId: null,
        adjustmentType: 'curve_reset',
        payload: { mode: 'reset' },
        reason: reason || 'Curve reset to raw/regraded scores',
        appliedBy,
      });
    } else {
      adjustment = createGradebookAdjustment({
        examId: exam.id,
        sessionId: null,
        adjustmentType: 'curve',
        payload,
        reason: reason || `Applied ${mode} curve`,
        appliedBy,
      });
    }

    const updatedGradebook = buildGradebookData();
    const updatedExam = updatedGradebook.exams.find((e) => e.id === exam.id) || null;

    wsHub?.broadcastToProctors(null, {
      type: 'gradebook_updated',
      sessionId: null,
      payload: {
        action: 'curve',
        examId: exam.id,
        mode,
        adjustment,
        summary: updatedGradebook.summary,
      },
      timestamp: new Date().toISOString(),
    });

    return res.json({
      ok: true,
      examId: exam.id,
      adjustment,
      exam: updatedExam,
      summary: updatedGradebook.summary,
      gradebook: updatedGradebook,
    });
  });

  /**
   * POST /api/gradebook/exams/:examId/regrade-question
   * Dynamically grants full credit ('grant_all'), excludes ('drop_item'), or restores
   * ('restore') a specific exam question across all candidates with full audit trail.
   */
  router.post('/exams/:examId/regrade-question', (req, res) => {
    const exam = getExamById(req.params.examId) || getExamByCode(req.params.examId);
    if (!exam) {
      return res.status(404).json({ error: `Exam "${req.params.examId}" not found.` });
    }

    const body = req.body || {};
    const questionId = String(body.questionId || body.question_id || '').trim();
    const action = String(body.action || '').trim().toLowerCase();

    if (!questionId) {
      return res.status(400).json({ error: 'questionId is required.' });
    }
    if (!VALID_REGRADE_ACTIONS.has(action)) {
      return res.status(400).json({
        error: `Invalid regrade action "${action}". Expected one of: grant_all, drop_item, restore.`,
      });
    }

    const question = (exam.questions || []).find((q) => q.id === questionId);
    if (!question) {
      return res.status(404).json({
        error: `Question "${questionId}" does not exist on exam "${exam.id}".`,
      });
    }

    const reason = String(body.reason || '').trim();
    const appliedBy = String(body.appliedBy || body.applied_by || 'Faculty').trim() || 'Faculty';

    const adjustment = createGradebookAdjustment({
      examId: exam.id,
      sessionId: null,
      adjustmentType: 'item_regrade',
      payload: {
        questionId,
        action,
        topic: question.topic || null,
      },
      reason:
        reason ||
        `Item regrade (${action}) applied to question ${questionId}`,
      appliedBy,
    });

    const updatedGradebook = buildGradebookData();
    const updatedExam = updatedGradebook.exams.find((e) => e.id === exam.id) || null;
    const affectedStudents = updatedGradebook.rows
      .filter((row) => row.examGrades[exam.id]?.sessionId && row.examGrades[exam.id]?.adjustedScore !== null)
      .map((row) => {
        const cell = row.examGrades[exam.id];
        return {
          userId: row.user.id,
          studentName: row.user.name,
          studentIdCode: row.user.studentIdCode,
          sessionId: cell.sessionId,
          status: cell.status,
          rawScore: cell.rawScore,
          adjustedScore: cell.adjustedScore,
          delta: cell.delta,
          letterGrade: cell.letterGrade,
          gpaPoints: cell.gpaPoints,
        };
      });

    wsHub?.broadcastToProctors(null, {
      type: 'gradebook_updated',
      sessionId: null,
      payload: {
        action: 'item_regrade',
        examId: exam.id,
        questionId,
        regradeAction: action,
        adjustment,
        summary: updatedGradebook.summary,
      },
      timestamp: new Date().toISOString(),
    });

    return res.json({
      ok: true,
      examId: exam.id,
      questionId,
      action,
      adjustment,
      affectedStudents,
      exam: updatedExam,
      summary: updatedGradebook.summary,
    });
  });

  /**
   * POST /api/gradebook/sessions/:sessionId/override
   * Applies an authoritative per-student score override with mandatory audit reason,
   * optionally releases an integrity hold (`humanDisposition = 'cleared'`), and appends
   * a cryptographically hash-chained `gradebook_override_applied` audit event.
   */
  router.post('/sessions/:sessionId/override', (req, res) => {
    const session = getSessionById(req.params.sessionId);
    if (!session) {
      return res.status(404).json({ error: `Session "${req.params.sessionId}" not found.` });
    }

    const body = req.body || {};
    const rawScorePct = body.adjustedScorePercent ?? body.adjusted_score_percent;
    const parsedScore = Number(rawScorePct);
    if (
      rawScorePct === undefined ||
      rawScorePct === null ||
      rawScorePct === '' ||
      !Number.isFinite(parsedScore) ||
      parsedScore < 0 ||
      parsedScore > 100
    ) {
      return res.status(400).json({
        error: 'adjustedScorePercent must be a finite number between 0 and 100.',
      });
    }

    const reason = String(body.reason || '').trim();
    if (!reason) {
      return res.status(400).json({
        error: 'A non-empty audit reason is required for a faculty gradebook override.',
      });
    }

    const releaseIntegrityHold = Boolean(
      body.releaseIntegrityHold ?? body.release_integrity_hold ?? false
    );
    const appliedBy = String(body.appliedBy || body.applied_by || 'Faculty').trim() || 'Faculty';
    const normalizedScore = clampScore(parsedScore);
    const nowIso = new Date().toISOString();

    const adjustment = createGradebookAdjustment({
      examId: session.examId,
      sessionId: session.id,
      adjustmentType: 'grade_override',
      payload: {
        adjustedScorePercent: normalizedScore,
        previousRawScore: session.scorePercent,
        releaseIntegrityHold,
      },
      reason,
      appliedBy,
      createdAt: nowIso,
    });

    let updatedSession = session;
    if (releaseIntegrityHold) {
      updatedSession = updateSession(session.id, {
        humanDisposition: 'cleared',
      });
    }

    const event = createEvent({
      sessionId: session.id,
      timestamp: nowIso,
      source: 'proctor',
      eventType: 'gradebook_override_applied',
      severity: 'info',
      confidence: 1.0,
      description: `Faculty (${appliedBy}) applied gradebook score override to ${normalizedScore}%${
        releaseIntegrityHold ? ' and released academic integrity hold (disposition cleared)' : ''
      }. Reason: ${reason}`,
      metadata: {
        adjustmentId: adjustment.id,
        previousRawScore: session.scorePercent,
        adjustedScorePercent: normalizedScore,
        releaseIntegrityHold,
        reason,
        appliedBy,
      },
    });

    const updatedGradebook = buildGradebookData();
    const studentRow = updatedGradebook.rows.find((r) => r.user.id === session.userId);
    const updatedGrade = studentRow?.examGrades?.[session.examId] || null;

    wsHub?.broadcastToProctors(session.id, {
      type: 'gradebook_updated',
      sessionId: session.id,
      payload: {
        action: 'grade_override',
        sessionId: session.id,
        examId: session.examId,
        adjustment,
        updatedGrade,
        session: updatedSession,
        event,
      },
      timestamp: nowIso,
    });

    return res.json({
      session: updatedSession,
      adjustment,
      event,
      updatedGrade,
      summary: updatedGradebook.summary,
    });
  });

  /**
   * GET /api/gradebook/export.csv
   * Exports a clean RFC-4180 Canvas / Blackboard / Moodle-compatible MBA Gradebook CSV.
   */
  router.get('/export.csv', (req, res) => {
    const examIdFilter = req.query.examId ? String(req.query.examId) : null;
    const data = buildGradebookData({ examIdFilter });

    const headers = [
      'Student',
      'ID',
      'SIS User ID',
      'SIS Login ID',
      'Section',
    ];
    for (const exam of data.exams) {
      headers.push(`${exam.code}: ${exam.title} (100)`);
      headers.push(`${exam.code} Letter`);
      headers.push(`${exam.code} Status`);
      headers.push(`${exam.code} Trust Score`);
    }
    headers.push('Weighted Average (%)', 'Final Grade', 'MBA GPA');

    const lines = [headers.map(escapeCsvCell).join(',')];

    for (const row of data.rows) {
      const cells = [
        row.user.name,
        row.user.id,
        row.user.studentIdCode || '',
        row.user.email,
        row.user.program || 'Southern College MBA',
      ];
      for (const exam of data.exams) {
        const g = row.examGrades[exam.id];
        cells.push(
          g && g.adjustedScore !== null && g.adjustedScore !== undefined
            ? g.adjustedScore
            : ''
        );
        cells.push(g?.letterGrade || '');
        cells.push(g?.status || 'Not Taken');
        cells.push(
          g && g.trustScore !== null && g.trustScore !== undefined
            ? g.trustScore
            : ''
        );
      }
      cells.push(
        row.weightedAverage !== null ? row.weightedAverage : '',
        row.overallLetterGrade || '',
        row.mbaGpa !== null ? row.mbaGpa.toFixed(2) : ''
      );
      lines.push(cells.map(escapeCsvCell).join(','));
    }

    const csv = `${lines.join('\r\n')}\r\n`;
    res.setHeader('Content-Type', 'text/csv; charset=utf-8');
    res.setHeader(
      'Content-Disposition',
      'attachment; filename="southern-college-mba-gradebook.csv"'
    );
    return res.status(200).send(csv);
  });

  /**
   * POST /api/gradebook/batch-ags-preview
   * Builds a batch IMS LTI AGS 2.0 score passback array for all Official / Adjusted
   * (non-held, rubric-complete) completed sessions on an exam.
   */
  router.post('/batch-ags-preview', (req, res) => {
    const body = req.body || {};
    const requestedExamId = String(body.examId || body.exam_id || body.examCode || '').trim();
    if (!requestedExamId) {
      return res.status(400).json({ error: 'examId is required for batch AGS 2.0 preview.' });
    }

    const exam = getExamById(requestedExamId) || getExamByCode(requestedExamId);
    if (!exam) {
      return res.status(404).json({ error: `Exam "${requestedExamId}" not found.` });
    }

    const rawMax = Number(body.scoreMaximum ?? body.score_maximum ?? 100);
    const scoreMaximum = Number.isFinite(rawMax) && rawMax > 0 ? rawMax : 100;

    const gradebook = buildGradebookData();
    const scores = [];
    const excludedSessions = [];
    let heldExcludedCount = 0;
    let pendingRubricExcludedCount = 0;

    for (const row of gradebook.rows) {
      const cell = row.examGrades[exam.id];
      if (!cell || !cell.sessionId) continue;

      if (cell.status === 'In Progress' || cell.status === 'Not Taken') {
        continue;
      }

      if (cell.status === 'Held — Integrity Review') {
        heldExcludedCount += 1;
        excludedSessions.push({
          sessionId: cell.sessionId,
          studentName: row.user.name,
          studentIdCode: row.user.studentIdCode,
          status: cell.status,
          reason: 'Excluded from LMS passback pending human Academic Integrity due-process resolution.',
        });
        continue;
      }

      if (cell.status === 'Pending Rubric') {
        pendingRubricExcludedCount += 1;
        excludedSessions.push({
          sessionId: cell.sessionId,
          studentName: row.user.name,
          studentIdCode: row.user.studentIdCode,
          status: cell.status,
          reason: 'Excluded from LMS passback until faculty essay rubric grading is completed.',
        });
        continue;
      }

      if (cell.adjustedScore === null || cell.adjustedScore === undefined) {
        continue;
      }

      const session = getSessionById(cell.sessionId);
      const baseLineItem =
        session?.onboarding?.agsLineItemUrl ||
        `https://canvas.southerncollege.edu/api/lti/courses/${encodeURIComponent(
          exam.code || 'MBA'
        )}/line_items/${encodeURIComponent(exam.id)}`;
      const scoresEndpoint = baseLineItem.endsWith('/scores')
        ? baseLineItem
        : `${baseLineItem.replace(/\/+$/, '')}/scores`;
      const ltiUserId =
        session?.onboarding?.ltiSub || row.user.studentIdCode || row.user.id;
      const scoreGiven = Number(((cell.adjustedScore / 100) * scoreMaximum).toFixed(2));

      scores.push({
        sessionId: cell.sessionId,
        userId: row.user.id,
        studentName: row.user.name,
        studentIdCode: row.user.studentIdCode,
        status: cell.status,
        rawScore: cell.rawScore,
        adjustedScore: cell.adjustedScore,
        letterGrade: cell.letterGrade,
        gpaPoints: cell.gpaPoints,
        contentType: LTI_AGS_SCORE_CONTENT_TYPE,
        scoresEndpoint,
        scorePayload: {
          timestamp: session?.submittedAt || new Date().toISOString(),
          scoreGiven,
          scoreMaximum,
          comment: `VeritasProctor (${INSTITUTION.name}) — ${exam.code} | Grade: ${cell.letterGrade} (${cell.adjustedScore}%) | Trust: ${cell.trustScore}/100 (${cell.riskLevel}) | Status: ${cell.status}`,
          activityProgress: 'Completed',
          gradingProgress: 'FullyGraded',
          userId: ltiUserId,
        },
      });
    }

    return res.json({
      agsVersion: '2.0',
      contentType: LTI_AGS_SCORE_CONTENT_TYPE,
      examId: exam.id,
      examCode: exam.code,
      examTitle: exam.title,
      scoreMaximum,
      eligibleCount: scores.length,
      heldExcludedCount,
      pendingRubricExcludedCount,
      excludedSessions,
      scores,
      generatedAt: new Date().toISOString(),
    });
  });

  return router;
}
