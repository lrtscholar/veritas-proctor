import { Router } from 'express';
import {
  getSessionById,
  getSessionByPrefix,
  listSessions,
  getExamById,
  getExamByCode,
  getUserById,
  getUserByStudentCode,
  updateSession,
  listSessionEvents,
  getEventById,
  updateEventDisposition,
  createEvent,
  listChatMessages,
  verifySessionAuditChain,
  computeServerClock,
  gradeExamSession,
  listMediaAccessLogs,
} from '../db.js';
import { INSTITUTION } from '../../shared/constants.js';
import { adjudicateSession } from '../services/llmAdjudicator.js';
import { analyzeBehavioralTelemetry } from '../services/behavioralAnalytics.js';
import {
  decodeWatermark,
  generateVisualWatermarkToken,
  decodeVisualWatermarkToken,
} from '../services/watermark.js';
import { sha256Hex } from '../services/crypto.js';

const VALID_HUMAN_DISPOSITIONS = new Set([
  'pending',
  'cleared',
  'flagged_review',
  'confirmed_violation',
  'appeal_requested',
]);

const VALID_EVENT_DISPOSITIONS = new Set([
  'unreviewed',
  'dismissed_fp',
  'confirmed',
]);

const VALID_PROCTOR_ACTIONS = new Set([
  'pause',
  'resume',
  'terminate',
  'warn',
]);

export function createProctorRouter(wsHub) {
  const router = Router();

  /**
   * POST /api/sessions/:id/proctor-action
   * Issues a live proctor command (pause, resume, terminate, warn), updates session status,
   * logs an audit event, and pushes immediately to the student exam room via WebSocket.
   */
  router.post('/sessions/:id/proctor-action', (req, res) => {
    const action = String(req.body?.action || '').toLowerCase();
    if (!VALID_PROCTOR_ACTIONS.has(action)) {
      return res.status(400).json({
        error: `Invalid proctor action "${action}". Expected one of: pause, resume, terminate, warn.`,
      });
    }

    const session = getSessionById(req.params.id);
    if (!session) {
      return res.status(404).json({ error: `Session "${req.params.id}" not found.` });
    }

    const warningCategory =
      req.body?.warningCategory ?? req.body?.warning_category ?? req.body?.category ?? null;

    const result = wsHub.handleProctorControl(session.id, {
      action,
      message: req.body?.message || '',
      proctorName: req.body?.proctorName || req.body?.proctor_name || 'Dr. Arthur Reynolds',
      ...(warningCategory ? { warningCategory } : {}),
    });

    if (!result) {
      return res.status(500).json({ error: 'Failed to execute proctor action.' });
    }

    return res.json(result);
  });

  /**
   * POST /api/sessions/:id/adjudicate
   * Re-runs the Tier 3 LLM / Multimodal Expert Adjudicator on the full session timeline.
   */
  router.post('/sessions/:id/adjudicate', async (req, res, next) => {
    try {
      const session = getSessionById(req.params.id);
      if (!session) {
        return res.status(404).json({ error: `Session "${req.params.id}" not found.` });
      }

      const exam = getExamById(session.examId);
      const user = getUserById(session.userId);
      const events = listSessionEvents(session.id);
      const cohortSessions = listSessions({ examId: session.examId });
      const behavioralAnalysis = analyzeBehavioralTelemetry({
        session,
        exam,
        user,
        cohortSessions,
      });

      const adjudication = await adjudicateSession({
        session,
        exam,
        user,
        events,
        behavioralAnalysis,
        cohortSessions,
      });
      const updatedSession = updateSession(session.id, {
        llmAdjudication: adjudication,
      });

      wsHub?.broadcastToProctors(session.id, {
        type: 'session_adjudicated',
        sessionId: session.id,
        payload: { adjudication, behavioralAnalysis, session: updatedSession },
        timestamp: new Date().toISOString(),
      });

      return res.json({ adjudication, behavioralAnalysis, session: updatedSession });
    } catch (err) {
      return next(err);
    }
  });

  /**
   * PATCH /api/sessions/:id/disposition
   * Updates human proctor/faculty disposition and due-process reviewer notes.
   */
  router.patch('/sessions/:id/disposition', (req, res) => {
    const session = getSessionById(req.params.id);
    if (!session) {
      return res.status(404).json({ error: `Session "${req.params.id}" not found.` });
    }

    const humanDisposition =
      req.body?.humanDisposition ?? req.body?.human_disposition ?? session.humanDisposition;
    const reviewerNotes =
      req.body?.reviewerNotes ?? req.body?.reviewer_notes ?? session.reviewerNotes;

    if (!VALID_HUMAN_DISPOSITIONS.has(humanDisposition)) {
      return res.status(400).json({
        error: `Invalid humanDisposition "${humanDisposition}".`,
      });
    }

    const updated = updateSession(session.id, {
      humanDisposition,
      reviewerNotes: String(reviewerNotes || ''),
    });

    createEvent({
      sessionId: session.id,
      source: 'proctor',
      eventType: 'disposition_updated',
      severity: 'info',
      confidence: 1.0,
      description: `Academic integrity disposition set to "${humanDisposition}".`,
      metadata: { humanDisposition, hasNotes: Boolean(reviewerNotes) },
    });

    wsHub?.broadcastToProctors(session.id, {
      type: 'session_updated',
      sessionId: session.id,
      payload: { session: updated },
      timestamp: new Date().toISOString(),
    });

    return res.json({ session: updated });
  });

  /**
   * POST /api/sessions/:id/legal-hold
   * Toggles the FERPA/GDPR Legal Hold lock on an examination session to prevent
   * automated retention purges during appeals, investigations, or formal disputes,
   * recording a hash-chained `legal_hold_updated` audit ledger event.
   */
  router.post('/sessions/:id/legal-hold', (req, res) => {
    const session = getSessionById(req.params.id);
    if (!session) {
      return res.status(404).json({ error: `Session "${req.params.id}" not found.` });
    }

    const body = req.body && typeof req.body === 'object' ? req.body : {};
    const rawHold = body.legalHold ?? body.legal_hold;
    if (rawHold === undefined || rawHold === null) {
      return res.status(400).json({
        error: 'Boolean legalHold field is required.',
      });
    }

    const legalHold = Boolean(rawHold);
    const actorName = String(
      body.actorName ||
        body.actor_name ||
        body.proctorName ||
        req.get('x-veritas-actor') ||
        'Dr. Arthur Reynolds'
    ).trim();
    const reason = String(
      body.reason ||
        (legalHold
          ? 'Institutional academic integrity legal hold enabled'
          : 'Legal hold released by authorized institutional reviewer')
    ).trim();

    const nowIso = new Date().toISOString();
    const updated = updateSession(session.id, {
      legalHold,
      legalHoldReason: legalHold ? reason : null,
    });

    const event = createEvent({
      sessionId: session.id,
      timestamp: nowIso,
      source: 'proctor',
      eventType: 'legal_hold_updated',
      severity: 'info',
      confidence: 1.0,
      description: legalHold
        ? `FERPA Legal Hold ENABLED by ${actorName}: ${reason}`
        : `FERPA Legal Hold RELEASED by ${actorName}: ${reason}`,
      metadata: {
        legalHold,
        previousLegalHold: Boolean(session.legalHold),
        reason,
        actorName,
      },
    });

    wsHub?.broadcastToProctors(session.id, {
      type: 'session_updated',
      sessionId: session.id,
      payload: {
        session: updated,
        legalHold: updated.legalHold,
        legalHoldReason: updated.legalHoldReason,
        event,
      },
      timestamp: nowIso,
    });

    return res.json({
      session: updated,
      legalHold: updated.legalHold,
      legalHoldReason: updated.legalHoldReason,
      event,
    });
  });

  /**
   * POST /api/sessions/:id/grade-rubric
   * Persists faculty rubric grades for essay/constructed-response MBA items,
   * recalculates combined scorePercent incorporating rubric-graded points,
   * logs a hash-chained faculty_rubric_graded event, and notifies proctors.
   */
  router.post('/sessions/:id/grade-rubric', (req, res) => {
    const session = getSessionById(req.params.id);
    if (!session) {
      return res.status(404).json({ error: `Session "${req.params.id}" not found.` });
    }

    const exam = getExamById(session.examId);
    if (!exam) {
      return res.status(404).json({ error: 'Associated exam not found.' });
    }

    const body = req.body || {};
    const questionId = String(body.questionId || body.question_id || '').trim();
    if (!questionId) {
      return res.status(400).json({ error: 'questionId is required for rubric grading.' });
    }

    const question = (exam.questions || []).find((q) => q.id === questionId);
    if (!question) {
      return res
        .status(404)
        .json({ error: `Question "${questionId}" not found on exam "${exam.id}".` });
    }

    const rawRubricScores =
      body.rubricScores && typeof body.rubricScores === 'object'
        ? body.rubricScores
        : body.rubric_scores && typeof body.rubric_scores === 'object'
        ? body.rubric_scores
        : {};
    const rubricScores = {};
    let rubricSum = 0;
    let hasRubricEntries = false;
    for (const [critId, val] of Object.entries(rawRubricScores)) {
      const n = Number(val);
      if (Number.isFinite(n) && n >= 0) {
        rubricScores[critId] = Number(n.toFixed(2));
        rubricSum += n;
        hasRubricEntries = true;
      }
    }

    const criteriaMaxSum = Array.isArray(question.rubricCriteria)
      ? question.rubricCriteria.reduce((sum, c) => sum + Number(c?.maxPoints || 0), 0)
      : 0;
    const rawMaxPoints = Number(body.maxPoints ?? body.max_points);
    const maxPoints =
      Number.isFinite(rawMaxPoints) && rawMaxPoints > 0
        ? rawMaxPoints
        : criteriaMaxSum > 0
        ? criteriaMaxSum
        : Number(question.maxPoints) || 20;

    const rawAwarded = body.awardedPoints ?? body.awarded_points;
    let awardedPoints;
    if (rawAwarded !== undefined && rawAwarded !== null && Number.isFinite(Number(rawAwarded))) {
      awardedPoints = Math.max(0, Math.min(maxPoints, Number(rawAwarded)));
    } else if (hasRubricEntries) {
      awardedPoints = Math.max(0, Math.min(maxPoints, rubricSum));
    } else {
      return res.status(400).json({
        error: 'Either awardedPoints or numeric rubricScores is required.',
      });
    }

    const nowIso = new Date().toISOString();
    const graderName = String(
      body.graderName || body.grader_name || 'Dr. Arthur Reynolds'
    ).trim();
    const feedback = String(body.feedback || '').trim();

    const gradeEntry = {
      questionId,
      rubricScores,
      awardedPoints: Number(awardedPoints.toFixed(2)),
      maxPoints: Number(maxPoints.toFixed(2)),
      feedback,
      graderName,
      gradedAt: nowIso,
    };

    const nextRubricGrades = {
      ...(session.onboarding?.rubricGrades || {}),
      ...(session.rubricGrades || {}),
      [questionId]: gradeEntry,
    };

    const grading = gradeExamSession({
      exam,
      answers: session.answers || {},
      questionTimings: session.questionTimings || {},
      rubricGrades: nextRubricGrades,
    });

    const updated = updateSession(session.id, {
      rubricGrades: nextRubricGrades,
      onboarding: {
        ...(session.onboarding || {}),
        rubricGrades: nextRubricGrades,
      },
      scorePercent: grading.scorePercent,
    });

    const event = createEvent({
      sessionId: session.id,
      timestamp: nowIso,
      source: 'proctor',
      eventType: 'faculty_rubric_graded',
      severity: 'info',
      confidence: 1.0,
      description: `Faculty (${graderName}) rubric-graded ${questionId}: ${gradeEntry.awardedPoints}/${gradeEntry.maxPoints} pts (combined exam score: ${grading.scorePercent}%).`,
      metadata: {
        questionId,
        rubricScores,
        awardedPoints: gradeEntry.awardedPoints,
        maxPoints: gradeEntry.maxPoints,
        graderName,
        hasFeedback: Boolean(feedback),
        scorePercent: grading.scorePercent,
      },
    });

    wsHub?.broadcastToProctors(session.id, {
      type: 'session_updated',
      sessionId: session.id,
      payload: {
        session: updated,
        rubricGrades: nextRubricGrades,
        scorePercent: grading.scorePercent,
        event,
      },
      timestamp: nowIso,
    });

    return res.json({
      session: updated,
      rubricGrades: nextRubricGrades,
      scorePercent: grading.scorePercent,
      grading,
      event,
    });
  });

  /**
   * PATCH /api/events/:eventId/disposition
   * Marks an individual telemetry event as dismissed_fp, confirmed, or unreviewed.
   */
  router.patch('/events/:eventId/disposition', (req, res) => {
    const disposition = String(req.body?.disposition || '').toLowerCase();
    if (!VALID_EVENT_DISPOSITIONS.has(disposition)) {
      return res.status(400).json({
        error: `Invalid event disposition "${disposition}". Expected dismissed_fp, confirmed, or unreviewed.`,
      });
    }

    const existing = getEventById(req.params.eventId);
    if (!existing) {
      return res.status(404).json({ error: `Event "${req.params.eventId}" not found.` });
    }

    const updatedEvent = updateEventDisposition(existing.id, disposition);
    const session = getSessionById(existing.sessionId);

    wsHub?.broadcastToProctors(existing.sessionId, {
      type: 'event_updated',
      sessionId: existing.sessionId,
      payload: { event: updatedEvent },
      timestamp: new Date().toISOString(),
    });

    return res.json({ event: updatedEvent, session });
  });

  /**
   * GET /api/sessions/:id/verify-chain
   * Cryptographically replays and verifies every SHA-256 hash link and HMAC-SHA256
   * signature across the session's immutable audit event ledger.
   */
  router.get('/sessions/:id/verify-chain', (req, res) => {
    const session = getSessionById(req.params.id);
    if (!session) {
      return res.status(404).json({ error: `Session "${req.params.id}" not found.` });
    }
    return res.json(verifySessionAuditChain(session.id));
  });

  /**
   * GET /api/sessions/:id/behavioral-report
   * Runs the v4.0 Deterministic Behavioral Analytics & Cohort-Relative Z-Score engine
   * across eye-focus heatmaps, main-window active duty cycle, cursor leave-screen edge bias,
   * per-question micro-timelines, and Extension/Desktop Sentinel OS attestation.
   */
  router.get('/sessions/:id/behavioral-report', (req, res) => {
    const session = getSessionById(req.params.id);
    if (!session) {
      return res.status(404).json({ error: `Session "${req.params.id}" not found.` });
    }

    const exam = getExamById(session.examId);
    const user = getUserById(session.userId);
    const cohortSessions = listSessions({ examId: session.examId });
    const behavioralAnalysis = analyzeBehavioralTelemetry({
      session,
      exam,
      user,
      cohortSessions,
    });

    return res.json({
      sessionId: session.id,
      examId: session.examId,
      userId: session.userId,
      student: user
        ? {
            id: user.id,
            name: user.name,
            email: user.email,
            studentIdCode: user.studentIdCode,
            accommodations: user.accommodations,
          }
        : null,
      exam: exam
        ? {
            id: exam.id,
            code: exam.code,
            title: exam.title,
            course: exam.course,
          }
        : null,
      generatedAt: new Date().toISOString(),
      ...behavioralAnalysis,
    });
  });

  /**
   * GET /api/sessions/:id/report
   * Exports a complete, tamper-evident Accreditation Audit Dossier JSON
   * for AACSB / Southern College Academic Integrity review.
   */
  router.get('/sessions/:id/report', async (req, res, next) => {
    try {
      const session = getSessionById(req.params.id);
      if (!session) {
        return res.status(404).json({ error: `Session "${req.params.id}" not found.` });
      }

      const exam = getExamById(session.examId);
      const user = getUserById(session.userId);
      const events = listSessionEvents(session.id);
      const chatMessages = listChatMessages(session.id);
      const auditChainVerification = verifySessionAuditChain(session.id);
      const serverClock = computeServerClock(session, exam, user);
      const cohortSessions = listSessions({ examId: session.examId });
      const behavioralAnalysis = analyzeBehavioralTelemetry({
        session,
        exam,
        user,
        cohortSessions,
      });

      const adjudication =
        session.llmAdjudication ||
        (await adjudicateSession({
          session,
          exam,
          user,
          events,
          behavioralAnalysis,
          cohortSessions,
        }));

      const mergedRubricGrades = {
        ...(session.onboarding?.rubricGrades || {}),
        ...(session.rubricGrades || {}),
      };
      const reportGrading = gradeExamSession({
        exam,
        answers: session.answers || {},
        questionTimings: session.questionTimings || {},
        rubricGrades: mergedRubricGrades,
      });
      const questionBreakdown = reportGrading.questionBreakdown;

      const generatedAt = new Date().toISOString();
      const canonicalBody = {
        reportVersion: '1.0.0',
        generatedAt,
        institution: {
          name: INSTITUTION.name,
          school: INSTITUTION.school,
          platform: INSTITUTION.platformName,
          platformVersion: INSTITUTION.version,
        },
        session: {
          id: session.id,
          pairingCode: session.pairingCode,
          status: session.status,
          startedAt: session.startedAt,
          submittedAt: session.submittedAt,
          createdAt: session.createdAt,
          trustScore: session.trustScore,
          riskLevel: session.riskLevel,
          riskBreakdown: session.riskBreakdown,
          scorePercent: session.scorePercent,
          breakCount: session.breakCount || 0,
          accumulatedPauseMs: session.accumulatedPauseMs || 0,
          legalHold: Boolean(session.legalHold),
          legalHoldReason: session.legalHoldReason || null,
          serverClock,
        },
        student: user
          ? {
              id: user.id,
              name: user.name,
              email: user.email,
              studentIdCode: user.studentIdCode,
              program: user.program,
              accommodations: user.accommodations,
            }
          : null,
        exam: exam
          ? {
              id: exam.id,
              code: exam.code,
              title: exam.title,
              course: exam.course,
              instructor: exam.instructor,
              strictnessProfile: exam.strictnessProfile,
              durationMinutes: exam.durationMinutes,
              sebBrowserKey: exam.sebBrowserKey,
              questionCount: exam.questionCount,
              questionBreakdown,
            }
          : null,
        onboardingVerification: {
          ...session.onboarding,
          hasIdPhotoCapture: Boolean(session.idPhotoData),
          hasRoomScanCapture: Boolean(session.roomScanData),
          deviceDiagnostics: session.deviceDiagnostics,
        },
        companionAudit: {
          companionConnected: session.companionConnected,
          companionStatus: session.companionStatus,
        },
        auditChainVerification,
        multimodalTimeline: {
          totalEvents: events.length,
          confirmedIncidents: events.filter((e) => e.disposition === 'confirmed').length,
          dismissedFalsePositives: events.filter((e) => e.disposition === 'dismissed_fp').length,
          events,
        },
        ferpaMediaAccessLogs: listMediaAccessLogs(session.id),
        chatTranscript: chatMessages,
        behavioralAnalysis,
        tier3Adjudication: adjudication,
        humanReview: {
          humanDisposition: session.humanDisposition,
          reviewerNotes: session.reviewerNotes,
          rubricGrades: mergedRubricGrades,
          studentAppeal: session.studentAppeal || null,
          legalHold: Boolean(session.legalHold),
          legalHoldReason: session.legalHoldReason || null,
        },
        complianceAttestation: {
          privacyArchitecture: 'Edge-first ONNX/WASM analysis; zero continuous raw video storage.',
          dueProcessStandard:
            'All AI-flagged anomalies require human Southern College faculty/proctor verification prior to any academic penalty.',
          standards: [
            'FERPA',
            'EU AI Act Art. 5 (Emotion Inference Disabled)',
            'AACSB Assessment Assurance of Learning',
            'LTI 1.3 Ready',
          ],
        },
      };

      const integrityHash = sha256Hex(canonicalBody);

      return res.json({
        ...canonicalBody,
        integrityHash,
      });
    } catch (err) {
      return next(err);
    }
  });

  /**
   * POST /api/forensics/decode
   * Decodes invisible zero-width Unicode watermarks from copied exam text and
   * correlates them against SQLite session, student, and exam records.
   */
  router.post('/forensics/decode', (req, res) => {
    const text = String(req.body?.text || '');
    if (!text) {
      return res.status(400).json({ error: 'Text input is required for watermark decoding.' });
    }

    const decoded = decodeWatermark(text);
    if (!decoded.found) {
      return res.json({
        found: false,
        sessionId: null,
        studentCode: null,
        examCode: null,
        questionId: null,
        payload: null,
        rawBits: decoded.rawBits || null,
        error: decoded.error || 'No VeritasProctor invisible watermark detected in text.',
      });
    }

    const matchedSession = decoded.sessionId
      ? getSessionByPrefix(decoded.sessionId, { studentCode: decoded.studentCode })
      : null;
    const matchedStudent =
      (decoded.studentCode ? getUserByStudentCode(decoded.studentCode) : null) ||
      (matchedSession ? getUserById(matchedSession.userId) : null);
    const matchedExam =
      (decoded.examCode ? getExamByCode(decoded.examCode) : null) ||
      (matchedSession ? getExamById(matchedSession.examId) : null);

    return res.json({
      found: true,
      sessionId: matchedSession?.id || decoded.sessionId,
      sessionPrefix: decoded.sessionId,
      studentCode: decoded.studentCode,
      examCode: decoded.examCode || matchedExam?.code || null,
      questionId: decoded.questionId,
      payload: decoded.payload,
      rawBits: decoded.rawBits,
      visibleTextPreview: decoded.visibleTextPreview,
      matchedSession: matchedSession
        ? {
            id: matchedSession.id,
            status: matchedSession.status,
            pairingCode: matchedSession.pairingCode,
            trustScore: matchedSession.trustScore,
            riskLevel: matchedSession.riskLevel,
            createdAt: matchedSession.createdAt,
          }
        : null,
      matchedStudent: matchedStudent
        ? {
            id: matchedStudent.id,
            name: matchedStudent.name,
            email: matchedStudent.email,
            studentIdCode: matchedStudent.studentIdCode,
          }
        : null,
      matchedExam: matchedExam
        ? {
            id: matchedExam.id,
            code: matchedExam.code,
            title: matchedExam.title,
            course: matchedExam.course,
          }
        : null,
    });
  });

  /**
   * POST /api/forensics/decode-visual
   * Validates a Base32-Crockford + CRC-8 visual micro-dot watermark token (`VP-XXXX-XXXX-XX`)
   * recovered from a leaked screen photo/screenshot and correlates it against SQLite
   * session, student, and exam records.
   */
  router.post('/forensics/decode-visual', (req, res) => {
    const rawCode = String(
      req.body?.code ?? req.body?.token ?? req.body?.visualCode ?? ''
    ).trim();

    if (!rawCode) {
      return res
        .status(400)
        .json({ error: 'Visual watermark code (VP-XXXX-XXXX-XX) is required.' });
    }

    const decoded = decodeVisualWatermarkToken(rawCode);
    if (!decoded.valid) {
      return res.json({
        valid: false,
        crcValid: false,
        found: false,
        code: decoded.code,
        fingerprintHex: decoded.fingerprintHex,
        crc8: decoded.crc8,
        expectedCrc8: decoded.expectedCrc8 || null,
        sessionId: null,
        studentCode: null,
        examCode: null,
        matchedSession: null,
        matchedStudent: null,
        matchedExam: null,
        error: decoded.error || 'Visual watermark CRC-8 validation failed.',
      });
    }

    // Correlate verified CRC-8 forensic fingerprint against SQLite sessions
    const allSessions = listSessions();
    const userCache = new Map();
    const examCache = new Map();

    let matchedSession = null;
    let matchedStudent = null;
    let matchedExam = null;
    let matchedVisualToken = null;

    for (const s of allSessions) {
      let u = userCache.get(s.userId);
      if (u === undefined) {
        u = getUserById(s.userId);
        userCache.set(s.userId, u);
      }
      let e = examCache.get(s.examId);
      if (e === undefined) {
        e = getExamById(s.examId);
        examCache.set(s.examId, e);
      }

      const candidateInputs = [
        { sessionId: s.id, studentCode: u?.studentIdCode || u?.id || 'ANON', examCode: e?.code || '' },
        { sessionId: s.id, studentCode: u?.studentIdCode || 'STUDENT', examCode: e?.code || '' },
        { sessionId: s.id, studentCode: u?.id || 'ANON', examCode: e?.code || '' },
        { sessionId: s.id, studentCode: 'ANON', examCode: e?.code || '' },
        { sessionId: s.id, studentCode: u?.studentIdCode || u?.id || 'ANON', examCode: '' },
      ];

      for (const candidate of candidateInputs) {
        const generated = generateVisualWatermarkToken(candidate);
        if (generated.code === decoded.code) {
          matchedSession = s;
          matchedStudent = u;
          matchedExam = e;
          matchedVisualToken = generated;
          break;
        }
      }
      if (matchedSession) break;
    }

    if (!matchedSession) {
      return res.json({
        valid: true,
        crcValid: true,
        found: false,
        code: decoded.code,
        version: decoded.version,
        fingerprintHex: decoded.fingerprintHex,
        crc8: decoded.crc8,
        sessionId: null,
        studentCode: null,
        examCode: null,
        matchedSession: null,
        matchedStudent: null,
        matchedExam: null,
        message: 'Visual watermark CRC-8 is valid, but no matching exam session was found in SQLite.',
      });
    }

    return res.json({
      valid: true,
      crcValid: true,
      found: true,
      code: decoded.code,
      version: decoded.version,
      fingerprintHex: decoded.fingerprintHex,
      crc8: decoded.crc8,
      grid: matchedVisualToken.grid,
      normalizedGrid: matchedVisualToken.normalizedGrid,
      gridDimensions: matchedVisualToken.gridDimensions,
      sessionId: matchedSession.id,
      studentCode: matchedStudent?.studentIdCode || null,
      examCode: matchedExam?.code || null,
      matchedSession: {
        id: matchedSession.id,
        status: matchedSession.status,
        pairingCode: matchedSession.pairingCode,
        trustScore: matchedSession.trustScore,
        riskLevel: matchedSession.riskLevel,
        createdAt: matchedSession.createdAt,
      },
      matchedStudent: matchedStudent
        ? {
            id: matchedStudent.id,
            name: matchedStudent.name,
            email: matchedStudent.email,
            studentIdCode: matchedStudent.studentIdCode,
          }
        : null,
      matchedExam: matchedExam
        ? {
            id: matchedExam.id,
            code: matchedExam.code,
            title: matchedExam.title,
            course: matchedExam.course,
          }
        : null,
    });
  });

  return router;
}
