import { Router } from 'express';
import QRCode from 'qrcode';
import {
  getExamById,
  getExamByCode,
  getUserById,
  listSessions,
  getSessionById,
  getSessionByPairingCode,
  createSession,
  updateSession,
  listSessionEvents,
  createEvent,
  listChatMessages,
  getEventCountsBySession,
  verifySessionAuditChain,
  computeServerClock,
  resolveSessionAccommodations,
  evaluateSpreadsheetGrid,
  gradeExamSession,
} from '../db.js';
import { computeRiskLevel } from '../../shared/constants.js';
import {
  watermarkExamQuestions,
  generateVisualWatermarkToken,
} from '../services/watermark.js';
import {
  shuffleQuestionsForSession,
  resolveCanonicalOption,
} from '../services/shuffler.js';
import {
  generateId,
  generateLeaseToken,
  sha256Hex,
  timingSafeEqualStr,
} from '../services/crypto.js';
import { adjudicateSession } from '../services/llmAdjudicator.js';
import { analyzeBehavioralTelemetry } from '../services/behavioralAnalytics.js';

export const RECOVERY_BUNDLE_FORMAT = 'veritas-recovery-v1';
export const RECOVERY_PBKDF2_ITERATIONS = 100_000;

const FORBIDDEN_KEYS = new Set(['__proto__', 'constructor', 'prototype']);

function inferMbaCompetencyDomain(topic = '', course = '') {
  const text = String(topic || '').toLowerCase();
  if (/(dcf|spreadsheet|mini-model|financial model)/i.test(text)) {
    return 'Financial Modeling';
  }
  if (/(option|put-call|derivative|black-scholes|hedg)/i.test(text)) {
    return 'Options & Derivatives';
  }
  if (/(wacc|capm|beta|modigliani|tax shield|capital structure|valuation|free cash flow|fcff|accretion|dilution)/i.test(text)) {
    return 'Valuation & WACC';
  }
  if (/(npv|irr|capital rationing|capital budgeting|capital allocation|dividend|payback)/i.test(text)) {
    return 'Capital Budgeting';
  }
  if (/(porter|vrio|blue ocean|vertical integration|platform|bcg|synergy|disruptive|moat|strategy|competitive)/i.test(text)) {
    return 'Competitive Strategy';
  }
  if (/(cournot|bertrand|elasticity|lerner|nash|adverse selection|moral hazard|principal-agent|tariff|price discrimination|marginal revenue)/i.test(text)) {
    return 'Managerial Economics';
  }
  if (/(governance|esg|fiduciary|caremark|ethics|board memo)/i.test(text)) {
    return 'Executive Governance';
  }
  return course ? String(course) : 'MBA Core Competency';
}

function buildStudyRecommendation(entry) {
  const topic = entry.topic;
  const domain = entry.domain;
  const studentPct = entry.studentScorePercent;
  const cohortPct = entry.cohortMeanPercent;
  const delta = entry.deltaVsCohort;

  let guidance;
  if (/wacc|beta|modigliani|valuation|accretion/i.test(topic)) {
    guidance =
      `Review ${topic}: practice Hamada unlevering/relevering formulas, after-tax debt weighting, and tax-shield valuation mechanics with worked Southern College MBA cases.`;
  } else if (/npv|irr|rationing|dividend|capital/i.test(topic)) {
    guidance =
      `Review ${topic}: drill crossover-rate comparisons, incremental IRR analysis, profitability index rankings under capital constraints, and cash-flow timing sensitivity.`;
  } else if (/option|put-call|derivative/i.test(topic)) {
    guidance =
      `Review ${topic}: reconstruct put-call parity replication portfolios (C + PV(K) = P + S) and work through arbitrage-free pricing problem sets.`;
  } else if (/fcf|dcf|model|spreadsheet/i.test(topic)) {
    guidance =
      `Review ${topic}: verify EBITDA-to-Unlevered-FCF bridge formulas, working-capital signs, and dynamic cell-reference audits in multi-year DCF models.`;
  } else if (/porter|vrio|blue ocean|vertical|platform|bcg|synergy|disruptive|moat/i.test(topic)) {
    guidance =
      `Review ${topic}: map industry structure and firm-level resource asymmetry using structured MBA case frameworks and competitive-response drills.`;
  } else if (/cournot|bertrand|elasticity|lerner|nash|adverse|moral hazard|tariff|discrimination|marginal/i.test(topic)) {
    guidance =
      `Review ${topic}: derive best-response curves, markup/elasticity identities, and incentive-compatibility constraints step by step.`;
  } else {
    guidance =
      `Prioritize targeted concept review and timed practice problems in ${topic} (${domain}) to raise mastery above the 80% MBA benchmark.`;
  }

  const comparisonNote =
    cohortPct !== null && delta !== null
      ? ` You scored ${studentPct}% vs. the Southern College cohort mean of ${cohortPct}% (${delta >= 0 ? '+' : ''}${delta} pts).`
      : ` You scored ${studentPct}% on this competency.`;

  return {
    topic,
    domain,
    priority: entry.classification === 'opportunity' ? 'high' : 'medium',
    classification: entry.classification,
    studentScorePercent: studentPct,
    cohortMeanPercent: cohortPct,
    deltaVsCohort: delta,
    recommendation: `${guidance}${comparisonNote}`,
  };
}

function decodeStrictBase64(b64, fieldName) {
  if (typeof b64 !== 'string' || !b64.trim()) {
    const err = new Error(`${fieldName} must be a non-empty base64 string.`);
    err.status = 400;
    err.code = 'INVALID_RECOVERY_BUNDLE';
    throw err;
  }
  const cleaned = b64.replace(/\s+/g, '');
  if (!/^[A-Za-z0-9+/]*={0,2}$/.test(cleaned) || cleaned.length % 4 === 1) {
    const err = new Error(`Malformed base64 encoding in ${fieldName}.`);
    err.status = 400;
    err.code = 'INVALID_RECOVERY_BUNDLE';
    throw err;
  }
  const buf = Buffer.from(cleaned, 'base64');
  if (buf.length === 0) {
    const err = new Error(`${fieldName} decoded to an empty buffer.`);
    err.status = 400;
    err.code = 'INVALID_RECOVERY_BUNDLE';
    throw err;
  }
  return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
}

function buildRecoveryPassphraseCandidates(sessionId, studentIdCode) {
  const sid = String(sessionId || '').trim();
  const sc = String(studentIdCode || '').trim();
  return [
    `${RECOVERY_BUNDLE_FORMAT}::${sid}::${sc}`,
    `${RECOVERY_BUNDLE_FORMAT}:${sid}:${sc}`,
    `${sid}:${sc}`,
    `${sid}::${sc}`,
  ];
}

async function deriveRecoveryAesKey(passphrase, saltBytes, iterations, usages) {
  const subtle = globalThis.crypto.subtle;
  const keyMaterial = await subtle.importKey(
    'raw',
    new TextEncoder().encode(passphrase),
    { name: 'PBKDF2' },
    false,
    ['deriveKey']
  );
  return subtle.deriveKey(
    {
      name: 'PBKDF2',
      salt: saltBytes,
      iterations,
      hash: 'SHA-256',
    },
    keyMaterial,
    { name: 'AES-GCM', length: 256 },
    false,
    usages
  );
}

/**
 * Encrypts an offline exam recovery payload using WebCrypto PBKDF2-SHA256 + AES-256-GCM
 * (`format: 'veritas-recovery-v1'`). Used by offline recovery clients and integration verification.
 */
export async function encryptRecoveryBundle({
  sessionId,
  studentIdCode,
  payload,
  iterations = RECOVERY_PBKDF2_ITERATIONS,
}) {
  const subtle = globalThis.crypto.subtle;
  const plaintext = typeof payload === 'string' ? payload : JSON.stringify(payload);
  const plaintextBytes = new TextEncoder().encode(plaintext);
  const payloadSha256 = sha256Hex(plaintext);

  const salt = new Uint8Array(16);
  const iv = new Uint8Array(12);
  globalThis.crypto.getRandomValues(salt);
  globalThis.crypto.getRandomValues(iv);

  const passphrase = buildRecoveryPassphraseCandidates(sessionId, studentIdCode)[0];
  const aesKey = await deriveRecoveryAesKey(passphrase, salt, iterations, ['encrypt']);
  const ciphertextBuffer = await subtle.encrypt(
    { name: 'AES-GCM', iv },
    aesKey,
    plaintextBytes
  );

  return {
    format: RECOVERY_BUNDLE_FORMAT,
    kdf: 'PBKDF2-SHA256',
    iterations,
    cipher: 'AES-256-GCM',
    saltBase64: Buffer.from(salt).toString('base64'),
    ivBase64: Buffer.from(iv).toString('base64'),
    ciphertextBase64: Buffer.from(ciphertextBuffer).toString('base64'),
    payloadSha256,
    exportedAt: new Date().toISOString(),
  };
}

/**
 * Decrypts and cryptographically verifies an AES-256-GCM `.veritas.json` recovery bundle
 * using authoritative server-side `(sessionId, studentIdCode)` PBKDF2-SHA256 key derivation.
 */
export async function decryptRecoveryBundle({ bundle, sessionId, studentIdCode }) {
  if (!bundle || typeof bundle !== 'object' || Array.isArray(bundle)) {
    const err = new Error('Recovery bundle must be a valid JSON object.');
    err.status = 400;
    err.code = 'INVALID_RECOVERY_BUNDLE';
    throw err;
  }

  if (bundle.format !== RECOVERY_BUNDLE_FORMAT) {
    const err = new Error(
      `Unsupported recovery bundle format "${bundle.format || 'missing'}". Expected "${RECOVERY_BUNDLE_FORMAT}".`
    );
    err.status = 400;
    err.code = 'UNSUPPORTED_BUNDLE_FORMAT';
    throw err;
  }

  const providedSha = String(bundle.payloadSha256 || '').trim().toLowerCase();
  if (!/^[a-f0-9]{64}$/.test(providedSha)) {
    const err = new Error('Recovery bundle payloadSha256 must be a valid 64-character hex SHA-256 digest.');
    err.status = 400;
    err.code = 'INVALID_RECOVERY_BUNDLE';
    throw err;
  }

  const saltBytes = decodeStrictBase64(bundle.saltBase64, 'saltBase64');
  const ivBytes = decodeStrictBase64(bundle.ivBase64, 'ivBase64');
  const ciphertextBytes = decodeStrictBase64(bundle.ciphertextBase64, 'ciphertextBase64');

  if (saltBytes.length < 8 || saltBytes.length > 128) {
    const err = new Error('Invalid recovery bundle salt length.');
    err.status = 400;
    err.code = 'INVALID_RECOVERY_BUNDLE';
    throw err;
  }
  if (ivBytes.length < 8 || ivBytes.length > 64) {
    const err = new Error('Invalid recovery bundle AES-GCM IV length.');
    err.status = 400;
    err.code = 'INVALID_RECOVERY_BUNDLE';
    throw err;
  }
  if (ciphertextBytes.length < 16) {
    const err = new Error('Recovery bundle ciphertext is truncated or missing AES-GCM auth tag.');
    err.status = 400;
    err.code = 'INVALID_RECOVERY_BUNDLE';
    throw err;
  }

  const rawIterations =
    bundle.iterations ??
    bundle.kdfIterations ??
    (bundle.kdf && typeof bundle.kdf === 'object' ? bundle.kdf.iterations : undefined) ??
    RECOVERY_PBKDF2_ITERATIONS;
  const iterations = Number(rawIterations);
  if (!Number.isInteger(iterations) || iterations < 1000 || iterations > 300_000) {
    const err = new Error('Recovery bundle PBKDF2 iteration count is out of permitted range (1,000–300,000).');
    err.status = 400;
    err.code = 'INVALID_RECOVERY_BUNDLE';
    throw err;
  }

  const subtle = globalThis.crypto.subtle;
  const candidates = buildRecoveryPassphraseCandidates(sessionId, studentIdCode);
  let decryptedBuffer = null;

  for (const passphrase of candidates) {
    try {
      const aesKey = await deriveRecoveryAesKey(passphrase, saltBytes, iterations, ['decrypt']);
      decryptedBuffer = await subtle.decrypt(
        { name: 'AES-GCM', iv: ivBytes },
        aesKey,
        ciphertextBytes
      );
      break;
    } catch {
      // Wrong key or tampered ciphertext; try next canonical encoding if any
    }
  }

  if (!decryptedBuffer) {
    const err = new Error(
      'Unable to decrypt recovery bundle: ciphertext is tampered or does not belong to this student and session.'
    );
    err.status = 401;
    err.code = 'RECOVERY_DECRYPTION_FAILED';
    throw err;
  }

  let plaintextUtf8;
  try {
    plaintextUtf8 = new TextDecoder('utf-8', { fatal: true }).decode(decryptedBuffer);
  } catch {
    const err = new Error('Decrypted recovery payload is not valid UTF-8.');
    err.status = 400;
    err.code = 'RECOVERY_INVALID_PAYLOAD';
    throw err;
  }

  const actualSha256 = sha256Hex(plaintextUtf8);
  if (!timingSafeEqualStr(actualSha256, providedSha)) {
    const err = new Error('Decrypted recovery payload failed SHA-256 integrity verification.');
    err.status = 400;
    err.code = 'RECOVERY_INTEGRITY_MISMATCH';
    throw err;
  }

  let payload;
  try {
    payload = JSON.parse(plaintextUtf8);
  } catch {
    const err = new Error('Decrypted recovery payload is not valid JSON.');
    err.status = 400;
    err.code = 'RECOVERY_INVALID_PAYLOAD';
    throw err;
  }

  if (!payload || typeof payload !== 'object' || Array.isArray(payload)) {
    const err = new Error('Decrypted recovery payload must be a JSON object.');
    err.status = 400;
    err.code = 'RECOVERY_INVALID_PAYLOAD';
    throw err;
  }

  return { payload, plaintextUtf8, payloadSha256: actualSha256 };
}

function isStoredAnswerMissing(existingVal) {
  if (existingVal === undefined || existingVal === null || existingVal === '') {
    return true;
  }
  if (typeof existingVal === 'object') {
    if (existingVal.type === 'essay') {
      return !String(existingVal.text || '').trim();
    }
    if (existingVal.type === 'spreadsheet') {
      const cells = existingVal.cells || existingVal.spreadsheetCells || {};
      return Object.keys(cells).length === 0;
    }
  }
  return false;
}

const SEVERITY_TRUST_DECAY = {
  info: 0,
  low: 1,
  medium: 4,
  high: 10,
  critical: 16,
};

function resolveOrigin(req) {
  const explicit = req.body?.origin || req.query?.origin || req.get('origin');
  if (explicit && /^https?:\/\//i.test(String(explicit))) {
    return String(explicit).replace(/\/+$/, '');
  }
  const forwardedHost = req.get('x-forwarded-host') || req.get('host') || 'localhost:3001';
  const proto = req.get('x-forwarded-proto') || req.protocol || 'http';
  return `${proto}://${forwardedHost}`;
}

export async function generateCompanionQr(req, pairingCode) {
  const origin = resolveOrigin(req);
  const companionUrl = `${origin}/companion/${encodeURIComponent(pairingCode)}`;
  const qrDataUrl = await QRCode.toDataURL(companionUrl, {
    width: 256,
    margin: 2,
    color: {
      dark: '#0f172a',
      light: '#ffffff',
    },
  });
  return { companionUrl, qrDataUrl };
}

const LEASE_ACTIVE_STATUSES = new Set(['in_progress', 'paused', 'on_break']);

function sanitizeQuestionForStudent(question) {
  if (!question || typeof question !== 'object') return question;
  const { correctIndex, explanation, ...rest } = question;
  if (rest.spreadsheetSpec && typeof rest.spreadsheetSpec === 'object') {
    const { expectedTargets, ...safeSpec } = rest.spreadsheetSpec;
    rest.spreadsheetSpec = safeSpec;
  }
  return rest;
}

function sanitizeExamForStudent(exam) {
  if (!exam) return null;
  return {
    ...exam,
    questions: (exam.questions || []).map(sanitizeQuestionForStudent),
  };
}

function prepareStudentExam(exam, session, user, { applyQuestionOrder = true } = {}) {
  if (!exam) return null;
  const watermarked = watermarkExamQuestions(exam.questions, {
    sessionId: session.id,
    studentCode: user?.studentIdCode || user?.id || 'STUDENT',
    examCode: exam.code,
  });

  const effectiveSeed =
    session.shuffleSeed || sha256Hex(`SHUFFLE_SEED:${session.id}`).slice(0, 32);
  const shuffled = shuffleQuestionsForSession(watermarked, effectiveSeed, session.id);

  const safeShuffledQuestions = shuffled.questions.map(sanitizeQuestionForStudent);
  const safeByQuestionId = Object.fromEntries(
    safeShuffledQuestions.map((q) => [q.id, q])
  );

  const orderedQuestions = applyQuestionOrder
    ? safeShuffledQuestions
    : watermarked.map((q) => safeByQuestionId[q.id]);

  return {
    ...exam,
    watermarked: true,
    shuffled: true,
    shuffleSeed: shuffled.shuffleSeed,
    questionOrder: shuffled.questionOrder,
    ...(applyQuestionOrder ? {} : { shuffledQuestions: safeShuffledQuestions }),
    questions: orderedQuestions,
  };
}

function summarizeAuditChain(fullChain) {
  return {
    valid: fullChain.valid,
    totalEvents: fullChain.totalEvents,
    verifiedLinks: fullChain.verifiedLinks,
    brokenCount: fullChain.brokenLinks.length,
    genesisHash: fullChain.genesisHash,
    headHash: fullChain.headHash,
    checkedAt: fullChain.checkedAt,
  };
}

export function createSessionsRouter(wsHub) {
  const router = Router();

  /**
   * POST /api/sessions
   * Creates a new proctored exam session with a unique 6-char pairing code and QR code.
   */
  router.post('/', async (req, res, next) => {
    try {
      const examId = req.body?.examId || req.body?.exam_id;
      const userId = req.body?.userId || req.body?.user_id;

      if (!examId || !userId) {
        return res.status(400).json({ error: 'Both examId and userId are required.' });
      }

      const exam = getExamById(examId) || getExamByCode(examId);
      if (!exam) {
        return res.status(404).json({ error: `Exam "${examId}" not found.` });
      }

      const user = getUserById(userId);
      if (!user) {
        return res.status(404).json({ error: `User "${userId}" not found.` });
      }

      const accommodations = {
        ...(user.accommodations || {}),
        ...(req.body?.accommodations || {}),
      };

      const explicitShuffleSeed =
        req.body?.shuffleSeed || req.body?.shuffle_seed || null;

      const session = createSession({
        examId: exam.id,
        userId: user.id,
        status: 'onboarding',
        ...(explicitShuffleSeed ? { shuffleSeed: String(explicitShuffleSeed) } : {}),
        onboarding: {
          step: 1,
          idVerified: false,
          roomScanVerified: false,
          companionVerified: !exam.requireCompanion,
          honorPledgeAccepted: false,
          accommodations,
          ...(explicitShuffleSeed ? { shuffleSeedExplicit: true } : {}),
        },
      });

      const { companionUrl, qrDataUrl } = await generateCompanionQr(
        req,
        session.pairingCode
      );
      const serverClock = computeServerClock(session, exam, user);

      wsHub?.broadcastToProctors(session.id, {
        type: 'session_created',
        sessionId: session.id,
        payload: {
          session,
          user: { id: user.id, name: user.name, email: user.email, studentIdCode: user.studentIdCode },
          exam: { id: exam.id, code: exam.code, title: exam.title, course: exam.course },
        },
        timestamp: new Date().toISOString(),
      });

      return res.status(201).json({
        id: session.id,
        pairingCode: session.pairingCode,
        companionUrl,
        qrDataUrl,
        session,
        serverClock,
        exam: sanitizeExamForStudent(exam),
      });
    } catch (err) {
      return next(err);
    }
  });

  /**
   * GET /api/sessions
   * Lists all exam sessions with filter support (?status=, ?examId=, ?userId=, ?riskLevel=).
   */
  router.get('/', (req, res) => {
    const sessions = listSessions({
      status: req.query.status ? String(req.query.status) : undefined,
      examId: req.query.examId ? String(req.query.examId) : undefined,
      userId: req.query.userId ? String(req.query.userId) : undefined,
      riskLevel: req.query.riskLevel ? String(req.query.riskLevel) : undefined,
    });

    const eventCounts = getEventCountsBySession();
    const enriched = sessions.map((s) => {
      const user = getUserById(s.userId);
      const exam = getExamById(s.examId);
      const counts = eventCounts.get(s.id) || {
        totalEvents: 0,
        highSeverityCount: 0,
        dismissedFpCount: 0,
      };
      return {
        ...s,
        user: user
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
              durationMinutes: exam.durationMinutes,
              strictnessProfile: exam.strictnessProfile,
              requireCompanion: exam.requireCompanion,
              requireScreenShare: exam.requireScreenShare,
              questionCount: exam.questionCount,
            }
          : null,
        eventCount: counts.totalEvents,
        highSeverityCount: counts.highSeverityCount,
        dismissedFpCount: counts.dismissedFpCount,
        presence: wsHub ? wsHub.getPresence(s.id) : null,
      };
    });

    return res.json({ sessions: enriched });
  });

  /**
   * GET /api/sessions/by-code/:pairingCode
   * Looks up an exam session by its 6-char mobile companion pairing code.
   */
  router.get('/by-code/:pairingCode', (req, res) => {
    const session = getSessionByPairingCode(req.params.pairingCode);
    if (!session) {
      return res
        .status(404)
        .json({ error: `No active exam session found for pairing code "${req.params.pairingCode}".` });
    }

    const exam = getExamById(session.examId);
    const user = getUserById(session.userId);

    return res.json({
      session,
      exam: exam
        ? {
            id: exam.id,
            code: exam.code,
            title: exam.title,
            course: exam.course,
            strictnessProfile: exam.strictnessProfile,
            requireCompanion: exam.requireCompanion,
            requireScreenShare: exam.requireScreenShare,
          }
        : null,
      user: user
        ? {
            id: user.id,
            name: user.name,
            email: user.email,
            studentIdCode: user.studentIdCode,
          }
        : null,
      presence: wsHub ? wsHub.getPresence(session.id) : null,
    });
  });

  /**
   * GET /api/sessions/:id
   * Returns complete session state, exam questions (watermarked & stripped of correctIndex if role=student),
   * user profile, multimodal events, chat transcript, and mobile companion QR code.
   */
  router.get('/:id', async (req, res, next) => {
    try {
      const session = getSessionById(req.params.id);
      if (!session) {
        return res.status(404).json({ error: `Session "${req.params.id}" not found.` });
      }

      const exam = getExamById(session.examId);
      const user = getUserById(session.userId);
      const events = listSessionEvents(session.id);
      const chatMessages = listChatMessages(session.id);
      const { companionUrl, qrDataUrl } = await generateCompanionQr(
        req,
        session.pairingCode
      );

      const isStudent = String(req.query.role || '').toLowerCase() === 'student';
      let preparedExam = exam;
      if (exam && isStudent) {
        const explicitShuffleQuery =
          String(req.query.shuffle || '').toLowerCase() === 'true' ||
          req.query.shuffle === '1';
        const useShuffledOrder =
          session.status !== 'onboarding' ||
          explicitShuffleQuery ||
          Boolean(session.onboarding?.shuffleSeedExplicit);
        preparedExam = prepareStudentExam(exam, session, user, {
          applyQuestionOrder: useShuffledOrder,
        });
      }

      const visualWatermark = generateVisualWatermarkToken({
        sessionId: session.id,
        studentCode: user?.studentIdCode || user?.id || 'ANON',
        examCode: exam?.code || '',
      });

      const serverClock = computeServerClock(session, exam, user);
      const auditChain = summarizeAuditChain(verifySessionAuditChain(session.id));

      return res.json({
        session,
        exam: preparedExam,
        user,
        events,
        chatMessages,
        qrDataUrl,
        companionUrl,
        visualWatermark,
        serverClock,
        auditChain,
        presence: wsHub ? wsHub.getPresence(session.id) : null,
      });
    } catch (err) {
      return next(err);
    }
  });

  /**
   * GET /api/sessions/:id/strengths-report
   * ExamSoft-style Student Strengths & Opportunities Competency Report.
   * Groups exam questions by MBA topic/competency, compares student mastery %
   * against the Southern College cohort mean %, classifies strengths (>=80%),
   * proficient (65-79%), and opportunities (<65%), and emits tailored MBA study
   * recommendations with ZERO answer-key leakage.
   */
  router.get('/:id/strengths-report', (req, res) => {
    const session = getSessionById(req.params.id);
    if (!session) {
      return res.status(404).json({ error: `Session "${req.params.id}" not found.` });
    }

    const exam = getExamById(session.examId);
    if (!exam) {
      return res.status(404).json({ error: 'Associated exam not found.' });
    }

    const isStudent = String(req.query.role || '').toLowerCase() === 'student';
    if (isStudent && session.status !== 'submitted' && session.status !== 'terminated') {
      return res.status(403).json({
        code: 'REPORT_AVAILABLE_AFTER_SUBMISSION',
        error:
          'Student Strengths & Opportunities competency report is available only after exam submission.',
      });
    }

    const user = getUserById(session.userId);
    const questions = Array.isArray(exam.questions) ? exam.questions : [];
    const allHaveMaxPoints =
      questions.length > 0 && questions.every((q) => Number(q?.maxPoints) > 0);

    const scoreBreakdownForSession = (sess) => {
      const mergedRubric = {
        ...(sess.onboarding?.rubricGrades || {}),
        ...(sess.rubricGrades || {}),
      };
      return gradeExamSession({
        exam,
        answers: sess.answers || {},
        questionTimings: sess.questionTimings || {},
        rubricGrades: mergedRubric,
      });
    };

    const studentGrading = scoreBreakdownForSession(session);
    const studentByQid = new Map(
      studentGrading.questionBreakdown.map((item) => [item.questionId, item])
    );

    const cohortSessions = listSessions({ examId: exam.id }).filter(
      (s) => s.status === 'submitted' || Object.keys(s.answers || {}).length > 0
    );
    const cohortGradings = cohortSessions.map((cs) => {
      const g = cs.id === session.id ? studentGrading : scoreBreakdownForSession(cs);
      const overallPct =
        cs.scorePercent !== null && cs.scorePercent !== undefined
          ? Number(cs.scorePercent)
          : g.scorePercent;
      return {
        sessionId: cs.id,
        overallPct,
        byQid: new Map(g.questionBreakdown.map((item) => [item.questionId, item])),
      };
    });

    // Preserve deterministic topic ordering based on first appearance in exam
    const topicGroups = new Map();
    for (const q of questions) {
      const topic = String(q.topic || q.competency || 'MBA Core Competency').trim();
      if (!topicGroups.has(topic)) {
        topicGroups.set(topic, []);
      }
      topicGroups.get(topic).push(q);
    }

    const computeTopicScoreFromMap = (topicQuestions, breakdownMap) => {
      let earnedWeight = 0;
      let gradedWeight = 0;
      let gradedQuestionCount = 0;
      let pendingManualCount = 0;
      let dwellSum = 0;
      let dwellCount = 0;

      for (const q of topicQuestions) {
        const weight = allHaveMaxPoints ? Number(q.maxPoints) : 1;
        const b = breakdownMap.get(q.id);
        if (!b) continue;

        if (Number.isFinite(Number(b.dwellMs)) && Number(b.dwellMs) > 0) {
          dwellSum += Number(b.dwellMs);
          dwellCount += 1;
        }

        if (b.pendingManualReview) {
          pendingManualCount += 1;
          continue;
        }

        gradedQuestionCount += 1;
        gradedWeight += weight;

        if (b.type === 'spreadsheet') {
          earnedWeight += Math.max(0, Math.min(1, Number(b.fractionCorrect || 0))) * weight;
        } else if (b.type === 'essay') {
          const maxPts = Number(b.maxPoints || weight);
          const frac = maxPts > 0 ? Number(b.earnedPoints || 0) / maxPts : 0;
          earnedWeight += Math.max(0, Math.min(1, frac)) * weight;
        } else if (b.isCorrect) {
          earnedWeight += weight;
        }
      }

      const scorePercent =
        gradedWeight > 0 ? Number(((earnedWeight / gradedWeight) * 100).toFixed(1)) : null;
      const avgDwellMs = dwellCount > 0 ? Math.round(dwellSum / dwellCount) : null;

      return {
        scorePercent,
        gradedQuestionCount,
        pendingManualCount,
        avgDwellMs,
      };
    };

    const competencyBreakdown = [];
    for (const [topic, topicQuestions] of topicGroups.entries()) {
      const studentTopic = computeTopicScoreFromMap(topicQuestions, studentByQid);

      const cohortTopicScores = [];
      for (const cg of cohortGradings) {
        const resTopic = computeTopicScoreFromMap(topicQuestions, cg.byQid);
        if (resTopic.scorePercent !== null) {
          cohortTopicScores.push(resTopic.scorePercent);
        }
      }

      const cohortMeanPercent =
        cohortTopicScores.length > 0
          ? Number(
              (
                cohortTopicScores.reduce((sum, v) => sum + v, 0) /
                cohortTopicScores.length
              ).toFixed(1)
            )
          : null;

      const studentScorePercent = studentTopic.scorePercent;
      const deltaVsCohort =
        studentScorePercent !== null && cohortMeanPercent !== null
          ? Number((studentScorePercent - cohortMeanPercent).toFixed(1))
          : null;

      let classification = 'pending_review';
      if (studentScorePercent !== null) {
        if (studentScorePercent >= 80) {
          classification = 'strength';
        } else if (studentScorePercent >= 65) {
          classification = 'proficient';
        } else {
          classification = 'opportunity';
        }
      }

      competencyBreakdown.push({
        topic,
        competency: topic,
        domain: inferMbaCompetencyDomain(topic, exam.course),
        questionCount: topicQuestions.length,
        gradedQuestionCount: studentTopic.gradedQuestionCount,
        pendingManualCount: studentTopic.pendingManualCount,
        studentScorePercent,
        cohortMeanPercent,
        deltaVsCohort,
        classification,
        avgDwellMs: studentTopic.avgDwellMs,
        cohortSampleSize: cohortTopicScores.length,
      });
    }

    const strengths = competencyBreakdown
      .filter((c) => c.classification === 'strength')
      .sort(
        (a, b) =>
          (b.studentScorePercent ?? 0) - (a.studentScorePercent ?? 0) ||
          (b.deltaVsCohort ?? 0) - (a.deltaVsCohort ?? 0)
      );

    const proficient = competencyBreakdown
      .filter((c) => c.classification === 'proficient')
      .sort((a, b) => (b.studentScorePercent ?? 0) - (a.studentScorePercent ?? 0));

    const opportunities = competencyBreakdown
      .filter((c) => c.classification === 'opportunity')
      .sort(
        (a, b) =>
          (a.studentScorePercent ?? 0) - (b.studentScorePercent ?? 0) ||
          (a.deltaVsCohort ?? 0) - (b.deltaVsCohort ?? 0)
      );

    const studyRecommendations = [];
    for (const opp of opportunities) {
      studyRecommendations.push(buildStudyRecommendation(opp));
    }
    for (const prof of proficient) {
      if (prof.deltaVsCohort === null || prof.deltaVsCohort < 0 || opportunities.length === 0) {
        studyRecommendations.push(buildStudyRecommendation(prof));
      }
    }
    if (studyRecommendations.length === 0 && strengths.length > 0) {
      studyRecommendations.push({
        topic: strengths[0].topic,
        domain: strengths[0].domain,
        priority: 'low',
        classification: 'strength',
        studentScorePercent: strengths[0].studentScorePercent,
        cohortMeanPercent: strengths[0].cohortMeanPercent,
        deltaVsCohort: strengths[0].deltaVsCohort,
        recommendation:
          `Outstanding mastery across all assessed MBA competencies. Consolidate your edge in ${strengths[0].domain} with advanced multi-period executive case syntheses.`,
      });
    }

    const overallScorePercent =
      session.scorePercent !== null && session.scorePercent !== undefined
        ? Number(session.scorePercent)
        : studentGrading.scorePercent;

    const cohortOverallMeanPercent =
      cohortGradings.length > 0
        ? Number(
            (
              cohortGradings.reduce((sum, cg) => sum + cg.overallPct, 0) /
              cohortGradings.length
            ).toFixed(1)
          )
        : null;

    const overallDeltaVsCohort =
      cohortOverallMeanPercent !== null
        ? Number((overallScorePercent - cohortOverallMeanPercent).toFixed(1))
        : null;

    return res.json({
      sessionId: session.id,
      status: session.status,
      answerKeyRedacted: true,
      generatedAt: new Date().toISOString(),
      exam: {
        id: exam.id,
        code: exam.code,
        title: exam.title,
        course: exam.course,
        instructor: exam.instructor,
        questionCount: questions.length,
      },
      student: user
        ? {
            id: user.id,
            name: user.name,
            studentIdCode: user.studentIdCode,
            program: user.program,
          }
        : null,
      overallScorePercent,
      cohortOverallMeanPercent,
      overallDeltaVsCohort,
      cohortSampleSize: cohortGradings.length,
      pendingManualCount: studentGrading.pendingManualCount,
      strengths,
      proficient,
      opportunities,
      studyRecommendations,
      competencyBreakdown,
    });
  });

  /**
   * POST /api/sessions/:id/recover-bundle
   * Decrypts and validates an AES-256-GCM `.veritas.json` offline recovery bundle
   * (`format: 'veritas-recovery-v1'`) using PBKDF2-SHA256 derived server-side from
   * the authoritative `(session.id, user.studentIdCode)`, merges any missing answers
   * and question timings safely, and records a hash-chained `offline_recovery_bundle_imported`
   * audit event.
   */
  router.post('/:id/recover-bundle', async (req, res, next) => {
    try {
      const session = getSessionById(req.params.id);
      if (!session) {
        return res.status(404).json({ error: `Session "${req.params.id}" not found.` });
      }
      if (session.status === 'terminated') {
        return res.status(409).json({
          error: 'Cannot import an offline recovery bundle into a terminated examination session.',
        });
      }

      const user = getUserById(session.userId);
      if (!user) {
        return res.status(404).json({ error: 'Associated candidate account not found.' });
      }
      const exam = getExamById(session.examId);

      let rawBundle =
        req.body?.bundle !== undefined
          ? req.body.bundle
          : req.body?.bundleJson !== undefined
          ? req.body.bundleJson
          : req.body;

      if (typeof rawBundle === 'string') {
        try {
          rawBundle = JSON.parse(rawBundle);
        } catch {
          return res.status(400).json({
            code: 'INVALID_RECOVERY_BUNDLE',
            error: 'Recovery bundle string is not valid JSON.',
          });
        }
      }

      const authoritativeStudentCode = String(user.studentIdCode || user.id).trim();
      let decrypted;
      try {
        decrypted = await decryptRecoveryBundle({
          bundle: rawBundle,
          sessionId: session.id,
          studentIdCode: authoritativeStudentCode,
        });
      } catch (cryptoErr) {
        const status = cryptoErr.status || 400;
        return res.status(status).json({
          code: cryptoErr.code || 'RECOVERY_DECRYPTION_FAILED',
          error: cryptoErr.message || 'Failed to decrypt or verify recovery bundle.',
        });
      }

      const { payload, payloadSha256 } = decrypted;

      if (rawBundle.sessionId && String(rawBundle.sessionId).trim() !== String(session.id)) {
        return res.status(401).json({
          code: 'RECOVERY_SESSION_MISMATCH',
          error: 'Recovery bundle envelope sessionId does not match this examination session.',
        });
      }

      if (payload.sessionId && String(payload.sessionId).trim() !== String(session.id)) {
        return res.status(401).json({
          code: 'RECOVERY_SESSION_MISMATCH',
          error: 'Decrypted recovery bundle belongs to a different examination session.',
        });
      }

      const envelopeStudentCode = rawBundle.studentCode ?? rawBundle.studentIdCode;
      if (
        envelopeStudentCode &&
        user.studentIdCode &&
        String(envelopeStudentCode).trim().toUpperCase() !==
          String(user.studentIdCode).trim().toUpperCase()
      ) {
        return res.status(401).json({
          code: 'RECOVERY_STUDENT_MISMATCH',
          error: 'Recovery bundle envelope studentCode does not match this candidate.',
        });
      }

      const payloadStudentCode = payload.studentCode ?? payload.studentIdCode;
      if (
        payloadStudentCode &&
        user.studentIdCode &&
        String(payloadStudentCode).trim().toUpperCase() !==
          String(user.studentIdCode).trim().toUpperCase()
      ) {
        return res.status(401).json({
          code: 'RECOVERY_STUDENT_MISMATCH',
          error: 'Decrypted recovery bundle belongs to a different candidate.',
        });
      }

      if (
        rawBundle.examId !== undefined &&
        rawBundle.examId !== null &&
        payload.examId !== undefined &&
        payload.examId !== null &&
        String(rawBundle.examId) !== String(payload.examId)
      ) {
        return res.status(400).json({
          code: 'RECOVERY_INTEGRITY_MISMATCH',
          error: 'Recovery bundle envelope examId does not match decrypted payload.',
        });
      }

      const examQuestionById = new Map(
        (exam?.questions || []).map((q) => [q.id, q])
      );

      // Collect candidate answers & timings from payload.answers, payload.questionTimings, and optional queuedItems
      const incomingAnswers = {};
      const incomingTimings = {};

      if (payload.answers && typeof payload.answers === 'object' && !Array.isArray(payload.answers)) {
        for (const [qId, val] of Object.entries(payload.answers)) {
          if (!FORBIDDEN_KEYS.has(qId) && val !== undefined && val !== null) {
            incomingAnswers[qId] = val;
          }
        }
      }

      const rawTimings = payload.questionTimings || payload.timings;
      if (rawTimings && typeof rawTimings === 'object' && !Array.isArray(rawTimings)) {
        for (const [qId, val] of Object.entries(rawTimings)) {
          if (!FORBIDDEN_KEYS.has(qId)) {
            incomingTimings[qId] = val;
          }
        }
      }

      if (Array.isArray(payload.queuedItems)) {
        for (const item of payload.queuedItems) {
          if (!item || item.kind !== 'answer' || !item.payload) continue;
          const p = item.payload;
          const qId = p.questionId || p.question_id;
          if (!qId || FORBIDDEN_KEYS.has(String(qId))) continue;
          if (incomingAnswers[qId] === undefined) {
            if (p.selectedOption !== undefined) incomingAnswers[qId] = Number(p.selectedOption);
            else if (p.essayText !== undefined) {
              const txt = String(p.essayText);
              incomingAnswers[qId] = {
                type: 'essay',
                text: txt,
                wordCount: txt.trim() ? txt.trim().split(/\s+/).filter(Boolean).length : 0,
                forensics: p.essayForensics || {},
              };
            } else if (p.spreadsheetCells !== undefined) {
              incomingAnswers[qId] = {
                type: 'spreadsheet',
                cells: p.spreadsheetCells,
                computedValues: p.computedValues || {},
              };
            }
          }
          const dMs = Number(p.dwellMs ?? p.dwell_ms);
          if (Number.isFinite(dMs) && dMs > 0 && incomingTimings[qId] === undefined) {
            incomingTimings[qId] = dMs;
          }
        }
      }

      const mergedAnswers = { ...(session.answers || {}) };
      const mergedTimings = { ...(session.questionTimings || {}) };
      const recoveredQuestionIds = [];
      let recoveredTimingCount = 0;

      for (const [qId, incomingVal] of Object.entries(incomingAnswers)) {
        if (FORBIDDEN_KEYS.has(qId) || isStoredAnswerMissing(incomingVal)) continue;
        if (examQuestionById.size > 0 && !examQuestionById.has(qId)) continue;

        if (isStoredAnswerMissing(mergedAnswers[qId])) {
          let normalizedVal = incomingVal;
          const examQuestion = examQuestionById.get(qId);

          if (
            normalizedVal &&
            typeof normalizedVal === 'object' &&
            normalizedVal.type === 'spreadsheet' &&
            examQuestion?.spreadsheetSpec
          ) {
            const cells = normalizedVal.cells || normalizedVal.spreadsheetCells || {};
            const computedValues = evaluateSpreadsheetGrid(
              examQuestion.spreadsheetSpec,
              cells,
              normalizedVal.computedValues || {}
            );
            normalizedVal = {
              ...normalizedVal,
              type: 'spreadsheet',
              cells,
              computedValues,
            };
          } else if (
            normalizedVal &&
            typeof normalizedVal === 'object' &&
            normalizedVal.type === 'essay'
          ) {
            const text = String(normalizedVal.text || '');
            normalizedVal = {
              ...normalizedVal,
              type: 'essay',
              text,
              wordCount:
                Number.isFinite(Number(normalizedVal.wordCount))
                  ? Number(normalizedVal.wordCount)
                  : text.trim()
                  ? text.trim().split(/\s+/).filter(Boolean).length
                  : 0,
            };
          }

          mergedAnswers[qId] = normalizedVal;
          recoveredQuestionIds.push(qId);
        }
      }

      for (const [qId, rawMs] of Object.entries(incomingTimings)) {
        if (FORBIDDEN_KEYS.has(qId)) continue;
        if (examQuestionById.size > 0 && !examQuestionById.has(qId)) continue;
        const ms = Number(rawMs);
        if (Number.isFinite(ms) && ms > 0 && (!mergedTimings[qId] || Number(mergedTimings[qId]) <= 0)) {
          mergedTimings[qId] = Math.round(ms);
          recoveredTimingCount += 1;
        }
      }

      let scorePatch = {};
      if (session.status === 'submitted' && exam && recoveredQuestionIds.length > 0) {
        const mergedRubricGrades = {
          ...(session.onboarding?.rubricGrades || {}),
          ...(session.rubricGrades || {}),
        };
        const regraded = gradeExamSession({
          exam,
          answers: mergedAnswers,
          questionTimings: mergedTimings,
          rubricGrades: mergedRubricGrades,
        });
        scorePatch = { scorePercent: regraded.scorePercent };
      }

      const nowIso = new Date().toISOString();
      const updatedSession = updateSession(session.id, {
        answers: mergedAnswers,
        questionTimings: mergedTimings,
        ...scorePatch,
      });

      const event = createEvent({
        sessionId: session.id,
        timestamp: nowIso,
        source: 'browser',
        eventType: 'offline_recovery_bundle_imported',
        severity: 'info',
        confidence: 1.0,
        description: `Imported AES-256-GCM encrypted offline recovery bundle: merged ${recoveredQuestionIds.length} missing answer(s) and ${recoveredTimingCount} timing record(s) (SHA-256 verified).`,
        metadata: {
          format: rawBundle.format,
          payloadSha256,
          recoveredAnswerCount: recoveredQuestionIds.length,
          recoveredQuestionIds,
          recoveredTimingCount,
          pendingEventsCount: Array.isArray(payload.pendingEvents) ? payload.pendingEvents.length : 0,
          totalAnswersAfterMerge: Object.keys(mergedAnswers).length,
          bundleExportedAt:
            rawBundle.exportedAt || rawBundle.createdAt || payload.exportedAt || payload.createdAt || null,
        },
      });

      wsHub?.broadcastToProctors(session.id, {
        type: 'session_updated',
        sessionId: session.id,
        payload: {
          session: updatedSession,
          recoveredAnswerCount: recoveredQuestionIds.length,
          event,
        },
        timestamp: nowIso,
      });

      return res.json({
        recovered: true,
        recoveredAnswerCount: recoveredQuestionIds.length,
        recoveredQuestionIds,
        recoveredTimingCount,
        payloadSha256,
        session: updatedSession,
        event,
      });
    } catch (err) {
      return next(err);
    }
  });

  /**
   * POST /api/sessions/:id/onboarding
   * Persists pre-exam verification steps (ID photo, room scan, device diagnostics,
   * honor pledge, accommodations, and companion pairing verification).
   */
  router.post('/:id/onboarding', (req, res) => {
    const session = getSessionById(req.params.id);
    if (!session) {
      return res.status(404).json({ error: `Session "${req.params.id}" not found.` });
    }

    const body = req.body || {};
    const idPhotoData = body.idPhotoData ?? body.id_photo_data;
    const roomScanData = body.roomScanData ?? body.room_scan_data;
    const deviceDiagnostics = body.deviceDiagnostics ?? body.device_diagnostics;
    const honorPledge = body.honorPledge ?? body.honorPledgeAccepted ?? body.honor_pledge;
    const companionVerified = body.companionVerified ?? body.companion_verified;

    const mergedOnboarding = {
      ...(session.onboarding || {}),
      ...(body.step !== undefined ? { step: body.step } : {}),
      ...(idPhotoData ? { idVerified: true } : {}),
      ...(roomScanData ? { roomScanVerified: true } : {}),
      ...(honorPledge !== undefined ? { honorPledgeAccepted: Boolean(honorPledge) } : {}),
      ...(companionVerified !== undefined
        ? { companionVerified: Boolean(companionVerified) }
        : {}),
      ...(body.accommodations
        ? {
            accommodations: {
              ...(session.onboarding?.accommodations || {}),
              ...body.accommodations,
            },
          }
        : {}),
      updatedAt: new Date().toISOString(),
    };

    const updated = updateSession(session.id, {
      onboarding: mergedOnboarding,
      ...(idPhotoData !== undefined ? { idPhotoData } : {}),
      ...(roomScanData !== undefined ? { roomScanData } : {}),
      ...(deviceDiagnostics !== undefined
        ? {
            deviceDiagnostics: {
              ...(session.deviceDiagnostics || {}),
              ...deviceDiagnostics,
            },
          }
        : {}),
      ...(body.companionConnected !== undefined
        ? { companionConnected: Boolean(body.companionConnected) }
        : {}),
    });

    return res.json({ session: updated });
  });

  /**
   * Shared single-active-session concurrency lease handler for /start and /lease.
   * Enforces strict single-browser lease ownership while permitting explicit crash recovery.
   */
  function handleSessionLeaseRequest(req, res, { isStart }) {
    const session = getSessionById(req.params.id);
    if (!session) {
      return res.status(404).json({ error: `Session "${req.params.id}" not found.` });
    }
    if (session.status === 'submitted' || session.status === 'terminated') {
      return res
        .status(409)
        .json({ error: `Cannot ${isStart ? 'start' : 'acquire lease for'} session already in "${session.status}" state.` });
    }

    const body = req.body || {};
    const clientFingerprint =
      String(
        body.clientFingerprint ??
          body.client_fingerprint ??
          req.get('x-client-fingerprint') ??
          ''
      ).trim() || null;
    const forceTakeover = Boolean(body.forceTakeover ?? body.force_takeover ?? false);

    const hasExistingHolder =
      LEASE_ACTIVE_STATUSES.has(session.status) &&
      Boolean(session.activeLeaseToken) &&
      Boolean(session.activeClientFingerprint);
    const isDifferentBrowser =
      hasExistingHolder && clientFingerprint !== session.activeClientFingerprint;

    if (isDifferentBrowser && !forceTakeover) {
      const hijackEvent = createEvent({
        sessionId: session.id,
        source: 'browser',
        eventType: 'concurrent_session_hijack',
        severity: 'critical',
        confidence: 1.0,
        description:
          'Concurrent login attempt blocked: a second browser tried to open an examination session with an active lease.',
        metadata: {
          activeClientFingerprint: session.activeClientFingerprint,
          attemptedClientFingerprint: clientFingerprint || 'unidentified',
          endpoint: isStart ? 'start' : 'lease',
        },
      });

      const nextTrust = Math.max(
        0,
        Math.round(session.trustScore - SEVERITY_TRUST_DECAY.critical)
      );
      const alertedSession = updateSession(session.id, {
        trustScore: nextTrust,
        riskLevel: computeRiskLevel(nextTrust),
      });

      const nowIso = new Date().toISOString();
      wsHub?.broadcastToProctors(session.id, {
        type: 'telemetry_alert',
        sessionId: session.id,
        payload: {
          event: hijackEvent,
          trustScore: alertedSession.trustScore,
          riskLevel: alertedSession.riskLevel,
          riskBreakdown: alertedSession.riskBreakdown,
        },
        timestamp: nowIso,
      });

      wsHub?.sendToStudent(session.id, {
        type: 'concurrent_login_attempt',
        sessionId: session.id,
        payload: {
          event: hijackEvent,
          attemptedClientFingerprint: clientFingerprint || 'unidentified',
          message:
            'Security Alert: Another browser attempted to access your active examination session and was blocked.',
        },
        timestamp: nowIso,
      });

      return res.status(409).json({
        code: 'CONCURRENT_SESSION_CONFLICT',
        error: 'Another browser already holds the active lease for this examination session.',
        event: hijackEvent,
      });
    }

    const nowMs = Date.now();
    const nowIso = new Date(nowMs).toISOString();
    const leaseToken = generateLeaseToken();
    const nextFingerprint = clientFingerprint || session.activeClientFingerprint || null;
    const isTakeover = isDifferentBrowser && forceTakeover;

    const patch = {
      activeLeaseToken: leaseToken,
      activeClientFingerprint: nextFingerprint,
    };

    if (isStart) {
      patch.status = 'in_progress';
      patch.startedAt = session.startedAt || nowIso;
      if (session.pausedAt) {
        const pauseDeltaMs = Math.max(0, nowMs - new Date(session.pausedAt).getTime());
        patch.accumulatedPauseMs = (session.accumulatedPauseMs || 0) + pauseDeltaMs;
        patch.pausedAt = null;
      }
    }

    const updated = updateSession(session.id, patch);
    const exam = getExamById(updated.examId);
    const user = getUserById(updated.userId);
    const serverClock = computeServerClock(updated, exam, user, nowMs);

    if (isTakeover) {
      const recoveryEvent = createEvent({
        sessionId: session.id,
        source: 'browser',
        eventType: 'session_lease_recovered',
        severity: 'medium',
        confidence: 1.0,
        description:
          'Active examination lease transferred via explicit crash recovery / force takeover; prior browser socket revoked.',
        metadata: {
          previousClientFingerprint: session.activeClientFingerprint,
          newClientFingerprint: nextFingerprint,
          endpoint: isStart ? 'start' : 'lease',
        },
      });

      wsHub?.sendToStudent(session.id, {
        type: 'session_lease_revoked',
        sessionId: session.id,
        payload: {
          reason: 'force_takeover',
          newClientFingerprint: nextFingerprint,
          event: recoveryEvent,
          message:
            'Your examination lease was transferred to a new browser session via crash recovery.',
        },
        timestamp: nowIso,
      });

      wsHub?.broadcastToProctors(session.id, {
        type: 'telemetry_alert',
        sessionId: session.id,
        payload: {
          event: recoveryEvent,
          trustScore: updated.trustScore,
          riskLevel: updated.riskLevel,
          riskBreakdown: updated.riskBreakdown,
        },
        timestamp: nowIso,
      });
    } else if (isStart && session.status === 'onboarding') {
      createEvent({
        sessionId: session.id,
        source: 'browser',
        eventType: 'session_started',
        severity: 'info',
        confidence: 1.0,
        description: 'Candidate entered locked examination room and started timed MBA assessment.',
        metadata: {
          hasClientFingerprint: Boolean(nextFingerprint),
        },
      });

      wsHub?.broadcastToProctors(session.id, {
        type: 'session_started',
        sessionId: session.id,
        payload: { session: updated, serverClock },
        timestamp: nowIso,
      });
    }

    return res.json({
      leaseToken,
      session: updated,
      serverClock,
      ...(isTakeover ? { recovered: true } : {}),
      ...(isStart && exam
        ? { exam: prepareStudentExam(exam, updated, user, { applyQuestionOrder: true }) }
        : {}),
    });
  }

  /**
   * POST /api/sessions/:id/start
   * Transitions session into active exam state, acquires single-browser lease lock,
   * and records start timestamp.
   */
  router.post('/:id/start', (req, res) => {
    return handleSessionLeaseRequest(req, res, { isStart: true });
  });

  /**
   * POST /api/sessions/:id/lease
   * Acquires, refreshes, or explicitly recovers (forceTakeover) the single-active-session lease.
   */
  router.post('/:id/lease', (req, res) => {
    return handleSessionLeaseRequest(req, res, { isStart: false });
  });

  /**
   * POST /api/sessions/:id/break/start
   * Transitions an in_progress session into a supervised accommodation break (on_break),
   * freezing the server-authoritative exam clock with zero lost candidate time.
   */
  router.post('/:id/break/start', (req, res) => {
    const session = getSessionById(req.params.id);
    if (!session) {
      return res.status(404).json({ error: `Session "${req.params.id}" not found.` });
    }
    if (session.status !== 'in_progress') {
      return res.status(409).json({
        code: 'INVALID_SESSION_STATE',
        error: `Supervised break can only start from "in_progress" status (current: "${session.status}").`,
      });
    }

    const exam = getExamById(session.examId);
    const user = getUserById(session.userId);
    const accommodations = resolveSessionAccommodations(session, user);
    const allowedByAccommodation = Boolean(accommodations?.allowBreaks);
    const proctorApproved = Boolean(
      req.body?.proctorApproved ?? req.body?.proctor_approved ?? false
    );

    if (!allowedByAccommodation && !proctorApproved) {
      return res.status(403).json({
        code: 'BREAK_NOT_AUTHORIZED',
        error:
          'Supervised breaks require an approved ADA accommodation (allowBreaks) or explicit proctor approval.',
      });
    }

    const nowMs = Date.now();
    const nowIso = new Date(nowMs).toISOString();
    wsHub?.cancelCompanionGraceTimer?.(session.id);

    const updated = updateSession(session.id, {
      status: 'on_break',
      pausedAt: nowIso,
      breakCount: (session.breakCount || 0) + 1,
    });

    const reason = String(req.body?.reason || 'Approved supervised break').trim();
    const event = createEvent({
      sessionId: session.id,
      source: 'browser',
      eventType: 'supervised_break_started',
      severity: 'info',
      confidence: 1.0,
      description: `Candidate initiated supervised break #${updated.breakCount} (${reason}); exam clock frozen.`,
      metadata: {
        breakNumber: updated.breakCount,
        reason,
        allowedByAccommodation,
        proctorApproved,
      },
    });

    const serverClock = computeServerClock(updated, exam, user, nowMs);
    const breakPayload = {
      type: 'supervised_break_started',
      sessionId: session.id,
      payload: {
        session: updated,
        serverClock,
        event,
        breakCount: updated.breakCount,
      },
      timestamp: nowIso,
    };
    wsHub?.broadcastToProctors(session.id, breakPayload);
    wsHub?.sendToCompanion(session.id, breakPayload);

    return res.json({ session: updated, serverClock, event });
  });

  /**
   * POST /api/sessions/:id/break/end
   * Ends a supervised break (on_break -> in_progress), crediting 100% of elapsed break
   * duration to accumulatedPauseMs so zero exam seconds are lost, and records optional re-verification.
   */
  router.post('/:id/break/end', (req, res) => {
    const session = getSessionById(req.params.id);
    if (!session) {
      return res.status(404).json({ error: `Session "${req.params.id}" not found.` });
    }
    if (session.status !== 'on_break') {
      return res.status(409).json({
        code: 'INVALID_SESSION_STATE',
        error: `Cannot end supervised break when session status is "${session.status}".`,
      });
    }

    const nowMs = Date.now();
    const nowIso = new Date(nowMs).toISOString();
    const pauseDeltaMs = session.pausedAt
      ? Math.max(0, nowMs - new Date(session.pausedAt).getTime())
      : 0;
    const nextAccumulatedPauseMs = (session.accumulatedPauseMs || 0) + pauseDeltaMs;

    const updated = updateSession(session.id, {
      status: 'in_progress',
      pausedAt: null,
      accumulatedPauseMs: nextAccumulatedPauseMs,
    });

    const reverifyPhotoData =
      req.body?.reverifyPhotoData ?? req.body?.reverify_photo_data ?? null;
    const livenessVerified = Boolean(
      req.body?.livenessVerified ?? req.body?.liveness_verified ?? false
    );

    const event = createEvent({
      sessionId: session.id,
      source: 'browser',
      eventType: 'supervised_break_ended',
      severity: 'info',
      confidence: 1.0,
      description: `Candidate returned from supervised break #${updated.breakCount} (${Math.round(pauseDeltaMs / 1000)}s credited back to exam clock).`,
      metadata: {
        breakNumber: updated.breakCount,
        breakDurationMs: pauseDeltaMs,
        accumulatedPauseMs: nextAccumulatedPauseMs,
        hasReverifyPhoto: Boolean(reverifyPhotoData),
        livenessVerified,
      },
      snapshotData: typeof reverifyPhotoData === 'string' ? reverifyPhotoData : null,
    });

    const exam = getExamById(updated.examId);
    const user = getUserById(updated.userId);
    const serverClock = computeServerClock(updated, exam, user, nowMs);

    const endPayload = {
      type: 'supervised_break_ended',
      sessionId: session.id,
      payload: {
        session: updated,
        serverClock,
        event,
        breakDurationMs: pauseDeltaMs,
      },
      timestamp: nowIso,
    };
    wsHub?.broadcastToProctors(session.id, endPayload);
    wsHub?.sendToCompanion(session.id, endPayload);

    return res.json({ session: updated, serverClock, event });
  });

  /**
   * POST /api/sessions/:id/appeal
   * Submits a candidate's formal due-process academic integrity appeal.
   */
  router.post('/:id/appeal', (req, res) => {
    const session = getSessionById(req.params.id);
    if (!session) {
      return res.status(404).json({ error: `Session "${req.params.id}" not found.` });
    }

    const statement = String(req.body?.statement || '').trim();
    if (!statement) {
      return res.status(400).json({
        error: 'A non-empty appeal statement is required for due-process review.',
      });
    }

    const rawEventIds = req.body?.referencedEventIds ?? req.body?.referenced_event_ids ?? [];
    const referencedEventIds = Array.isArray(rawEventIds)
      ? rawEventIds.map((eid) => String(eid)).filter(Boolean)
      : [];
    const user = getUserById(session.userId);
    const contactEmail = String(
      req.body?.contactEmail ?? req.body?.contact_email ?? user?.email ?? ''
    ).trim() || null;

    const nowIso = new Date().toISOString();
    const appeal = {
      id: generateId('apl'),
      statement,
      referencedEventIds,
      contactEmail,
      submittedAt: nowIso,
      status: 'pending_faculty_review',
    };

    const updated = updateSession(session.id, {
      studentAppeal: appeal,
      humanDisposition: 'appeal_requested',
    });

    const event = createEvent({
      sessionId: session.id,
      source: 'browser',
      eventType: 'student_appeal_submitted',
      severity: 'info',
      confidence: 1.0,
      description: `Candidate submitted formal due-process integrity appeal (${referencedEventIds.length} referenced timeline event(s)).`,
      metadata: {
        appealId: appeal.id,
        referencedEventIds,
        contactEmail,
        statementPreview: statement.slice(0, 180),
      },
    });

    wsHub?.broadcastToProctors(session.id, {
      type: 'student_appeal_submitted',
      sessionId: session.id,
      payload: {
        session: updated,
        appeal,
        event,
      },
      timestamp: nowIso,
    });

    return res.json({ session: updated, appeal, event });
  });

  /**
   * POST /api/sessions/:id/events
   * Ingests a multimodal telemetry event, updates session risk/trust scores,
   * and broadcasts a real-time alert to watching proctors.
   */
  router.post('/:id/events', (req, res) => {
    const session = getSessionById(req.params.id);
    if (!session) {
      return res.status(404).json({ error: `Session "${req.params.id}" not found.` });
    }

    const body = req.body || {};
    const source = String(body.source || 'browser');
    const eventType = String(body.eventType || body.event_type || 'telemetry_event');
    const severity = String(body.severity || 'low').toLowerCase();
    const confidence =
      body.confidence !== undefined && body.confidence !== null
        ? Math.max(0, Math.min(1, Number(body.confidence)))
        : 1.0;

    const event = createEvent({
      sessionId: session.id,
      timestamp: body.timestamp || new Date().toISOString(),
      source,
      eventType,
      severity,
      confidence,
      description: String(body.description || ''),
      metadata: body.metadata || {},
      snapshotData: body.snapshotData ?? body.snapshot_data ?? null,
    });

    const providedTrust =
      body.trustScore !== undefined
        ? Number(body.trustScore)
        : body.trust_score !== undefined
        ? Number(body.trust_score)
        : null;
    const providedRiskLevel = body.riskLevel || body.risk_level || null;
    const providedBreakdown = body.riskBreakdown || body.risk_breakdown || null;

    let nextTrust = session.trustScore;
    const isHighOrCritical = severity === 'high' || severity === 'critical';
    if (providedTrust !== null && Number.isFinite(providedTrust)) {
      const clamped = Math.max(0, Math.min(100, Math.round(providedTrust)));
      if (isHighOrCritical) {
        // High/critical integrity events must never inflate a candidate's trust score
        nextTrust =
          clamped < session.trustScore
            ? clamped
            : Math.max(0, Math.round(session.trustScore - (SEVERITY_TRUST_DECAY[severity] || 10)));
      } else {
        nextTrust = clamped;
      }
    } else if (SEVERITY_TRUST_DECAY[severity] > 0) {
      nextTrust = Math.max(0, Math.round(session.trustScore - SEVERITY_TRUST_DECAY[severity]));
    }

    const nextRiskLevel = providedRiskLevel || computeRiskLevel(nextTrust);
    const updatedSession = updateSession(session.id, {
      trustScore: nextTrust,
      riskLevel: nextRiskLevel,
      ...(providedBreakdown ? { riskBreakdown: providedBreakdown } : {}),
    });

    wsHub?.broadcastToProctors(session.id, {
      type: 'telemetry_alert',
      sessionId: session.id,
      payload: {
        event,
        trustScore: updatedSession.trustScore,
        riskLevel: updatedSession.riskLevel,
        riskBreakdown: updatedSession.riskBreakdown,
      },
      timestamp: new Date().toISOString(),
    });

    if (typeof event.snapshotData === 'string' && event.snapshotData.trim().length > 0) {
      wsHub?.recordQuestionableSnapshot?.(session.id, {
        eventId: event.id,
        eventType: event.eventType,
        severity: event.severity,
        source: event.source,
        description: event.description,
        timestamp: event.timestamp,
        snapshotData: event.snapshotData,
      });
    }

    return res.status(201).json({ event, session: updatedSession });
  });

  /**
   * POST /api/sessions/:id/telemetry-summary
   * Persists rich v4.0 behavioral telemetry (24-cell eye heatmap, main-window duty cycle,
   * cursor edge exits, per-question timing/flips, extension & Desktop Sentinel attestation),
   * runs deterministic + cohort-relative analysis, and logs deduplicated hash-chained
   * `behavioral_anomaly_detected` alerts to proctors when high-severity triggers fire.
   */
  router.post('/:id/telemetry-summary', (req, res) => {
    const session = getSessionById(req.params.id);
    if (!session) {
      return res.status(404).json({ error: `Session "${req.params.id}" not found.` });
    }

    const body = req.body || {};
    const incoming =
      body.behavioralTelemetry && typeof body.behavioralTelemetry === 'object'
        ? body.behavioralTelemetry
        : body.behavioral_telemetry && typeof body.behavioral_telemetry === 'object'
        ? body.behavioral_telemetry
        : body;

    if (!incoming || typeof incoming !== 'object') {
      return res.status(400).json({ error: 'Valid behavioral telemetry payload object is required.' });
    }

    const prev =
      session.behavioralTelemetry && typeof session.behavioralTelemetry === 'object'
        ? session.behavioralTelemetry
        : {};

    const topLevelEnvPatch = {};
    for (const key of [
      'extensionConnected',
      'extensionVersion',
      'desktopAgentConnected',
      'desktopAgentVersion',
      'attestationVerified',
      'openTabCount',
      'openWindowCount',
      'displayCount',
      'contentProtectionEnabled',
      'clipboardLocked',
      'bannedExtensions',
      'suspiciousProcesses',
      'vmDetected',
      'virtualCameraDetected',
      'lastAttestedAt',
    ]) {
      if (incoming[key] !== undefined) {
        topLevelEnvPatch[key] = incoming[key];
      }
    }

    const prevEnv = prev.environment || prev.environmentAttestation || prev.attestation || {};
    const incomingEnv =
      incoming.environment || incoming.environmentAttestation || incoming.attestation || {};
    const hasEnvFields =
      Object.keys(prevEnv).length > 0 ||
      Object.keys(incomingEnv).length > 0 ||
      Object.keys(topLevelEnvPatch).length > 0;

    const nowIso = new Date().toISOString();
    const mergedTelemetry = {
      ...prev,
      ...incoming,
      ...(hasEnvFields
        ? {
            environment: {
              ...prevEnv,
              ...incomingEnv,
              ...topLevelEnvPatch,
            },
          }
        : {}),
      updatedAt: nowIso,
    };

    let updatedSession = updateSession(session.id, {
      behavioralTelemetry: mergedTelemetry,
    });

    const exam = getExamById(session.examId);
    const user = getUserById(session.userId);
    const cohortSessions = listSessions({ examId: session.examId });

    const behavioralAnalysis = analyzeBehavioralTelemetry({
      session: updatedSession,
      exam,
      user,
      cohortSessions,
    });

    const win = behavioralAnalysis.windowActivitySummary;
    const cur = behavioralAnalysis.cursorTelemetrySummary;
    const env = behavioralAnalysis.environmentAttestation;

    const hasWindowTracking =
      win.totalTrackedMs >= 15_000 || win.mainWindowBlurredMs > 0 || win.tabHiddenMs > 0;
    const triggerCodes = [];
    const triggerSummaries = [];

    if (cur.suspiciousPostLeaveSelections >= 2) {
      triggerCodes.push('post_leave_answer_flips');
      triggerSummaries.push(`${cur.suspiciousPostLeaveSelections} post-blur/post-leave answer flips`);
    }
    if (cur.teleportJumpCount >= 2) {
      triggerCodes.push('cursor_teleport_jumps');
      triggerSummaries.push(`${cur.teleportJumpCount} cursor teleport jumps`);
    }
    if (env.bannedExtensions.length > 0) {
      triggerCodes.push('banned_extensions');
      triggerSummaries.push(`banned extension(s): ${env.bannedExtensions.join(', ')}`);
    }
    if (env.suspiciousProcesses.length > 0) {
      triggerCodes.push('suspicious_processes');
      triggerSummaries.push(`prohibited OS process(es): ${env.suspiciousProcesses.join(', ')}`);
    }
    if (hasWindowTracking && win.activeDutyCyclePct < 82) {
      triggerCodes.push('low_window_duty_cycle');
      triggerSummaries.push(`exam window active duty cycle ${win.activeDutyCyclePct}% (<82%)`);
    }

    let anomalyEvent = null;
    if (triggerCodes.length > 0) {
      const sortedTriggers = [...triggerCodes].sort();
      const triggerSignature = sortedTriggers.join('|');
      const existingEvents = listSessionEvents(session.id);

      // Deduplicate: skip if an existing behavioral_anomaly_detected event already covers all current triggerCodes
      const alreadyCovered = existingEvents.some((ev) => {
        if (ev.eventType !== 'behavioral_anomaly_detected') return false;
        const prevCodes = Array.isArray(ev.metadata?.triggerCodes)
          ? ev.metadata.triggerCodes
          : [];
        return (
          ev.metadata?.triggerSignature === triggerSignature ||
          sortedTriggers.every((code) => prevCodes.includes(code))
        );
      });

      if (!alreadyCovered) {
        const isCritical =
          env.bannedExtensions.length > 0 ||
          env.suspiciousProcesses.length > 0 ||
          cur.suspiciousPostLeaveSelections >= 2 ||
          behavioralAnalysis.riskTier === 'CRITICAL';
        const severity = isCritical ? 'critical' : 'high';

        anomalyEvent = createEvent({
          sessionId: session.id,
          timestamp: nowIso,
          source: 'browser',
          eventType: 'behavioral_anomaly_detected',
          severity,
          confidence: 0.96,
          description: `Deterministic behavioral analytics escalated high-severity anomaly (${behavioralAnalysis.riskTier}, score ${behavioralAnalysis.behavioralRiskScore}/100): ${triggerSummaries.join('; ')}.`,
          metadata: {
            triggerSignature,
            triggerCodes: sortedTriggers,
            behavioralRiskScore: behavioralAnalysis.behavioralRiskScore,
            riskTier: behavioralAnalysis.riskTier,
            activeDutyCyclePct: win.activeDutyCyclePct,
            onScreenFocusPct: behavioralAnalysis.eyeFocusSummary.onScreenFocusPct,
            cursorExitCount: cur.cursorExitCount,
            teleportJumpCount: cur.teleportJumpCount,
            suspiciousPostLeaveSelections: cur.suspiciousPostLeaveSelections,
            bannedExtensions: env.bannedExtensions,
            suspiciousProcesses: env.suspiciousProcesses,
          },
        });

        const nextTrust = Math.max(
          0,
          Math.round(updatedSession.trustScore - (SEVERITY_TRUST_DECAY[severity] || 10))
        );
        updatedSession = updateSession(session.id, {
          trustScore: nextTrust,
          riskLevel: computeRiskLevel(nextTrust),
        });

        wsHub?.broadcastToProctors(session.id, {
          type: 'telemetry_alert',
          sessionId: session.id,
          payload: {
            event: anomalyEvent,
            trustScore: updatedSession.trustScore,
            riskLevel: updatedSession.riskLevel,
            riskBreakdown: updatedSession.riskBreakdown,
            behavioralRiskScore: behavioralAnalysis.behavioralRiskScore,
            behavioralRiskTier: behavioralAnalysis.riskTier,
          },
          timestamp: nowIso,
        });
      }
    }

    wsHub?.broadcastToProctors(session.id, {
      type: 'behavioral_telemetry_updated',
      sessionId: session.id,
      payload: {
        behavioralRiskScore: behavioralAnalysis.behavioralRiskScore,
        riskTier: behavioralAnalysis.riskTier,
        activeDutyCyclePct: win.activeDutyCyclePct,
        onScreenFocusPct: behavioralAnalysis.eyeFocusSummary.onScreenFocusPct,
        cursorExitCount: cur.cursorExitCount,
        attestationLevel: env.attestationLevel,
        findingCount: behavioralAnalysis.deterministicFindings.length,
      },
      timestamp: nowIso,
    });

    return res.json({
      saved: true,
      session: updatedSession,
      behavioralAnalysis,
      anomalyEvent,
    });
  });

  /**
   * POST /api/sessions/:id/answers
   * Saves a single question answer + dwell timing (MCQ, essay with authorship forensics,
   * or formula spreadsheet) or batch answers.
   */
  router.post('/:id/answers', (req, res) => {
    const session = getSessionById(req.params.id);
    if (!session) {
      return res.status(404).json({ error: `Session "${req.params.id}" not found.` });
    }
    if (session.status === 'submitted' || session.status === 'terminated') {
      return res
        .status(409)
        .json({ error: `Cannot modify answers for "${session.status}" session.` });
    }

    // Enforce single-session lease when client provides X-Veritas-Lease header
    const providedLease = req.get('x-veritas-lease');
    if (
      providedLease !== undefined &&
      session.activeLeaseToken &&
      providedLease !== session.activeLeaseToken
    ) {
      return res.status(409).json({
        code: 'STALE_SESSION_LEASE',
        error: 'Session lease token is stale or has been revoked by another browser.',
      });
    }

    const body = req.body || {};
    const answers = { ...(session.answers || {}) };
    const questionTimings = { ...(session.questionTimings || {}) };

    const questionId = body.questionId || body.question_id;
    const dwellMs = body.dwellMs ?? body.dwell_ms;
    const nowIso = new Date().toISOString();
    let authorshipAnomalyEvent = null;
    let trustPatch = {};
    let resolvedAnswerType = 'mcq';

    if (questionId !== undefined) {
      const exam = getExamById(session.examId);
      const examQuestion = exam?.questions?.find((q) => q.id === questionId) || null;
      const explicitType = body.type ? String(body.type).trim().toLowerCase() : '';
      const hasEssayFields =
        body.essayText !== undefined ||
        body.essay_text !== undefined ||
        body.essayForensics !== undefined ||
        body.essay_forensics !== undefined;
      const hasSpreadsheetFields =
        body.spreadsheetCells !== undefined ||
        body.spreadsheet_cells !== undefined ||
        body.computedValues !== undefined ||
        body.computed_values !== undefined;

      resolvedAnswerType =
        explicitType ||
        (hasEssayFields
          ? 'essay'
          : hasSpreadsheetFields
          ? 'spreadsheet'
          : String(examQuestion?.type || 'mcq').toLowerCase());

      if (resolvedAnswerType === 'essay') {
        const text = String(body.essayText ?? body.essay_text ?? body.text ?? '');
        const wordCount = text.trim()
          ? text.trim().split(/\s+/).filter(Boolean).length
          : 0;
        const rawForensics =
          body.essayForensics ?? body.essay_forensics ?? body.forensics ?? {};
        const forensics =
          rawForensics && typeof rawForensics === 'object' ? { ...rawForensics } : {};

        answers[questionId] = {
          type: 'essay',
          text,
          wordCount,
          forensics,
          updatedAt: nowIso,
        };

        const pastedBlockedCount = Number(
          forensics.pastedBlockedCount ?? forensics.pasteBlockedCount ?? 0
        );
        const largeInsertionCount = Number(forensics.largeInsertionCount ?? 0);
        const triggers = [];
        if (pastedBlockedCount >= 2) triggers.push('pasted_blocked');
        if (largeInsertionCount >= 2) triggers.push('large_insertion');

        if (triggers.length > 0) {
          const triggerSignature = `${questionId}:${triggers.sort().join('|')}`;
          const existingEvents = listSessionEvents(session.id);
          const alreadyCovered = existingEvents.some((ev) => {
            if (ev.eventType !== 'essay_authorship_anomaly') return false;
            if (ev.metadata?.questionId !== questionId) return false;
            const prevTriggers = Array.isArray(ev.metadata?.triggers)
              ? ev.metadata.triggers
              : [];
            return (
              ev.metadata?.triggerSignature === triggerSignature ||
              triggers.every((t) => prevTriggers.includes(t))
            );
          });

          if (!alreadyCovered) {
            const isCritical =
              (pastedBlockedCount >= 2 && largeInsertionCount >= 2) ||
              pastedBlockedCount >= 4 ||
              largeInsertionCount >= 4;
            const severity = isCritical ? 'critical' : 'high';
            const reasonParts = [];
            if (pastedBlockedCount >= 2) {
              reasonParts.push(`${pastedBlockedCount} blocked clipboard paste attempts`);
            }
            if (largeInsertionCount >= 2) {
              reasonParts.push(`${largeInsertionCount} sudden large-block text insertions`);
            }

            authorshipAnomalyEvent = createEvent({
              sessionId: session.id,
              timestamp: nowIso,
              source: 'browser',
              eventType: 'essay_authorship_anomaly',
              severity,
              confidence: 0.92,
              description: `Essay authorship forensics flagged ${questionId}: ${reasonParts.join(' and ')} (word count: ${wordCount}).`,
              metadata: {
                questionId,
                triggerSignature,
                triggers,
                pastedBlockedCount,
                largeInsertionCount,
                wordCount,
                forensics,
              },
            });

            const nextTrust = Math.max(
              0,
              Math.round(session.trustScore - (SEVERITY_TRUST_DECAY[severity] || 10))
            );
            trustPatch = {
              trustScore: nextTrust,
              riskLevel: computeRiskLevel(nextTrust),
            };
          }
        }
      } else if (resolvedAnswerType === 'spreadsheet') {
        const rawCells =
          body.spreadsheetCells ?? body.spreadsheet_cells ?? body.cells ?? {};
        const cells =
          rawCells && typeof rawCells === 'object' ? { ...rawCells } : {};
        const rawComputed =
          body.computedValues ?? body.computed_values ?? {};
        const suppliedComputed =
          rawComputed && typeof rawComputed === 'object' ? { ...rawComputed } : {};
        const computedValues = examQuestion?.spreadsheetSpec
          ? evaluateSpreadsheetGrid(examQuestion.spreadsheetSpec, cells, suppliedComputed)
          : suppliedComputed;

        answers[questionId] = {
          type: 'spreadsheet',
          cells,
          computedValues,
          updatedAt: nowIso,
        };
      } else {
        let resolvedOption = null;
        const rawSelected = body.selectedOption ?? body.selected_option;
        if (rawSelected !== undefined && rawSelected !== null) {
          resolvedOption = Number(rawSelected);
        } else if (
          body.displayOption !== undefined ||
          body.display_option !== undefined ||
          body.displayIndex !== undefined
        ) {
          resolvedOption = resolveCanonicalOption(
            examQuestion,
            session.shuffleSeed,
            session.id,
            body
          );
        }

        if (resolvedOption !== null && Number.isFinite(resolvedOption)) {
          answers[questionId] = resolvedOption;
        }
      }

      if (dwellMs !== undefined && Number.isFinite(Number(dwellMs))) {
        questionTimings[questionId] =
          (Number(questionTimings[questionId]) || 0) + Math.max(0, Number(dwellMs));
      }
    }

    if (body.answers && typeof body.answers === 'object') {
      Object.assign(answers, body.answers);
    }
    if (body.questionTimings && typeof body.questionTimings === 'object') {
      Object.assign(questionTimings, body.questionTimings);
    }

    const updated = updateSession(session.id, {
      answers,
      questionTimings,
      ...trustPatch,
    });

    if (authorshipAnomalyEvent) {
      wsHub?.broadcastToProctors(session.id, {
        type: 'telemetry_alert',
        sessionId: session.id,
        payload: {
          event: authorshipAnomalyEvent,
          trustScore: updated.trustScore,
          riskLevel: updated.riskLevel,
          riskBreakdown: updated.riskBreakdown,
        },
        timestamp: nowIso,
      });
    }

    const savedPayload = questionId
      ? resolvedAnswerType === 'mcq'
        ? { questionId, selectedOption: answers[questionId], dwellMs: questionTimings[questionId] }
        : { questionId, type: resolvedAnswerType, answer: answers[questionId], dwellMs: questionTimings[questionId] }
      : { count: Object.keys(answers).length };

    return res.json({
      session: updated,
      saved: savedPayload,
      ...(authorshipAnomalyEvent ? { authorshipAnomalyEvent } : {}),
    });
  });

  /**
   * POST /api/sessions/:id/submit
   * Grades multi-format MBA assessments (MCQ, DCF Formula Spreadsheet, and Essay items),
   * runs Tier 3 VLM/LLM/Expert adjudication, persists results, and returns the grading & adjudication dossier.
   */
  router.post('/:id/submit', async (req, res, next) => {
    try {
      const session = getSessionById(req.params.id);
      if (!session) {
        return res.status(404).json({ error: `Session "${req.params.id}" not found.` });
      }
      if (session.status === 'terminated') {
        return res
          .status(409)
          .json({ error: 'Cannot submit an examination session terminated by a proctor.' });
      }

      const exam = getExamById(session.examId);
      const user = getUserById(session.userId);
      if (!exam) {
        return res.status(404).json({ error: 'Associated exam not found.' });
      }

      const finalAnswers = {
        ...(session.answers || {}),
        ...(req.body?.answers && typeof req.body.answers === 'object'
          ? req.body.answers
          : {}),
      };
      const finalTimings = {
        ...(session.questionTimings || {}),
        ...(req.body?.questionTimings && typeof req.body.questionTimings === 'object'
          ? req.body.questionTimings
          : {}),
      };

      const mergedRubricGrades = {
        ...(session.onboarding?.rubricGrades || {}),
        ...(session.rubricGrades || {}),
      };

      const grading = gradeExamSession({
        exam,
        answers: finalAnswers,
        questionTimings: finalTimings,
        rubricGrades: mergedRubricGrades,
      });
      const {
        correctCount,
        totalQuestions,
        autoGradedCount,
        pendingManualCount,
        scorePercent,
        questionBreakdown,
      } = grading;

      const nowMs = Date.now();
      const submittedAt = new Date(nowMs).toISOString();
      wsHub?.cancelCompanionGraceTimer?.(session.id);

      const events = listSessionEvents(session.id);
      const finalizePausePatch = session.pausedAt
        ? {
            accumulatedPauseMs:
              (session.accumulatedPauseMs || 0) +
              Math.max(0, nowMs - new Date(session.pausedAt).getTime()),
            pausedAt: null,
          }
        : {};

      const preAdjudicationSession = updateSession(session.id, {
        status: 'submitted',
        answers: finalAnswers,
        questionTimings: finalTimings,
        scorePercent,
        submittedAt,
        ...finalizePausePatch,
      });

      const cohortSessions = listSessions({ examId: session.examId });
      const behavioralAnalysis = analyzeBehavioralTelemetry({
        session: preAdjudicationSession,
        exam,
        user,
        cohortSessions,
      });

      const adjudication = await adjudicateSession({
        session: preAdjudicationSession,
        exam,
        user,
        events,
        behavioralAnalysis,
        cohortSessions,
      });

      const shouldAutoFlag =
        preAdjudicationSession.humanDisposition === 'pending' &&
        (adjudication.verdict === 'INTERVENTION_REQUIRED' ||
          adjudication.verdict === 'HIGH_PROBABILITY_VIOLATION');

      const finalSession = updateSession(session.id, {
        llmAdjudication: adjudication,
        ...(shouldAutoFlag ? { humanDisposition: 'flagged_review' } : {}),
      });

      const serverClock = computeServerClock(finalSession, exam, user, nowMs);

      wsHub?.broadcastToProctors(session.id, {
        type: 'session_submitted',
        sessionId: session.id,
        payload: {
          session: finalSession,
          scorePercent,
          verdict: adjudication.verdict,
          behavioralRiskScore: behavioralAnalysis.behavioralRiskScore,
          serverClock,
        },
        timestamp: submittedAt,
      });

      return res.json({
        session: finalSession,
        serverClock,
        grading: {
          correctCount,
          totalQuestions,
          autoGradedCount,
          pendingManualCount,
          scorePercent,
          questionBreakdown,
        },
        adjudication,
        behavioralAnalysis,
      });
    } catch (err) {
      return next(err);
    }
  });

  return router;
}
