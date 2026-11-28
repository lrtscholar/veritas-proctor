import { Router } from 'express';
import {
  listExams,
  getExamById,
  getExamByCode,
  createExam,
  updateExam,
  getExamPsychometrics,
} from '../db.js';
import { generateSebConfigXml } from '../services/sebConfig.js';
import {
  computeSebConfigKey,
  computeSebRequestHash,
  computeSebConfigKeyHash,
  verifySebHeaders,
  requireSebIfConfigured,
} from '../middleware/sebVerify.js';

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

export function createExamsRouter() {
  const router = Router();

  const sebGuard = requireSebIfConfigured(
    (req) => getExamById(req.params.id) || getExamByCode(req.params.id)
  );

  /**
   * GET /api/exams
   * Lists all MBA exams with strictness profile and session statistics.
   */
  router.get('/', (req, res) => {
    const isStudent = String(req.query.role || '').toLowerCase() === 'student';
    const exams = listExams().map((e) => (isStudent ? sanitizeExamForStudent(e) : e));
    res.json({ exams });
  });

  /**
   * GET /api/exams/:id
   * Returns exam details; strips answer keys when role=student.
   * Attaches SEB verification result when SEB headers are present and enforces SEB if configured.
   */
  router.get('/:id', sebGuard, (req, res) => {
    const exam = getExamById(req.params.id) || getExamByCode(req.params.id);
    if (!exam) {
      return res.status(404).json({ error: `Exam "${req.params.id}" not found.` });
    }
    const isStudent = String(req.query.role || '').toLowerCase() === 'student';
    const payload = { exam: isStudent ? sanitizeExamForStudent(exam) : exam };
    if (req.sebVerification?.requestHashProvided || req.sebVerification?.configKeyHashProvided) {
      payload.sebVerification = req.sebVerification;
    }
    return res.json(payload);
  });

  /**
   * POST /api/exams
   * Creates a new proctored Southern College MBA exam.
   */
  router.post('/', (req, res) => {
    const body = req.body || {};
    if (!body.title || !String(body.title).trim()) {
      return res.status(400).json({ error: 'Exam title is required.' });
    }
    if (!body.code || !String(body.code).trim()) {
      return res.status(400).json({ error: 'Exam course code is required.' });
    }

    try {
      const exam = createExam(body);
      return res.status(201).json({ exam });
    } catch (err) {
      if (String(err.message).includes('UNIQUE')) {
        return res.status(409).json({ error: `An exam with code "${body.code}" already exists.` });
      }
      return res.status(400).json({ error: err.message });
    }
  });

  /**
   * PUT /api/exams/:id
   * Updates exam settings, proctoring strictness profile, or questions.
   */
  router.put('/:id', (req, res) => {
    const existing = getExamById(req.params.id);
    if (!existing) {
      return res.status(404).json({ error: `Exam "${req.params.id}" not found.` });
    }

    try {
      const updated = updateExam(req.params.id, req.body || {});
      return res.json({ exam: updated });
    } catch (err) {
      return res.status(400).json({ error: err.message });
    }
  });

  /**
   * GET /api/exams/:id/seb-config
   * Downloads a valid Safe Exam Browser XML/plist (.seb) lockdown configuration.
   */
  router.get('/:id/seb-config', (req, res) => {
    const exam = getExamById(req.params.id) || getExamByCode(req.params.id);
    if (!exam) {
      return res.status(404).json({ error: `Exam "${req.params.id}" not found.` });
    }

    const host = req.get('x-forwarded-host') || req.get('host') || 'localhost:3001';
    const proto = req.get('x-forwarded-proto') || req.protocol || 'http';
    const origin = req.query.origin
      ? String(req.query.origin).replace(/\/+$/, '')
      : `${proto}://${host}`;
    const startUrl = req.query.startUrl
      ? String(req.query.startUrl)
      : `${origin}/?exam=${encodeURIComponent(exam.id)}&seb=1`;

    const xml = generateSebConfigXml(exam, startUrl);
    const slug = (exam.code || exam.id).toLowerCase().replace(/[^a-z0-9]+/g, '-');

    res.setHeader('Content-Type', 'application/xml; charset=utf-8');
    res.setHeader(
      'Content-Disposition',
      `attachment; filename="veritas-${slug}.seb"`
    );
    res.setHeader('X-SEB-Browser-Exam-Key', exam.sebBrowserKey);
    res.setHeader('X-SEB-Config-Key', computeSebConfigKey(exam));
    return res.send(xml);
  });

  /**
   * POST /api/exams/:id/verify-seb-header
   * Live ETH Zurich Safe Exam Browser cryptographic header verification endpoint.
   * Validates X-SafeExamBrowser-RequestHash = SHA256(url + browserExamKey) and/or
   * X-SafeExamBrowser-ConfigKeyHash = SHA256(url + configKey) using timingSafeEqual.
   */
  router.post('/:id/verify-seb-header', (req, res) => {
    const exam = getExamById(req.params.id) || getExamByCode(req.params.id);
    if (!exam) {
      return res.status(404).json({ error: `Exam "${req.params.id}" not found.` });
    }

    const body = req.body || {};
    const host = req.get('x-forwarded-host') || req.get('host') || 'localhost:3001';
    const proto = req.get('x-forwarded-proto') || req.protocol || 'http';
    const defaultStartUrl = `${proto}://${host}/?exam=${encodeURIComponent(exam.id)}&seb=1`;

    const targetUrl = String(body.url || body.requestUrl || defaultStartUrl).trim();
    // Security: always verify against the authoritative server-side exam keys, never client overrides
    const expectedBek = String(exam.sebBrowserKey || '').trim();
    const expectedConfigKey = String(computeSebConfigKey(exam)).trim();

    const requestHashHeader =
      body.requestHashHeader ??
      body.requestHash ??
      req.get('x-safeexambrowser-requesthash') ??
      '';
    const configKeyHashHeader =
      body.configKeyHashHeader ??
      body.configKeyHash ??
      req.get('x-safeexambrowser-configkeyhash') ??
      '';

    const verification = verifySebHeaders({
      url: targetUrl,
      requestHashHeader,
      configKeyHashHeader,
      expectedBek,
      expectedConfigKey,
    });

    const response = {
      ...verification,
      exam: {
        id: exam.id,
        code: exam.code,
        title: exam.title,
        sebBrowserKey: expectedBek,
        sebConfigKey: expectedConfigKey,
      },
    };

    if (body.includeReferenceHashes === true) {
      response.referenceHashes = {
        requestHash: computeSebRequestHash(targetUrl, expectedBek),
        configKeyHash: computeSebConfigKeyHash(targetUrl, expectedConfigKey),
      };
    }

    return res.json(response);
  });

  /**
   * GET /api/exams/:id/psychometrics
   * ExamSoft-parity psychometric item analysis (difficulty p, discrimination r,
   * distractor distribution, median response time, KR-20 reliability).
   */
  router.get('/:id/psychometrics', (req, res) => {
    const exam = getExamById(req.params.id) || getExamByCode(req.params.id);
    if (!exam) {
      return res.status(404).json({ error: `Exam "${req.params.id}" not found.` });
    }

    const report = getExamPsychometrics(exam.id);
    return res.json(report);
  });

  return router;
}
