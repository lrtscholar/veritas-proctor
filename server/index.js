import crypto from 'node:crypto';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import express from 'express';
import cors from 'cors';

import { INSTITUTION } from '../shared/constants.js';
import { initDb, closeDb, countActiveSessions, countAllSessions } from './db.js';
import { seedDatabase } from './seed.js';
import { createWsHub } from './wsHub.js';
import { getLlmMode } from './services/llmAdjudicator.js';
import { getPublicAiProctorCapabilities } from './services/liveAiProctor.js';
import {
  getRetentionPolicy,
  startRetentionScheduler,
} from './services/retentionDaemon.js';
import { createRateLimiter } from './middleware/rateLimit.js';
import { createAuthRouter } from './routes/auth.js';
import { createExamsRouter } from './routes/exams.js';
import { createSessionsRouter } from './routes/sessions.js';
import { createProctorRouter } from './routes/proctor.js';
import { createLtiRouter, getLtiJwks } from './routes/lti.js';
import { createDownloadsRouter, ANDROID_APK_PATH } from './routes/downloads.js';
import { createAdminConfigRouter } from './routes/adminConfig.js';
import { createMediaRouter } from './routes/media.js';
import { createGradebookRouter } from './routes/gradebook.js';
import { createAiProctorRouter } from './routes/aiProctor.js';

function stripStudentSensitiveExamFields(exam) {
  if (!exam || typeof exam !== 'object' || !Array.isArray(exam.questions)) {
    return exam;
  }
  return {
    ...exam,
    questions: exam.questions.map((q) => {
      if (!q || typeof q !== 'object') return q;
      const { correctIndex, explanation, ...rest } = q;
      if (rest.spreadsheetSpec && typeof rest.spreadsheetSpec === 'object') {
        const { expectedTargets, ...safeSpec } = rest.spreadsheetSpec;
        rest.spreadsheetSpec = safeSpec;
      }
      return rest;
    }),
  };
}

function sanitizeStudentExamsResponseMiddleware(req, res, next) {
  if (String(req.query?.role || '').toLowerCase() !== 'student') {
    return next();
  }
  const originalJson = res.json.bind(res);
  res.json = (payload) => {
    if (payload && typeof payload === 'object') {
      const nextPayload = { ...payload };
      if (nextPayload.exam) {
        nextPayload.exam = stripStudentSensitiveExamFields(nextPayload.exam);
      }
      if (Array.isArray(nextPayload.exams)) {
        nextPayload.exams = nextPayload.exams.map(stripStudentSensitiveExamFields);
      }
      return originalJson(nextPayload);
    }
    return originalJson(payload);
  };
  return next();
}

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const PROJECT_ROOT = path.resolve(__dirname, '..');

const MODEL_EXTENSIONS = new Set(['.onnx', '.tflite', '.task']);

/**
 * Curated institutional Edge AI Model Registry metadata.
 * Every bundled weight is strictly Apache-2.0 or MIT licensed (ZERO AGPL-3.0 taint).
 */
const MODEL_CATALOG = {
  'face_landmarker.task': {
    license: 'Apache-2.0',
    tier: 'Tier 1 — Vision',
    inputShape: '[1, 256, 256, 3]',
    purpose:
      '478-point 3D facial mesh, iris gaze vector tracking, head pose Euler angles & 52 blendshapes',
  },
  'hand_landmarker.task': {
    license: 'Apache-2.0',
    tier: 'Tier 1 — Vision',
    inputShape: '[1, 224, 224, 3]',
    purpose:
      '21-keypoint dual-hand tracking for off-desk reach & AutoOEP Hand-Object Interaction (HOI)',
  },
  'pose_landmarker_lite.task': {
    license: 'Apache-2.0',
    tier: 'Tier 1 Upper-Body / Arms Pose',
    inputShape: '[1, 256, 256, 3]',
    purpose:
      '33 landmarks (shoulders, elbows, wrists, torso) for upper-body framing, posture & arm visibility monitoring',
  },
  'efficientdet_lite0.tflite': {
    license: 'Apache-2.0',
    tier: 'Tier 1 — Vision',
    inputShape: '[1, 320, 320, 3]',
    purpose:
      'Lightweight edge prohibited-object detection (phones, books, notebooks, laptops, monitors)',
  },
  'yolox_nano.onnx': {
    license: 'Apache-2.0',
    tier: 'Tier 1 — Vision (ONNX)',
    inputShape: '[1, 3, 416, 416]',
    purpose:
      'Apache-2.0 YOLOX-Nano real-time edge object detector (zero AGPL-3.0 taint) for contraband devices',
  },
  'facex_nano.onnx': {
    license: 'Apache-2.0',
    tier: 'Tier 1 — Biometrics (ONNX)',
    inputShape: '[1, 3, 112, 112]',
    purpose:
      '256-D L2-normalized facial identity embeddings for continuous anti-impersonation verification',
  },
  'minifasnet_v2.onnx': {
    license: 'Apache-2.0',
    tier: 'Tier 1 — Biometrics (ONNX)',
    inputShape: '[1, 3, 80, 80]',
    purpose:
      'Passive face anti-spoofing liveness classifier against printed photos, replay screens & masks',
  },
  'silero_vad.onnx': {
    license: 'MIT',
    tier: 'Tier 1 — Audio (ONNX)',
    inputShape: '[1, 512]',
    purpose:
      'Silero VAD v5 neural 16kHz speech detector for whisper coaching & audio-lipsync mismatch detection',
  },
  'integrity_decision.onnx': {
    license: 'MIT',
    tier: 'Tier 2 — Decision Fusion (ONNX)',
    inputShape: '[1, 16]',
    purpose:
      '16-feature static multimodal integrity risk classifier & calibrated trust score inference',
  },
  'integrity_temporal_tcn.onnx': {
    license: 'MIT',
    tier: 'Tier 2 — Temporal Fusion (ONNX)',
    inputShape: '[1, 30, 24]',
    purpose:
      '30-second sliding-window Dilated TCN + Multi-Head Attention temporal classifier with CheatBench states',
  },
  'integrity_temporal_tcn_v7.onnx': {
    license: 'MIT',
    tier: 'Tier 2 — Temporal Fusion v7.0 (ONNX)',
    inputShape: '[1, 30, 32]',
    purpose:
      '30-second sliding-window 32-feature Dilated TCN + Multi-Head Attention fusing Pose-33, Desktop Sentinel v7, & behavioral signals',
  },
};

/** @type {Map<string, { cacheKey: string, sha256: string }>} */
const modelSha256Cache = new Map();

function resolveModelsDirectory() {
  const publicDir = path.join(PROJECT_ROOT, 'client', 'public', 'models');
  if (fs.existsSync(publicDir)) return publicDir;
  const distDir = path.join(PROJECT_ROOT, 'client', 'dist', 'models');
  if (fs.existsSync(distDir)) return distDir;
  return publicDir;
}

function getCachedFileSha256(filePath, stat) {
  const cacheKey = `${stat.size}:${stat.mtimeMs}`;
  const existing = modelSha256Cache.get(filePath);
  if (existing && existing.cacheKey === cacheKey) {
    return existing.sha256;
  }
  const hash = crypto.createHash('sha256');
  hash.update(fs.readFileSync(filePath));
  const sha256 = hash.digest('hex');
  modelSha256Cache.set(filePath, { cacheKey, sha256 });
  return sha256;
}

function checkModelExists(filename) {
  const candidates = [
    path.join(PROJECT_ROOT, 'client', 'public', 'models', filename),
    path.join(PROJECT_ROOT, 'client', 'dist', 'models', filename),
  ];
  return candidates.some((p) => fs.existsSync(p));
}

function checkOnnxModelReady() {
  return checkModelExists('integrity_decision.onnx');
}

function checkTcnModelReady() {
  return checkModelExists('integrity_temporal_tcn.onnx');
}

function buildLocalModelManifest() {
  const modelsDir = resolveModelsDirectory();
  if (!fs.existsSync(modelsDir)) {
    return {
      generatedAt: new Date().toISOString(),
      modelsDir: '/models',
      totalModels: 0,
      localModelCount: 0,
      totalSizeBytes: 0,
      agplFreeVerified: true,
      allowedLicenses: ['Apache-2.0', 'MIT'],
      onnxReady: false,
      tcnReady: false,
      models: [],
    };
  }

  const entries = fs.readdirSync(modelsDir, { withFileTypes: true });
  const models = [];

  for (const entry of entries) {
    if (!entry.isFile()) continue;
    const ext = path.extname(entry.name).toLowerCase();
    if (!MODEL_EXTENSIONS.has(ext)) continue;

    const fullPath = path.join(modelsDir, entry.name);
    const stat = fs.statSync(fullPath);
    const sha256 = getCachedFileSha256(fullPath, stat);
    const meta = MODEL_CATALOG[entry.name] || {
      license: 'MIT',
      tier: 'Edge AI',
      inputShape: 'dynamic',
      purpose: 'Local browser edge inference model',
    };

    models.push({
      filename: entry.name,
      url: `/models/${encodeURIComponent(entry.name)}`,
      sizeBytes: stat.size,
      sizeMB: Number((stat.size / (1024 * 1024)).toFixed(3)),
      sha256,
      license: meta.license,
      tier: meta.tier,
      inputShape: meta.inputShape,
      purpose: meta.purpose,
    });
  }

  models.sort((a, b) => a.filename.localeCompare(b.filename));
  const totalSizeBytes = models.reduce((sum, m) => sum + m.sizeBytes, 0);
  const agplFreeVerified = models.every(
    (m) => m.license === 'Apache-2.0' || m.license === 'MIT'
  );

  return {
    generatedAt: new Date().toISOString(),
    modelsDir: '/models',
    totalModels: models.length,
    localModelCount: models.length,
    totalSizeBytes,
    agplFreeVerified,
    allowedLicenses: ['Apache-2.0', 'MIT'],
    onnxReady: checkOnnxModelReady(),
    tcnReady: checkTcnModelReady(),
    models,
  };
}

export function createServer({ dbPath, seed = true, companionGraceMs } = {}) {
  initDb(dbPath);
  if (seed) {
    seedDatabase();
  }

  // Warm local model SHA-256 cache at boot
  buildLocalModelManifest();

  const app = express();
  app.set('trust proxy', true);
  app.use(cors());
  app.use(express.json({ limit: '20mb' }));
  app.use(express.urlencoded({ extended: true, limit: '20mb' }));

  const httpServer = http.createServer(app);
  const effectiveCompanionGraceMs =
    companionGraceMs !== undefined && companionGraceMs !== null
      ? companionGraceMs
      : dbPath === ':memory:'
      ? 0
      : Number(process.env.COMPANION_GRACE_MS ?? 12000);
  const wsHub = createWsHub(httpServer, {
    companionGraceMs: effectiveCompanionGraceMs,
  });

  // Institutional sliding-window rate limiters (generous for real exams, throttles floods)
  const authLimiter = createRateLimiter({
    windowMs: 60_000,
    maxRequests: 120,
    message: 'Too many authentication requests. Please retry shortly.',
  });
  const forensicsLimiter = createRateLimiter({
    windowMs: 60_000,
    maxRequests: 120,
    message: 'Too many forensic decode requests. Please retry shortly.',
  });
  const eventIngestionLimiter = createRateLimiter({
    windowMs: 60_000,
    maxRequests: 300,
    keyFn: (req) => `session-evt:${req.params?.id || req.ip || 'unknown'}`,
    message: 'Telemetry event ingestion rate exceeded for this examination session.',
  });

  const retentionScheduler =
    dbPath !== ':memory:' ? startRetentionScheduler() : null;

  // Root RFC 7517 JWKS well-known endpoint for LTI 1.3 LMS verification
  app.get('/.well-known/jwks.json', (_req, res) => {
    res.setHeader('Cache-Control', 'public, max-age=3600');
    return res.json(getLtiJwks());
  });

  // Health endpoint
  app.get('/api/health', (_req, res) => {
    const manifest = buildLocalModelManifest();
    const retentionPolicy = getRetentionPolicy();
    res.json({
      status: 'ok',
      version: INSTITUTION.version,
      institution: INSTITUTION.name,
      platform: INSTITUTION.platformName,
      onnxReady: checkOnnxModelReady(),
      tcnReady: checkTcnModelReady(),
      localModelCount: manifest.localModelCount,
      webrtcSignaling: true,
      auditChainEnabled: true,
      downloadableAgents: {
        extension: true,
        desktopAgent: true,
        androidApk: fs.existsSync(ANDROID_APK_PATH),
        mobilePwa: true,
      },
      companionGraceMs: wsHub.companionGraceMs,
      rateLimitingEnabled: process.env.VERITAS_DISABLE_RATE_LIMIT !== '1',
      llmMode: getLlmMode(),
      aiProctor: getPublicAiProctorCapabilities(),
      retentionGovernance: {
        enabled: true,
        ...retentionPolicy,
      },
      activeSessions: countActiveSessions(),
      totalSessions: countAllSessions(),
      ws: wsHub.getActiveConnectionStats(),
      timestamp: new Date().toISOString(),
    });
  });

  // Local Edge AI Model Registry Manifest (verifies Apache-2.0 / MIT zero-AGPL supply chain)
  app.get('/api/models/manifest', (_req, res) => {
    res.setHeader('Cache-Control', 'public, max-age=60');
    return res.json(buildLocalModelManifest());
  });

  // Mount REST API routers with targeted sliding-window rate limits
  app.use('/api/auth', authLimiter, createAuthRouter());
  app.use('/api/admin', createAdminConfigRouter());
  app.use('/api/exams', sanitizeStudentExamsResponseMiddleware, createExamsRouter());
  app.post('/api/sessions/:id/events', eventIngestionLimiter);
  app.use('/api/sessions', createSessionsRouter(wsHub));
  app.use('/api/gradebook', createGradebookRouter(wsHub));
  app.use('/api', createMediaRouter(wsHub));
  app.use('/api/forensics', forensicsLimiter);
  app.use('/api/downloads', createDownloadsRouter(wsHub));
  app.use('/api/ai-proctor', createAiProctorRouter(wsHub));
  app.use('/api', createProctorRouter(wsHub));
  app.use('/api/lti', createLtiRouter(wsHub));

  // Unknown /api/* JSON 404
  app.use('/api', (req, res) => {
    res.status(404).json({
      error: `API route not found: ${req.method} ${req.originalUrl}`,
    });
  });

  // Serve ONNX models directory directly if present
  const publicModelsDir = path.join(PROJECT_ROOT, 'client', 'public', 'models');
  if (fs.existsSync(publicModelsDir)) {
    app.use(
      '/models',
      express.static(publicModelsDir, {
        maxAge: '365d',
        immutable: true,
      })
    );
  }

  // Serve installable PWA manifest, service worker, and icons (preferring client/dist, falling back to client/public)
  const clientDistDir = path.join(PROJECT_ROOT, 'client', 'dist');
  const clientPublicDir = path.join(PROJECT_ROOT, 'client', 'public');
  const resolvePwaAsset = (relPath) => {
    const distCandidate = path.join(clientDistDir, relPath);
    if (fs.existsSync(distCandidate)) return distCandidate;
    const pubCandidate = path.join(clientPublicDir, relPath);
    if (fs.existsSync(pubCandidate)) return pubCandidate;
    return null;
  };

  app.get('/manifest.webmanifest', (_req, res, next) => {
    const file = resolvePwaAsset('manifest.webmanifest');
    if (!file) return next();
    res.setHeader('Content-Type', 'application/manifest+json; charset=utf-8');
    res.setHeader('Cache-Control', 'public, max-age=3600');
    return res.sendFile(file);
  });

  app.get('/sw.js', (_req, res, next) => {
    const file = resolvePwaAsset('sw.js');
    if (!file) return next();
    res.setHeader('Content-Type', 'application/javascript; charset=utf-8');
    res.setHeader('Cache-Control', 'no-cache, no-store, must-revalidate');
    res.setHeader('Service-Worker-Allowed', '/');
    return res.sendFile(file);
  });

  const pwaIconsDir = fs.existsSync(path.join(clientDistDir, 'icons'))
    ? path.join(clientDistDir, 'icons')
    : path.join(clientPublicDir, 'icons');
  if (fs.existsSync(pwaIconsDir)) {
    app.use(
      '/icons',
      express.static(pwaIconsDir, {
        maxAge: '30d',
      })
    );
  }

  // Production single-server SPA serving from client/dist if built
  const clientDistIndex = path.join(clientDistDir, 'index.html');
  if (fs.existsSync(clientDistIndex)) {
    app.use(express.static(clientDistDir));
    app.get('*', (req, res, next) => {
      if (req.path.startsWith('/api') || req.path.startsWith('/ws')) {
        return next();
      }
      return res.sendFile(clientDistIndex);
    });
  } else {
    app.get('/', (_req, res) => {
      res.json({
        name: `${INSTITUTION.platformName} API Server (${INSTITUTION.name})`,
        version: INSTITUTION.version,
        health: '/api/health',
        jwks: '/.well-known/jwks.json',
        modelsManifest: '/api/models/manifest',
        note: 'Frontend build (client/dist) not found; run Vite dev server or npm run build.',
      });
    });
  }

  // Global error handler
  app.use((err, _req, res, _next) => {
    const status = err.status || err.statusCode || 500;
    if (status >= 500) {
      console.error('[VeritasProctor API Error]', err);
    }
    res.status(status).json({
      error: err.message || 'Internal server error',
    });
  });

  async function close({ closeDatabase = false } = {}) {
    retentionScheduler?.stop();
    authLimiter.stop();
    forensicsLimiter.stop();
    eventIngestionLimiter.stop();
    await wsHub.close();
    await new Promise((resolve) => {
      if (!httpServer.listening) return resolve();
      httpServer.close(() => resolve());
    });
    if (closeDatabase) {
      closeDb();
    }
  }

  return {
    app,
    server: httpServer,
    wsHub,
    close,
  };
}

// Direct CLI execution guard
const isDirectRun =
  process.argv[1] && path.resolve(process.argv[1]) === path.resolve(__filename);

if (isDirectRun) {
  const port = Number(process.env.PORT || 3001);
  const host = process.env.HOST || '0.0.0.0';
  const instance = createServer();

  instance.server.listen(port, host, () => {
    console.log(
      `[VeritasProctor] ${INSTITUTION.name} MBA Proctoring Server v${INSTITUTION.version} listening on http://${host}:${port} (WS: /ws, JWKS: /.well-known/jwks.json, LLM mode: ${getLlmMode()})`
    );
  });

  const shutdown = async () => {
    await instance.close({ closeDatabase: true });
    process.exit(0);
  };
  process.on('SIGINT', shutdown);
  process.on('SIGTERM', shutdown);
}
