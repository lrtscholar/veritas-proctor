import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { DatabaseSync } from 'node:sqlite';
import {
  ACCOMMODATION_PRESETS,
  computeRiskLevel,
  STRICTNESS_PROFILES,
} from '../shared/constants.js';
import {
  generateId,
  generatePairingCode,
  sha256Hex,
  hmacSha256Hex,
  timingSafeEqualStr,
} from './services/crypto.js';
import { computeSebBrowserExamKey } from './services/sebConfig.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DEFAULT_DB_PATH = path.join(__dirname, 'data', 'veritas.db');

let activeDb = null;
let activeDbPath = null;

function safeJsonParse(raw, fallback) {
  if (raw === null || raw === undefined || raw === '') return fallback;
  try {
    return JSON.parse(raw);
  } catch {
    return fallback;
  }
}

function hydrateUser(row) {
  if (!row) return null;
  return {
    id: row.id,
    email: row.email,
    name: row.name,
    role: row.role,
    studentIdCode: row.student_id_code || null,
    program: row.program || 'MBA',
    accommodations: safeJsonParse(row.accommodations_json, { preset: 'none' }),
    createdAt: row.created_at,
  };
}

function hydrateExam(row) {
  if (!row) return null;
  const questions = safeJsonParse(row.questions_json, []);
  const strictnessProfile = row.strictness_profile || 'standard_mba';
  return {
    id: row.id,
    code: row.code,
    title: row.title,
    course: row.course,
    instructor: row.instructor,
    durationMinutes: Number(row.duration_minutes),
    strictnessProfile,
    strictnessConfig:
      STRICTNESS_PROFILES[strictnessProfile] || STRICTNESS_PROFILES.standard_mba,
    requireCompanion: Boolean(row.require_companion),
    requireScreenShare: Boolean(row.require_screen_share),
    allowCalculator: Boolean(row.allow_calculator),
    allowScratchpad: Boolean(row.allow_scratchpad),
    sebBrowserKey: row.seb_browser_key || computeSebBrowserExamKey(row),
    questions,
    questionCount: questions.length,
    createdAt: row.created_at,
  };
}

function hydrateSession(row) {
  if (!row) return null;
  return {
    id: row.id,
    examId: row.exam_id,
    userId: row.user_id,
    pairingCode: row.pairing_code,
    status: row.status,
    onboarding: safeJsonParse(row.onboarding_json, {}),
    idPhotoData: row.id_photo_data || null,
    roomScanData: row.room_scan_data || null,
    deviceDiagnostics: safeJsonParse(row.device_diagnostics_json, {}),
    companionConnected: Boolean(row.companion_connected),
    companionStatus: safeJsonParse(row.companion_status_json, {}),
    trustScore: Number(row.trust_score ?? 100),
    riskLevel: row.risk_level || computeRiskLevel(Number(row.trust_score ?? 100)),
    riskBreakdown: safeJsonParse(row.risk_breakdown_json, {}),
    answers: safeJsonParse(row.answers_json, {}),
    questionTimings: safeJsonParse(row.question_timings_json, {}),
    scorePercent: row.score_percent === null || row.score_percent === undefined ? null : Number(row.score_percent),
    llmAdjudication: safeJsonParse(row.llm_adjudication_json, null),
    humanDisposition: row.human_disposition || 'pending',
    reviewerNotes: row.reviewer_notes || '',
    pausedAt: row.paused_at || null,
    accumulatedPauseMs: Number(row.accumulated_pause_ms ?? 0),
    breakCount: Number(row.break_count ?? 0),
    activeLeaseToken: row.active_lease_token || null,
    activeClientFingerprint: row.active_client_fingerprint || null,
    shuffleSeed: row.shuffle_seed || null,
    studentAppeal: safeJsonParse(row.student_appeal_json, null),
    behavioralTelemetry: safeJsonParse(row.behavioral_telemetry_json, null),
    rubricGrades: safeJsonParse(row.rubric_grades_json, {}),
    legalHold: Boolean(row.legal_hold),
    legalHoldReason: row.legal_hold_reason || null,
    startedAt: row.started_at || null,
    submittedAt: row.submitted_at || null,
    createdAt: row.created_at,
  };
}

function hydrateEvent(row) {
  if (!row) return null;
  return {
    id: row.id,
    sessionId: row.session_id,
    timestamp: row.timestamp,
    source: row.source,
    eventType: row.event_type,
    severity: row.severity,
    confidence: Number(row.confidence ?? 1.0),
    description: row.description || '',
    metadata: safeJsonParse(row.metadata_json, {}),
    snapshotData: row.snapshot_data || null,
    disposition: row.disposition || 'unreviewed',
    seqNum: Number(row.seq_num ?? 0),
    prevHash: row.prev_hash || null,
    eventHash: row.event_hash || null,
    signature: row.signature || null,
  };
}

function hydrateChatMessage(row) {
  if (!row) return null;
  return {
    id: row.id,
    sessionId: row.session_id,
    senderRole: row.sender_role,
    senderName: row.sender_name,
    message: row.message,
    createdAt: row.created_at,
  };
}

function hydrateMediaClip(row) {
  if (!row) return null;
  return {
    id: row.id,
    sessionId: row.session_id,
    clipType: row.clip_type,
    source: row.source,
    mimeType: row.mime_type,
    filePath: row.file_path,
    sizeBytes: Number(row.size_bytes ?? 0),
    durationSec: Number(row.duration_sec ?? 0),
    startOffsetSec: Number(row.start_offset_sec ?? 0),
    eventId: row.event_id || null,
    reason: row.reason || null,
    sha256Hash: row.sha256_hash,
    createdAt: row.created_at,
  };
}

function hydrateMediaAccessLog(row) {
  if (!row) return null;
  return {
    id: row.id,
    clipId: row.clip_id,
    sessionId: row.session_id,
    accessedBy: row.accessed_by,
    accessorRole: row.accessor_role,
    rangeHeader: row.range_header || null,
    ipHash: row.ip_hash || null,
    accessedAt: row.accessed_at,
  };
}

function hydrateGradebookAdjustment(row) {
  if (!row) return null;
  return {
    id: row.id,
    examId: row.exam_id,
    sessionId: row.session_id || null,
    adjustmentType: row.adjustment_type,
    payload: safeJsonParse(row.payload_json, {}),
    reason: row.reason || '',
    appliedBy: row.applied_by || 'Faculty',
    createdAt: row.created_at,
  };
}

function hydrateAiProctorLog(row) {
  if (!row) return null;
  return {
    id: row.id,
    sessionId: row.session_id,
    logType: row.log_type,
    provider: row.provider || 'local_expert_engine',
    model: row.model || 'local-edge-scene-v9',
    mode: row.mode || 'local_edge',
    triggerReason: row.trigger_reason || 'scheduled',
    inputSummary: row.input_summary || '',
    outputText: row.output_text || '',
    structured: safeJsonParse(row.structured_json, {}),
    riskDelta: Number(row.risk_delta ?? 0),
    anomalyDetected: Boolean(row.anomaly_detected),
    spokenGuidance: row.spoken_guidance || null,
    escalateToInstructor: Boolean(row.escalate_to_instructor),
    academicHintBlocked: Boolean(row.academic_hint_blocked),
    latencyMs: Number(row.latency_ms ?? 0),
    dualCameraUsed: Boolean(row.dual_camera_used),
    snapshotData: row.snapshot_data || null,
    createdAt: row.created_at,
  };
}

function computeGenesisHash(sessionId) {
  return sha256Hex(`GENESIS:${sessionId}`);
}

function computeEventHash({
  sessionId,
  seqNum,
  timestamp,
  source,
  eventType,
  severity,
  confidence,
  description,
  metadata,
  prevHash,
}) {
  return sha256Hex(
    JSON.stringify({
      sessionId,
      seqNum,
      timestamp,
      source,
      eventType,
      severity,
      confidence: Number(confidence),
      description,
      metadata,
      prevHash,
    })
  );
}

function ensureColumn(db, tableName, columnName, columnDef) {
  const columns = db.prepare(`PRAGMA table_info(${tableName})`).all();
  const exists = columns.some((c) => c.name === columnName);
  if (!exists) {
    db.exec(`ALTER TABLE ${tableName} ADD COLUMN ${columnName} ${columnDef};`);
  }
}

function backfillAuditChains(db) {
  const sessionsNeedingBackfill = db
    .prepare(
      `SELECT DISTINCT session_id
       FROM events
       WHERE event_hash IS NULL OR event_hash = '' OR signature IS NULL OR signature = '' OR seq_num <= 0`
    )
    .all();

  if (sessionsNeedingBackfill.length > 0) {
    const selectStmt = db.prepare(
      'SELECT * FROM events WHERE session_id = ? ORDER BY timestamp ASC, rowid ASC'
    );
    const updateStmt = db.prepare(
      'UPDATE events SET seq_num = ?, prev_hash = ?, event_hash = ?, signature = ? WHERE id = ?'
    );

    for (const { session_id: sid } of sessionsNeedingBackfill) {
      const rows = selectStmt.all(sid);
      let prevHash = computeGenesisHash(sid);
      let seqNum = 1;
      for (const row of rows) {
        const metadata = safeJsonParse(row.metadata_json, {});
        const eventHash = computeEventHash({
          sessionId: row.session_id,
          seqNum,
          timestamp: row.timestamp,
          source: row.source,
          eventType: row.event_type,
          severity: row.severity,
          confidence: Number(row.confidence ?? 1.0),
          description: row.description || '',
          metadata,
          prevHash,
        });
        const signature = hmacSha256Hex(eventHash);
        updateStmt.run(seqNum, prevHash, eventHash, signature, row.id);
        prevHash = eventHash;
        seqNum += 1;
      }
    }
  }

  // Ensure any pre-existing sessions also have a deterministic shuffle seed
  const sessionsWithoutSeed = db
    .prepare("SELECT id FROM sessions WHERE shuffle_seed IS NULL OR shuffle_seed = ''")
    .all();
  if (sessionsWithoutSeed.length > 0) {
    const seedUpdateStmt = db.prepare('UPDATE sessions SET shuffle_seed = ? WHERE id = ?');
    for (const { id: sid } of sessionsWithoutSeed) {
      seedUpdateStmt.run(sha256Hex(`SHUFFLE_SEED:${sid}`).slice(0, 32), sid);
    }
  }
}

function createSchema(db) {
  db.exec(`
    PRAGMA foreign_keys = ON;

    CREATE TABLE IF NOT EXISTS users (
      id TEXT PRIMARY KEY,
      email TEXT UNIQUE NOT NULL,
      name TEXT NOT NULL,
      role TEXT NOT NULL DEFAULT 'student',
      student_id_code TEXT,
      program TEXT NOT NULL DEFAULT 'MBA',
      accommodations_json TEXT NOT NULL DEFAULT '{}',
      created_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS exams (
      id TEXT PRIMARY KEY,
      code TEXT UNIQUE NOT NULL,
      title TEXT NOT NULL,
      course TEXT NOT NULL,
      instructor TEXT NOT NULL,
      duration_minutes INTEGER NOT NULL DEFAULT 60,
      strictness_profile TEXT NOT NULL DEFAULT 'standard_mba',
      require_companion INTEGER NOT NULL DEFAULT 1,
      require_screen_share INTEGER NOT NULL DEFAULT 0,
      allow_calculator INTEGER NOT NULL DEFAULT 1,
      allow_scratchpad INTEGER NOT NULL DEFAULT 1,
      seb_browser_key TEXT,
      questions_json TEXT NOT NULL DEFAULT '[]',
      created_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS sessions (
      id TEXT PRIMARY KEY,
      exam_id TEXT NOT NULL REFERENCES exams(id) ON DELETE CASCADE,
      user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
      pairing_code TEXT UNIQUE NOT NULL,
      status TEXT NOT NULL DEFAULT 'onboarding',
      onboarding_json TEXT NOT NULL DEFAULT '{}',
      id_photo_data TEXT,
      room_scan_data TEXT,
      device_diagnostics_json TEXT NOT NULL DEFAULT '{}',
      companion_connected INTEGER NOT NULL DEFAULT 0,
      companion_status_json TEXT NOT NULL DEFAULT '{}',
      trust_score REAL NOT NULL DEFAULT 100,
      risk_level TEXT NOT NULL DEFAULT 'LOW',
      risk_breakdown_json TEXT NOT NULL DEFAULT '{}',
      answers_json TEXT NOT NULL DEFAULT '{}',
      question_timings_json TEXT NOT NULL DEFAULT '{}',
      score_percent REAL,
      llm_adjudication_json TEXT,
      human_disposition TEXT NOT NULL DEFAULT 'pending',
      reviewer_notes TEXT NOT NULL DEFAULT '',
      paused_at TEXT,
      accumulated_pause_ms INTEGER NOT NULL DEFAULT 0,
      break_count INTEGER NOT NULL DEFAULT 0,
      active_lease_token TEXT,
      active_client_fingerprint TEXT,
      shuffle_seed TEXT,
      student_appeal_json TEXT,
      behavioral_telemetry_json TEXT,
      rubric_grades_json TEXT,
      legal_hold INTEGER NOT NULL DEFAULT 0,
      legal_hold_reason TEXT,
      started_at TEXT,
      submitted_at TEXT,
      created_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS events (
      id TEXT PRIMARY KEY,
      session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
      timestamp TEXT NOT NULL,
      source TEXT NOT NULL,
      event_type TEXT NOT NULL,
      severity TEXT NOT NULL DEFAULT 'info',
      confidence REAL NOT NULL DEFAULT 1.0,
      description TEXT NOT NULL DEFAULT '',
      metadata_json TEXT NOT NULL DEFAULT '{}',
      snapshot_data TEXT,
      disposition TEXT NOT NULL DEFAULT 'unreviewed',
      seq_num INTEGER NOT NULL DEFAULT 0,
      prev_hash TEXT,
      event_hash TEXT,
      signature TEXT
    );

    CREATE TABLE IF NOT EXISTS chat_messages (
      id TEXT PRIMARY KEY,
      session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
      sender_role TEXT NOT NULL,
      sender_name TEXT NOT NULL,
      message TEXT NOT NULL,
      created_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS settings (
      key TEXT PRIMARY KEY,
      value_json TEXT NOT NULL,
      updated_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS media_clips (
      id TEXT PRIMARY KEY,
      session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
      clip_type TEXT NOT NULL DEFAULT 'incident_clip',
      source TEXT NOT NULL DEFAULT 'primary_cam',
      mime_type TEXT NOT NULL DEFAULT 'video/webm',
      file_path TEXT NOT NULL,
      size_bytes INTEGER NOT NULL DEFAULT 0,
      duration_sec REAL NOT NULL DEFAULT 0,
      start_offset_sec REAL NOT NULL DEFAULT 0,
      event_id TEXT,
      reason TEXT,
      sha256_hash TEXT NOT NULL,
      created_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS media_access_logs (
      id TEXT PRIMARY KEY,
      clip_id TEXT NOT NULL,
      session_id TEXT NOT NULL,
      accessed_by TEXT NOT NULL,
      accessor_role TEXT NOT NULL,
      range_header TEXT,
      ip_hash TEXT,
      accessed_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS gradebook_adjustments (
      id TEXT PRIMARY KEY,
      exam_id TEXT NOT NULL,
      session_id TEXT,
      adjustment_type TEXT NOT NULL,
      payload_json TEXT NOT NULL DEFAULT '{}',
      reason TEXT NOT NULL DEFAULT '',
      applied_by TEXT NOT NULL DEFAULT 'Faculty',
      created_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS ai_proctor_logs (
      id TEXT PRIMARY KEY,
      session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
      log_type TEXT NOT NULL,
      provider TEXT NOT NULL DEFAULT 'local_expert_engine',
      model TEXT NOT NULL DEFAULT 'local-edge-scene-v9',
      mode TEXT NOT NULL DEFAULT 'local_edge',
      trigger_reason TEXT NOT NULL DEFAULT 'scheduled',
      input_summary TEXT NOT NULL DEFAULT '',
      output_text TEXT NOT NULL DEFAULT '',
      structured_json TEXT NOT NULL DEFAULT '{}',
      risk_delta REAL NOT NULL DEFAULT 0,
      anomaly_detected INTEGER NOT NULL DEFAULT 0,
      spoken_guidance TEXT,
      escalate_to_instructor INTEGER NOT NULL DEFAULT 0,
      academic_hint_blocked INTEGER NOT NULL DEFAULT 0,
      latency_ms INTEGER NOT NULL DEFAULT 0,
      dual_camera_used INTEGER NOT NULL DEFAULT 0,
      snapshot_data TEXT,
      created_at TEXT NOT NULL
    );
  `);

  // Idempotent v3.0 / v4.0 / v5.0 / v7.0 column migrations for pre-existing veritas.db instances
  ensureColumn(db, 'sessions', 'paused_at', 'TEXT');
  ensureColumn(db, 'sessions', 'accumulated_pause_ms', 'INTEGER NOT NULL DEFAULT 0');
  ensureColumn(db, 'sessions', 'break_count', 'INTEGER NOT NULL DEFAULT 0');
  ensureColumn(db, 'sessions', 'active_lease_token', 'TEXT');
  ensureColumn(db, 'sessions', 'active_client_fingerprint', 'TEXT');
  ensureColumn(db, 'sessions', 'shuffle_seed', 'TEXT');
  ensureColumn(db, 'sessions', 'student_appeal_json', 'TEXT');
  ensureColumn(db, 'sessions', 'behavioral_telemetry_json', 'TEXT');
  ensureColumn(db, 'sessions', 'rubric_grades_json', 'TEXT');
  ensureColumn(db, 'sessions', 'legal_hold', 'INTEGER NOT NULL DEFAULT 0');
  ensureColumn(db, 'sessions', 'legal_hold_reason', 'TEXT');

  ensureColumn(db, 'events', 'seq_num', 'INTEGER NOT NULL DEFAULT 0');
  ensureColumn(db, 'events', 'prev_hash', 'TEXT');
  ensureColumn(db, 'events', 'event_hash', 'TEXT');
  ensureColumn(db, 'events', 'signature', 'TEXT');

  db.exec(`
    CREATE INDEX IF NOT EXISTS idx_sessions_exam_id ON sessions(exam_id);
    CREATE INDEX IF NOT EXISTS idx_sessions_user_id ON sessions(user_id);
    CREATE INDEX IF NOT EXISTS idx_sessions_status ON sessions(status);
    CREATE INDEX IF NOT EXISTS idx_sessions_pairing_code ON sessions(pairing_code);
    CREATE INDEX IF NOT EXISTS idx_events_session_id ON events(session_id);
    CREATE INDEX IF NOT EXISTS idx_events_session_seq ON events(session_id, seq_num);
    CREATE INDEX IF NOT EXISTS idx_events_timestamp ON events(timestamp);
    CREATE INDEX IF NOT EXISTS idx_chat_session_id ON chat_messages(session_id);
    CREATE INDEX IF NOT EXISTS idx_media_clips_session_id ON media_clips(session_id);
    CREATE INDEX IF NOT EXISTS idx_media_clips_event_id ON media_clips(event_id);
    CREATE INDEX IF NOT EXISTS idx_media_access_logs_session_id ON media_access_logs(session_id);
    CREATE INDEX IF NOT EXISTS idx_media_access_logs_clip_id ON media_access_logs(clip_id);
    CREATE INDEX IF NOT EXISTS idx_media_access_logs_accessed_at ON media_access_logs(accessed_at);
    CREATE INDEX IF NOT EXISTS idx_gradebook_adj_exam_id ON gradebook_adjustments(exam_id);
    CREATE INDEX IF NOT EXISTS idx_gradebook_adj_session_id ON gradebook_adjustments(session_id);
    CREATE INDEX IF NOT EXISTS idx_gradebook_adj_type ON gradebook_adjustments(adjustment_type);
    CREATE INDEX IF NOT EXISTS idx_ai_proctor_logs_session_created ON ai_proctor_logs(session_id, created_at DESC);
    CREATE INDEX IF NOT EXISTS idx_ai_proctor_logs_session_type ON ai_proctor_logs(session_id, log_type);
  `);

  backfillAuditChains(db);
}

export function initDb(customPath) {
  const targetPath = customPath || process.env.VERITAS_DB_PATH || DEFAULT_DB_PATH;
  if (activeDb && activeDbPath === targetPath) {
    return activeDb;
  }

  if (activeDb) {
    try {
      activeDb.close();
    } catch {
      // ignore close errors on re-init
    }
    activeDb = null;
    activeDbPath = null;
  }

  if (targetPath !== ':memory:') {
    fs.mkdirSync(path.dirname(targetPath), { recursive: true });
  }

  const db = new DatabaseSync(targetPath);
  db.exec(`
    PRAGMA journal_mode = WAL;
    PRAGMA busy_timeout = 5000;
    PRAGMA synchronous = NORMAL;
    PRAGMA foreign_keys = ON;
  `);
  createSchema(db);

  activeDb = db;
  activeDbPath = targetPath;
  return activeDb;
}

export function getDb() {
  const desiredPath = process.env.VERITAS_DB_PATH || DEFAULT_DB_PATH;
  if (!activeDb || (process.env.VERITAS_DB_PATH && activeDbPath !== desiredPath)) {
    return initDb(desiredPath);
  }
  return activeDb;
}

export function closeDb() {
  if (activeDb) {
    try {
      activeDb.close();
    } catch {
      // ignore
    }
    activeDb = null;
    activeDbPath = null;
  }
}

/* ========================= USERS ========================= */

export function listUsers(roleFilter = null) {
  const db = getDb();
  const rows = roleFilter
    ? db.prepare('SELECT * FROM users WHERE role = ? ORDER BY role, name').all(roleFilter)
    : db.prepare('SELECT * FROM users ORDER BY role, name').all();
  return rows.map(hydrateUser);
}

export function getUserById(id) {
  const db = getDb();
  return hydrateUser(db.prepare('SELECT * FROM users WHERE id = ?').get(id));
}

export function getUserByEmail(email) {
  if (!email) return null;
  const db = getDb();
  return hydrateUser(
    db.prepare('SELECT * FROM users WHERE LOWER(email) = LOWER(?)').get(email.trim())
  );
}

export function getUserByStudentCode(studentCode) {
  if (!studentCode) return null;
  const db = getDb();
  return hydrateUser(
    db
      .prepare('SELECT * FROM users WHERE UPPER(student_id_code) = UPPER(?)')
      .get(studentCode.trim())
  );
}

export function upsertUser({
  id,
  email,
  name,
  role = 'student',
  studentIdCode = null,
  program = 'Southern College MBA',
  accommodations = { preset: 'none' },
  createdAt = new Date().toISOString(),
}) {
  const db = getDb();
  const existing = getUserByEmail(email);
  if (existing) {
    const mergedAcc =
      accommodations && Object.keys(accommodations).length > 0
        ? { ...existing.accommodations, ...accommodations }
        : existing.accommodations;
    db.prepare(
      `UPDATE users
       SET name = ?, role = ?, student_id_code = ?, program = ?, accommodations_json = ?
       WHERE id = ?`
    ).run(
      name || existing.name,
      role || existing.role,
      studentIdCode ?? existing.studentIdCode,
      program || existing.program,
      JSON.stringify(mergedAcc),
      existing.id
    );
    return getUserById(existing.id);
  }

  const newId = id || generateId('usr');
  const resolvedCode =
    studentIdCode ||
    (role === 'student'
      ? `MBA-2026-${Math.floor(1000 + Math.random() * 9000)}`
      : null);

  db.prepare(
    `INSERT INTO users (id, email, name, role, student_id_code, program, accommodations_json, created_at)
     VALUES (?, ?, ?, ?, ?, ?, ?, ?)`
  ).run(
    newId,
    email.trim().toLowerCase(),
    name || email.split('@')[0],
    role,
    resolvedCode,
    program,
    JSON.stringify(accommodations || { preset: 'none' }),
    createdAt
  );
  return getUserById(newId);
}

/* ========================= EXAMS ========================= */

export function listExams() {
  const db = getDb();
  const exams = db.prepare('SELECT * FROM exams ORDER BY created_at ASC, code ASC').all().map(hydrateExam);
  const statsRows = db
    .prepare(
      `SELECT
        exam_id,
        COUNT(*) AS total_sessions,
        SUM(CASE WHEN status IN ('in_progress', 'paused', 'on_break') THEN 1 ELSE 0 END) AS active_sessions,
        SUM(CASE WHEN status = 'submitted' THEN 1 ELSE 0 END) AS submitted_sessions,
        AVG(CASE WHEN score_percent IS NOT NULL THEN score_percent END) AS avg_score,
        AVG(trust_score) AS avg_trust_score
       FROM sessions
       GROUP BY exam_id`
    )
    .all();

  const statsMap = new Map(statsRows.map((r) => [r.exam_id, r]));
  return exams.map((exam) => {
    const s = statsMap.get(exam.id);
    return {
      ...exam,
      stats: {
        totalSessions: Number(s?.total_sessions || 0),
        activeSessions: Number(s?.active_sessions || 0),
        submittedSessions: Number(s?.submitted_sessions || 0),
        avgScore: s?.avg_score !== null && s?.avg_score !== undefined ? Number(Number(s.avg_score).toFixed(1)) : null,
        avgTrustScore:
          s?.avg_trust_score !== null && s?.avg_trust_score !== undefined
            ? Number(Number(s.avg_trust_score).toFixed(1))
            : null,
      },
    };
  });
}

export function getExamById(id) {
  const db = getDb();
  return hydrateExam(db.prepare('SELECT * FROM exams WHERE id = ?').get(id));
}

export function getExamByCode(code) {
  if (!code) return null;
  const db = getDb();
  return hydrateExam(
    db.prepare('SELECT * FROM exams WHERE UPPER(code) = UPPER(?)').get(code.trim())
  );
}

export function createExam(data) {
  const db = getDb();
  const id = data.id || generateId('exam');
  const strictnessProfile =
    data.strictnessProfile || data.strictness_profile || 'standard_mba';
  const preset =
    STRICTNESS_PROFILES[strictnessProfile] || STRICTNESS_PROFILES.standard_mba;

  const requireCompanion =
    data.requireCompanion ?? data.require_companion ?? preset.requireCompanion;
  const requireScreenShare =
    data.requireScreenShare ?? data.require_screen_share ?? preset.requireScreenShare;
  const allowCalculator = data.allowCalculator ?? data.allow_calculator ?? true;
  const allowScratchpad = data.allowScratchpad ?? data.allow_scratchpad ?? true;
  const questions = Array.isArray(data.questions) ? data.questions : [];
  const code = (data.code || `MBA-${Math.floor(600 + Math.random() * 99)}`).trim();

  const sebBrowserKey =
    data.sebBrowserKey ||
    data.seb_browser_key ||
    computeSebBrowserExamKey({
      id,
      code,
      strictnessProfile,
      requireCompanion,
      requireScreenShare,
    });

  db.prepare(
    `INSERT INTO exams (
      id, code, title, course, instructor, duration_minutes,
      strictness_profile, require_companion, require_screen_share,
      allow_calculator, allow_scratchpad, seb_browser_key, questions_json, created_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
  ).run(
    id,
    code,
    data.title,
    data.course || code,
    data.instructor || 'Southern College MBA Faculty',
    Number(data.durationMinutes ?? data.duration_minutes ?? 60),
    strictnessProfile,
    requireCompanion ? 1 : 0,
    requireScreenShare ? 1 : 0,
    allowCalculator ? 1 : 0,
    allowScratchpad ? 1 : 0,
    sebBrowserKey,
    JSON.stringify(questions),
    data.createdAt || new Date().toISOString()
  );

  return getExamById(id);
}

export function updateExam(id, patch) {
  const existing = getExamById(id);
  if (!existing) return null;

  const merged = {
    code: patch.code ?? existing.code,
    title: patch.title ?? existing.title,
    course: patch.course ?? existing.course,
    instructor: patch.instructor ?? existing.instructor,
    durationMinutes: Number(
      patch.durationMinutes ?? patch.duration_minutes ?? existing.durationMinutes
    ),
    strictnessProfile:
      patch.strictnessProfile ?? patch.strictness_profile ?? existing.strictnessProfile,
    requireCompanion:
      patch.requireCompanion ?? patch.require_companion ?? existing.requireCompanion,
    requireScreenShare:
      patch.requireScreenShare ?? patch.require_screen_share ?? existing.requireScreenShare,
    allowCalculator:
      patch.allowCalculator ?? patch.allow_calculator ?? existing.allowCalculator,
    allowScratchpad:
      patch.allowScratchpad ?? patch.allow_scratchpad ?? existing.allowScratchpad,
    questions: Array.isArray(patch.questions) ? patch.questions : existing.questions,
  };

  const sebBrowserKey =
    patch.sebBrowserKey ||
    patch.seb_browser_key ||
    computeSebBrowserExamKey({ id, ...merged });

  const db = getDb();
  db.prepare(
    `UPDATE exams
     SET code = ?, title = ?, course = ?, instructor = ?, duration_minutes = ?,
         strictness_profile = ?, require_companion = ?, require_screen_share = ?,
         allow_calculator = ?, allow_scratchpad = ?, seb_browser_key = ?, questions_json = ?
     WHERE id = ?`
  ).run(
    merged.code,
    merged.title,
    merged.course,
    merged.instructor,
    merged.durationMinutes,
    merged.strictnessProfile,
    merged.requireCompanion ? 1 : 0,
    merged.requireScreenShare ? 1 : 0,
    merged.allowCalculator ? 1 : 0,
    merged.allowScratchpad ? 1 : 0,
    sebBrowserKey,
    JSON.stringify(merged.questions),
    id
  );

  return getExamById(id);
}

/* ========================= SESSIONS ========================= */

export function generateUniquePairingCode() {
  const db = getDb();
  for (let attempt = 0; attempt < 25; attempt += 1) {
    const candidate = generatePairingCode(6);
    const exists = db
      .prepare('SELECT id FROM sessions WHERE pairing_code = ?')
      .get(candidate);
    if (!exists) return candidate;
  }
  return generatePairingCode(8);
}

export function createSession({
  id,
  examId,
  userId,
  pairingCode,
  status = 'onboarding',
  onboarding = {},
  idPhotoData = null,
  roomScanData = null,
  deviceDiagnostics = {},
  companionConnected = false,
  companionStatus = {},
  trustScore = 100,
  riskLevel,
  riskBreakdown = {},
  answers = {},
  questionTimings = {},
  scorePercent = null,
  llmAdjudication = null,
  humanDisposition = 'pending',
  reviewerNotes = '',
  pausedAt = null,
  accumulatedPauseMs = 0,
  breakCount = 0,
  activeLeaseToken = null,
  activeClientFingerprint = null,
  shuffleSeed = null,
  studentAppeal = null,
  behavioralTelemetry = null,
  rubricGrades = {},
  legalHold = false,
  legalHoldReason = null,
  startedAt = null,
  submittedAt = null,
  createdAt = new Date().toISOString(),
}) {
  const db = getDb();
  const sessionId = id || crypto.randomUUID();
  const code = (pairingCode || generateUniquePairingCode()).toUpperCase();
  const resolvedRisk = riskLevel || computeRiskLevel(trustScore);
  const resolvedShuffleSeed =
    shuffleSeed || crypto.randomBytes(16).toString('hex');

  db.prepare(
    `INSERT INTO sessions (
      id, exam_id, user_id, pairing_code, status, onboarding_json,
      id_photo_data, room_scan_data, device_diagnostics_json,
      companion_connected, companion_status_json, trust_score, risk_level,
      risk_breakdown_json, answers_json, question_timings_json,
      score_percent, llm_adjudication_json, human_disposition, reviewer_notes,
      paused_at, accumulated_pause_ms, break_count,
      active_lease_token, active_client_fingerprint, shuffle_seed,
      student_appeal_json, behavioral_telemetry_json, rubric_grades_json,
      legal_hold, legal_hold_reason,
      started_at, submitted_at, created_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
  ).run(
    sessionId,
    examId,
    userId,
    code,
    status,
    JSON.stringify(onboarding),
    idPhotoData,
    roomScanData,
    JSON.stringify(deviceDiagnostics),
    companionConnected ? 1 : 0,
    JSON.stringify(companionStatus),
    Number(trustScore),
    resolvedRisk,
    JSON.stringify(riskBreakdown),
    JSON.stringify(answers),
    JSON.stringify(questionTimings),
    scorePercent,
    llmAdjudication ? JSON.stringify(llmAdjudication) : null,
    humanDisposition,
    reviewerNotes,
    pausedAt,
    Math.max(0, Math.round(Number(accumulatedPauseMs || 0))),
    Math.max(0, Math.floor(Number(breakCount || 0))),
    activeLeaseToken,
    activeClientFingerprint,
    resolvedShuffleSeed,
    studentAppeal ? JSON.stringify(studentAppeal) : null,
    behavioralTelemetry ? JSON.stringify(behavioralTelemetry) : null,
    rubricGrades && Object.keys(rubricGrades).length > 0 ? JSON.stringify(rubricGrades) : null,
    legalHold ? 1 : 0,
    legalHoldReason || null,
    startedAt,
    submittedAt,
    createdAt
  );

  return getSessionById(sessionId);
}

export function getSessionById(id) {
  const db = getDb();
  return hydrateSession(db.prepare('SELECT * FROM sessions WHERE id = ?').get(id));
}

export function getSessionByPairingCode(pairingCode) {
  if (!pairingCode) return null;
  const db = getDb();
  return hydrateSession(
    db
      .prepare('SELECT * FROM sessions WHERE UPPER(pairing_code) = UPPER(?)')
      .get(pairingCode.trim())
  );
}

export function getSessionByPrefix(prefix, { studentCode } = {}) {
  if (!prefix) return null;
  const db = getDb();
  if (studentCode) {
    const exact = db
      .prepare(
        `SELECT s.* FROM sessions s
         JOIN users u ON u.id = s.user_id
         WHERE s.id LIKE ? AND UPPER(u.student_id_code) = UPPER(?)
         ORDER BY s.created_at DESC LIMIT 1`
      )
      .get(`${prefix}%`, studentCode);
    if (exact) return hydrateSession(exact);
  }
  return hydrateSession(
    db
      .prepare('SELECT * FROM sessions WHERE id LIKE ? ORDER BY created_at DESC LIMIT 1')
      .get(`${prefix}%`)
  );
}

export function listSessions({ status, examId, userId, riskLevel } = {}) {
  const db = getDb();
  const clauses = [];
  const params = [];

  if (status) {
    clauses.push('status = ?');
    params.push(status);
  }
  if (examId) {
    clauses.push('exam_id = ?');
    params.push(examId);
  }
  if (userId) {
    clauses.push('user_id = ?');
    params.push(userId);
  }
  if (riskLevel) {
    clauses.push('UPPER(risk_level) = UPPER(?)');
    params.push(riskLevel);
  }

  const where = clauses.length ? `WHERE ${clauses.join(' AND ')}` : '';
  const rows = db
    .prepare(`SELECT * FROM sessions ${where} ORDER BY created_at DESC`)
    .all(...params);
  return rows.map(hydrateSession);
}

export function updateSession(id, patch) {
  const existing = getSessionById(id);
  if (!existing) return null;

  const trustScore =
    patch.trustScore !== undefined
      ? Math.max(0, Math.min(100, Number(patch.trustScore)))
      : existing.trustScore;
  const riskLevel =
    patch.riskLevel ||
    (patch.trustScore !== undefined ? computeRiskLevel(trustScore) : existing.riskLevel);

  const merged = {
    status: patch.status ?? existing.status,
    onboarding:
      patch.onboarding !== undefined ? patch.onboarding : existing.onboarding,
    idPhotoData:
      patch.idPhotoData !== undefined ? patch.idPhotoData : existing.idPhotoData,
    roomScanData:
      patch.roomScanData !== undefined ? patch.roomScanData : existing.roomScanData,
    deviceDiagnostics:
      patch.deviceDiagnostics !== undefined
        ? patch.deviceDiagnostics
        : existing.deviceDiagnostics,
    companionConnected:
      patch.companionConnected !== undefined
        ? Boolean(patch.companionConnected)
        : existing.companionConnected,
    companionStatus:
      patch.companionStatus !== undefined
        ? patch.companionStatus
        : existing.companionStatus,
    trustScore,
    riskLevel,
    riskBreakdown:
      patch.riskBreakdown !== undefined
        ? patch.riskBreakdown
        : existing.riskBreakdown,
    answers: patch.answers !== undefined ? patch.answers : existing.answers,
    questionTimings:
      patch.questionTimings !== undefined
        ? patch.questionTimings
        : existing.questionTimings,
    scorePercent:
      patch.scorePercent !== undefined ? patch.scorePercent : existing.scorePercent,
    llmAdjudication:
      patch.llmAdjudication !== undefined
        ? patch.llmAdjudication
        : existing.llmAdjudication,
    humanDisposition:
      patch.humanDisposition ?? existing.humanDisposition,
    reviewerNotes:
      patch.reviewerNotes !== undefined ? patch.reviewerNotes : existing.reviewerNotes,
    pausedAt:
      patch.pausedAt !== undefined ? patch.pausedAt : existing.pausedAt,
    accumulatedPauseMs:
      patch.accumulatedPauseMs !== undefined
        ? Math.max(0, Math.round(Number(patch.accumulatedPauseMs)))
        : existing.accumulatedPauseMs,
    breakCount:
      patch.breakCount !== undefined
        ? Math.max(0, Math.floor(Number(patch.breakCount)))
        : existing.breakCount,
    activeLeaseToken:
      patch.activeLeaseToken !== undefined
        ? patch.activeLeaseToken
        : existing.activeLeaseToken,
    activeClientFingerprint:
      patch.activeClientFingerprint !== undefined
        ? patch.activeClientFingerprint
        : existing.activeClientFingerprint,
    shuffleSeed:
      patch.shuffleSeed !== undefined ? patch.shuffleSeed : existing.shuffleSeed,
    studentAppeal:
      patch.studentAppeal !== undefined
        ? patch.studentAppeal
        : existing.studentAppeal,
    behavioralTelemetry:
      patch.behavioralTelemetry !== undefined
        ? patch.behavioralTelemetry
        : existing.behavioralTelemetry,
    rubricGrades:
      patch.rubricGrades !== undefined
        ? patch.rubricGrades
        : existing.rubricGrades,
    legalHold:
      patch.legalHold !== undefined ? Boolean(patch.legalHold) : existing.legalHold,
    legalHoldReason:
      patch.legalHoldReason !== undefined
        ? patch.legalHoldReason
        : existing.legalHoldReason,
    startedAt: patch.startedAt !== undefined ? patch.startedAt : existing.startedAt,
    submittedAt:
      patch.submittedAt !== undefined ? patch.submittedAt : existing.submittedAt,
  };

  const db = getDb();
  db.prepare(
    `UPDATE sessions
     SET status = ?, onboarding_json = ?, id_photo_data = ?, room_scan_data = ?,
         device_diagnostics_json = ?, companion_connected = ?, companion_status_json = ?,
         trust_score = ?, risk_level = ?, risk_breakdown_json = ?, answers_json = ?,
         question_timings_json = ?, score_percent = ?, llm_adjudication_json = ?,
         human_disposition = ?, reviewer_notes = ?,
         paused_at = ?, accumulated_pause_ms = ?, break_count = ?,
         active_lease_token = ?, active_client_fingerprint = ?, shuffle_seed = ?,
         student_appeal_json = ?, behavioral_telemetry_json = ?, rubric_grades_json = ?,
         legal_hold = ?, legal_hold_reason = ?,
         started_at = ?, submitted_at = ?
     WHERE id = ?`
  ).run(
    merged.status,
    JSON.stringify(merged.onboarding),
    merged.idPhotoData,
    merged.roomScanData,
    JSON.stringify(merged.deviceDiagnostics),
    merged.companionConnected ? 1 : 0,
    JSON.stringify(merged.companionStatus),
    merged.trustScore,
    merged.riskLevel,
    JSON.stringify(merged.riskBreakdown),
    JSON.stringify(merged.answers),
    JSON.stringify(merged.questionTimings),
    merged.scorePercent,
    merged.llmAdjudication ? JSON.stringify(merged.llmAdjudication) : null,
    merged.humanDisposition,
    merged.reviewerNotes,
    merged.pausedAt,
    merged.accumulatedPauseMs,
    merged.breakCount,
    merged.activeLeaseToken,
    merged.activeClientFingerprint,
    merged.shuffleSeed,
    merged.studentAppeal ? JSON.stringify(merged.studentAppeal) : null,
    merged.behavioralTelemetry ? JSON.stringify(merged.behavioralTelemetry) : null,
    merged.rubricGrades && Object.keys(merged.rubricGrades).length > 0
      ? JSON.stringify(merged.rubricGrades)
      : null,
    merged.legalHold ? 1 : 0,
    merged.legalHoldReason || null,
    merged.startedAt,
    merged.submittedAt,
    id
  );

  return getSessionById(id);
}

export function countActiveSessions() {
  const db = getDb();
  const row = db
    .prepare("SELECT COUNT(*) AS count FROM sessions WHERE status IN ('in_progress', 'paused', 'on_break')")
    .get();
  return Number(row?.count || 0);
}

export function countAllSessions() {
  const db = getDb();
  const row = db.prepare('SELECT COUNT(*) AS count FROM sessions').get();
  return Number(row?.count || 0);
}

/* ==================== SERVER-AUTHORITATIVE EXAM CLOCK ==================== */

export function resolveSessionAccommodations(session, user) {
  const sessAcc = session?.onboarding?.accommodations;
  const userAcc = user?.accommodations;
  const presetKey =
    (typeof sessAcc === 'string' ? sessAcc : sessAcc?.preset || sessAcc?.id) ||
    (typeof userAcc === 'string' ? userAcc : userAcc?.preset || userAcc?.id) ||
    'none';
  const preset = ACCOMMODATION_PRESETS[presetKey] || ACCOMMODATION_PRESETS.none;
  return {
    ...preset,
    ...(typeof userAcc === 'object' && userAcc ? userAcc : {}),
    ...(typeof sessAcc === 'object' && sessAcc ? sessAcc : {}),
    preset: presetKey,
  };
}

/**
 * Server-authoritative examination clock calculator.
 * Accounts for accommodation extra-time multipliers AND ensures neither proctor pauses
 * nor approved ADA supervised breaks ever deduct a single second from candidate exam time.
 */
export function computeServerClock(session, exam, user, nowMs = Date.now()) {
  const accommodations = resolveSessionAccommodations(session, user);
  const rawMultiplier = Number(accommodations?.extraTimeMultiplier);
  const extraTimeMultiplier =
    Number.isFinite(rawMultiplier) && rawMultiplier > 0 ? rawMultiplier : 1.0;

  const baseDurationMinutes = Number(exam?.durationMinutes) || 60;
  const totalDurationSec = Math.round(baseDurationMinutes * 60 * extraTimeMultiplier);

  const storedPauseMs = Math.max(0, Number(session?.accumulatedPauseMs || 0));
  const currentlyPaused = Boolean(session?.pausedAt);
  const activePauseMs = currentlyPaused
    ? Math.max(0, nowMs - new Date(session.pausedAt).getTime())
    : 0;
  const totalPauseMs = storedPauseMs + activePauseMs;
  const accumulatedPauseSec = Math.round(totalPauseMs / 1000);

  let elapsedActiveSec = 0;
  let remainingSec = totalDurationSec;

  if (session?.startedAt) {
    const startedMs = new Date(session.startedAt).getTime();
    const referenceEndMs =
      session.status === 'submitted' && session.submittedAt
        ? new Date(session.submittedAt).getTime()
        : nowMs;
    const rawElapsedMs = Math.max(0, referenceEndMs - startedMs);
    const activeElapsedMs = Math.max(0, rawElapsedMs - totalPauseMs);
    elapsedActiveSec = Math.floor(activeElapsedMs / 1000);
    remainingSec = Math.max(0, totalDurationSec - elapsedActiveSec);
  }

  return {
    serverNow: new Date(nowMs).toISOString(),
    totalDurationSec,
    extraTimeMultiplier,
    elapsedActiveSec,
    accumulatedPauseSec,
    accumulatedPauseMs: totalPauseMs,
    currentlyPaused,
    pausedAt: session?.pausedAt || null,
    remainingSec,
    expired: Boolean(session?.startedAt && remainingSec <= 0 && !session?.pausedAt),
  };
}

/* ========================= EVENTS & HASH-CHAINED AUDIT LEDGER ========================= */

export function createEvent({
  id,
  sessionId,
  timestamp = new Date().toISOString(),
  source,
  eventType,
  severity = 'info',
  confidence = 1.0,
  description = '',
  metadata = {},
  snapshotData = null,
  disposition = 'unreviewed',
}) {
  const db = getDb();
  const eventId = id || generateId('evt');
  const normSource = String(source || 'browser');
  const normEventType = String(eventType || 'telemetry_event');
  const normSeverity = String(severity || 'info');
  const normConfidence = Number(confidence);
  const normDescription = String(description ?? '');
  const normMetadata = safeJsonParse(JSON.stringify(metadata || {}), {});

  const prevRow = db
    .prepare(
      'SELECT seq_num, event_hash FROM events WHERE session_id = ? ORDER BY seq_num DESC, rowid DESC LIMIT 1'
    )
    .get(sessionId);

  const seqNum = prevRow ? Number(prevRow.seq_num || 0) + 1 : 1;
  const prevHash =
    prevRow && prevRow.event_hash ? prevRow.event_hash : computeGenesisHash(sessionId);

  const eventHash = computeEventHash({
    sessionId,
    seqNum,
    timestamp,
    source: normSource,
    eventType: normEventType,
    severity: normSeverity,
    confidence: normConfidence,
    description: normDescription,
    metadata: normMetadata,
    prevHash,
  });
  const signature = hmacSha256Hex(eventHash);

  db.prepare(
    `INSERT INTO events (
      id, session_id, timestamp, source, event_type, severity,
      confidence, description, metadata_json, snapshot_data, disposition,
      seq_num, prev_hash, event_hash, signature
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
  ).run(
    eventId,
    sessionId,
    timestamp,
    normSource,
    normEventType,
    normSeverity,
    normConfidence,
    normDescription,
    JSON.stringify(normMetadata),
    snapshotData,
    disposition,
    seqNum,
    prevHash,
    eventHash,
    signature
  );
  return getEventById(eventId);
}

/**
 * Cryptographically replays and verifies the full immutable hash-chained audit ledger
 * for a given exam session using constant-time SHA-256 and HMAC-SHA256 verification.
 */
export function verifySessionAuditChain(sessionId) {
  const db = getDb();
  const rows = db
    .prepare('SELECT * FROM events WHERE session_id = ? ORDER BY seq_num ASC, rowid ASC')
    .all(sessionId);

  const genesisHash = computeGenesisHash(sessionId);
  let expectedPrevHash = genesisHash;
  let expectedSeq = 1;
  let verifiedLinks = 0;
  const brokenLinks = [];

  for (const row of rows) {
    const ev = hydrateEvent(row);
    const reasons = [];

    if (ev.seqNum !== expectedSeq) {
      reasons.push('seq_num_mismatch');
    }
    if (!ev.prevHash || !timingSafeEqualStr(ev.prevHash, expectedPrevHash)) {
      reasons.push('prev_hash_mismatch');
    }

    const recomputedHash = computeEventHash({
      sessionId: ev.sessionId,
      seqNum: ev.seqNum,
      timestamp: ev.timestamp,
      source: ev.source,
      eventType: ev.eventType,
      severity: ev.severity,
      confidence: Number(ev.confidence),
      description: ev.description,
      metadata: ev.metadata,
      prevHash: ev.prevHash,
    });

    if (!ev.eventHash || !timingSafeEqualStr(ev.eventHash, recomputedHash)) {
      reasons.push('event_hash_mismatch');
    }

    const expectedSignature = hmacSha256Hex(recomputedHash);
    if (!ev.signature || !timingSafeEqualStr(ev.signature, expectedSignature)) {
      reasons.push('signature_mismatch');
    }

    if (reasons.length === 0) {
      verifiedLinks += 1;
    } else {
      brokenLinks.push({
        eventId: ev.id,
        seqNum: ev.seqNum,
        expectedSeq,
        reasons,
        storedPrevHash: ev.prevHash,
        expectedPrevHash,
        storedEventHash: ev.eventHash,
        recomputedEventHash: recomputedHash,
      });
    }

    expectedPrevHash = ev.eventHash || recomputedHash;
    expectedSeq += 1;
  }

  const headHash =
    rows.length > 0 ? rows[rows.length - 1].event_hash || null : genesisHash;

  return {
    valid: brokenLinks.length === 0,
    sessionId,
    totalEvents: rows.length,
    verifiedLinks,
    brokenLinks,
    genesisHash,
    headHash,
    checkedAt: new Date().toISOString(),
  };
}

export function getEventById(id) {
  const db = getDb();
  return hydrateEvent(db.prepare('SELECT * FROM events WHERE id = ?').get(id));
}

export function listSessionEvents(sessionId) {
  const db = getDb();
  return db
    .prepare('SELECT * FROM events WHERE session_id = ? ORDER BY timestamp ASC, seq_num ASC, rowid ASC')
    .all(sessionId)
    .map(hydrateEvent);
}

export function updateEventDisposition(eventId, disposition) {
  const db = getDb();
  const existing = getEventById(eventId);
  if (!existing) return null;
  db.prepare('UPDATE events SET disposition = ? WHERE id = ?').run(disposition, eventId);
  return getEventById(eventId);
}

export function getEventCountsBySession() {
  const db = getDb();
  const rows = db
    .prepare(
      `SELECT
        session_id,
        COUNT(*) AS total_events,
        SUM(CASE WHEN severity IN ('high', 'critical') AND disposition != 'dismissed_fp' THEN 1 ELSE 0 END) AS high_severity_count,
        SUM(CASE WHEN disposition = 'dismissed_fp' THEN 1 ELSE 0 END) AS dismissed_fp_count
       FROM events
       GROUP BY session_id`
    )
    .all();

  const map = new Map();
  for (const r of rows) {
    map.set(r.session_id, {
      totalEvents: Number(r.total_events || 0),
      highSeverityCount: Number(r.high_severity_count || 0),
      dismissedFpCount: Number(r.dismissed_fp_count || 0),
    });
  }
  return map;
}

/* ========================= CHAT MESSAGES ========================= */

export function addChatMessage({
  id,
  sessionId,
  senderRole,
  senderName,
  message,
  createdAt = new Date().toISOString(),
}) {
  const db = getDb();
  const msgId = id || generateId('msg');
  db.prepare(
    `INSERT INTO chat_messages (id, session_id, sender_role, sender_name, message, created_at)
     VALUES (?, ?, ?, ?, ?, ?)`
  ).run(msgId, sessionId, senderRole, senderName, message, createdAt);
  return hydrateChatMessage(
    db.prepare('SELECT * FROM chat_messages WHERE id = ?').get(msgId)
  );
}

export function listChatMessages(sessionId) {
  const db = getDb();
  return db
    .prepare('SELECT * FROM chat_messages WHERE session_id = ? ORDER BY created_at ASC')
    .all(sessionId)
    .map(hydrateChatMessage);
}

/* ========================= RECORDED EXAM MEDIA CLIPS ========================= */

export function createMediaClip({
  id,
  sessionId,
  clipType = 'incident_clip',
  source = 'primary_cam',
  mimeType = 'video/webm',
  filePath,
  sizeBytes = 0,
  durationSec = 0,
  startOffsetSec = 0,
  eventId = null,
  reason = null,
  sha256Hash,
  createdAt = new Date().toISOString(),
}) {
  const db = getDb();
  const clipId = id || generateId('clip');
  db.prepare(
    `INSERT INTO media_clips (
      id, session_id, clip_type, source, mime_type, file_path,
      size_bytes, duration_sec, start_offset_sec, event_id, reason, sha256_hash, created_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
  ).run(
    clipId,
    sessionId,
    String(clipType || 'incident_clip'),
    String(source || 'primary_cam'),
    String(mimeType || 'video/webm'),
    String(filePath),
    Math.max(0, Math.round(Number(sizeBytes || 0))),
    Math.max(0, Number(durationSec || 0)),
    Math.max(0, Number(startOffsetSec || 0)),
    eventId || null,
    reason || null,
    String(sha256Hash || ''),
    createdAt
  );
  return getMediaClipById(clipId);
}

export function listMediaClips(sessionId) {
  const db = getDb();
  return db
    .prepare(
      'SELECT * FROM media_clips WHERE session_id = ? ORDER BY start_offset_sec ASC, created_at ASC, rowid ASC'
    )
    .all(sessionId)
    .map(hydrateMediaClip);
}

export function getMediaClipById(clipId) {
  if (!clipId) return null;
  const db = getDb();
  return hydrateMediaClip(
    db.prepare('SELECT * FROM media_clips WHERE id = ?').get(String(clipId))
  );
}

export function getMediaClipCountsBySession() {
  const db = getDb();
  const rows = db
    .prepare('SELECT session_id, COUNT(*) AS clip_count FROM media_clips GROUP BY session_id')
    .all();
  const map = new Map();
  for (const r of rows) {
    map.set(r.session_id, Number(r.clip_count || 0));
  }
  return map;
}

export function listAllMediaClips() {
  const db = getDb();
  return db
    .prepare('SELECT * FROM media_clips ORDER BY created_at ASC, rowid ASC')
    .all()
    .map(hydrateMediaClip);
}

export function deleteMediaClip(clipId) {
  if (!clipId) return false;
  const db = getDb();
  const res = db
    .prepare('DELETE FROM media_clips WHERE id = ?')
    .run(String(clipId));
  return Number(res?.changes || 0) > 0;
}

export function createMediaAccessLog({
  id,
  clipId,
  sessionId,
  accessedBy = 'Proctor Reviewer',
  accessorRole = 'proctor',
  rangeHeader = null,
  ipHash = null,
  accessedAt = new Date().toISOString(),
}) {
  const db = getDb();
  const logId = id || generateId('mal');
  db.prepare(
    `INSERT INTO media_access_logs (
      id, clip_id, session_id, accessed_by, accessor_role, range_header, ip_hash, accessed_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)`
  ).run(
    logId,
    String(clipId),
    String(sessionId),
    String(accessedBy || 'Proctor Reviewer'),
    String(accessorRole || 'proctor'),
    rangeHeader ? String(rangeHeader) : null,
    ipHash ? String(ipHash) : null,
    accessedAt
  );
  return hydrateMediaAccessLog(
    db.prepare('SELECT * FROM media_access_logs WHERE id = ?').get(logId)
  );
}

export function listMediaAccessLogs(sessionId) {
  const db = getDb();
  return db
    .prepare(
      'SELECT * FROM media_access_logs WHERE session_id = ? ORDER BY accessed_at DESC, rowid DESC'
    )
    .all(String(sessionId))
    .map(hydrateMediaAccessLog);
}

/* ========================= GRADEBOOK ADJUSTMENTS ========================= */

export function createGradebookAdjustment({
  id,
  examId,
  sessionId = null,
  adjustmentType,
  payload = {},
  reason = '',
  appliedBy = 'Faculty',
  createdAt = new Date().toISOString(),
}) {
  const db = getDb();
  const adjId = id || generateId('gba');
  db.prepare(
    `INSERT INTO gradebook_adjustments (
      id, exam_id, session_id, adjustment_type, payload_json, reason, applied_by, created_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)`
  ).run(
    adjId,
    String(examId),
    sessionId ? String(sessionId) : null,
    String(adjustmentType),
    JSON.stringify(payload || {}),
    String(reason || ''),
    String(appliedBy || 'Faculty'),
    createdAt
  );
  return hydrateGradebookAdjustment(
    db.prepare('SELECT * FROM gradebook_adjustments WHERE id = ?').get(adjId)
  );
}

export function listGradebookAdjustments({ examId, sessionId, adjustmentType } = {}) {
  const db = getDb();
  const clauses = [];
  const params = [];

  if (examId) {
    clauses.push('exam_id = ?');
    params.push(String(examId));
  }
  if (sessionId) {
    clauses.push('session_id = ?');
    params.push(String(sessionId));
  }
  if (adjustmentType) {
    clauses.push('adjustment_type = ?');
    params.push(String(adjustmentType));
  }

  const where = clauses.length ? `WHERE ${clauses.join(' AND ')}` : '';
  return db
    .prepare(`SELECT * FROM gradebook_adjustments ${where} ORDER BY created_at ASC, rowid ASC`)
    .all(...params)
    .map(hydrateGradebookAdjustment);
}

export function deleteExamAdjustmentsByType(examId, adjustmentType) {
  const db = getDb();
  const res = db
    .prepare('DELETE FROM gradebook_adjustments WHERE exam_id = ? AND adjustment_type = ?')
    .run(String(examId), String(adjustmentType));
  return Number(res?.changes || 0);
}

/* ========================= PSYCHOMETRICS ========================= */

function median(values) {
  if (!values.length) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 0
    ? Number(((sorted[mid - 1] + sorted[mid]) / 2).toFixed(1))
    : Number(sorted[mid].toFixed(1));
}

function standardDeviation(values) {
  if (values.length < 2) return 0;
  const mean = values.reduce((a, b) => a + b, 0) / values.length;
  const variance =
    values.reduce((sum, v) => sum + (v - mean) ** 2, 0) / values.length;
  return Number(Math.sqrt(variance).toFixed(2));
}

function populationVariance(values) {
  if (!values || values.length < 2) return 0;
  const mean = values.reduce((a, b) => a + b, 0) / values.length;
  return values.reduce((sum, v) => sum + (v - mean) ** 2, 0) / values.length;
}

function pearsonCorrelation(xs, ys) {
  const n = Math.min(xs.length, ys.length);
  if (n < 2) return null;
  let sumX = 0;
  let sumY = 0;
  for (let i = 0; i < n; i += 1) {
    sumX += xs[i];
    sumY += ys[i];
  }
  const meanX = sumX / n;
  const meanY = sumY / n;
  let cov = 0;
  let varX = 0;
  let varY = 0;
  for (let i = 0; i < n; i += 1) {
    const dx = xs[i] - meanX;
    const dy = ys[i] - meanY;
    cov += dx * dy;
    varX += dx * dx;
    varY += dy * dy;
  }
  if (varX <= 1e-12 || varY <= 1e-12) {
    return 0;
  }
  const r = cov / Math.sqrt(varX * varY);
  return Number(Math.max(-1, Math.min(1, r)).toFixed(3));
}

function computeCronbachAlpha(itemColumns) {
  const k = itemColumns.length;
  if (k < 2) return null;
  const n = itemColumns[0]?.length || 0;
  if (n < 2) return null;

  const totals = new Array(n).fill(0);
  let sumItemVar = 0;
  for (let col = 0; col < k; col += 1) {
    const scores = itemColumns[col];
    sumItemVar += populationVariance(scores);
    for (let i = 0; i < n; i += 1) {
      totals[i] += scores[i];
    }
  }
  const totalVar = populationVariance(totals);
  if (totalVar <= 1e-12) return null;

  const rawAlpha = (k / (k - 1)) * (1 - sumItemVar / totalVar);
  return Number(Math.max(-1, Math.min(1, rawAlpha)).toFixed(3));
}

/**
 * Computes ExamSoft-parity & v7.0 institutional psychometric item analysis for an exam:
 * difficulty index (p-value), discrimination index (upper vs. lower group),
 * true Cronbach's Alpha (supporting binary MCQs + partial-credit spreadsheet/essay items),
 * corrected point-biserial correlation (r_pb), alpha-if-deleted, non-functioning distractors,
 * distractor efficiency %, distractor option distribution, median dwell timing, and KR-20 reliability.
 */
export function getExamPsychometrics(examId) {
  const exam = getExamById(examId);
  if (!exam) return null;

  const allSessions = listSessions({ examId });
  const gradedSessions = allSessions.filter(
    (s) => s.status === 'submitted' || Object.keys(s.answers || {}).length > 0
  );

  const allHaveMaxPoints =
    exam.questions.length > 0 && exam.questions.every((q) => Number(q?.maxPoints) > 0);

  // Score each session consistently across MCQ, spreadsheet, and rubric-graded essay items
  const scoredRecords = gradedSessions.map((s) => {
    const mergedRubricGrades = {
      ...(s.onboarding?.rubricGrades || {}),
      ...(s.rubricGrades || {}),
    };
    const grading = gradeExamSession({
      exam,
      answers: s.answers || {},
      questionTimings: s.questionTimings || {},
      rubricGrades: mergedRubricGrades,
    });
    const breakdownById = new Map(
      grading.questionBreakdown.map((item) => [item.questionId, item])
    );

    let binaryCorrect = 0;
    let totalWeightedScore = 0;
    const itemCorrectness = {};
    const itemFraction = {};
    const itemScore = {};

    for (const q of exam.questions) {
      const qType = String(q?.type || 'mcq').toLowerCase();
      const weight = allHaveMaxPoints ? Number(q.maxPoints) : 1;
      const b = breakdownById.get(q.id);

      if (qType === 'spreadsheet') {
        const frac = Number(b?.fractionCorrect ?? 0);
        const isRight = Boolean(b?.isCorrect);
        if (isRight) binaryCorrect += 1;
        itemCorrectness[q.id] = isRight ? 1 : 0;
        itemFraction[q.id] = frac;
        itemScore[q.id] = frac * weight;
        totalWeightedScore += frac * weight;
      } else if (qType === 'essay') {
        if (b && !b.pendingManualReview && b.maxPoints > 0 && b.earnedPoints !== null) {
          const frac = Math.max(0, Math.min(1, Number(b.earnedPoints) / Number(b.maxPoints)));
          const isRight = Boolean(b.isCorrect);
          if (isRight) binaryCorrect += 1;
          itemCorrectness[q.id] = isRight ? 1 : 0;
          itemFraction[q.id] = frac;
          itemScore[q.id] = frac * weight;
          totalWeightedScore += frac * weight;
        } else {
          itemCorrectness[q.id] = 0;
          itemFraction[q.id] = null;
          itemScore[q.id] = null;
        }
      } else {
        const selected = s.answers?.[q.id];
        const isRight = selected !== undefined && Number(selected) === Number(q.correctIndex);
        if (isRight) binaryCorrect += 1;
        itemCorrectness[q.id] = isRight ? 1 : 0;
        itemFraction[q.id] = isRight ? 1 : 0;
        itemScore[q.id] = isRight ? weight : 0;
        totalWeightedScore += isRight ? weight : 0;
      }
    }

    const pct =
      s.scorePercent !== null && s.scorePercent !== undefined
        ? s.scorePercent
        : grading.scorePercent;
    const durationSec =
      s.startedAt && s.submittedAt
        ? Math.max(1, Math.round((new Date(s.submittedAt) - new Date(s.startedAt)) / 1000))
        : null;
    return {
      session: s,
      totalCorrect: binaryCorrect,
      totalWeightedScore,
      scorePercent: pct,
      itemCorrectness,
      itemFraction,
      itemScore,
      durationSec,
    };
  });

  // Build general partial-credit Cronbach's Alpha item-score columns for all graded items
  const includedQuestionIds = exam.questions
    .filter((q) => scoredRecords.some((r) => r.itemScore[q.id] !== null))
    .map((q) => q.id);
  const includedColIndexById = new Map(
    includedQuestionIds.map((qid, colIdx) => [qid, colIdx])
  );
  const includedColumns = includedQuestionIds.map((qid) =>
    scoredRecords.map((r) => (r.itemScore[qid] !== null ? r.itemScore[qid] : 0))
  );
  const includedTotals = scoredRecords.map((_, recIdx) => {
    let sum = 0;
    for (let col = 0; col < includedColumns.length; col += 1) {
      sum += includedColumns[col][recIdx];
    }
    return sum;
  });

  const cronbachAlpha = computeCronbachAlpha(includedColumns);

  const sortedByScore = [...scoredRecords].sort(
    (a, b) => b.totalWeightedScore - a.totalWeightedScore || b.totalCorrect - a.totalCorrect
  );
  const groupSize = Math.max(1, Math.ceil(sortedByScore.length * 0.35));
  const upperGroup = sortedByScore.slice(0, groupSize);
  const lowerGroup = sortedByScore.slice(-groupSize);

  const optionLabels = ['A', 'B', 'C', 'D', 'E'];
  let sumPq = 0;

  const items = exam.questions.map((q, idx) => {
    const qType = String(q?.type || 'mcq').toLowerCase();
    const attempts = scoredRecords.filter((r) => r.session.answers?.[q.id] !== undefined);
    const attemptCount = attempts.length;
    const correctCount = attempts.filter((r) => r.itemCorrectness[q.id] === 1).length;

    let pValue = null;
    if (qType === 'mcq') {
      pValue = attemptCount > 0 ? Number((correctCount / attemptCount).toFixed(2)) : null;
    } else {
      const gradedAttempts = attempts.filter((r) => r.itemFraction[q.id] !== null);
      if (gradedAttempts.length > 0) {
        const meanFrac =
          gradedAttempts.reduce((sum, r) => sum + Number(r.itemFraction[q.id] || 0), 0) /
          gradedAttempts.length;
        pValue = Number(meanFrac.toFixed(2));
      }
    }

    if (pValue !== null) {
      sumPq += pValue * (1 - pValue);
    }

    // Upper-lower discrimination index D = p_upper - p_lower
    let discriminationIndex = null;
    if (sortedByScore.length >= 2) {
      const pUpper =
        upperGroup.reduce((sum, r) => sum + Number(r.itemFraction[q.id] ?? 0), 0) /
        upperGroup.length;
      const pLower =
        lowerGroup.reduce((sum, r) => sum + Number(r.itemFraction[q.id] ?? 0), 0) /
        lowerGroup.length;
      discriminationIndex = Number((pUpper - pLower).toFixed(2));
    }

    // Corrected point-biserial correlation r_pb (item score vs total exam score minus item)
    const colIdx = includedColIndexById.get(q.id);
    let pointBiserial = null;
    if (
      colIdx !== undefined &&
      includedColumns.length >= 2 &&
      scoredRecords.length >= 2
    ) {
      const xs = includedColumns[colIdx];
      const ys = scoredRecords.map((_, recIdx) => includedTotals[recIdx] - xs[recIdx]);
      pointBiserial = pearsonCorrelation(xs, ys);
    }

    // Cronbach's Alpha if this question were dropped
    let alphaIfDeleted = null;
    if (
      colIdx !== undefined &&
      includedColumns.length >= 3 &&
      scoredRecords.length >= 2
    ) {
      const remainingColumns = includedColumns.filter((_, idxCol) => idxCol !== colIdx);
      alphaIfDeleted = computeCronbachAlpha(remainingColumns);
    }

    const optionDistribution = (q.options || []).map((optText, optIdx) => {
      const count = attempts.filter(
        (r) => Number(r.session.answers?.[q.id]) === optIdx
      ).length;
      const percent =
        attemptCount > 0 ? Number(((count / attemptCount) * 100).toFixed(1)) : 0;
      return {
        optionIndex: optIdx,
        label: optionLabels[optIdx] || String(optIdx + 1),
        textPreview: String(optText).slice(0, 72),
        count,
        percent,
        isCorrect: optIdx === Number(q.correctIndex),
      };
    });

    // Distractor analysis: non-functioning distractors (< 5% selected when attempts >= 3) & efficiency %
    const distractors = optionDistribution.filter((o) => !o.isCorrect);
    const nonFunctioningDistractors =
      distractors.length > 0 && attemptCount >= 3
        ? distractors.filter((o) => o.percent < 5).map((o) => o.label)
        : [];
    const functioningDistractorCount = distractors.filter((o) => o.percent >= 5).length;
    const distractorEfficiencyPct =
      distractors.length > 0 && attemptCount > 0
        ? Number(((functioningDistractorCount / distractors.length) * 100).toFixed(1))
        : null;

    const timings = scoredRecords
      .map((r) => Number(r.session.questionTimings?.[q.id]))
      .filter((t) => Number.isFinite(t) && t > 0);
    const medianTimeMs = median(timings);
    const meanTimeMs = timings.length
      ? Math.round(timings.reduce((a, b) => a + b, 0) / timings.length)
      : null;

    const rapidCount = timings.filter((t) => t < 4000).length;
    const rapidAnswerRate = timings.length
      ? Number(((rapidCount / timings.length) * 100).toFixed(1))
      : 0;

    let psychometricQuality = 'Insufficient Sample';
    if (attemptCount > 0 && pValue !== null) {
      if (pValue < 0.3) {
        psychometricQuality = 'Too Difficult';
      } else if (discriminationIndex !== null && discriminationIndex < 0) {
        psychometricQuality = 'Review Key / Distractors';
      } else if (
        pValue >= 0.35 &&
        pValue <= 0.85 &&
        (discriminationIndex === null || discriminationIndex >= 0.2)
      ) {
        psychometricQuality = 'Excellent';
      } else {
        psychometricQuality = 'Good';
      }
    }

    return {
      questionId: q.id,
      index: idx + 1,
      type: qType,
      topic: q.topic || 'MBA Core Concept',
      difficultyTag: q.difficulty || 'medium',
      stemPreview: String(q.stem || '').slice(0, 110),
      correctIndex: q.correctIndex,
      attempts: attemptCount,
      correctCount,
      pValue,
      discriminationIndex,
      pointBiserial,
      alphaIfDeleted,
      nonFunctioningDistractors,
      distractorEfficiencyPct,
      optionDistribution,
      medianTimeMs,
      meanTimeMs,
      rapidAnswerRate,
      psychometricQuality,
    };
  });

  const scores = scoredRecords.map((r) => r.scorePercent);
  const rawTotals = scoredRecords.map((r) => r.totalCorrect);
  const rawVariance =
    rawTotals.length >= 2
      ? (() => {
          const m = rawTotals.reduce((a, b) => a + b, 0) / rawTotals.length;
          return rawTotals.reduce((s, v) => s + (v - m) ** 2, 0) / rawTotals.length;
        })()
      : 0;

  const k = exam.questions.length;
  let kr20Reliability = null;
  if (k > 1 && rawVariance > 0 && scoredRecords.length >= 2) {
    const rawKr20 = (k / (k - 1)) * (1 - sumPq / rawVariance);
    kr20Reliability = Number(Math.max(-1, Math.min(1, rawKr20)).toFixed(2));
  }

  const trustScores = scoredRecords.map((r) => r.session.trustScore);
  const completionSecs = scoredRecords
    .map((r) => r.durationSec)
    .filter((d) => d !== null);
  const flaggedCount = scoredRecords.filter(
    (r) =>
      r.session.riskLevel === 'HIGH' ||
      r.session.riskLevel === 'CRITICAL' ||
      r.session.humanDisposition === 'flagged_review' ||
      r.session.humanDisposition === 'confirmed_violation'
  ).length;

  return {
    exam: {
      id: exam.id,
      code: exam.code,
      title: exam.title,
      course: exam.course,
      instructor: exam.instructor,
      questionCount: exam.questions.length,
    },
    summary: {
      totalSubmissions: scoredRecords.length,
      meanScore: scores.length
        ? Number((scores.reduce((a, b) => a + b, 0) / scores.length).toFixed(1))
        : null,
      medianScore: median(scores),
      stdDevScore: standardDeviation(scores),
      kr20Reliability,
      cronbachAlpha,
      averageTrustScore: trustScores.length
        ? Number((trustScores.reduce((a, b) => a + b, 0) / trustScores.length).toFixed(1))
        : null,
      flaggedSessionRate: scoredRecords.length
        ? Number(((flaggedCount / scoredRecords.length) * 100).toFixed(1))
        : 0,
      medianCompletionSec: median(completionSecs),
    },
    items,
  };
}

/* ========================= SETTINGS ========================= */

export function getSetting(key, fallback = null) {
  if (!key) return fallback;
  const db = getDb();
  const row = db
    .prepare('SELECT value_json FROM settings WHERE key = ?')
    .get(String(key));
  if (!row || row.value_json === null || row.value_json === undefined) {
    return fallback;
  }
  return safeJsonParse(row.value_json, fallback);
}

export function setSetting(key, value) {
  if (!key) {
    throw new Error('Setting key is required.');
  }
  const db = getDb();
  const nowIso = new Date().toISOString();
  const serialized = JSON.stringify(value ?? null);
  db.prepare(
    `INSERT INTO settings (key, value_json, updated_at)
     VALUES (?, ?, ?)
     ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at`
  ).run(String(key), serialized, nowIso);
  return getSetting(key, null);
}

/* ==================== v9.0 LIVE AI PROCTOR & VOICE AUDIT LOGS ==================== */

export function createAiProctorLog(entry = {}) {
  const db = getDb();
  const id = entry.id || generateId('aip');
  const sessionId = entry.sessionId ?? entry.session_id;
  if (!sessionId) {
    throw new Error('sessionId is required to create an ai_proctor_logs entry.');
  }

  const logType = String(entry.logType ?? entry.log_type ?? 'scene_analysis').trim();
  const provider = String(entry.provider || 'local_expert_engine').trim();
  const model = String(entry.model || 'local-edge-scene-v9').trim();
  const mode = String(entry.mode || 'local_edge').trim();
  const triggerReason = String(
    entry.triggerReason ?? entry.trigger_reason ?? 'scheduled'
  ).trim();
  const inputSummary = String(entry.inputSummary ?? entry.input_summary ?? '');
  const outputText = String(entry.outputText ?? entry.output_text ?? '');

  const rawStructured = entry.structured ?? entry.structuredJson ?? entry.structured_json ?? {};
  const structuredSerialized =
    typeof rawStructured === 'string'
      ? rawStructured
      : JSON.stringify(rawStructured && typeof rawStructured === 'object' ? rawStructured : {});

  const rawRiskDelta = Number(entry.riskDelta ?? entry.risk_delta ?? 0);
  const riskDelta = Number.isFinite(rawRiskDelta) ? rawRiskDelta : 0;
  const anomalyDetected = entry.anomalyDetected ?? entry.anomaly_detected ? 1 : 0;
  const spokenGuidanceRaw = entry.spokenGuidance ?? entry.spoken_guidance ?? null;
  const spokenGuidance =
    spokenGuidanceRaw !== null && spokenGuidanceRaw !== undefined && String(spokenGuidanceRaw).trim()
      ? String(spokenGuidanceRaw).trim()
      : null;
  const escalateToInstructor =
    entry.escalateToInstructor ?? entry.escalate_to_instructor ? 1 : 0;
  const academicHintBlocked =
    entry.academicHintBlocked ?? entry.academic_hint_blocked ? 1 : 0;
  const rawLatency = Number(entry.latencyMs ?? entry.latency_ms ?? 0);
  const latencyMs = Number.isFinite(rawLatency) ? Math.max(0, Math.round(rawLatency)) : 0;
  const dualCameraUsed = entry.dualCameraUsed ?? entry.dual_camera_used ? 1 : 0;
  const snapshotData = entry.snapshotData ?? entry.snapshot_data ?? null;
  const createdAt = entry.createdAt ?? entry.created_at ?? new Date().toISOString();

  db.prepare(
    `INSERT INTO ai_proctor_logs (
      id, session_id, log_type, provider, model, mode, trigger_reason,
      input_summary, output_text, structured_json, risk_delta, anomaly_detected,
      spoken_guidance, escalate_to_instructor, academic_hint_blocked,
      latency_ms, dual_camera_used, snapshot_data, created_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
  ).run(
    id,
    sessionId,
    logType,
    provider,
    model,
    mode,
    triggerReason,
    inputSummary,
    outputText,
    structuredSerialized,
    riskDelta,
    anomalyDetected,
    spokenGuidance,
    escalateToInstructor,
    academicHintBlocked,
    latencyMs,
    dualCameraUsed,
    snapshotData,
    createdAt
  );

  return hydrateAiProctorLog(
    db.prepare('SELECT * FROM ai_proctor_logs WHERE id = ?').get(id)
  );
}

export function getAiProctorLogsBySession(
  sessionId,
  { limit = 50, logType = null } = {}
) {
  if (!sessionId) return [];
  const db = getDb();
  const safeLimit = Math.max(1, Math.min(500, Number(limit) || 50));
  const normLogType =
    typeof logType === 'string' && logType.trim() ? logType.trim() : null;

  const rows = normLogType
    ? db
        .prepare(
          `SELECT * FROM ai_proctor_logs
           WHERE session_id = ? AND log_type = ?
           ORDER BY created_at DESC, rowid DESC
           LIMIT ?`
        )
        .all(sessionId, normLogType, safeLimit)
    : db
        .prepare(
          `SELECT * FROM ai_proctor_logs
           WHERE session_id = ?
           ORDER BY created_at DESC, rowid DESC
           LIMIT ?`
        )
        .all(sessionId, safeLimit);

  return rows.map(hydrateAiProctorLog);
}

export function getAiProctorSummaryBySession(sessionId) {
  if (!sessionId) {
    return {
      totalLogs: 0,
      sceneSweeps: 0,
      anomaliesDetected: 0,
      voiceTurns: 0,
      spokenCoachings: 0,
      hintsBlocked: 0,
      escalations: 0,
      avgLatencyMs: 0,
      lastSceneAt: null,
    };
  }
  const db = getDb();
  const row = db
    .prepare(
      `SELECT
        COUNT(*) AS total_logs,
        SUM(CASE WHEN log_type = 'scene_analysis' THEN 1 ELSE 0 END) AS scene_sweeps,
        SUM(CASE WHEN anomaly_detected = 1 THEN 1 ELSE 0 END) AS anomalies_detected,
        SUM(CASE WHEN log_type = 'voice_turn' THEN 1 ELSE 0 END) AS voice_turns,
        SUM(CASE WHEN log_type IN ('spoken_coaching', 'proctor_speak') THEN 1 ELSE 0 END) AS spoken_coachings,
        SUM(CASE WHEN academic_hint_blocked = 1 THEN 1 ELSE 0 END) AS hints_blocked,
        SUM(CASE WHEN escalate_to_instructor = 1 THEN 1 ELSE 0 END) AS escalations,
        AVG(latency_ms) AS avg_latency_ms,
        MAX(CASE WHEN log_type = 'scene_analysis' THEN created_at END) AS last_scene_at
       FROM ai_proctor_logs
       WHERE session_id = ?`
    )
    .get(sessionId);

  return {
    totalLogs: Number(row?.total_logs || 0),
    sceneSweeps: Number(row?.scene_sweeps || 0),
    anomaliesDetected: Number(row?.anomalies_detected || 0),
    voiceTurns: Number(row?.voice_turns || 0),
    spokenCoachings: Number(row?.spoken_coachings || 0),
    hintsBlocked: Number(row?.hints_blocked || 0),
    escalations: Number(row?.escalations || 0),
    avgLatencyMs:
      row?.avg_latency_ms !== null && row?.avg_latency_ms !== undefined
        ? Math.round(Number(row.avg_latency_ms))
        : 0,
    lastSceneAt: row?.last_scene_at || null,
  };
}

/* ==================== MULTI-FORMAT SPREADSHEET & RUBRIC GRADING ==================== */

function parseNumericCellLiteral(raw) {
  if (typeof raw === 'number') return Number.isFinite(raw) ? raw : null;
  if (typeof raw !== 'string') return null;
  const cleaned = raw.trim().replace(/[$,%\s,]/g, '');
  if (!cleaned) return null;
  const num = Number(cleaned);
  return Number.isFinite(num) ? num : null;
}

function parseArithmeticExpression(expr) {
  const tokens = [];
  let i = 0;
  while (i < expr.length) {
    const ch = expr[i];
    if (/\s/.test(ch)) {
      i += 1;
      continue;
    }
    if ('+-*/()'.includes(ch)) {
      tokens.push(ch);
      i += 1;
      continue;
    }
    const numMatch = expr.slice(i).match(/^(?:\d+\.?\d*|\.\d+)/);
    if (numMatch) {
      tokens.push(Number(numMatch[0]));
      i += numMatch[0].length;
      continue;
    }
    return null;
  }

  let pos = 0;
  function parseAddSub() {
    let left = parseMulDiv();
    if (left === null) return null;
    while (pos < tokens.length && (tokens[pos] === '+' || tokens[pos] === '-')) {
      const op = tokens[pos++];
      const right = parseMulDiv();
      if (right === null) return null;
      left = op === '+' ? left + right : left - right;
    }
    return left;
  }

  function parseMulDiv() {
    let left = parseUnary();
    if (left === null) return null;
    while (pos < tokens.length && (tokens[pos] === '*' || tokens[pos] === '/')) {
      const op = tokens[pos++];
      const right = parseUnary();
      if (right === null) return null;
      if (op === '/') {
        if (right === 0) return null;
        left = left / right;
      } else {
        left = left * right;
      }
    }
    return left;
  }

  function parseUnary() {
    if (tokens[pos] === '+') {
      pos += 1;
      return parseUnary();
    }
    if (tokens[pos] === '-') {
      pos += 1;
      const val = parseUnary();
      return val === null ? null : -val;
    }
    return parsePrimary();
  }

  function parsePrimary() {
    const tok = tokens[pos];
    if (typeof tok === 'number') {
      pos += 1;
      return tok;
    }
    if (tok === '(') {
      pos += 1;
      const val = parseAddSub();
      if (val === null || tokens[pos] !== ')') return null;
      pos += 1;
      return val;
    }
    return null;
  }

  const result = parseAddSub();
  if (result === null || pos !== tokens.length || !Number.isFinite(result)) {
    return null;
  }
  return result;
}

/**
 * Safely evaluates spreadsheet cell formulas (e.g. =B1*0.25, =B2-B3, =SUM(B4:D4))
 * without eval/Function, merging any already-supplied finite computedValues.
 */
export function evaluateSpreadsheetGrid(spreadsheetSpec, cells = {}, suppliedComputed = {}) {
  const rows = Array.isArray(spreadsheetSpec?.rows) ? spreadsheetSpec.rows : [];
  const rawByKey = {};
  for (const row of rows) {
    const rowCells = Array.isArray(row.cells) ? row.cells : [];
    rowCells.forEach((defaultVal, colIdx) => {
      const key = `${row.id}:${colIdx}`;
      const override = cells && Object.prototype.hasOwnProperty.call(cells, key) ? cells[key] : undefined;
      rawByKey[key] = override !== undefined && override !== '' ? override : defaultVal;
    });
  }
  if (cells && typeof cells === 'object') {
    for (const [k, v] of Object.entries(cells)) {
      if (v !== undefined && v !== '') {
        rawByKey[k] = v;
      }
    }
  }

  const resolved = {};
  if (suppliedComputed && typeof suppliedComputed === 'object') {
    for (const [k, v] of Object.entries(suppliedComputed)) {
      const parsed = parseNumericCellLiteral(v);
      if (parsed !== null) {
        resolved[k] = parsed;
      }
    }
  }

  const colLetterToIdx = (letter) => letter.toUpperCase().charCodeAt(0) - 66; // B -> 0, C -> 1, D -> 2

  const evalCellByCoord = (colIdx, rowIdx, visiting) => {
    const row = rows[rowIdx];
    if (!row || colIdx < 0) return null;
    return evalKey(`${row.id}:${colIdx}`, visiting);
  };

  const evalKey = (key, visiting = new Set()) => {
    if (Object.prototype.hasOwnProperty.call(resolved, key)) {
      return resolved[key];
    }
    if (visiting.has(key)) return null;
    visiting.add(key);

    const raw = rawByKey[key];
    if (raw === null || raw === undefined || raw === '') {
      visiting.delete(key);
      return null;
    }

    if (typeof raw === 'number') {
      resolved[key] = Number.isFinite(raw) ? raw : null;
      visiting.delete(key);
      return resolved[key];
    }

    const str = String(raw).trim();
    if (!str.startsWith('=')) {
      const num = parseNumericCellLiteral(str);
      if (num !== null) resolved[key] = num;
      visiting.delete(key);
      return num;
    }

    let expr = str.slice(1).trim().toUpperCase();

    // Replace range/aggregate functions: SUM(...), AVERAGE(...), AVG(...), MIN(...), MAX(...)
    expr = expr.replace(/\b(SUM|AVERAGE|AVG|MIN|MAX)\(([^()]+)\)/g, (_match, fn, argStr) => {
      const values = [];
      for (const part of argStr.split(',')) {
        const trimmed = part.trim();
        const rangeMatch = trimmed.match(/^([B-Z])(\d+):([B-Z])(\d+)$/);
        if (rangeMatch) {
          const c1 = colLetterToIdx(rangeMatch[1]);
          const r1 = Number(rangeMatch[2]) - 1;
          const c2 = colLetterToIdx(rangeMatch[3]);
          const r2 = Number(rangeMatch[4]) - 1;
          for (let r = Math.min(r1, r2); r <= Math.max(r1, r2); r += 1) {
            for (let c = Math.min(c1, c2); c <= Math.max(c1, c2); c += 1) {
              const v = evalCellByCoord(c, r, visiting);
              if (v !== null) values.push(v);
            }
          }
        } else {
          const singleMatch = trimmed.match(/^([B-Z])(\d+)$/);
          if (singleMatch) {
            const v = evalCellByCoord(
              colLetterToIdx(singleMatch[1]),
              Number(singleMatch[2]) - 1,
              visiting
            );
            if (v !== null) values.push(v);
          } else {
            const lit = parseNumericCellLiteral(trimmed);
            if (lit !== null) values.push(lit);
          }
        }
      }
      if (values.length === 0) return '0';
      if (fn === 'SUM') return String(values.reduce((a, b) => a + b, 0));
      if (fn === 'AVERAGE' || fn === 'AVG') {
        return String(values.reduce((a, b) => a + b, 0) / values.length);
      }
      if (fn === 'MIN') return String(Math.min(...values));
      if (fn === 'MAX') return String(Math.max(...values));
      return '0';
    });

    // Replace individual cell references like B1, C2, D4
    let unresolved = false;
    expr = expr.replace(/\b([B-Z])(\d+)\b/g, (_match, colLetter, rowNumStr) => {
      const v = evalCellByCoord(colLetterToIdx(colLetter), Number(rowNumStr) - 1, visiting);
      if (v === null) {
        unresolved = true;
        return 'NaN';
      }
      return v < 0 ? `(${v})` : String(v);
    });

    const val = unresolved ? null : parseArithmeticExpression(expr);
    if (val !== null) {
      resolved[key] = Number(val.toFixed(6));
    }
    visiting.delete(key);
    return val !== null ? resolved[key] : null;
  };

  for (const key of Object.keys(rawByKey)) {
    evalKey(key);
  }

  return resolved;
}

/**
 * Unified multi-format MBA exam grader supporting:
 * - MCQ items (exact canonical index match, 100% backward compatible)
 * - Formula Financial Spreadsheet items (tolerance-checked expectedTargets fraction)
 * - Executive Case Essay items (pending manual review until faculty rubric grading)
 */
export function gradeExamSession({
  exam,
  answers = {},
  questionTimings = {},
  rubricGrades = {},
} = {}) {
  const questions = Array.isArray(exam?.questions) ? exam.questions : [];
  const allHaveMaxPoints =
    questions.length > 0 && questions.every((q) => Number(q?.maxPoints) > 0);

  let correctCount = 0;
  let autoGradedCount = 0;
  let pendingManualCount = 0;
  let earnedWeightTotal = 0;
  let gradedWeightTotal = 0;

  const questionBreakdown = questions.map((q, idx) => {
    const qType = String(q?.type || 'mcq').toLowerCase();
    const weight = allHaveMaxPoints ? Number(q.maxPoints) : 1;
    const dwellMs = Number(questionTimings?.[q.id] || 0);
    const rawAnswer = answers?.[q.id];

    if (qType === 'spreadsheet') {
      autoGradedCount += 1;
      const expectedTargets = q?.spreadsheetSpec?.expectedTargets || {};
      const targetKeys = Object.keys(expectedTargets);
      const ansObj =
        rawAnswer && typeof rawAnswer === 'object' ? rawAnswer : { cells: {}, computedValues: {} };
      const evaluatedValues = evaluateSpreadsheetGrid(
        q.spreadsheetSpec,
        ansObj.cells || ansObj.spreadsheetCells || {},
        ansObj.computedValues || ansObj.computed_values || {}
      );

      let matchedCells = 0;
      const cellResults = {};
      for (const key of targetKeys) {
        const target = expectedTargets[key];
        const expected = Number(target?.value);
        const tolerance = Number(target?.tolerance ?? 0.5);
        const actual =
          evaluatedValues[key] !== undefined && evaluatedValues[key] !== null
            ? Number(evaluatedValues[key])
            : null;
        const passed =
          actual !== null &&
          Number.isFinite(actual) &&
          Number.isFinite(expected) &&
          Math.abs(actual - expected) <= tolerance;
        if (passed) matchedCells += 1;
        cellResults[key] = {
          expected,
          actual,
          tolerance,
          passed,
          formula: (ansObj.cells || ansObj.spreadsheetCells || {})[key] ?? null,
        };
      }

      const fractionCorrect =
        targetKeys.length > 0 ? matchedCells / targetKeys.length : 0;
      const isCorrect = targetKeys.length > 0 && matchedCells === targetKeys.length;
      correctCount += fractionCorrect;
      earnedWeightTotal += fractionCorrect * weight;
      gradedWeightTotal += weight;

      return {
        questionId: q.id,
        index: idx + 1,
        type: 'spreadsheet',
        topic: q.topic || null,
        difficulty: q.difficulty || 'medium',
        matchedCells,
        totalTargets: targetKeys.length,
        fractionCorrect: Number(fractionCorrect.toFixed(4)),
        cellResults,
        isCorrect,
        earnedPoints: Number((fractionCorrect * (Number(q.maxPoints) || weight)).toFixed(2)),
        maxPoints: Number(q.maxPoints) || weight,
        pendingManualReview: false,
        dwellMs,
        explanation: q.explanation || '',
      };
    }

    if (qType === 'essay') {
      const ansObj =
        rawAnswer && typeof rawAnswer === 'object'
          ? rawAnswer
          : typeof rawAnswer === 'string'
          ? { type: 'essay', text: rawAnswer, wordCount: rawAnswer.trim() ? rawAnswer.trim().split(/\s+/).length : 0 }
          : null;
      const rubricGrade = rubricGrades?.[q.id] || null;
      const essayMaxPoints = Number(q.maxPoints) || 20;

      if (rubricGrade && Number.isFinite(Number(rubricGrade.awardedPoints))) {
        const maxPts = Number(rubricGrade.maxPoints) > 0 ? Number(rubricGrade.maxPoints) : essayMaxPoints;
        const awarded = Math.max(0, Math.min(maxPts, Number(rubricGrade.awardedPoints)));
        const fraction = maxPts > 0 ? awarded / maxPts : 0;
        correctCount += fraction;
        earnedWeightTotal += fraction * weight;
        gradedWeightTotal += weight;

        return {
          questionId: q.id,
          index: idx + 1,
          type: 'essay',
          topic: q.topic || null,
          difficulty: q.difficulty || 'medium',
          wordCount: Number(ansObj?.wordCount || 0),
          forensics: ansObj?.forensics || null,
          rubricGrade,
          isCorrect: fraction >= 0.7,
          earnedPoints: Number(awarded.toFixed(2)),
          maxPoints: maxPts,
          pendingManualReview: false,
          dwellMs,
          explanation: q.explanation || '',
        };
      }

      pendingManualCount += 1;
      return {
        questionId: q.id,
        index: idx + 1,
        type: 'essay',
        topic: q.topic || null,
        difficulty: q.difficulty || 'medium',
        wordCount: Number(ansObj?.wordCount || 0),
        forensics: ansObj?.forensics || null,
        rubricGrade: null,
        isCorrect: null,
        earnedPoints: null,
        maxPoints: essayMaxPoints,
        pendingManualReview: true,
        dwellMs,
        explanation: q.explanation || '',
      };
    }

    // Default: MCQ (100% backward compatible)
    autoGradedCount += 1;
    const selectedOption =
      rawAnswer !== undefined && rawAnswer !== null && typeof rawAnswer !== 'object'
        ? Number(rawAnswer)
        : null;
    const isCorrect =
      selectedOption !== null &&
      Number.isFinite(selectedOption) &&
      selectedOption === Number(q.correctIndex);
    if (isCorrect) {
      correctCount += 1;
      earnedWeightTotal += weight;
    }
    gradedWeightTotal += weight;

    return {
      questionId: q.id,
      index: idx + 1,
      type: 'mcq',
      topic: q.topic || null,
      difficulty: q.difficulty || 'medium',
      selectedOption: Number.isFinite(selectedOption) ? selectedOption : null,
      correctIndex: Number(q.correctIndex),
      isCorrect,
      earnedPoints: isCorrect ? Number(q.maxPoints) || weight : 0,
      maxPoints: Number(q.maxPoints) || weight,
      pendingManualReview: false,
      dwellMs,
      explanation: q.explanation || '',
    };
  });

  const totalQuestions = questions.length;
  const normalizedCorrectCount = Number.isInteger(correctCount)
    ? correctCount
    : Number(correctCount.toFixed(2));
  const scorePercent =
    gradedWeightTotal > 0
      ? Number(((earnedWeightTotal / gradedWeightTotal) * 100).toFixed(1))
      : 0;

  return {
    correctCount: normalizedCorrectCount,
    totalQuestions,
    autoGradedCount,
    pendingManualCount,
    scorePercent,
    questionBreakdown,
  };
}
