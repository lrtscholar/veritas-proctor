import fs from 'node:fs';
import {
  getSetting,
  setSetting,
  listAllMediaClips,
  getSessionById,
  deleteMediaClip,
  createEvent,
} from '../db.js';
import { resolveSafeClipPath } from '../routes/media.js';

export const RETENTION_POLICY_SETTING_KEY = 'retention_policy';

export const DEFAULT_RETENTION_POLICY = Object.freeze({
  clearedRetentionDays: 30,
  flaggedRetentionDays: 90,
  autoPurgeEnabled: true,
  autoHoldOnAppeal: true,
  euAiActArt5Compliant: true,
  emotionInferenceDisabled: true,
});

const MS_PER_DAY = 24 * 60 * 60 * 1000;
const MIN_RETENTION_DAYS = 1;
const MAX_RETENTION_DAYS = 3650;

const FLAGGED_DISPOSITIONS = new Set([
  'flagged_review',
  'confirmed_violation',
  'appeal_requested',
]);

const AUTO_HOLD_DISPOSITIONS = new Set([
  'appeal_requested',
  'confirmed_violation',
]);

function coerceRetentionDays(value, fallback) {
  if (value === undefined || value === null || value === '') {
    return fallback;
  }
  const num = Number(value);
  if (!Number.isFinite(num)) return fallback;
  return Math.max(MIN_RETENTION_DAYS, Math.min(MAX_RETENTION_DAYS, Math.round(num)));
}

function normalizePolicy(raw = {}) {
  const src = raw && typeof raw === 'object' ? raw : {};
  return {
    clearedRetentionDays: coerceRetentionDays(
      src.clearedRetentionDays ?? src.cleared_retention_days,
      DEFAULT_RETENTION_POLICY.clearedRetentionDays
    ),
    flaggedRetentionDays: coerceRetentionDays(
      src.flaggedRetentionDays ?? src.flagged_retention_days,
      DEFAULT_RETENTION_POLICY.flaggedRetentionDays
    ),
    autoPurgeEnabled:
      src.autoPurgeEnabled !== undefined
        ? Boolean(src.autoPurgeEnabled)
        : src.auto_purge_enabled !== undefined
        ? Boolean(src.auto_purge_enabled)
        : DEFAULT_RETENTION_POLICY.autoPurgeEnabled,
    autoHoldOnAppeal:
      src.autoHoldOnAppeal !== undefined
        ? Boolean(src.autoHoldOnAppeal)
        : src.auto_hold_on_appeal !== undefined
        ? Boolean(src.auto_hold_on_appeal)
        : DEFAULT_RETENTION_POLICY.autoHoldOnAppeal,
    euAiActArt5Compliant:
      src.euAiActArt5Compliant !== undefined
        ? Boolean(src.euAiActArt5Compliant)
        : src.eu_ai_act_art5_compliant !== undefined
        ? Boolean(src.eu_ai_act_art5_compliant)
        : DEFAULT_RETENTION_POLICY.euAiActArt5Compliant,
    emotionInferenceDisabled:
      src.emotionInferenceDisabled !== undefined
        ? Boolean(src.emotionInferenceDisabled)
        : src.emotion_inference_disabled !== undefined
        ? Boolean(src.emotion_inference_disabled)
        : DEFAULT_RETENTION_POLICY.emotionInferenceDisabled,
  };
}

/**
 * Returns the active Southern College institutional FERPA/GDPR media retention policy
 * persisted in SQLite `settings['retention_policy']`, falling back to compliant defaults.
 */
export function getRetentionPolicy() {
  const stored = getSetting(RETENTION_POLICY_SETTING_KEY, null);
  return normalizePolicy(stored || {});
}

/**
 * Validates and persists a partial update to `settings['retention_policy']`.
 */
export function setRetentionPolicy(patch = {}) {
  if (!patch || typeof patch !== 'object') {
    const err = new Error('Retention policy patch object is required.');
    err.status = 400;
    throw err;
  }

  const rawCleared = patch.clearedRetentionDays ?? patch.cleared_retention_days;
  if (rawCleared !== undefined) {
    const n = Number(rawCleared);
    if (!Number.isFinite(n) || n < MIN_RETENTION_DAYS || n > MAX_RETENTION_DAYS) {
      const err = new Error(
        `clearedRetentionDays must be a finite number between ${MIN_RETENTION_DAYS} and ${MAX_RETENTION_DAYS}.`
      );
      err.status = 400;
      throw err;
    }
  }

  const rawFlagged = patch.flaggedRetentionDays ?? patch.flagged_retention_days;
  if (rawFlagged !== undefined) {
    const n = Number(rawFlagged);
    if (!Number.isFinite(n) || n < MIN_RETENTION_DAYS || n > MAX_RETENTION_DAYS) {
      const err = new Error(
        `flaggedRetentionDays must be a finite number between ${MIN_RETENTION_DAYS} and ${MAX_RETENTION_DAYS}.`
      );
      err.status = 400;
      throw err;
    }
  }

  const current = getRetentionPolicy();
  const next = normalizePolicy({
    ...current,
    ...patch,
  });

  setSetting(RETENTION_POLICY_SETTING_KEY, next);
  return next;
}

function isFlaggedSession(session) {
  if (!session) return false;
  if (FLAGGED_DISPOSITIONS.has(session.humanDisposition)) return true;
  const risk = String(session.riskLevel || '').toUpperCase();
  if (risk === 'HIGH' || risk === 'CRITICAL') return true;
  if (session.status === 'terminated') return true;
  return false;
}

function resolveNowMs(rawNow) {
  if (typeof rawNow === 'number' && Number.isFinite(rawNow)) {
    return rawNow;
  }
  if (rawNow instanceof Date && Number.isFinite(rawNow.getTime())) {
    return rawNow.getTime();
  }
  if (typeof rawNow === 'string' && rawNow.trim()) {
    const parsed = Date.parse(rawNow);
    if (Number.isFinite(parsed)) return parsed;
  }
  return Date.now();
}

/**
 * Scans all recorded `media_clips` against the institutional FERPA/GDPR retention schedule
 * and Legal-Hold protections.
 *
 * - `dryRun: true`: evaluates every clip without modifying disk or SQLite.
 * - `dryRun: false`: safely unlinks expired unprotected files inside `server/data/recordings/`,
 *   removes their `media_clips` rows, and writes a hash-chained `retention_media_purged`
 *   audit event on each affected session.
 */
export function runRetentionSweep({
  dryRun = true,
  nowMs = Date.now(),
  actorName = 'FERPA Retention Governance Engine',
} = {}) {
  const effectiveNowMs = resolveNowMs(nowMs);
  const executedAt = new Date(effectiveNowMs).toISOString();
  const policy = getRetentionPolicy();
  const allClips = listAllMediaClips();

  const sessionCache = new Map();
  const eligibleClips = [];
  const protectedClips = [];
  let retainedWithinWindowCount = 0;

  for (const clip of allClips) {
    let session = sessionCache.get(clip.sessionId);
    if (session === undefined) {
      session = getSessionById(clip.sessionId);
      sessionCache.set(clip.sessionId, session);
    }

    const createdMs = clip.createdAt ? Date.parse(clip.createdAt) : effectiveNowMs;
    const safeCreatedMs = Number.isFinite(createdMs) ? createdMs : effectiveNowMs;
    const ageMs = Math.max(0, effectiveNowMs - safeCreatedMs);
    const ageDays = Number((ageMs / MS_PER_DAY).toFixed(2));

    const flagged = isFlaggedSession(session);
    const retentionDays = flagged
      ? policy.flaggedRetentionDays
      : policy.clearedRetentionDays;
    const expired = ageMs >= retentionDays * MS_PER_DAY;

    const explicitLegalHold = Boolean(session?.legalHold);
    const autoProtected =
      Boolean(policy.autoHoldOnAppeal) &&
      Boolean(session && AUTO_HOLD_DISPOSITIONS.has(session.humanDisposition));

    let protectionReason = null;
    if (explicitLegalHold) {
      protectionReason =
        session.legalHoldReason || 'Explicit institutional FERPA legal hold enabled';
    } else if (autoProtected) {
      protectionReason =
        session.humanDisposition === 'appeal_requested'
          ? 'Auto-protected during active candidate academic integrity appeal (autoHoldOnAppeal)'
          : 'Auto-protected for confirmed academic integrity violation dossier (autoHoldOnAppeal)';
    }

    const clipSummary = {
      clipId: clip.id,
      sessionId: clip.sessionId,
      clipType: clip.clipType,
      source: clip.source,
      sizeBytes: clip.sizeBytes,
      durationSec: clip.durationSec,
      filePath: clip.filePath,
      sha256Hash: clip.sha256Hash,
      createdAt: clip.createdAt,
      ageDays,
      retentionDays,
      retentionTier: flagged ? 'flagged' : 'cleared',
      humanDisposition: session?.humanDisposition || 'unknown',
      riskLevel: session?.riskLevel || 'UNKNOWN',
      legalHold: explicitLegalHold,
      autoProtected,
      protectionReason,
      expired,
    };

    if (explicitLegalHold || autoProtected) {
      protectedClips.push(clipSummary);
    } else if (expired) {
      eligibleClips.push(clipSummary);
    } else {
      retainedWithinWindowCount += 1;
    }
  }

  if (dryRun) {
    return {
      dryRun: true,
      executedAt,
      policy,
      evaluatedClips: allClips.length,
      eligibleForPurgeCount: eligibleClips.length,
      protectedByLegalHoldCount: protectedClips.length,
      retainedWithinWindowCount,
      purgedCount: 0,
      purgedBytes: 0,
      eligibleClips,
      protectedClips,
    };
  }

  const purgedClips = [];
  const purgedBySession = new Map();
  let purgedBytes = 0;

  for (const item of eligibleClips) {
    let fileUnlinked = false;
    const safePath = resolveSafeClipPath(item.filePath);
    if (safePath && fs.existsSync(safePath)) {
      try {
        const stat = fs.statSync(safePath);
        if (stat.isFile()) {
          fs.unlinkSync(safePath);
          fileUnlinked = true;
        }
      } catch {
        // If file cannot be unlinked, skip DB deletion to avoid orphaned file on disk
        continue;
      }
    }

    const dbDeleted = deleteMediaClip(item.clipId);
    if (dbDeleted || fileUnlinked) {
      const purgedEntry = {
        ...item,
        fileUnlinked,
        dbDeleted,
        purgedAt: executedAt,
      };
      purgedClips.push(purgedEntry);
      purgedBytes += Number(item.sizeBytes || 0);

      if (!purgedBySession.has(item.sessionId)) {
        purgedBySession.set(item.sessionId, []);
      }
      purgedBySession.get(item.sessionId).push(purgedEntry);
    }
  }

  const auditEvents = [];
  for (const [sessionId, sessionClips] of purgedBySession.entries()) {
    if (!getSessionById(sessionId)) continue;
    const sessionBytes = sessionClips.reduce((sum, c) => sum + Number(c.sizeBytes || 0), 0);
    const clipIds = sessionClips.map((c) => c.clipId);
    const auditEvent = createEvent({
      sessionId,
      timestamp: executedAt,
      source: 'proctor',
      eventType: 'retention_media_purged',
      severity: 'info',
      confidence: 1.0,
      description: `FERPA automated retention purge destroyed ${sessionClips.length} expired media clip(s) (${(sessionBytes / 1024).toFixed(1)} KB) under ${policy.clearedRetentionDays}d/${policy.flaggedRetentionDays}d schedule.`,
      metadata: {
        actorName,
        clipIds,
        purgedCount: sessionClips.length,
        purgedBytes: sessionBytes,
        clearedRetentionDays: policy.clearedRetentionDays,
        flaggedRetentionDays: policy.flaggedRetentionDays,
        autoHoldOnAppeal: policy.autoHoldOnAppeal,
        executedAt,
      },
    });
    auditEvents.push(auditEvent);
  }

  return {
    dryRun: false,
    executedAt,
    policy,
    evaluatedClips: allClips.length,
    eligibleForPurgeCount: eligibleClips.length,
    protectedByLegalHoldCount: protectedClips.length,
    retainedWithinWindowCount,
    purgedCount: purgedClips.length,
    purgedBytes,
    eligibleClips,
    protectedClips,
    purgedClips,
    auditEvents,
  };
}

/**
 * Optional unref'd background retention scheduler for long-running production servers.
 * Only executes live sweeps when `policy.autoPurgeEnabled === true`.
 */
export function startRetentionScheduler({ intervalMs = 6 * 60 * 60 * 1000 } = {}) {
  const safeInterval = Math.max(60_000, Number(intervalMs) || 6 * 60 * 60 * 1000);
  const timer = setInterval(() => {
    try {
      const policy = getRetentionPolicy();
      if (policy.autoPurgeEnabled) {
        runRetentionSweep({ dryRun: false, actorName: 'Scheduled FERPA Retention Daemon' });
      }
    } catch (err) {
      console.error('[VeritasProctor RetentionDaemon] Sweep error:', err);
    }
  }, safeInterval);
  if (typeof timer.unref === 'function') {
    timer.unref();
  }
  return {
    stop() {
      clearInterval(timer);
    },
  };
}
