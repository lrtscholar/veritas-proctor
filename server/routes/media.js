import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { Router } from 'express';
import {
  getSessionById,
  listSessionEvents,
  createEvent,
  createMediaClip,
  listMediaClips,
  getMediaClipById,
  createMediaAccessLog,
  listMediaAccessLogs,
} from '../db.js';
import { generateId, verifyToken, sha256Hex } from '../services/crypto.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const PROJECT_ROOT = path.resolve(__dirname, '..', '..');

export const RECORDINGS_DIR = path.resolve(__dirname, '..', 'data', 'recordings');

export const MAX_CLIP_BYTES = 12 * 1024 * 1024; // 12 MB
const VALID_CLIP_TYPES = new Set(['session_segment', 'incident_clip', 'room_scan']);
const VALID_SOURCES = new Set(['primary_cam', 'companion_cam']);

function sanitizePathSegment(value) {
  const cleaned = String(value || '')
    .trim()
    .replace(/[^a-zA-Z0-9_-]/g, '_');
  if (!cleaned || cleaned === '.' || cleaned === '..') {
    return null;
  }
  return cleaned;
}

function isStrictlyInsideDir(rootDir, targetPath) {
  const resolvedRoot = path.resolve(rootDir);
  const resolvedTarget = path.resolve(targetPath);
  const rel = path.relative(resolvedRoot, resolvedTarget);
  return Boolean(rel && !rel.startsWith('..') && !path.isAbsolute(rel));
}

/**
 * Resolves a stored media clip filePath safely and enforces strict containment
 * inside `server/data/recordings/` to prevent any path-traversal or symlink escape.
 */
export function resolveSafeClipPath(storedFilePath) {
  if (!storedFilePath || typeof storedFilePath !== 'string') {
    return null;
  }
  const trimmed = storedFilePath.trim();
  if (!trimmed || trimmed.includes('\0')) {
    return null;
  }

  let candidate;
  if (path.isAbsolute(trimmed)) {
    candidate = path.resolve(trimmed);
  } else {
    const normalizedPosix = trimmed.replace(/\\/g, '/').replace(/^\.\//, '');
    if (normalizedPosix.startsWith('server/data/recordings/')) {
      candidate = path.resolve(PROJECT_ROOT, normalizedPosix);
    } else {
      candidate = path.resolve(RECORDINGS_DIR, normalizedPosix);
    }
  }

  if (!isStrictlyInsideDir(RECORDINGS_DIR, candidate)) {
    return null;
  }

  // If the file exists on disk, also validate realpath against symlink escapes
  if (fs.existsSync(candidate)) {
    try {
      const realRoot = fs.existsSync(RECORDINGS_DIR)
        ? fs.realpathSync(RECORDINGS_DIR)
        : path.resolve(RECORDINGS_DIR);
      const realCandidate = fs.realpathSync(candidate);
      if (!isStrictlyInsideDir(realRoot, realCandidate)) {
        return null;
      }
      return realCandidate;
    } catch {
      return null;
    }
  }

  return candidate;
}

function resolveFileExtension(mimeType) {
  const lower = String(mimeType || '').toLowerCase();
  if (lower.includes('webm')) return '.webm';
  if (lower.includes('mp4')) return '.mp4';
  return '.bin';
}

function decodeBase64Payload(rawInput) {
  if (typeof rawInput !== 'string' || !rawInput.trim()) {
    return { ok: false, status: 400, error: 'dataBase64 must be a non-empty base64 string.' };
  }

  let inferredMime = null;
  let b64 = rawInput.trim();
  if (/^data:/i.test(b64)) {
    const markerIdx = b64.toLowerCase().indexOf(';base64,');
    if (markerIdx !== -1 && markerIdx < 256) {
      inferredMime = b64.slice(5, markerIdx).trim() || null;
      b64 = b64.slice(markerIdx + ';base64,'.length);
    }
  }

  // Strip whitespace/newlines safely
  b64 = b64.replace(/\s+/g, '');
  if (!b64) {
    return { ok: false, status: 400, error: 'Base64 media payload is empty.' };
  }

  // Validate base64 alphabet strictly
  if (!/^[A-Za-z0-9+/]*={0,2}$/.test(b64) || b64.length % 4 === 1) {
    return { ok: false, status: 400, error: 'Malformed base64 encoding in dataBase64.' };
  }

  // Fast upper-bound byte estimate before allocating full buffer
  const estimatedBytes = Math.floor((b64.length * 3) / 4);
  if (estimatedBytes > MAX_CLIP_BYTES + 4) {
    return {
      ok: false,
      status: 413,
      error: `Media clip exceeds maximum allowed payload size of ${MAX_CLIP_BYTES / (1024 * 1024)} MB.`,
    };
  }

  const buffer = Buffer.from(b64, 'base64');
  if (buffer.length === 0) {
    return { ok: false, status: 400, error: 'Decoded media clip buffer is empty.' };
  }
  if (buffer.length > MAX_CLIP_BYTES) {
    return {
      ok: false,
      status: 413,
      error: `Media clip (${buffer.length} bytes) exceeds maximum allowed size of ${MAX_CLIP_BYTES} bytes (12 MB).`,
    };
  }

  return { ok: true, buffer, inferredMime };
}

function parseSingleByteRange(rangeHeader, totalSize) {
  if (!rangeHeader || typeof rangeHeader !== 'string') {
    return { hasRange: false };
  }
  if (totalSize <= 0) {
    return { hasRange: true, valid: false };
  }

  const match = rangeHeader.trim().match(/^bytes=(\d*)-(\d*)$/i);
  if (!match) {
    return { hasRange: true, valid: false };
  }

  const [, rawStart, rawEnd] = match;
  if (rawStart === '' && rawEnd === '') {
    return { hasRange: true, valid: false };
  }

  let start;
  let end;

  if (rawStart === '') {
    // Suffix byte range: bytes=-N
    const suffixLength = Number(rawEnd);
    if (!Number.isInteger(suffixLength) || suffixLength <= 0) {
      return { hasRange: true, valid: false };
    }
    start = Math.max(0, totalSize - suffixLength);
    end = totalSize - 1;
  } else {
    start = Number(rawStart);
    end = rawEnd === '' ? totalSize - 1 : Math.min(Number(rawEnd), totalSize - 1);
  }

  if (
    !Number.isInteger(start) ||
    !Number.isInteger(end) ||
    start < 0 ||
    start >= totalSize ||
    end < start ||
    end >= totalSize
  ) {
    return { hasRange: true, valid: false };
  }

  return { hasRange: true, valid: true, start, end };
}

function resolveFerpaMediaAccessor(req) {
  let accessedBy = null;
  let accessorRole = null;

  const authHeader = req.get('authorization') || '';
  const bearerMatch = authHeader.match(/^Bearer\s+(.+)$/i);
  if (bearerMatch) {
    const decoded = verifyToken(bearerMatch[1].trim());
    if (decoded) {
      accessedBy = decoded.name || decoded.email || decoded.sub || null;
      accessorRole = decoded.role ? String(decoded.role).trim().toLowerCase() : null;
    }
  }

  const headerActor = req.get('x-veritas-actor');
  if (!accessedBy && headerActor && headerActor.trim()) {
    accessedBy = headerActor.trim();
  }
  const queryActor = req.query?.actor ? String(req.query.actor).trim() : '';
  if (!accessedBy && queryActor) {
    accessedBy = queryActor;
  }

  const headerRole = req.get('x-veritas-role');
  if (!accessorRole && headerRole && headerRole.trim()) {
    accessorRole = headerRole.trim().toLowerCase();
  }
  const queryRole = req.query?.role ? String(req.query.role).trim().toLowerCase() : '';
  if (!accessorRole && queryRole) {
    accessorRole = queryRole;
  }

  if (!accessedBy) {
    accessedBy = 'Proctor Reviewer';
  }
  if (!accessorRole) {
    accessorRole = 'proctor';
  }

  const rawIp =
    req.ip ||
    req.headers['x-forwarded-for']?.toString().split(',')[0]?.trim() ||
    req.socket?.remoteAddress ||
    'unknown';
  const ipHash = sha256Hex(`veritas-ferpa-ip:${rawIp}`);

  return { accessedBy, accessorRole, ipHash };
}

function recordFerpaPlaybackAccess(clip, req, rangeHeader = null) {
  try {
    const { accessedBy, accessorRole, ipHash } = resolveFerpaMediaAccessor(req);
    createMediaAccessLog({
      clipId: clip.id,
      sessionId: clip.sessionId,
      accessedBy,
      accessorRole,
      rangeHeader: rangeHeader || null,
      ipHash,
      accessedAt: new Date().toISOString(),
    });
  } catch {
    // Never fail video playback if FERPA audit write encounters an unexpected transient error
  }
}

export function createMediaRouter(wsHub) {
  const router = Router();

  /**
   * POST /api/sessions/:id/media/chunks
   * Persists a recorded exam video clip (incident clip, session segment, or room scan)
   * safely to `server/data/recordings/<sessionId>/<clipId>.webm`, computes SHA-256,
   * records metadata in SQLite `media_clips`, logs a hash-chained `incident_video_recorded`
   * event for incident clips, and broadcasts `media_clip_uploaded` to proctors.
   */
  router.post('/sessions/:id/media/chunks', (req, res, next) => {
    try {
      const session = getSessionById(req.params.id);
      if (!session) {
        return res.status(404).json({ error: `Session "${req.params.id}" not found.` });
      }

      const body = req.body || {};
      const clipType = String(body.clipType || body.clip_type || 'incident_clip')
        .trim()
        .toLowerCase();
      if (!VALID_CLIP_TYPES.has(clipType)) {
        return res.status(400).json({
          error: `Invalid clipType "${clipType}". Expected one of: session_segment, incident_clip, room_scan.`,
        });
      }

      const source = String(body.source || 'primary_cam').trim().toLowerCase();
      if (!VALID_SOURCES.has(source)) {
        return res.status(400).json({
          error: `Invalid source "${source}". Expected one of: primary_cam, companion_cam.`,
        });
      }

      const decoded = decodeBase64Payload(body.dataBase64 ?? body.data_base64);
      if (!decoded.ok) {
        return res.status(decoded.status || 400).json({ error: decoded.error });
      }

      const mimeType = String(
        body.mimeType || body.mime_type || decoded.inferredMime || 'video/webm'
      ).trim();
      const rawDuration = Number(body.durationSec ?? body.duration_sec ?? 0);
      const durationSec =
        Number.isFinite(rawDuration) && rawDuration >= 0
          ? Number(rawDuration.toFixed(2))
          : 0;
      const rawOffset = Number(body.startOffsetSec ?? body.start_offset_sec ?? 0);
      const startOffsetSec =
        Number.isFinite(rawOffset) && rawOffset >= 0
          ? Number(rawOffset.toFixed(2))
          : 0;
      const eventId = body.eventId || body.event_id ? String(body.eventId || body.event_id) : null;
      const reason = body.reason ? String(body.reason).trim() : null;

      const safeSessionSegment = sanitizePathSegment(session.id);
      if (!safeSessionSegment) {
        return res.status(400).json({ error: 'Invalid session identifier for media storage.' });
      }

      const clipId = generateId('clip');
      const ext = resolveFileExtension(mimeType);
      const sessionDir = path.resolve(RECORDINGS_DIR, safeSessionSegment);
      const fullFilePath = path.resolve(sessionDir, `${clipId}${ext}`);

      if (
        !isStrictlyInsideDir(RECORDINGS_DIR, sessionDir) ||
        !isStrictlyInsideDir(RECORDINGS_DIR, fullFilePath)
      ) {
        return res.status(403).json({ error: 'Rejected unsafe media clip storage path.' });
      }

      fs.mkdirSync(sessionDir, { recursive: true });
      fs.writeFileSync(fullFilePath, decoded.buffer);

      const sha256Hash = crypto
        .createHash('sha256')
        .update(decoded.buffer)
        .digest('hex');

      const storedRelativePath = `server/data/recordings/${safeSessionSegment}/${clipId}${ext}`;
      const nowIso = new Date().toISOString();

      const clip = createMediaClip({
        id: clipId,
        sessionId: session.id,
        clipType,
        source,
        mimeType,
        filePath: storedRelativePath,
        sizeBytes: decoded.buffer.length,
        durationSec,
        startOffsetSec,
        eventId,
        reason,
        sha256Hash,
        createdAt: nowIso,
      });

      const streamUrl = `/api/media/clips/${encodeURIComponent(clip.id)}`;
      const enrichedClip = { ...clip, streamUrl };

      let loggedEvent = null;
      if (clipType === 'incident_clip') {
        loggedEvent = createEvent({
          sessionId: session.id,
          timestamp: nowIso,
          source,
          eventType: 'incident_video_recorded',
          severity: 'info',
          confidence: 1.0,
          description:
            reason ||
            `Recorded ${durationSec > 0 ? `${durationSec}s ` : ''}incident video evidence clip from ${source} (${(decoded.buffer.length / 1024).toFixed(1)} KB, SHA-256 verified).`,
          metadata: {
            clipId: clip.id,
            clipType,
            source,
            mimeType,
            sizeBytes: clip.sizeBytes,
            durationSec: clip.durationSec,
            startOffsetSec: clip.startOffsetSec,
            linkedEventId: eventId,
            reason,
            sha256Hash,
            streamUrl,
          },
        });
      }

      wsHub?.broadcastToProctors(session.id, {
        type: 'media_clip_uploaded',
        sessionId: session.id,
        payload: {
          clip: enrichedClip,
          streamUrl,
          ...(loggedEvent ? { event: loggedEvent } : {}),
        },
        timestamp: nowIso,
      });

      return res.status(201).json({
        clip: enrichedClip,
        streamUrl,
        ...(loggedEvent ? { event: loggedEvent } : {}),
      });
    } catch (err) {
      return next(err);
    }
  });

  /**
   * GET /api/sessions/:id/media
   * Returns all recorded video clips (with stream URLs) and all timestamped questionable
   * event snapshots for a given exam session.
   */
  router.get('/sessions/:id/media', (req, res) => {
    const session = getSessionById(req.params.id);
    if (!session) {
      return res.status(404).json({ error: `Session "${req.params.id}" not found.` });
    }

    const clips = listMediaClips(session.id).map((clip) => ({
      ...clip,
      streamUrl: `/api/media/clips/${encodeURIComponent(clip.id)}`,
    }));

    const events = listSessionEvents(session.id);
    const snapshots = events
      .filter((ev) => typeof ev.snapshotData === 'string' && ev.snapshotData.trim().length > 0)
      .map((ev) => ({
        eventId: ev.id,
        sessionId: ev.sessionId,
        eventType: ev.eventType,
        severity: ev.severity,
        source: ev.source,
        confidence: ev.confidence,
        description: ev.description,
        disposition: ev.disposition,
        timestamp: ev.timestamp,
        metadata: ev.metadata,
        snapshotData: ev.snapshotData,
      }));

    const totalSizeBytes = clips.reduce((sum, c) => sum + Number(c.sizeBytes || 0), 0);
    const totalDurationSec = Number(
      clips.reduce((sum, c) => sum + Number(c.durationSec || 0), 0).toFixed(2)
    );
    const accessLogs = listMediaAccessLogs(session.id);

    return res.json({
      sessionId: session.id,
      legalHold: Boolean(session.legalHold),
      legalHoldReason: session.legalHoldReason || null,
      clips,
      snapshots,
      accessLogs,
      totalSizeBytes,
      totalDurationSec,
    });
  });

  /**
   * GET /api/media/clips/:clipId
   * Streams recorded exam video clips with full HTTP 206 Partial Content byte-range
   * seeking support as well as standard 200 OK full downloads, enforcing strict path
   * containment inside `server/data/recordings/`.
   */
  router.get('/media/clips/:clipId', (req, res) => {
    const clip = getMediaClipById(req.params.clipId);
    if (!clip) {
      return res.status(404).json({ error: `Media clip "${req.params.clipId}" not found.` });
    }

    const safePath = resolveSafeClipPath(clip.filePath);
    if (!safePath) {
      return res.status(403).json({ error: 'Forbidden: media clip path violates recordings directory boundary.' });
    }

    if (!fs.existsSync(safePath)) {
      return res.status(404).json({ error: 'Recorded media clip file is missing from storage.' });
    }

    let stat;
    try {
      stat = fs.statSync(safePath);
    } catch {
      return res.status(404).json({ error: 'Unable to stat recorded media clip.' });
    }
    if (!stat.isFile()) {
      return res.status(403).json({ error: 'Forbidden media clip target.' });
    }

    const totalSize = stat.size;
    const contentType = clip.mimeType || 'video/webm';

    res.setHeader('Accept-Ranges', 'bytes');
    res.setHeader('Content-Type', contentType);
    res.setHeader('Cache-Control', 'private, max-age=3600');
    if (clip.sha256Hash) {
      res.setHeader('ETag', `"${clip.sha256Hash}"`);
    }

    const parsedRange = parseSingleByteRange(req.headers.range, totalSize);
    if (parsedRange.hasRange) {
      if (!parsedRange.valid) {
        res.setHeader('Content-Range', `bytes */${totalSize}`);
        return res.status(416).json({ error: 'Requested byte range is not satisfiable.' });
      }

      const { start, end } = parsedRange;
      const chunkLength = end - start + 1;
      res.status(206);
      res.setHeader('Content-Range', `bytes ${start}-${end}/${totalSize}`);
      res.setHeader('Content-Length', String(chunkLength));

      if (req.method === 'HEAD') {
        return res.end();
      }

      recordFerpaPlaybackAccess(clip, req, req.headers.range || null);

      const stream = fs.createReadStream(safePath, { start, end });
      stream.on('error', () => {
        if (!res.headersSent) {
          res.status(500).json({ error: 'Failed to stream media clip range.' });
        } else {
          res.destroy();
        }
      });
      return stream.pipe(res);
    }

    res.status(200);
    res.setHeader('Content-Length', String(totalSize));

    if (req.method === 'HEAD') {
      return res.end();
    }

    recordFerpaPlaybackAccess(clip, req, null);

    const stream = fs.createReadStream(safePath);
    stream.on('error', () => {
      if (!res.headersSent) {
        res.status(500).json({ error: 'Failed to stream media clip.' });
      } else {
        res.destroy();
      }
    });
    return stream.pipe(res);
  });

  return router;
}
