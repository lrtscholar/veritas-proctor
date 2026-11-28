/**
 * VeritasProctor — Browser MediaRecorder Rolling-Buffer & Forensic Clip Engine (v6.0)
 * ===================================================================================
 * Privacy-first, institutional in-browser video recorder supporting two policies:
 *   1. `flagged_clips_only` (default):
 *      - Maintains a rolling 30-second in-memory pre-incident ring buffer
 *        (`maxBufferChunks = 6` × 5-second `timeslice` blobs).
 *      - Permanently preserves the WebM EBML initialization header chunk (`chunks[0]`)
 *        so clips recorded minutes or hours into an exam remain 100% playable `.webm` files.
 *      - When `triggerIncidentClip(...)` fires, bundles:
 *          [WebM init header (`chunks[0]`)] + [pre-incident ring chunks] + [next post-incident chunk]
 *        into a valid playable `.webm` Blob, base64-encodes it, and uploads to:
 *          `POST /api/sessions/:id/media/chunks` (`clipType: 'incident_clip'`).
 *   2. `full_session_recording`:
 *      - Continuously uploads sequential 10-second WebM review segments
 *        (`clipType: 'session_segment'`) while STILL tagging and uploading
 *        incident clips (`clipType: 'incident_clip'`) on flagged integrity events.
 *
 * Designed to degrade gracefully in restricted, headless, or trackless browsers without
 * ever throwing uncaught exceptions.
 */

import { api as defaultApiClient } from './apiClient.js';

export const RECORDING_MODES = {
  FLAGGED_CLIPS_ONLY: 'flagged_clips_only',
  FULL_SESSION_RECORDING: 'full_session_recording',
};

export const VIDEO_MIME_CANDIDATES = [
  'video/webm;codecs=vp8,opus',
  'video/webm;codecs=vp9,opus',
  'video/webm;codecs=vp8',
  'video/webm',
];

const EBML_MAGIC = [0x1a, 0x45, 0xdf, 0xa3];
const WEBM_CLUSTER_ID = [0x1f, 0x43, 0xb6, 0x75];

function normalizeMode(mode) {
  if (mode === RECORDING_MODES.FULL_SESSION_RECORDING) {
    return RECORDING_MODES.FULL_SESSION_RECORDING;
  }
  return RECORDING_MODES.FLAGGED_CLIPS_ONLY;
}

/**
 * Pure helper probing supported WebM MediaRecorder MIME codecs in institutional priority order:
 * `video/webm;codecs=vp8,opus` -> `video/webm;codecs=vp9,opus` -> `video/webm;codecs=vp8` -> `video/webm`.
 */
export function selectSupportedVideoMimeType(
  mediaRecorderCtor = typeof MediaRecorder !== 'undefined' ? MediaRecorder : null
) {
  if (!mediaRecorderCtor) return null;
  if (typeof mediaRecorderCtor.isTypeSupported !== 'function') {
    return 'video/webm';
  }
  for (const candidate of VIDEO_MIME_CANDIDATES) {
    try {
      if (mediaRecorderCtor.isTypeSupported(candidate)) {
        return candidate;
      }
    } catch {
      // Ignore probe error and test next codec
    }
  }
  return null;
}

async function blobToUint8Array(blob) {
  if (!blob) return new Uint8Array(0);
  if (blob instanceof Uint8Array) return blob;
  if (blob instanceof ArrayBuffer) return new Uint8Array(blob);
  if (typeof blob.arrayBuffer === 'function') {
    const ab = await blob.arrayBuffer();
    return new Uint8Array(ab);
  }
  if (typeof FileReader !== 'undefined') {
    return await new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(new Uint8Array(reader.result || new ArrayBuffer(0)));
      reader.onerror = () => reject(reader.error || new Error('Failed to read media Blob'));
      reader.readAsArrayBuffer(blob);
    });
  }
  return new Uint8Array(0);
}

function uint8ArrayToBase64(bytes) {
  if (!bytes || bytes.length === 0) return '';
  if (typeof Buffer !== 'undefined' && typeof Buffer.from === 'function') {
    return Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength).toString('base64');
  }
  // Chunked binary string conversion avoids call-stack overflow on large WebM clips
  const CHUNK_SIZE = 0x8000;
  const parts = [];
  for (let i = 0; i < bytes.length; i += CHUNK_SIZE) {
    const slice = bytes.subarray(i, Math.min(i + CHUNK_SIZE, bytes.length));
    parts.push(String.fromCharCode.apply(null, slice));
  }
  return btoa(parts.join(''));
}

async function blobToBase64(blob) {
  const bytes = await blobToUint8Array(blob);
  return uint8ArrayToBase64(bytes);
}

/**
 * Extracts the pure WebM EBML+Segment+Info+Tracks initialization header prefix from `chunks[0]`
 * when stitching non-contiguous clusters (e.g., >30s into an exam) so the resulting `.webm`
 * clip is 100% playable without replaying the opening 5 seconds.
 * If the chunk is not a standard EBML container with a Cluster marker (or in synthetic test
 * fixtures), returns the complete `chunks[0]` Blob verbatim.
 */
async function extractWebmInitHeaderBlob(initChunkBlob, mimeType) {
  if (!initChunkBlob) return null;
  try {
    const bytes = await blobToUint8Array(initChunkBlob);
    if (
      bytes.length > 24 &&
      bytes[0] === EBML_MAGIC[0] &&
      bytes[1] === EBML_MAGIC[1] &&
      bytes[2] === EBML_MAGIC[2] &&
      bytes[3] === EBML_MAGIC[3]
    ) {
      const scanLimit = Math.min(bytes.length - 4, 65536);
      for (let i = 16; i <= scanLimit; i += 1) {
        if (
          bytes[i] === WEBM_CLUSTER_ID[0] &&
          bytes[i + 1] === WEBM_CLUSTER_ID[1] &&
          bytes[i + 2] === WEBM_CLUSTER_ID[2] &&
          bytes[i + 3] === WEBM_CLUSTER_ID[3]
        ) {
          return typeof initChunkBlob.slice === 'function'
            ? initChunkBlob.slice(0, i, mimeType || initChunkBlob.type || 'video/webm')
            : new Blob([bytes.subarray(0, i)], {
                type: mimeType || initChunkBlob.type || 'video/webm',
              });
        }
      }
    }
  } catch {
    // Fall back to full chunks[0] below
  }
  return initChunkBlob;
}

function hasLiveMediaTracks(stream) {
  if (!stream || typeof stream !== 'object') return false;
  try {
    if (typeof stream.getTracks === 'function') {
      const tracks = stream.getTracks() || [];
      return tracks.some((t) => t && t.readyState !== 'ended');
    }
    const videoTracks = typeof stream.getVideoTracks === 'function' ? stream.getVideoTracks() || [] : [];
    const audioTracks = typeof stream.getAudioTracks === 'function' ? stream.getAudioTracks() || [] : [];
    return [...videoTracks, ...audioTracks].some((t) => t && t.readyState !== 'ended');
  } catch {
    return false;
  }
}

export class ExamVideoRecorder {
  constructor(options = {}) {
    this.timesliceMs = Math.max(500, Number(options.timesliceMs) || 5000);
    this.maxBufferChunks = Math.max(1, Number(options.maxBufferChunks) || 6); // 6 × 5s = 30s
    this.segmentDurationMs = Math.max(this.timesliceMs, Number(options.segmentDurationMs) || 10000);
    this.videoBitsPerSecond = Number(options.videoBitsPerSecond) || 320_000;
    this.audioBitsPerSecond = Number(options.audioBitsPerSecond) || 48_000;
    this.postIncidentTimeoutMs =
      options.postIncidentTimeoutMs !== undefined
        ? Math.max(50, Number(options.postIncidentTimeoutMs))
        : this.timesliceMs * 2 + 1500;
    this.mediaRecorderCtor = options.mediaRecorderCtor || null;

    this.mode = normalizeMode(options.mode);
    this.source = options.source === 'companion_cam' ? 'companion_cam' : 'primary_cam';
    this.sessionId = options.sessionId || null;
    this.apiClient = options.apiClient || defaultApiClient;
    this.mimeType = null;
    this.status = 'idle'; // 'idle' | 'recording' | 'stopping' | 'stopped' | 'unsupported' | 'unavailable' | 'error'
    this.supported = typeof MediaRecorder !== 'undefined' || Boolean(this.mediaRecorderCtor);
    this.lastError = null;

    this._onStatusChange = options.onStatusChange || null;
    this._onClipUploaded = options.onClipUploaded || null;
    this._onError = options.onError || null;

    this._recorder = null;
    this._stream = null;
    this._startedAtMs = 0;
    this._chunkSeq = 0;
    this._sequenceIndex = 0;

    this._initHeaderChunk = null; // Preserved WebM EBML header (`chunks[0]`)
    this._ringBuffer = []; // Rolling pre-incident chunks (`seq >= 1`, capped at `maxBufferChunks`)
    this._segmentBuffer = []; // Sequential 10s segment accumulator for `full_session_recording`
    this._pendingIncidents = [];
    this._inFlightUploads = new Set();

    this._uploadedClipsCount = 0;
    this._uploadedSegmentsCount = 0;
    this._uploadedIncidentClipsCount = 0;
    this._totalBytesUploaded = 0;
    this._lastUploadAt = null;
  }

  _emitStatus() {
    if (typeof this._onStatusChange === 'function') {
      try {
        this._onStatusChange(this.getStatus());
      } catch {
        // Never allow UI listener error to break recording
      }
    }
  }

  _emitError(stage, err) {
    const message = err?.message || String(err || 'Unknown video recorder error');
    this.lastError = message;
    if (typeof this._onError === 'function') {
      try {
        this._onError({ stage, message, error: err });
      } catch {
        // Ignore callback error
      }
    }
  }

  _resolveMediaRecorderCtor(overrideCtor = null) {
    return (
      overrideCtor ||
      this.mediaRecorderCtor ||
      (typeof MediaRecorder !== 'undefined' ? MediaRecorder : null)
    );
  }

  /**
   * Starts recording a MediaStream under the chosen institutional policy.
   * Gracefully degrades without throwing if `MediaRecorder` is unsupported or stream lacks tracks.
   */
  start(
    stream,
    {
      sessionId = null,
      mode = null,
      source = null,
      apiClient = null,
      onStatusChange = null,
      onClipUploaded = null,
      onError = null,
      mediaRecorderCtor = null,
    } = {}
  ) {
    if (sessionId !== null && sessionId !== undefined) this.sessionId = sessionId;
    if (mode !== null && mode !== undefined) this.mode = normalizeMode(mode);
    if (source === 'primary_cam' || source === 'companion_cam') this.source = source;
    if (apiClient) this.apiClient = apiClient;
    if (typeof onStatusChange === 'function') this._onStatusChange = onStatusChange;
    if (typeof onClipUploaded === 'function') this._onClipUploaded = onClipUploaded;
    if (typeof onError === 'function') this._onError = onError;
    if (mediaRecorderCtor) this.mediaRecorderCtor = mediaRecorderCtor;

    const RecorderCtor = this._resolveMediaRecorderCtor(mediaRecorderCtor);
    this.supported = Boolean(RecorderCtor);

    if (!RecorderCtor) {
      this.status = 'unsupported';
      this.lastError = 'MediaRecorder API is unavailable in this browser environment.';
      this._emitStatus();
      return {
        ok: false,
        supported: false,
        reason: this.lastError,
        status: this.getStatus(),
      };
    }

    if (!hasLiveMediaTracks(stream)) {
      this.status = 'unavailable';
      this.lastError = 'No active media stream tracks available for recording.';
      this._emitStatus();
      return {
        ok: false,
        supported: true,
        reason: this.lastError,
        status: this.getStatus(),
      };
    }

    // Stop any previous recorder instance cleanly before starting anew
    if (this._recorder && this._recorder.state && this._recorder.state !== 'inactive') {
      try {
        this._recorder.ondataavailable = null;
        this._recorder.onerror = null;
        this._recorder.onstop = null;
        this._recorder.stop();
      } catch {
        // Ignore stale recorder stop failure
      }
      this._recorder = null;
    }

    this.mimeType = selectSupportedVideoMimeType(RecorderCtor) || 'video/webm';
    const recorderOptions = {};
    if (this.mimeType) recorderOptions.mimeType = this.mimeType;
    if (this.videoBitsPerSecond > 0) recorderOptions.videoBitsPerSecond = this.videoBitsPerSecond;
    if (this.audioBitsPerSecond > 0) recorderOptions.audioBitsPerSecond = this.audioBitsPerSecond;

    let recorder;
    try {
      recorder = new RecorderCtor(stream, recorderOptions);
    } catch (firstErr) {
      try {
        recorder = new RecorderCtor(stream);
        this.mimeType = recorder.mimeType || this.mimeType || 'video/webm';
      } catch (secondErr) {
        this.status = 'error';
        this._emitError('init', secondErr || firstErr);
        this._emitStatus();
        return {
          ok: false,
          supported: true,
          reason: this.lastError,
          status: this.getStatus(),
        };
      }
    }

    this._stream = stream;
    this._recorder = recorder;
    this._startedAtMs = Date.now();
    this._chunkSeq = 0;
    this._initHeaderChunk = null;
    this._ringBuffer = [];
    this._segmentBuffer = [];
    this.lastError = null;

    recorder.ondataavailable = (event) => {
      this._handleDataAvailable(event);
    };

    recorder.onerror = (event) => {
      const err = event?.error || new Error('MediaRecorder encountered a recording error.');
      this._emitError('recorder', err);
      this._emitStatus();
    };

    recorder.onstop = () => {
      if (this.status === 'recording') {
        this.status = 'stopped';
        this._emitStatus();
      }
    };

    try {
      recorder.start(this.timesliceMs);
    } catch (startErr) {
      this.status = 'error';
      this._recorder = null;
      this._emitError('start', startErr);
      this._emitStatus();
      return {
        ok: false,
        supported: true,
        reason: this.lastError,
        status: this.getStatus(),
      };
    }

    if (recorder.mimeType) {
      this.mimeType = recorder.mimeType;
    }
    this.status = 'recording';
    this._emitStatus();

    return {
      ok: true,
      supported: true,
      mimeType: this.mimeType,
      mode: this.mode,
      status: this.getStatus(),
    };
  }

  /**
   * Switches recording policy dynamically without interrupting the active MediaRecorder
   * or losing the WebM initialization header / rolling ring buffer.
   */
  setMode(mode) {
    const nextMode = normalizeMode(mode);
    if (this.mode !== nextMode) {
      this.mode = nextMode;
      this._segmentBuffer = [];
      this._emitStatus();
    }
    return this.mode;
  }

  _handleDataAvailable(event) {
    const blob = event?.data;
    if (!blob || !(blob.size > 0)) return;

    const timestampMs = Date.now();
    const seq = this._chunkSeq;
    this._chunkSeq += 1;

    const item = { blob, timestampMs, seq };

    // Always preserve chunks[0] as the WebM EBML initialization header
    if (seq === 0) {
      this._initHeaderChunk = item;
    } else {
      this._ringBuffer.push(item);
      while (this._ringBuffer.length > this.maxBufferChunks) {
        this._ringBuffer.shift();
      }
    }

    // Complete any pending incident clips waiting on a post-incident chunk
    if (this._pendingIncidents.length > 0) {
      const readyList = this._pendingIncidents.splice(0, this._pendingIncidents.length);
      for (const pending of readyList) {
        if (pending.timer) {
          clearTimeout(pending.timer);
          pending.timer = null;
        }
        this._finalizeIncidentClip(pending, item);
      }
    }

    // Continuous 10-second review segment upload in full_session_recording mode
    if (this.mode === RECORDING_MODES.FULL_SESSION_RECORDING) {
      this._segmentBuffer.push(item);
      const chunksPerSegment = Math.max(1, Math.round(this.segmentDurationMs / this.timesliceMs));
      if (this._segmentBuffer.length >= chunksPerSegment) {
        const batch = this._segmentBuffer.splice(0, chunksPerSegment);
        this._trackUpload(this._assembleAndUploadSegment(batch));
      }
    }

    this._emitStatus();
  }

  /**
   * Triggers a forensic incident clip upload combining:
   *   WebM initialization header (`chunks[0]`) + pre-incident ring chunks + next post-incident chunk.
   * Works in both `flagged_clips_only` and `full_session_recording` modes.
   */
  triggerIncidentClip(meta = {}) {
    const triggeredAtMs = Date.now();
    const snapshotPreChunks = [...this._ringBuffer];
    const hasAnyBuffered = Boolean(this._initHeaderChunk || snapshotPreChunks.length > 0);

    const isActivelyRecording =
      this.status === 'recording' &&
      this._recorder &&
      this._recorder.state !== 'inactive';

    if (!isActivelyRecording && !hasAnyBuffered) {
      return Promise.resolve({
        ok: false,
        uploaded: false,
        clipType: 'incident_clip',
        reason: 'No active recording or buffered chunks available.',
      });
    }

    const computedStartOffsetSec = this._computeStartOffsetSec(
      snapshotPreChunks.length > 0 ? snapshotPreChunks[0] : this._initHeaderChunk,
      triggeredAtMs
    );

    const normalizedMeta = {
      eventId: meta?.eventId ?? null,
      reason: meta?.reason || 'Flagged integrity event',
      severity: meta?.severity || 'high',
      startOffsetSec: Number.isFinite(Number(meta?.startOffsetSec))
        ? Math.max(0, Number(meta.startOffsetSec))
        : computedStartOffsetSec,
      triggeredAtMs,
    };

    // If recorder already stopped but buffer still exists, upload immediately
    if (!isActivelyRecording) {
      const promise = this._assembleAndUploadIncident(snapshotPreChunks, null, normalizedMeta);
      this._trackUpload(promise);
      return promise;
    }

    // Wait for next post-incident timeslice chunk (bounded by safety timeout)
    return new Promise((resolve) => {
      const pending = {
        meta: normalizedMeta,
        preChunks: snapshotPreChunks,
        resolve,
        timer: null,
        settled: false,
      };

      const timer = setTimeout(() => {
        const idx = this._pendingIncidents.indexOf(pending);
        if (idx >= 0) this._pendingIncidents.splice(idx, 1);
        this._finalizeIncidentClip(pending, null);
      }, this.postIncidentTimeoutMs);

      if (typeof timer?.unref === 'function') {
        timer.unref();
      }
      pending.timer = timer;

      this._pendingIncidents.push(pending);
      this._emitStatus();
    });
  }

  _finalizeIncidentClip(pending, postChunk) {
    if (!pending || pending.settled) return;
    pending.settled = true;
    if (pending.timer) {
      clearTimeout(pending.timer);
      pending.timer = null;
    }
    const uploadPromise = this._assembleAndUploadIncident(
      pending.preChunks,
      postChunk,
      pending.meta
    );
    this._trackUpload(uploadPromise);
    uploadPromise.then(
      (res) => pending.resolve(res),
      (err) =>
        pending.resolve({
          ok: false,
          uploaded: false,
          clipType: 'incident_clip',
          error: err?.message || String(err),
        })
    );
  }

  _computeStartOffsetSec(firstChunk, fallbackTsMs) {
    if (!this._startedAtMs) return 0;
    if (firstChunk && Number.isFinite(firstChunk.seq)) {
      return Number(((firstChunk.seq * this.timesliceMs) / 1000).toFixed(2));
    }
    const delta = Math.max(0, (fallbackTsMs - this._startedAtMs) / 1000);
    return Number(delta.toFixed(2));
  }

  async _assembleWebmParts(orderedItems) {
    const effectiveMime = this.mimeType || 'video/webm';
    const dedup = [];
    const seenSeq = new Set();

    for (const item of orderedItems) {
      if (!item || !item.blob || seenSeq.has(item.seq)) continue;
      seenSeq.add(item.seq);
      dedup.push(item);
    }

    const blobs = [];
    let hasInitHeader = false;

    if (this._initHeaderChunk && this._initHeaderChunk.blob) {
      hasInitHeader = true;
      const firstBody = dedup[0];
      const alreadyStartsWithHeader = Boolean(firstBody && firstBody.seq === 0);
      if (alreadyStartsWithHeader) {
        for (const item of dedup) blobs.push(item.blob);
      } else {
        // Contiguous with chunks[0] -> include full chunks[0]; evicted gap -> extract EBML header prefix
        const isContiguousWithHeader = !firstBody || firstBody.seq === 1;
        const headerBlob = isContiguousWithHeader
          ? this._initHeaderChunk.blob
          : await extractWebmInitHeaderBlob(this._initHeaderChunk.blob, effectiveMime);
        if (headerBlob) blobs.push(headerBlob);
        for (const item of dedup) {
          if (item.seq !== 0) blobs.push(item.blob);
        }
      }
    } else {
      for (const item of dedup) blobs.push(item.blob);
    }

    const assembledBlob = new Blob(blobs, { type: effectiveMime });
    return {
      blob: assembledBlob,
      chunkCount: blobs.length,
      hasInitHeader,
      mimeType: effectiveMime,
    };
  }

  async _assembleAndUploadIncident(preChunks, postChunk, meta) {
    const ordered = [...(preChunks || [])];
    if (postChunk) ordered.push(postChunk);
    ordered.sort((a, b) => a.seq - b.seq);

    const assembled = await this._assembleWebmParts(ordered);
    if (!assembled.blob || assembled.blob.size === 0) {
      return {
        ok: false,
        uploaded: false,
        clipType: 'incident_clip',
        reason: 'Assembled incident clip was empty.',
      };
    }

    const durationMs = Math.max(this.timesliceMs, assembled.chunkCount * this.timesliceMs);
    return await this._uploadClip(assembled, {
      clipType: 'incident_clip',
      eventId: meta.eventId,
      reason: meta.reason,
      severity: meta.severity,
      startOffsetSec: meta.startOffsetSec,
      durationMs,
      recordedAtMs: meta.triggeredAtMs || Date.now(),
    });
  }

  async _assembleAndUploadSegment(segmentBatch) {
    if (!segmentBatch || segmentBatch.length === 0) {
      return { ok: false, uploaded: false, clipType: 'session_segment' };
    }
    const ordered = [...segmentBatch].sort((a, b) => a.seq - b.seq);
    const assembled = await this._assembleWebmParts(ordered);
    if (!assembled.blob || assembled.blob.size === 0) {
      return { ok: false, uploaded: false, clipType: 'session_segment' };
    }

    const startOffsetSec = this._computeStartOffsetSec(ordered[0], ordered[0].timestampMs);
    const durationMs = ordered.length * this.timesliceMs;
    return await this._uploadClip(assembled, {
      clipType: 'session_segment',
      eventId: null,
      reason: 'Continuous exam review segment',
      severity: 'info',
      startOffsetSec,
      durationMs,
      recordedAtMs: ordered[ordered.length - 1].timestampMs || Date.now(),
    });
  }

  async _uploadClip(assembled, meta) {
    const sequenceIndex = this._sequenceIndex;
    this._sequenceIndex += 1;

    let dataBase64;
    try {
      dataBase64 = await blobToBase64(assembled.blob);
    } catch (encErr) {
      this._emitError('encode', encErr);
      return {
        ok: false,
        uploaded: false,
        clipType: meta.clipType,
        sequenceIndex,
        error: encErr?.message || String(encErr),
      };
    }

    const payload = {
      sessionId: this.sessionId,
      source: this.source,
      clipType: meta.clipType,
      mimeType: assembled.mimeType,
      dataBase64,
      byteLength: assembled.blob.size,
      chunkCount: assembled.chunkCount,
      hasInitHeader: assembled.hasInitHeader,
      durationMs: meta.durationMs,
      durationSec: Number((meta.durationMs / 1000).toFixed(2)),
      startOffsetSec: meta.startOffsetSec,
      sequenceIndex,
      eventId: meta.eventId ?? null,
      reason: meta.reason,
      severity: meta.severity,
      recordingMode: this.mode,
      recordedAt: new Date(meta.recordedAtMs || Date.now()).toISOString(),
    };

    if (!this.sessionId) {
      return {
        ok: false,
        uploaded: false,
        clipType: meta.clipType,
        sequenceIndex,
        byteLength: payload.byteLength,
        chunkCount: payload.chunkCount,
        hasInitHeader: payload.hasInitHeader,
        reason: 'sessionId is required to upload media chunks.',
        payload,
      };
    }

    const endpoint = `/api/sessions/${encodeURIComponent(this.sessionId)}/media/chunks`;
    const client = this.apiClient || defaultApiClient;

    try {
      let response;
      if (client && typeof client.post === 'function') {
        response = await client.post(endpoint, payload);
      } else if (client && typeof client.uploadMediaChunk === 'function') {
        response = await client.uploadMediaChunk(this.sessionId, payload);
      } else if (client && typeof client.request === 'function') {
        response = await client.request('POST', endpoint, payload);
      } else if (typeof fetch === 'function') {
        const res = await fetch(endpoint, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload),
        });
        if (!res.ok) {
          throw new Error(`Media chunk upload failed (${res.status})`);
        }
        response = await res.json().catch(() => ({ ok: true }));
      } else {
        throw new Error('No HTTP client available to upload media chunks.');
      }

      this._uploadedClipsCount += 1;
      if (meta.clipType === 'incident_clip') {
        this._uploadedIncidentClipsCount += 1;
      } else {
        this._uploadedSegmentsCount += 1;
      }
      this._totalBytesUploaded += payload.byteLength;
      this._lastUploadAt = new Date().toISOString();

      const summary = {
        ok: true,
        uploaded: true,
        clipType: meta.clipType,
        sequenceIndex,
        byteLength: payload.byteLength,
        chunkCount: payload.chunkCount,
        hasInitHeader: payload.hasInitHeader,
        eventId: payload.eventId,
        reason: payload.reason,
        severity: payload.severity,
        startOffsetSec: payload.startOffsetSec,
        durationMs: payload.durationMs,
        mimeType: payload.mimeType,
        response,
      };

      if (typeof this._onClipUploaded === 'function') {
        try {
          this._onClipUploaded(summary);
        } catch {
          // Ignore UI callback error
        }
      }
      this._emitStatus();
      return summary;
    } catch (uploadErr) {
      this._emitError('upload', uploadErr);
      this._emitStatus();
      return {
        ok: false,
        uploaded: false,
        clipType: meta.clipType,
        sequenceIndex,
        byteLength: payload.byteLength,
        chunkCount: payload.chunkCount,
        hasInitHeader: payload.hasInitHeader,
        error: uploadErr?.message || String(uploadErr),
      };
    }
  }

  _trackUpload(promise) {
    if (!promise || typeof promise.finally !== 'function') return;
    this._inFlightUploads.add(promise);
    promise.finally(() => {
      this._inFlightUploads.delete(promise);
    });
  }

  /**
   * Flushes any pending incident clips & partial full-session review segments, stops the active
   * MediaRecorder cleanly, and awaits completion of all in-flight uploads.
   */
  async flushAndStop() {
    if (this.status === 'recording') {
      this.status = 'stopping';
      this._emitStatus();
    }

    const recorder = this._recorder;
    if (recorder && recorder.state && recorder.state !== 'inactive') {
      await new Promise((resolve) => {
        let done = false;
        const finish = () => {
          if (done) return;
          done = true;
          clearTimeout(guardTimer);
          resolve();
        };

        const prevOnStop = recorder.onstop;
        recorder.onstop = (...args) => {
          try {
            prevOnStop?.(...args);
          } catch {
            // Ignore
          }
          finish();
        };

        const guardTimer = setTimeout(finish, 2500);
        if (typeof guardTimer?.unref === 'function') {
          guardTimer.unref();
        }

        try {
          if (recorder.state === 'recording' && typeof recorder.requestData === 'function') {
            recorder.requestData();
          }
        } catch {
          // Ignore requestData errors on partially closed streams
        }

        try {
          recorder.stop();
        } catch {
          finish();
        }
      });
    }

    this._recorder = null;

    // Resolve any remaining pending incident clips immediately with whatever chunks arrived
    if (this._pendingIncidents.length > 0) {
      const remaining = this._pendingIncidents.splice(0, this._pendingIncidents.length);
      for (const pending of remaining) {
        this._finalizeIncidentClip(pending, null);
      }
    }

    // Upload trailing partial segment in full_session_recording mode
    if (
      this.mode === RECORDING_MODES.FULL_SESSION_RECORDING &&
      this._segmentBuffer.length > 0
    ) {
      const trailingBatch = this._segmentBuffer.splice(0, this._segmentBuffer.length);
      this._trackUpload(this._assembleAndUploadSegment(trailingBatch));
    }

    // Wait for all in-flight chunk uploads to settle
    if (this._inFlightUploads.size > 0) {
      await Promise.allSettled([...this._inFlightUploads]);
    }

    if (this.status !== 'unsupported' && this.status !== 'unavailable') {
      this.status = 'stopped';
    }
    this._emitStatus();
    return this.getStatus();
  }

  getStatus() {
    const totalBuffered = this._ringBuffer.length + (this._initHeaderChunk ? 1 : 0);
    return {
      status: this.status,
      recording: this.status === 'recording',
      supported: this.supported,
      mode: this.mode,
      sessionId: this.sessionId,
      mimeType: this.mimeType,
      hasInitHeader: Boolean(this._initHeaderChunk),
      bufferedChunks: totalBuffered,
      ringBufferChunks: this._ringBuffer.length,
      ringBufferCapacity: this.maxBufferChunks,
      bufferedSeconds: Number(((totalBuffered * this.timesliceMs) / 1000).toFixed(1)),
      pendingIncidentClips: this._pendingIncidents.length,
      inFlightUploads: this._inFlightUploads.size,
      uploadedClipsCount: this._uploadedClipsCount,
      uploadedSegmentsCount: this._uploadedSegmentsCount,
      uploadedIncidentClipsCount: this._uploadedIncidentClipsCount,
      totalBytesUploaded: this._totalBytesUploaded,
      lastUploadAt: this._lastUploadAt,
      lastError: this.lastError,
    };
  }
}

export default ExamVideoRecorder;
