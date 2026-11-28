import crypto from 'node:crypto';

/**
 * Forensic Invisible Watermarking Service
 *
 * Dual-Layer Forensic Attribution:
 * 1. Layer 1 (Text): Encodes and decodes compact session attribution payloads inside
 *    exam question text using 3-anchor zero-width Unicode steganography
 *    (\u200B, \u200C, \u200D, \uFEFF) without altering visible text rendering.
 * 2. Layer 2 (Visual): Generates and decodes deterministic Base32-Crockford
 *    visual micro-dot watermark tokens (`VP-XXXX-XXXX-XX`) with CRC-8 verification
 *    and 64-bit dot-matrix grid coordinates recoverable from smartphone photos.
 */

const ZERO_BIT = '\u200B'; // Zero-Width Space -> binary '0'
const ONE_BIT = '\u200C';  // Zero-Width Non-Joiner -> binary '1'
const ZWJ = '\u200D';      // Zero-Width Joiner (frame sentinel)
const BOM = '\uFEFF';      // Zero-Width No-Break Space (frame sentinel)

const START_MARKER = `${BOM}${ZWJ}`;
const END_MARKER = `${ZWJ}${BOM}`;

const WATERMARK_BLOCK_REGEX = /\uFEFF\u200D([\u200B\u200C]+)\u200D\uFEFF/g;
const WATERMARK_SINGLE_REGEX = /\uFEFF\u200D([\u200B\u200C]+)\u200D\uFEFF/;

function computeChecksum(bytes) {
  let checksum = 0x5a;
  for (const byte of bytes) {
    checksum = (checksum ^ byte) & 0xff;
    checksum = ((checksum << 1) | (checksum >>> 7)) & 0xff;
  }
  return checksum;
}

/**
 * Encodes a compact JSON payload into a framed zero-width Unicode string.
 */
export function encodeWatermark(payload) {
  const serialized = JSON.stringify(payload);
  const payloadBytes = Buffer.from(serialized, 'utf8');
  const checksum = computeChecksum(payloadBytes);
  const framedBytes = Buffer.concat([payloadBytes, Buffer.from([checksum])]);

  let bits = '';
  for (const byte of framedBytes) {
    bits += byte.toString(2).padStart(8, '0');
  }

  let encoded = START_MARKER;
  for (let i = 0; i < bits.length; i += 1) {
    encoded += bits[i] === '1' ? ONE_BIT : ZERO_BIT;
  }
  encoded += END_MARKER;

  return { encoded, rawBits: bits };
}

/**
 * Removes any embedded VeritasProctor invisible watermarks from text.
 */
export function stripWatermark(text) {
  if (typeof text !== 'string') return '';
  return text.replace(WATERMARK_BLOCK_REGEX, '');
}

/**
 * Injects an invisible watermark inside visible text at multiple word-boundary
 * anchor points (after word 1, ~45%, and ~80% for longer stems) so it avoids
 * index-0 BOM stripping and survives partial copy-paste from the beginning,
 * middle, or end of a leaked exam question.
 */
export function embedWatermark(text, payload) {
  if (typeof text !== 'string' || text.length === 0) return text;
  const cleanText = stripWatermark(text);
  const { encoded } = encodeWatermark(payload);

  // Collect interior space positions for multi-anchor steganographic redundancy
  const spaceIndices = [];
  for (let i = 1; i < cleanText.length - 1; i += 1) {
    if (cleanText[i] === ' ') spaceIndices.push(i);
  }

  if (spaceIndices.length === 0) {
    return `${cleanText}${encoded}`;
  }

  const anchors = new Set([spaceIndices[0]]);
  if (spaceIndices.length >= 8) {
    anchors.add(spaceIndices[Math.floor(spaceIndices.length * 0.45)]);
  }
  if (spaceIndices.length >= 14) {
    anchors.add(spaceIndices[Math.floor(spaceIndices.length * 0.8)]);
  }

  const sortedAnchors = [...anchors].sort((a, b) => a - b);
  let out = '';
  let cursor = 0;
  for (const pos of sortedAnchors) {
    out += cleanText.slice(cursor, pos) + encoded;
    cursor = pos;
  }
  out += cleanText.slice(cursor);
  return out;
}

function decodeBitBlock(rawChars) {
  let rawBits = '';
  for (let i = 0; i < rawChars.length; i += 1) {
    rawBits += rawChars[i] === ONE_BIT ? '1' : '0';
  }

  if (rawBits.length < 16 || rawBits.length % 8 !== 0) {
    return { ok: false, rawBits, error: 'Malformed watermark bit length' };
  }

  const bytes = [];
  for (let i = 0; i < rawBits.length; i += 8) {
    bytes.push(Number.parseInt(rawBits.slice(i, i + 8), 2));
  }

  const providedChecksum = bytes[bytes.length - 1];
  const payloadBuf = Buffer.from(bytes.slice(0, -1));
  const expectedChecksum = computeChecksum(payloadBuf);

  if (providedChecksum !== expectedChecksum) {
    return { ok: false, rawBits, error: 'Watermark checksum verification failed' };
  }

  try {
    const payload = JSON.parse(payloadBuf.toString('utf8'));
    return { ok: true, payload, rawBits, byteLength: payloadBuf.length };
  } catch {
    return { ok: false, rawBits, error: 'Invalid watermark payload JSON' };
  }
}

/**
 * Decodes an embedded zero-width steganographic watermark from pasted exam text.
 * Scans all framed blocks so partial selection clipping one block still succeeds
 * on any intact anchor block.
 */
export function decodeWatermark(text) {
  if (typeof text !== 'string' || text.length === 0) {
    return { found: false, payload: null, rawBits: null };
  }

  const matches = [...text.matchAll(WATERMARK_BLOCK_REGEX)];
  if (matches.length === 0) {
    return { found: false, payload: null, rawBits: null };
  }

  let lastFailure = null;
  for (const match of matches) {
    if (!match[1]) continue;
    const res = decodeBitBlock(match[1]);
    if (res.ok) {
      const { payload, rawBits, byteLength } = res;
      return {
        found: true,
        payload,
        rawBits,
        sessionId: payload.s || null,
        studentCode: payload.u || null,
        examCode: payload.e || null,
        questionId: payload.q || null,
        byteLength,
        visibleTextPreview: stripWatermark(text).trim().slice(0, 160),
      };
    }
    lastFailure = res;
  }

  return {
    found: false,
    payload: null,
    rawBits: lastFailure?.rawBits || null,
    error: lastFailure?.error || 'Watermark verification failed',
  };
}

/**
 * Watermarks every question stem in an exam question array with session-specific
 * invisible steganographic attribution tokens.
 */
export function watermarkExamQuestions(questions, { sessionId, studentCode, examCode }) {
  if (!Array.isArray(questions)) return [];
  const shortSession = String(sessionId || 'unknown').slice(0, 8);
  const studentTag = String(studentCode || 'ANON');
  const examTag = examCode ? String(examCode) : undefined;

  return questions.map((question, idx) => {
    const questionId = question.id || `q${idx + 1}`;
    const payload = {
      s: shortSession,
      u: studentTag,
      ...(examTag ? { e: examTag } : {}),
      q: questionId,
    };

    const clone = { ...question };
    if (typeof clone.stem === 'string') {
      clone.stem = embedWatermark(clone.stem, payload);
    } else if (typeof clone.prompt === 'string') {
      clone.prompt = embedWatermark(clone.prompt, payload);
    } else if (typeof clone.text === 'string') {
      clone.text = embedWatermark(clone.text, payload);
    }
    return clone;
  });
}

/* ============================================================================
 * LAYER 2: DETERMINISTIC VISUAL MICRO-DOT WATERMARK (Base32-Crockford + CRC-8)
 * ============================================================================ */

const CROCKFORD_ALPHABET = '0123456789ABCDEFGHJKMNPQRSTVWXYZ';
const CROCKFORD_MAP = new Map(
  CROCKFORD_ALPHABET.split('').map((ch, idx) => [ch, idx])
);
const VISUAL_WM_VERSION = 1; // 2-bit version tag (0b01)

/**
 * Computes standard CRC-8/SMBUS (polynomial 0x07) over a byte sequence.
 */
function computeCrc8(bytes) {
  let crc = 0x00;
  for (const byte of bytes) {
    crc ^= byte & 0xff;
    for (let bit = 0; bit < 8; bit += 1) {
      crc = crc & 0x80 ? ((crc << 1) ^ 0x07) & 0xff : (crc << 1) & 0xff;
    }
  }
  return crc & 0xff;
}

function encode5BitGroupsToCrockford(bitString) {
  let out = '';
  for (let i = 0; i < bitString.length; i += 5) {
    const idx = Number.parseInt(bitString.slice(i, i + 5), 2);
    out += CROCKFORD_ALPHABET[idx];
  }
  return out;
}

function bytesToBitString(bytes) {
  let bits = '';
  for (const byte of bytes) {
    bits += (byte & 0xff).toString(2).padStart(8, '0');
  }
  return bits;
}

/**
 * Generates a deterministic Visual Micro-Dot Watermark token for a session:
 * - Compact Base32-Crockford forensic code (`VP-XXXX-XXXX-XX`) with CRC-8 verification
 * - 64-bit dot-matrix grid coordinates (`grid: [[x, y], ...]`) for imperceptible
 *   screen overlay rendering that remains recoverable from leaked smartphone photos.
 */
export function generateVisualWatermarkToken({ sessionId, studentCode, examCode } = {}) {
  const normSession = String(sessionId || 'unknown').trim();
  const normStudent = String(studentCode || 'ANON').trim().toUpperCase();
  const normExam = String(examCode || '').trim().toUpperCase();

  const canonicalSeed = `VP-VISUAL-V2|${normSession}|${normStudent}|${normExam}`;
  const digest = crypto.createHash('sha256').update(canonicalSeed, 'utf8').digest();

  // 40-bit (5-byte) forensic fingerprint -> 8 Base32-Crockford characters
  const payloadBytes = digest.subarray(0, 5);
  const crc8 = computeCrc8(payloadBytes);

  const payloadBits = bytesToBitString(payloadBytes); // 40 bits
  const checkValue10Bit = ((VISUAL_WM_VERSION & 0x03) << 8) | (crc8 & 0xff);
  const checkBits = checkValue10Bit.toString(2).padStart(10, '0'); // 10 bits -> 2 Crockford chars

  const encodedPayload = encode5BitGroupsToCrockford(payloadBits); // 8 chars
  const encodedCheck = encode5BitGroupsToCrockford(checkBits); // 2 chars
  const code = `VP-${encodedPayload.slice(0, 4)}-${encodedPayload.slice(4, 8)}-${encodedCheck}`;

  // 64-bit dot-matrix constellation (40-bit payload + 8-bit CRC-8 + 16-bit sync/parity)
  const matrixBytes = Buffer.concat([
    payloadBytes,
    Buffer.from([crc8]),
    digest.subarray(5, 7),
  ]);
  const bits64 = bytesToBitString(matrixBytes);

  const grid = [];
  const normalizedGrid = [];
  for (let idx = 0; idx < 64; idx += 1) {
    if (bits64[idx] === '1') {
      const col = idx % 8;
      const row = Math.floor(idx / 8);
      grid.push([col, row]);
      normalizedGrid.push([
        Number((((col + 0.5) / 8) * 100).toFixed(2)),
        Number((((row + 0.5) / 8) * 100).toFixed(2)),
      ]);
    }
  }

  return {
    code,
    format: 'VP-XXXX-XXXX-XX',
    encoding: 'Base32-Crockford + CRC-8',
    version: VISUAL_WM_VERSION,
    crc8: crc8.toString(16).padStart(2, '0'),
    fingerprintHex: payloadBytes.toString('hex'),
    bitLength: 64,
    bits: bits64,
    gridDimensions: { cols: 8, rows: 8 },
    grid,
    normalizedGrid,
    dotCount: grid.length,
    sessionPrefix: normSession.slice(0, 8),
    studentCode: normStudent,
    examCode: normExam || null,
  };
}

/**
 * Decodes and CRC-8-verifies a Visual Micro-Dot Watermark code (`VP-XXXX-XXXX-XX`).
 * Tolerates case differences, missing hyphens, and Crockford visually ambiguous
 * characters (O -> 0, I/L -> 1) common in manual transcription from leaked photos.
 */
export function decodeVisualWatermarkToken(rawCode) {
  if (typeof rawCode !== 'string' || !rawCode.trim()) {
    return {
      valid: false,
      found: false,
      crcValid: false,
      code: null,
      fingerprintHex: null,
      crc8: null,
      error: 'Visual watermark code is required.',
    };
  }

  let normalized = rawCode.trim().toUpperCase().replace(/[\s_-]+/g, '');
  if (normalized.startsWith('VP')) {
    normalized = normalized.slice(2);
  }
  // Apply standard Crockford Base32 OCR/transcription substitutions
  normalized = normalized.replace(/O/g, '0').replace(/[IL]/g, '1');

  if (normalized.length !== 10) {
    return {
      valid: false,
      found: false,
      crcValid: false,
      code: null,
      fingerprintHex: null,
      crc8: null,
      error: 'Invalid visual watermark length. Expected 10 Base32-Crockford characters (VP-XXXX-XXXX-XX).',
    };
  }

  let allBits = '';
  for (const ch of normalized) {
    const val = CROCKFORD_MAP.get(ch);
    if (val === undefined) {
      return {
        valid: false,
        found: false,
        crcValid: false,
        code: null,
        fingerprintHex: null,
        crc8: null,
        error: `Invalid Crockford Base32 character "${ch}" in visual watermark code.`,
      };
    }
    allBits += val.toString(2).padStart(5, '0');
  }

  const canonicalCode = `VP-${normalized.slice(0, 4)}-${normalized.slice(4, 8)}-${normalized.slice(8, 10)}`;

  // Extract 40-bit payload (5 bytes) and 10-bit version+CRC-8 footer
  const payloadBytes = Buffer.alloc(5);
  for (let i = 0; i < 5; i += 1) {
    payloadBytes[i] = Number.parseInt(allBits.slice(i * 8, (i + 1) * 8), 2);
  }

  const footer10Bit = Number.parseInt(allBits.slice(40, 50), 2);
  const version = (footer10Bit >> 8) & 0x03;
  const providedCrc8 = footer10Bit & 0xff;
  const expectedCrc8 = computeCrc8(payloadBytes);
  const crcValid = version === VISUAL_WM_VERSION && providedCrc8 === expectedCrc8;

  if (!crcValid) {
    return {
      valid: false,
      found: false,
      crcValid: false,
      code: canonicalCode,
      version,
      fingerprintHex: payloadBytes.toString('hex'),
      crc8: providedCrc8.toString(16).padStart(2, '0'),
      expectedCrc8: expectedCrc8.toString(16).padStart(2, '0'),
      error:
        version !== VISUAL_WM_VERSION
          ? `Unsupported visual watermark version (${version}).`
          : 'Visual watermark CRC-8 checksum verification failed (corrupted or invalid code).',
    };
  }

  return {
    valid: true,
    found: true,
    crcValid: true,
    code: canonicalCode,
    version,
    fingerprintHex: payloadBytes.toString('hex'),
    crc8: providedCrc8.toString(16).padStart(2, '0'),
    expectedCrc8: expectedCrc8.toString(16).padStart(2, '0'),
  };
}
