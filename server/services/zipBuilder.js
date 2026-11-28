/**
 * VeritasProctor — Pure-Node Zero-Dependency PKZIP Archive Builder
 * ============================================================================
 * Spec-compliant PKZIP 2.0 archive generator using ONLY Node.js 22 built-ins
 * (`node:zlib`, `node:fs`, `node:path`) and an IEEE 802.3 CRC-32 table.
 *
 * Used to package downloadable institutional add-ons on demand:
 *   - VeritasProctor Browser Guard MV3 Extension (`extension/`)
 *   - VeritasProctor Sentinel Desktop Kiosk Agent (`desktop-agent/`)
 *
 * Binary Structure (APPNOTE.TXT):
 *   [Local File Header 0x04034b50 + filename + payload] × N
 *   [Central Directory Header 0x02014b50 + filename] × N
 *   [End of Central Directory Record 0x06054b50]
 */

import fs from 'node:fs';
import path from 'node:path';
import { deflateRawSync } from 'node:zlib';

const LOCAL_FILE_HEADER_SIG = 0x04034b50;
const CENTRAL_DIR_HEADER_SIG = 0x02014b50;
const EOCD_SIG = 0x06054b50;

const VERSION_MADE_BY_UNIX = (3 << 8) | 20; // UNIX (3), PKZIP 2.0 (20)
const VERSION_NEEDED = 20; // PKZIP 2.0 (supports STORE & DEFLATE)
const UTF8_FLAG = 0x0800; // General Purpose Bit 11 (Language Encoding Flag)
const METHOD_STORE = 0;
const METHOD_DEFLATE = 8;

const DEFAULT_IGNORE_NAMES = new Set([
  'node_modules',
  '.git',
  '.DS_Store',
  'Thumbs.db',
  '.env',
  'dist',
]);

/**
 * Precomputed IEEE 802.3 CRC-32 lookup table (reflected polynomial 0xEDB88320).
 */
const CRC32_TABLE = new Uint32Array(256);
for (let i = 0; i < 256; i += 1) {
  let c = i;
  for (let k = 0; k < 8; k += 1) {
    c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  }
  CRC32_TABLE[i] = c >>> 0;
}

/**
 * Computes unsigned IEEE 802.3 CRC-32 checksum for a Buffer / Uint8Array.
 */
export function crc32(input) {
  const buf = Buffer.isBuffer(input) ? input : Buffer.from(input);
  let crc = 0xffffffff;
  for (let i = 0; i < buf.length; i += 1) {
    crc = CRC32_TABLE[(crc ^ buf[i]) & 0xff] ^ (crc >>> 8);
  }
  return (crc ^ 0xffffffff) >>> 0;
}

/**
 * Converts a JS Date to MS-DOS packed date & time fields required by PKZIP.
 */
function toDosDateTime(dateInput) {
  const d = dateInput instanceof Date && !Number.isNaN(dateInput.getTime())
    ? dateInput
    : new Date();

  const year = Math.max(1980, Math.min(2107, d.getFullYear()));
  const month = d.getMonth() + 1;
  const day = d.getDate();
  const hours = d.getHours();
  const minutes = d.getMinutes();
  const seconds = Math.floor(d.getSeconds() / 2);

  const dosTime = ((hours & 0x1f) << 11) | ((minutes & 0x3f) << 5) | (seconds & 0x1f);
  const dosDate = (((year - 1980) & 0x7f) << 9) | ((month & 0x0f) << 5) | (day & 0x1f);

  return { dosTime, dosDate };
}

/**
 * Normalizes archive entry paths to safe forward-slash relative POSIX paths.
 */
function normalizeEntryName(rawName) {
  if (typeof rawName !== 'string' || !rawName.trim()) {
    throw new Error('ZIP entry must have a non-empty string name');
  }
  const normalized = rawName
    .replace(/\\/g, '/')
    .replace(/^\/+/, '')
    .replace(/^\.\//, '');

  const segments = normalized.split('/').filter(Boolean);
  if (segments.length === 0 || segments.some((seg) => seg === '..')) {
    throw new Error(`Unsafe ZIP entry path: "${rawName}"`);
  }
  return segments.join('/');
}

/**
 * Builds a complete, spec-compliant PKZIP archive Buffer from an array of
 * entries: `[{ name: string, data: Buffer | Uint8Array | string, mtime?: Date, mode?: number }]`.
 */
export function buildZipBuffer(entries) {
  if (!Array.isArray(entries)) {
    throw new TypeError('buildZipBuffer(entries) requires an array of entry objects');
  }

  const localChunks = [];
  const centralChunks = [];
  let localOffset = 0;

  for (const entry of entries) {
    const cleanName = normalizeEntryName(entry.name);
    const nameBuf = Buffer.from(cleanName, 'utf8');
    const rawData = Buffer.isBuffer(entry.data)
      ? entry.data
      : entry.data instanceof Uint8Array
      ? Buffer.from(entry.data)
      : Buffer.from(String(entry.data ?? ''), 'utf8');

    const checksum = crc32(rawData);
    const uncompressedSize = rawData.length;

    let compressionMethod = METHOD_STORE;
    let payload = rawData;

    if (uncompressedSize > 0) {
      const deflated = deflateRawSync(rawData, { level: 6 });
      if (deflated.length < uncompressedSize) {
        compressionMethod = METHOD_DEFLATE;
        payload = deflated;
      }
    }

    const compressedSize = payload.length;
    const { dosTime, dosDate } = toDosDateTime(entry.mtime);
    const unixMode = Number.isInteger(entry.mode) ? entry.mode : 0o100644;
    const externalAttrs = ((unixMode & 0xffff) << 16) >>> 0;

    // 1. Local File Header (30 bytes + filename)
    const localHeader = Buffer.alloc(30);
    localHeader.writeUInt32LE(LOCAL_FILE_HEADER_SIG, 0);
    localHeader.writeUInt16LE(VERSION_NEEDED, 4);
    localHeader.writeUInt16LE(UTF8_FLAG, 6);
    localHeader.writeUInt16LE(compressionMethod, 8);
    localHeader.writeUInt16LE(dosTime, 10);
    localHeader.writeUInt16LE(dosDate, 12);
    localHeader.writeUInt32LE(checksum, 14);
    localHeader.writeUInt32LE(compressedSize, 18);
    localHeader.writeUInt32LE(uncompressedSize, 22);
    localHeader.writeUInt16LE(nameBuf.length, 26);
    localHeader.writeUInt16LE(0, 28); // extra field length

    localChunks.push(localHeader, nameBuf, payload);

    // 2. Central Directory File Header (46 bytes + filename)
    const centralHeader = Buffer.alloc(46);
    centralHeader.writeUInt32LE(CENTRAL_DIR_HEADER_SIG, 0);
    centralHeader.writeUInt16LE(VERSION_MADE_BY_UNIX, 4);
    centralHeader.writeUInt16LE(VERSION_NEEDED, 6);
    centralHeader.writeUInt16LE(UTF8_FLAG, 8);
    centralHeader.writeUInt16LE(compressionMethod, 10);
    centralHeader.writeUInt16LE(dosTime, 12);
    centralHeader.writeUInt16LE(dosDate, 14);
    centralHeader.writeUInt32LE(checksum, 16);
    centralHeader.writeUInt32LE(compressedSize, 20);
    centralHeader.writeUInt32LE(uncompressedSize, 24);
    centralHeader.writeUInt16LE(nameBuf.length, 28);
    centralHeader.writeUInt16LE(0, 30); // extra field length
    centralHeader.writeUInt16LE(0, 32); // file comment length
    centralHeader.writeUInt16LE(0, 34); // disk number start
    centralHeader.writeUInt16LE(0, 36); // internal file attributes
    centralHeader.writeUInt32LE(externalAttrs, 38);
    centralHeader.writeUInt32LE(localOffset, 42);

    centralChunks.push(centralHeader, nameBuf);
    localOffset += localHeader.length + nameBuf.length + payload.length;
  }

  const centralDirBuffer = Buffer.concat(centralChunks);
  const centralDirOffset = localOffset;
  const centralDirSize = centralDirBuffer.length;

  // 3. End of Central Directory Record (22 bytes)
  const eocd = Buffer.alloc(22);
  eocd.writeUInt32LE(EOCD_SIG, 0);
  eocd.writeUInt16LE(0, 4); // number of this disk
  eocd.writeUInt16LE(0, 6); // disk where central directory starts
  eocd.writeUInt16LE(entries.length, 8);
  eocd.writeUInt16LE(entries.length, 10);
  eocd.writeUInt32LE(centralDirSize, 12);
  eocd.writeUInt32LE(centralDirOffset, 16);
  eocd.writeUInt16LE(0, 20); // comment length

  return Buffer.concat([...localChunks, centralDirBuffer, eocd]);
}

function shouldIgnore(name, relPath, ignoreList) {
  if (DEFAULT_IGNORE_NAMES.has(name)) return true;
  for (const rule of ignoreList) {
    if (typeof rule === 'string') {
      if (name === rule || relPath === rule || relPath.startsWith(`${rule}/`)) {
        return true;
      }
    } else if (rule instanceof RegExp) {
      if (rule.test(name) || rule.test(relPath)) {
        return true;
      }
    }
  }
  return false;
}

/**
 * Recursively zips a directory into a spec-compliant PKZIP Buffer,
 * automatically skipping `node_modules`, `.git`, `.DS_Store`, `Thumbs.db`, etc.
 *
 * @param {string} dirPath Directory to archive
 * @param {{ prefix?: string, ignore?: Array<string|RegExp> }} [options]
 * @returns {Buffer}
 */
export function zipDirectoryToBuffer(dirPath, { prefix = '', ignore = [] } = {}) {
  const absRoot = path.resolve(dirPath);
  if (!fs.existsSync(absRoot) || !fs.statSync(absRoot).isDirectory()) {
    throw new Error(`Directory not found for zip packaging: ${absRoot}`);
  }

  const cleanPrefix = prefix
    ? `${prefix.replace(/\\/g, '/').replace(/^\/+|\/+$/g, '')}/`
    : '';
  const ignoreList = Array.isArray(ignore) ? ignore : [];
  const entries = [];

  function walk(currentDir, relBase) {
    const dirEntries = fs
      .readdirSync(currentDir, { withFileTypes: true })
      .sort((a, b) => a.name.localeCompare(b.name));

    for (const dirent of dirEntries) {
      const relPath = relBase ? `${relBase}/${dirent.name}` : dirent.name;
      if (shouldIgnore(dirent.name, relPath, ignoreList)) {
        continue;
      }
      const fullPath = path.join(currentDir, dirent.name);
      if (dirent.isDirectory()) {
        walk(fullPath, relPath);
      } else if (dirent.isFile()) {
        const stat = fs.statSync(fullPath);
        entries.push({
          name: `${cleanPrefix}${relPath}`,
          data: fs.readFileSync(fullPath),
          mtime: stat.mtime,
          mode: stat.mode,
        });
      }
    }
  }

  walk(absRoot, '');
  return buildZipBuffer(entries);
}
