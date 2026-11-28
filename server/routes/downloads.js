import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { Router } from 'express';
import {
  getSessionById,
  getSessionByPairingCode,
  updateSession,
  createEvent,
} from '../db.js';
import { computeRiskLevel } from '../../shared/constants.js';
import {
  sha256Hex,
  hmacSha256Hex,
  timingSafeEqualStr,
} from '../services/crypto.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const PROJECT_ROOT = path.resolve(__dirname, '..', '..');

const EXTENSION_DIR = path.join(PROJECT_ROOT, 'extension');
const DESKTOP_AGENT_DIR = path.join(PROJECT_ROOT, 'desktop-agent');
const ANDROID_DIR = path.join(PROJECT_ROOT, 'mobile-android');
export const ANDROID_APK_PATH = path.join(
  PROJECT_ROOT,
  'mobile-android',
  'dist',
  'veritas-proctor-companion.apk'
);
const ANDROID_APK_FILENAME = 'veritas-proctor-companion-v8.0.0.apk';
const ANDROID_SOURCE_FILENAME = 'veritas-proctor-android-companion-source-v8.0.0.zip';

const EXTENSION_PROVENANCE_SALT = 'veritas-browser-guard-v4.0.0-southern-college';
const DESKTOP_ATTESTATION_SECRET =
  process.env.VERITAS_DESKTOP_ATTESTATION_SECRET ||
  process.env.VERITAS_JWT_SECRET ||
  'veritas-proctor-southern-college-mba-hmac-key-v1';

const IGNORED_NAMES = new Set([
  'node_modules',
  '.git',
  '.DS_Store',
  'Thumbs.db',
  '.env',
  'dist',
]);

const ANDROID_SOURCE_IGNORE = [
  'build',
  '.gradle',
  '.idea',
  'local.properties',
  'node_modules',
  '.git',
  '.DS_Store',
  'Thumbs.db',
  '.env',
  'dist',
];

const HEX64_RE = /^[a-f0-9]{64}$/i;

/** @type {{ cacheKey: string, sizeBytes: number, sha256: string } | null} */
let androidApkMetaCache = null;

function getAndroidApkMetadata() {
  try {
    if (!fs.existsSync(ANDROID_APK_PATH)) {
      androidApkMetaCache = null;
      return { available: false, sizeBytes: 0, sha256: null };
    }
    const stat = fs.statSync(ANDROID_APK_PATH);
    if (!stat.isFile() || stat.size <= 0) {
      androidApkMetaCache = null;
      return { available: false, sizeBytes: 0, sha256: null };
    }
    const cacheKey = `${stat.size}:${stat.mtimeMs}`;
    if (androidApkMetaCache && androidApkMetaCache.cacheKey === cacheKey) {
      return {
        available: true,
        sizeBytes: androidApkMetaCache.sizeBytes,
        sha256: androidApkMetaCache.sha256,
      };
    }
    const sha256 = crypto
      .createHash('sha256')
      .update(fs.readFileSync(ANDROID_APK_PATH))
      .digest('hex');
    androidApkMetaCache = { cacheKey, sizeBytes: stat.size, sha256 };
    return { available: true, sizeBytes: stat.size, sha256 };
  } catch {
    androidApkMetaCache = null;
    return { available: false, sizeBytes: 0, sha256: null };
  }
}

function countPackageFiles(dirPath, extraIgnore = []) {
  if (!fs.existsSync(dirPath)) return { available: false, fileCount: 0, totalBytes: 0 };
  const ignoreSet =
    extraIgnore.length > 0
      ? new Set([...IGNORED_NAMES, ...extraIgnore])
      : IGNORED_NAMES;
  let fileCount = 0;
  let totalBytes = 0;

  function walk(curr) {
    const entries = fs.readdirSync(curr, { withFileTypes: true });
    for (const entry of entries) {
      if (ignoreSet.has(entry.name)) continue;
      const fullPath = path.join(curr, entry.name);
      if (entry.isDirectory()) {
        walk(fullPath);
      } else if (entry.isFile()) {
        fileCount += 1;
        totalBytes += fs.statSync(fullPath).size;
      }
    }
  }

  try {
    walk(dirPath);
    return { available: fileCount > 0, fileCount, totalBytes };
  } catch {
    return { available: false, fileCount: 0, totalBytes: 0 };
  }
}

async function loadZipBuilder() {
  const mod = await import('../services/zipBuilder.js');
  if (typeof mod.zipDirectoryToBuffer !== 'function') {
    throw new Error('zipDirectoryToBuffer export unavailable in zipBuilder.js');
  }
  return mod.zipDirectoryToBuffer;
}

function hmacWithSecret(value, secret) {
  const raw = typeof value === 'string' ? value : JSON.stringify(value);
  return crypto.createHmac('sha256', secret).update(raw, 'utf8').digest('hex');
}

function buildDesktopCanonicalBody(envelope) {
  const body = {
    agentName: envelope.agentName,
    agentVersion: envelope.agentVersion,
    institution: envelope.institution,
    sessionId: envelope.sessionId ?? null,
    examUrl: envelope.examUrl ?? null,
    platform: envelope.platform,
    arch: envelope.arch,
    osRelease: envelope.osRelease,
    hostnameHash: envelope.hostnameHash,
    suspiciousProcesses: Array.isArray(envelope.suspiciousProcesses)
      ? envelope.suspiciousProcesses
      : [],
    displayCount: envelope.displayCount,
    kioskActive: Boolean(envelope.kioskActive),
    contentProtectionActive: Boolean(envelope.contentProtectionActive),
    vmDetected: Boolean(envelope.vmDetected),
    vmHypervisor: envelope.vmHypervisor ?? null,
    issuedAt: envelope.issuedAt,
    nonce: envelope.nonce,
  };

  if (envelope.osRiskScore !== undefined) body.osRiskScore = envelope.osRiskScore;
  if (envelope.osRiskTier !== undefined) body.osRiskTier = envelope.osRiskTier;
  if (envelope.suspiciousPorts !== undefined) body.suspiciousPorts = envelope.suspiciousPorts;
  if (envelope.hardwareDeltaCount !== undefined) body.hardwareDeltaCount = envelope.hardwareDeltaCount;
  if (envelope.foregroundHijackCount !== undefined) body.foregroundHijackCount = envelope.foregroundHijackCount;
  if (envelope.localDecisionSummary !== undefined) body.localDecisionSummary = envelope.localDecisionSummary;

  return JSON.stringify(body);
}

function buildExtensionCanonicalBody(envelope) {
  const bannedTabsOpen = Array.isArray(envelope.bannedTabsOpen) ? envelope.bannedTabsOpen : [];
  const bannedExtensions = Array.isArray(envelope.bannedExtensions) ? envelope.bannedExtensions : [];
  const bannedTabDomains = Array.isArray(envelope.bannedTabDomains)
    ? [...envelope.bannedTabDomains].sort()
    : bannedTabsOpen.map((t) => (typeof t === 'string' ? t : t?.domain)).filter(Boolean).sort();
  const bannedExtensionIds = Array.isArray(envelope.bannedExtensionIds)
    ? [...envelope.bannedExtensionIds].sort()
    : bannedExtensions.map((e) => (typeof e === 'string' ? e : e?.id)).filter(Boolean).sort();

  return JSON.stringify({
    extensionVersion: envelope.extensionVersion,
    extensionId: envelope.extensionId,
    activeSessionId: envelope.activeSessionId ?? null,
    openTabCount: envelope.openTabCount,
    openWindowCount: envelope.openWindowCount,
    displayCount: envelope.displayCount,
    bannedTabDomains,
    bannedExtensionIds,
    splitScreenDetected: Boolean(envelope.splitScreenDetected),
    mainWindowFocused: Boolean(envelope.mainWindowFocused),
    windowFocusLostCount: envelope.windowFocusLostCount,
    focusedMs: envelope.focusedMs,
    unfocusedMs: envelope.unfocusedMs,
    timestamp: envelope.timestamp,
  });
}

/**
 * Builds the canonical JSON payload signed by Native Android Companion's
 * CompanionJsBridge.java with HMAC-SHA256.
 */
export function buildAndroidCanonicalBody(envelope) {
  return JSON.stringify({
    agentName: envelope.agentName,
    agentVersion: envelope.agentVersion,
    institution: envelope.institution,
    packageName: envelope.packageName,
    sessionId: envelope.sessionId ?? null,
    pairingCode: envelope.pairingCode ?? null,
    androidSdk: envelope.androidSdk,
    deviceHash: envelope.deviceHash,
    flagSecureActive: Boolean(envelope.flagSecureActive),
    screenPinned: Boolean(envelope.screenPinned),
    tiltDeltaDeg: envelope.tiltDeltaDeg,
    batteryPct: envelope.batteryPct,
    charging: Boolean(envelope.charging),
    displayCount: envelope.displayCount,
    backgroundSwitchCount: envelope.backgroundSwitchCount,
    multiWindowDetected: Boolean(envelope.multiWindowDetected),
    adbEnabled: Boolean(envelope.adbEnabled),
    emulatorDetected: Boolean(envelope.emulatorDetected),
    issuedAt: envelope.issuedAt,
    nonce: envelope.nonce,
  });
}

/**
 * Generates exact numeric-equivalent JSON canonical candidates for Java double
 * serialization parity (e.g., Java's `0.0` vs JavaScript `JSON.stringify`'s `0`
 * for `tiltDeltaDeg`) without relaxing field order, values, or HMAC security.
 */
function buildAndroidCanonicalCandidates(envelope) {
  const base = buildAndroidCanonicalBody(envelope);
  const candidates = [base];
  const tiltNum = Number(envelope.tiltDeltaDeg);
  if (Number.isFinite(tiltNum)) {
    for (const decimals of [1, 2]) {
      const formatted = tiltNum.toFixed(decimals);
      if (Number(formatted) === tiltNum) {
        const variant = base.replace(
          /"tiltDeltaDeg":-?\d+(?:\.\d+)?/,
          `"tiltDeltaDeg":${formatted}`
        );
        if (variant !== base && !candidates.includes(variant)) {
          candidates.push(variant);
        }
      }
    }
  }
  return candidates;
}

function normalizeNameList(list) {
  if (!Array.isArray(list)) return [];
  const seen = new Set();
  const out = [];
  for (const item of list) {
    const label =
      typeof item === 'string'
        ? item.trim()
        : item && typeof item === 'object'
        ? String(item.label || item.name || item.processName || item.id || '').trim()
        : '';
    if (label && !seen.has(label.toLowerCase())) {
      seen.add(label.toLowerCase());
      out.push(label);
    }
  }
  return out;
}

function verifyAttestationEnvelope(rawBody) {
  const envelope =
    rawBody?.attestation && typeof rawBody.attestation === 'object'
      ? rawBody.attestation
      : rawBody;

  if (!envelope || typeof envelope !== 'object') {
    return { ok: false, status: 400, error: 'Attestation envelope object is required.' };
  }

  // Case 0: Native Android Companion HMAC-SHA256 envelope (mobile-android CompanionJsBridge.java)
  const rawAgentTypeHint = String(
    rawBody?.agentType || envelope.agentType || envelope.type || ''
  ).toLowerCase();
  const looksLikeAndroid =
    envelope.agentName === 'VeritasProctor Android Companion' ||
    rawAgentTypeHint === 'android_companion' ||
    (typeof envelope.signature === 'string' &&
      envelope.packageName === 'edu.southerncollege.veritasproctor' &&
      envelope.deviceHash !== undefined &&
      envelope.nonce !== undefined &&
      envelope.issuedAt !== undefined);

  if (looksLikeAndroid) {
    const providedSig = String(envelope.signature || envelope.hmac || '');
    if (!HEX64_RE.test(providedSig)) {
      return {
        ok: false,
        status: 400,
        error: 'Android Companion attestation requires a 64-hex HMAC-SHA256 signature.',
      };
    }

    const usesNestedPayload =
      envelope.payload &&
      typeof envelope.payload === 'object' &&
      envelope.deviceHash === undefined &&
      envelope.packageName === undefined;
    const sourceObj = usesNestedPayload ? envelope.payload : envelope;

    const candidates = buildAndroidCanonicalCandidates(sourceObj);
    if (usesNestedPayload) {
      const rawPayloadJson = JSON.stringify(envelope.payload);
      if (!candidates.includes(rawPayloadJson)) {
        candidates.push(rawPayloadJson);
      }
    }

    const sigLower = providedSig.toLowerCase();
    const valid = candidates.some(
      (canonical) =>
        timingSafeEqualStr(sigLower, hmacWithSecret(canonical, DESKTOP_ATTESTATION_SECRET)) ||
        timingSafeEqualStr(sigLower, hmacSha256Hex(canonical))
    );

    if (!valid) {
      return {
        ok: false,
        status: 401,
        error: 'Android Companion HMAC-SHA256 signature verification failed (envelope tampered or invalid key).',
      };
    }

    const nowIso = new Date().toISOString();
    const androidVersion = String(
      sourceObj.agentVersion || envelope.agentVersion || envelope.version || '8.0.0'
    );
    const displayCount = Math.max(1, Number(sourceObj.displayCount) || 1);
    const backgroundSwitchCount = Math.max(
      0,
      Number(sourceObj.backgroundSwitchCount) || 0
    );
    const multiWindowDetected = Boolean(sourceObj.multiWindowDetected);
    const flagSecureActive = Boolean(sourceObj.flagSecureActive);
    const screenPinned = Boolean(sourceObj.screenPinned);
    const tiltDeltaDeg = Number.isFinite(Number(sourceObj.tiltDeltaDeg))
      ? Number(sourceObj.tiltDeltaDeg)
      : 0;
    const batteryPct = Number.isFinite(Number(sourceObj.batteryPct))
      ? Math.max(0, Math.min(100, Number(sourceObj.batteryPct)))
      : null;
    const charging = Boolean(sourceObj.charging);
    const adbEnabled = Boolean(sourceObj.adbEnabled);
    const emulatorDetected = Boolean(sourceObj.emulatorDetected);
    const androidSdk = Number.isFinite(Number(sourceObj.androidSdk))
      ? Number(sourceObj.androidSdk)
      : null;
    const packageName = String(
      sourceObj.packageName || 'edu.southerncollege.veritasproctor'
    );
    const deviceHash = sourceObj.deviceHash ? String(sourceObj.deviceHash) : null;

    const androidTamperReasons = [];
    if (backgroundSwitchCount > 0) {
      androidTamperReasons.push(
        `background app switch detected (${backgroundSwitchCount}x)`
      );
    }
    if (multiWindowDetected) {
      androidTamperReasons.push('multi-window / split-screen mode active on companion phone');
    }
    if (displayCount > 1) {
      androidTamperReasons.push(
        `external or virtual display detected on companion phone (${displayCount} displays)`
      );
    }

    const androidTelemetry = {
      androidCompanionVerified: true,
      androidCompanionVersion: androidVersion,
      packageName,
      androidSdk,
      deviceHash,
      flagSecureActive,
      screenPinned,
      tiltDeltaDeg,
      batteryPct,
      charging,
      displayCount,
      backgroundSwitchCount,
      multiWindowDetected,
      adbEnabled,
      emulatorDetected,
    };

    return {
      ok: true,
      agentType: 'android_companion',
      agentName: sourceObj.agentName || envelope.agentName || 'VeritasProctor Android Companion',
      agentVersion: androidVersion,
      algorithm: envelope.algorithm || 'HMAC-SHA256',
      verificationMethod: 'android_companion_hmac_sha256',
      issuedAt: sourceObj.issuedAt || envelope.issuedAt || nowIso,
      sessionId: rawBody?.sessionId || envelope.sessionId || sourceObj.sessionId || null,
      pairingCode:
        rawBody?.pairingCode || envelope.pairingCode || sourceObj.pairingCode || null,
      androidTelemetry,
      androidTamperReasons,
      companionStatusPatch: {
        nativeApp: true,
        clientType: 'android_apk',
        agentName:
          sourceObj.agentName || envelope.agentName || 'VeritasProctor Android Companion',
        agentVersion: androidVersion,
        ...androidTelemetry,
        lastAttestedAt: nowIso,
      },
      environmentPatch: {
        ...androidTelemetry,
        attestationVerified: true,
        lastAttestedAt: nowIso,
      },
      bannedExtensions: [],
      suspiciousProcesses: [],
    };
  }

  // Case 1: Native Desktop Sentinel HMAC-SHA256 envelope (desktop-agent/osSentinel.js)
  const looksLikeDesktop =
    envelope.agentName === 'VeritasProctor Sentinel Desktop' ||
    (typeof envelope.signature === 'string' &&
      envelope.hostnameHash !== undefined &&
      envelope.nonce !== undefined &&
      envelope.issuedAt !== undefined);

  if (looksLikeDesktop) {
    if (typeof envelope.signature !== 'string' || !HEX64_RE.test(envelope.signature)) {
      return { ok: false, status: 400, error: 'Desktop Sentinel attestation requires a 64-hex HMAC-SHA256 signature.' };
    }
    const canonical = buildDesktopCanonicalBody(envelope);
    const expectedServer = hmacWithSecret(canonical, DESKTOP_ATTESTATION_SECRET);
    const expectedFallback = hmacSha256Hex(canonical);
    const sigLower = envelope.signature.toLowerCase();
    const valid =
      timingSafeEqualStr(sigLower, expectedServer) ||
      timingSafeEqualStr(sigLower, expectedFallback);

    if (!valid) {
      return {
        ok: false,
        status: 401,
        error: 'Desktop Sentinel HMAC-SHA256 signature verification failed (envelope tampered or invalid key).',
      };
    }

    const suspiciousProcesses = normalizeNameList(envelope.suspiciousProcesses);
    return {
      ok: true,
      agentType: 'desktop_agent',
      agentName: envelope.agentName || 'VeritasProctor Sentinel Desktop',
      agentVersion: String(envelope.agentVersion || '4.0.0'),
      algorithm: envelope.algorithm || 'HMAC-SHA256',
      verificationMethod: 'desktop_sentinel_hmac_sha256',
      issuedAt: envelope.issuedAt || new Date().toISOString(),
      sessionId: rawBody?.sessionId || envelope.sessionId || null,
      environmentPatch: {
        desktopAgentConnected: true,
        desktopAgentVersion: String(envelope.agentVersion || '4.0.0'),
        attestationVerified: true,
        displayCount: Math.max(1, Number(envelope.displayCount) || 1),
        contentProtectionEnabled: Boolean(envelope.contentProtectionActive),
        clipboardLocked: Boolean(envelope.kioskActive || envelope.clipboardLocked),
        vmDetected: Boolean(envelope.vmDetected),
        suspiciousProcesses,
        lastAttestedAt: new Date().toISOString(),
      },
      bannedExtensions: [],
      suspiciousProcesses,
    };
  }

  // Case 2: Native Browser Guard MV3 SHA-256 salted envelope (extension/background.js)
  const looksLikeExtension =
    envelope.extensionVersion !== undefined &&
    (typeof envelope.attestationDigest === 'string' ||
      typeof envelope.signature === 'string');

  if (looksLikeExtension) {
    const providedDigest = String(envelope.attestationDigest || envelope.signature || '');
    if (!HEX64_RE.test(providedDigest)) {
      return { ok: false, status: 400, error: 'Browser Guard attestation requires a 64-hex SHA-256 digest.' };
    }
    const canonical = buildExtensionCanonicalBody(envelope);
    const expectedSalted = sha256Hex(`${EXTENSION_PROVENANCE_SALT}|${canonical}`);
    const expectedHmac = hmacSha256Hex(canonical);
    const digestLower = providedDigest.toLowerCase();
    const valid =
      timingSafeEqualStr(digestLower, expectedSalted) ||
      timingSafeEqualStr(digestLower, expectedHmac);

    if (!valid) {
      return {
        ok: false,
        status: 401,
        error: 'Browser Guard MV3 SHA-256 attestation digest verification failed (payload mismatch or tampering).',
      };
    }

    const bannedExtensions = normalizeNameList(envelope.bannedExtensions);
    return {
      ok: true,
      agentType: 'browser_extension',
      agentName: 'VeritasProctor Browser Guard (MV3)',
      agentVersion: String(envelope.extensionVersion || '4.0.0'),
      algorithm: envelope.attestationAlgorithm || 'SHA-256',
      verificationMethod: 'browser_guard_salted_sha256',
      issuedAt: envelope.timestamp || new Date().toISOString(),
      sessionId: rawBody?.sessionId || envelope.activeSessionId || envelope.sessionId || null,
      environmentPatch: {
        extensionConnected: true,
        extensionVersion: String(envelope.extensionVersion || '4.0.0'),
        attestationVerified: true,
        openTabCount: Math.max(1, Number(envelope.openTabCount) || 1),
        openWindowCount: Math.max(1, Number(envelope.openWindowCount) || 1),
        displayCount: Math.max(1, Number(envelope.displayCount) || 1),
        bannedExtensions,
        lastAttestedAt: new Date().toISOString(),
      },
      bannedExtensions,
      suspiciousProcesses: [],
    };
  }

  // Case 3: Generic signed structured attestation envelope ({ agentType, version, payload, signature, algorithm })
  const rawAgentType = String(envelope.agentType || envelope.type || envelope.source || '').toLowerCase();
  const isGenericExt = rawAgentType.includes('extension') || rawAgentType.includes('browser_guard');
  const isGenericDesktop = rawAgentType.includes('desktop') || rawAgentType.includes('sentinel');
  const payload = envelope.payload && typeof envelope.payload === 'object' ? envelope.payload : null;
  const sig = String(envelope.signature || envelope.attestationDigest || envelope.hmac || '');

  if (!isGenericExt && !isGenericDesktop) {
    return {
      ok: false,
      status: 400,
      error: 'Unrecognized attestation schema: expected Android Companion, Desktop Sentinel, Browser Guard MV3, or { agentType, payload, signature } envelope.',
    };
  }
  if (!payload) {
    return { ok: false, status: 400, error: 'Attestation envelope requires a non-empty payload object.' };
  }
  if (!HEX64_RE.test(sig)) {
    return { ok: false, status: 400, error: 'Attestation envelope requires a valid 64-hex HMAC-SHA256 or SHA-256 signature.' };
  }

  const alg = String(envelope.algorithm || envelope.attestationAlgorithm || 'HMAC-SHA256').toUpperCase();
  const canonicalPayload = JSON.stringify(payload);
  const sigLower = sig.toLowerCase();

  let valid = false;
  let verificationMethod = 'hmac_sha256';
  if (timingSafeEqualStr(sigLower, hmacSha256Hex(canonicalPayload))) {
    valid = true;
    verificationMethod = 'hmac_sha256';
  } else if (timingSafeEqualStr(sigLower, hmacWithSecret(canonicalPayload, DESKTOP_ATTESTATION_SECRET))) {
    valid = true;
    verificationMethod = 'hmac_sha256_desktop';
  } else if (
    (alg === 'SHA-256' || alg === 'SHA256') &&
    (timingSafeEqualStr(sigLower, sha256Hex(canonicalPayload)) ||
      timingSafeEqualStr(sigLower, sha256Hex(`${EXTENSION_PROVENANCE_SALT}|${canonicalPayload}`)))
  ) {
    valid = true;
    verificationMethod = 'sha256_digest';
  }

  if (!valid) {
    return {
      ok: false,
      status: 401,
      error: 'Attestation cryptographic signature verification failed.',
    };
  }

  const bannedExtensions = normalizeNameList(payload.bannedExtensions);
  const suspiciousProcesses = normalizeNameList(payload.suspiciousProcesses);
  const version = String(envelope.agentVersion || envelope.version || '4.0.0');

  return {
    ok: true,
    agentType: isGenericDesktop ? 'desktop_agent' : 'browser_extension',
    agentName: isGenericDesktop
      ? 'VeritasProctor Sentinel Desktop'
      : 'VeritasProctor Browser Guard (MV3)',
    agentVersion: version,
    algorithm: alg,
    verificationMethod,
    issuedAt: envelope.timestamp || envelope.issuedAt || new Date().toISOString(),
    sessionId: rawBody?.sessionId || envelope.sessionId || payload.sessionId || null,
    environmentPatch: {
      ...(isGenericDesktop
        ? {
            desktopAgentConnected: true,
            desktopAgentVersion: version,
            contentProtectionEnabled: Boolean(
              payload.contentProtectionEnabled ?? payload.contentProtectionActive ?? true
            ),
            clipboardLocked: Boolean(payload.clipboardLocked ?? payload.kioskActive ?? false),
            vmDetected: Boolean(payload.vmDetected ?? false),
            suspiciousProcesses,
          }
        : {
            extensionConnected: true,
            extensionVersion: version,
            openTabCount: Math.max(1, Number(payload.openTabCount) || 1),
            openWindowCount: Math.max(1, Number(payload.openWindowCount) || 1),
            bannedExtensions,
          }),
      ...(payload.displayCount !== undefined
        ? { displayCount: Math.max(1, Number(payload.displayCount) || 1) }
        : {}),
      attestationVerified: true,
      lastAttestedAt: new Date().toISOString(),
    },
    bannedExtensions,
    suspiciousProcesses,
  };
}

export function createDownloadsRouter(wsHub) {
  const router = Router();

  /**
   * GET /api/downloads/info
   * Returns metadata, capabilities, privacy guarantees, file counts, and install steps
   * for VeritasProctor v8.0 downloadable agents & Hybrid PWA + Native APK strategy.
   */
  router.get('/info', (_req, res) => {
    const extStats = countPackageFiles(EXTENSION_DIR);
    const deskStats = countPackageFiles(DESKTOP_AGENT_DIR);
    const apkMeta = getAndroidApkMetadata();
    const androidSourceStats = countPackageFiles(ANDROID_DIR, ANDROID_SOURCE_IGNORE);

    return res.json({
      version: '8.0.0',
      generatedAt: new Date().toISOString(),
      browserExtension: {
        id: 'veritas-browser-guard-mv3',
        name: 'VeritasProctor Browser Guard (Chrome / Edge / Brave MV3)',
        version: '4.0.0',
        downloadUrl: '/api/downloads/extension.zip',
        filename: 'veritas-proctor-browser-guard-mv3.zip',
        available: extStats.available,
        fileCount: extStats.fileCount,
        sizeBytes: extStats.totalBytes,
        browsers: ['Google Chrome 120+', 'Microsoft Edge 120+', 'Brave 1.60+', 'Chromium MV3'],
        capabilities: [
          'Real-time open tab, window & split-screen environment auditing via chrome.tabs & chrome.windows',
          'Enabled extension compliance scan against prohibited AI assistant & homework-solver signatures (ChatGPT, Claude, Monica, Sider, Chegg, CourseHero, OCR helpers)',
          'Multi-display enumeration via chrome.system.display',
          'Active-window focus & tab-switch dwell telemetry with cryptographic SHA-256 provenance digests',
          'Automatic postMessage bridge directly into the Southern College VeritasProctor ExamRoom',
        ],
        privacyGuarantee:
          'Zero browsing history or benign URLs ever leave the device. Only aggregate tab/window counts and matches against institutional prohibited AI/cheat lists are attested strictly while an MBA exam lock is active.',
        installSteps: [
          'Click Download Browser Guard (.zip) and extract the archive to a local folder.',
          'Open chrome://extensions (or edge://extensions / brave://extensions) in your browser.',
          'Enable Developer Mode in the top-right corner of the Extensions page.',
          'Click "Load unpacked" and select the extracted veritas-proctor-browser-guard-mv3 folder.',
          'Return to VeritasProctor ExamRoom — the Browser Guard Verified badge activates automatically.',
        ],
      },
      desktopAgent: {
        id: 'veritas-sentinel-desktop',
        name: 'VeritasProctor Sentinel Secure Browser & OS Agent',
        version: '7.0.0',
        downloadUrl: '/api/downloads/desktop-agent.zip',
        filename: 'veritas-proctor-sentinel-desktop.zip',
        available: deskStats.available,
        fileCount: deskStats.fileCount,
        sizeBytes: deskStats.totalBytes,
        supportedPlatforms: ['Windows 10/11', 'macOS 13+', 'Linux'],
        capabilities: [
          'Embedded Lightweight Local AI + Deterministic Decision Engine (12→16→4 Float32 MLP + hard rules running natively in 0.02 ms)',
          'Technique-Based Capture-Excluded Overlay Scanner (Windows WDA_EXCLUDEFROMCAPTURE 0x11, macOS kCGWindowSharingState==0, click-through topmost windows — catches renamed RuntimeBroker/Cluely overlays)',
          'Active Loopback HTTP Local-LLM Prober (/api/tags & /v1/models on Ollama :11434, LM Studio :1234, llama.cpp :8080, Jan :1337, LocalAI :5000) + 13-port TCP scanner (VNC/RDP/proxies)',
          '53 OS process & stealth AI overlay signatures, active foreground focus-steal auditor, USB/HDMI capture-card hot-plug detector & Pre-Flight Kill-Gate',
          'Electron setContentProtection, strict origin allowlist, @electron/fuses binary hardening (RunAsNode=false, ASAR integrity), startup anti-debug flags & HMAC-SHA256 signed attestations',
        ],
        privacyGuarantee:
          'Runs strictly on demand for the duration of your examination with zero persistent background daemon, zero filesystem inspection, and process-name signature matching only.',
        installSteps: [
          'Click Download Sentinel Desktop (.zip) and extract the archive.',
          'Open a terminal inside the extracted veritas-proctor-sentinel-desktop folder.',
          'Run `npm install && npm start` (or run `node osSentinel.js` for standalone CLI diagnostics).',
          'Launch your Southern College MBA exam URL from Sentinel or verify the Desktop Sentinel Connected badge in onboarding.',
        ],
      },
      androidApk: {
        id: 'veritas-android-companion-apk',
        name: 'VeritasProctor Android Companion (.apk)',
        packageName: 'edu.southerncollege.veritasproctor',
        version: '8.0.0',
        minAndroidVersion: 'Android 8.0 (API 26)',
        targetSdk: 35,
        downloadUrl: '/api/downloads/companion.apk',
        sourceDownloadUrl: '/api/downloads/android-source.zip',
        filename: ANDROID_APK_FILENAME,
        available: apkMeta.available,
        sizeBytes: apkMeta.sizeBytes,
        sha256: apkMeta.sha256,
        sourceAvailable: androidSourceStats.available,
        sourceFileCount: androidSourceStats.fileCount,
        sourceSizeBytes: androidSourceStats.totalBytes,
        capabilities: [
          'Hardware-enforced WindowManager FLAG_SECURE preventing screenshots, screen recording, and recent-apps thumbnail leakage',
          'Android Screen Pinning / Lock Task support plus OS-level multi-window, split-screen, and external display detection',
          'Native accelerometer/gyroscope tilt-delta tamper telemetry, battery & charging monitoring, and background app-switch counting',
          'Device integrity posture checks (USB ADB debugging & emulator detection) bundled into signed HMAC-SHA256 attestations via CompanionJsBridge',
          'Full Android Studio project source archive (/api/downloads/android-source.zip) available for institutional customization and enterprise keystore signing',
        ],
        privacyGuarantee:
          'Strict exam-scoped peripheral camera wrapper with zero access to personal apps, contacts, SMS, photos, or location. Only hardware lock posture, tilt-delta telemetry, and paired exam camera feeds operate while actively paired.',
        installSteps: [
          'Download veritas-proctor-companion-v8.0.0.apk directly onto an Android 8.0+ (API 26+) device or deploy via Southern College MDM.',
          'Verify the SHA-256 digest (also exposed via the X-Veritas-APK-SHA256 HTTP response header) against institutional release records.',
          'Open the downloaded .apk and approve "Install unknown apps" for your browser or file manager if prompted.',
          'Launch VeritasProctor Companion, grant Camera permission, and enter or scan the 6-character ExamRoom pairing code.',
          'Position the phone in a stable desk-side stand — the Native Android Companion Verified badge activates automatically.',
        ],
      },
      mobilePwa: {
        id: 'veritas-mobile-companion-pwa',
        name: 'VeritasProctor Mobile Companion PWA (Zero-Install iOS & Android)',
        version: '8.0.0',
        strategy: 'Hybrid PWA + Native APK',
        launchUrl: '/companion',
        manifestUrl: '/manifest.webmanifest',
        available: true,
        supportedPlatforms: [
          'iOS 16+ Safari (Add to Home Screen)',
          'iPadOS 16+ Safari (Add to Home Screen)',
          'Android 8.0+ Chrome / Edge / Brave (Installable PWA)',
        ],
        capabilities: [
          'Zero-install instant peripheral pairing via QR code or 6-character code at /companion with WebRTC & WebSocket desk-camera streaming',
          'Standards-based Progressive Web App backed by manifest.webmanifest for standalone fullscreen Add-to-Home-Screen launch with zero App Store friction',
          'Browser Screen Wake Lock, DeviceOrientation gyroscope tilt-lock monitoring, Page Visibility background-switch detection, and edge telemetry',
          'Universal BYOD coverage for iOS/iPadOS candidates and locked-down devices where sideloading native APK packages is restricted',
        ],
        hybridStrategyNote:
          'Southern College deploys a Hybrid PWA + Native APK companion strategy: iOS Safari and zero-install Android Chrome candidates pair instantaneously via the /companion PWA (manifest.webmanifest + Add-to-Home-Screen), while high-stakes MBA Android candidates can optionally install the signed Native Android Companion (.apk) for OS-enforced FLAG_SECURE protection, Screen Pinning, multi-window/display auditing, and HMAC-SHA256 hardware attestation.',
        privacyGuarantee:
          'Executes strictly inside the mobile browser sandbox with zero persistent background services, zero access to personal files or notifications, and camera permissions restricted solely to the active paired exam session.',
        installSteps: [
          'Scan the ExamRoom QR code or navigate to /companion in Safari (iOS/iPadOS) or Chrome (Android).',
          'On iOS Safari: tap Share → "Add to Home Screen" to launch VeritasProctor Companion in standalone fullscreen mode via manifest.webmanifest.',
          'On Android Chrome: tap Menu (⋮) → "Install app" / "Add to Home screen" for zero-install PWA mode, or install the Native Android .apk above for FLAG_SECURE hardening.',
          'Enter the 6-character pairing code from your MBA ExamRoom and position the phone to frame your desk and workspace.',
        ],
      },
    });
  });

  /**
   * GET /api/downloads/extension.zip
   * Packages /extension on demand into a spec-compliant PKZIP archive.
   */
  router.get('/extension.zip', async (_req, res, next) => {
    try {
      if (!fs.existsSync(EXTENSION_DIR)) {
        return res.status(503).json({
          error: 'VeritasProctor Browser Guard extension package is not currently available on disk.',
        });
      }
      const zipDirectoryToBuffer = await loadZipBuilder();
      const zipBuffer = await zipDirectoryToBuffer(EXTENSION_DIR, {
        prefix: 'veritas-proctor-browser-guard-mv3',
        ignore: ['node_modules', '.git', '.DS_Store', 'Thumbs.db'],
      });

      res.setHeader('Content-Type', 'application/zip');
      res.setHeader(
        'Content-Disposition',
        'attachment; filename="veritas-proctor-browser-guard-mv3.zip"'
      );
      res.setHeader('Content-Length', String(zipBuffer.length));
      res.setHeader('Cache-Control', 'no-store');
      return res.send(zipBuffer);
    } catch (err) {
      return next(err);
    }
  });

  /**
   * GET /api/downloads/desktop-agent.zip
   * Packages /desktop-agent on demand into a spec-compliant PKZIP archive.
   */
  router.get('/desktop-agent.zip', async (_req, res, next) => {
    try {
      if (!fs.existsSync(DESKTOP_AGENT_DIR)) {
        return res.status(503).json({
          error: 'VeritasProctor Sentinel Desktop package is not currently available on disk.',
        });
      }
      const zipDirectoryToBuffer = await loadZipBuilder();
      const zipBuffer = await zipDirectoryToBuffer(DESKTOP_AGENT_DIR, {
        prefix: 'veritas-proctor-sentinel-desktop',
        ignore: ['node_modules', '.git', '.DS_Store', 'Thumbs.db', 'dist'],
      });

      res.setHeader('Content-Type', 'application/zip');
      res.setHeader(
        'Content-Disposition',
        'attachment; filename="veritas-proctor-sentinel-desktop.zip"'
      );
      res.setHeader('Content-Length', String(zipBuffer.length));
      res.setHeader('Cache-Control', 'no-store');
      return res.send(zipBuffer);
    } catch (err) {
      return next(err);
    }
  });

  /**
   * GET /api/downloads/companion.apk
   * Streams the compiled Native Android Companion APK binary with integrity headers.
   */
  router.get('/companion.apk', (req, res, next) => {
    try {
      const apkMeta = getAndroidApkMetadata();
      if (!apkMeta.available) {
        return res.status(404).json({
          error:
            'VeritasProctor Android Companion (.apk) binary is not currently built on disk. Build mobile-android/dist/veritas-proctor-companion.apk or download /api/downloads/android-source.zip.',
          sourceDownloadUrl: '/api/downloads/android-source.zip',
          pwaCompanionUrl: '/companion',
        });
      }

      res.status(200);
      res.setHeader('Content-Type', 'application/vnd.android.package-archive');
      res.setHeader(
        'Content-Disposition',
        `attachment; filename="${ANDROID_APK_FILENAME}"`
      );
      res.setHeader('Content-Length', String(apkMeta.sizeBytes));
      res.setHeader('X-Content-Type-Options', 'nosniff');
      res.setHeader('X-Veritas-APK-SHA256', apkMeta.sha256);
      res.setHeader('Cache-Control', 'no-store');

      if (req.method === 'HEAD') {
        return res.end();
      }

      const stream = fs.createReadStream(ANDROID_APK_PATH);
      stream.on('error', (err) => {
        if (!res.headersSent) {
          return next(err);
        }
        res.destroy(err);
      });
      return stream.pipe(res);
    } catch (err) {
      return next(err);
    }
  });

  /**
   * GET /api/downloads/android-source.zip
   * Packages mobile-android/ project source (excluding build/ and .gradle/) for
   * institutional Android Studio customization & enterprise keystore signing.
   */
  router.get('/android-source.zip', async (_req, res, next) => {
    try {
      const sourceStats = countPackageFiles(ANDROID_DIR, ANDROID_SOURCE_IGNORE);
      if (!sourceStats.available) {
        return res.status(404).json({
          error:
            'VeritasProctor Android Companion source project (mobile-android/) is not currently available on disk.',
        });
      }

      const zipDirectoryToBuffer = await loadZipBuilder();
      const zipBuffer = await zipDirectoryToBuffer(ANDROID_DIR, {
        prefix: 'veritas-proctor-android-companion',
        ignore: ANDROID_SOURCE_IGNORE,
      });

      res.setHeader('Content-Type', 'application/zip');
      res.setHeader(
        'Content-Disposition',
        `attachment; filename="${ANDROID_SOURCE_FILENAME}"`
      );
      res.setHeader('Content-Length', String(zipBuffer.length));
      res.setHeader('X-Content-Type-Options', 'nosniff');
      res.setHeader('Cache-Control', 'no-store');
      return res.send(zipBuffer);
    } catch (err) {
      return next(err);
    }
  });

  /**
   * POST /api/downloads/verify-attestation
   * Cryptographically verifies an Android Companion (HMAC-SHA256), Extension (SHA-256
   * salted digest), or Desktop Sentinel (HMAC-SHA256) attestation envelope and
   * optionally attaches it to an active session.
   */
  router.post('/verify-attestation', (req, res) => {
    const result = verifyAttestationEnvelope(req.body);
    if (!result.ok) {
      return res.status(result.status || 400).json({
        verified: false,
        error: result.error,
      });
    }

    let updatedSession = null;
    let anomalyEvent = null;
    let attachedToSession = null;
    let mergedEnvironment = result.environmentPatch;
    let mergedCompanionStatus = result.companionStatusPatch || null;

    let session = null;
    if (result.sessionId) {
      session = getSessionById(result.sessionId);
      if (!session) {
        return res.status(404).json({
          verified: true,
          error: `Attestation signature verified, but session "${result.sessionId}" was not found.`,
        });
      }
    } else if (result.pairingCode) {
      session = getSessionByPairingCode(result.pairingCode);
    }

    if (session) {
      const nowIso = new Date().toISOString();
      const prevTelemetry =
        session.behavioralTelemetry && typeof session.behavioralTelemetry === 'object'
          ? session.behavioralTelemetry
          : {};
      const prevEnv =
        prevTelemetry.environment || prevTelemetry.environmentAttestation || {};
      mergedEnvironment = {
        ...prevEnv,
        ...result.environmentPatch,
      };

      const nextTelemetry = {
        ...prevTelemetry,
        environment: mergedEnvironment,
        updatedAt: nowIso,
      };

      const sessionUpdatePatch = {
        behavioralTelemetry: nextTelemetry,
      };

      if (result.companionStatusPatch) {
        mergedCompanionStatus = {
          ...(session.companionStatus && typeof session.companionStatus === 'object'
            ? session.companionStatus
            : {}),
          ...result.companionStatusPatch,
        };
        sessionUpdatePatch.companionStatus = mergedCompanionStatus;
      }

      updatedSession = updateSession(session.id, sessionUpdatePatch);
      attachedToSession = session.id;

      if (
        result.agentType === 'android_companion' &&
        Array.isArray(result.androidTamperReasons) &&
        result.androidTamperReasons.length > 0
      ) {
        const t = result.androidTelemetry;
        const severity =
          t.multiWindowDetected || t.displayCount > 1 || t.backgroundSwitchCount >= 2
            ? 'critical'
            : 'high';
        anomalyEvent = createEvent({
          sessionId: session.id,
          timestamp: nowIso,
          source: 'companion_cam',
          eventType: 'android_companion_tamper',
          severity,
          confidence: 0.99,
          description: `${result.agentName} cryptographic attestation detected companion tamper condition(s): ${result.androidTamperReasons.join('; ')}.`,
          metadata: {
            agentType: result.agentType,
            agentVersion: result.agentVersion,
            verificationMethod: result.verificationMethod,
            packageName: t.packageName,
            androidSdk: t.androidSdk,
            deviceHash: t.deviceHash,
            flagSecureActive: t.flagSecureActive,
            screenPinned: t.screenPinned,
            tiltDeltaDeg: t.tiltDeltaDeg,
            batteryPct: t.batteryPct,
            charging: t.charging,
            displayCount: t.displayCount,
            backgroundSwitchCount: t.backgroundSwitchCount,
            multiWindowDetected: t.multiWindowDetected,
            adbEnabled: t.adbEnabled,
            emulatorDetected: t.emulatorDetected,
            reasons: result.androidTamperReasons,
          },
        });

        const penalty = severity === 'critical' ? 16 : 10;
        const nextTrust = Math.max(0, Math.round(updatedSession.trustScore - penalty));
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
          },
          timestamp: nowIso,
        });
      } else {
        const violations = [
          ...result.bannedExtensions.map((x) => `banned extension: ${x}`),
          ...result.suspiciousProcesses.map((x) => `prohibited OS process: ${x}`),
        ];

        if (violations.length > 0) {
          anomalyEvent = createEvent({
            sessionId: session.id,
            timestamp: nowIso,
            source: 'browser',
            eventType: 'attestation_violation_detected',
            severity: 'critical',
            confidence: 0.99,
            description: `${result.agentName} cryptographic attestation detected prohibited environment item(s): ${violations.join('; ')}.`,
            metadata: {
              agentType: result.agentType,
              agentVersion: result.agentVersion,
              verificationMethod: result.verificationMethod,
              bannedExtensions: result.bannedExtensions,
              suspiciousProcesses: result.suspiciousProcesses,
            },
          });

          const nextTrust = Math.max(0, Math.round(updatedSession.trustScore - 16));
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
            },
            timestamp: nowIso,
          });
        }
      }

      wsHub?.broadcastToProctors(session.id, {
        type: 'environment_attested',
        sessionId: session.id,
        payload: {
          agentType: result.agentType,
          agentVersion: result.agentVersion,
          verificationMethod: result.verificationMethod,
          environment: mergedEnvironment,
          ...(mergedCompanionStatus ? { companionStatus: mergedCompanionStatus } : {}),
        },
        timestamp: nowIso,
      });
    }

    return res.json({
      verified: true,
      agentType: result.agentType,
      agentName: result.agentName,
      agentVersion: result.agentVersion,
      algorithm: result.algorithm,
      verificationMethod: result.verificationMethod,
      issuedAt: result.issuedAt,
      attachedToSession,
      environmentAttestation: mergedEnvironment,
      ...(mergedCompanionStatus ? { companionStatus: mergedCompanionStatus } : {}),
      anomalyEvent,
      ...(updatedSession ? { session: updatedSession } : {}),
    });
  });

  return router;
}
