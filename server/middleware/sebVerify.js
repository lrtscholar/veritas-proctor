import crypto from 'node:crypto';
import { INSTITUTION } from '../../shared/constants.js';

/**
 * Computes a deterministic SHA-256 Safe Exam Browser Config Key (CK)
 * for an exam when an explicit Config Key is not stored.
 */
export function computeSebConfigKey(exam = {}) {
  if (exam.sebConfigKey || exam.seb_config_key) {
    return String(exam.sebConfigKey || exam.seb_config_key).trim().toLowerCase();
  }
  const seed = [
    'VeritasProctor-SEB-CK-v1',
    INSTITUTION.name,
    exam.id || '',
    exam.code || '',
    exam.strictnessProfile || exam.strictness_profile || 'standard_mba',
    exam.requireScreenShare || exam.require_screen_share ? '1' : '0',
    exam.requireCompanion || exam.require_companion ? '1' : '0',
  ].join('|');

  return crypto.createHash('sha256').update(seed, 'utf8').digest('hex');
}

/**
 * ETH Zurich Safe Exam Browser specification:
 * X-SafeExamBrowser-RequestHash = SHA256(fullUrl + browserExamKey) (lowercase hex).
 */
export function computeSebRequestHash(fullUrl, browserExamKey) {
  const raw = `${String(fullUrl ?? '')}${String(browserExamKey ?? '')}`;
  return crypto.createHash('sha256').update(raw, 'utf8').digest('hex').toLowerCase();
}

/**
 * ETH Zurich Safe Exam Browser specification:
 * X-SafeExamBrowser-ConfigKeyHash = SHA256(fullUrl + configKey) (lowercase hex).
 */
export function computeSebConfigKeyHash(fullUrl, configKey) {
  const raw = `${String(fullUrl ?? '')}${String(configKey ?? '')}`;
  return crypto.createHash('sha256').update(raw, 'utf8').digest('hex').toLowerCase();
}

/**
 * Constant-time comparison of two hex hash strings using crypto.timingSafeEqual.
 */
function timingSafeHexEqual(provided, expected) {
  if (typeof provided !== 'string' || typeof expected !== 'string') return false;
  const normA = provided.trim().toLowerCase();
  const normB = expected.trim().toLowerCase();
  if (!normA || !normB || normA.length !== normB.length) return false;

  const bufA = Buffer.from(normA, 'utf8');
  const bufB = Buffer.from(normB, 'utf8');
  if (bufA.length !== bufB.length) return false;

  return crypto.timingSafeEqual(bufA, bufB);
}

/**
 * Verifies ETH Zurich Safe Exam Browser cryptographic request headers
 * (`X-SafeExamBrowser-RequestHash` and/or `X-SafeExamBrowser-ConfigKeyHash`)
 * using constant-time `crypto.timingSafeEqual`.
 *
 * Validation rules:
 * - At least one header must be provided and match its expected key hash.
 * - If BOTH headers are provided, BOTH must match their respective expected hashes
 *   (a tampered second header is always rejected).
 */
export function verifySebHeaders({
  url,
  requestHashHeader = '',
  configKeyHashHeader = '',
  expectedBek = '',
  expectedConfigKey = '',
} = {}) {
  const normalizedUrl = String(url ?? '').trim();
  const reqHeader = String(requestHashHeader ?? '').trim().toLowerCase();
  const cfgHeader = String(configKeyHashHeader ?? '').trim().toLowerCase();

  const requestHashProvided = reqHeader.length > 0;
  const configKeyHashProvided = cfgHeader.length > 0;

  if (!normalizedUrl) {
    return {
      valid: false,
      matchedMode: 'none',
      requestHashValid: false,
      configKeyHashValid: false,
      requestHashProvided,
      configKeyHashProvided,
      url: normalizedUrl,
      algorithm: 'SHA-256 (ETH Zurich SEB Specification, timingSafeEqual)',
      reason: 'Target request URL is required for SEB hash verification.',
    };
  }

  if (!requestHashProvided && !configKeyHashProvided) {
    return {
      valid: false,
      matchedMode: 'none',
      requestHashValid: false,
      configKeyHashValid: false,
      requestHashProvided: false,
      configKeyHashProvided: false,
      url: normalizedUrl,
      algorithm: 'SHA-256 (ETH Zurich SEB Specification, timingSafeEqual)',
      reason:
        'Missing X-SafeExamBrowser-RequestHash and X-SafeExamBrowser-ConfigKeyHash headers.',
    };
  }

  const expectedRequestHash = expectedBek
    ? computeSebRequestHash(normalizedUrl, expectedBek)
    : null;
  const expectedConfigKeyHash = expectedConfigKey
    ? computeSebConfigKeyHash(normalizedUrl, expectedConfigKey)
    : null;

  const requestHashValid = Boolean(
    requestHashProvided &&
      expectedRequestHash &&
      timingSafeHexEqual(reqHeader, expectedRequestHash)
  );

  const configKeyHashValid = Boolean(
    configKeyHashProvided &&
      expectedConfigKeyHash &&
      timingSafeHexEqual(cfgHeader, expectedConfigKeyHash)
  );

  const anyHeaderFailed =
    (requestHashProvided && !requestHashValid) ||
    (configKeyHashProvided && !configKeyHashValid);

  const valid = !anyHeaderFailed && (requestHashValid || configKeyHashValid);

  let matchedMode = 'none';
  if (valid) {
    if (requestHashValid && configKeyHashValid) matchedMode = 'dual_key';
    else if (requestHashValid) matchedMode = 'browser_exam_key';
    else if (configKeyHashValid) matchedMode = 'config_key';
  }

  let reason = 'Safe Exam Browser cryptographic header verified.';
  if (!valid) {
    if (requestHashProvided && !requestHashValid && configKeyHashProvided && !configKeyHashValid) {
      reason =
        'Both X-SafeExamBrowser-RequestHash (BEK) and X-SafeExamBrowser-ConfigKeyHash failed constant-time SHA-256 verification.';
    } else if (requestHashProvided && !requestHashValid) {
      reason =
        'X-SafeExamBrowser-RequestHash failed constant-time SHA-256(url + browserExamKey) verification.';
    } else if (configKeyHashProvided && !configKeyHashValid) {
      reason =
        'X-SafeExamBrowser-ConfigKeyHash failed constant-time SHA-256(url + configKey) verification.';
    } else {
      reason = 'Expected SEB keys were not configured for header verification.';
    }
  }

  return {
    valid,
    matchedMode,
    requestHashValid,
    configKeyHashValid,
    requestHashProvided,
    configKeyHashProvided,
    url: normalizedUrl,
    algorithm: 'SHA-256 (ETH Zurich SEB Specification, timingSafeEqual)',
    reason,
  };
}

/**
 * Reconstructs the exact absolute request URL that Safe Exam Browser hashed.
 */
export function resolveRequestFullUrl(req) {
  const proto = req.get('x-forwarded-proto') || req.protocol || 'http';
  const host = req.get('x-forwarded-host') || req.get('host') || 'localhost:3001';
  const originalUrl = req.originalUrl || req.url || '/';
  return `${proto}://${host}${originalUrl}`;
}

/**
 * Express middleware enforcing ETH Zurich Safe Exam Browser cryptographic header
 * verification whenever the target exam requires SEB lockdown.
 *
 * Always attaches `req.sebVerification` when an exam is found.
 * Enforces HTTP 403 rejection when:
 *  - exam.requireSeb / exam.require_seb / exam.enforceSeb is enabled, OR
 *  - process.env.VERITAS_ENFORCE_SEB === 'true', OR
 *  - options.rejectInvalidHeaders === true and SEB headers were supplied but invalid.
 */
export function requireSebIfConfigured(getExamFn, options = {}) {
  const { rejectInvalidHeaders = false } = options;

  return async function sebVerificationMiddleware(req, res, next) {
    try {
      const exam = typeof getExamFn === 'function' ? await getExamFn(req) : null;
      if (!exam) {
        return next();
      }

      const requestHashHeader = req.get('x-safeexambrowser-requesthash') || '';
      const configKeyHashHeader = req.get('x-safeexambrowser-configkeyhash') || '';
      const fullUrl = resolveRequestFullUrl(req);

      const expectedBek = exam.sebBrowserKey || exam.seb_browser_key || '';
      const expectedConfigKey = computeSebConfigKey(exam);

      const verification = verifySebHeaders({
        url: fullUrl,
        requestHashHeader,
        configKeyHashHeader,
        expectedBek,
        expectedConfigKey,
      });

      req.sebVerification = verification;

      const enforceSeb = Boolean(
        exam.requireSeb ||
          exam.require_seb ||
          exam.enforceSeb ||
          process.env.VERITAS_ENFORCE_SEB === 'true'
      );

      const hasAnySebHeader =
        verification.requestHashProvided || verification.configKeyHashProvided;

      if (enforceSeb && !verification.valid) {
        return res.status(403).json({
          error: 'Safe Exam Browser (SEB) cryptographic header verification failed.',
          code: 'SEB_VERIFICATION_FAILED',
          examId: exam.id,
          examCode: exam.code,
          verification,
        });
      }

      if (rejectInvalidHeaders && hasAnySebHeader && !verification.valid) {
        return res.status(403).json({
          error: 'Invalid Safe Exam Browser (SEB) cryptographic header supplied.',
          code: 'SEB_HEADER_INVALID',
          examId: exam.id,
          examCode: exam.code,
          verification,
        });
      }

      return next();
    } catch (err) {
      return next(err);
    }
  };
}
