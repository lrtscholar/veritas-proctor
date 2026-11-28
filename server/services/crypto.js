import crypto from 'node:crypto';

const DEFAULT_SECRET =
  process.env.VERITAS_JWT_SECRET ||
  'veritas-proctor-southern-college-mba-hmac-key-v1';

const PAIRING_ALPHABET = 'ABCDEFGHJKLMNPQRSTUVWXYZ23456789';

function base64UrlEncode(input) {
  return Buffer.from(input)
    .toString('base64')
    .replace(/\+/g, '-')
    .replace(/\//g, '_')
    .replace(/=+$/g, '');
}

function base64UrlDecode(str) {
  const padded = str.replace(/-/g, '+').replace(/_/g, '/');
  const padLen = (4 - (padded.length % 4)) % 4;
  return Buffer.from(padded + '='.repeat(padLen), 'base64').toString('utf8');
}

/**
 * Signs an HMAC-SHA256 JWT-compatible token for session and auth verification.
 */
export function signToken(payload, expiresInSeconds = 60 * 60 * 12) {
  const header = { alg: 'HS256', typ: 'JWT' };
  const now = Math.floor(Date.now() / 1000);
  const body = {
    ...payload,
    iat: now,
    exp: now + expiresInSeconds,
  };

  const encodedHeader = base64UrlEncode(JSON.stringify(header));
  const encodedBody = base64UrlEncode(JSON.stringify(body));
  const signingInput = `${encodedHeader}.${encodedBody}`;

  const signature = crypto
    .createHmac('sha256', DEFAULT_SECRET)
    .update(signingInput)
    .digest('base64')
    .replace(/\+/g, '-')
    .replace(/\//g, '_')
    .replace(/=+$/g, '');

  return `${signingInput}.${signature}`;
}

/**
 * Verifies an HMAC-SHA256 token and returns the decoded payload or null.
 */
export function verifyToken(token) {
  if (!token || typeof token !== 'string') return null;
  const parts = token.split('.');
  if (parts.length !== 3) return null;

  const [encodedHeader, encodedBody, providedSig] = parts;
  const signingInput = `${encodedHeader}.${encodedBody}`;
  const expectedSig = crypto
    .createHmac('sha256', DEFAULT_SECRET)
    .update(signingInput)
    .digest('base64')
    .replace(/\+/g, '-')
    .replace(/\//g, '_')
    .replace(/=+$/g, '');

  const a = Buffer.from(providedSig);
  const b = Buffer.from(expectedSig);
  if (a.length !== b.length || !crypto.timingSafeEqual(a, b)) {
    return null;
  }

  try {
    const payload = JSON.parse(base64UrlDecode(encodedBody));
    if (payload.exp && payload.exp < Math.floor(Date.now() / 1000)) {
      return null;
    }
    return payload;
  } catch {
    return null;
  }
}

/**
 * Generates a cryptographically secure, visually unambiguous 6-char pairing code.
 */
export function generatePairingCode(length = 6) {
  const bytes = crypto.randomBytes(length);
  let code = '';
  for (let i = 0; i < length; i += 1) {
    code += PAIRING_ALPHABET[bytes[i] % PAIRING_ALPHABET.length];
  }
  return code;
}

/**
 * Generates a URL-safe prefixed unique ID.
 */
export function generateId(prefix = 'id') {
  return `${prefix}-${crypto.randomUUID()}`;
}

/**
 * Computes a deterministic SHA-256 hex digest for integrity hashing / audit trails.
 */
export function sha256Hex(value) {
  const raw = typeof value === 'string' ? value : JSON.stringify(value);
  return crypto.createHash('sha256').update(raw, 'utf8').digest('hex');
}

/**
 * Computes a deterministic HMAC-SHA256 hex signature using the server secret
 * for tamper-evident cryptographic hash-chained audit logs.
 */
export function hmacSha256Hex(value) {
  const raw = typeof value === 'string' ? value : JSON.stringify(value);
  return crypto.createHmac('sha256', DEFAULT_SECRET).update(raw, 'utf8').digest('hex');
}

/**
 * Constant-time string comparison to prevent timing side-channel leaks during
 * signature and hash-chain verification.
 */
export function timingSafeEqualStr(a, b) {
  if (typeof a !== 'string' || typeof b !== 'string') return false;
  const bufA = Buffer.from(a, 'utf8');
  const bufB = Buffer.from(b, 'utf8');
  if (bufA.length !== bufB.length) return false;
  return crypto.timingSafeEqual(bufA, bufB);
}

/**
 * Generates a cryptographically strong single-active-session lease token.
 */
export function generateLeaseToken() {
  return `lease_${crypto.randomBytes(24).toString('hex')}`;
}

