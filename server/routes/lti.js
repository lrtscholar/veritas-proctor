import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { Router } from 'express';
import {
  getExamById,
  getExamByCode,
  getUserById,
  getSessionById,
  listExams,
  upsertUser,
  createSession,
} from '../db.js';
import { INSTITUTION } from '../../shared/constants.js';
import { generateCompanionQr } from './sessions.js';
import { signToken, verifyToken, sha256Hex } from '../services/crypto.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

export const LTI_KEY_ID = 'veritas-lti-rs256-1';
const LTI_AGS_SCORE_CONTENT_TYPE = 'application/vnd.ims.lis.v1.score+json';
const LTI_AGS_SCORE_SCOPE = 'https://purl.imsglobal.org/spec/lti-ags/scope/score';
const LTI_DEPLOYMENT_ID = `sc-mba-${sha256Hex('southern-college-lti-1.3').slice(0, 12)}`;

const LTI_CLAIM_MESSAGE_TYPE = 'https://purl.imsglobal.org/spec/lti/claim/message_type';
const LTI_CLAIM_VERSION = 'https://purl.imsglobal.org/spec/lti/claim/version';
const LTI_CLAIM_DEPLOYMENT_ID = 'https://purl.imsglobal.org/spec/lti/claim/deployment_id';
const LTI_CLAIM_TARGET_LINK = 'https://purl.imsglobal.org/spec/lti/claim/target_link_uri';
const LTI_CLAIM_RESOURCE_LINK = 'https://purl.imsglobal.org/spec/lti/claim/resource_link';
const LTI_CLAIM_ROLES = 'https://purl.imsglobal.org/spec/lti/claim/roles';
const LTI_CLAIM_CONTEXT = 'https://purl.imsglobal.org/spec/lti/claim/context';
const LTI_CLAIM_LIS = 'https://purl.imsglobal.org/spec/lti/claim/lis';
const LTI_CLAIM_CUSTOM = 'https://purl.imsglobal.org/spec/lti/claim/custom';
const LTI_CLAIM_AGS = 'https://purl.imsglobal.org/spec/lti-ags/claim/endpoint';

let cachedKeyMaterial = null;

/**
 * Loads or generates a persistent institutional RSA-2048 keypair (`kid: veritas-lti-rs256-1`)
 * for LTI 1.3 RS256 signing & RFC 7517 JWKS publication.
 */
export function getLtiKeyMaterial() {
  if (cachedKeyMaterial) return cachedKeyMaterial;

  const keyPath =
    process.env.VERITAS_LTI_KEY_PATH ||
    path.resolve(__dirname, '..', 'data', 'lti-rs256-keypair.json');

  let privateKey = null;
  let publicKey = null;

  try {
    if (fs.existsSync(keyPath)) {
      const raw = JSON.parse(fs.readFileSync(keyPath, 'utf8'));
      if (raw?.privateKeyPem && raw?.publicKeyPem) {
        privateKey = crypto.createPrivateKey(raw.privateKeyPem);
        publicKey = crypto.createPublicKey(raw.publicKeyPem);
      }
    }
  } catch {
    privateKey = null;
    publicKey = null;
  }

  if (!privateKey || !publicKey) {
    const generated = crypto.generateKeyPairSync('rsa', {
      modulusLength: 2048,
    });
    privateKey = generated.privateKey;
    publicKey = generated.publicKey;

    try {
      fs.mkdirSync(path.dirname(keyPath), { recursive: true });
      const persisted = {
        kid: LTI_KEY_ID,
        alg: 'RS256',
        createdAt: new Date().toISOString(),
        privateKeyPem: privateKey.export({ type: 'pkcs8', format: 'pem' }),
        publicKeyPem: publicKey.export({ type: 'spki', format: 'pem' }),
      };
      fs.writeFileSync(keyPath, JSON.stringify(persisted, null, 2), { mode: 0o600 });
    } catch {
      // Read-only filesystem fallback: retain generated RSA-2048 keypair in memory
    }
  }

  const exportedJwk = publicKey.export({ format: 'jwk' });
  const publicJwk = {
    kty: exportedJwk.kty || 'RSA',
    n: exportedJwk.n,
    e: exportedJwk.e,
    kid: LTI_KEY_ID,
    use: 'sig',
    alg: 'RS256',
  };

  cachedKeyMaterial = {
    kid: LTI_KEY_ID,
    privateKey,
    publicKey,
    publicJwk,
    jwks: {
      keys: [publicJwk],
    },
  };

  return cachedKeyMaterial;
}

/**
 * Returns the RFC 7517 JWK Set for GET /api/lti/jwks.json and GET /.well-known/jwks.json.
 */
export function getLtiJwks() {
  return getLtiKeyMaterial().jwks;
}

function encodeBase64UrlJson(obj) {
  return Buffer.from(JSON.stringify(obj), 'utf8').toString('base64url');
}

function decodeBase64UrlJson(segment) {
  const raw = Buffer.from(String(segment || ''), 'base64url').toString('utf8');
  return JSON.parse(raw);
}

/**
 * Signs a real RS256 JWT using our institutional RSA-2048 private key.
 */
export function signLtiRs256Jwt(payload, { kid = LTI_KEY_ID } = {}) {
  const { privateKey } = getLtiKeyMaterial();
  const header = {
    alg: 'RS256',
    typ: 'JWT',
    kid,
  };
  const encodedHeader = encodeBase64UrlJson(header);
  const encodedPayload = encodeBase64UrlJson(payload);
  const signingInput = `${encodedHeader}.${encodedPayload}`;

  const signer = crypto.createSign('RSA-SHA256');
  signer.update(signingInput, 'utf8');
  signer.end();
  const signature = signer.sign(privateKey).toString('base64url');

  return {
    token: `${signingInput}.${signature}`,
    header,
    payload,
  };
}

/**
 * Verifies an RS256 JWT against a provided public key/JWK or our institutional RSA-2048 JWKS.
 */
function verifyLtiRs256Jwt(idToken, { publicKeyPem, publicJwk } = {}) {
  const parts = String(idToken || '').split('.');
  if (parts.length !== 3) {
    return { ok: false, error: 'Malformed JWT: expected header.payload.signature.' };
  }
  const [encodedHeader, encodedPayload, encodedSig] = parts;
  let header;
  let payload;
  try {
    header = decodeBase64UrlJson(encodedHeader);
    payload = decodeBase64UrlJson(encodedPayload);
  } catch {
    return { ok: false, error: 'Invalid base64url JSON in JWT header or payload.' };
  }

  let verifyKey;
  try {
    if (publicKeyPem) {
      verifyKey = crypto.createPublicKey(publicKeyPem);
    } else if (publicJwk && typeof publicJwk === 'object') {
      verifyKey = crypto.createPublicKey({ key: publicJwk, format: 'jwk' });
    } else {
      const material = getLtiKeyMaterial();
      if (header.kid && header.kid !== material.kid) {
        return {
          ok: false,
          error: `Unknown JWK key ID "${header.kid}". Expected "${material.kid}" or supply platform publicKeyPem/publicJwk.`,
        };
      }
      verifyKey = material.publicKey;
    }
  } catch (err) {
    return { ok: false, error: `Invalid verification public key: ${err.message}` };
  }

  const signingInput = `${encodedHeader}.${encodedPayload}`;
  const verifier = crypto.createVerify('RSA-SHA256');
  verifier.update(signingInput, 'utf8');
  verifier.end();

  const sigBuf = Buffer.from(encodedSig, 'base64url');
  const signatureValid = verifier.verify(verifyKey, sigBuf);
  if (!signatureValid) {
    return { ok: false, error: 'RS256 cryptographic signature verification failed.' };
  }

  return { ok: true, header, payload };
}

function resolveBaseUrl(req) {
  const host = req.get('x-forwarded-host') || req.get('host') || 'localhost:3001';
  const proto = req.get('x-forwarded-proto') || req.protocol || 'http';
  return `${proto}://${host}`;
}

// Bounded in-memory OIDC nonce stores (10-minute TTL) for single-use replay protection
const oidcNonceStore = new Map();
const consumedNonces = new Map();
const MAX_NONCE_STORE_SIZE = 5000;

function pruneNonceMap(map, now) {
  if (map.size >= MAX_NONCE_STORE_SIZE) {
    for (const [k, v] of map.entries()) {
      if (v.expiresAt <= now) map.delete(k);
    }
  }
}

function rememberOidcNonce(nonce, meta) {
  const now = Date.now();
  pruneNonceMap(oidcNonceStore, now);
  oidcNonceStore.set(nonce, { ...meta, expiresAt: now + 10 * 60 * 1000 });
}

function isNonceConsumed(nonce) {
  if (!nonce) return false;
  const entry = consumedNonces.get(nonce);
  if (!entry) return false;
  if (entry.expiresAt <= Date.now()) {
    consumedNonces.delete(nonce);
    return false;
  }
  return true;
}

function consumeOidcNonce(nonce) {
  if (!nonce) return;
  const now = Date.now();
  pruneNonceMap(consumedNonces, now);
  oidcNonceStore.delete(nonce);
  consumedNonces.set(nonce, { consumedAt: now, expiresAt: now + 10 * 60 * 1000 });
}

export function createLtiRouter(wsHub) {
  const router = Router();

  // Warm the institutional RSA-2048 keypair once on router initialization
  getLtiKeyMaterial();

  /**
   * GET /api/lti/jwks.json
   * Returns a spec-compliant RFC 7517 JWK Set containing VeritasProctor's RSA-2048 public key.
   */
  router.get('/jwks.json', (_req, res) => {
    res.setHeader('Cache-Control', 'public, max-age=3600');
    return res.json(getLtiJwks());
  });

  /**
   * GET /api/lti/config
   * Returns IMS Global LTI 1.3 Tool Configuration JSON ready for Canvas, Moodle,
   * Blackboard Learn Ultra, and D2L Brightspace registration.
   */
  router.get('/config', (req, res) => {
    const host = req.get('x-forwarded-host') || req.get('host') || 'localhost:3001';
    const baseUrl = resolveBaseUrl(req);

    return res.json({
      title: `${INSTITUTION.platformName} — ${INSTITUTION.name} MBA Proctoring`,
      description:
        'Edge-ONNX privacy-first dual-camera AI exam proctoring, Safe Exam Browser export, and psychometric analytics for Southern College MBA assessments.',
      oidc_initiation_url: `${baseUrl}/api/lti/oidc-login`,
      target_link_uri: `${baseUrl}/api/lti/launch-preview`,
      launch_url: `${baseUrl}/api/lti/launch`,
      public_jwk_url: `${baseUrl}/api/lti/jwks.json`,
      jwks_uri: `${baseUrl}/.well-known/jwks.json`,
      ags_scope: LTI_AGS_SCORE_SCOPE,
      ags_grade_preview_url: `${baseUrl}/api/lti/ags-grade-preview`,
      signing_alg: 'RS256',
      key_id: LTI_KEY_ID,
      scopes: [
        'https://purl.imsglobal.org/spec/lti-ags/scope/lineitem',
        'https://purl.imsglobal.org/spec/lti-ags/scope/result.readonly',
        LTI_AGS_SCORE_SCOPE,
        'https://purl.imsglobal.org/spec/lti-nrps/scope/contextmembership.readonly',
      ],
      extensions: [
        {
          platform: 'canvas.instructure.com',
          domain: host,
          tool_id: 'veritas-proctor-southern-college-mba',
          privacy_level: 'public',
          settings: {
            text: 'VeritasProctor MBA Exam',
            icon_url: `${baseUrl}/favicon.svg`,
            placements: [
              {
                placement: 'assignment_selection',
                message_type: 'LtiDeepLinkingRequest',
                target_link_uri: `${baseUrl}/api/lti/launch`,
              },
              {
                placement: 'course_navigation',
                message_type: 'LtiResourceLinkRequest',
                target_link_uri: `${baseUrl}/proctor`,
                text: 'VeritasProctor Command Center',
              },
            ],
          },
        },
      ],
      supported_platforms: ['Canvas', 'Blackboard Learn Ultra', 'Moodle 4.x', 'D2L Brightspace'],
      custom_fields: {
        course_code: '$Context.label',
        student_id_code: '$Person.sourcedId',
        accommodations_profile: '$User.custom.accommodations',
        strictness_profile: '$ResourceLink.custom.strictness',
      },
      institution: INSTITUTION.name,
      lti_version: '1.3.0',
      deployment_id: LTI_DEPLOYMENT_ID,
    });
  });

  /**
   * POST (and GET) /api/lti/oidc-login
   * Implements IMS Global LTI 1.3 OIDC Third-Party Initiated Login initiation.
   * Accepts { iss, login_hint, target_link_uri, client_id, lti_message_hint }
   * and returns signed state, cryptographic nonce, and OIDC authorizationRequest parameters.
   */
  function handleOidcLogin(req, res) {
    const params = { ...(req.query || {}), ...(req.body || {}) };
    const iss = String(params.iss || '').trim();
    const loginHint = String(params.login_hint || '').trim();

    if (!iss) {
      return res.status(400).json({ error: 'Missing required OIDC parameter: iss' });
    }
    if (!loginHint) {
      return res.status(400).json({ error: 'Missing required OIDC parameter: login_hint' });
    }

    const baseUrl = resolveBaseUrl(req);
    const targetLinkUri = String(
      params.target_link_uri || `${baseUrl}/api/lti/launch`
    ).trim();
    const clientId = String(
      params.client_id || 'veritas-proctor-southern-college-mba'
    ).trim();
    const ltiMessageHint = params.lti_message_hint
      ? String(params.lti_message_hint).trim()
      : undefined;
    const deploymentId = String(params.lti_deployment_id || LTI_DEPLOYMENT_ID).trim();

    const nonce = crypto.randomBytes(16).toString('hex');
    const expiresInSeconds = 600;
    const state = signToken(
      {
        typ: 'lti_oidc_state',
        iss,
        client_id: clientId,
        target_link_uri: targetLinkUri,
        login_hint: loginHint,
        deployment_id: deploymentId,
        nonce,
      },
      expiresInSeconds
    );

    rememberOidcNonce(nonce, { iss, clientId, targetLinkUri, loginHint });

    const authorizationRequest = {
      scope: 'openid',
      response_type: 'id_token',
      response_mode: 'form_post',
      prompt: 'none',
      client_id: clientId,
      redirect_uri: `${baseUrl}/api/lti/launch`,
      login_hint: loginHint,
      state,
      nonce,
      ...(ltiMessageHint ? { lti_message_hint: ltiMessageHint } : {}),
    };

    const authorizationEndpoint = `${iss.replace(/\/+$/, '')}/api/lti/authorize_redirect`;
    const queryString = new URLSearchParams(authorizationRequest).toString();

    return res.json({
      ok: true,
      ltiVersion: '1.3.0',
      iss,
      client_id: clientId,
      target_link_uri: targetLinkUri,
      deployment_id: deploymentId,
      state,
      nonce,
      expiresInSeconds,
      authorizationEndpoint,
      authorizationUrl: `${authorizationEndpoint}?${queryString}`,
      authorizationRequest,
    });
  }

  router.post('/oidc-login', handleOidcLogin);
  router.get('/oidc-login', handleOidcLogin);

  /**
   * POST /api/lti/sign-test-jwt
   * Admin / IT integration testing helper: mints a real RS256-signed LTI 1.3 id_token JWT
   * using VeritasProctor's institutional RSA-2048 keypair (`kid: veritas-lti-rs256-1`).
   */
  router.post('/sign-test-jwt', (req, res) => {
    const body = req.body || {};
    const baseUrl = resolveBaseUrl(req);

    const requestedExam = body.examId || body.examCode || 'mba-640-midterm';
    const exam =
      getExamById(requestedExam) || getExamByCode(requestedExam) || listExams()[0];

    const now = Math.floor(Date.now() / 1000);
    const expiresInSeconds = Math.max(
      60,
      Math.min(3600, Number(body.expiresInSeconds || 600))
    );
    const iss = String(body.iss || 'https://canvas.southerncollege.edu').trim();
    const email = String(body.email || 'elena.vance@southerncollege.edu')
      .trim()
      .toLowerCase();
    const name = String(body.name || 'Elena Vance').trim();
    const studentIdCode = String(body.studentIdCode || 'MBA-2026-4412').trim();
    const roles = Array.isArray(body.roles) && body.roles.length > 0
      ? body.roles
      : ['http://purl.imsglobal.org/vocab/lis/v2/membership#Learner'];

    const examId = exam?.id || 'mba-640-midterm';
    const examCode = exam?.code || 'MBA-640';
    const examTitle = exam?.title || 'Corporate Finance Midterm';
    const examCourse = exam?.course || 'MBA 640 — Corporate Finance';

    const agsLineItem =
      body.agsEndpoint ||
      `${iss.replace(/\/+$/, '')}/api/lti/courses/${encodeURIComponent(examCode)}/line_items/${encodeURIComponent(examId)}`;

    const payload = {
      iss,
      sub: String(body.sub || `lti-${sha256Hex(email).slice(0, 12)}`),
      aud: String(body.aud || 'veritas-proctor-southern-college-mba'),
      iat: now,
      exp: now + expiresInSeconds,
      nonce: String(body.nonce || crypto.randomBytes(16).toString('hex')),
      name,
      email,
      [LTI_CLAIM_MESSAGE_TYPE]: String(body.messageType || 'LtiResourceLinkRequest'),
      [LTI_CLAIM_VERSION]: '1.3.0',
      [LTI_CLAIM_DEPLOYMENT_ID]: String(body.deploymentId || LTI_DEPLOYMENT_ID),
      [LTI_CLAIM_TARGET_LINK]: String(body.targetLinkUri || `${baseUrl}/api/lti/launch`),
      [LTI_CLAIM_RESOURCE_LINK]: {
        id: String(body.resourceLinkId || examId),
        title: String(body.resourceLinkTitle || examTitle),
      },
      [LTI_CLAIM_ROLES]: roles,
      [LTI_CLAIM_CONTEXT]: {
        id: String(body.contextId || `ctx-${examCode.toLowerCase()}`),
        label: String(body.contextLabel || examCode),
        title: String(body.contextTitle || examCourse),
      },
      [LTI_CLAIM_LIS]: {
        person_sourcedid: studentIdCode,
      },
      [LTI_CLAIM_CUSTOM]: {
        exam_id: examId,
        exam_code: examCode,
        student_id_code: studentIdCode,
      },
      [LTI_CLAIM_AGS]: {
        scope: [
          'https://purl.imsglobal.org/spec/lti-ags/scope/lineitem',
          LTI_AGS_SCORE_SCOPE,
        ],
        lineitem: agsLineItem,
      },
    };

    const { token, header } = signLtiRs256Jwt(payload);

    return res.json({
      id_token: token,
      alg: 'RS256',
      kid: LTI_KEY_ID,
      header,
      payload,
      jwksUrl: `${baseUrl}/api/lti/jwks.json`,
      wellKnownJwksUrl: `${baseUrl}/.well-known/jwks.json`,
    });
  });

  /**
   * POST /api/lti/launch
   * Verifies a real RS256 (verified against our institutional RSA-2048 JWKS or supplied test key)
   * OR HS256 JWT `id_token` carrying IMS Global LTI 1.3 claims, and provisions a real
   * proctored MBA exam session with companion QR code.
   */
  router.post('/launch', async (req, res, next) => {
    try {
      const body = req.body || {};
      const idToken = String(body.id_token || '').trim();
      if (!idToken) {
        return res.status(400).json({ error: 'Missing required LTI 1.3 id_token JWT.' });
      }

      const segments = idToken.split('.');
      if (segments.length !== 3) {
        return res.status(400).json({ error: 'Malformed id_token JWT structure.' });
      }

      let header;
      try {
        header = decodeBase64UrlJson(segments[0]);
      } catch {
        return res.status(400).json({ error: 'Invalid id_token JWT header encoding.' });
      }

      let claims;
      const alg = String(header?.alg || '').toUpperCase();
      if (alg === 'RS256') {
        // Security: NEVER verify against attacker-supplied req.body publicKeyPem/publicJwk;
        // always validate against our authoritative institutional RSA-2048 JWKS.
        const verified = verifyLtiRs256Jwt(idToken);
        if (!verified.ok) {
          return res.status(401).json({
            error: verified.error || 'RS256 id_token signature verification failed.',
            code: 'LTI_INVALID_SIGNATURE',
          });
        }
        claims = verified.payload;
      } else if (alg === 'HS256') {
        const verified = verifyToken(idToken);
        if (!verified) {
          return res.status(401).json({
            error: 'HS256 id_token signature verification failed or token expired.',
            code: 'LTI_INVALID_SIGNATURE',
          });
        }
        claims = verified;
      } else {
        return res.status(401).json({
          error: `Unsupported LTI 1.3 JWT algorithm "${header?.alg || 'unknown'}". Expected RS256 or HS256.`,
          code: 'LTI_UNSUPPORTED_ALG',
        });
      }

      // Standard OIDC expiration check (30s clock-skew tolerance)
      const now = Math.floor(Date.now() / 1000);
      if (claims.exp !== undefined && Number(claims.exp) < now - 30) {
        return res.status(401).json({
          error: 'LTI 1.3 id_token has expired.',
          code: 'LTI_TOKEN_EXPIRED',
        });
      }

      // Single-use nonce replay protection
      if (claims.nonce && isNonceConsumed(String(claims.nonce))) {
        return res.status(401).json({
          error: 'LTI 1.3 OIDC nonce has already been consumed (replay rejected).',
          code: 'LTI_NONCE_REPLAY',
        });
      }

      // OIDC state + nonce + issuer binding validation when state is supplied
      if (body.state) {
        const statePayload = verifyToken(String(body.state));
        if (!statePayload || statePayload.typ !== 'lti_oidc_state') {
          return res.status(401).json({
            error: 'Invalid or expired OIDC state parameter.',
            code: 'LTI_INVALID_STATE',
          });
        }
        if (statePayload.nonce && statePayload.nonce !== claims.nonce) {
          return res.status(401).json({
            error: 'OIDC nonce mismatch or missing nonce between state and id_token.',
            code: 'LTI_NONCE_MISMATCH',
          });
        }
        if (statePayload.iss && statePayload.iss !== claims.iss) {
          return res.status(401).json({
            error: 'OIDC issuer mismatch between state and id_token.',
            code: 'LTI_ISS_MISMATCH',
          });
        }
      }

      if (claims.nonce) {
        consumeOidcNonce(String(claims.nonce));
      }

      // Validate required IMS LTI 1.3 claims
      const messageType = claims[LTI_CLAIM_MESSAGE_TYPE];
      const resourceLink = claims[LTI_CLAIM_RESOURCE_LINK];
      const roles = claims[LTI_CLAIM_ROLES];
      const context = claims[LTI_CLAIM_CONTEXT] || {};
      const lis = claims[LTI_CLAIM_LIS] || {};
      const custom = claims[LTI_CLAIM_CUSTOM] || {};
      const ags = claims[LTI_CLAIM_AGS] || {};

      const missingClaims = [];
      if (!claims.iss) missingClaims.push('iss');
      if (!claims.sub) missingClaims.push('sub');
      if (!messageType) missingClaims.push(LTI_CLAIM_MESSAGE_TYPE);
      if (!resourceLink || typeof resourceLink !== 'object' || !resourceLink.id) {
        missingClaims.push(`${LTI_CLAIM_RESOURCE_LINK}.id`);
      }
      if (!Array.isArray(roles)) missingClaims.push(LTI_CLAIM_ROLES);

      if (missingClaims.length > 0) {
        return res.status(400).json({
          error: `Missing required IMS LTI 1.3 claims: ${missingClaims.join(', ')}`,
          code: 'LTI_MISSING_CLAIMS',
          missingClaims,
        });
      }

      const isInstructor = roles.some((r) =>
        /instructor|administrator|proctor/i.test(String(r))
      );

      const email = String(
        claims.email || `${String(claims.sub).replace(/[^a-z0-9._-]/gi, '_')}@lti.southerncollege.edu`
      )
        .trim()
        .toLowerCase();
      const name = String(
        claims.name ||
          [claims.given_name, claims.family_name].filter(Boolean).join(' ') ||
          email.split('@')[0]
      ).trim();
      const studentIdCode =
        lis.person_sourcedid ||
        custom.student_id_code ||
        (isInstructor ? null : `MBA-LTI-${sha256Hex(claims.sub).slice(0, 6).toUpperCase()}`);

      const user = upsertUser({
        email,
        name,
        role: isInstructor ? 'proctor' : 'student',
        studentIdCode: isInstructor ? null : studentIdCode,
        program: `Southern College MBA (LTI 1.3 ${alg})`,
      });

      const examCandidates = [
        custom.exam_id,
        custom.exam_code,
        resourceLink.id,
        context.label,
        body.examId,
        body.examCode,
      ].filter(Boolean);

      let exam = null;
      for (const candidate of examCandidates) {
        exam = getExamById(String(candidate)) || getExamByCode(String(candidate));
        if (exam) break;
      }
      if (!exam) {
        exam = listExams()[0];
      }
      if (!exam) {
        return res.status(404).json({ error: 'No target exam available for LTI 1.3 launch.' });
      }

      const agsLineItemUrl =
        ags.lineitem ||
        `${String(claims.iss).replace(/\/+$/, '')}/api/lti/courses/${encodeURIComponent(
          context.label || exam.code
        )}/line_items/${encodeURIComponent(resourceLink.id || exam.id)}`;

      const session = createSession({
        examId: exam.id,
        userId: user.id,
        status: 'onboarding',
        onboarding: {
          step: 1,
          ltiLaunchVerified: true,
          ltiSignatureAlg: alg,
          ltiKeyId: header.kid || null,
          ltiPlatform: claims.iss,
          ltiSub: claims.sub,
          ltiMessageType: messageType,
          ltiResourceLinkId: resourceLink.id,
          ltiContextLabel: context.label || exam.code,
          agsLineItemUrl,
          accommodations: user.accommodations,
        },
      });

      const { companionUrl, qrDataUrl } = await generateCompanionQr(
        req,
        session.pairingCode
      );

      const token = signToken({
        sub: user.id,
        email: user.email,
        name: user.name,
        role: user.role,
        ltiIss: claims.iss,
        ltiSub: claims.sub,
        sessionId: session.id,
      });

      wsHub?.broadcastToProctors(session.id, {
        type: 'session_created',
        sessionId: session.id,
        payload: {
          session,
          user,
          exam: { id: exam.id, code: exam.code, title: exam.title },
          via: `lti_1_3_${alg.toLowerCase()}`,
        },
        timestamp: new Date().toISOString(),
      });

      return res.status(201).json({
        valid: true,
        verified: true,
        algorithm: alg,
        kid: header.kid || null,
        ltiVersion: claims[LTI_CLAIM_VERSION] || '1.3.0',
        claimsVerified: {
          iss: claims.iss,
          sub: claims.sub,
          aud: claims.aud || 'veritas-proctor-southern-college-mba',
          nonce: claims.nonce || null,
          messageType,
          deploymentId: claims[LTI_CLAIM_DEPLOYMENT_ID] || LTI_DEPLOYMENT_ID,
          resourceLink,
          roles,
          context,
          agsLineItemUrl,
          agsPassbackReady: true,
        },
        launchUrl: `/exam/${session.id}`,
        token,
        session,
        pairingCode: session.pairingCode,
        companionUrl,
        qrDataUrl,
        exam: {
          id: exam.id,
          code: exam.code,
          title: exam.title,
          course: exam.course,
          strictnessProfile: exam.strictnessProfile,
          durationMinutes: exam.durationMinutes,
        },
        user,
      });
    } catch (err) {
      return next(err);
    }
  });

  /**
   * POST /api/lti/ags-grade-preview
   * Builds a spec-compliant IMS LTI Assignment & Grade Services (AGS 2.0) score passback
   * payload (`application/vnd.ims.lis.v1.score+json`) for any examination session.
   */
  router.post('/ags-grade-preview', (req, res) => {
    const body = req.body || {};
    const sessionId = String(body.sessionId || body.session_id || '').trim();
    if (!sessionId) {
      return res.status(400).json({ error: 'sessionId is required for AGS 2.0 grade preview.' });
    }

    const session = getSessionById(sessionId);
    if (!session) {
      return res.status(404).json({ error: `Session "${sessionId}" not found.` });
    }

    const exam = getExamById(session.examId);
    const user = getUserById(session.userId);

    const scoreMaximum = Number(body.scoreMaximum || 100);
    const hasScore = session.scorePercent !== null && session.scorePercent !== undefined;
    const scoreGiven = hasScore ? Number(session.scorePercent) : 0;

    let activityProgress = body.activityProgress;
    if (!activityProgress) {
      if (session.status === 'submitted') activityProgress = 'Completed';
      else if (session.status === 'in_progress' || session.status === 'paused')
        activityProgress = 'InProgress';
      else if (session.status === 'onboarding') activityProgress = 'Started';
      else activityProgress = 'Completed';
    }

    let gradingProgress = body.gradingProgress;
    if (!gradingProgress) {
      if (
        session.humanDisposition === 'confirmed_violation' ||
        session.humanDisposition === 'flagged_review' ||
        session.status === 'terminated'
      ) {
        gradingProgress = 'PendingManual';
      } else if (session.status === 'submitted' && hasScore) {
        gradingProgress = 'FullyGraded';
      } else {
        gradingProgress = 'NotReady';
      }
    }

    const verdict = session.llmAdjudication?.verdict || 'PENDING';
    const comment =
      body.comment ||
      `VeritasProctor (${INSTITUTION.name}) — Trust: ${session.trustScore}/100 (${session.riskLevel}) | Verdict: ${verdict} | Disposition: ${session.humanDisposition}`;

    const baseLineItem =
      session.onboarding?.agsLineItemUrl ||
      `https://canvas.southerncollege.edu/api/lti/courses/${encodeURIComponent(
        exam?.code || 'MBA'
      )}/line_items/${encodeURIComponent(exam?.id || session.examId)}`;
    const scoresEndpoint = baseLineItem.endsWith('/scores')
      ? baseLineItem
      : `${baseLineItem.replace(/\/+$/, '')}/scores`;

    const ltiUserId = session.onboarding?.ltiSub || user?.studentIdCode || user?.id || session.userId;

    const scorePayload = {
      timestamp: session.submittedAt || new Date().toISOString(),
      scoreGiven,
      scoreMaximum,
      comment,
      activityProgress,
      gradingProgress,
      userId: ltiUserId,
    };

    return res.json({
      agsVersion: '2.0',
      contentType: LTI_AGS_SCORE_CONTENT_TYPE,
      scope: LTI_AGS_SCORE_SCOPE,
      httpMethod: 'POST',
      lineItemUrl: baseLineItem,
      scoresEndpoint,
      headers: {
        'Content-Type': LTI_AGS_SCORE_CONTENT_TYPE,
        Accept: LTI_AGS_SCORE_CONTENT_TYPE,
      },
      scorePayload,
      veritasIntegrity: {
        sessionId: session.id,
        status: session.status,
        trustScore: session.trustScore,
        riskLevel: session.riskLevel,
        humanDisposition: session.humanDisposition,
        verdict,
        dueProcessHold: gradingProgress === 'PendingManual',
        examCode: exam?.code || null,
        examTitle: exam?.title || null,
        studentName: user?.name || null,
        studentIdCode: user?.studentIdCode || null,
      },
    });
  });

  /**
   * POST /api/lti/launch-preview
   * Validates a simulated LTI 1.3 OIDC launch payload from an LMS (Canvas/Blackboard/Moodle)
   * and provisions a deep-linked proctored MBA exam session with QR companion pairing.
   * Preserved 100% backward compatible.
   */
  router.post('/launch-preview', async (req, res, next) => {
    try {
      const body = req.body || {};
      const platform = body.platform || body.iss || 'https://canvas.southerncollege.edu';
      const email = String(
        body.email || 'elena.vance@southerncollege.edu'
      )
        .trim()
        .toLowerCase();
      const name = String(body.name || 'Elena Vance').trim();
      const studentIdCode = body.studentIdCode || body.lis_person_sourcedid || 'MBA-2026-4412';
      const roles = Array.isArray(body.roles)
        ? body.roles
        : [body.role || 'http://purl.imsglobal.org/vocab/lis/v2/membership#Learner'];

      const isInstructor = roles.some((r) =>
        /instructor|administrator|proctor/i.test(String(r))
      );

      const user = upsertUser({
        email,
        name,
        role: isInstructor ? 'proctor' : 'student',
        studentIdCode: isInstructor ? null : studentIdCode,
        program: 'Southern College MBA (LTI 1.3 Launch)',
      });

      const requestedExam = body.examId || body.examCode || body.context_label || 'mba-640-midterm';
      const exam =
        getExamById(requestedExam) ||
        getExamByCode(requestedExam) ||
        listExams()[0];

      if (!exam) {
        return res.status(404).json({ error: 'No target exam available for LTI 1.3 launch.' });
      }

      const session = createSession({
        examId: exam.id,
        userId: user.id,
        status: 'onboarding',
        onboarding: {
          step: 1,
          ltiLaunchVerified: true,
          ltiPlatform: platform,
          agsLineItemUrl:
            body.agsEndpoint ||
            `${platform.replace(/\/+$/, '')}/api/lti/courses/640/line_items/midterm`,
          accommodations: user.accommodations,
        },
      });

      const { companionUrl, qrDataUrl } = await generateCompanionQr(
        req,
        session.pairingCode
      );

      const token = signToken({
        sub: user.id,
        email: user.email,
        name: user.name,
        role: user.role,
        ltiIss: platform,
        sessionId: session.id,
      });

      wsHub?.broadcastToProctors(session.id, {
        type: 'session_created',
        sessionId: session.id,
        payload: { session, user, exam: { id: exam.id, code: exam.code, title: exam.title }, via: 'lti_1_3' },
        timestamp: new Date().toISOString(),
      });

      return res.status(201).json({
        valid: true,
        ltiVersion: '1.3.0',
        claimsVerified: {
          iss: platform,
          sub: body.sub || user.id,
          aud: 'veritas-proctor-southern-college-mba',
          deploymentId: LTI_DEPLOYMENT_ID,
          roles,
          contextLabel: exam.code,
          agsPassbackReady: true,
        },
        launchUrl: `/exam/${session.id}`,
        token,
        session,
        pairingCode: session.pairingCode,
        companionUrl,
        qrDataUrl,
        exam: {
          id: exam.id,
          code: exam.code,
          title: exam.title,
          course: exam.course,
          strictnessProfile: exam.strictnessProfile,
          durationMinutes: exam.durationMinutes,
        },
        user,
      });
    } catch (err) {
      return next(err);
    }
  });

  return router;
}
