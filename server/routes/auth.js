import { Router } from 'express';
import {
  listUsers,
  getUserByEmail,
  getUserById,
  upsertUser,
} from '../db.js';
import { signToken, verifyToken } from '../services/crypto.js';
import { ACCOMMODATION_PRESETS } from '../../shared/constants.js';

export function createAuthRouter() {
  const router = Router();

  /**
   * GET /api/auth/demo-users
   * Returns seeded Southern College MBA students, proctors, and admins.
   */
  router.get('/demo-users', (req, res) => {
    const roleFilter = req.query.role ? String(req.query.role).toLowerCase() : null;
    const users = listUsers(roleFilter);
    res.json({ users });
  });

  /**
   * POST /api/auth/login
   * Authenticates an existing demo user or registers a new Southern College candidate
   * and returns a signed HMAC-SHA256 session token.
   */
  router.post('/login', (req, res) => {
    const email = String(req.body?.email || '').trim().toLowerCase();
    if (!email || !email.includes('@')) {
      return res.status(400).json({ error: 'A valid institutional email address is required.' });
    }

    const existing = getUserByEmail(email);
    const requestedRole = req.body?.role ? String(req.body.role).toLowerCase() : null;
    const validRoles = new Set(['student', 'proctor', 'admin']);
    const role = validRoles.has(requestedRole)
      ? requestedRole
      : existing?.role || 'student';

    let accommodations = existing?.accommodations || { preset: 'none', ...ACCOMMODATION_PRESETS.none };
    if (req.body?.accommodations) {
      const presetKey = req.body.accommodations.preset || req.body.accommodations.id;
      const presetObj = presetKey && ACCOMMODATION_PRESETS[presetKey] ? ACCOMMODATION_PRESETS[presetKey] : {};
      accommodations = {
        ...accommodations,
        ...presetObj,
        ...req.body.accommodations,
      };
    }

    const user = upsertUser({
      email,
      name: req.body?.name || existing?.name || email.split('@')[0].replace(/[._-]+/g, ' '),
      role,
      studentIdCode:
        req.body?.studentIdCode ??
        req.body?.student_id_code ??
        existing?.studentIdCode ??
        null,
      program: req.body?.program || existing?.program || 'Southern College MBA',
      accommodations,
    });

    const token = signToken({
      sub: user.id,
      email: user.email,
      name: user.name,
      role: user.role,
      studentIdCode: user.studentIdCode,
    });

    return res.json({ user, token });
  });

  /**
   * GET /api/auth/me
   * Verifies Bearer HMAC token and returns current authenticated user.
   */
  router.get('/me', (req, res) => {
    const authHeader = req.get('authorization') || '';
    const token = authHeader.startsWith('Bearer ') ? authHeader.slice(7).trim() : null;
    const claims = verifyToken(token);
    if (!claims) {
      return res.status(401).json({ error: 'Invalid or expired authentication token.' });
    }
    const user = getUserById(claims.sub);
    if (!user) {
      return res.status(404).json({ error: 'User account no longer exists.' });
    }
    return res.json({ user, claims });
  });

  return router;
}
