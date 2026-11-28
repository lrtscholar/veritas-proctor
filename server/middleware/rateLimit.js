/**
 * Zero-Dependency Sliding-Window Rate Limiter Middleware (v3.0)
 *
 * Protects institutional authentication, forensics decoding, and live telemetry
 * ingestion endpoints from runaway clients or DoS/flood attacks while setting
 * RFC-standard rate-limit response headers (`X-RateLimit-Limit`,
 * `X-RateLimit-Remaining`, `Retry-After`).
 *
 * Bypassable via `process.env.VERITAS_DISABLE_RATE_LIMIT === '1'`.
 */

export function createRateLimiter({
  windowMs = 60_000,
  maxRequests = 120,
  keyFn,
  message = 'Too many requests. Please wait before retrying.',
} = {}) {
  const safeWindowMs = Math.max(100, Number(windowMs) || 60_000);
  const safeMaxRequests = Math.max(1, Number(maxRequests) || 120);
  const resolveKey =
    typeof keyFn === 'function'
      ? keyFn
      : (req) => req.ip || req.socket?.remoteAddress || 'unknown';

  /** @type {Map<string, number[]>} */
  const buckets = new Map();

  // Periodic garbage collection of expired sliding-window keys
  const cleanupTimer = setInterval(() => {
    const cutoff = Date.now() - safeWindowMs;
    for (const [key, timestamps] of buckets.entries()) {
      const pruned = timestamps.filter((ts) => ts > cutoff);
      if (pruned.length === 0) {
        buckets.delete(key);
      } else {
        buckets.set(key, pruned);
      }
    }
  }, Math.max(safeWindowMs, 30_000));
  if (typeof cleanupTimer.unref === 'function') {
    cleanupTimer.unref();
  }

  function rateLimitMiddleware(req, res, next) {
    if (process.env.VERITAS_DISABLE_RATE_LIMIT === '1') {
      return next();
    }

    const now = Date.now();
    const cutoff = now - safeWindowMs;
    const key = String(resolveKey(req) || 'unknown');

    const prev = buckets.get(key) || [];
    const active = prev.filter((ts) => ts > cutoff);

    if (active.length >= safeMaxRequests) {
      const oldest = active[0] || now;
      const retryAfterMs = Math.max(1000, oldest + safeWindowMs - now);
      const retryAfterSec = Math.ceil(retryAfterMs / 1000);

      buckets.set(key, active);
      res.setHeader('X-RateLimit-Limit', String(safeMaxRequests));
      res.setHeader('X-RateLimit-Remaining', '0');
      res.setHeader('Retry-After', String(retryAfterSec));

      return res.status(429).json({
        code: 'RATE_LIMIT_EXCEEDED',
        error: message,
        retryAfterSec,
      });
    }

    active.push(now);
    buckets.set(key, active);

    const remaining = Math.max(0, safeMaxRequests - active.length);
    res.setHeader('X-RateLimit-Limit', String(safeMaxRequests));
    res.setHeader('X-RateLimit-Remaining', String(remaining));

    return next();
  }

  rateLimitMiddleware.reset = () => {
    buckets.clear();
  };

  rateLimitMiddleware.stop = () => {
    clearInterval(cleanupTimer);
    buckets.clear();
  };

  rateLimitMiddleware.getStats = () => ({
    windowMs: safeWindowMs,
    maxRequests: safeMaxRequests,
    activeKeys: buckets.size,
  });

  return rateLimitMiddleware;
}
