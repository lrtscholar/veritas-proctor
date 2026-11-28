/**
 * VeritasProctor v8.0 — Progressive Web App Service Worker
 * ========================================================
 * Caching policy engineered strictly for proctored academic integrity:
 *   1. STRICTLY BYPASSES all `/api/*`, `/ws`, `/.well-known/*`, non-GET,
 *      cross-origin, and byte-range requests so exam submissions, heartbeats,
 *      attestations, and live WebSockets are NEVER intercepted or stale-cached.
 *   2. Cache-First ONLY for immutable local static AI/WASM/icon assets:
 *      `/models/*`, `/ort/*`, `/mediapipe/*`, `/icons/*`.
 *   3. Network-First with clean pass-through for app pages & same-origin shell
 *      resources (online requests always hit the network directly).
 */

const STATIC_CACHE_NAME = 'veritas-proctor-static-v8';
const SHELL_CACHE_NAME = 'veritas-proctor-shell-v8';
const ALLOWED_CACHES = new Set([STATIC_CACHE_NAME, SHELL_CACHE_NAME]);

const IMMUTABLE_PREFIXES = ['/models/', '/ort/', '/mediapipe/', '/icons/'];
const PRECACHE_ICONS = ['/manifest.webmanifest', '/icons/icon-192.png', '/icons/icon-512.png'];

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches
      .open(STATIC_CACHE_NAME)
      .then((cache) =>
        Promise.all(
          PRECACHE_ICONS.map((assetUrl) =>
            cache.add(assetUrl).catch(() => {
              // Non-fatal if any optional asset is unavailable during install
            })
          )
        )
      )
      .finally(() => self.skipWaiting())
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((cacheNames) =>
        Promise.all(
          cacheNames
            .filter((name) => !ALLOWED_CACHES.has(name))
            .map((name) => caches.delete(name))
        )
      )
      .then(() => self.clients.claim())
  );
});

self.addEventListener('message', (event) => {
  if (event?.data?.type === 'SKIP_WAITING') {
    self.skipWaiting();
  }
});

function isImmutableStaticPath(pathname) {
  return IMMUTABLE_PREFIXES.some((prefix) => pathname.startsWith(prefix));
}

function shouldStrictlyBypass(request, url) {
  // Never intercept non-GET methods (POST/PUT/PATCH/DELETE exam submissions, answers, events)
  if (request.method !== 'GET') return true;

  // Never intercept cross-origin requests
  if (url.origin !== self.location.origin) return true;

  // Strictly bypass API endpoints, WebSockets, and well-known discovery endpoints
  const p = url.pathname;
  if (
    p === '/api' ||
    p.startsWith('/api/') ||
    p === '/ws' ||
    p.startsWith('/ws/') ||
    p.startsWith('/.well-known/')
  ) {
    return true;
  }

  // Never intercept partial media range streams or invalid cache-mode combinations
  if (request.headers.has('range')) return true;
  if (request.cache === 'only-if-cached' && request.mode !== 'same-origin') return true;

  return false;
}

self.addEventListener('fetch', (event) => {
  const { request } = event;
  let url;
  try {
    url = new URL(request.url);
  } catch {
    return;
  }

  // Strictly bypass /api/*, /ws, non-GET, and cross-origin requests without touching them
  if (shouldStrictlyBypass(request, url)) {
    return;
  }

  // Strategy 1: Cache-First ONLY for immutable local static assets (/models, /ort, /mediapipe, /icons)
  if (isImmutableStaticPath(url.pathname)) {
    event.respondWith(
      caches.open(STATIC_CACHE_NAME).then(async (cache) => {
        const cached = await cache.match(request);
        if (cached) return cached;

        const networkResponse = await fetch(request);
        if (networkResponse && networkResponse.ok && networkResponse.type === 'basic') {
          cache.put(request, networkResponse.clone()).catch(() => {});
        }
        return networkResponse;
      })
    );
    return;
  }

  // Strategy 2: Network-First with clean pass-through for app pages & shell assets
  event.respondWith(
    fetch(request)
      .then((networkResponse) => {
        if (networkResponse && networkResponse.ok && networkResponse.type === 'basic') {
          const copy = networkResponse.clone();
          caches
            .open(SHELL_CACHE_NAME)
            .then((cache) => cache.put(request, copy))
            .catch(() => {});
        }
        return networkResponse;
      })
      .catch(async () => {
        const cache = await caches.open(SHELL_CACHE_NAME);
        const cached = await cache.match(request);
        if (cached) return cached;

        if (request.mode === 'navigate') {
          const rootFallback = await cache.match('/');
          if (rootFallback) return rootFallback;
          return new Response(
            '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>VeritasProctor Offline</title></head><body style="font-family:Inter,sans-serif;background:#F7F5F0;color:#0F2342;padding:32px;"><h1>VeritasProctor — Reconnecting</h1><p>Network connection interrupted. Reconnect to resume your Southern College MBA session.</p></body></html>',
            {
              status: 503,
              headers: { 'Content-Type': 'text/html; charset=utf-8' },
            }
          );
        }

        return new Response('Offline', { status: 503, statusText: 'Service Unavailable' });
      })
  );
});
