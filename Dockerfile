# =============================================================================
# VeritasProctor v5.0 (Southern College MBA Edition) — Multi-Stage Dockerfile
# Node.js 22 slim image with staged ONNX/MediaPipe WASM runtimes, Vite SPA build,
# bundled Apache-2.0/MIT Edge AI models, persistent SQLite + RSA-2048 JWKS
# storage, and non-root execution.
# =============================================================================

# --- Stage 1: Build Frontend SPA (Vite + React) ---
FROM node:22-slim AS builder

WORKDIR /app

COPY package.json package-lock.json ./
RUN npm ci

COPY scripts ./scripts
COPY shared ./shared
COPY client ./client
COPY server ./server

RUN node scripts/stage-wasm.mjs && npm run build

# --- Stage 2: Production Runtime ---
FROM node:22-slim AS runtime

WORKDIR /app

ENV NODE_ENV=production \
    PORT=3001 \
    HOST=0.0.0.0 \
    VERITAS_DB_PATH=/app/server/data/veritas.db \
    VERITAS_LTI_KEY_PATH=/app/server/data/lti-rs256-keypair.json

COPY package.json package-lock.json ./
RUN npm ci --omit=dev && npm cache clean --force

# Copy backend server, shared constants, downloadable agent kits, built SPA, and local Edge AI models
COPY server ./server
COPY shared ./shared
COPY extension ./extension
COPY desktop-agent ./desktop-agent
COPY --from=builder /app/client/dist ./client/dist
COPY --from=builder /app/client/public/models ./client/public/models

# Ensure persistent SQLite + LTI JWKS keypair directory is writable by non-root user
RUN mkdir -p /app/server/data && chown -R node:node /app/server/data

VOLUME ["/app/server/data"]

EXPOSE 3001

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD node -e "fetch('http://127.0.0.1:3001/api/health').then(r => process.exit(r.ok ? 0 : 1)).catch(() => process.exit(1))"

USER node

CMD ["node", "server/index.js"]
