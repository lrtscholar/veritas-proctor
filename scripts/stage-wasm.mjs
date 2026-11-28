#!/usr/bin/env node
/**
 * VeritasProctor — Idempotent WASM Runtime Asset Stager
 * =====================================================
 * Copies browser edge-AI WebAssembly binaries from npm packages into client/public/
 * so large vendored WASM assets stay out of Git while local dev, Vite builds, CI,
 * and Docker images always ship self-hosted, zero-CDN ONNX Runtime & MediaPipe runtimes.
 *
 *   node_modules/onnxruntime-web/dist/ort-wasm*.{wasm,mjs} -> client/public/ort/
 *   node_modules/@mediapipe/tasks-vision/wasm/*            -> client/public/mediapipe/
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const PROJECT_ROOT = path.resolve(__dirname, '..');

function stageDirectory({ label, srcDir, destDir, filterFn }) {
  if (!fs.existsSync(srcDir)) {
    throw new Error(
      `[stage-wasm] Missing source directory for ${label}: ${srcDir}. Run "npm install" or "npm ci" first.`
    );
  }

  fs.mkdirSync(destDir, { recursive: true });
  const entries = fs.readdirSync(srcDir, { withFileTypes: true });
  let total = 0;
  let copied = 0;
  let skipped = 0;

  for (const entry of entries) {
    if (!entry.isFile()) continue;
    if (filterFn && !filterFn(entry.name)) continue;

    total += 1;
    const srcPath = path.join(srcDir, entry.name);
    const destPath = path.join(destDir, entry.name);
    const srcStat = fs.statSync(srcPath);

    let needsCopy = true;
    if (fs.existsSync(destPath)) {
      const destStat = fs.statSync(destPath);
      if (destStat.size === srcStat.size && destStat.mtimeMs >= srcStat.mtimeMs) {
        needsCopy = false;
      }
    }

    if (needsCopy) {
      fs.copyFileSync(srcPath, destPath);
      copied += 1;
    } else {
      skipped += 1;
    }
  }

  return { label, total, copied, skipped, destDir };
}

export function stageWasmAssets() {
  const ortResult = stageDirectory({
    label: 'onnxruntime-web',
    srcDir: path.join(PROJECT_ROOT, 'node_modules', 'onnxruntime-web', 'dist'),
    destDir: path.join(PROJECT_ROOT, 'client', 'public', 'ort'),
    filterFn: (name) => /^ort-wasm.*\.(?:wasm|mjs)$/i.test(name),
  });

  const mediapipeResult = stageDirectory({
    label: '@mediapipe/tasks-vision',
    srcDir: path.join(PROJECT_ROOT, 'node_modules', '@mediapipe', 'tasks-vision', 'wasm'),
    destDir: path.join(PROJECT_ROOT, 'client', 'public', 'mediapipe'),
    filterFn: () => true,
  });

  if (ortResult.total === 0) {
    throw new Error('[stage-wasm] No ort-wasm*.{wasm,mjs} files found in onnxruntime-web/dist.');
  }
  if (mediapipeResult.total === 0) {
    throw new Error('[stage-wasm] No files found in @mediapipe/tasks-vision/wasm.');
  }

  return { ort: ortResult, mediapipe: mediapipeResult };
}

const isDirectRun =
  process.argv[1] && path.resolve(process.argv[1]) === path.resolve(__filename);

if (isDirectRun) {
  const { ort, mediapipe } = stageWasmAssets();
  console.log(
    `[stage-wasm] Staged ${ort.total} ONNX Runtime WASM files -> client/public/ort (${ort.copied} copied, ${ort.skipped} up-to-date) and ${mediapipe.total} MediaPipe WASM files -> client/public/mediapipe (${mediapipe.copied} copied, ${mediapipe.skipped} up-to-date).`
  );
}
