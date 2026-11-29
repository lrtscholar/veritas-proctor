#!/usr/bin/env node
/**
 * VeritasProctor v9.0 — Optional Self-Hosted Kokoro-82M ONNX Weight Downloader
 * ============================================================================
 * Zero-dependency Node.js CLI that stages Apache-2.0 `onnx-community/Kokoro-82M-v1.0-ONNX`
 * quantized neural TTS weights + top 5 graded English voice style embeddings into:
 *
 *   client/public/models/kokoro/
 *     ├── model_quantized.onnx
 *     ├── tokenizer.json
 *     ├── config.json
 *     ├── manifest.json
 *     └── voices/
 *         ├── af_heart.bin
 *         ├── af_bella.bin
 *         ├── am_michael.bin
 *         ├── bf_emma.bin
 *         └── bm_george.bin
 *
 * Because `client/public/models/kokoro/` is gitignored, institutions can opt into
 * 100% air-gapped on-device neural speech synthesis without bloating Git history.
 *
 * Usage:
 *   node scripts/download-kokoro-model.mjs [--dry-run] [--force] [--dest=<path>] [--voices=af_heart,...]
 */

import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const PROJECT_ROOT = path.resolve(__dirname, '..');

export const KOKORO_HF_REPO = 'onnx-community/Kokoro-82M-v1.0-ONNX';
export const KOKORO_HF_REVISION = 'main';
export const KOKORO_LICENSE = 'Apache-2.0';
export const DEFAULT_HF_ENDPOINT = 'https://huggingface.co';
export const DEFAULT_DEST_DIR = path.join(PROJECT_ROOT, 'client', 'public', 'models', 'kokoro');

export const KOKORO_VOICE_IDS = [
  'af_heart',
  'af_bella',
  'am_michael',
  'bf_emma',
  'bm_george',
];

export const KOKORO_ASSETS = [
  {
    id: 'model_quantized',
    kind: 'model',
    localPath: 'model_quantized.onnx',
    remotePaths: ['onnx/model_quantized.onnx', 'model_quantized.onnx'],
    approxBytes: 92_400_000,
    description: 'Kokoro-82M v1.0 INT8/quantized ONNX neural TTS graph',
  },
  {
    id: 'tokenizer',
    kind: 'metadata',
    localPath: 'tokenizer.json',
    remotePaths: ['tokenizer.json'],
    approxBytes: 12_000,
    description: 'Kokoro phoneme vocabulary tokenizer',
  },
  {
    id: 'config',
    kind: 'metadata',
    localPath: 'config.json',
    remotePaths: ['config.json'],
    approxBytes: 4_000,
    description: 'Kokoro-82M model architecture configuration',
  },
  {
    id: 'voice_af_heart',
    kind: 'voice',
    voiceId: 'af_heart',
    localPath: 'voices/af_heart.bin',
    remotePaths: ['voices/af_heart.bin'],
    approxBytes: 522_240,
    description: 'Heart (US Female · Grade A) 256-D style embedding',
  },
  {
    id: 'voice_af_bella',
    kind: 'voice',
    voiceId: 'af_bella',
    localPath: 'voices/af_bella.bin',
    remotePaths: ['voices/af_bella.bin'],
    approxBytes: 522_240,
    description: 'Bella (US Female · Grade A) 256-D style embedding',
  },
  {
    id: 'voice_am_michael',
    kind: 'voice',
    voiceId: 'am_michael',
    localPath: 'voices/am_michael.bin',
    remotePaths: ['voices/am_michael.bin'],
    approxBytes: 522_240,
    description: 'Michael (US Male · Grade A) 256-D style embedding',
  },
  {
    id: 'voice_bf_emma',
    kind: 'voice',
    voiceId: 'bf_emma',
    localPath: 'voices/bf_emma.bin',
    remotePaths: ['voices/bf_emma.bin'],
    approxBytes: 522_240,
    description: 'Emma (UK Female · Grade A) 256-D style embedding',
  },
  {
    id: 'voice_bm_george',
    kind: 'voice',
    voiceId: 'bm_george',
    localPath: 'voices/bm_george.bin',
    remotePaths: ['voices/bm_george.bin'],
    approxBytes: 522_240,
    description: 'George (UK Male · Grade A) 256-D style embedding',
  },
];

function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes < 0) return '0 B';
  if (bytes < 1024) return `${bytes} B`;
  const units = ['KB', 'MB', 'GB'];
  let value = bytes;
  let idx = -1;
  while (value >= 1024 && idx < units.length - 1) {
    value /= 1024;
    idx += 1;
  }
  return `${value.toFixed(value >= 100 ? 0 : value >= 10 ? 1 : 2)} ${units[idx]}`;
}

function normalizeHexEtag(rawEtag) {
  if (!rawEtag) return null;
  const cleaned = String(rawEtag).replace(/^W\//i, '').replace(/^"+|"+$/g, '').trim().toLowerCase();
  return /^[0-9a-f]{64}$/.test(cleaned) ? cleaned : null;
}

export async function sha256File(filePath) {
  return new Promise((resolve, reject) => {
    const hash = crypto.createHash('sha256');
    const stream = fs.createReadStream(filePath);
    stream.on('data', (chunk) => hash.update(chunk));
    stream.on('error', reject);
    stream.on('end', () => resolve(hash.digest('hex')));
  });
}

export function buildHfResolveUrl(remotePath, {
  baseUrl = process.env.HF_ENDPOINT || DEFAULT_HF_ENDPOINT,
  repo = KOKORO_HF_REPO,
  revision = KOKORO_HF_REVISION,
} = {}) {
  const cleanBase = String(baseUrl || DEFAULT_HF_ENDPOINT).replace(/\/+$/, '');
  const cleanRemote = String(remotePath).replace(/^\/+/, '');
  return `${cleanBase}/${repo}/resolve/${encodeURIComponent(revision)}/${cleanRemote}`;
}

export function parseCliArgs(argv = process.argv.slice(2)) {
  const opts = {
    dryRun: false,
    force: false,
    help: false,
    destDir: DEFAULT_DEST_DIR,
    baseUrl: process.env.HF_ENDPOINT || DEFAULT_HF_ENDPOINT,
    revision: KOKORO_HF_REVISION,
    voices: null,
  };

  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === '--dry-run' || arg === '-n') {
      opts.dryRun = true;
    } else if (arg === '--force' || arg === '-f') {
      opts.force = true;
    } else if (arg === '--help' || arg === '-h') {
      opts.help = true;
    } else if (arg.startsWith('--dest=')) {
      opts.destDir = path.resolve(arg.slice('--dest='.length));
    } else if (arg === '--dest' && argv[i + 1]) {
      opts.destDir = path.resolve(argv[++i]);
    } else if (arg.startsWith('--base-url=') || arg.startsWith('--hf-mirror=')) {
      opts.baseUrl = arg.slice(arg.indexOf('=') + 1);
    } else if ((arg === '--base-url' || arg === '--hf-mirror') && argv[i + 1]) {
      opts.baseUrl = argv[++i];
    } else if (arg.startsWith('--revision=')) {
      opts.revision = arg.slice('--revision='.length);
    } else if (arg === '--revision' && argv[i + 1]) {
      opts.revision = argv[++i];
    } else if (arg.startsWith('--voices=')) {
      opts.voices = arg
        .slice('--voices='.length)
        .split(',')
        .map((v) => v.trim())
        .filter(Boolean);
    } else if (arg === '--voices' && argv[i + 1]) {
      opts.voices = argv[++i]
        .split(',')
        .map((v) => v.trim())
        .filter(Boolean);
    }
  }

  return opts;
}

function selectAssets(voicesFilter = null) {
  if (!Array.isArray(voicesFilter) || voicesFilter.length === 0) {
    return KOKORO_ASSETS;
  }
  const allowed = new Set(voicesFilter);
  return KOKORO_ASSETS.filter((asset) => asset.kind !== 'voice' || allowed.has(asset.voiceId));
}

function printUsage() {
  console.log(`
VeritasProctor v9.0 — Kokoro-82M ONNX Neural TTS Asset Downloader (${KOKORO_LICENSE})
Source: ${KOKORO_HF_REPO}

Usage:
  node scripts/download-kokoro-model.mjs [options]

Options:
  --dry-run, -n           Preview download plan and local status without downloading
  --force, -f             Overwrite existing local files
  --dest <dir>            Destination directory (default: client/public/models/kokoro)
  --hf-mirror <url>       Override Hugging Face endpoint (or set HF_ENDPOINT env var)
  --revision <rev>        Hugging Face branch/tag/commit (default: main)
  --voices <csv>          Subset of voices to download (default: ${KOKORO_VOICE_IDS.join(',')})
  --help, -h              Show this help message
`.trim());
}

async function fetchWithFallback(remotePaths, { baseUrl, revision, token }) {
  const headers = {
    'User-Agent': 'VeritasProctor-KokoroDownloader/9.0',
  };
  if (token) {
    headers.Authorization = `Bearer ${token}`;
  }

  let lastError = null;
  for (const remotePath of remotePaths) {
    const url = buildHfResolveUrl(remotePath, { baseUrl, revision });
    try {
      const response = await fetch(url, {
        method: 'GET',
        redirect: 'follow',
        headers,
      });
      if (response.ok) {
        return { response, url, remotePath };
      }
      lastError = new Error(`HTTP ${response.status} ${response.statusText} for ${url}`);
      // Drain body cleanly before trying fallback path
      try {
        await response.arrayBuffer();
      } catch {
        // Ignore drain error
      }
    } catch (err) {
      lastError = err;
    }
  }

  throw lastError || new Error(`Failed to fetch any candidate path: ${remotePaths.join(', ')}`);
}

async function downloadSingleAsset(asset, { destDir, baseUrl, revision, force, token, logger }) {
  const targetPath = path.join(destDir, asset.localPath);
  const targetParent = path.dirname(targetPath);

  if (!force && fs.existsSync(targetPath)) {
    const stat = fs.statSync(targetPath);
    if (stat.size > 0) {
      const sha256 = await sha256File(targetPath);
      logger.log(
        `  [skip] ${asset.localPath} already present (${formatBytes(stat.size)}, sha256:${sha256.slice(0, 12)}...)`
      );
      return {
        id: asset.id,
        localPath: asset.localPath,
        destPath: targetPath,
        status: 'skipped',
        bytes: stat.size,
        sha256,
        expectedSha256: null,
        verification: 'local_cached',
        url: buildHfResolveUrl(asset.remotePaths[0], { baseUrl, revision }),
      };
    }
  }

  fs.mkdirSync(targetParent, { recursive: true });
  const tempPath = `${targetPath}.part`;

  const { response, url } = await fetchWithFallback(asset.remotePaths, {
    baseUrl,
    revision,
    token,
  });

  const expectedSha256 =
    normalizeHexEtag(response.headers.get('x-linked-etag')) ||
    normalizeHexEtag(response.headers.get('etag'));
  const totalBytesHeader = Number.parseInt(response.headers.get('content-length') || '', 10);
  const totalBytes = Number.isFinite(totalBytesHeader) && totalBytesHeader > 0 ? totalBytesHeader : null;

  const hash = crypto.createHash('sha256');
  const writeStream = fs.createWriteStream(tempPath);
  let downloadedBytes = 0;
  let lastLoggedPct = -1;
  let lastLogTime = 0;

  const isTty = Boolean(process.stdout && process.stdout.isTTY);

  try {
    if (!response.body || typeof response.body.getReader !== 'function') {
      const buf = Buffer.from(await response.arrayBuffer());
      hash.update(buf);
      writeStream.write(buf);
      downloadedBytes = buf.length;
    } else {
      const reader = response.body.getReader();
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        const chunk = Buffer.from(value.buffer, value.byteOffset, value.byteLength);
        hash.update(chunk);
        downloadedBytes += chunk.length;
        if (!writeStream.write(chunk)) {
          await new Promise((resolve) => writeStream.once('drain', resolve));
        }

        const now = Date.now();
        if (totalBytes) {
          const pct = Math.min(100, Math.floor((downloadedBytes / totalBytes) * 100));
          const stepReached = pct >= lastLoggedPct + 10 || pct === 100;
          if (stepReached || (isTty && now - lastLogTime >= 250)) {
            lastLoggedPct = pct;
            lastLogTime = now;
            if (isTty) {
              process.stdout.write(
                `\r  [down] ${asset.localPath.padEnd(24)} ${String(pct).padStart(3)}% (${formatBytes(downloadedBytes)} / ${formatBytes(totalBytes)})`
              );
            } else if (stepReached && totalBytes >= 1_000_000) {
              logger.log(
                `  [down] ${asset.localPath} ${pct}% (${formatBytes(downloadedBytes)} / ${formatBytes(totalBytes)})`
              );
            }
          }
        }
      }
      if (isTty && totalBytes) {
        process.stdout.write('\n');
      }
    }

    await new Promise((resolve, reject) => {
      writeStream.on('error', reject);
      writeStream.end(resolve);
    });

    const sha256 = hash.digest('hex');

    let verification = 'sha256_computed';
    if (expectedSha256) {
      if (sha256 !== expectedSha256) {
        try {
          fs.unlinkSync(tempPath);
        } catch {
          // Ignore cleanup error
        }
        throw new Error(
          `SHA-256 mismatch for ${asset.localPath}: expected ${expectedSha256}, got ${sha256}`
        );
      }
      verification = 'lfs_sha256_verified';
    }

    fs.renameSync(tempPath, targetPath);
    logger.log(
      `  [ok]   ${asset.localPath} (${formatBytes(downloadedBytes)}) [${verification}] sha256:${sha256.slice(0, 16)}...`
    );

    return {
      id: asset.id,
      localPath: asset.localPath,
      destPath: targetPath,
      status: 'downloaded',
      bytes: downloadedBytes,
      sha256,
      expectedSha256,
      verification,
      url,
    };
  } catch (err) {
    try {
      writeStream.destroy();
    } catch {
      // Ignore
    }
    try {
      if (fs.existsSync(tempPath)) fs.unlinkSync(tempPath);
    } catch {
      // Ignore
    }
    throw err;
  }
}

export async function downloadKokoroAssets(options = {}) {
  const {
    dryRun = false,
    force = false,
    destDir = DEFAULT_DEST_DIR,
    baseUrl = process.env.HF_ENDPOINT || DEFAULT_HF_ENDPOINT,
    revision = KOKORO_HF_REVISION,
    voices = null,
    token = process.env.HF_TOKEN || process.env.HUGGINGFACE_HUB_TOKEN || null,
    logger = console,
  } = options;

  const selected = selectAssets(voices);
  const approxTotal = selected.reduce((sum, item) => sum + (item.approxBytes || 0), 0);

  logger.log(
    `[kokoro] VeritasProctor v9.0 Edge Neural TTS (${KOKORO_HF_REPO} @ ${revision}, ${KOKORO_LICENSE})`
  );
  logger.log(`[kokoro] Destination: ${destDir}`);
  logger.log(
    `[kokoro] Mode: ${dryRun ? 'DRY RUN (no network calls, no files written)' : force ? 'DOWNLOAD (force overwrite)' : 'DOWNLOAD (resume/skip existing)'}`
  );
  logger.log(
    `[kokoro] Assets selected: ${selected.length} files (~${formatBytes(approxTotal)} estimated total)`
  );

  const results = [];

  if (dryRun) {
    logger.log('\nPlanned assets:');
    for (const asset of selected) {
      const targetPath = path.join(destDir, asset.localPath);
      const primaryUrl = buildHfResolveUrl(asset.remotePaths[0], { baseUrl, revision });
      const exists = fs.existsSync(targetPath);
      const localBytes = exists ? fs.statSync(targetPath).size : 0;
      const localSha = exists && localBytes > 0 ? await sha256File(targetPath) : null;
      const action = exists && !force ? 'skip (exists)' : 'download';

      logger.log(`  - ${asset.localPath}`);
      logger.log(`      URL:    ${primaryUrl}`);
      logger.log(`      Action: ${action} | Approx: ~${formatBytes(asset.approxBytes)}`);
      if (localSha) {
        logger.log(`      Local:  ${formatBytes(localBytes)} | SHA-256: ${localSha}`);
      }

      results.push({
        id: asset.id,
        localPath: asset.localPath,
        destPath: targetPath,
        status: 'planned',
        plannedAction: action,
        bytes: localBytes || asset.approxBytes,
        sha256: localSha,
        verification: localSha ? 'local_cached' : 'pending_download',
        url: primaryUrl,
      });
    }

    logger.log(
      `\n[kokoro] Dry run complete. Run without --dry-run to stage ~${formatBytes(approxTotal)} into ${path.relative(PROJECT_ROOT, destDir) || destDir}.`
    );
    return {
      dryRun: true,
      repo: KOKORO_HF_REPO,
      revision,
      license: KOKORO_LICENSE,
      destDir,
      files: results,
    };
  }

  fs.mkdirSync(destDir, { recursive: true });
  const startedAt = Date.now();

  for (const asset of selected) {
    const result = await downloadSingleAsset(asset, {
      destDir,
      baseUrl,
      revision,
      force,
      token,
      logger,
    });
    results.push(result);
  }

  const totalBytes = results.reduce((sum, item) => sum + (item.bytes || 0), 0);
  const elapsedSec = ((Date.now() - startedAt) / 1000).toFixed(1);

  const manifest = {
    repo: KOKORO_HF_REPO,
    revision,
    license: KOKORO_LICENSE,
    generatedAt: new Date().toISOString(),
    totalBytes,
    files: results.map((item) => ({
      id: item.id,
      path: item.localPath,
      bytes: item.bytes,
      sha256: item.sha256,
      verification: item.verification,
      sourceUrl: item.url,
    })),
  };

  const manifestPath = path.join(destDir, 'manifest.json');
  fs.writeFileSync(manifestPath, `${JSON.stringify(manifest, null, 2)}\n`, 'utf8');

  logger.log('\nSHA-256 Verification Summary:');
  logger.log('─'.repeat(96));
  for (const item of results) {
    logger.log(
      `  ${item.localPath.padEnd(24)} ${formatBytes(item.bytes).padStart(10)}  ${item.verification.padEnd(20)}  ${item.sha256}`
    );
  }
  logger.log('─'.repeat(96));
  logger.log(
    `[kokoro] Ready! ${results.length} assets verified (${formatBytes(totalBytes)}) in ${elapsedSec}s.`
  );
  logger.log(`[kokoro] Manifest written to ${manifestPath}`);

  return {
    dryRun: false,
    repo: KOKORO_HF_REPO,
    revision,
    license: KOKORO_LICENSE,
    destDir,
    manifestPath,
    totalBytes,
    files: results,
  };
}

const isDirectRun =
  process.argv[1] && path.resolve(process.argv[1]) === path.resolve(__filename);

if (isDirectRun) {
  const cliOpts = parseCliArgs(process.argv.slice(2));
  if (cliOpts.help) {
    printUsage();
    process.exit(0);
  }
  downloadKokoroAssets(cliOpts).catch((err) => {
    console.error(`[kokoro] Download failed: ${err?.message || err}`);
    process.exit(1);
  });
}
