/**
 * VeritasProctor — Tier 1 Biometrics, Anti-Spoofing, YOLOX-Nano, Fairness & HOI Engine
 * ====================================================================================
 * Privacy-first, 100% in-browser Apache-2.0 ONNX & Vision algorithms:
 *   1. FaceXBiometricVerifier (`facex_nano.onnx`, 784 KB, 256-D L2-normalized embedding):
 *      - 112×112 RGB CHW float32 `(px - 127.5) / 128.0` preprocessing with 15% bbox margin.
 *      - Continuous biometric identity verification against enrolled baseline selfie.
 *   2. MiniFasNetSpoofDetector (`minifasnet_v2.onnx`, 1.7 MB, Silent-Face-Anti-Spoofing):
 *      - Exact 2.7× scaled centered face crop, resized to 80×80, BGR float32 `[0..255]` CHW.
 *      - Passive photo / screen-replay / mask anti-spoofing (`softmax(logits)[1]` = REAL).
 *   3. YoloxNanoOnnxDetector (`yolox_nano.onnx`, 3.5 MB, Megvii YOLOX-Nano Apache-2.0):
 *      - 416×416 aspect-preserving gray-114 letterbox, BGR float32 `[0..255]` CHW.
 *      - Exact anchor-free multi-stride `[8, 16, 32]` (52×52 + 26×26 + 13×13 = 3549 anchors)
 *        grid decoder + class-aware NMS + `PROHIBITED_OBJECT_MAP` & `person` count tracking.
 *   4. ClaheLightingNormalizer (Yoder-Himes et al. 2022 low-light fairness mitigation):
 *      - Fast illumination quality & deficit telemetry + chrominance-preserving adaptive
 *        gamma & tile-based CLAHE enhancement for dim exam rooms without distorting lit rooms.
 *   5. StaticBackgroundAndHoiFilter (SentinelVision FP mitigation + AutoOEP 2025 HOI):
 *      - Room-scan static background object calibration (`IoU > 0.65`) coupled with 21-landmark
 *        Hand-Object Interaction (HOI) scoring (`IoU` + normalized fingertip proximity).
 */

import { PROHIBITED_OBJECT_MAP } from '../../../shared/constants.js';

export const BIOMETRIC_COCO_80_CLASSES = [
  'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat', 'traffic light',
  'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
  'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
  'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard',
  'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
  'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
  'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard',
  'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase',
  'scissors', 'teddy bear', 'hair drier', 'toothbrush',
];

function clamp(v, lo, hi) {
  if (!Number.isFinite(v)) return lo;
  return v < lo ? lo : v > hi ? hi : v;
}

function nowMs() {
  return typeof performance !== 'undefined' && typeof performance.now === 'function'
    ? performance.now()
    : Date.now();
}

export function computeBoxIoU(a, b) {
  if (!a || !b) return 0;
  const x1 = Math.max(a.x, b.x);
  const y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.width, b.x + b.width);
  const y2 = Math.min(a.y + a.height, b.y + b.height);
  const interW = Math.max(0, x2 - x1);
  const interH = Math.max(0, y2 - y1);
  const inter = interW * interH;
  if (inter <= 0) return 0;
  const areaA = Math.max(0, a.width * a.height);
  const areaB = Math.max(0, b.width * b.height);
  return inter / (areaA + areaB - inter + 1e-6);
}

export function l2Normalize(vec) {
  const out = new Float32Array(vec.length);
  let sumSq = 0;
  for (let i = 0; i < vec.length; i += 1) {
    const v = Number(vec[i]) || 0;
    sumSq += v * v;
  }
  const norm = Math.sqrt(sumSq);
  if (norm < 1e-12) return out;
  const inv = 1 / norm;
  for (let i = 0; i < vec.length; i += 1) {
    out[i] = (Number(vec[i]) || 0) * inv;
  }
  return out;
}

export function cosineSimilarity(a, b) {
  if (!a || !b || a.length !== b.length || a.length === 0) return 0;
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i += 1) {
    const va = Number(a[i]) || 0;
    const vb = Number(b[i]) || 0;
    dot += va * vb;
    normA += va * va;
    normB += vb * vb;
  }
  const denom = Math.sqrt(normA) * Math.sqrt(normB);
  if (denom < 1e-12) return 0;
  return clamp(dot / denom, -1, 1);
}

export function softmax(logits) {
  const n = logits.length;
  if (n === 0) return [];
  let maxVal = -Infinity;
  for (let i = 0; i < n; i += 1) {
    if (logits[i] > maxVal) maxVal = logits[i];
  }
  const exps = new Array(n);
  let sum = 0;
  for (let i = 0; i < n; i += 1) {
    const e = Math.exp(logits[i] - maxVal);
    exps[i] = e;
    sum += e;
  }
  if (sum <= 0) return exps.map(() => 1 / n);
  return exps.map((e) => e / sum);
}

function getSourceDims(videoOrCanvas) {
  const srcW = videoOrCanvas?.videoWidth || videoOrCanvas?.width || 0;
  const srcH = videoOrCanvas?.videoHeight || videoOrCanvas?.height || 0;
  return { srcW, srcH };
}

function normalizeBboxToPixels(faceBbox, srcW, srcH) {
  if (!faceBbox || !Number.isFinite(faceBbox.width) || !Number.isFinite(faceBbox.height)) {
    return {
      x: srcW * 0.25,
      y: srcH * 0.15,
      width: srcW * 0.5,
      height: srcH * 0.65,
    };
  }
  // Support normalized [0..1] bounding boxes as well as pixel boxes
  const isNormalized =
    faceBbox.width <= 1.05 &&
    faceBbox.height <= 1.05 &&
    faceBbox.x <= 1.05 &&
    faceBbox.y <= 1.05;
  if (isNormalized) {
    return {
      x: clamp(faceBbox.x, 0, 1) * srcW,
      y: clamp(faceBbox.y, 0, 1) * srcH,
      width: Math.max(4, clamp(faceBbox.width, 0, 1) * srcW),
      height: Math.max(4, clamp(faceBbox.height, 0, 1) * srcH),
    };
  }
  return {
    x: clamp(faceBbox.x, 0, srcW),
    y: clamp(faceBbox.y, 0, srcH),
    width: Math.max(4, clamp(faceBbox.width, 0, srcW)),
    height: Math.max(4, clamp(faceBbox.height, 0, srcH)),
  };
}

/**
 * Shared ONNX session loader for browser (`onnxruntime-web`) & injected Node test runtimes.
 * Configures `ort.env.wasm.wasmPaths = '/ort/'`, `numThreads = 1`, and probes
 * `['webgpu', 'wasm']` with safe fallback to `['wasm']`.
 */
async function createOnnxSession(
  modelSource,
  { wasmPaths = '/ort/', ort: injectedOrt = null, preferWebGpu = true } = {}
) {
  const isInjected = Boolean(injectedOrt);
  const ort = injectedOrt || (await import('onnxruntime-web'));

  if (ort?.env?.wasm) {
    ort.env.wasm.wasmPaths = wasmPaths;
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.proxy = false;
  }

  // In Node / test harnesses with injected `onnxruntime-node`, use native CPU EP
  if (isInjected || typeof window === 'undefined') {
    const session = await ort.InferenceSession.create(modelSource, {
      graphOptimizationLevel: 'all',
    });
    return { ort, session, executionProvider: 'cpu' };
  }

  let hasWebGpuAdapter = false;
  if (preferWebGpu && typeof navigator !== 'undefined' && navigator.gpu?.requestAdapter) {
    try {
      const adapter = await navigator.gpu.requestAdapter();
      hasWebGpuAdapter = Boolean(adapter);
    } catch {
      hasWebGpuAdapter = false;
    }
  }

  if (hasWebGpuAdapter) {
    try {
      const session = await ort.InferenceSession.create(modelSource, {
        executionProviders: ['webgpu', 'wasm'],
        graphOptimizationLevel: 'all',
      });
      return { ort, session, executionProvider: 'webgpu' };
    } catch {
      // Safe fallback to WASM below
    }
  }

  const session = await ort.InferenceSession.create(modelSource, {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all',
  });
  return { ort, session, executionProvider: 'wasm' };
}

/* ============================================================================
 * 1. FaceX-Nano Biometric Identity Verifier (`facex_nano.onnx`)
 * ============================================================================ */

/**
 * Converts a 112×112 RGBA pixel buffer into RGB CHW Float32 `[1, 3, 112, 112]`
 * normalized via `(px - 127.5) / 128.0`.
 */
export function preprocessFaceXRgb112(rgbaData, size = 112) {
  const area = size * size;
  const chw = new Float32Array(3 * area);
  const inv128 = 1 / 128.0;
  for (let i = 0; i < area; i += 1) {
    const p = i * 4;
    chw[i] = (rgbaData[p] - 127.5) * inv128;
    chw[area + i] = (rgbaData[p + 1] - 127.5) * inv128;
    chw[2 * area + i] = (rgbaData[p + 2] - 127.5) * inv128;
  }
  return chw;
}

export class FaceXBiometricVerifier {
  constructor(options = {}) {
    this.modelUrl = options.modelUrl || '/models/facex_nano.onnx';
    this.wasmPaths = options.wasmPaths || '/ort/';
    this.inputSize = options.inputSize || 112;
    this.marginRatio = options.marginRatio ?? 0.15;
    this.matchThreshold = options.matchThreshold ?? 0.42;
    this.preferWebGpu = options.preferWebGpu ?? true;
    this._injectedOrt = options.ort || null;

    this.ort = null;
    this.session = null;
    this.inputName = 'input';
    this.outputName = 'embedding';
    this.executionProvider = null;
    this.ready = false;
    this.initError = null;

    this.baselineEmbedding = null;
    this._busy = false;
    this._canvas = null;
    this._ctx = null;
  }

  get hasBaseline() {
    return Boolean(this.baselineEmbedding && this.baselineEmbedding.length > 0);
  }

  async init(overrides = {}) {
    if (this.ready) return this.getStatus();
    const modelUrl = overrides.modelUrl || this.modelUrl;
    const wasmPaths = overrides.wasmPaths || this.wasmPaths;
    const injectedOrt = overrides.ort || this._injectedOrt;

    try {
      const { ort, session, executionProvider } = await createOnnxSession(modelUrl, {
        wasmPaths,
        ort: injectedOrt,
        preferWebGpu: overrides.preferWebGpu ?? this.preferWebGpu,
      });
      this.ort = ort;
      this.session = session;
      this.inputName = session.inputNames?.[0] || 'input';
      this.outputName = session.outputNames?.[0] || 'embedding';
      this.executionProvider = executionProvider;
      this.ready = true;
      this.initError = null;
    } catch (err) {
      this.ready = false;
      this.initError = err?.message || String(err);
    }

    return this.getStatus();
  }

  getStatus() {
    return {
      ready: this.ready,
      engine: 'facex-nano-onnx',
      modelUrl: this.modelUrl,
      executionProvider: this.executionProvider,
      hasBaseline: this.hasBaseline,
      initError: this.initError,
    };
  }

  setBaselineEmbedding(embedding) {
    if (!embedding || !embedding.length) {
      this.baselineEmbedding = null;
      return;
    }
    this.baselineEmbedding = l2Normalize(embedding);
  }

  /**
   * Crops the face bounding box with 15% margin, resizes to 112×112, and
   * converts RGB to CHW float32 `(px - 127.5) / 128.0`.
   */
  preprocess(videoEl, faceBbox) {
    const { srcW, srcH } = getSourceDims(videoEl);
    if (!srcW || !srcH) return null;

    const px = normalizeBboxToPixels(faceBbox, srcW, srcH);
    const padX = px.width * this.marginRatio;
    const padY = px.height * this.marginRatio;

    const sx = clamp(Math.floor(px.x - padX), 0, srcW - 1);
    const sy = clamp(Math.floor(px.y - padY), 0, srcH - 1);
    const ex = clamp(Math.ceil(px.x + px.width + padX), sx + 1, srcW);
    const ey = clamp(Math.ceil(px.y + px.height + padY), sy + 1, srcH);
    const sw = Math.max(1, ex - sx);
    const sh = Math.max(1, ey - sy);

    const size = this.inputSize;
    if (!this._canvas) {
      this._canvas = document.createElement('canvas');
      this._canvas.width = size;
      this._canvas.height = size;
      this._ctx = this._canvas.getContext('2d', { willReadFrequently: true });
    } else if (this._canvas.width !== size || this._canvas.height !== size) {
      this._canvas.width = size;
      this._canvas.height = size;
    }

    this._ctx.drawImage(videoEl, sx, sy, sw, sh, 0, 0, size, size);
    const imgData = this._ctx.getImageData(0, 0, size, size).data;
    return preprocessFaceXRgb112(imgData, size);
  }

  async extractEmbeddingFromTensor(chwFloat32) {
    if (!this.ready || !this.session || !this.ort || !chwFloat32) return null;
    if (this._busy) return null;

    this._busy = true;
    const t0 = nowMs();
    try {
      const tensor = new this.ort.Tensor('float32', chwFloat32, [
        1,
        3,
        this.inputSize,
        this.inputSize,
      ]);
      const outputs = await this.session.run({ [this.inputName]: tensor });
      const out = outputs[this.outputName] || Object.values(outputs)[0];
      const embedding = l2Normalize(out.data);
      return {
        embedding,
        latencyMs: Number((nowMs() - t0).toFixed(2)),
      };
    } finally {
      this._busy = false;
    }
  }

  async extractEmbedding(videoEl, faceBbox) {
    if (!this.ready || !videoEl) return null;
    const chw = this.preprocess(videoEl, faceBbox);
    if (!chw) return null;
    return this.extractEmbeddingFromTensor(chw);
  }

  /**
   * Captures and stores the candidate's baseline 256-D L2-normalized embedding.
   */
  async enroll(videoEl, faceBbox) {
    const extracted = await this.extractEmbedding(videoEl, faceBbox);
    if (!extracted?.embedding) {
      return {
        ok: false,
        embedding: null,
        latencyMs: 0,
        engine: 'facex-nano-onnx',
      };
    }
    this.baselineEmbedding = extracted.embedding;
    return {
      ok: true,
      embedding: extracted.embedding,
      dimensions: extracted.embedding.length,
      latencyMs: extracted.latencyMs,
      engine: 'facex-nano-onnx',
    };
  }

  /**
   * Compares a 256-D candidate embedding against the enrolled baseline embedding.
   */
  verifyEmbedding(embedding, latencyMs = 0) {
    if (!this.hasBaseline || !embedding) {
      return {
        similarity: 1,
        identityDrift: 0,
        matched: true,
        enrolled: this.hasBaseline,
        latencyMs,
        engine: 'facex-nano-onnx',
      };
    }
    const normalized = l2Normalize(embedding);
    const rawCos = cosineSimilarity(this.baselineEmbedding, normalized);
    const similarity = Number(clamp(rawCos, 0, 1).toFixed(4));
    // Calibrated drift curve: sim >= 0.72 -> 0.00 drift; sim = 0.42 -> ~0.52; sim <= 0.14 -> 1.00
    const identityDrift = Number(clamp((0.72 - similarity) / 0.58, 0, 1).toFixed(4));
    const matched = similarity >= this.matchThreshold;

    return {
      similarity,
      identityDrift,
      matched,
      enrolled: true,
      rawCosineSimilarity: Number(rawCos.toFixed(4)),
      latencyMs: Number(latencyMs.toFixed ? latencyMs.toFixed(2) : latencyMs),
      engine: 'facex-nano-onnx',
    };
  }

  async verify(videoEl, faceBbox) {
    if (!this.ready) {
      return {
        similarity: 1,
        identityDrift: 0,
        matched: true,
        enrolled: this.hasBaseline,
        latencyMs: 0,
        engine: 'facex-nano-onnx',
      };
    }
    const extracted = await this.extractEmbedding(videoEl, faceBbox);
    if (!extracted?.embedding) {
      return {
        similarity: 1,
        identityDrift: 0,
        matched: true,
        enrolled: this.hasBaseline,
        latencyMs: 0,
        engine: 'facex-nano-onnx',
      };
    }
    return this.verifyEmbedding(extracted.embedding, extracted.latencyMs);
  }

  dispose() {
    if (this.session && typeof this.session.release === 'function') {
      try {
        this.session.release();
      } catch {
        // Ignore
      }
    }
    this.session = null;
    this.ready = false;
    this._busy = false;
  }
}

/* ============================================================================
 * 2. MiniFASNetV2 Passive Face Anti-Spoofing (`minifasnet_v2.onnx`)
 * ============================================================================ */

/**
 * Exact Silent-Face-Anti-Spoofing `CropImage` 2.7× scaled crop centered on the
 * face bounding box and shifted/clamped into frame bounds.
 */
export function computeMiniFasNetCrop(faceBbox, srcW, srcH, targetScale = 2.7) {
  const px = normalizeBboxToPixels(faceBbox, srcW, srcH);
  const scale = Math.min(
    (srcH - 1) / Math.max(1, px.height),
    (srcW - 1) / Math.max(1, px.width),
    targetScale
  );

  const newW = px.width * scale;
  const newH = px.height * scale;
  const centerX = px.x + px.width * 0.5;
  const centerY = px.y + px.height * 0.5;

  let x1 = centerX - newW * 0.5;
  let y1 = centerY - newH * 0.5;
  let x2 = centerX + newW * 0.5;
  let y2 = centerY + newH * 0.5;

  if (x1 < 0) {
    x2 -= x1;
    x1 = 0;
  }
  if (y1 < 0) {
    y2 -= y1;
    y1 = 0;
  }
  if (x2 > srcW - 1) {
    x1 -= x2 - (srcW - 1);
    x2 = srcW - 1;
  }
  if (y2 > srcH - 1) {
    y1 -= y2 - (srcH - 1);
    y2 = srcH - 1;
  }

  const sx = clamp(Math.floor(x1), 0, Math.max(0, srcW - 1));
  const sy = clamp(Math.floor(y1), 0, Math.max(0, srcH - 1));
  const ex = clamp(Math.ceil(x2), sx + 1, srcW);
  const ey = clamp(Math.ceil(y2), sy + 1, srcH);

  return {
    sx,
    sy,
    sw: Math.max(1, ex - sx),
    sh: Math.max(1, ey - sy),
    scaleUsed: Number(scale.toFixed(3)),
  };
}

/**
 * Converts an 80×80 RGBA buffer to **BGR** float32 `[0..255]` unnormalized CHW `[1, 3, 80, 80]`.
 */
export function preprocessMiniFasNetBgr80(rgbaData, size = 80) {
  const area = size * size;
  const chw = new Float32Array(3 * area);
  for (let i = 0; i < area; i += 1) {
    const p = i * 4;
    chw[i] = rgbaData[p + 2]; // B
    chw[area + i] = rgbaData[p + 1]; // G
    chw[2 * area + i] = rgbaData[p]; // R
  }
  return chw;
}

/**
 * Decodes MiniFASNetV2 `[3]` logits into live/spoof probabilities (`idx === 1` is REAL live face).
 */
export function decodeMiniFasNetLogits(rawLogits, liveThreshold = 0.45, latencyMs = 0) {
  const logits = [
    Number(rawLogits?.[0] ?? 0),
    Number(rawLogits?.[1] ?? 0),
    Number(rawLogits?.[2] ?? 0),
  ];
  const probs = softmax(logits);
  let argmax = 0;
  if (probs[1] > probs[argmax]) argmax = 1;
  if (probs[2] > probs[argmax]) argmax = 2;

  const liveConfidence = Number(clamp(probs[1], 0, 1).toFixed(4));
  const spoofProbability = Number(clamp(1 - probs[1], 0, 1).toFixed(4));
  const isReal = argmax === 1 || probs[1] >= liveThreshold;

  return {
    isReal,
    liveConfidence,
    spoofProbability,
    argmax,
    logits: logits.map((v) => Number(v.toFixed(4))),
    probs: probs.map((v) => Number(v.toFixed(4))),
    latencyMs: Number(latencyMs.toFixed ? latencyMs.toFixed(2) : latencyMs),
    engine: 'minifasnet-v2-onnx',
  };
}

export class MiniFasNetSpoofDetector {
  constructor(options = {}) {
    this.modelUrl = options.modelUrl || '/models/minifasnet_v2.onnx';
    this.wasmPaths = options.wasmPaths || '/ort/';
    this.inputSize = options.inputSize || 80;
    this.cropScale = options.cropScale ?? 2.7;
    this.liveThreshold = options.liveThreshold ?? 0.45;
    this.preferWebGpu = options.preferWebGpu ?? true;
    this._injectedOrt = options.ort || null;

    this.ort = null;
    this.session = null;
    this.inputName = 'input';
    this.outputName = 'output';
    this.executionProvider = null;
    this.ready = false;
    this.initError = null;

    this._busy = false;
    this._canvas = null;
    this._ctx = null;
  }

  async init(overrides = {}) {
    if (this.ready) return this.getStatus();
    const modelUrl = overrides.modelUrl || this.modelUrl;
    const wasmPaths = overrides.wasmPaths || this.wasmPaths;
    const injectedOrt = overrides.ort || this._injectedOrt;

    try {
      const { ort, session, executionProvider } = await createOnnxSession(modelUrl, {
        wasmPaths,
        ort: injectedOrt,
        preferWebGpu: overrides.preferWebGpu ?? this.preferWebGpu,
      });
      this.ort = ort;
      this.session = session;
      this.inputName = session.inputNames?.[0] || 'input';
      this.outputName = session.outputNames?.[0] || 'output';
      this.executionProvider = executionProvider;
      this.ready = true;
      this.initError = null;
    } catch (err) {
      this.ready = false;
      this.initError = err?.message || String(err);
    }

    return this.getStatus();
  }

  getStatus() {
    return {
      ready: this.ready,
      engine: 'minifasnet-v2-onnx',
      modelUrl: this.modelUrl,
      executionProvider: this.executionProvider,
      initError: this.initError,
    };
  }

  preprocess(videoEl, faceBbox) {
    const { srcW, srcH } = getSourceDims(videoEl);
    if (!srcW || !srcH) return null;

    const crop = computeMiniFasNetCrop(faceBbox, srcW, srcH, this.cropScale);
    const size = this.inputSize;

    if (!this._canvas) {
      this._canvas = document.createElement('canvas');
      this._canvas.width = size;
      this._canvas.height = size;
      this._ctx = this._canvas.getContext('2d', { willReadFrequently: true });
    } else if (this._canvas.width !== size || this._canvas.height !== size) {
      this._canvas.width = size;
      this._canvas.height = size;
    }

    this._ctx.drawImage(videoEl, crop.sx, crop.sy, crop.sw, crop.sh, 0, 0, size, size);
    const imgData = this._ctx.getImageData(0, 0, size, size).data;
    return preprocessMiniFasNetBgr80(imgData, size);
  }

  async detectFromTensor(chwFloat32) {
    if (!this.ready || !this.session || !this.ort || !chwFloat32) return null;
    if (this._busy) return null;

    this._busy = true;
    const t0 = nowMs();
    try {
      const tensor = new this.ort.Tensor('float32', chwFloat32, [
        1,
        3,
        this.inputSize,
        this.inputSize,
      ]);
      const outputs = await this.session.run({ [this.inputName]: tensor });
      const out = outputs[this.outputName] || Object.values(outputs)[0];
      return decodeMiniFasNetLogits(out.data, this.liveThreshold, nowMs() - t0);
    } finally {
      this._busy = false;
    }
  }

  async detect(videoEl, faceBbox) {
    if (!this.ready || !videoEl) {
      return {
        isReal: true,
        liveConfidence: 1,
        spoofProbability: 0,
        logits: [0, 1, 0],
        latencyMs: 0,
        engine: 'minifasnet-v2-fallback',
      };
    }
    const chw = this.preprocess(videoEl, faceBbox);
    if (!chw) {
      return {
        isReal: true,
        liveConfidence: 1,
        spoofProbability: 0,
        logits: [0, 1, 0],
        latencyMs: 0,
        engine: 'minifasnet-v2-fallback',
      };
    }
    const res = await this.detectFromTensor(chw);
    return (
      res || {
        isReal: true,
        liveConfidence: 1,
        spoofProbability: 0,
        logits: [0, 1, 0],
        latencyMs: 0,
        engine: 'minifasnet-v2-busy',
      }
    );
  }

  async checkLiveness(videoEl, faceBbox) {
    return this.detect(videoEl, faceBbox);
  }

  dispose() {
    if (this.session && typeof this.session.release === 'function') {
      try {
        this.session.release();
      } catch {
        // Ignore
      }
    }
    this.session = null;
    this.ready = false;
    this._busy = false;
  }
}

/* ============================================================================
 * 3. Megvii YOLOX-Nano ONNX Object Detector (`yolox_nano.onnx`, Apache-2.0)
 * ============================================================================ */

function mapProhibitedDetection(rawLabel, confidence, bbox, source = 'yolox-nano-onnx') {
  const key = String(rawLabel || '').trim().toLowerCase();
  const mapping = PROHIBITED_OBJECT_MAP[key];
  if (!mapping) return null;
  return {
    rawLabel: key,
    label: mapping.label,
    category: mapping.category,
    severity: mapping.severity,
    confidence: Number(clamp(confidence, 0, 1).toFixed(3)),
    bbox,
    source,
  };
}

function classAwareNms(boxes, iouThreshold = 0.45, maxDetections = 25) {
  boxes.sort((a, b) => b.confidence - a.confidence);
  const kept = [];
  for (const candidate of boxes) {
    let suppressed = false;
    for (const existing of kept) {
      if (
        existing.classId === candidate.classId &&
        computeBoxIoU(existing.bbox, candidate.bbox) > iouThreshold
      ) {
        suppressed = true;
        break;
      }
    }
    if (!suppressed) kept.push(candidate);
    if (kept.length >= maxDetections) break;
  }
  return kept;
}

/**
 * Pure standalone Megvii YOLOX anchor-free multi-stride `[8, 16, 32]` decoder.
 * Decodes `[1, 3549, 85]` (or `[3549, 85]`) outputs (`52×52 + 26×26 + 13×13 = 3549`):
 *   - `cx = (out[0] + gx) * stride`
 *   - `cy = (out[1] + gy) * stride`
 *   - `w  = exp(out[2]) * stride`
 *   - `h  = exp(out[3]) * stride`
 *   - `score = obj_conf * max_cls_conf`
 * Followed by class-aware NMS, `PROHIBITED_OBJECT_MAP` mapping, and `person` count tracking.
 */
export function decodeYoloxOutputs(outputData, dims, meta = {}, opts = {}) {
  if (!outputData || !dims || dims.length < 2) {
    return { detections: [], prohibited: [], personCount: 0 };
  }

  const numAnchors = dims.length === 3 ? dims[1] : dims[0];
  const numChannels = dims.length === 3 ? dims[2] : dims[1];
  const numClasses = numChannels - 5;
  if (numAnchors <= 0 || numClasses <= 0) {
    return { detections: [], prohibited: [], personCount: 0 };
  }

  const size = meta.size ?? opts.inputSize ?? 416;
  const srcW = meta.srcW ?? size;
  const srcH = meta.srcH ?? size;
  const scale = meta.scale ?? Math.min(size / srcW, size / srcH);
  const padX = meta.padX ?? 0;
  const padY = meta.padY ?? 0;

  const strides = opts.strides || [8, 16, 32];
  const scoreThreshold = opts.scoreThreshold ?? 0.32;
  const iouThreshold = opts.iouThreshold ?? 0.45;
  const maxDetections = opts.maxDetections ?? 25;
  const classNames = opts.classNames || BIOMETRIC_COCO_80_CLASSES;
  const source = opts.source || 'yolox-nano-onnx';

  const candidates = [];
  let anchorIdx = 0;

  for (let sIdx = 0; sIdx < strides.length; sIdx += 1) {
    const stride = strides[sIdx];
    const gridW = Math.floor(size / stride);
    const gridH = Math.floor(size / stride);

    for (let gy = 0; gy < gridH; gy += 1) {
      for (let gx = 0; gx < gridW; gx += 1) {
        if (anchorIdx >= numAnchors) break;

        const offset = anchorIdx * numChannels;
        anchorIdx += 1;

        const objConf = outputData[offset + 4];
        if (!Number.isFinite(objConf) || objConf < scoreThreshold) continue;

        let bestClsConf = 0;
        let bestClass = -1;
        for (let c = 0; c < numClasses; c += 1) {
          const clsConf = outputData[offset + 5 + c];
          if (clsConf > bestClsConf) {
            bestClsConf = clsConf;
            bestClass = c;
          }
        }

        const score = objConf * bestClsConf;
        if (score < scoreThreshold || bestClass < 0) continue;

        const cx = (outputData[offset + 0] + gx) * stride;
        const cy = (outputData[offset + 1] + gy) * stride;
        const bw = Math.exp(clamp(outputData[offset + 2], -10, 10)) * stride;
        const bh = Math.exp(clamp(outputData[offset + 3], -10, 10)) * stride;

        const x1 = clamp(((cx - bw * 0.5) - padX) / scale / srcW, 0, 1);
        const y1 = clamp(((cy - bh * 0.5) - padY) / scale / srcH, 0, 1);
        const x2 = clamp(((cx + bw * 0.5) - padX) / scale / srcW, 0, 1);
        const y2 = clamp(((cy + bh * 0.5) - padY) / scale / srcH, 0, 1);
        const width = Math.max(0, x2 - x1);
        const height = Math.max(0, y2 - y1);
        if (width < 0.008 || height < 0.008) continue;

        const rawLabel = classNames[bestClass] || `class_${bestClass}`;
        candidates.push({
          classId: bestClass,
          rawLabel,
          confidence: Number(clamp(score, 0, 1).toFixed(3)),
          bbox: {
            x: Number(x1.toFixed(4)),
            y: Number(y1.toFixed(4)),
            width: Number(width.toFixed(4)),
            height: Number(height.toFixed(4)),
          },
          source,
        });
      }
    }
  }

  const detections = classAwareNms(candidates, iouThreshold, maxDetections);
  const prohibited = [];
  let personCount = 0;

  for (const det of detections) {
    if (det.rawLabel === 'person') {
      personCount += 1;
    }
    const mapped = mapProhibitedDetection(det.rawLabel, det.confidence, det.bbox, source);
    if (mapped) {
      prohibited.push(mapped);
    }
  }

  return { detections, prohibited, personCount };
}

/**
 * Converts a 416×416 RGBA buffer to **BGR** float32 `[0..255]` unnormalized CHW `[1, 3, 416, 416]`.
 */
export function preprocessYoloxBgr(rgbaData, size = 416) {
  const area = size * size;
  const chw = new Float32Array(3 * area);
  for (let i = 0; i < area; i += 1) {
    const p = i * 4;
    chw[i] = rgbaData[p + 2]; // B
    chw[area + i] = rgbaData[p + 1]; // G
    chw[2 * area + i] = rgbaData[p]; // R
  }
  return chw;
}

export class YoloxNanoOnnxDetector {
  static decodeYoloxOutputs = decodeYoloxOutputs;

  constructor(options = {}) {
    this.modelUrl = options.modelUrl || '/models/yolox_nano.onnx';
    this.wasmPaths = options.wasmPaths || '/ort/';
    this.inputSize = options.inputSize || 416;
    this.scoreThreshold = options.scoreThreshold ?? 0.32;
    this.iouThreshold = options.iouThreshold ?? 0.45;
    this.strides = options.strides || [8, 16, 32];
    this.classNames = options.classNames || BIOMETRIC_COCO_80_CLASSES;
    this.preferWebGpu = options.preferWebGpu ?? true;
    this._injectedOrt = options.ort || null;

    this.ort = null;
    this.session = null;
    this.inputName = 'images';
    this.outputName = 'output';
    this.executionProvider = null;
    this.ready = false;
    this.initError = null;

    this._busy = false;
    this._canvas = null;
    this._ctx = null;
  }

  async init(overrides = {}) {
    if (this.ready) return this.getStatus();
    const modelUrl = overrides.modelUrl || this.modelUrl;
    const wasmPaths = overrides.wasmPaths || this.wasmPaths;
    const injectedOrt = overrides.ort || this._injectedOrt;

    try {
      const { ort, session, executionProvider } = await createOnnxSession(modelUrl, {
        wasmPaths,
        ort: injectedOrt,
        preferWebGpu: overrides.preferWebGpu ?? this.preferWebGpu,
      });
      this.ort = ort;
      this.session = session;
      this.inputName = session.inputNames?.[0] || 'images';
      this.outputName = session.outputNames?.[0] || 'output';
      this.executionProvider = executionProvider;
      this.ready = true;
      this.initError = null;
    } catch (err) {
      this.ready = false;
      this.initError = err?.message || String(err);
    }

    return this.getStatus();
  }

  getStatus() {
    return {
      ready: this.ready,
      engine: 'yolox-nano-onnx',
      modelUrl: this.modelUrl,
      inputSize: this.inputSize,
      executionProvider: this.executionProvider,
      initError: this.initError,
    };
  }

  /**
   * 416×416 aspect-preserving gray-114 letterbox resize with BGR float32 `[0..255]` CHW layout.
   */
  preprocess(videoOrCanvas) {
    const { srcW, srcH } = getSourceDims(videoOrCanvas);
    if (!srcW || !srcH) return null;

    const size = this.inputSize;
    if (!this._canvas) {
      this._canvas = document.createElement('canvas');
      this._canvas.width = size;
      this._canvas.height = size;
      this._ctx = this._canvas.getContext('2d', { willReadFrequently: true });
    } else if (this._canvas.width !== size || this._canvas.height !== size) {
      this._canvas.width = size;
      this._canvas.height = size;
    }

    const scale = Math.min(size / srcW, size / srcH);
    const newW = Math.round(srcW * scale);
    const newH = Math.round(srcH * scale);
    const padX = Math.floor((size - newW) / 2);
    const padY = Math.floor((size - newH) / 2);

    this._ctx.fillStyle = 'rgb(114,114,114)';
    this._ctx.fillRect(0, 0, size, size);
    this._ctx.drawImage(videoOrCanvas, 0, 0, srcW, srcH, padX, padY, newW, newH);

    const imgData = this._ctx.getImageData(0, 0, size, size).data;
    const tensorData = preprocessYoloxBgr(imgData, size);

    return {
      tensorData,
      meta: { srcW, srcH, scale, padX, padY, size },
    };
  }

  async detectFromTensor(tensorData, meta = {}) {
    if (!this.ready || !this.session || !this.ort || !tensorData) {
      return { detections: [], prohibited: [], personCount: 0, latencyMs: 0, engine: 'yolox-nano-onnx' };
    }
    if (this._busy) return null;

    this._busy = true;
    const t0 = nowMs();
    try {
      const tensor = new this.ort.Tensor('float32', tensorData, [
        1,
        3,
        this.inputSize,
        this.inputSize,
      ]);
      const outputs = await this.session.run({ [this.inputName]: tensor });
      const out = outputs[this.outputName] || Object.values(outputs)[0];
      const decoded = decodeYoloxOutputs(out.data, out.dims, meta, {
        scoreThreshold: this.scoreThreshold,
        iouThreshold: this.iouThreshold,
        strides: this.strides,
        inputSize: this.inputSize,
        classNames: this.classNames,
        source: 'yolox-nano-onnx',
      });
      return {
        ...decoded,
        latencyMs: Number((nowMs() - t0).toFixed(2)),
        engine: 'yolox-nano-onnx',
      };
    } finally {
      this._busy = false;
    }
  }

  async detect(videoOrCanvas) {
    if (!this.ready || !videoOrCanvas) {
      return { detections: [], prohibited: [], personCount: 0, latencyMs: 0, engine: 'yolox-nano-onnx' };
    }
    const prep = this.preprocess(videoOrCanvas);
    if (!prep) {
      return { detections: [], prohibited: [], personCount: 0, latencyMs: 0, engine: 'yolox-nano-onnx' };
    }
    const res = await this.detectFromTensor(prep.tensorData, prep.meta);
    return (
      res || {
        detections: [],
        prohibited: [],
        personCount: 0,
        latencyMs: 0,
        engine: 'yolox-nano-onnx',
      }
    );
  }

  dispose() {
    if (this.session && typeof this.session.release === 'function') {
      try {
        this.session.release();
      } catch {
        // Ignore
      }
    }
    this.session = null;
    this.ready = false;
    this._busy = false;
  }
}

/* ============================================================================
 * 4. Adaptive Illumination Assessment & CLAHE Normalizer (Yoder-Himes 2022)
 * ============================================================================ */

/**
 * Pure illumination metric computation on an RGBA pixel buffer.
 */
export function computeLightingMetrics(rgbaData, width, height) {
  const totalPixels = Math.max(1, width * height);
  let sum = 0;
  let sumSq = 0;

  for (let i = 0; i < totalPixels; i += 1) {
    const p = i * 4;
    const y = 0.299 * rgbaData[p] + 0.587 * rgbaData[p + 1] + 0.114 * rgbaData[p + 2];
    sum += y;
    sumSq += y * y;
  }

  const meanLuma = sum / totalPixels;
  const variance = Math.max(0, sumSq / totalPixels - meanLuma * meanLuma);
  const contrastStd = Math.sqrt(variance);

  // Optimal indoor face-detection luminance lies around [95, 195] with std >= 28
  let lumaScore = 1;
  if (meanLuma < 95) {
    lumaScore = clamp((meanLuma - 8) / (95 - 8), 0, 1);
  } else if (meanLuma > 215) {
    lumaScore = clamp(1 - (meanLuma - 215) / 60, 0.35, 1);
  }
  const contrastScore = clamp((contrastStd - 4) / 28, 0, 1);
  const lightingQuality = Number(clamp(lumaScore * 0.72 + contrastScore * 0.28, 0, 1).toFixed(3));
  const lightingDeficit = Number(clamp(1 - lightingQuality, 0, 1).toFixed(3));
  const lowLightWarning = meanLuma < 65 || (meanLuma < 82 && contrastStd < 22);

  return {
    meanLuma: Number(meanLuma.toFixed(1)),
    contrastStd: Number(contrastStd.toFixed(1)),
    lightingQuality,
    lightingDeficit,
    lowLightWarning,
  };
}

/**
 * Chrominance-preserving tile-based CLAHE + adaptive gamma luminance enhancement
 * on an RGBA Uint8ClampedArray in-place (or returning a new buffer if `inPlace: false`).
 */
export function applyClaheLuminance(
  rgbaData,
  width,
  height,
  {
    tilesX = 4,
    tilesY = 4,
    clipFactor = 2.4,
    gamma = 0.72,
    blendStrength = 0.85,
    inPlace = true,
  } = {}
) {
  const out = inPlace ? rgbaData : new Uint8ClampedArray(rgbaData);
  const totalPixels = width * height;
  if (totalPixels <= 0) return out;

  const luma = new Uint8Array(totalPixels);
  for (let i = 0; i < totalPixels; i += 1) {
    const p = i * 4;
    luma[i] = clamp(
      Math.round(0.299 * rgbaData[p] + 0.587 * rgbaData[p + 1] + 0.114 * rgbaData[p + 2]),
      0,
      255
    );
  }

  // Build per-tile clipped CDF look-up tables
  const tileW = width / tilesX;
  const tileH = height / tilesY;
  const cdfs = new Array(tilesX * tilesY);

  for (let ty = 0; ty < tilesY; ty += 1) {
    const y0 = Math.floor(ty * tileH);
    const y1 = ty === tilesY - 1 ? height : Math.floor((ty + 1) * tileH);
    for (let tx = 0; tx < tilesX; tx += 1) {
      const x0 = Math.floor(tx * tileW);
      const x1 = tx === tilesX - 1 ? width : Math.floor((tx + 1) * tileW);

      const hist = new Uint32Array(256);
      let count = 0;
      for (let y = y0; y < y1; y += 1) {
        const rowOff = y * width;
        for (let x = x0; x < x1; x += 1) {
          hist[luma[rowOff + x]] += 1;
          count += 1;
        }
      }

      const clipLimit = Math.max(1, Math.round((clipFactor * count) / 256));
      let excess = 0;
      for (let b = 0; b < 256; b += 1) {
        if (hist[b] > clipLimit) {
          excess += hist[b] - clipLimit;
          hist[b] = clipLimit;
        }
      }
      const redist = Math.floor(excess / 256);
      let rem = excess - redist * 256;
      for (let b = 0; b < 256; b += 1) {
        hist[b] += redist;
        if (rem > 0) {
          hist[b] += 1;
          rem -= 1;
        }
      }

      const lut = new Uint8Array(256);
      let cum = 0;
      const denom = Math.max(1, count);
      for (let b = 0; b < 256; b += 1) {
        cum += hist[b];
        lut[b] = clamp(Math.round((cum * 255) / denom), 0, 255);
      }
      cdfs[ty * tilesX + tx] = lut;
    }
  }

  // Precompute adaptive gamma LUT
  const gammaLut = new Float32Array(256);
  for (let v = 0; v < 256; v += 1) {
    gammaLut[v] = 255 * Math.pow(v / 255, gamma);
  }

  // Bilinearly interpolate neighboring tile CDFs and scale RGB preserving hue/chroma
  const strength = clamp(blendStrength, 0, 1);
  for (let y = 0; y < height; y += 1) {
    const gy = (y + 0.5) / tileH - 0.5;
    const ty0 = clamp(Math.floor(gy), 0, tilesY - 1);
    const ty1 = clamp(ty0 + 1, 0, tilesY - 1);
    const fy = clamp(gy - ty0, 0, 1);
    const rowOff = y * width;

    for (let x = 0; x < width; x += 1) {
      const gx = (x + 0.5) / tileW - 0.5;
      const tx0 = clamp(Math.floor(gx), 0, tilesX - 1);
      const tx1 = clamp(tx0 + 1, 0, tilesX - 1);
      const fx = clamp(gx - tx0, 0, 1);

      const idx = rowOff + x;
      const yOrig = luma[idx];

      const c00 = cdfs[ty0 * tilesX + tx0][yOrig];
      const c10 = cdfs[ty0 * tilesX + tx1][yOrig];
      const c01 = cdfs[ty1 * tilesX + tx0][yOrig];
      const c11 = cdfs[ty1 * tilesX + tx1][yOrig];

      const top = c00 + (c10 - c00) * fx;
      const bot = c01 + (c11 - c01) * fx;
      const yClahe = top + (bot - top) * fy;

      const yTarget = 0.55 * yClahe + 0.45 * gammaLut[yOrig];
      const yOut = yOrig + (yTarget - yOrig) * strength;

      const p = idx * 4;
      const r = rgbaData[p];
      const g = rgbaData[p + 1];
      const b = rgbaData[p + 2];

      if (yOrig > 3) {
        const gain = clamp(yOut / yOrig, 0.55, 3.6);
        out[p] = clamp(Math.round(r * gain), 0, 255);
        out[p + 1] = clamp(Math.round(g * gain), 0, 255);
        out[p + 2] = clamp(Math.round(b * gain), 0, 255);
      } else {
        const lift = Math.round(clamp(yOut - yOrig, 0, 48));
        out[p] = clamp(r + lift, 0, 255);
        out[p + 1] = clamp(g + lift, 0, 255);
        out[p + 2] = clamp(b + lift, 0, 255);
      }
      out[p + 3] = rgbaData[p + 3];
    }
  }

  return out;
}

export class ClaheLightingNormalizer {
  constructor(options = {}) {
    this.lowLightTriggerLuma = options.lowLightTriggerLuma ?? 85;
    this.maxEnhanceWidth = options.maxEnhanceWidth ?? 384;
    this.sampleWidth = options.sampleWidth ?? 128;
    this.sampleHeight = options.sampleHeight ?? 96;
    this.tilesX = options.tilesX ?? 4;
    this.tilesY = options.tilesY ?? 4;
    this.clipFactor = options.clipFactor ?? 2.4;

    this._sampleCanvas = null;
    this._sampleCtx = null;
    this._enhanceCanvas = null;
    this._enhanceCtx = null;
  }

  _computeEnhancementPlan(metrics) {
    const needsEnhancement =
      metrics.meanLuma < this.lowLightTriggerLuma ||
      (metrics.meanLuma < 105 && metrics.contrastStd < 20);
    if (!needsEnhancement) {
      return { needsEnhancement: false, gamma: 1.0, blendStrength: 0 };
    }
    const gamma = Number(
      clamp(0.55 + (metrics.meanLuma / this.lowLightTriggerLuma) * 0.32, 0.52, 0.88).toFixed(2)
    );
    const blendStrength = clamp(0.45 + metrics.lightingDeficit * 0.55, 0.45, 0.95);
    return { needsEnhancement: true, gamma, blendStrength };
  }

  /**
   * Pure RGBA-buffer illumination assessment & conditional CLAHE/gamma boost
   * (works identically in browser workers and headless Node.js environments).
   * Well-lit frames pass through untouched (`applied: false`); dim frames are boosted.
   */
  assessAndNormalizeRgba(rgbaData, width, height, { inPlace = false } = {}) {
    if (!rgbaData || !width || !height) {
      return {
        meanLuma: 128,
        contrastStd: 40,
        lightingQuality: 1,
        lightingDeficit: 0,
        lowLightWarning: false,
        applied: false,
        gammaApplied: 1.0,
        outputRgba: rgbaData || null,
        outputMetrics: null,
      };
    }

    const metrics = computeLightingMetrics(rgbaData, width, height);
    const plan = this._computeEnhancementPlan(metrics);

    if (!plan.needsEnhancement) {
      return {
        ...metrics,
        applied: false,
        gammaApplied: 1.0,
        outputRgba: rgbaData,
        outputMetrics: metrics,
      };
    }

    const outputRgba = applyClaheLuminance(rgbaData, width, height, {
      tilesX: this.tilesX,
      tilesY: this.tilesY,
      clipFactor: this.clipFactor,
      gamma: plan.gamma,
      blendStrength: plan.blendStrength,
      inPlace,
    });
    const outputMetrics = computeLightingMetrics(outputRgba, width, height);

    return {
      ...metrics,
      applied: true,
      gammaApplied: plan.gamma,
      outputRgba,
      outputMetrics,
    };
  }

  /**
   * Assesses illumination quality and returns a CLAHE/gamma-enhanced canvas ONLY
   * when the frame is dim/low-contrast, leaving well-lit frames completely untouched.
   */
  assessAndNormalize(videoEl) {
    const { srcW, srcH } = getSourceDims(videoEl);
    if (!srcW || !srcH || typeof document === 'undefined') {
      return {
        meanLuma: 128,
        contrastStd: 40,
        lightingQuality: 1,
        lightingDeficit: 0,
        lowLightWarning: false,
        enhancedCanvas: null,
        applied: false,
        gammaApplied: 1.0,
      };
    }

    // 1. Fast illumination assessment on 128×96 downsampled buffer (< 0.5 ms)
    if (!this._sampleCanvas) {
      this._sampleCanvas = document.createElement('canvas');
      this._sampleCanvas.width = this.sampleWidth;
      this._sampleCanvas.height = this.sampleHeight;
      this._sampleCtx = this._sampleCanvas.getContext('2d', { willReadFrequently: true });
    }
    this._sampleCtx.drawImage(videoEl, 0, 0, this.sampleWidth, this.sampleHeight);
    const sampleImg = this._sampleCtx.getImageData(0, 0, this.sampleWidth, this.sampleHeight).data;
    const metrics = computeLightingMetrics(sampleImg, this.sampleWidth, this.sampleHeight);

    // 2. Skip enhancement on well-lit frames to preserve fidelity & CPU budget
    const plan = this._computeEnhancementPlan(metrics);

    if (!plan.needsEnhancement) {
      return {
        ...metrics,
        enhancedCanvas: null,
        applied: false,
        gammaApplied: 1.0,
      };
    }

    // 3. Apply chrominance-preserving CLAHE + adaptive gamma onto reusable enhanced canvas
    const scale = Math.min(1, this.maxEnhanceWidth / srcW);
    const outW = Math.max(64, Math.round(srcW * scale));
    const outH = Math.max(48, Math.round(srcH * scale));

    if (!this._enhanceCanvas) {
      this._enhanceCanvas = document.createElement('canvas');
      this._enhanceCanvas.width = outW;
      this._enhanceCanvas.height = outH;
      this._enhanceCtx = this._enhanceCanvas.getContext('2d', { willReadFrequently: true });
    } else if (this._enhanceCanvas.width !== outW || this._enhanceCanvas.height !== outH) {
      this._enhanceCanvas.width = outW;
      this._enhanceCanvas.height = outH;
    }

    this._enhanceCtx.drawImage(videoEl, 0, 0, outW, outH);
    const frameImg = this._enhanceCtx.getImageData(0, 0, outW, outH);

    applyClaheLuminance(frameImg.data, outW, outH, {
      tilesX: this.tilesX,
      tilesY: this.tilesY,
      clipFactor: this.clipFactor,
      gamma: plan.gamma,
      blendStrength: plan.blendStrength,
      inPlace: true,
    });
    this._enhanceCtx.putImageData(frameImg, 0, 0);

    return {
      ...metrics,
      enhancedCanvas: this._enhanceCanvas,
      applied: true,
      gammaApplied: plan.gamma,
    };
  }
}

/* ============================================================================
 * 5. Room-Baseline Static Object Calibration & AutoOEP Hand-Object Interaction
 * ============================================================================ */

function normalizeObjectCategory(obj) {
  if (obj?.category) return String(obj.category).toLowerCase();
  const key = String(obj?.rawLabel || obj?.label || '').trim().toLowerCase();
  return PROHIBITED_OBJECT_MAP[key]?.category || key || 'unknown';
}

function computeHandBoundingBox(landmarks) {
  if (!Array.isArray(landmarks) || landmarks.length === 0) return null;
  let minX = 1;
  let minY = 1;
  let maxX = 0;
  let maxY = 0;
  for (let i = 0; i < landmarks.length; i += 1) {
    const pt = landmarks[i];
    if (!pt) continue;
    if (pt.x < minX) minX = pt.x;
    if (pt.y < minY) minY = pt.y;
    if (pt.x > maxX) maxX = pt.x;
    if (pt.y > maxY) maxY = pt.y;
  }
  const width = Math.max(0.02, clamp(maxX - minX, 0, 1));
  const height = Math.max(0.02, clamp(maxY - minY, 0, 1));
  return {
    x: clamp(minX, 0, 1),
    y: clamp(minY, 0, 1),
    width,
    height,
  };
}

function pointToBoxDistance(pt, box) {
  if (!pt || !box) return 1;
  const cx = clamp(pt.x, box.x, box.x + box.width);
  const cy = clamp(pt.y, box.y, box.y + box.height);
  return Math.hypot(pt.x - cx, pt.y - cy);
}

/**
 * Computes AutoOEP Hand-Object Interaction (HOI) score in `[0..1]` between a
 * 21-landmark hand and a normalized object bounding box using box IoU +
 * normalized wrist/thumb/index fingertip proximity.
 */
export function computeHandObjectInteractionScore(handLandmarks, objBbox) {
  if (!Array.isArray(handLandmarks) || handLandmarks.length < 9 || !objBbox) return 0;

  const handBox = computeHandBoundingBox(handLandmarks);
  const boxIoU = computeBoxIoU(handBox, objBbox);

  // Key landmarks: wrist (0), thumb tip (4), index tip (8), middle tip (12 if present)
  const wrist = handLandmarks[0];
  const thumbTip = handLandmarks[4];
  const indexTip = handLandmarks[8];
  const middleTip = handLandmarks[12] || indexTip;

  const dThumb = pointToBoxDistance(thumbTip, objBbox);
  const dIndex = pointToBoxDistance(indexTip, objBbox);
  const dMiddle = pointToBoxDistance(middleTip, objBbox);
  const dWrist = pointToBoxDistance(wrist, objBbox);

  const minTipDist = Math.min(dThumb, dIndex, dMiddle);
  const objDiag = Math.hypot(objBbox.width || 0.05, objBbox.height || 0.05);
  const reachRadius = clamp(Math.max(0.18, objDiag * 0.65), 0.18, 0.35);

  const tipProximity = clamp(1 - minTipDist / reachRadius, 0, 1);
  const wristProximity = clamp(1 - dWrist / (reachRadius * 1.25), 0, 1);

  const combined = Math.max(
    boxIoU * 1.35,
    boxIoU * 0.4 + tipProximity * 0.5 + wristProximity * 0.15
  );
  return Number(clamp(combined, 0, 1).toFixed(3));
}

export class StaticBackgroundAndHoiFilter {
  constructor(options = {}) {
    this.staticIoUThreshold = options.staticIoUThreshold ?? 0.65;
    this.hoiEscalationThreshold = options.hoiEscalationThreshold ?? 0.3;
    this.staticBackgroundObjects = [];
  }

  resetCalibration() {
    this.staticBackgroundObjects = [];
  }

  getCalibratedObjects() {
    return this.staticBackgroundObjects.map((o) => ({ ...o, bbox: { ...o.bbox } }));
  }

  /**
   * Records stationary background object bounding boxes & labels during Step 4
   * room scan so fixed shelves/books/monitors behind the candidate do not cause
   * persistent false positives unless actively touched/reached for.
   */
  calibrateFromDetections(objects = [], { merge = false } = {}) {
    if (!merge) {
      this.staticBackgroundObjects = [];
    }

    for (const obj of objects || []) {
      if (!obj?.bbox) continue;
      const category = normalizeObjectCategory(obj);
      const rawLabel = String(obj.rawLabel || obj.label || category).trim().toLowerCase();
      const bbox = {
        x: clamp(obj.bbox.x, 0, 1),
        y: clamp(obj.bbox.y, 0, 1),
        width: clamp(obj.bbox.width, 0, 1),
        height: clamp(obj.bbox.height, 0, 1),
      };
      if (bbox.width <= 0 || bbox.height <= 0) continue;

      const existing = this.staticBackgroundObjects.find(
        (bg) => bg.category === category && computeBoxIoU(bg.bbox, bbox) > 0.55
      );
      if (existing) {
        // Smoothly refine stationary bounding box across multi-frame room scan
        existing.bbox = {
          x: Number(((existing.bbox.x + bbox.x) * 0.5).toFixed(4)),
          y: Number(((existing.bbox.y + bbox.y) * 0.5).toFixed(4)),
          width: Number(((existing.bbox.width + bbox.width) * 0.5).toFixed(4)),
          height: Number(((existing.bbox.height + bbox.height) * 0.5).toFixed(4)),
        };
        existing.confidence = Math.max(existing.confidence, Number(obj.confidence ?? 0.5));
      } else {
        this.staticBackgroundObjects.push({
          rawLabel,
          label: obj.label || rawLabel,
          category,
          confidence: Number(obj.confidence ?? 0.5),
          bbox,
          calibratedAt: new Date().toISOString(),
        });
      }
    }

    return this.getCalibratedObjects();
  }

  /**
   * Filters static unmoved background objects (`IoU > 0.65`, same category) when
   * `hoiScore < 0.30` (marking `suppressedStaticBackground: true`), while immediately
   * escalating any object whose `hoiScore >= 0.30`.
   */
  filterAndScoreHoi(objects = [], hands = null) {
    const handList = Array.isArray(hands)
      ? hands
      : Array.isArray(hands?.landmarks)
      ? hands.landmarks
      : [];

    const activeObjects = [];
    const suppressedObjects = [];
    const allScoredObjects = [];
    let maxHoiScore = 0;

    for (const obj of objects || []) {
      if (!obj?.bbox) continue;
      const category = normalizeObjectCategory(obj);

      let matchedStatic = false;
      let maxStaticIoU = 0;
      for (const bg of this.staticBackgroundObjects) {
        if (bg.category === category) {
          const iou = computeBoxIoU(bg.bbox, obj.bbox);
          if (iou > maxStaticIoU) maxStaticIoU = iou;
          if (iou > this.staticIoUThreshold) {
            matchedStatic = true;
          }
        }
      }

      let bestHoi = 0;
      for (const handLm of handList) {
        const s = computeHandObjectInteractionScore(handLm, obj.bbox);
        if (s > bestHoi) bestHoi = s;
      }

      const hoiScore = Number(bestHoi.toFixed(3));
      const suppressedStaticBackground = Boolean(
        matchedStatic && hoiScore < this.hoiEscalationThreshold
      );
      const hoiEscalated = Boolean(hoiScore >= this.hoiEscalationThreshold);

      const enriched = {
        ...obj,
        category,
        hoiScore,
        isStaticBackground: matchedStatic,
        staticBackgroundIoU: Number(maxStaticIoU.toFixed(3)),
        suppressedStaticBackground,
        hoiEscalated,
      };

      allScoredObjects.push(enriched);

      if (suppressedStaticBackground) {
        suppressedObjects.push(enriched);
      } else {
        activeObjects.push(enriched);
        if (hoiScore > maxHoiScore) maxHoiScore = hoiScore;
      }
    }

    return {
      activeObjects,
      suppressedObjects,
      allScoredObjects,
      maxHoiScore: Number(maxHoiScore.toFixed(3)),
      suppressedStaticCount: suppressedObjects.length,
    };
  }
}
