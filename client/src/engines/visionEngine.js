/**
 * VeritasProctor — Tier 1 Edge Computer Vision, Biometrics & Anti-Spoofing Engine
 * ===============================================================================
 * Privacy-first, 100% in-browser multimodal vision pipeline combining:
 *   1. Locally bundled Apache-2.0 MediaPipe Tasks Vision (`@mediapipe/tasks-vision`,
 *      with automatic Google Storage CDN fallback if local model fetch fails):
 *      - FaceLandmarker (`/models/face_landmarker.task` — 478 landmarks, head pose
 *        yaw/pitch/roll, gaze blendshapes, jaw/lip motion, geometric face descriptor)
 *      - HandLandmarker (`/models/hand_landmarker.task` — 21 landmarks × 2 hands,
 *        ear/face proximity, off-desk tracking, and AutoOEP HOI coupling)
 *      - ObjectDetector (`/models/efficientdet_lite0.tflite` — fallback detector)
 *   2. Locally bundled Apache-2.0 ONNX Runtime Web Vision & Biometrics (`biometricEngine.js`):
 *      - YoloxNanoOnnxDetector (`/models/yolox_nano.onnx`, 416×416 anchor-free multi-stride)
 *      - FaceXBiometricVerifier (`/models/facex_nano.onnx`, 112×112 256-D face verification)
 *      - MiniFasNetSpoofDetector (`/models/minifasnet_v2.onnx`, 80×80 2.7× passive anti-spoof)
 *      - ClaheLightingNormalizer (Yoder-Himes 2022 low-light fairness illumination mitigation)
 *      - StaticBackgroundAndHoiFilter (Room-Baseline static mask + AutoOEP 2025 HOI scoring)
 *   3. Pluggable Institutional ONNX Runtime Web YOLOv8 / YOLO11 Detector (`YoloOnnxDetector`)
 *   4. Staggered Multi-Rate Scheduling:
 *      - Face + CLAHE assessment: every frame (1×)
 *      - Hands: every 2nd frame (0.5×)
 *      - YOLOX-Nano / Object Detection: every 3rd frame (0.33×)
 *      - FaceX-Nano + MiniFASNetV2: every 5 seconds (0.2 Hz)
 */

import { PROHIBITED_OBJECT_MAP } from '../../../shared/constants.js';
import {
  FaceXBiometricVerifier,
  MiniFasNetSpoofDetector,
  YoloxNanoOnnxDetector,
  ClaheLightingNormalizer,
  StaticBackgroundAndHoiFilter,
  decodeYoloxOutputs,
} from './biometricEngine.js';

export {
  FaceXBiometricVerifier,
  MiniFasNetSpoofDetector,
  YoloxNanoOnnxDetector,
  ClaheLightingNormalizer,
  StaticBackgroundAndHoiFilter,
  decodeYoloxOutputs,
};

const MEDIAPIPE_WASM_LOCAL = '/mediapipe';
const MEDIAPIPE_WASM_CDN = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35/wasm';

const DEFAULT_MODEL_URLS = {
  faceLandmarker: '/models/face_landmarker.task',
  handLandmarker: '/models/hand_landmarker.task',
  objectDetector: '/models/efficientdet_lite0.tflite',
};

const CDN_FALLBACK_MODEL_URLS = {
  faceLandmarker:
    'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',
  handLandmarker:
    'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
  objectDetector:
    'https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/float16/1/efficientdet_lite0.tflite',
};

export const COCO_80_CLASSES = [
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

export const SENTINEL_PROCTORING_CLASSES = [
  'person',
  'cell phone',
  'book',
  'notebook',
  'laptop',
  'tablet',
  'tv',
  'keyboard',
  'remote',
  'headphones',
];

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function nowMs() {
  return typeof performance !== 'undefined' && typeof performance.now === 'function'
    ? performance.now()
    : Date.now();
}

/**
 * Detects software WebGL rasterizers (SwiftShader, llvmpipe, Microsoft Basic Render Driver, etc.).
 * MediaPipe's `delegate: 'GPU'` succeeds on SwiftShader but compiles software shaders on the main
 * thread causing multi-second UI freezes; using `delegate: 'CPU'` (XNNPACK SIMD) is 10–50x faster.
 */
function isSoftwareWebGlRenderer() {
  if (typeof document === 'undefined') return true;
  try {
    const canvas = document.createElement('canvas');
    const gl = canvas.getContext('webgl2') || canvas.getContext('webgl');
    if (!gl) return true;
    const dbg = gl.getExtension('WEBGL_debug_renderer_info');
    const renderer = dbg ? String(gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) || '') : '';
    return /swiftshader|subzero|llvmpipe|softpipe|software|basic render driver|vmware|virtualbox/i.test(
      renderer
    );
  } catch {
    return true;
  }
}

function dist2D(a, b) {
  if (!a || !b) return 0;
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  return Math.hypot(dx, dy);
}

function computeIoU(a, b) {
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

function mapProhibitedObject(rawLabel, confidence, bbox, source = 'mediapipe') {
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

/**
 * Pluggable ONNX Runtime Web YOLOv8 / YOLO11 Object Detector.
 * Supports standard COCO-80 (`[1, 84, 8400]` or `[1, 8400, 84]`) as well as
 * custom institutional proctoring ONNX models loaded via URL or local File/ArrayBuffer.
 */
export class YoloOnnxDetector {
  constructor(options = {}) {
    this.inputSize = options.inputSize || 640;
    this.scoreThreshold = options.scoreThreshold ?? 0.35;
    this.iouThreshold = options.iouThreshold ?? 0.45;
    this.wasmPaths = options.wasmPaths || '/ort/';
    this.classNames = options.classNames || COCO_80_CLASSES;

    this.ort = null;
    this.session = null;
    this.inputName = null;
    this.outputName = null;
    this.ready = false;
    this.modelLabel = null;

    this._canvas = null;
    this._ctx = null;
  }

  async loadModel(modelSource, { classNames = null, inputSize = null, label = null } = {}) {
    if (classNames) this.classNames = classNames;
    if (inputSize) this.inputSize = inputSize;

    const ort = await import('onnxruntime-web');
    if (ort?.env?.wasm) {
      ort.env.wasm.wasmPaths = this.wasmPaths;
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.proxy = false;
    }

    let sourceInput = modelSource;
    if (typeof File !== 'undefined' && modelSource instanceof File) {
      sourceInput = new Uint8Array(await modelSource.arrayBuffer());
      this.modelLabel = label || modelSource.name;
    } else if (modelSource instanceof ArrayBuffer) {
      sourceInput = new Uint8Array(modelSource);
      this.modelLabel = label || 'custom-yolo.onnx';
    } else {
      this.modelLabel = label || String(modelSource);
    }

    this.session = await ort.InferenceSession.create(sourceInput, {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    });
    this.ort = ort;
    this.inputName = this.session.inputNames[0];
    this.outputName = this.session.outputNames[0];
    this.ready = true;

    return {
      ready: true,
      modelLabel: this.modelLabel,
      inputName: this.inputName,
      outputName: this.outputName,
      inputSize: this.inputSize,
    };
  }

  /**
   * 640×640 aspect-preserving letterbox resize with gray (114, 114, 114) padding
   * and RGB CHW Float32 [0, 1] tensor layout.
   */
  preprocess(videoOrCanvas) {
    const srcW = videoOrCanvas.videoWidth || videoOrCanvas.width || 640;
    const srcH = videoOrCanvas.videoHeight || videoOrCanvas.height || 480;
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
    const area = size * size;
    const chw = new Float32Array(3 * area);
    const inv255 = 1 / 255;

    for (let i = 0; i < area; i += 1) {
      const p = i * 4;
      chw[i] = imgData[p] * inv255;
      chw[area + i] = imgData[p + 1] * inv255;
      chw[2 * area + i] = imgData[p + 2] * inv255;
    }

    return {
      tensorData: chw,
      meta: { srcW, srcH, scale, padX, padY, size },
    };
  }

  /**
   * Decodes YOLOv8/YOLO11 `[1, 4+C, N]` or `[1, N, 4+C]` output tensor and runs class-aware NMS.
   */
  postprocess(outputData, dims, meta) {
    if (!dims || dims.length < 3) return [];

    const d1 = dims[1];
    const d2 = dims[2];
    const expectedChannels = 4 + this.classNames.length;
    const transposed =
      d1 === expectedChannels ? true : d2 === expectedChannels ? false : d1 < d2;
    const numChannels = transposed ? d1 : d2;
    const numAnchors = transposed ? d2 : d1;
    const numClasses = numChannels - 4;
    if (numClasses <= 0) return [];

    const candidates = [];
    const { srcW, srcH, scale, padX, padY } = meta;

    for (let a = 0; a < numAnchors; a += 1) {
      let bestScore = 0;
      let bestClass = -1;

      for (let c = 0; c < numClasses; c += 1) {
        const score = transposed
          ? outputData[(4 + c) * numAnchors + a]
          : outputData[a * numChannels + (4 + c)];
        if (score > bestScore) {
          bestScore = score;
          bestClass = c;
        }
      }

      if (bestScore < this.scoreThreshold || bestClass < 0) continue;

      const cx = transposed ? outputData[0 * numAnchors + a] : outputData[a * numChannels + 0];
      const cy = transposed ? outputData[1 * numAnchors + a] : outputData[a * numChannels + 1];
      const bw = transposed ? outputData[2 * numAnchors + a] : outputData[a * numChannels + 2];
      const bh = transposed ? outputData[3 * numAnchors + a] : outputData[a * numChannels + 3];

      const x1 = clamp(((cx - bw / 2) - padX) / scale / srcW, 0, 1);
      const y1 = clamp(((cy - bh / 2) - padY) / scale / srcH, 0, 1);
      const x2 = clamp(((cx + bw / 2) - padX) / scale / srcW, 0, 1);
      const y2 = clamp(((cy + bh / 2) - padY) / scale / srcH, 0, 1);
      const width = Math.max(0, x2 - x1);
      const height = Math.max(0, y2 - y1);
      if (width < 0.01 || height < 0.01) continue;

      const rawLabel =
        this.classNames[bestClass] ||
        SENTINEL_PROCTORING_CLASSES[bestClass] ||
        `class_${bestClass}`;

      candidates.push({
        classId: bestClass,
        rawLabel,
        confidence: bestScore,
        bbox: { x: x1, y: y1, width, height },
      });
    }

    return this._nms(candidates);
  }

  _nms(boxes) {
    boxes.sort((a, b) => b.confidence - a.confidence);
    const kept = [];
    for (const candidate of boxes) {
      let suppressed = false;
      for (const existing of kept) {
        if (
          existing.classId === candidate.classId &&
          computeIoU(existing.bbox, candidate.bbox) > this.iouThreshold
        ) {
          suppressed = true;
          break;
        }
      }
      if (!suppressed) kept.push(candidate);
      if (kept.length >= 20) break;
    }
    return kept;
  }

  async detect(videoOrCanvas) {
    if (!this.ready || !this.session || !this.ort) return [];
    const { tensorData, meta } = this.preprocess(videoOrCanvas);
    const tensor = new this.ort.Tensor('float32', tensorData, [
      1,
      3,
      this.inputSize,
      this.inputSize,
    ]);
    const outputs = await this.session.run({ [this.inputName]: tensor });
    const out = outputs[this.outputName] || Object.values(outputs)[0];
    return this.postprocess(out.data, out.dims, meta);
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
  }
}

/**
 * Extracts Euler head pose { yaw, pitch, roll } (degrees) from MediaPipe's
 * 4×4 facial transformation matrix (with landmark geometry fallback).
 */
function extractHeadPose(matrixObj, landmarks) {
  if (matrixObj?.data && matrixObj.data.length === 16) {
    const m = matrixObj.data;
    // MediaPipe outputs a column-major 4x4 matrix where translation is at m[12..14]
    // R = [[m0, m4, m8], [m1, m5, m9], [m2, m6, m10]]
    const r00 = m[0];
    const r10 = m[1];
    const r20 = m[2];
    const r21 = m[6];
    const r22 = m[10];

    const sy = Math.hypot(r00, r10);
    let pitchRad;
    let yawRad;
    let rollRad;
    if (sy > 1e-5) {
      pitchRad = Math.atan2(r21, r22);
      yawRad = Math.atan2(-r20, sy);
      rollRad = Math.atan2(r10, r00);
    } else {
      pitchRad = Math.atan2(-m[9], m[5]);
      yawRad = Math.atan2(-r20, sy);
      rollRad = 0;
    }

    const toDeg = 180 / Math.PI;
    return {
      yaw: Number(clamp(yawRad * toDeg, -90, 90).toFixed(1)),
      pitch: Number(clamp(pitchRad * toDeg, -90, 90).toFixed(1)),
      roll: Number(clamp(rollRad * toDeg, -90, 90).toFixed(1)),
    };
  }

  // Fallback: compute head orientation from 2D/3D face mesh landmarks
  if (landmarks && landmarks.length > 454) {
    const nose = landmarks[1];
    const leftEye = landmarks[33];
    const rightEye = landmarks[263];
    const leftCheek = landmarks[234];
    const rightCheek = landmarks[454];
    const forehead = landmarks[10];
    const chin = landmarks[152];

    const cheekMidX = (leftCheek.x + rightCheek.x) / 2;
    const faceWidth = Math.max(0.05, Math.abs(rightCheek.x - leftCheek.x));
    const yaw = clamp(((nose.x - cheekMidX) / (faceWidth * 0.5)) * 55, -75, 75);

    const faceMidY = (forehead.y + chin.y) / 2;
    const faceHeight = Math.max(0.05, Math.abs(chin.y - forehead.y));
    const pitch = clamp(((faceMidY - nose.y) / (faceHeight * 0.5)) * 50, -60, 60);

    const roll = clamp(
      (Math.atan2(rightEye.y - leftEye.y, rightEye.x - leftEye.x) * 180) / Math.PI,
      -60,
      60
    );

    return {
      yaw: Number(yaw.toFixed(1)),
      pitch: Number(pitch.toFixed(1)),
      roll: Number(roll.toFixed(1)),
    };
  }

  return { yaw: 0, pitch: 0, roll: 0 };
}

/**
 * Computes a scale- and translation-invariant 12-feature geometric facial signature
 * from MediaPipe 478 landmarks for local ID-match drift monitoring.
 */
export function computeFaceDescriptor(landmarks) {
  if (!landmarks || landmarks.length < 460) return null;

  const leftEyeOuter = landmarks[33];
  const leftEyeInner = landmarks[133];
  const rightEyeInner = landmarks[362];
  const rightEyeOuter = landmarks[263];
  const noseTip = landmarks[1];
  const noseBridge = landmarks[168];
  const noseLeft = landmarks[129];
  const noseRight = landmarks[358];
  const mouthLeft = landmarks[61];
  const mouthRight = landmarks[291];
  const upperLip = landmarks[13];
  const chin = landmarks[152];
  const forehead = landmarks[10];
  const leftCheek = landmarks[234];
  const rightCheek = landmarks[454];

  const interOcular = Math.max(0.02, dist2D(leftEyeOuter, rightEyeOuter));
  const faceHeight = Math.max(0.02, dist2D(forehead, chin));

  const raw = [
    dist2D(leftEyeInner, rightEyeInner) / interOcular,
    dist2D(leftEyeOuter, leftEyeInner) / interOcular,
    dist2D(rightEyeInner, rightEyeOuter) / interOcular,
    dist2D(noseBridge, noseTip) / interOcular,
    dist2D(noseLeft, noseRight) / interOcular,
    dist2D(mouthLeft, mouthRight) / interOcular,
    dist2D(noseTip, upperLip) / interOcular,
    dist2D(upperLip, chin) / interOcular,
    dist2D(leftCheek, rightCheek) / interOcular,
    faceHeight / interOcular,
    dist2D(leftEyeOuter, mouthLeft) / faceHeight,
    dist2D(rightEyeOuter, mouthRight) / faceHeight,
  ];

  // L2-normalize so cosine similarity & Euclidean drift are well-bounded
  const norm = Math.hypot(...raw) || 1;
  return raw.map((v) => v / norm);
}

function computeDescriptorDrift(baseline, current) {
  if (!baseline || !current || baseline.length !== current.length) return 0;
  let sq = 0;
  for (let i = 0; i < baseline.length; i += 1) {
    const d = baseline[i] - current[i];
    sq += d * d;
  }
  const l2 = Math.sqrt(sq);
  // Typical same-person pose jitter gives L2 ~ 0.01–0.055; distinct individual > 0.12
  return Number(clamp((l2 - 0.045) / 0.14, 0, 1).toFixed(3));
}

function computeFaceBoundingBox(landmarks) {
  let minX = 1;
  let minY = 1;
  let maxX = 0;
  let maxY = 0;
  for (let i = 0; i < landmarks.length; i += 4) {
    const pt = landmarks[i];
    if (pt.x < minX) minX = pt.x;
    if (pt.y < minY) minY = pt.y;
    if (pt.x > maxX) maxX = pt.x;
    if (pt.y > maxY) maxY = pt.y;
  }
  return {
    x: clamp(minX, 0, 1),
    y: clamp(minY, 0, 1),
    width: clamp(maxX - minX, 0, 1),
    height: clamp(maxY - minY, 0, 1),
  };
}

const PERFORMANCE_TIER_CONFIGS = [
  {
    tier: 'FULL_FIDELITY',
    handStride: 2,
    objectStride: 3,
    biometricIntervalMs: 5000,
    targetFps: 10,
  },
  {
    tier: 'BALANCED',
    handStride: 3,
    objectStride: 5,
    biometricIntervalMs: 8000,
    targetFps: 6,
  },
  {
    tier: 'LOW_POWER_EDGE',
    handStride: 5,
    objectStride: 8,
    biometricIntervalMs: 12000,
    targetFps: 4,
  },
  {
    tier: 'SURVIVAL_FALLBACK',
    handStride: 8,
    objectStride: 12,
    biometricIntervalMs: 20000,
    targetFps: 2,
  },
];

function computeSortedPercentile(sorted, q) {
  const n = sorted.length;
  if (n === 0) return 0;
  if (n === 1) return sorted[0];
  if (q === 0.5) {
    const mid = n >> 1;
    return n % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) * 0.5;
  }
  const idx = Math.min(n - 1, Math.max(0, Math.ceil(q * n) - 1));
  return sorted[idx];
}

/**
 * Adaptive Performance & Thermal Governor (v3.0).
 * Tracks a rolling 20-sample frame latency window, computes p50/p90 latency,
 * and transitions smoothly with deadband + dwell hysteresis across 4 tiers so
 * low-power Chromebooks and thermally throttled laptops stay responsive without
 * oscillation near tier boundaries.
 */
export class PerformanceGovernor {
  constructor(options = {}) {
    this.windowSize = Math.max(5, Number(options.windowSize) || 20);
    this.minSamplesForTransition = Math.max(1, Number(options.minSamplesForTransition) || 3);
    this.downgradeDwell = Math.max(1, Number(options.downgradeDwell) || 2);
    this.upgradeDwell = Math.max(1, Number(options.upgradeDwell) || 3);
    // Asymmetric deadband recovery margins prevent flapping at 55 / 110 / 190ms boundaries
    this.upgradeMarginsMs = options.upgradeMarginsMs || [47, 100, 175];

    this.reset();
  }

  reset() {
    this._samples = [];
    this._tierIndex = 0;
    this._p50Ms = 0;
    this._p90Ms = 0;
    this._downgradeStreak = 0;
    this._upgradeStreak = 0;
    return this.getProfile();
  }

  _rawTierIndexForP90(p90) {
    if (p90 > 190) return 3; // SURVIVAL_FALLBACK
    if (p90 > 110) return 2; // LOW_POWER_EDGE
    if (p90 >= 55) return 1; // BALANCED
    return 0; // FULL_FIDELITY
  }

  _recoveryTierIndexForP90(p90) {
    const [m0, m1, m2] = this.upgradeMarginsMs;
    if (p90 < m0) return 0; // FULL_FIDELITY
    if (p90 <= m1) return 1; // BALANCED
    if (p90 <= m2) return 2; // LOW_POWER_EDGE
    return 3; // SURVIVAL_FALLBACK
  }

  recordFrameMs(ms) {
    const val = Number(ms);
    if (!Number.isFinite(val) || val < 0) {
      return this.getProfile();
    }

    this._samples.push(val);
    if (this._samples.length > this.windowSize) {
      this._samples.shift();
    }

    const sorted = [...this._samples].sort((a, b) => a - b);
    this._p50Ms = Number(computeSortedPercentile(sorted, 0.5).toFixed(2));
    this._p90Ms = Number(computeSortedPercentile(sorted, 0.9).toFixed(2));

    if (this._samples.length < this.minSamplesForTransition) {
      return this.getProfile();
    }

    const desiredDown = this._rawTierIndexForP90(this._p90Ms);
    if (desiredDown > this._tierIndex) {
      this._downgradeStreak += 1;
      this._upgradeStreak = 0;
      if (this._downgradeStreak >= this.downgradeDwell) {
        this._tierIndex = desiredDown;
        this._downgradeStreak = 0;
      }
      return this.getProfile();
    }

    const desiredUp = this._recoveryTierIndexForP90(this._p90Ms);
    if (desiredUp < this._tierIndex) {
      this._upgradeStreak += 1;
      this._downgradeStreak = 0;
      if (this._upgradeStreak >= this.upgradeDwell) {
        this._tierIndex = desiredUp;
        this._upgradeStreak = 0;
      }
      return this.getProfile();
    }

    // Inside hysteresis deadband or stably in current tier
    this._downgradeStreak = 0;
    this._upgradeStreak = 0;
    return this.getProfile();
  }

  getProfile() {
    const cfg = PERFORMANCE_TIER_CONFIGS[this._tierIndex] || PERFORMANCE_TIER_CONFIGS[0];
    return {
      tier: cfg.tier,
      p50Ms: this._p50Ms,
      p90Ms: this._p90Ms,
      handStride: cfg.handStride,
      objectStride: cfg.objectStride,
      biometricIntervalMs: cfg.biometricIntervalMs,
      targetFps: cfg.targetFps,
    };
  }
}

export class VisionProctoringEngine {
  constructor(options = {}) {
    this.enableHands = options.enableHands ?? true;
    this.enableObjects = options.enableObjects ?? true;
    this.enableYolox = options.enableYolox ?? true;
    this.enableBiometrics = options.enableBiometrics ?? true;
    this.objectDetectIntervalMs = options.objectDetectIntervalMs ?? 900;
    this.biometricIntervalMs = options.biometricIntervalMs ?? 5000; // 0.2 Hz
    this.modelUrls = { ...DEFAULT_MODEL_URLS, ...(options.modelUrls || {}) };
    this.wasmPaths = options.wasmPaths || '/ort/';

    // MediaPipe Tasks Vision detectors
    this.faceLandmarker = null;
    this.handLandmarker = null;
    this.objectDetector = null;

    // Pluggable institutional YOLO detector (YOLOv8/YOLO11)
    this.yoloDetector = new YoloOnnxDetector({
      wasmPaths: this.wasmPaths,
      scoreThreshold: options.yoloScoreThreshold ?? 0.35,
    });

    // Locally bundled Apache-2.0 ONNX vision, biometric, anti-spoofing, fairness & HOI stack
    this.yoloxDetector = new YoloxNanoOnnxDetector({
      wasmPaths: this.wasmPaths,
      scoreThreshold: options.yoloxScoreThreshold ?? 0.32,
      ...(options.yolox || {}),
    });
    this.faceXVerifier = new FaceXBiometricVerifier({
      wasmPaths: this.wasmPaths,
      ...(options.faceX || {}),
    });
    this.miniFasNet = new MiniFasNetSpoofDetector({
      wasmPaths: this.wasmPaths,
      ...(options.miniFasNet || {}),
    });
    this.lightingNormalizer = new ClaheLightingNormalizer(options.lighting || {});
    this.staticHoiFilter = new StaticBackgroundAndHoiFilter(options.hoi || {});

    this.ready = false;
    this.engineMode = 'uninitialized'; // 'mediapipe-wasm' | 'mediapipe-partial' | 'onnx-yolo-hybrid' | 'canvas-fallback'
    this.initWarnings = [];
    this._modelSources = {
      faceLandmarker: null,
      handLandmarker: null,
      objectDetector: null,
    };

    // Adaptive thermal/latency governor & personal monitor-angle gaze calibration (v3.0)
    this.governor = new PerformanceGovernor(options.governor || {});
    this.gazeBaseline = null;

    // State & staggered multi-rate caches
    this.baselineDescriptor = null;
    this._mouthHistory = [];
    this._frameCounter = 0;
    this._lastObjectDetectAt = 0;
    this._lastBiometricAt = 0;
    this._lastFrameTimestamp = -1;
    this._analyzeInFlight = false;
    this._lastAnalysisResult = null;

    this._cachedHands = {
      count: 0,
      nearEarOrFace: false,
      holdingObjectZone: false,
      offDesk: false,
      landmarks: [],
    };
    this._rawProhibitedObjects = [];
    this._cachedObjects = [];
    this._cachedSuppressedObjects = [];
    this._cachedMaxHoiScore = 0;
    this._cachedAllDetections = [];
    this._cachedYoloxPersonCount = 0;
    this._cachedLiveness = {
      isReal: true,
      liveConfidence: 1,
      spoofProbability: 0,
      engine: 'uninitialized',
    };
    this._cachedBiometric = {
      similarity: 1,
      identityDrift: 0,
      matched: true,
      enrolled: false,
      engine: 'geometric-fallback',
    };

    // Offscreen canvas for fallback / thumbnail / luminance analysis
    this._sampleCanvas = null;
    this._sampleCtx = null;
    this._prevLumaFrame = null;
  }

  async init(overrides = {}) {
    if (this.ready) return this.getStatus();

    const urls = { ...this.modelUrls, ...(overrides.modelUrls || {}) };
    this.initWarnings = [];

    if (typeof window === 'undefined') {
      this.engineMode = 'canvas-fallback';
      this.ready = true;
      return this.getStatus();
    }

    const parallelTasks = [];

    // 1. Locally bundled Apache-2.0 ONNX models (YOLOX-Nano, FaceX-Nano, MiniFASNetV2)
    if (this.enableObjects && this.enableYolox) {
      parallelTasks.push(
        this.yoloxDetector
          .init({ wasmPaths: this.wasmPaths, ...(overrides.yolox || {}) })
          .then((st) => {
            if (!st.ready && st.initError) {
              this.initWarnings.push(`YOLOX-Nano ONNX unavailable: ${st.initError}`);
            }
          })
          .catch((e) => this.initWarnings.push(`YOLOX-Nano ONNX init error: ${e?.message || e}`))
      );
    }

    if (this.enableBiometrics) {
      parallelTasks.push(
        this.faceXVerifier
          .init({ wasmPaths: this.wasmPaths, ...(overrides.faceX || {}) })
          .then((st) => {
            if (!st.ready && st.initError) {
              this.initWarnings.push(`FaceX-Nano ONNX unavailable: ${st.initError}`);
            }
          })
          .catch((e) => this.initWarnings.push(`FaceX-Nano ONNX init error: ${e?.message || e}`))
      );
      parallelTasks.push(
        this.miniFasNet
          .init({ wasmPaths: this.wasmPaths, ...(overrides.miniFasNet || {}) })
          .then((st) => {
            if (!st.ready && st.initError) {
              this.initWarnings.push(`MiniFASNetV2 ONNX unavailable: ${st.initError}`);
            }
          })
          .catch((e) => this.initWarnings.push(`MiniFASNetV2 ONNX init error: ${e?.message || e}`))
      );
    }

    // 2. MediaPipe Tasks Vision (local /models/*.task|.tflite FIRST, fallback to Google Storage CDN)
    parallelTasks.push(
      (async () => {
        try {
          const vision = await import('@mediapipe/tasks-vision');
          const { FilesetResolver, FaceLandmarker, HandLandmarker, ObjectDetector } = vision;

          let fileset;
          try {
            fileset = await FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_LOCAL);
          } catch (localErr) {
            this.initWarnings.push(
              `Local MediaPipe WASM fallback to CDN: ${localErr?.message || localErr}`
            );
            fileset = await FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_CDN);
          }

          const preferCpuDelegate = isSoftwareWebGlRenderer();
          const createWithDelegateFallback = async (factory, opts) => {
            if (preferCpuDelegate) {
              return await factory(fileset, {
                ...opts,
                baseOptions: { ...opts.baseOptions, delegate: 'CPU' },
              });
            }
            try {
              return await factory(fileset, {
                ...opts,
                baseOptions: { ...opts.baseOptions, delegate: 'GPU' },
              });
            } catch {
              return await factory(fileset, {
                ...opts,
                baseOptions: { ...opts.baseOptions, delegate: 'CPU' },
              });
            }
          };

          const createLocalFirst = async (key, factory, opts) => {
            const primaryUrl = opts.baseOptions.modelAssetPath;
            try {
              const inst = await createWithDelegateFallback(factory, opts);
              this._modelSources[key] = primaryUrl.startsWith('/') ? 'local' : 'custom';
              return inst;
            } catch (localModelErr) {
              const cdnUrl = CDN_FALLBACK_MODEL_URLS[key];
              if (!cdnUrl || primaryUrl === cdnUrl) {
                throw localModelErr;
              }
              this.initWarnings.push(
                `${key} local fetch failed (${primaryUrl}), falling back to CDN: ${
                  localModelErr?.message || localModelErr
                }`
              );
              const inst = await createWithDelegateFallback(factory, {
                ...opts,
                baseOptions: { ...opts.baseOptions, modelAssetPath: cdnUrl },
              });
              this._modelSources[key] = 'cdn';
              return inst;
            }
          };

          const mpTasks = [
            createLocalFirst(
              'faceLandmarker',
              (fs, cfg) => FaceLandmarker.createFromOptions(fs, cfg),
              {
                baseOptions: { modelAssetPath: urls.faceLandmarker },
                runningMode: 'VIDEO',
                numFaces: 3,
                outputFaceBlendshapes: true,
                outputFacialTransformationMatrixes: true,
                minFaceDetectionConfidence: 0.45,
                minFacePresenceConfidence: 0.45,
                minTrackingConfidence: 0.45,
              }
            )
              .then((inst) => {
                this.faceLandmarker = inst;
              })
              .catch((e) =>
                this.initWarnings.push(`FaceLandmarker unavailable: ${e?.message || e}`)
              ),
          ];

          if (this.enableHands) {
            mpTasks.push(
              createLocalFirst(
                'handLandmarker',
                (fs, cfg) => HandLandmarker.createFromOptions(fs, cfg),
                {
                  baseOptions: { modelAssetPath: urls.handLandmarker },
                  runningMode: 'VIDEO',
                  numHands: 2,
                  minHandDetectionConfidence: 0.45,
                  minHandPresenceConfidence: 0.45,
                  minTrackingConfidence: 0.45,
                }
              )
                .then((inst) => {
                  this.handLandmarker = inst;
                })
                .catch((e) =>
                  this.initWarnings.push(`HandLandmarker unavailable: ${e?.message || e}`)
                )
            );
          }

          if (this.enableObjects) {
            mpTasks.push(
              createLocalFirst(
                'objectDetector',
                (fs, cfg) => ObjectDetector.createFromOptions(fs, cfg),
                {
                  baseOptions: { modelAssetPath: urls.objectDetector },
                  runningMode: 'VIDEO',
                  scoreThreshold: 0.35,
                  maxResults: 8,
                }
              )
                .then((inst) => {
                  this.objectDetector = inst;
                })
                .catch((e) =>
                  this.initWarnings.push(`ObjectDetector unavailable: ${e?.message || e}`)
                )
            );
          }

          await Promise.all(mpTasks);
        } catch (err) {
          this.initWarnings.push(`MediaPipe Tasks Vision init fallback: ${err?.message || err}`);
        }
      })()
    );

    await Promise.all(parallelTasks);

    const hasMediaPipe = Boolean(this.faceLandmarker || this.handLandmarker || this.objectDetector);
    const hasOnnxYolo = Boolean(this.yoloxDetector.ready || this.yoloDetector.ready);

    if (hasOnnxYolo && hasMediaPipe) {
      this.engineMode = 'onnx-yolo-hybrid';
    } else if (this.faceLandmarker && this.handLandmarker && this.objectDetector) {
      this.engineMode = 'mediapipe-wasm';
    } else if (hasMediaPipe || hasOnnxYolo || this.faceXVerifier.ready || this.miniFasNet.ready) {
      this.engineMode = 'mediapipe-partial';
    } else {
      this.engineMode = 'canvas-fallback';
    }

    this.ready = true;
    return this.getStatus();
  }

  /**
   * Hot-load a custom/institutional YOLOv8 or YOLO11 `.onnx` object detector directly in-browser.
   */
  async loadCustomYoloModel(modelSource, options = {}) {
    const info = await this.yoloDetector.loadModel(modelSource, options);
    if (info.ready && this.engineMode !== 'canvas-fallback') {
      this.engineMode = 'onnx-yolo-hybrid';
    }
    return info;
  }

  /**
   * Returns active loaded status of all locally bundled Tier 1 Vision & Biometric models.
   */
  getLoadedModelsSummary() {
    return {
      faceLandmarker: Boolean(this.faceLandmarker),
      handLandmarker: Boolean(this.handLandmarker),
      yoloxNano: Boolean(this.yoloxDetector.ready),
      efficientDet: Boolean(this.objectDetector),
      faceXNano: Boolean(this.faceXVerifier.ready),
      miniFasNetV2: Boolean(this.miniFasNet.ready),
      customYolo: Boolean(this.yoloDetector.ready),
      details: {
        faceLandmarker: {
          loaded: Boolean(this.faceLandmarker),
          source: this._modelSources.faceLandmarker,
          license: 'Apache-2.0',
        },
        handLandmarker: {
          loaded: Boolean(this.handLandmarker),
          source: this._modelSources.handLandmarker,
          license: 'Apache-2.0',
        },
        yoloxNano: {
          loaded: Boolean(this.yoloxDetector.ready),
          provider: this.yoloxDetector.executionProvider,
          modelUrl: this.yoloxDetector.modelUrl,
          license: 'Apache-2.0',
        },
        efficientDet: {
          loaded: Boolean(this.objectDetector),
          source: this._modelSources.objectDetector,
          license: 'Apache-2.0',
        },
        faceXNano: {
          loaded: Boolean(this.faceXVerifier.ready),
          provider: this.faceXVerifier.executionProvider,
          enrolled: this.faceXVerifier.hasBaseline,
          modelUrl: this.faceXVerifier.modelUrl,
          license: 'Apache-2.0',
        },
        miniFasNetV2: {
          loaded: Boolean(this.miniFasNet.ready),
          provider: this.miniFasNet.executionProvider,
          modelUrl: this.miniFasNet.modelUrl,
          license: 'Apache-2.0',
        },
      },
    };
  }

  getStatus() {
    const models = this.getLoadedModelsSummary();
    return {
      ready: this.ready,
      engineMode: this.engineMode,
      detectors: {
        faceLandmarker: models.faceLandmarker,
        handLandmarker: models.handLandmarker,
        objectDetector: models.efficientDet,
        yoloOnnx: models.customYolo,
        yoloxNano: models.yoloxNano,
        faceXNano: models.faceXNano,
        miniFasNetV2: models.miniFasNetV2,
      },
      models,
      hasIdentityBaseline: Boolean(this.baselineDescriptor || this.faceXVerifier.hasBaseline),
      staticBackgroundCount: this.staticHoiFilter.getCalibratedObjects().length,
      gazeCalibrated: Boolean(this.gazeBaseline?.calibrated),
      gazeBaseline: this.gazeBaseline ? { ...this.gazeBaseline } : null,
      performance: this.governor.getProfile(),
      warnings: [...this.initWarnings],
    };
  }

  setBaselineDescriptor(descriptor) {
    this.baselineDescriptor = Array.isArray(descriptor) ? [...descriptor] : null;
  }

  /**
   * Preserved alias supporting either a live video element (captures both geometric
   * & FaceX-Nano baselines) or a precomputed descriptor/256-D embedding array.
   */
  async setBaselineFace(videoElOrDescriptor) {
    if (!videoElOrDescriptor) {
      this.baselineDescriptor = null;
      this.faceXVerifier.setBaselineEmbedding(null);
      return { ok: false, descriptor: null, faceCount: 0 };
    }
    if (Array.isArray(videoElOrDescriptor) || ArrayBuffer.isView(videoElOrDescriptor)) {
      if (videoElOrDescriptor.length === 256) {
        this.faceXVerifier.setBaselineEmbedding(videoElOrDescriptor);
        return { ok: true, biometricEnrolled: true, faceCount: 1 };
      }
      this.setBaselineDescriptor(Array.from(videoElOrDescriptor));
      return { ok: true, descriptor: this.baselineDescriptor, faceCount: 1 };
    }
    return this.captureIdentityBaseline(videoElOrDescriptor);
  }

  /**
   * Captures the candidate's baseline facial signatures during ID verification:
   * both MediaPipe 12-D geometric descriptor AND real 256-D Apache-2.0 FaceX-Nano embedding,
   * plus an immediate MiniFASNetV2 passive liveness check.
   */
  async captureIdentityBaseline(videoEl) {
    const res = await this.analyzeFrame(videoEl);
    if (res.faceDescriptor) {
      this.baselineDescriptor = res.faceDescriptor;
    }

    const lightingRaw = this.lightingNormalizer.assessAndNormalize(videoEl);
    const faceInputSource = lightingRaw.enhancedCanvas || videoEl;
    const primaryBox = res.faceBoxes?.[0] || null;

    let faceXEnroll = null;
    if (this.faceXVerifier.ready && videoEl && (primaryBox || res.faceCount > 0)) {
      try {
        faceXEnroll = await this.faceXVerifier.enroll(faceInputSource, primaryBox);
        if (faceXEnroll?.ok) {
          this._cachedBiometric = {
            similarity: 1,
            identityDrift: 0,
            matched: true,
            enrolled: true,
            latencyMs: faceXEnroll.latencyMs,
            engine: 'facex-nano-onnx',
          };
        }
      } catch (err) {
        this.initWarnings.push(`FaceX enroll warning: ${err?.message || err}`);
      }
    }

    if (this.miniFasNet.ready && videoEl && (primaryBox || res.faceCount > 0)) {
      try {
        this._cachedLiveness = await this.miniFasNet.detect(videoEl, primaryBox);
      } catch {
        // Non-fatal
      }
    }

    const ok = Boolean(res.faceDescriptor || faceXEnroll?.ok);
    return {
      ok,
      descriptor: res.faceDescriptor,
      faceCount: res.faceCount,
      biometricEnrolled: Boolean(faceXEnroll?.ok),
      faceXDimensions: faceXEnroll?.dimensions || 0,
      liveness: { ...this._cachedLiveness },
    };
  }

  /**
   * Personal Monitor-Angle & Gaze-Offset Calibration (v3.0).
   * Collects neutral center-screen `(yaw, pitch, gazeX, gazeY)` offsets so off-center
   * external webcams, dual-height laptop stands, or ultrawide displays never trigger
   * false `gaze_away` / `headPoseExtreme` alerts when the student looks straight ahead.
   *
   * Accepts either:
   *   - An array of frame samples (`[{ yaw, pitch, gazeX, gazeY }]` or `analyzeFrame()` outputs),
   *     returning the stored baseline synchronously (also await-compatible); OR
   *   - A live HTMLVideoElement / canvas, sampling over `durationMs` (~1.5s) asynchronously.
   */
  calibrateGazeBaseline(samplesOrVideoEl, options = {}) {
    if (Array.isArray(samplesOrVideoEl)) {
      return this._commitGazeBaselineSamples(samplesOrVideoEl);
    }
    return this._calibrateGazeFromVideo(samplesOrVideoEl, options);
  }

  resetGazeBaseline() {
    this.gazeBaseline = null;
  }

  _commitGazeBaselineSamples(samples) {
    let sumYaw = 0;
    let sumPitch = 0;
    let sumGazeX = 0;
    let sumGazeY = 0;
    let count = 0;

    for (const s of samples || []) {
      if (!s || typeof s !== 'object') continue;
      if (s.faceCount !== undefined && s.faceCount <= 0) continue;

      const rawYaw = s.rawHeadPose?.yaw ?? s.headPose?.yaw ?? s.yaw;
      const rawPitch = s.rawHeadPose?.pitch ?? s.headPose?.pitch ?? s.pitch;
      const rawGazeX = s.rawGaze?.x ?? s.gaze?.x ?? s.gazeX ?? s.x;
      const rawGazeY = s.rawGaze?.y ?? s.gaze?.y ?? s.gazeY ?? s.y;

      const hasAny =
        Number.isFinite(Number(rawYaw)) ||
        Number.isFinite(Number(rawPitch)) ||
        Number.isFinite(Number(rawGazeX)) ||
        Number.isFinite(Number(rawGazeY));
      if (!hasAny) continue;

      sumYaw += Number.isFinite(Number(rawYaw)) ? Number(rawYaw) : 0;
      sumPitch += Number.isFinite(Number(rawPitch)) ? Number(rawPitch) : 0;
      sumGazeX += Number.isFinite(Number(rawGazeX)) ? Number(rawGazeX) : 0;
      sumGazeY += Number.isFinite(Number(rawGazeY)) ? Number(rawGazeY) : 0;
      count += 1;
    }

    if (count === 0) {
      return {
        yaw: this.gazeBaseline?.yaw ?? 0,
        pitch: this.gazeBaseline?.pitch ?? 0,
        gazeX: this.gazeBaseline?.gazeX ?? 0,
        gazeY: this.gazeBaseline?.gazeY ?? 0,
        calibrated: Boolean(this.gazeBaseline?.calibrated),
        sampleCount: this.gazeBaseline?.sampleCount ?? 0,
      };
    }

    this.gazeBaseline = {
      yaw: Number(clamp(sumYaw / count, -55, 55).toFixed(2)),
      pitch: Number(clamp(sumPitch / count, -45, 45).toFixed(2)),
      gazeX: Number(clamp(sumGazeX / count, -0.85, 0.85).toFixed(3)),
      gazeY: Number(clamp(sumGazeY / count, -0.85, 0.85).toFixed(3)),
      calibrated: true,
      sampleCount: count,
    };

    return { ...this.gazeBaseline };
  }

  async _calibrateGazeFromVideo(videoEl, { durationMs = 1500, intervalMs = 150 } = {}) {
    if (!videoEl || (videoEl.readyState !== undefined && videoEl.readyState < 2)) {
      return {
        yaw: 0,
        pitch: 0,
        gazeX: 0,
        gazeY: 0,
        calibrated: false,
        sampleCount: 0,
      };
    }

    const collected = [];
    const endAt = Date.now() + Math.max(250, Number(durationMs) || 1500);
    const stepMs = Math.max(40, Number(intervalMs) || 150);

    while (Date.now() < endAt) {
      const frame = await this.analyzeFrame(videoEl);
      if (frame && frame.faceCount > 0) {
        collected.push({
          rawHeadPose: frame.rawHeadPose || frame.headPose,
          rawGaze: frame.rawGaze || frame.gaze,
          faceCount: frame.faceCount,
        });
      }
      if (Date.now() + stepMs >= endAt) break;
      await new Promise((resolve) => setTimeout(resolve, stepMs));
    }

    return this._commitGazeBaselineSamples(collected);
  }

  _applyGazeCalibration(rawHeadPose, rawGaze, { facePresent = true } = {}) {
    const baseYaw = this.gazeBaseline?.calibrated ? this.gazeBaseline.yaw : 0;
    const basePitch = this.gazeBaseline?.calibrated ? this.gazeBaseline.pitch : 0;
    const baseGazeX = this.gazeBaseline?.calibrated ? this.gazeBaseline.gazeX : 0;
    const baseGazeY = this.gazeBaseline?.calibrated ? this.gazeBaseline.gazeY : 0;

    const adjYaw = Number(clamp((rawHeadPose?.yaw ?? 0) - baseYaw, -90, 90).toFixed(1));
    const adjPitch = Number(clamp((rawHeadPose?.pitch ?? 0) - basePitch, -90, 90).toFixed(1));
    const adjRoll = Number(clamp(rawHeadPose?.roll ?? 0, -90, 90).toFixed(1));

    const adjGx = Number(clamp((rawGaze?.x ?? 0) - baseGazeX, -1, 1).toFixed(3));
    const adjGy = Number(clamp((rawGaze?.y ?? 0) - baseGazeY, -1, 1).toFixed(3));

    const headPoseExtreme =
      facePresent && (Math.abs(adjYaw) > 32 || adjPitch < -25 || adjPitch > 28);
    const lookingAway =
      facePresent &&
      (Math.abs(adjGx) > 0.42 ||
        Math.abs(adjGy) > 0.44 ||
        Math.abs(adjYaw) > 28 ||
        adjPitch < -24 ||
        adjPitch > 26);

    let direction = 'center';
    if (lookingAway) {
      if (Math.abs(adjGx) >= Math.abs(adjGy)) {
        direction = adjGx > 0 ? 'right' : 'left';
      } else {
        direction = adjGy > 0 ? 'down' : 'up';
      }
    }

    return {
      headPose: { yaw: adjYaw, pitch: adjPitch, roll: adjRoll },
      headPoseExtreme,
      gaze: {
        x: adjGx,
        y: adjGy,
        lookingAway,
        direction,
      },
    };
  }

  /**
   * Samples objects during Onboarding Step 4 (360° Room Scan) to populate the
   * Room-Baseline static background mask so stationary bookshelves/monitors behind
   * the candidate do not generate persistent false alarms unless touched (HOI >= 0.30).
   */
  async calibrateStaticBackground(videoEl, options = {}) {
    if (!videoEl || (videoEl.readyState !== undefined && videoEl.readyState < 2)) {
      return {
        ok: false,
        calibratedCount: this.staticHoiFilter.getCalibratedObjects().length,
        calibratedObjects: this.staticHoiFilter.getCalibratedObjects(),
        timestamp: new Date().toISOString(),
      };
    }

    const vidW = videoEl.videoWidth || videoEl.width || 640;
    const vidH = videoEl.videoHeight || videoEl.height || 480;
    const rawTs = Math.floor(nowMs());
    const frameTs = rawTs <= this._lastFrameTimestamp ? this._lastFrameTimestamp + 1 : rawTs;
    this._lastFrameTimestamp = frameTs;

    await this._detectObjects(videoEl, frameTs, vidW, vidH);
    const calibratedObjects = this.staticHoiFilter.calibrateFromDetections(
      this._rawProhibitedObjects,
      { merge: Boolean(options.merge) }
    );

    // Refresh active/suppressed object cache immediately
    const hoiResult = this.staticHoiFilter.filterAndScoreHoi(
      this._rawProhibitedObjects,
      this._cachedHands
    );
    this._cachedObjects = hoiResult.activeObjects;
    this._cachedSuppressedObjects = hoiResult.suppressedObjects;
    this._cachedMaxHoiScore = hoiResult.maxHoiScore;

    return {
      ok: true,
      calibratedCount: calibratedObjects.length,
      calibratedObjects,
      timestamp: new Date().toISOString(),
    };
  }

  /**
   * Runs an immediate FaceX-Nano + MiniFASNetV2 liveness & biometric check
   * (designed for Onboarding Step 3 ID & Selfie verification).
   */
  async verifyLivenessNow(videoEl) {
    const t0 = nowMs();
    if (!videoEl || (videoEl.readyState !== undefined && videoEl.readyState < 2)) {
      return {
        ok: false,
        faceCount: 0,
        faceBox: null,
        liveness: {
          isReal: false,
          liveConfidence: 0,
          spoofProbability: 1,
          engine: this.miniFasNet.ready ? 'minifasnet-v2-onnx' : 'unavailable',
        },
        biometric: { ...this._cachedBiometric },
        lighting: {
          meanLuma: 0,
          contrastStd: 0,
          lightingQuality: 0,
          lightingDeficit: 1,
          lowLightWarning: true,
          claheApplied: false,
        },
        activeModels: this._activeModelsFlags(),
        latencyMs: Number((nowMs() - t0).toFixed(2)),
        timestamp: new Date().toISOString(),
      };
    }

    const lightingRaw = this.lightingNormalizer.assessAndNormalize(videoEl);
    const enhancedSource = lightingRaw.enhancedCanvas || videoEl;
    const lighting = {
      meanLuma: lightingRaw.meanLuma,
      contrastStd: lightingRaw.contrastStd,
      lightingQuality: lightingRaw.lightingQuality,
      lightingDeficit: lightingRaw.lightingDeficit,
      lowLightWarning: lightingRaw.lowLightWarning,
      claheApplied: lightingRaw.applied,
    };

    const rawTs = Math.floor(nowMs());
    const frameTs = rawTs <= this._lastFrameTimestamp ? this._lastFrameTimestamp + 1 : rawTs;
    this._lastFrameTimestamp = frameTs;

    let faceCount = 0;
    let faceBox = null;
    if (this.faceLandmarker) {
      try {
        let faceRes;
        try {
          faceRes = this.faceLandmarker.detectForVideo(enhancedSource, frameTs);
        } catch {
          faceRes = this.faceLandmarker.detectForVideo(videoEl, frameTs);
        }
        const faces = faceRes?.faceLandmarks || [];
        faceCount = faces.length;
        if (faces.length > 0) {
          faceBox = computeFaceBoundingBox(faces[0]);
        }
      } catch {
        // Fallback below
      }
    } else {
      const stats = this._analyzeCanvasStats(videoEl);
      if (stats.brightness > 14 && stats.skinRatio > 0.032) {
        faceCount = 1;
        faceBox = {
          x: clamp(stats.skinCenterX - 0.16, 0.02, 0.68),
          y: clamp(stats.skinCenterY - 0.22, 0.02, 0.56),
          width: 0.32,
          height: 0.44,
        };
      }
    }

    if (faceBox || faceCount > 0) {
      await this._runBiometricAndLiveness(videoEl, enhancedSource, faceBox);
      this._lastBiometricAt = Date.now();
    }

    const liveness = {
      isReal: Boolean(this._cachedLiveness.isReal),
      liveConfidence: this._cachedLiveness.liveConfidence,
      spoofProbability: this._cachedLiveness.spoofProbability,
      logits: this._cachedLiveness.logits,
      latencyMs: this._cachedLiveness.latencyMs ?? 0,
      engine: this._cachedLiveness.engine,
    };

    const biometric = {
      similarity: this._cachedBiometric.similarity,
      identityDrift: this._cachedBiometric.identityDrift,
      matched: Boolean(this._cachedBiometric.matched),
      enrolled: Boolean(this.faceXVerifier.hasBaseline || this.baselineDescriptor),
      latencyMs: this._cachedBiometric.latencyMs ?? 0,
      engine: this._cachedBiometric.engine,
    };

    return {
      ok: Boolean(faceCount > 0 && liveness.isReal),
      faceCount,
      faceBox,
      liveness,
      biometric,
      lighting,
      activeModels: this._activeModelsFlags(),
      latencyMs: Number((nowMs() - t0).toFixed(2)),
      timestamp: new Date().toISOString(),
    };
  }

  async _runBiometricAndLiveness(rawVideoEl, enhancedSource, faceBox) {
    const tasks = [];

    if (this.faceXVerifier.ready && this.faceXVerifier.hasBaseline) {
      tasks.push(
        this.faceXVerifier
          .verify(enhancedSource, faceBox)
          .then((res) => {
            if (res) this._cachedBiometric = res;
          })
          .catch((err) => this.initWarnings.push(`FaceX tick warning: ${err?.message || err}`))
      );
    }

    if (this.miniFasNet.ready) {
      // Feed raw video frame to MiniFASNet so screen moiré/color-gamut cues stay intact
      tasks.push(
        this.miniFasNet
          .detect(rawVideoEl, faceBox)
          .then((res) => {
            if (res) this._cachedLiveness = res;
          })
          .catch((err) => this.initWarnings.push(`MiniFASNet tick warning: ${err?.message || err}`))
      );
    }

    if (tasks.length > 0) {
      await Promise.all(tasks);
    }
  }

  _activeModelsFlags() {
    return {
      faceLandmarker: Boolean(this.faceLandmarker),
      handLandmarker: Boolean(this.handLandmarker),
      yoloxNano: Boolean(this.yoloxDetector.ready),
      efficientDet: Boolean(this.objectDetector),
      faceXNano: Boolean(this.faceXVerifier.ready),
      miniFasNetV2: Boolean(this.miniFasNet.ready),
    };
  }

  async analyzeFrame(videoEl, tsOverride = null) {
    const t0 = nowMs();
    if (this._analyzeInFlight) {
      return this._lastAnalysisResult || this._emptyResult(t0);
    }
    if (!videoEl || (videoEl.readyState !== undefined && videoEl.readyState < 2)) {
      return this._emptyResult(t0);
    }

    const vidW = videoEl.videoWidth || videoEl.width || 640;
    const vidH = videoEl.videoHeight || videoEl.height || 480;
    if (vidW === 0 || vidH === 0) return this._emptyResult(t0);

    this._analyzeInFlight = true;
    try {
      return await this._analyzeFrameInner(videoEl, tsOverride, t0, vidW, vidH);
    } finally {
      this._analyzeInFlight = false;
    }
  }

  async _analyzeFrameInner(videoEl, tsOverride, t0, vidW, vidH) {
    this._frameCounter += 1;

    // MediaPipe VIDEO mode requires strictly monotonically increasing timestamps
    const rawTs = Math.floor(tsOverride ?? nowMs());
    const frameTs = rawTs <= this._lastFrameTimestamp ? this._lastFrameTimestamp + 1 : rawTs;
    this._lastFrameTimestamp = frameTs;

    // Fast luminance & motion telemetry (< 1ms at 96×72)
    const pixelStats = this._analyzeCanvasStats(videoEl);

    // Yoder-Himes (2022) Adaptive Illumination Assessment & CLAHE Normalizer (every frame)
    const lightingRaw = this.lightingNormalizer.assessAndNormalize(videoEl);
    const enhancedSource = lightingRaw.enhancedCanvas || videoEl;
    const lighting = {
      meanLuma: lightingRaw.meanLuma,
      contrastStd: lightingRaw.contrastStd,
      lightingQuality: lightingRaw.lightingQuality,
      lightingDeficit: lightingRaw.lightingDeficit,
      lowLightWarning: lightingRaw.lowLightWarning,
      claheApplied: lightingRaw.applied,
    };

    const anyNeuralModelReady = Boolean(
      this.faceLandmarker ||
        this.handLandmarker ||
        this.objectDetector ||
        this.yoloxDetector.ready ||
        this.yoloDetector.ready ||
        this.faceXVerifier.ready ||
        this.miniFasNet.ready
    );

    // Pure offline canvas fallback when no MediaPipe or ONNX vision models are loaded
    if (!anyNeuralModelReady) {
      return this._buildCanvasFallbackResult(pixelStats, t0, lighting);
    }

    // Query adaptive thermal/latency governor for dynamic cadence strides
    const perfProfile = this.governor.getProfile();

    // 1. Face Landmarker — EVERY FRAME (1×)
    let faceCount = 0;
    let faceBoxes = [];
    let rawHeadPose = { yaw: 0, pitch: 0, roll: 0 };
    let rawGaze = { x: 0, y: 0 };
    let headPose = { yaw: 0, pitch: 0, roll: 0 };
    let headPoseExtreme = false;
    let gaze = { x: 0, y: 0, lookingAway: false, direction: 'center' };
    let mouthOpenRatio = 0;
    let lipsMoving = false;
    let faceDescriptor = null;
    let geometricDrift = 0;
    let primaryFaceLandmarks = null;

    if (this.faceLandmarker) {
      try {
        let faceRes;
        try {
          faceRes = this.faceLandmarker.detectForVideo(enhancedSource, frameTs);
        } catch {
          faceRes = this.faceLandmarker.detectForVideo(videoEl, frameTs);
        }
        const faces = faceRes?.faceLandmarks || [];
        faceCount = faces.length;
        faceBoxes = faces.map((lm) => computeFaceBoundingBox(lm));

        if (faces.length > 0) {
          primaryFaceLandmarks = faces[0];
          const matrix = faceRes.facialTransformationMatrixes?.[0];
          rawHeadPose = extractHeadPose(matrix, primaryFaceLandmarks);

          // Blendshapes for accurate gaze & jaw/lip articulation
          const blendCats = faceRes.faceBlendshapes?.[0]?.categories || [];
          const bs = {};
          for (const cat of blendCats) {
            bs[cat.categoryName] = cat.score;
          }

          rawGaze = this._computeRawGaze(bs, primaryFaceLandmarks, rawHeadPose);
          const calibrated = this._applyGazeCalibration(rawHeadPose, rawGaze, { facePresent: true });
          headPose = calibrated.headPose;
          headPoseExtreme = calibrated.headPoseExtreme;
          gaze = calibrated.gaze;

          const jawOpen = bs.jawOpen ?? 0;
          const mouthStretch = ((bs.mouthStretchLeft ?? 0) + (bs.mouthStretchRight ?? 0)) * 0.5;
          const lipGap =
            primaryFaceLandmarks.length > 263
              ? dist2D(primaryFaceLandmarks[13], primaryFaceLandmarks[14]) /
                Math.max(0.02, dist2D(primaryFaceLandmarks[33], primaryFaceLandmarks[263]))
              : 0;
          mouthOpenRatio = Number(
            clamp(Math.max(jawOpen, lipGap * 1.4, mouthStretch * 0.6), 0, 1).toFixed(3)
          );
          lipsMoving = this._updateLipMotion(mouthOpenRatio, Date.now());

          faceDescriptor = computeFaceDescriptor(primaryFaceLandmarks);
          if (this.baselineDescriptor && faceDescriptor) {
            geometricDrift = computeDescriptorDrift(this.baselineDescriptor, faceDescriptor);
          }
        }
      } catch (err) {
        this.initWarnings.push(`Face tick warning: ${err?.message || err}`);
      }
    } else {
      // Fallback face estimate from skin pixels / YOLOX person count when FaceLandmarker absent
      faceCount = Math.max(
        pixelStats.skinRatio > 0.035 ? 1 : 0,
        this._cachedYoloxPersonCount > 0 ? this._cachedYoloxPersonCount : 0
      );
      if (faceCount > 0) {
        faceBoxes = [
          {
            x: clamp(pixelStats.skinCenterX - 0.16, 0.02, 0.68),
            y: clamp(pixelStats.skinCenterY - 0.22, 0.02, 0.56),
            width: 0.32,
            height: 0.44,
          },
        ];
      }
    }

    // 2. Hand Landmarker — governor-controlled adaptive stride (default every 2nd frame)
    const handStride = perfProfile.handStride || 2;
    if (this._frameCounter === 1 || this._frameCounter % handStride === 0) {
      this._cachedHands = this._detectHands(videoEl, frameTs, faceBoxes[0] || null);
    }
    const hands = this._cachedHands;

    // 3. YOLOX-Nano / Object Detection — governor-controlled adaptive stride (default every 3rd frame)
    const now = Date.now();
    const objectStride = perfProfile.objectStride || 3;
    if (this._frameCounter === 1 || this._frameCounter % objectStride === 0) {
      this._lastObjectDetectAt = now;
      await this._detectObjects(videoEl, frameTs, vidW, vidH);
    }

    // Apply Room-Baseline Static Filter + AutoOEP Hand-Object Interaction (HOI) (< 0.05 ms)
    const hoiResult = this.staticHoiFilter.filterAndScoreHoi(this._rawProhibitedObjects, hands);
    this._cachedObjects = hoiResult.activeObjects;
    this._cachedSuppressedObjects = hoiResult.suppressedObjects;
    this._cachedMaxHoiScore = hoiResult.maxHoiScore;

    // 4. FaceX-Nano Biometric + MiniFASNetV2 Passive Liveness — governor-controlled interval
    const primaryFaceBox = faceBoxes[0] || null;
    const effectiveBiometricIntervalMs = Math.max(
      this.biometricIntervalMs,
      perfProfile.biometricIntervalMs || 5000
    );
    if (
      this.enableBiometrics &&
      primaryFaceBox &&
      (this._lastBiometricAt === 0 || now - this._lastBiometricAt >= effectiveBiometricIntervalMs)
    ) {
      this._lastBiometricAt = now;
      await this._runBiometricAndLiveness(videoEl, enhancedSource, primaryFaceBox);
    }

    // Fuse neural FaceX-Nano drift (preferred) with geometric landmark drift fallback
    let identityDrift = geometricDrift;
    let biometric;
    if (
      this.faceXVerifier.ready &&
      this.faceXVerifier.hasBaseline &&
      this._cachedBiometric.engine === 'facex-nano-onnx'
    ) {
      identityDrift = this._cachedBiometric.identityDrift;
      biometric = {
        similarity: this._cachedBiometric.similarity,
        identityDrift: this._cachedBiometric.identityDrift,
        matched: Boolean(this._cachedBiometric.matched),
        enrolled: true,
        engine: 'facex-nano-onnx',
      };
    } else if (this.baselineDescriptor && faceDescriptor) {
      identityDrift = geometricDrift;
      biometric = {
        similarity: Number(clamp(1 - geometricDrift, 0, 1).toFixed(4)),
        identityDrift: geometricDrift,
        matched: geometricDrift < 0.55,
        enrolled: true,
        engine: 'geometric-fallback',
      };
    } else {
      biometric = {
        similarity: this._cachedBiometric.similarity,
        identityDrift: this._cachedBiometric.identityDrift,
        matched: Boolean(this._cachedBiometric.matched),
        enrolled: Boolean(this.faceXVerifier.hasBaseline || this.baselineDescriptor),
        engine: this.faceXVerifier.ready ? 'facex-nano-onnx' : 'geometric-fallback',
      };
    }

    const liveness = {
      isReal: Boolean(this._cachedLiveness.isReal),
      liveConfidence: this._cachedLiveness.liveConfidence,
      spoofProbability: this._cachedLiveness.spoofProbability,
      engine: this._cachedLiveness.engine,
    };

    const inferenceMs = Number((nowMs() - t0).toFixed(2));
    const performance = this.governor.recordFrameMs(inferenceMs);

    const result = {
      faceCount,
      faceBoxes,
      headPose,
      headPoseExtreme,
      rawHeadPose,
      gaze,
      rawGaze,
      gazeCalibrated: Boolean(this.gazeBaseline?.calibrated),
      mouthOpenRatio,
      lipsMoving,
      faceDescriptor,
      identityDrift,
      liveness,
      biometric,
      lighting,
      hands,
      objects: this._cachedObjects,
      suppressedObjects: this._cachedSuppressedObjects,
      suppressedStaticCount: this._cachedSuppressedObjects.length,
      handObjectInteraction: this._cachedMaxHoiScore,
      allDetections: this._cachedAllDetections,
      personCount: this._cachedYoloxPersonCount || faceCount,
      brightness: pixelStats.brightness,
      motionScore: pixelStats.motionScore,
      activeModels: this._activeModelsFlags(),
      performance,
      engineMode: this.engineMode,
      inferenceMs,
      timestamp: new Date().toISOString(),
    };
    this._lastAnalysisResult = result;
    return result;
  }

  _computeRawGaze(bs, landmarks, headPose) {
    // Horizontal gaze: positive = looking right, negative = looking left (from viewer perspective)
    const lookRight = ((bs.eyeLookOutLeft ?? 0) + (bs.eyeLookInRight ?? 0)) * 0.5;
    const lookLeft = ((bs.eyeLookInLeft ?? 0) + (bs.eyeLookOutRight ?? 0)) * 0.5;
    const lookUp = ((bs.eyeLookUpLeft ?? 0) + (bs.eyeLookUpRight ?? 0)) * 0.5;
    const lookDown = ((bs.eyeLookDownLeft ?? 0) + (bs.eyeLookDownRight ?? 0)) * 0.5;

    let gx = lookRight - lookLeft;
    let gy = lookDown - lookUp;

    // Fuse iris offset if 478 iris landmarks are present
    if (landmarks && landmarks.length >= 478) {
      const leftIris = landmarks[468];
      const leftOuter = landmarks[33];
      const leftInner = landmarks[133];
      const eyeW = Math.max(0.01, Math.abs(leftInner.x - leftOuter.x));
      const irisRatio = (leftIris.x - (leftOuter.x + leftInner.x) / 2) / (eyeW * 0.5);
      gx = gx * 0.7 + clamp(irisRatio, -1, 1) * 0.3;
    }

    // Fuse head pose into gaze vector
    gx = clamp(gx + (headPose.yaw / 55) * 0.45, -1, 1);
    gy = clamp(gy + (-headPose.pitch / 45) * 0.35, -1, 1);

    return {
      x: Number(gx.toFixed(3)),
      y: Number(gy.toFixed(3)),
    };
  }

  _computeGaze(bs, landmarks, headPose) {
    const rawGaze = this._computeRawGaze(bs, landmarks, headPose);
    return this._applyGazeCalibration(headPose, rawGaze, { facePresent: true }).gaze;
  }

  _updateLipMotion(mouthOpenRatio, now) {
    this._mouthHistory.push({ ts: now, val: mouthOpenRatio });
    while (this._mouthHistory.length && now - this._mouthHistory[0].ts > 1200) {
      this._mouthHistory.shift();
    }
    if (this._mouthHistory.length < 3) {
      return mouthOpenRatio > 0.14;
    }
    let minV = 1;
    let maxV = 0;
    let sumDelta = 0;
    for (let i = 0; i < this._mouthHistory.length; i += 1) {
      const v = this._mouthHistory[i].val;
      if (v < minV) minV = v;
      if (v > maxV) maxV = v;
      if (i > 0) sumDelta += Math.abs(v - this._mouthHistory[i - 1].val);
    }
    const range = maxV - minV;
    const avgDelta = sumDelta / (this._mouthHistory.length - 1);
    return range > 0.06 || avgDelta > 0.025 || mouthOpenRatio > 0.16;
  }

  _detectHands(videoEl, frameTs, faceBox) {
    const result = {
      count: 0,
      nearEarOrFace: false,
      holdingObjectZone: false,
      offDesk: false,
      landmarks: [],
    };
    if (!this.handLandmarker) return result;

    try {
      const handRes = this.handLandmarker.detectForVideo(videoEl, frameTs);
      const handsList = handRes?.landmarks || [];
      result.count = handsList.length;
      result.landmarks = handsList;

      for (const lm of handsList) {
        if (!lm || lm.length < 21) continue;
        const wrist = lm[0];
        const indexTip = lm[8];
        const middleMcp = lm[9];

        // Check hand proximity to ear/temple zone (earpiece adjustment check)
        if (faceBox) {
          const padX = faceBox.width * 0.32;
          const padY = faceBox.height * 0.18;
          const inFaceOrEar = (pt) =>
            pt.x >= faceBox.x - padX &&
            pt.x <= faceBox.x + faceBox.width + padX &&
            pt.y >= faceBox.y - padY &&
            pt.y <= faceBox.y + faceBox.height + padY;

          if (inFaceOrEar(indexTip) || inFaceOrEar(middleMcp)) {
            result.nearEarOrFace = true;
          }
        }

        // Off-desk / hidden handheld device zone (hand elevated near lower frame corners or side edges)
        if (
          (wrist.y > 0.72 && (wrist.x < 0.24 || wrist.x > 0.76)) ||
          (middleMcp.y > 0.62 && middleMcp.y < 0.94 && (middleMcp.x < 0.20 || middleMcp.x > 0.80))
        ) {
          result.offDesk = true;
        }

        // Compact curled-hand holding posture in lower center/side frame
        const spread = dist2D(lm[4], lm[20]);
        if (spread < 0.14 && middleMcp.y > 0.55) {
          result.holdingObjectZone = true;
        }
      }
    } catch {
      // Ignore single-frame hand tracking glitch
    }

    return result;
  }

  async _detectObjects(videoEl, frameTs, vidW, vidH) {
    const prohibited = [];
    const allDetections = [];
    let yoloxPersonCount = 0;

    // 1. Custom pluggable ONNX YOLOv8/YOLO11 model (highest priority when loaded by institution)
    if (this.yoloDetector.ready) {
      try {
        const yoloDets = await this.yoloDetector.detect(videoEl);
        for (const d of yoloDets) {
          allDetections.push({ ...d, source: 'onnx-yolo' });
          const mapped = mapProhibitedObject(d.rawLabel, d.confidence, d.bbox, 'onnx-yolo');
          if (mapped) prohibited.push(mapped);
        }
      } catch (err) {
        this.initWarnings.push(`YOLO ONNX tick error: ${err?.message || err}`);
      }
    }

    // 2. Locally bundled Apache-2.0 Megvii YOLOX-Nano ONNX (416×416)
    if (this.yoloxDetector.ready) {
      try {
        const yoloxRes = await this.yoloxDetector.detect(videoEl);
        yoloxPersonCount = yoloxRes.personCount || 0;
        for (const d of yoloxRes.detections || []) {
          allDetections.push(d);
        }
        for (const mapped of yoloxRes.prohibited || []) {
          const dup = prohibited.some(
            (p) => p.category === mapped.category && computeIoU(p.bbox, mapped.bbox) > 0.4
          );
          if (!dup) prohibited.push(mapped);
        }
      } catch (err) {
        this.initWarnings.push(`YOLOX-Nano ONNX tick error: ${err?.message || err}`);
      }
    }

    // 3. MediaPipe EfficientDet-Lite0 fallback detector (used when neither custom YOLO nor YOLOX-Nano is active)
    if (this.objectDetector && !this.yoloxDetector.ready && !this.yoloDetector.ready) {
      try {
        const detRes = this.objectDetector.detectForVideo(videoEl, frameTs);
        for (const det of detRes?.detections || []) {
          const topCat = det.categories?.[0];
          if (!topCat) continue;
          const bb = det.boundingBox;
          const normBox = bb
            ? {
                x: clamp(bb.originX / vidW, 0, 1),
                y: clamp(bb.originY / vidH, 0, 1),
                width: clamp(bb.width / vidW, 0, 1),
                height: clamp(bb.height / vidH, 0, 1),
              }
            : { x: 0, y: 0, width: 0, height: 0 };

          allDetections.push({
            rawLabel: topCat.categoryName,
            confidence: Number(topCat.score.toFixed(3)),
            bbox: normBox,
            source: 'mediapipe-efficientdet',
          });

          const mapped = mapProhibitedObject(
            topCat.categoryName,
            topCat.score,
            normBox,
            'mediapipe-efficientdet'
          );
          if (mapped) {
            const dup = prohibited.some(
              (p) => p.category === mapped.category && computeIoU(p.bbox, mapped.bbox) > 0.4
            );
            if (!dup) prohibited.push(mapped);
          }
        }
      } catch {
        // Ignore single-frame object detection error
      }
    }

    prohibited.sort((a, b) => b.confidence - a.confidence);
    this._rawProhibitedObjects = prohibited;
    this._cachedAllDetections = allDetections;
    this._cachedYoloxPersonCount = yoloxPersonCount;
  }

  _analyzeCanvasStats(videoEl) {
    const w = 96;
    const h = 72;
    if (!this._sampleCanvas) {
      this._sampleCanvas = document.createElement('canvas');
      this._sampleCanvas.width = w;
      this._sampleCanvas.height = h;
      this._sampleCtx = this._sampleCanvas.getContext('2d', { willReadFrequently: true });
    }

    this._sampleCtx.drawImage(videoEl, 0, 0, w, h);
    const data = this._sampleCtx.getImageData(0, 0, w, h).data;
    const totalPixels = w * h;
    const luma = new Uint8Array(totalPixels);

    let lumaSum = 0;
    let diffSum = 0;
    let skinCount = 0;
    let skinSumX = 0;
    let skinSumY = 0;

    for (let i = 0; i < totalPixels; i += 1) {
      const p = i * 4;
      const r = data[p];
      const g = data[p + 1];
      const b = data[p + 2];

      const y = (r * 77 + g * 150 + b * 29) >> 8;
      luma[i] = y;
      lumaSum += y;

      if (this._prevLumaFrame) {
        diffSum += Math.abs(y - this._prevLumaFrame[i]);
      }

      // Simple YCbCr skin-chrominance filter for offline fallback presence estimation
      const cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b;
      const cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b;
      if (r > 60 && cb >= 77 && cb <= 127 && cr >= 133 && cr <= 173) {
        skinCount += 1;
        skinSumX += (i % w) / w;
        skinSumY += Math.floor(i / w) / h;
      }
    }

    const motionScore = this._prevLumaFrame
      ? clamp(diffSum / (totalPixels * 32), 0, 1)
      : 0;
    this._prevLumaFrame = luma;

    return {
      brightness: Math.round(lumaSum / totalPixels),
      motionScore: Number(motionScore.toFixed(3)),
      skinRatio: skinCount / totalPixels,
      skinCenterX: skinCount > 15 ? skinSumX / skinCount : 0.5,
      skinCenterY: skinCount > 15 ? skinSumY / skinCount : 0.5,
    };
  }

  _buildCanvasFallbackResult(stats, t0, lighting = null) {
    const facePresent = stats.brightness > 14 && stats.skinRatio > 0.032;
    const dx = stats.skinCenterX - 0.5;
    const dy = stats.skinCenterY - 0.48;

    const rawHeadPose = {
      yaw: Number(clamp(dx * 85, -45, 45).toFixed(1)),
      pitch: Number(clamp(-dy * 65, -35, 35).toFixed(1)),
      roll: 0,
    };
    const rawGaze = {
      x: Number(clamp(dx * 2, -1, 1).toFixed(3)),
      y: Number(clamp(dy * 2, -1, 1).toFixed(3)),
    };
    const calibrated = this._applyGazeCalibration(rawHeadPose, rawGaze, { facePresent });

    const safeLighting = lighting || {
      meanLuma: stats.brightness,
      contrastStd: 30,
      lightingQuality: Number(clamp(stats.brightness / 120, 0, 1).toFixed(3)),
      lightingDeficit: Number(clamp(1 - stats.brightness / 120, 0, 1).toFixed(3)),
      lowLightWarning: stats.brightness < 65,
      claheApplied: false,
    };

    const inferenceMs = Number((nowMs() - t0).toFixed(2));
    const performance = this.governor.recordFrameMs(inferenceMs);

    return {
      faceCount: facePresent ? 1 : 0,
      faceBoxes: facePresent
        ? [
            {
              x: clamp(stats.skinCenterX - 0.16, 0.02, 0.68),
              y: clamp(stats.skinCenterY - 0.22, 0.02, 0.56),
              width: 0.32,
              height: 0.44,
            },
          ]
        : [],
      headPose: calibrated.headPose,
      headPoseExtreme: calibrated.headPoseExtreme,
      rawHeadPose,
      gaze: calibrated.gaze,
      rawGaze,
      gazeCalibrated: Boolean(this.gazeBaseline?.calibrated),
      mouthOpenRatio: 0,
      lipsMoving: stats.motionScore > 0.18,
      faceDescriptor: null,
      identityDrift: 0,
      liveness: {
        isReal: true,
        liveConfidence: 1,
        spoofProbability: 0,
        engine: 'canvas-fallback',
      },
      biometric: {
        similarity: 1,
        identityDrift: 0,
        matched: true,
        enrolled: false,
        engine: 'canvas-fallback',
      },
      lighting: safeLighting,
      hands: {
        count: 0,
        nearEarOrFace: false,
        holdingObjectZone: false,
        offDesk: false,
        landmarks: [],
      },
      objects: [],
      suppressedObjects: [],
      suppressedStaticCount: 0,
      handObjectInteraction: 0,
      allDetections: [],
      personCount: facePresent ? 1 : 0,
      brightness: stats.brightness,
      motionScore: stats.motionScore,
      activeModels: this._activeModelsFlags(),
      performance,
      engineMode: 'canvas-fallback',
      inferenceMs,
      timestamp: new Date().toISOString(),
    };
  }

  _emptyResult(t0) {
    return {
      faceCount: 0,
      faceBoxes: [],
      headPose: { yaw: 0, pitch: 0, roll: 0 },
      headPoseExtreme: false,
      rawHeadPose: { yaw: 0, pitch: 0, roll: 0 },
      gaze: { x: 0, y: 0, lookingAway: false, direction: 'unknown' },
      rawGaze: { x: 0, y: 0 },
      gazeCalibrated: Boolean(this.gazeBaseline?.calibrated),
      mouthOpenRatio: 0,
      lipsMoving: false,
      faceDescriptor: null,
      identityDrift: 0,
      liveness: {
        isReal: true,
        liveConfidence: 1,
        spoofProbability: 0,
        engine: this._cachedLiveness.engine,
      },
      biometric: {
        similarity: 1,
        identityDrift: 0,
        matched: true,
        enrolled: Boolean(this.faceXVerifier.hasBaseline || this.baselineDescriptor),
        engine: this._cachedBiometric.engine,
      },
      lighting: {
        meanLuma: 0,
        contrastStd: 0,
        lightingQuality: 0,
        lightingDeficit: 1,
        lowLightWarning: false,
        claheApplied: false,
      },
      hands: { count: 0, nearEarOrFace: false, holdingObjectZone: false, offDesk: false, landmarks: [] },
      objects: [],
      suppressedObjects: [],
      suppressedStaticCount: 0,
      handObjectInteraction: 0,
      allDetections: [],
      personCount: 0,
      brightness: 0,
      motionScore: 0,
      activeModels: this._activeModelsFlags(),
      performance: this.governor.getProfile(),
      engineMode: this.engineMode,
      inferenceMs: Number((nowMs() - t0).toFixed(2)),
      timestamp: new Date().toISOString(),
    };
  }

  /**
   * Draws crisp, restrained institutional HUD annotations onto the camera overlay canvas,
   * including MiniFASNet liveness tag, FaceX match %, HOI highlight, and low-light indicator.
   */
  drawOverlay(canvas, result) {
    if (!canvas || !result) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    const isSpoofAlert = result.liveness && result.liveness.isReal === false;
    const isIdDrift =
      result.biometric && result.biometric.enrolled && result.biometric.matched === false;

    // 1. Face bounding boxes (clean corner brackets)
    const faceColor =
      result.faceCount === 0 || result.faceCount > 1 || isSpoofAlert
        ? '#b91c1c'
        : isIdDrift || result.gaze?.lookingAway
        ? '#b45309'
        : '#0f766e';

    for (const box of result.faceBoxes || []) {
      const bx = box.x * w;
      const by = box.y * h;
      const bw = box.width * w;
      const bh = box.height * h;
      const corner = Math.max(10, Math.min(bw, bh) * 0.18);

      ctx.strokeStyle = faceColor;
      ctx.lineWidth = 2;
      ctx.beginPath();
      // Top-left
      ctx.moveTo(bx, by + corner);
      ctx.lineTo(bx, by);
      ctx.lineTo(bx + corner, by);
      // Top-right
      ctx.moveTo(bx + bw - corner, by);
      ctx.lineTo(bx + bw, by);
      ctx.lineTo(bx + bw, by + corner);
      // Bottom-left
      ctx.moveTo(bx, by + bh - corner);
      ctx.lineTo(bx, by + bh);
      ctx.lineTo(bx + corner, by + bh);
      // Bottom-right
      ctx.moveTo(bx + bw - corner, by + bh);
      ctx.lineTo(bx + bw, by + bh);
      ctx.lineTo(bx + bw, by + bh - corner);
      ctx.stroke();

      // Gaze vector reticle inside primary face box
      if (result.gaze) {
        const cx = bx + bw * 0.5;
        const cy = by + bh * 0.38;
        const vx = cx + result.gaze.x * 28;
        const vy = cy + result.gaze.y * 22;

        ctx.strokeStyle = result.gaze.lookingAway ? '#d97706' : '#14b8a6';
        ctx.lineWidth = 1.75;
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.lineTo(vx, vy);
        ctx.stroke();

        ctx.fillStyle = result.gaze.lookingAway ? '#d97706' : '#14b8a6';
        ctx.beginPath();
        ctx.arc(vx, vy, 3, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // 2. Hand landmarks (minimal academic telemetry dots)
    if (result.hands?.landmarks?.length) {
      const handColor =
        result.handObjectInteraction >= 0.3
          ? '#dc2626'
          : result.hands.nearEarOrFace || result.hands.offDesk
          ? '#d97706'
          : '#1e3a5f';
      ctx.fillStyle = handColor;
      for (const hand of result.hands.landmarks) {
        for (const pt of hand) {
          ctx.beginPath();
          ctx.arc(pt.x * w, pt.y * h, 2.2, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }

    // 3a. Calibrated static background objects (subtle non-alarm dashed outline)
    for (const bgObj of result.suppressedObjects || []) {
      const bx = bgObj.bbox.x * w;
      const by = bgObj.bbox.y * h;
      const bw = bgObj.bbox.width * w;
      const bh = bgObj.bbox.height * h;

      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.55)';
      ctx.lineWidth = 1.25;
      ctx.strokeRect(bx, by, bw, bh);
      ctx.restore();

      const tag = `STATIC ${bgObj.rawLabel.toUpperCase()}`;
      ctx.font = '500 9px "JetBrains Mono", monospace';
      const tw = ctx.measureText(tag).width + 8;
      const ty = Math.max(14, by);
      ctx.fillStyle = 'rgba(15, 23, 42, 0.55)';
      ctx.fillRect(bx, ty - 14, tw, 14);
      ctx.fillStyle = '#cbd5e1';
      ctx.fillText(tag, bx + 4, ty - 4);
    }

    // 3b. Active prohibited object bounding boxes + HOI interaction highlight
    for (const obj of result.objects || []) {
      const bx = obj.bbox.x * w;
      const by = obj.bbox.y * h;
      const bw = obj.bbox.width * w;
      const bh = obj.bbox.height * h;
      const hasHoi = (obj.hoiScore ?? 0) >= 0.3;

      if (hasHoi) {
        // High-visibility HOI outer halo border
        ctx.save();
        ctx.strokeStyle = 'rgba(239, 68, 68, 0.85)';
        ctx.lineWidth = 3.5;
        ctx.setLineDash([6, 3]);
        ctx.strokeRect(bx - 3, by - 3, bw + 6, bh + 6);
        ctx.restore();
      }

      ctx.strokeStyle = obj.severity === 'critical' || hasHoi ? '#dc2626' : '#d97706';
      ctx.lineWidth = 2;
      ctx.strokeRect(bx, by, bw, bh);

      const hoiSuffix = hasHoi ? ` · HOI ${Math.round(obj.hoiScore * 100)}%` : '';
      const tag = `${obj.rawLabel.toUpperCase()} ${Math.round(obj.confidence * 100)}%${hoiSuffix}`;
      ctx.font = '600 10px "JetBrains Mono", monospace';
      const tw = ctx.measureText(tag).width + 10;
      const ty = Math.max(16, by);
      ctx.fillStyle =
        obj.severity === 'critical' || hasHoi
          ? 'rgba(185, 28, 28, 0.92)'
          : 'rgba(180, 83, 9, 0.92)';
      ctx.fillRect(bx, ty - 16, tw, 16);
      ctx.fillStyle = '#ffffff';
      ctx.fillText(tag, bx + 5, ty - 4);
    }

    // 4. Compact institutional telemetry status badge (top-left)
    const statusText = isSpoofAlert
      ? `SPOOF RISK (${Math.round((result.liveness?.spoofProbability ?? 0) * 100)}%)`
      : result.faceCount === 0
      ? 'NO FACE IN FRAME'
      : result.faceCount > 1
      ? `MULTIPLE FACES (${result.faceCount})`
      : result.objects?.length
      ? `OBJECT: ${result.objects[0].rawLabel.toUpperCase()}${
          (result.handObjectInteraction ?? 0) >= 0.3 ? ' [HOI]' : ''
        }`
      : result.gaze?.lookingAway
      ? `GAZE: ${result.gaze.direction.toUpperCase()}`
      : `OK · YAW ${result.headPose?.yaw ?? 0}°`;

    ctx.font = '600 10px "JetBrains Mono", monospace';
    const badgeW = ctx.measureText(statusText).width + 14;
    ctx.fillStyle = 'rgba(15, 23, 42, 0.8)';
    ctx.fillRect(8, 8, badgeW, 18);
    ctx.fillStyle =
      !isSpoofAlert && result.faceCount === 1 && !result.objects?.length ? '#99f6e4' : '#fca5a5';
    ctx.fillText(statusText, 15, 20);

    // 5. Biometric, Liveness (MiniFASNet), HOI & Lighting HUD pills (top-right stack)
    const rightPills = [];
    if (result.liveness && result.liveness.engine !== 'uninitialized') {
      const livePct = Math.round((result.liveness.liveConfidence ?? 1) * 100);
      rightPills.push({
        text: result.liveness.isReal ? `LIVE ${livePct}%` : `SPOOF ${100 - livePct}%`,
        fg: result.liveness.isReal ? '#99f6e4' : '#fca5a5',
        bg: result.liveness.isReal ? 'rgba(15, 23, 42, 0.78)' : 'rgba(153, 27, 27, 0.88)',
      });
    }

    if (result.biometric && (result.biometric.enrolled || result.biometric.engine === 'facex-nano-onnx')) {
      const simPct = Math.round((result.biometric.similarity ?? 1) * 100);
      const labelPrefix = result.biometric.engine === 'facex-nano-onnx' ? 'FACEX' : 'ID';
      rightPills.push({
        text: `${labelPrefix} ${simPct}%`,
        fg: result.biometric.matched ? '#a7f3d0' : '#fde68a',
        bg: result.biometric.matched ? 'rgba(15, 23, 42, 0.78)' : 'rgba(146, 64, 14, 0.88)',
      });
    }

    if ((result.handObjectInteraction ?? 0) >= 0.3) {
      rightPills.push({
        text: `HOI ${Math.round(result.handObjectInteraction * 100)}%`,
        fg: '#fecaca',
        bg: 'rgba(153, 27, 27, 0.88)',
      });
    }

    if (result.lighting?.lowLightWarning) {
      rightPills.push({
        text: result.lighting.claheApplied ? 'LOW LIGHT · CLAHE' : 'LOW LIGHT',
        fg: '#fde68a',
        bg: 'rgba(120, 53, 15, 0.84)',
      });
    }

    let pillY = 8;
    ctx.font = '600 9.5px "JetBrains Mono", monospace';
    for (const pill of rightPills) {
      const pw = ctx.measureText(pill.text).width + 12;
      const px = Math.max(8, w - pw - 8);
      ctx.fillStyle = pill.bg;
      ctx.fillRect(px, pillY, pw, 16);
      ctx.fillStyle = pill.fg;
      ctx.fillText(pill.text, px + 6, pillY + 11.5);
      pillY += 20;
    }
  }

  /**
   * Captures a compressed JPEG data URL thumbnail for forensic evidence / proctor live preview.
   */
  captureThumbnail(videoEl, maxWidth = 360, quality = 0.62) {
    if (!videoEl || (videoEl.readyState !== undefined && videoEl.readyState < 2)) {
      return null;
    }
    const srcW = videoEl.videoWidth || videoEl.width;
    const srcH = videoEl.videoHeight || videoEl.height;
    if (!srcW || !srcH) return null;

    const scale = Math.min(1, maxWidth / srcW);
    const outW = Math.max(1, Math.round(srcW * scale));
    const outH = Math.max(1, Math.round(srcH * scale));

    const canvas = document.createElement('canvas');
    canvas.width = outW;
    canvas.height = outH;
    const ctx = canvas.getContext('2d');
    if (!ctx) return null;

    ctx.drawImage(videoEl, 0, 0, outW, outH);
    try {
      return canvas.toDataURL('image/jpeg', clamp(quality, 0.2, 0.95));
    } catch {
      return null;
    }
  }

  dispose() {
    for (const inst of [this.faceLandmarker, this.handLandmarker, this.objectDetector]) {
      if (inst && typeof inst.close === 'function') {
        try {
          inst.close();
        } catch {
          // Ignore
        }
      }
    }
    this.faceLandmarker = null;
    this.handLandmarker = null;
    this.objectDetector = null;
    this.yoloDetector.dispose();
    this.yoloxDetector.dispose();
    this.faceXVerifier.dispose();
    this.miniFasNet.dispose();
    this.ready = false;
  }
}

export default VisionProctoringEngine;
