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
 *      - PoseLandmarker (`/models/pose_landmarker_lite.task` — 33 landmarks, upper-body /
 *        arms / wrists visibility tracking, out-of-sight coaching & formal warning hysteresis)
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
 *      - Hands + Upper-Body Pose: every 2nd frame (0.5×, governor-scaled)
 *      - YOLOX-Nano / Object Detection: every 3rd frame (0.33×)
 *      - FaceX-Nano + MiniFASNetV2: every 5 seconds (0.2 Hz)
 *   5. Forensic Evidence Snapshots (`captureAnnotatedSnapshot`) with AI overlays & timestamp bar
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

export const LOCAL_MODEL_URLS = {
  faceLandmarker: '/models/face_landmarker.task',
  handLandmarker: '/models/hand_landmarker.task',
  poseLandmarker: '/models/pose_landmarker_lite.task',
  objectDetector: '/models/efficientdet_lite0.tflite',
};

export const DEFAULT_MODEL_URLS = { ...LOCAL_MODEL_URLS };

const CDN_FALLBACK_MODEL_URLS = {
  faceLandmarker:
    'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',
  handLandmarker:
    'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
  poseLandmarker:
    'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task',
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

export const POSE_LANDMARK_INDICES = {
  NOSE: 0,
  LEFT_SHOULDER: 11,
  RIGHT_SHOULDER: 12,
  LEFT_ELBOW: 13,
  RIGHT_ELBOW: 14,
  LEFT_WRIST: 15,
  RIGHT_WRIST: 16,
  LEFT_HIP: 23,
  RIGHT_HIP: 24,
};

const BODY_PART_LANDMARK_MAP = [
  { key: 'head_face', index: POSE_LANDMARK_INDICES.NOSE, weight: 0.20 },
  { key: 'left_shoulder', index: POSE_LANDMARK_INDICES.LEFT_SHOULDER, weight: 0.14 },
  { key: 'right_shoulder', index: POSE_LANDMARK_INDICES.RIGHT_SHOULDER, weight: 0.14 },
  { key: 'left_arm_elbow', index: POSE_LANDMARK_INDICES.LEFT_ELBOW, weight: 0.12 },
  { key: 'right_arm_elbow', index: POSE_LANDMARK_INDICES.RIGHT_ELBOW, weight: 0.12 },
  { key: 'left_hand_wrist', index: POSE_LANDMARK_INDICES.LEFT_WRIST, weight: 0.14 },
  { key: 'right_hand_wrist', index: POSE_LANDMARK_INDICES.RIGHT_WRIST, weight: 0.14 },
];

const BODY_PART_MESSAGES = {
  head_face:
    'Your head and face are no longer clearly visible — please stay centered in front of the camera.',
  left_arm_hand:
    'Left arm and hand are no longer visible — please keep both arms and wrists inside the camera view.',
  right_arm_hand:
    'Right arm and hand are no longer visible — please bring your right arm back above the desk.',
  both_arms_hands:
    'Both arms and hands are out of sight — please place both hands visibly on your workspace.',
  upper_body:
    'Your upper body / shoulders are no longer centered in view — please reposition in front of the webcam.',
};

// Minimal valid 1×1 neutral slate JPEG fallback for pure headless Node environments without Canvas DOM
const MINIMAL_FALLBACK_JPEG_DATA_URL =
  'data:image/jpeg;base64,/9j/4AAQSkZJRgABAQEASABIAAD/2wBDAP//////////////////////////////////////////////////////////////////////////////////////wgALCAABAAEBAREA/8QAFBABAAAAAAAAAAAAAAAAAAAAAP/aAAgBAQABPxA=';

function isPointFinite(pt) {
  return Boolean(pt && Number.isFinite(pt.x) && Number.isFinite(pt.y));
}

function getLandmarkVisibility(pt) {
  if (!isPointFinite(pt)) return 0;
  if (Number.isFinite(pt.visibility)) return clamp(pt.visibility, 0, 1);
  if (Number.isFinite(pt.presence)) return clamp(pt.presence, 0, 1);
  return 1;
}

function isPointInBounds(pt, bounds) {
  if (!isPointFinite(pt)) return false;
  return (
    pt.x >= bounds.minX &&
    pt.x <= bounds.maxX &&
    pt.y >= bounds.minY &&
    pt.y <= bounds.maxY
  );
}

export const SMOOTHED_POSE_JOINT_INDICES = [
  POSE_LANDMARK_INDICES.NOSE,
  POSE_LANDMARK_INDICES.LEFT_SHOULDER,
  POSE_LANDMARK_INDICES.RIGHT_SHOULDER,
  POSE_LANDMARK_INDICES.LEFT_ELBOW,
  POSE_LANDMARK_INDICES.RIGHT_ELBOW,
  POSE_LANDMARK_INDICES.LEFT_WRIST,
  POSE_LANDMARK_INDICES.RIGHT_WRIST,
];

/**
 * One-Euro Adaptive Low-Pass Filter (Casiez, Roussel & Vogel, CHI 2012).
 * Suppresses high-frequency webcam/landmark jitter when stationary while adapting its
 * cutoff frequency linearly with signal velocity so fast intentional head/arm movements
 * are tracked with near-zero lag:
 *   tau = 1 / (2 * PI * fc)
 *   alpha(dt, fc) = 1 / (1 + tau / dt)
 *   fc = minCutoff + beta * |dx_hat|
 */
export class OneEuroFilter {
  constructor(optionsOrMinCutoff = {}, betaArg, dCutoffArg, freqArg) {
    const opts =
      optionsOrMinCutoff && typeof optionsOrMinCutoff === 'object'
        ? optionsOrMinCutoff
        : {
            minCutoff: optionsOrMinCutoff,
            beta: betaArg,
            dCutoff: dCutoffArg,
            freq: freqArg,
          };

    const parsedMinCutoff = Number(opts.minCutoff);
    const parsedBeta = Number(opts.beta);
    const parsedDCutoff = Number(opts.dCutoff);
    const parsedFreq = Number(opts.freq);

    this.minCutoff =
      Number.isFinite(parsedMinCutoff) && parsedMinCutoff > 0 ? parsedMinCutoff : 1.0;
    this.beta = Number.isFinite(parsedBeta) && parsedBeta >= 0 ? parsedBeta : 0.007;
    this.dCutoff = Number.isFinite(parsedDCutoff) && parsedDCutoff > 0 ? parsedDCutoff : 1.0;
    this.defaultFreq = Number.isFinite(parsedFreq) && parsedFreq > 0 ? parsedFreq : 30;

    this.reset();
  }

  static computeAlpha(dt, cutoff) {
    const safeDt = Math.max(1e-6, dt);
    const safeCutoff = Math.max(1e-6, cutoff);
    const tau = 1.0 / (2.0 * Math.PI * safeCutoff);
    return 1.0 / (1.0 + tau / safeDt);
  }

  reset() {
    this._initialized = false;
    this._xHat = null;
    this._dxHat = 0;
    this._lastTimestamp = null;
    this._lastCutoff = this.minCutoff;
  }

  get lastValue() {
    return this._xHat;
  }

  get lastCutoff() {
    return this._lastCutoff;
  }

  filter(value, timestampSec = undefined) {
    const x = Number(value);
    if (!Number.isFinite(x)) {
      return this._xHat ?? 0;
    }

    const hasTs =
      timestampSec !== undefined &&
      timestampSec !== null &&
      Number.isFinite(Number(timestampSec));
    const ts = hasTs ? Number(timestampSec) : null;

    if (!this._initialized) {
      this._initialized = true;
      this._xHat = x;
      this._dxHat = 0;
      this._lastTimestamp = ts;
      this._lastCutoff = this.minCutoff;
      return x;
    }

    let dt;
    if (ts !== null && this._lastTimestamp !== null) {
      dt = ts - this._lastTimestamp;
      if (dt <= 0) {
        return this._xHat;
      }
      this._lastTimestamp = ts;
    } else {
      dt = 1.0 / this.defaultFreq;
      if (ts !== null) {
        this._lastTimestamp = ts;
      }
    }

    // Estimate smoothed derivative dx_hat using previous filtered estimate (CHI 2012 Algorithm 1)
    const dx = (x - this._xHat) / dt;
    const alphaD = OneEuroFilter.computeAlpha(dt, this.dCutoff);
    this._dxHat = alphaD * dx + (1.0 - alphaD) * this._dxHat;

    // Adaptive cutoff frequency: fc = minCutoff + beta * |dx_hat|
    const fc = this.minCutoff + this.beta * Math.abs(this._dxHat);
    this._lastCutoff = fc;

    // Velocity-adapted exponential smoothing
    const alpha = OneEuroFilter.computeAlpha(dt, fc);
    this._xHat = alpha * x + (1.0 - alpha) * this._xHat;
    return this._xHat;
  }
}

/**
 * Kinematic One-Euro Smoother for Head Pose (yaw/pitch/roll), Gaze (x/y),
 * and key 33-point Upper-Body Pose Joints (0, 11, 12, 13, 14, 15, 16 x & y).
 * Eliminates high-frequency landmark/head-angle jitter without lagging fast intentional
 * movements (Haider et al. 2025; Fora Soft 2026).
 */
export class PoseAndHeadSmoother {
  constructor(options = {}) {
    const headOpts = {
      minCutoff: 0.8,
      beta: 0.04,
      dCutoff: 1.0,
      freq: 15,
      ...(options.head || {}),
    };
    const gazeOpts = {
      minCutoff: 0.9,
      beta: 2.0,
      dCutoff: 1.0,
      freq: 15,
      ...(options.gaze || {}),
    };
    const poseOpts = {
      minCutoff: 0.8,
      beta: 4.0,
      dCutoff: 1.0,
      freq: 10,
      ...(options.pose || {}),
    };

    this.jointIndices = Array.isArray(options.jointIndices)
      ? [...options.jointIndices]
      : [...SMOOTHED_POSE_JOINT_INDICES];

    this.headYaw = new OneEuroFilter(headOpts);
    this.headPitch = new OneEuroFilter(headOpts);
    this.headRoll = new OneEuroFilter(headOpts);
    this.gazeX = new OneEuroFilter(gazeOpts);
    this.gazeY = new OneEuroFilter(gazeOpts);

    this.poseJoints = {};
    for (const idx of this.jointIndices) {
      this.poseJoints[idx] = {
        x: new OneEuroFilter(poseOpts),
        y: new OneEuroFilter(poseOpts),
      };
    }
  }

  smoothHeadPose(headPose, timestampSec = undefined) {
    if (!headPose || typeof headPose !== 'object') {
      return { yaw: 0, pitch: 0, roll: 0 };
    }
    const yaw = clamp(this.headYaw.filter(headPose.yaw ?? 0, timestampSec), -90, 90);
    const pitch = clamp(this.headPitch.filter(headPose.pitch ?? 0, timestampSec), -90, 90);
    const roll = clamp(this.headRoll.filter(headPose.roll ?? 0, timestampSec), -90, 90);
    return {
      yaw: Number(yaw.toFixed(2)),
      pitch: Number(pitch.toFixed(2)),
      roll: Number(roll.toFixed(2)),
    };
  }

  smoothGaze(gaze, timestampSec = undefined) {
    if (!gaze || typeof gaze !== 'object') {
      return { x: 0, y: 0 };
    }
    const x = clamp(this.gazeX.filter(gaze.x ?? 0, timestampSec), -1, 1);
    const y = clamp(this.gazeY.filter(gaze.y ?? 0, timestampSec), -1, 1);
    return {
      ...gaze,
      x: Number(x.toFixed(4)),
      y: Number(y.toFixed(4)),
    };
  }

  smoothPoseLandmarks(landmarks, timestampSec = undefined) {
    if (!Array.isArray(landmarks)) {
      return null;
    }
    const smoothed = landmarks.map((pt) => (pt && typeof pt === 'object' ? { ...pt } : pt));
    for (const idx of this.jointIndices) {
      const jointFilters = this.poseJoints[idx];
      if (!jointFilters || idx < 0 || idx >= smoothed.length) continue;
      const pt = smoothed[idx];
      if (!isPointFinite(pt)) {
        jointFilters.x.reset();
        jointFilters.y.reset();
        continue;
      }
      smoothed[idx] = {
        ...pt,
        x: jointFilters.x.filter(pt.x, timestampSec),
        y: jointFilters.y.filter(pt.y, timestampSec),
      };
    }
    return smoothed;
  }

  smoothFrame(
    { headPose = null, gaze = null, poseLandmarks = null } = {},
    timestampSec = undefined
  ) {
    return {
      headPose: headPose ? this.smoothHeadPose(headPose, timestampSec) : null,
      gaze: gaze ? this.smoothGaze(gaze, timestampSec) : null,
      poseLandmarks: poseLandmarks ? this.smoothPoseLandmarks(poseLandmarks, timestampSec) : null,
    };
  }

  resetHeadAndGaze() {
    this.headYaw.reset();
    this.headPitch.reset();
    this.headRoll.reset();
    this.gazeX.reset();
    this.gazeY.reset();
  }

  resetPose() {
    for (const idx of this.jointIndices) {
      const jointFilters = this.poseJoints[idx];
      if (jointFilters) {
        jointFilters.x.reset();
        jointFilters.y.reset();
      }
    }
  }

  reset() {
    this.resetHeadAndGaze();
    this.resetPose();
  }
}

/**
 * Pure, Node-testable Upper-Body & Arms Out-of-Sight Coaching/Warning State Machine (v6.0).
 * Tracks explicit upper-body zones from MediaPipe 33-point Pose landmarks (`0` nose, `11/12`
 * shoulders, `13/14` elbows, `15/16` wrists), cross-corroborated with `HandLandmarker` hands
 * and `FaceLandmarker` face count so visible hands are never falsely flagged missing.
 */
export class BodyPartVisibilityTracker {
  constructor(options = {}) {
    this.visibilityThreshold = options.visibilityThreshold ?? 0.42;
    this.bounds = {
      minX: options.minX ?? 0.02,
      maxX: options.maxX ?? 0.98,
      minY: options.minY ?? 0.02,
      maxY: options.maxY ?? 0.96,
    };
    this.coachingThresholdMs = Math.max(0, Number(options.coachingThresholdMs ?? 2500));
    this.warningThresholdMs = Math.max(
      this.coachingThresholdMs,
      Number(options.warningThresholdMs ?? 6000)
    );
    this.shoulderTiltThresholdDeg = Number(options.shoulderTiltThresholdDeg ?? 26);
    this.torsoDropThresholdY = Number(options.torsoDropThresholdY ?? 0.84);

    this.reset();
  }

  reset() {
    this.missingSince = {
      head_face: null,
      left_shoulder: null,
      right_shoulder: null,
      left_arm_elbow: null,
      right_arm_elbow: null,
      left_hand_wrist: null,
      right_hand_wrist: null,
    };
    this._lastTimestamp = 0;
  }

  createDefaultVisibilityMap(faceVisible = false) {
    const map = {};
    for (const part of BODY_PART_LANDMARK_MAP) {
      const visible = part.key === 'head_face' ? Boolean(faceVisible) : true;
      map[part.key] = {
        visible,
        visibility: visible ? 1 : 0,
        inFrame: visible,
        corroboratedBy: visible && part.key === 'head_face' ? 'face_landmarker' : null,
        missingMs: 0,
        tier: 'ok',
        point: null,
      };
    }
    return map;
  }

  _tierForDuration(ms) {
    if (ms >= this.warningThresholdMs) return 'warning';
    if (ms >= this.coachingThresholdMs) return 'coaching';
    return null;
  }

  _extractHandObservations(hands) {
    const observations = [];
    if (!hands) return observations;

    if (Array.isArray(hands)) {
      for (const h of hands) {
        if (Array.isArray(h) && isPointFinite(h[0])) {
          observations.push({ point: h[0], handedness: null });
        } else if (h && isPointFinite(h.wrist)) {
          observations.push({ point: h.wrist, handedness: h.handedness || h.side || null });
        } else if (isPointFinite(h)) {
          observations.push({ point: h, handedness: h.handedness || h.side || null });
        }
      }
      return observations;
    }

    if (typeof hands === 'object' && Array.isArray(hands.landmarks)) {
      const handednesses = Array.isArray(hands.handedness) ? hands.handedness : [];
      for (let i = 0; i < hands.landmarks.length; i += 1) {
        const lm = hands.landmarks[i];
        if (Array.isArray(lm) && isPointFinite(lm[0])) {
          observations.push({ point: lm[0], handedness: handednesses[i] || null });
        } else if (lm && isPointFinite(lm.wrist)) {
          observations.push({ point: lm.wrist, handedness: lm.handedness || handednesses[i] || null });
        }
      }
    }
    return observations;
  }

  _resolveHandSide(obs, poseLandmarks) {
    const pt = obs.point;
    const hasPose = Array.isArray(poseLandmarks) && poseLandmarks.length >= 17;
    if (hasPose) {
      const lShoulder = poseLandmarks[POSE_LANDMARK_INDICES.LEFT_SHOULDER];
      const rShoulder = poseLandmarks[POSE_LANDMARK_INDICES.RIGHT_SHOULDER];
      const lElbow = poseLandmarks[POSE_LANDMARK_INDICES.LEFT_ELBOW];
      const rElbow = poseLandmarks[POSE_LANDMARK_INDICES.RIGHT_ELBOW];
      const lWrist = poseLandmarks[POSE_LANDMARK_INDICES.LEFT_WRIST];
      const rWrist = poseLandmarks[POSE_LANDMARK_INDICES.RIGHT_WRIST];

      const pickAnchor = (w, e, s) => {
        if (isPointFinite(w) && isPointInBounds(w, { minX: -0.1, maxX: 1.1, minY: -0.1, maxY: 1.1 })) {
          return w;
        }
        if (isPointFinite(e)) return e;
        if (isPointFinite(s)) return s;
        return null;
      };

      const leftAnchor = pickAnchor(lWrist, lElbow, lShoulder);
      const rightAnchor = pickAnchor(rWrist, rElbow, rShoulder);

      if (leftAnchor && rightAnchor) {
        const dLeft = dist2D(pt, leftAnchor);
        const dRight = dist2D(pt, rightAnchor);
        if (Math.abs(dLeft - dRight) > 0.04) {
          return dLeft < dRight ? 'left' : 'right';
        }
      }

      if (isPointFinite(lShoulder) && isPointFinite(rShoulder)) {
        const midX = (lShoulder.x + rShoulder.x) * 0.5;
        const leftIsGreaterX = lShoulder.x >= rShoulder.x;
        if (pt.x >= midX) return leftIsGreaterX ? 'left' : 'right';
        return leftIsGreaterX ? 'right' : 'left';
      }
    }

    if (typeof obs.handedness === 'string') {
      const lower = obs.handedness.toLowerCase();
      if (lower.includes('left')) return 'left';
      if (lower.includes('right')) return 'right';
    }

    return pt.x >= 0.5 ? 'left' : 'right';
  }

  _corroborateHands({
    poseLandmarks,
    poseLeftWristVisible,
    poseRightWristVisible,
    leftWristRawVis,
    rightWristRawVis,
    leftElbowVisible,
    rightElbowVisible,
    handCount,
    hands,
  }) {
    const observations = this._extractHandObservations(hands);
    const declaredCount = Math.max(
      Number.isFinite(Number(handCount)) ? Number(handCount) : 0,
      Number.isFinite(Number(hands?.count)) ? Number(hands.count) : 0,
      observations.length
    );

    if (declaredCount <= 0) {
      return { left: false, right: false };
    }

    // Two hands clearly seen by HandLandmarker corroborate both wrists
    if (declaredCount >= 2) {
      return { left: true, right: true };
    }

    // Exactly 1 hand detected: use landmark geometry when available
    if (observations.length >= 1) {
      const side = this._resolveHandSide(observations[0], poseLandmarks);
      return {
        left: side === 'left',
        right: side === 'right',
      };
    }

    // Scalar handCount === 1 without landmark coordinates:
    // If one pose wrist is already visible, that single detected hand accounts for it
    if (poseLeftWristVisible && !poseRightWristVisible) {
      return { left: true, right: false };
    }
    if (poseRightWristVisible && !poseLeftWristVisible) {
      return { left: false, right: true };
    }
    if (poseLeftWristVisible && poseRightWristVisible) {
      return { left: true, right: true };
    }

    // Neither pose wrist passed threshold: corroborate the side most likely visible
    if (leftElbowVisible && !rightElbowVisible) return { left: true, right: false };
    if (rightElbowVisible && !leftElbowVisible) return { left: false, right: true };
    if (leftWristRawVis > rightWristRawVis) return { left: true, right: false };
    return { left: false, right: true };
  }

  evaluate({
    poseLandmarks = null,
    handCount = 0,
    hands = null,
    faceCount = 0,
    timestamp = Date.now(),
  } = {}) {
    const ts = Number.isFinite(Number(timestamp)) ? Number(timestamp) : Date.now();
    this._lastTimestamp = ts;

    const detected = Array.isArray(poseLandmarks) && poseLandmarks.length >= 17;

    // 1. Raw per-part pose assessment
    const rawEval = {};
    for (const part of BODY_PART_LANDMARK_MAP) {
      const pt = detected ? poseLandmarks[part.index] : null;
      const vis = getLandmarkVisibility(pt);
      const inFrame = isPointInBounds(pt, this.bounds);
      const poseVisible = Boolean(pt && vis >= this.visibilityThreshold && inFrame);
      rawEval[part.key] = {
        pt,
        vis,
        inFrame,
        poseVisible,
      };
    }

    // 2. Cross-corroborate hands with HandLandmarker & head with FaceLandmarker
    const handCorrob = this._corroborateHands({
      poseLandmarks,
      poseLeftWristVisible: rawEval.left_hand_wrist.poseVisible,
      poseRightWristVisible: rawEval.right_hand_wrist.poseVisible,
      leftWristRawVis: rawEval.left_hand_wrist.vis,
      rightWristRawVis: rawEval.right_hand_wrist.vis,
      leftElbowVisible: rawEval.left_arm_elbow.poseVisible,
      rightElbowVisible: rawEval.right_arm_elbow.poseVisible,
      handCount,
      hands,
    });

    const visibilityMap = {};
    const missingParts = [];
    const missingMsMap = {};
    let weightedVisibilitySum = 0;

    for (const part of BODY_PART_LANDMARK_MAP) {
      const raw = rawEval[part.key];
      let visible = raw.poseVisible;
      let corroboratedBy = raw.poseVisible ? 'pose' : null;
      let effectiveVis = raw.vis;
      let effectiveInFrame = raw.inFrame;

      if (!visible && part.key === 'head_face' && Number(faceCount) > 0) {
        visible = true;
        corroboratedBy = 'face_landmarker';
        effectiveVis = Math.max(effectiveVis, 0.85);
        effectiveInFrame = true;
      } else if (!visible && part.key === 'left_hand_wrist' && handCorrob.left) {
        visible = true;
        corroboratedBy = 'hand_landmarker';
        effectiveVis = Math.max(effectiveVis, 0.85);
        effectiveInFrame = true;
      } else if (!visible && part.key === 'right_hand_wrist' && handCorrob.right) {
        visible = true;
        corroboratedBy = 'hand_landmarker';
        effectiveVis = Math.max(effectiveVis, 0.85);
        effectiveInFrame = true;
      }

      // Temporal hysteresis tracking
      let missingMs = 0;
      if (visible) {
        this.missingSince[part.key] = null;
        weightedVisibilitySum += part.weight;
      } else {
        if (this.missingSince[part.key] === null) {
          this.missingSince[part.key] = ts;
        }
        missingMs = Math.max(0, Math.round(ts - this.missingSince[part.key]));
        missingParts.push(part.key);
      }

      missingMsMap[part.key] = missingMs;
      const tier = visible ? 'ok' : this._tierForDuration(missingMs) || 'tracking_gap';

      visibilityMap[part.key] = {
        visible,
        visibility: Number(clamp(effectiveVis, 0, 1).toFixed(3)),
        inFrame: effectiveInFrame,
        corroboratedBy,
        missingMs,
        tier,
        point: isPointFinite(raw.pt)
          ? { x: Number(raw.pt.x.toFixed(4)), y: Number(raw.pt.y.toFixed(4)) }
          : null,
      };
    }

    // 3. Build grouped, non-duplicative coaching / formal warnings (only for currently missing parts!)
    const activeWarnings = [];
    const tierForPart = (key) =>
      visibilityMap[key].visible ? null : this._tierForDuration(missingMsMap[key]);

    const headTier = tierForPart('head_face');
    if (headTier) {
      activeWarnings.push({
        code: 'head_face_missing',
        part: 'head_face',
        tier: headTier,
        message: BODY_PART_MESSAGES.head_face,
        missingMs: missingMsMap.head_face,
      });
    }

    const leftShoulderTier = tierForPart('left_shoulder');
    const rightShoulderTier = tierForPart('right_shoulder');
    const leftShoulderMs = visibilityMap.left_shoulder.visible ? 0 : missingMsMap.left_shoulder;
    const rightShoulderMs = visibilityMap.right_shoulder.visible ? 0 : missingMsMap.right_shoulder;
    const torsoMissingMs = Math.max(leftShoulderMs, rightShoulderMs);
    const torsoTier =
      leftShoulderTier || rightShoulderTier ? this._tierForDuration(torsoMissingMs) : null;
    if (torsoTier) {
      const bothShouldersOut = Boolean(leftShoulderTier && rightShoulderTier);
      activeWarnings.push({
        code: 'upper_body_out_of_frame',
        part: bothShouldersOut
          ? 'upper_body'
          : leftShoulderTier
          ? 'left_shoulder'
          : 'right_shoulder',
        tier: torsoTier,
        message: BODY_PART_MESSAGES.upper_body,
        missingMs: torsoMissingMs,
      });
    }

    const leftElbowTier = tierForPart('left_arm_elbow');
    const leftWristTier = tierForPart('left_hand_wrist');
    const rightElbowTier = tierForPart('right_arm_elbow');
    const rightWristTier = tierForPart('right_hand_wrist');

    const leftLimbMs = Math.max(
      visibilityMap.left_arm_elbow.visible ? 0 : missingMsMap.left_arm_elbow,
      visibilityMap.left_hand_wrist.visible ? 0 : missingMsMap.left_hand_wrist
    );
    const rightLimbMs = Math.max(
      visibilityMap.right_arm_elbow.visible ? 0 : missingMsMap.right_arm_elbow,
      visibilityMap.right_hand_wrist.visible ? 0 : missingMsMap.right_hand_wrist
    );
    const leftLimbTier =
      leftElbowTier || leftWristTier ? this._tierForDuration(leftLimbMs) : null;
    const rightLimbTier =
      rightElbowTier || rightWristTier ? this._tierForDuration(rightLimbMs) : null;

    if (leftLimbTier && rightLimbTier) {
      const combinedMs = Math.max(leftLimbMs, rightLimbMs);
      activeWarnings.push({
        code: 'both_arms_hands_missing',
        part: 'both_arms_hands',
        tier: this._tierForDuration(combinedMs),
        message: BODY_PART_MESSAGES.both_arms_hands,
        missingMs: combinedMs,
      });
    } else if (leftLimbTier) {
      const bothLeftOut = Boolean(leftElbowTier && leftWristTier);
      activeWarnings.push({
        code: 'left_arm_hand_missing',
        part: bothLeftOut
          ? 'left_arm_hand'
          : leftWristTier
          ? 'left_hand_wrist'
          : 'left_arm_elbow',
        tier: leftLimbTier,
        message: BODY_PART_MESSAGES.left_arm_hand,
        missingMs: leftLimbMs,
      });
    } else if (rightLimbTier) {
      const bothRightOut = Boolean(rightElbowTier && rightWristTier);
      activeWarnings.push({
        code: 'right_arm_hand_missing',
        part: bothRightOut
          ? 'right_arm_hand'
          : rightWristTier
          ? 'right_hand_wrist'
          : 'right_arm_elbow',
        tier: rightLimbTier,
        message: BODY_PART_MESSAGES.right_arm_hand,
        missingMs: rightLimbMs,
      });
    }

    // Prioritize formal warnings ahead of coaching nudges, then longest duration
    activeWarnings.sort((a, b) => {
      const rank = (t) => (t === 'warning' ? 2 : t === 'coaching' ? 1 : 0);
      const dr = rank(b.tier) - rank(a.tier);
      return dr !== 0 ? dr : b.missingMs - a.missingMs;
    });

    // 4. Posture anomaly: shoulder tilt > 26°, severe torso drop, severe lateral lean, or hunch
    let shoulderTiltDeg = 0;
    let postureAnomaly = false;
    const lShoulder = rawEval.left_shoulder.pt;
    const rShoulder = rawEval.right_shoulder.pt;
    const nosePt = rawEval.head_face.pt;

    if (
      visibilityMap.left_shoulder.visible &&
      visibilityMap.right_shoulder.visible &&
      isPointFinite(lShoulder) &&
      isPointFinite(rShoulder)
    ) {
      const dx = Math.abs(lShoulder.x - rShoulder.x);
      const dy = lShoulder.y - rShoulder.y;
      if (dx > 0.03) {
        shoulderTiltDeg = Number(((Math.atan2(Math.abs(dy), dx) * 180) / Math.PI).toFixed(1));
      }
      const shoulderMidX = (lShoulder.x + rShoulder.x) * 0.5;
      const shoulderMidY = (lShoulder.y + rShoulder.y) * 0.5;
      const torsoDropped = shoulderMidY > this.torsoDropThresholdY;
      const severeLateralLean = shoulderMidX < 0.16 || shoulderMidX > 0.84;
      const severeSlouch = Boolean(
        visibilityMap.head_face.visible && isPointFinite(nosePt) && nosePt.y > shoulderMidY - 0.02
      );
      postureAnomaly = Boolean(
        shoulderTiltDeg > this.shoulderTiltThresholdDeg ||
          torsoDropped ||
          severeLateralLean ||
          severeSlouch
      );
    } else if (torsoTier) {
      postureAnomaly = true;
    }

    const bodyVisibilityScore = Number(clamp(weightedVisibilitySum, 0, 1).toFixed(3));

    return {
      detected,
      visibilityMap,
      missingParts,
      activeWarnings,
      postureAnomaly,
      bodyVisibilityScore,
      shoulderTiltDeg,
    };
  }
}

const PERFORMANCE_TIER_CONFIGS = [
  {
    tier: 'FULL_FIDELITY',
    handStride: 2,
    poseStride: 2,
    objectStride: 3,
    biometricIntervalMs: 5000,
    targetFps: 10,
  },
  {
    tier: 'BALANCED',
    handStride: 3,
    poseStride: 3,
    objectStride: 5,
    biometricIntervalMs: 8000,
    targetFps: 6,
  },
  {
    tier: 'LOW_POWER_EDGE',
    handStride: 5,
    poseStride: 5,
    objectStride: 8,
    biometricIntervalMs: 12000,
    targetFps: 4,
  },
  {
    tier: 'SURVIVAL_FALLBACK',
    handStride: 8,
    poseStride: 8,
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
      poseStride: cfg.poseStride,
      objectStride: cfg.objectStride,
      biometricIntervalMs: cfg.biometricIntervalMs,
      targetFps: cfg.targetFps,
    };
  }
}

export class VisionProctoringEngine {
  constructor(options = {}) {
    this.enableHands = options.enableHands ?? true;
    this.enablePose = options.enablePose ?? true;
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
    this.poseLandmarker = null;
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
      poseLandmarker: null,
      objectDetector: null,
    };

    // Adaptive thermal/latency governor, gaze calibration (v3.0), upper-body visibility tracker (v6.0),
    // and One-Euro adaptive kinematic smoother (Haider et al. 2025; Fora Soft 2026)
    this.governor = new PerformanceGovernor(options.governor || {});
    this.gazeBaseline = null;
    this.bodyTracker = new BodyPartVisibilityTracker(options.bodyTracker || {});
    this.kinematicSmoother = new PoseAndHeadSmoother(
      options.kinematicSmoother || options.smoother || {}
    );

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
      handedness: [],
    };
    this._cachedPoseLandmarks = null;
    this._cachedPose = this._defaultPoseResult(0);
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
          const {
            FilesetResolver,
            FaceLandmarker,
            HandLandmarker,
            PoseLandmarker,
            ObjectDetector,
          } = vision;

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

          if (this.enablePose && PoseLandmarker) {
            mpTasks.push(
              createLocalFirst(
                'poseLandmarker',
                (fs, cfg) => PoseLandmarker.createFromOptions(fs, cfg),
                {
                  baseOptions: { modelAssetPath: urls.poseLandmarker },
                  runningMode: 'VIDEO',
                  numPoses: 1,
                  minPoseDetectionConfidence: 0.45,
                  minPosePresenceConfidence: 0.45,
                  minTrackingConfidence: 0.45,
                  outputSegmentationMasks: false,
                }
              )
                .then((inst) => {
                  this.poseLandmarker = inst;
                })
                .catch((e) =>
                  this.initWarnings.push(`PoseLandmarker unavailable: ${e?.message || e}`)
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

    const hasMediaPipe = Boolean(
      this.faceLandmarker || this.handLandmarker || this.poseLandmarker || this.objectDetector
    );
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
      poseLandmarker: Boolean(this.poseLandmarker),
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
        poseLandmarker: {
          loaded: Boolean(this.poseLandmarker),
          source: this._modelSources.poseLandmarker,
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
        poseLandmarker: models.poseLandmarker,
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
      kinematicSmoothing: true,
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
      poseLandmarker: Boolean(this.poseLandmarker),
      yoloxNano: Boolean(this.yoloxDetector.ready),
      efficientDet: Boolean(this.objectDetector),
      faceXNano: Boolean(this.faceXVerifier.ready),
      miniFasNetV2: Boolean(this.miniFasNet.ready),
    };
  }

  _defaultPoseResult(faceCount = 0) {
    return {
      detected: false,
      landmarks: null,
      visibilityMap: this.bodyTracker.createDefaultVisibilityMap(faceCount > 0),
      missingParts: [],
      activeWarnings: [],
      postureAnomaly: false,
      bodyVisibilityScore: faceCount > 0 ? 1 : 0,
      shoulderTiltDeg: 0,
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
    const frameTsSec = frameTs / 1000;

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
        this.poseLandmarker ||
        this.objectDetector ||
        this.yoloxDetector.ready ||
        this.yoloDetector.ready ||
        this.faceXVerifier.ready ||
        this.miniFasNet.ready
    );

    // Pure offline canvas fallback when no MediaPipe or ONNX vision models are loaded
    if (!anyNeuralModelReady) {
      return this._buildCanvasFallbackResult(pixelStats, t0, lighting, frameTsSec);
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
          const smoothedHeadPose = this.kinematicSmoother.smoothHeadPose(rawHeadPose, frameTsSec);

          // Blendshapes for accurate gaze & jaw/lip articulation
          const blendCats = faceRes.faceBlendshapes?.[0]?.categories || [];
          const bs = {};
          for (const cat of blendCats) {
            bs[cat.categoryName] = cat.score;
          }

          rawGaze = this._computeRawGaze(bs, primaryFaceLandmarks, rawHeadPose);
          const smoothedGaze = this.kinematicSmoother.smoothGaze(rawGaze, frameTsSec);
          const calibrated = this._applyGazeCalibration(smoothedHeadPose, smoothedGaze, {
            facePresent: true,
          });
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
        } else {
          this.kinematicSmoother.resetHeadAndGaze();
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

    // 2b. Upper-Body Pose Landmarker & Out-of-Sight Coaching State Machine — governor-controlled stride
    const now = Date.now();
    const poseStride = perfProfile.poseStride || handStride || 2;
    if (this.poseLandmarker && (this._frameCounter === 1 || this._frameCounter % poseStride === 0)) {
      const rawPoseLandmarks = this._detectPose(videoEl, frameTs);
      if (rawPoseLandmarks) {
        this._cachedPoseLandmarks = this.kinematicSmoother.smoothPoseLandmarks(
          rawPoseLandmarks,
          frameTsSec
        );
      } else {
        this._cachedPoseLandmarks = null;
        this.kinematicSmoother.resetPose();
      }
    }
    let pose;
    if (this.poseLandmarker) {
      const evalPose = this.bodyTracker.evaluate({
        poseLandmarks: this._cachedPoseLandmarks,
        handCount: hands.count,
        hands,
        faceCount,
        timestamp: now,
      });
      pose = {
        ...evalPose,
        landmarks: this._cachedPoseLandmarks,
      };
      this._cachedPose = pose;
    } else {
      pose = this._defaultPoseResult(faceCount);
      this._cachedPose = pose;
    }

    // 3. YOLOX-Nano / Object Detection — governor-controlled adaptive stride (default every 3rd frame)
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
      smoothingApplied: true,
      mouthOpenRatio,
      lipsMoving,
      faceDescriptor,
      identityDrift,
      liveness,
      biometric,
      lighting,
      hands,
      pose,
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
      handedness: [],
    };
    if (!this.handLandmarker) return result;

    try {
      const handRes = this.handLandmarker.detectForVideo(videoEl, frameTs);
      const handsList = handRes?.landmarks || [];
      result.count = handsList.length;
      result.landmarks = handsList;
      result.handedness = (handRes?.handednesses || []).map(
        (h) => h?.[0]?.categoryName || h?.[0]?.displayName || null
      );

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

  _detectPose(videoEl, frameTs) {
    if (!this.poseLandmarker) return null;
    try {
      const poseRes = this.poseLandmarker.detectForVideo(videoEl, frameTs);
      const firstPose = poseRes?.landmarks?.[0] || null;
      const copied = Array.isArray(firstPose)
        ? firstPose.map((pt) => ({
            x: pt.x,
            y: pt.y,
            z: pt.z ?? 0,
            visibility: pt.visibility ?? pt.presence ?? 1,
          }))
        : null;
      if (poseRes && typeof poseRes.close === 'function') {
        try {
          poseRes.close();
        } catch {
          // Ignore mask release error
        }
      }
      return copied;
    } catch {
      return null;
    }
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
    if (typeof document === 'undefined' || typeof document.createElement !== 'function') {
      return {
        brightness: 128,
        motionScore: 0,
        skinRatio: 0.1,
        skinCenterX: 0.5,
        skinCenterY: 0.5,
      };
    }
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

  _buildCanvasFallbackResult(stats, t0, lighting = null, frameTsSec = null) {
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
    const smoothedHeadPose = facePresent
      ? this.kinematicSmoother.smoothHeadPose(rawHeadPose, frameTsSec ?? undefined)
      : rawHeadPose;
    const smoothedGaze = facePresent
      ? this.kinematicSmoother.smoothGaze(rawGaze, frameTsSec ?? undefined)
      : rawGaze;
    if (!facePresent) {
      this.kinematicSmoother.resetHeadAndGaze();
    }
    const calibrated = this._applyGazeCalibration(smoothedHeadPose, smoothedGaze, { facePresent });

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
      smoothingApplied: true,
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
        handedness: [],
      },
      pose: this._defaultPoseResult(facePresent ? 1 : 0),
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
      smoothingApplied: false,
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
      hands: {
        count: 0,
        nearEarOrFace: false,
        holdingObjectZone: false,
        offDesk: false,
        landmarks: [],
        handedness: [],
      },
      pose: this._defaultPoseResult(0),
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
   * including upper-body skeletal lines (forest emerald when visible, amber/crimson dashed
   * indicators + missing-limb callout banner when out of sight), MiniFASNet liveness tag,
   * FaceX match %, HOI highlight, and low-light indicator.
   */
  drawOverlay(canvas, result, { clear = true } = {}) {
    if (!canvas || !result) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const w = canvas.width;
    const h = canvas.height;
    if (clear) {
      ctx.clearRect(0, 0, w, h);
    }

    const isSpoofAlert = result.liveness && result.liveness.isReal === false;
    const isIdDrift =
      result.biometric && result.biometric.enrolled && result.biometric.matched === false;

    // 0. Upper-body pose skeleton (v6.0): shoulder-to-shoulder, shoulder-to-elbow, elbow-to-wrist
    const pose = result.pose;
    const poseLm = pose?.landmarks;
    const vMap = pose?.visibilityMap || null;
    const topPoseWarning = pose?.activeWarnings?.[0] || null;
    const hasFormalPoseWarning = Boolean(
      pose?.activeWarnings?.some((warn) => warn.tier === 'warning')
    );

    if (pose && (pose.detected || poseLm?.length >= 17 || pose.activeWarnings?.length)) {
      const bones = [
        {
          aIdx: POSE_LANDMARK_INDICES.LEFT_SHOULDER,
          bIdx: POSE_LANDMARK_INDICES.RIGHT_SHOULDER,
          aKey: 'left_shoulder',
          bKey: 'right_shoulder',
        },
        {
          aIdx: POSE_LANDMARK_INDICES.LEFT_SHOULDER,
          bIdx: POSE_LANDMARK_INDICES.LEFT_ELBOW,
          aKey: 'left_shoulder',
          bKey: 'left_arm_elbow',
        },
        {
          aIdx: POSE_LANDMARK_INDICES.LEFT_ELBOW,
          bIdx: POSE_LANDMARK_INDICES.LEFT_WRIST,
          aKey: 'left_arm_elbow',
          bKey: 'left_hand_wrist',
        },
        {
          aIdx: POSE_LANDMARK_INDICES.RIGHT_SHOULDER,
          bIdx: POSE_LANDMARK_INDICES.RIGHT_ELBOW,
          aKey: 'right_shoulder',
          bKey: 'right_arm_elbow',
        },
        {
          aIdx: POSE_LANDMARK_INDICES.RIGHT_ELBOW,
          bIdx: POSE_LANDMARK_INDICES.RIGHT_WRIST,
          aKey: 'right_arm_elbow',
          bKey: 'right_hand_wrist',
        },
      ];

      const getJoint = (idx, key) => {
        const pt = poseLm?.[idx] || vMap?.[key]?.point || null;
        const visEntry = vMap?.[key];
        const visible = visEntry ? Boolean(visEntry.visible) : Boolean(isPointFinite(pt));
        const tier = visEntry?.tier || (visible ? 'ok' : 'tracking_gap');
        return { pt, visible, tier };
      };

      const lSh = getJoint(POSE_LANDMARK_INDICES.LEFT_SHOULDER, 'left_shoulder');
      const rSh = getJoint(POSE_LANDMARK_INDICES.RIGHT_SHOULDER, 'right_shoulder');
      const shoulderMidX =
        isPointFinite(lSh.pt) && isPointFinite(rSh.pt) ? (lSh.pt.x + rSh.pt.x) * 0.5 : 0.5;

      for (const bone of bones) {
        const a = getJoint(bone.aIdx, bone.aKey);
        const b = getJoint(bone.bIdx, bone.bKey);

        if (a.visible && b.visible && isPointFinite(a.pt) && isPointFinite(b.pt)) {
          ctx.save();
          ctx.strokeStyle = 'rgba(16, 185, 129, 0.90)'; // Forest emerald
          ctx.lineWidth = 2.4;
          ctx.lineCap = 'round';
          ctx.beginPath();
          ctx.moveTo(a.pt.x * w, a.pt.y * h);
          ctx.lineTo(b.pt.x * w, b.pt.y * h);
          ctx.stroke();
          ctx.restore();
        } else if (a.visible && !b.visible && isPointFinite(a.pt)) {
          // Dashed amber/crimson edge indicator showing where arm/hand exited view
          const isWarn = b.tier === 'warning' || hasFormalPoseWarning;
          const dashColor = isWarn ? 'rgba(220, 38, 38, 0.92)' : 'rgba(217, 119, 6, 0.92)';

          let tx;
          let ty;
          if (isPointFinite(b.pt)) {
            tx = clamp(b.pt.x, 0.04, 0.96);
            ty = clamp(b.pt.y, 0.04, 0.94);
          } else {
            const outward = a.pt.x >= shoulderMidX ? 0.08 : -0.08;
            tx = clamp(a.pt.x + outward, 0.04, 0.96);
            ty = clamp(a.pt.y + 0.22, 0.04, 0.94);
          }

          ctx.save();
          ctx.setLineDash([5, 4]);
          ctx.strokeStyle = dashColor;
          ctx.lineWidth = 2.1;
          ctx.lineCap = 'round';
          ctx.beginPath();
          ctx.moveTo(a.pt.x * w, a.pt.y * h);
          ctx.lineTo(tx * w, ty * h);
          ctx.stroke();

          ctx.beginPath();
          ctx.arc(tx * w, ty * h, 5, 0, Math.PI * 2);
          ctx.stroke();
          ctx.restore();
        }
      }

      // Draw crisp forest-emerald joint markers for visible upper-body joints
      const jointSpecs = [
        { idx: POSE_LANDMARK_INDICES.LEFT_SHOULDER, key: 'left_shoulder' },
        { idx: POSE_LANDMARK_INDICES.RIGHT_SHOULDER, key: 'right_shoulder' },
        { idx: POSE_LANDMARK_INDICES.LEFT_ELBOW, key: 'left_arm_elbow' },
        { idx: POSE_LANDMARK_INDICES.RIGHT_ELBOW, key: 'right_arm_elbow' },
        { idx: POSE_LANDMARK_INDICES.LEFT_WRIST, key: 'left_hand_wrist' },
        { idx: POSE_LANDMARK_INDICES.RIGHT_WRIST, key: 'right_hand_wrist' },
      ];
      for (const j of jointSpecs) {
        const joint = getJoint(j.idx, j.key);
        if (joint.visible && isPointFinite(joint.pt)) {
          const jx = joint.pt.x * w;
          const jy = joint.pt.y * h;
          ctx.fillStyle = 'rgba(15, 23, 42, 0.8)';
          ctx.beginPath();
          ctx.arc(jx, jy, 4.2, 0, Math.PI * 2);
          ctx.fill();
          ctx.fillStyle = '#34d399';
          ctx.beginPath();
          ctx.arc(jx, jy, 2.7, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }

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
      : topPoseWarning
      ? `${topPoseWarning.tier === 'warning' ? 'LIMB ALERT' : 'LIMB COACH'}: ${topPoseWarning.part
          .replace(/_/g, ' ')
          .toUpperCase()}`
      : result.gaze?.lookingAway
      ? `GAZE: ${result.gaze.direction.toUpperCase()}`
      : `OK · YAW ${result.headPose?.yaw ?? 0}°`;

    ctx.font = '600 10px "JetBrains Mono", monospace';
    const badgeW = ctx.measureText(statusText).width + 14;
    ctx.fillStyle = 'rgba(15, 23, 42, 0.8)';
    ctx.fillRect(8, 8, badgeW, 18);
    ctx.fillStyle =
      !isSpoofAlert &&
      result.faceCount === 1 &&
      !result.objects?.length &&
      !hasFormalPoseWarning
        ? topPoseWarning
          ? '#fde68a'
          : '#99f6e4'
        : '#fca5a5';
    ctx.fillText(statusText, 15, 20);

    // 5. Biometric, Liveness (MiniFASNet), HOI, Pose & Lighting HUD pills (top-right stack)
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

    if (pose?.detected || topPoseWarning) {
      const visPct = Math.round((pose.bodyVisibilityScore ?? 1) * 100);
      if (topPoseWarning) {
        rightPills.push({
          text: `POSE ${visPct}% · ${topPoseWarning.tier === 'warning' ? 'ALERT' : 'COACH'}`,
          fg: topPoseWarning.tier === 'warning' ? '#fecaca' : '#fde68a',
          bg:
            topPoseWarning.tier === 'warning'
              ? 'rgba(153, 27, 27, 0.90)'
              : 'rgba(146, 64, 14, 0.88)',
        });
      } else if (pose.postureAnomaly) {
        rightPills.push({
          text: `POSTURE ${Math.round(pose.shoulderTiltDeg ?? 0)}°`,
          fg: '#fde68a',
          bg: 'rgba(146, 64, 14, 0.86)',
        });
      } else {
        rightPills.push({
          text: `POSE ${visPct}%`,
          fg: '#a7f3d0',
          bg: 'rgba(15, 23, 42, 0.78)',
        });
      }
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

    // 6. Compact missing-limb callout banner at bottom of frame
    if (topPoseWarning) {
      const isFormal = topPoseWarning.tier === 'warning';
      const prefix = isFormal ? 'WARNING · ' : 'COACHING · ';
      const secText = `${(topPoseWarning.missingMs / 1000).toFixed(1)}s`;
      const rawBanner = `${prefix}${topPoseWarning.message} (${secText})`;

      ctx.save();
      ctx.font = '600 9.5px "JetBrains Mono", monospace';
      const maxTextW = Math.max(80, w - 28);
      let bannerText = rawBanner;
      while (bannerText.length > 18 && ctx.measureText(bannerText).width > maxTextW) {
        bannerText = `${bannerText.slice(0, -4)}...`;
      }
      const bannerH = 22;
      const bannerW = Math.min(w - 16, ctx.measureText(bannerText).width + 16);
      const bx = Math.max(8, (w - bannerW) * 0.5);
      const by = Math.max(30, h - bannerH - 8);

      ctx.fillStyle = isFormal ? 'rgba(153, 27, 27, 0.92)' : 'rgba(146, 64, 14, 0.90)';
      ctx.fillRect(bx, by, bannerW, bannerH);
      ctx.strokeStyle = isFormal ? '#f87171' : '#fbbf24';
      ctx.lineWidth = 1.25;
      ctx.strokeRect(bx, by, bannerW, bannerH);
      ctx.fillStyle = isFormal ? '#fef2f2' : '#fffbeb';
      ctx.fillText(bannerText, bx + 8, by + 14.5);
      ctx.restore();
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

  /**
   * Captures an institutional forensic evidence snapshot (v6.0):
   * draws the live video frame onto an offscreen canvas (or generates a clean telemetry-stamped
   * evidence canvas fallback if `videoEl` is null/synthetic/unready), overlays AI bounding boxes
   * and upper-body limb skeleton via `drawOverlay`, stamps a dark institutional forensic footer
   * bar (`"VeritasProctor Evidence · <ISO timestamp> · <alertLabel>"`), and returns a JPEG data URL.
   */
  captureAnnotatedSnapshot(
    videoEl,
    result = null,
    { alertLabel = null, maxWidth = 480, quality = 0.70 } = {}
  ) {
    const safeQuality = clamp(Number(quality) || 0.70, 0.2, 0.95);
    const safeMaxW = Math.max(160, Number(maxWidth) || 480);
    const isoTimestamp = result?.timestamp || new Date().toISOString();
    const derivedLabel =
      alertLabel ||
      result?.pose?.activeWarnings?.[0]?.code ||
      result?.objects?.[0]?.label ||
      (result?.faceCount === 0
        ? 'No Face Detected'
        : result?.faceCount > 1
        ? `Multiple Faces (${result.faceCount})`
        : 'Integrity Evidence Snapshot');

    if (typeof document === 'undefined' || typeof document.createElement !== 'function') {
      return MINIMAL_FALLBACK_JPEG_DATA_URL;
    }

    const hasLiveVideo = Boolean(
      videoEl &&
        (videoEl.readyState === undefined || videoEl.readyState >= 2) &&
        (videoEl.videoWidth || videoEl.width) > 0 &&
        (videoEl.videoHeight || videoEl.height) > 0
    );

    const srcW = hasLiveVideo ? videoEl.videoWidth || videoEl.width : safeMaxW;
    const srcH = hasLiveVideo ? videoEl.videoHeight || videoEl.height : Math.round(safeMaxW * 0.62);
    const scale = Math.min(1, safeMaxW / srcW);
    const outW = Math.max(160, Math.round(srcW * scale));
    const vidH = Math.max(120, Math.round(srcH * scale));
    const footerH = 26;

    const canvas = document.createElement('canvas');
    canvas.width = outW;
    canvas.height = vidH + footerH;
    const ctx = canvas.getContext('2d');
    if (!ctx) return MINIMAL_FALLBACK_JPEG_DATA_URL;

    // 1. Draw video frame OR clean institutional telemetry-stamped fallback canvas
    let drewVideo = false;
    if (hasLiveVideo) {
      try {
        ctx.drawImage(videoEl, 0, 0, outW, vidH);
        drewVideo = true;
      } catch {
        drewVideo = false;
      }
    }

    if (!drewVideo) {
      const grad = ctx.createLinearGradient(0, 0, 0, vidH);
      grad.addColorStop(0, '#0f172a');
      grad.addColorStop(1, '#1e293b');
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, outW, vidH);

      // Subtle forensic reference grid
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.10)';
      ctx.lineWidth = 1;
      for (let gx = 40; gx < outW; gx += 40) {
        ctx.beginPath();
        ctx.moveTo(gx, 0);
        ctx.lineTo(gx, vidH);
        ctx.stroke();
      }
      for (let gy = 40; gy < vidH; gy += 40) {
        ctx.beginPath();
        ctx.moveTo(0, gy);
        ctx.lineTo(outW, gy);
        ctx.stroke();
      }

      ctx.fillStyle = '#94a3b8';
      ctx.font = '600 10px "JetBrains Mono", monospace';
      ctx.fillText('VERITASPROCTOR · TELEMETRY EVIDENCE CANVAS', 14, 42);

      const summaryLines = [
        `EVENT: ${derivedLabel}`,
        `FACES: ${result?.faceCount ?? 0}   |   HANDS: ${result?.hands?.count ?? 0}   |   POSE VIS: ${Math.round(
          (result?.pose?.bodyVisibilityScore ?? 0) * 100
        )}%`,
        `GAZE: ${result?.gaze?.direction || 'n/a'}   |   YAW: ${result?.headPose?.yaw ?? 0}°   |   PITCH: ${
          result?.headPose?.pitch ?? 0
        }°`,
        `MISSING LIMBS: ${
          result?.pose?.missingParts?.length ? result.pose.missingParts.join(', ') : 'none'
        }`,
        `OBJECTS: ${
          result?.objects?.length
            ? result.objects.map((o) => `${o.rawLabel} (${Math.round(o.confidence * 100)}%)`).join(', ')
            : 'none'
        }`,
      ];
      ctx.fillStyle = '#e2e8f0';
      ctx.font = '500 10px "JetBrains Mono", monospace';
      let lineY = 66;
      for (const line of summaryLines) {
        ctx.fillText(line.slice(0, 68), 14, lineY);
        lineY += 18;
      }
    }

    // 2. Composite live AI bounding boxes + upper-body limb skeleton aligned strictly to video rect
    if (result) {
      const overlayCanvas = document.createElement('canvas');
      overlayCanvas.width = outW;
      overlayCanvas.height = vidH;
      this.drawOverlay(overlayCanvas, result, { clear: true });
      try {
        ctx.drawImage(overlayCanvas, 0, 0);
      } catch {
        // Ignore mock canvas drawImage errors
      }
    }

    // 3. Stamp dark institutional forensic footer bar
    const footerY = vidH;
    ctx.fillStyle = '#0f172a';
    ctx.fillRect(0, footerY, outW, footerH);

    ctx.fillStyle = '#0f766e';
    ctx.fillRect(0, footerY, outW, 1.5);

    const hasSevereAlert = Boolean(
      result?.pose?.activeWarnings?.some((w) => w.tier === 'warning') ||
        result?.objects?.length ||
        result?.faceCount === 0 ||
        (result?.faceCount ?? 0) > 1 ||
        result?.liveness?.isReal === false
    );
    ctx.fillStyle = hasSevereAlert ? '#ef4444' : '#10b981';
    ctx.beginPath();
    ctx.arc(11, footerY + footerH * 0.5, 3.2, 0, Math.PI * 2);
    ctx.fill();

    const footerRaw = `VeritasProctor Evidence · ${isoTimestamp} · ${derivedLabel}`;
    ctx.fillStyle = '#f8fafc';
    ctx.font = '600 9.5px "JetBrains Mono", monospace';
    let footerText = footerRaw;
    const maxFooterW = Math.max(80, outW - 26);
    if (typeof ctx.measureText === 'function') {
      while (footerText.length > 24 && ctx.measureText(footerText).width > maxFooterW) {
        footerText = `${footerText.slice(0, -4)}...`;
      }
    }
    ctx.fillText(footerText, 20, footerY + 16.5);

    try {
      const dataUrl = canvas.toDataURL('image/jpeg', safeQuality);
      return typeof dataUrl === 'string' && dataUrl.startsWith('data:image/')
        ? dataUrl
        : MINIMAL_FALLBACK_JPEG_DATA_URL;
    } catch {
      return MINIMAL_FALLBACK_JPEG_DATA_URL;
    }
  }

  dispose() {
    for (const inst of [
      this.faceLandmarker,
      this.handLandmarker,
      this.poseLandmarker,
      this.objectDetector,
    ]) {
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
    this.poseLandmarker = null;
    this.objectDetector = null;
    this._cachedPoseLandmarks = null;
    this.bodyTracker.reset();
    this.kinematicSmoother.reset();
    this.yoloDetector.dispose();
    this.yoloxDetector.dispose();
    this.faceXVerifier.dispose();
    this.miniFasNet.dispose();
    this.ready = false;
  }
}

export default VisionProctoringEngine;
