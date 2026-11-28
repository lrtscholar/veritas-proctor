/**
 * VeritasProctor v2.0 — Tier 2 Edge ONNX Multimodal Temporal Decision Engine
 * ==========================================================================
 * Primary v2.0 Model:
 *   `client/public/models/integrity_temporal_tcn.onnx`
 *   CHEESE / AutoOEP-inspired 1D Dilated TCN + Additive Temporal Attention Pooling
 *   - Input:   "sequence"          float32 [1, 30, 24] (30s 1 Hz multimodal ring buffer)
 *   - Outputs: "probabilities"     float32 [1, 6]      (6-class integrity distribution)
 *              "attention_weights" float32 [1, 30]     (per-second anomaly localization)
 *   - Probes WebGPU -> WASM (`onnxruntime-web`, `/ort/`, single-threaded safe) with
 *     exact float32-parity deterministic JS fallback (`temporalTcnWeights.json`).
 *
 * Backward-Compatible v1.0 Model:
 *   `client/public/models/integrity_decision.onnx` + `decisionWeights.json`
 *   - Seamless support when `evaluate()` is called directly with a legacy 16-float
 *     `Float32Array` feature vector.
 */

import {
  ACCOMMODATION_PRESETS,
  CHEATBENCH_STATES,
  FEATURE_NAMES,
  RISK_CLASSES,
  RISK_CLASS_LABELS,
  STRICTNESS_PROFILES,
  TEMPORAL_FEATURE_NAMES,
  TEMPORAL_RISK_CLASSES,
  TEMPORAL_WINDOW_STEPS,
  computeRiskLevel,
} from '../../../shared/constants.js';
import decisionWeights from './decisionWeights.json' with { type: 'json' };
import temporalTcnWeights from './temporalTcnWeights.json' with { type: 'json' };

const TEMPORAL_FEATURE_COUNT = TEMPORAL_FEATURE_NAMES.length; // 24
const TEMPORAL_SEQ_LENGTH = TEMPORAL_WINDOW_STEPS * TEMPORAL_FEATURE_COUNT; // 720

const FEATURE_LABELS = {
  face_missing_ratio: 'Candidate absent from camera frame',
  multi_face_ratio: 'Multiple faces detected in frame',
  gaze_away_ratio: 'Sustained off-screen gaze deviation',
  head_pose_extreme_ratio: 'Extreme head turn or pitch angle',
  identity_drift_score: 'FaceX-Nano facial identity drift from verified ID',
  liveness_spoof_prob: 'MiniFASNetV2 passive photo / screen spoof detected',
  phone_object_conf: 'Unauthorized phone / handheld device detected',
  notes_book_conf: 'Unauthorized book / notes / secondary display',
  hand_suspicious_ratio: 'Hands near ear/face or off-desk reach',
  hand_object_interaction: 'Hand-object interaction with unauthorized item',
  audio_speech_ratio: 'Active speech detected in room audio (Silero VAD)',
  audio_lipsync_mismatch: 'Voice detected while candidate lips stationary',
  speaker_voiceprint_drift: 'Second speaker voiceprint drift detected (MFCC)',
  tab_blur_norm: 'Browser tab switch or window focus loss',
  fullscreen_exit_norm: 'Fullscreen exit or screen-share interruption',
  clipboard_devtools_norm: 'Clipboard, DevTools, or synthetic input attempt',
  environment_spoof_flag: 'Virtual camera, multi-monitor, or VM renderer',
  companion_tamper_score: 'Peripheral smartphone moved, backgrounded, or offline',
  companion_object_conf: 'Unauthorized device/notes spotted by peripheral camera',
  dual_cam_disagreement: 'Front/peripheral dual-camera activity disagreement',
  overlay_gaze_dom_mismatch: 'Off-DOM corner gaze fixation (invisible AI overlay)',
  keystroke_anomaly_score: 'Keystroke cadence anomaly or synthetic input burst',
  answer_latency_anomaly: 'Abnormally rapid answer submission cadence',
  lighting_quality_deficit: 'Low-light room calibration (fairness normalizer)',
};

const FEATURE_CATEGORIES = {
  face_missing_ratio: 'vision',
  multi_face_ratio: 'vision',
  gaze_away_ratio: 'gaze',
  head_pose_extreme_ratio: 'gaze',
  identity_drift_score: 'identity',
  liveness_spoof_prob: 'identity',
  phone_object_conf: 'device',
  notes_book_conf: 'notes',
  hand_suspicious_ratio: 'hands',
  hand_object_interaction: 'hands',
  audio_speech_ratio: 'audio',
  audio_lipsync_mismatch: 'audio',
  speaker_voiceprint_drift: 'audio',
  tab_blur_norm: 'browser',
  fullscreen_exit_norm: 'browser',
  clipboard_devtools_norm: 'browser',
  environment_spoof_flag: 'environment',
  companion_tamper_score: 'companion',
  companion_object_conf: 'companion',
  dual_cam_disagreement: 'companion',
  overlay_gaze_dom_mismatch: 'browser',
  keystroke_anomaly_score: 'behavioral',
  answer_latency_anomaly: 'behavioral',
  lighting_quality_deficit: 'fairness',
};

// Indices of event/peak-style features (summarized by peak/attention rather than diluted mean)
const PEAK_SUMMARY_INDICES = new Set([4, 5, 6, 7, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]);

function clamp01(v) {
  if (!Number.isFinite(v)) return 0;
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function nowMs() {
  return typeof performance !== 'undefined' && typeof performance.now === 'function'
    ? performance.now()
    : Date.now();
}

function softmaxArray(logits) {
  let maxLogit = -Infinity;
  for (let i = 0; i < logits.length; i += 1) {
    if (logits[i] > maxLogit) maxLogit = logits[i];
  }
  const probs = new Array(logits.length);
  let sumExp = 0;
  for (let i = 0; i < logits.length; i += 1) {
    const e = Math.exp(logits[i] - maxLogit);
    probs[i] = e;
    sumExp += e;
  }
  for (let i = 0; i < logits.length; i += 1) {
    probs[i] = sumExp > 0 ? probs[i] / sumExp : i === 0 ? 1 : 0;
  }
  return probs;
}

/**
 * Exact float32-parity JavaScript forward pass matching legacy `integrity_decision.onnx`.
 * Graph: features [1,16] -> MatMul(W1) -> Add(b1) -> Relu -> MatMul(W2) -> Add(b2) -> Softmax
 */
export function runJsFallbackForward(features, weights = decisionWeights) {
  const { W1, b1, W2, b2 } = weights;
  const hiddenDim = b1.length;
  const numClasses = b2.length;

  const h1 = new Float32Array(hiddenDim);
  for (let j = 0; j < hiddenDim; j += 1) {
    let acc = b1[j];
    for (let i = 0; i < 16; i += 1) {
      acc += features[i] * W1[i][j];
    }
    h1[j] = acc > 0 ? acc : 0;
  }

  const logits = new Float32Array(numClasses);
  for (let c = 0; c < numClasses; c += 1) {
    let acc = b2[c];
    for (let j = 0; j < hiddenDim; j += 1) {
      acc += h1[j] * W2[j][c];
    }
    logits[c] = acc;
  }

  return softmaxArray(logits);
}

/**
 * Normalizes a `[30, 24]` 2D array or flat `Float32Array(720)` into a clamped `Float32Array(720)`.
 */
function normalizeSequenceInput(rawSeq) {
  const seq = new Float32Array(TEMPORAL_SEQ_LENGTH);
  if (!rawSeq) return seq;

  if (Array.isArray(rawSeq) && rawSeq.length === TEMPORAL_WINDOW_STEPS && Array.isArray(rawSeq[0])) {
    for (let t = 0; t < TEMPORAL_WINDOW_STEPS; t += 1) {
      const row = rawSeq[t];
      const base = t * TEMPORAL_FEATURE_COUNT;
      for (let f = 0; f < TEMPORAL_FEATURE_COUNT; f += 1) {
        seq[base + f] = clamp01(Number(row?.[f] ?? 0));
      }
    }
    return seq;
  }

  const len = Math.min(TEMPORAL_SEQ_LENGTH, rawSeq.length || 0);
  for (let i = 0; i < len; i += 1) {
    seq[i] = clamp01(Number(rawSeq[i] ?? 0));
  }
  return seq;
}

/**
 * Exact float32-parity JavaScript forward pass matching `integrity_temporal_tcn.onnx`.
 * Graph:
 *   sequence [1,30,24] -> Transpose [0,2,1]
 *   -> Conv1D_1 (24->24, k=3, pad=1, dil=1) -> Relu
 *   -> Conv1D_2 (24->24, k=3, pad=2, dil=2) -> Relu
 *   -> Transpose [0,2,1] (H: [1,30,24])
 *   -> Additive Attention: Tanh(H @ W_att1 + b_att1) @ W_att2 + b_att2 -> Softmax -> attentionWeights [30]
 *   -> Context Pool: sum_t attentionWeights[t] * H[t] -> ctx [24]
 *   -> Classifier: Softmax(ctx @ W_cls + b_cls) -> probabilities [6]
 */
export function runTemporalTcnFallbackForward(rawSequence, weights = temporalTcnWeights) {
  const seq =
    rawSequence instanceof Float32Array && rawSequence.length === TEMPORAL_SEQ_LENGTH
      ? rawSequence
      : normalizeSequenceInput(rawSequence);

  const T = weights.architecture?.timeSteps || TEMPORAL_WINDOW_STEPS;
  const F = weights.architecture?.inputFeatures || TEMPORAL_FEATURE_COUNT;
  const C = weights.architecture?.convChannels || 24;
  const A = weights.architecture?.attentionDim || 12;
  const K = weights.architecture?.numClasses || TEMPORAL_RISK_CLASSES.length;

  const {
    W_conv1,
    b_conv1,
    W_conv2,
    b_conv2,
    W_att1,
    b_att1,
    W_att2,
    b_att2,
    W_cls,
    b_cls,
  } = weights;

  // Conv1D_1 (pad=1, dil=1) + Relu -> a1 [C, T] stored channel-major
  const a1 = new Float32Array(C * T);
  for (let o = 0; o < C; o += 1) {
    const wO = W_conv1[o];
    const bias = b_conv1[o];
    const outBase = o * T;
    for (let t = 0; t < T; t += 1) {
      let acc = bias;
      for (let i = 0; i < F; i += 1) {
        const wOI = wO[i];
        if (t > 0) acc += seq[(t - 1) * F + i] * wOI[0];
        acc += seq[t * F + i] * wOI[1];
        if (t + 1 < T) acc += seq[(t + 1) * F + i] * wOI[2];
      }
      a1[outBase + t] = acc > 0 ? acc : 0;
    }
  }

  // Conv1D_2 (pad=2, dil=2) + Relu -> H [T, C] stored time-major (fused Transpose [0,2,1])
  const H = new Float32Array(T * C);
  for (let o = 0; o < C; o += 1) {
    const wO = W_conv2[o];
    const bias = b_conv2[o];
    for (let t = 0; t < T; t += 1) {
      let acc = bias;
      for (let i = 0; i < C; i += 1) {
        const wOI = wO[i];
        const inBase = i * T;
        if (t >= 2) acc += a1[inBase + (t - 2)] * wOI[0];
        acc += a1[inBase + t] * wOI[1];
        if (t + 2 < T) acc += a1[inBase + (t + 2)] * wOI[2];
      }
      H[t * C + o] = acc > 0 ? acc : 0;
    }
  }

  // Additive Temporal Attention -> attentionWeights [T]
  const attScores = new Float32Array(T);
  const attHidden = new Float32Array(A);
  for (let t = 0; t < T; t += 1) {
    const hBase = t * C;
    for (let a = 0; a < A; a += 1) {
      let acc = b_att1[a];
      for (let c = 0; c < C; c += 1) {
        acc += H[hBase + c] * W_att1[c][a];
      }
      attHidden[a] = Math.tanh(acc);
    }
    let score = b_att2[0];
    for (let a = 0; a < A; a += 1) {
      score += attHidden[a] * W_att2[a][0];
    }
    attScores[t] = score;
  }
  const attentionWeights = softmaxArray(attScores);

  // Attention-Weighted Temporal Context Pool -> ctx [C]
  const ctx = new Float32Array(C);
  for (let t = 0; t < T; t += 1) {
    const w = attentionWeights[t];
    const hBase = t * C;
    for (let c = 0; c < C; c += 1) {
      ctx[c] += w * H[hBase + c];
    }
  }

  // Classifier Head -> probabilities [K]
  const logits = new Float32Array(K);
  for (let k = 0; k < K; k += 1) {
    let acc = b_cls[k];
    for (let c = 0; c < C; c += 1) {
      acc += ctx[c] * W_cls[c][k];
    }
    logits[k] = acc;
  }
  const probabilities = softmaxArray(logits);

  return { probabilities, attentionWeights };
}

/**
 * Legacy 16-feature counterfactual attribution.
 */
function computeTopContributingFactors(features, probs, maxFactors = 4) {
  const baseNonBenign = 1 - probs[0];
  const factors = [];

  for (let i = 0; i < 16; i += 1) {
    const val = features[i];
    if (val < 0.08) continue;

    const ablated = new Float32Array(features);
    ablated[i] = 0;
    const ablatedProbs = runJsFallbackForward(ablated);
    const deltaRisk = Math.max(0, baseNonBenign - (1 - ablatedProbs[0]));
    const impact = Number((deltaRisk * 0.7 + val * 0.3).toFixed(3));

    if (impact >= 0.04) {
      const name = FEATURE_NAMES[i];
      factors.push({
        index: i,
        feature: name,
        label: FEATURE_LABELS[name] || name,
        category: FEATURE_CATEGORIES[name] || 'general',
        value: Number(val.toFixed(3)),
        impact,
        riskReductionIfCleared: Number(deltaRisk.toFixed(3)),
      });
    }
  }

  factors.sort((a, b) => b.impact - a.impact);
  return factors.slice(0, maxFactors);
}

/**
 * Temporal counterfactual attribution over the `[30, 24]` sequence.
 * Deliberately excludes index 23 (`lighting_quality_deficit`) so dim rooms are NEVER
 * surfaced as a cheating indicator.
 */
function computeTemporalTopContributingFactors(sequence, probs, attentionWeights, maxFactors = 4) {
  const baseNonBenign = 1 - probs[0];
  const factors = [];

  for (let f = 0; f < TEMPORAL_FEATURE_COUNT; f += 1) {
    // Fairness guard: never report lighting_quality_deficit as an integrity violation factor
    if (f === 23) continue;

    let maxVal = 0;
    let attnWeighted = 0;
    for (let t = 0; t < TEMPORAL_WINDOW_STEPS; t += 1) {
      const v = sequence[t * TEMPORAL_FEATURE_COUNT + f];
      if (v > maxVal) maxVal = v;
      attnWeighted += attentionWeights[t] * v;
    }

    if (maxVal < 0.08) continue;

    const ablated = new Float32Array(sequence);
    for (let t = 0; t < TEMPORAL_WINDOW_STEPS; t += 1) {
      ablated[t * TEMPORAL_FEATURE_COUNT + f] = 0;
    }
    const { probabilities: ablatedProbs } = runTemporalTcnFallbackForward(ablated);
    const deltaRisk = Math.max(0, baseNonBenign - (1 - ablatedProbs[0]));
    const salience = Math.max(attnWeighted, maxVal * 0.65);
    const impact = Number((deltaRisk * 0.72 + salience * 0.28).toFixed(3));

    if (impact >= 0.04 && (deltaRisk >= 0.015 || baseNonBenign > 0.2)) {
      const name = TEMPORAL_FEATURE_NAMES[f];
      factors.push({
        index: f,
        feature: name,
        label: FEATURE_LABELS[name] || name,
        category: FEATURE_CATEGORIES[name] || 'general',
        value: Number(Math.max(attnWeighted, maxVal).toFixed(3)),
        attentionWeightedValue: Number(attnWeighted.toFixed(3)),
        impact,
        riskReductionIfCleared: Number(deltaRisk.toFixed(3)),
      });
    }
  }

  factors.sort((a, b) => b.impact - a.impact);
  return factors.slice(0, maxFactors);
}

/**
 * Calibrated hard-evidence severity penalty for legacy 16-feature MLP.
 */
function computeSeverityPenalty(f) {
  let penalty = 0;
  if (f[0] >= 0.65) penalty += 10 * f[0];
  if (f[1] >= 0.35) penalty += 12 * f[1];
  if (f[4] >= 0.68) penalty += 14 * f[4];
  if (f[5] >= 0.50) penalty += 18 * f[5];
  if (f[9] >= 0.50 && f[8] >= 0.35) penalty += 14 * f[9];
  if (f[11] >= 0.50) penalty += 12 * f[11];
  if (f[12] >= 0.50) penalty += 10 * f[12];
  if (f[13] >= 0.80) penalty += 15;
  if (f[14] >= 0.50) penalty += 14 * f[14];
  return Math.min(35, penalty);
}

/**
 * Calibrated hard-evidence severity penalty over the 30x24 temporal sequence.
 * Never penalizes `lighting_quality_deficit` (idx 23).
 */
function computeTemporalSeverityPenalty(seq, probs) {
  if (probs[0] >= 0.80) {
    // Only apply smoking-gun override when a genuine high-confidence hard artifact exists
    let maxPhone = 0;
    let maxSpoof = 0;
    let maxEnv = 0;
    let maxTamper = 0;
    for (let t = 0; t < TEMPORAL_WINDOW_STEPS; t += 1) {
      const b = t * TEMPORAL_FEATURE_COUNT;
      if (seq[b + 6] > maxPhone) maxPhone = seq[b + 6];
      if (seq[b + 5] > maxSpoof) maxSpoof = seq[b + 5];
      if (seq[b + 16] > maxEnv) maxEnv = seq[b + 16];
      if (seq[b + 17] > maxTamper) maxTamper = seq[b + 17];
    }
    if (maxPhone < 0.72 && maxSpoof < 0.75 && maxEnv < 0.85 && maxTamper < 0.75) {
      return 0;
    }
  }

  let faceMissingSecs = 0;
  let multiFaceMax = 0;
  let idDriftMax = 0;
  let spoofMax = 0;
  let phoneMax = 0;
  let audioMismatchPeak = 0;
  let voiceprintPeak = 0;
  let fullscreenMax = 0;
  let clipboardMax = 0;
  let envSpoofMax = 0;
  let companionTamperMax = 0;
  let companionObjMax = 0;
  let overlayMax = 0;

  for (let t = 0; t < TEMPORAL_WINDOW_STEPS; t += 1) {
    const b = t * TEMPORAL_FEATURE_COUNT;
    if (seq[b + 0] >= 0.65) faceMissingSecs += 1;
    if (seq[b + 1] > multiFaceMax) multiFaceMax = seq[b + 1];
    if (seq[b + 4] > idDriftMax) idDriftMax = seq[b + 4];
    if (seq[b + 5] > spoofMax) spoofMax = seq[b + 5];
    if (seq[b + 6] > phoneMax) phoneMax = seq[b + 6];
    if (seq[b + 10] >= 0.35 && seq[b + 11] > audioMismatchPeak) audioMismatchPeak = seq[b + 11];
    if (seq[b + 10] >= 0.30 && seq[b + 12] > voiceprintPeak) voiceprintPeak = seq[b + 12];
    if (seq[b + 14] > fullscreenMax) fullscreenMax = seq[b + 14];
    if (seq[b + 15] > clipboardMax) clipboardMax = seq[b + 15];
    if (seq[b + 16] > envSpoofMax) envSpoofMax = seq[b + 16];
    if (seq[b + 17] > companionTamperMax) companionTamperMax = seq[b + 17];
    if (seq[b + 18] > companionObjMax) companionObjMax = seq[b + 18];
    if (seq[b + 20] > overlayMax) overlayMax = seq[b + 20];
  }

  let penalty = 0;
  if (faceMissingSecs >= 3) penalty += Math.min(12, faceMissingSecs * 2.2);
  if (multiFaceMax >= 0.50) penalty += 12 * multiFaceMax;
  if (idDriftMax >= 0.65) penalty += 15 * idDriftMax;
  if (spoofMax >= 0.60) penalty += 18 * spoofMax;
  if (phoneMax >= 0.55) penalty += 18 * phoneMax;
  if (audioMismatchPeak >= 0.50) penalty += 14 * audioMismatchPeak;
  if (voiceprintPeak >= 0.55) penalty += 14 * voiceprintPeak;
  if (fullscreenMax >= 0.50) penalty += 12 * fullscreenMax;
  if (clipboardMax >= 0.50) penalty += 10 * clipboardMax;
  if (envSpoofMax >= 0.80) penalty += 15;
  if (companionTamperMax >= 0.55) penalty += 15 * companionTamperMax;
  if (companionObjMax >= 0.55) penalty += 16 * companionObjMax;
  if (overlayMax >= 0.60) penalty += 14 * overlayMax;
  return Math.min(35, penalty);
}

/**
 * Summarizes the 30x24 temporal sequence into a 24-key `featureMap` + 24-element array
 * for HUD telemetry displays, counterfactual debugging, and backward-compatible assertions.
 */
function summarizeTemporalFeatures(seq, attentionWeights, activeSampleSteps = null) {
  const summary = new Array(TEMPORAL_FEATURE_COUNT);
  const featureMap = {};
  const denom = activeSampleSteps && activeSampleSteps > 0 ? activeSampleSteps : TEMPORAL_WINDOW_STEPS;

  for (let f = 0; f < TEMPORAL_FEATURE_COUNT; f += 1) {
    let maxVal = 0;
    let sumVal = 0;
    let attnVal = 0;
    for (let t = 0; t < TEMPORAL_WINDOW_STEPS; t += 1) {
      const v = seq[t * TEMPORAL_FEATURE_COUNT + f];
      if (v > maxVal) maxVal = v;
      sumVal += v;
      attnVal += attentionWeights[t] * v;
    }
    const meanVal = clamp01(sumVal / denom);
    const val = PEAK_SUMMARY_INDICES.has(f) ? maxVal : f === 23 ? sumVal / TEMPORAL_WINDOW_STEPS : meanVal;
    const rounded = Number(clamp01(val).toFixed(3));
    summary[f] = rounded;
    featureMap[TEMPORAL_FEATURE_NAMES[f]] = rounded;
  }

  return { features: summary, featureMap };
}

/**
 * Computes the CheatBench 3-state integrity progression (`benign` | `attempt` | `confirmed`).
 */
function computeCheatBenchState(normalizedProbs, dominantIndex, trustScore, attentionWeights) {
  const dominantRisk = TEMPORAL_RISK_CLASSES[dominantIndex];
  const dominantProb = normalizedProbs[dominantIndex];
  const benignProb = normalizedProbs[0];

  if (dominantRisk === 'benign' && trustScore >= 75 && benignProb >= 0.65) {
    return CHEATBENCH_STATES.BENIGN;
  }

  // Count localized peak focus seconds (seconds carrying meaningful attention above uniform 1/30)
  let focusedSeconds = 0;
  for (let t = 0; t < attentionWeights.length; t += 1) {
    if (attentionWeights[t] >= 0.06) focusedSeconds += 1;
  }

  if (
    dominantRisk !== 'benign' &&
    (trustScore < 45 || dominantProb >= 0.75 || (dominantProb >= 0.58 && focusedSeconds >= 2))
  ) {
    return CHEATBENCH_STATES.CONFIRMED;
  }

  return CHEATBENCH_STATES.ATTEMPT;
}

export class OnnxDecisionEngine {
  constructor(options = {}) {
    this.tcnModelUrl = options.tcnModelUrl || options.modelUrl || '/models/integrity_temporal_tcn.onnx';
    this.legacyModelUrl = options.legacyModelUrl || '/models/integrity_decision.onnx';
    this.modelUrl = this.tcnModelUrl;
    this.wasmPaths = options.wasmPaths || '/ort/';
    this.useWorker = options.useWorker !== false;
    this.workerInitTimeoutMs = options.workerInitTimeoutMs ?? 4000;
    this.workerInferTimeoutMs = options.workerInferTimeoutMs ?? 3000;

    this.session = null;
    this.legacySession = null;
    this.ort = null;

    // Dedicated off-main-thread Web Worker state
    this._worker = null;
    this._workerReady = false;
    this._workerTcnReady = false;
    this._workerLegacyReady = false;
    this._workerProvider = null;
    this._workerReqId = 0;
    this._pendingWorkerCalls = new Map();

    this.backend = 'uninitialized';
    this.inferenceEngine = 'uninitialized';
    this.modelArch = 'tcn-attention-30x24';
    this.ready = false;
    this.initError = null;
    this.lastResult = null;
  }

  _rejectPendingWorkerCalls(reason) {
    for (const [, entry] of this._pendingWorkerCalls) {
      clearTimeout(entry.timer);
      entry.reject(new Error(reason));
    }
    this._pendingWorkerCalls.clear();
  }

  _terminateWorker({ notifyDispose = false } = {}) {
    if (this._worker) {
      if (notifyDispose) {
        try {
          this._worker.postMessage({ id: ++this._workerReqId, type: 'dispose', payload: {} });
        } catch {
          // Ignore postMessage failures during teardown
        }
      }
      try {
        this._worker.terminate();
      } catch {
        // Ignore terminate failures
      }
      this._worker = null;
    }
    this._workerReady = false;
    this._workerTcnReady = false;
    this._workerLegacyReady = false;
    this._workerProvider = null;
    this._rejectPendingWorkerCalls('ONNX Web Worker terminated.');
  }

  _postToWorker(type, payload = {}, transferables = [], timeoutMs = this.workerInferTimeoutMs) {
    if (!this._worker) {
      return Promise.reject(new Error('ONNX Web Worker is not active.'));
    }

    const id = ++this._workerReqId;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        this._pendingWorkerCalls.delete(id);
        reject(new Error(`ONNX Web Worker "${type}" timed out after ${timeoutMs}ms.`));
      }, timeoutMs);

      this._pendingWorkerCalls.set(id, { resolve, reject, timer });

      try {
        this._worker.postMessage({ id, type, payload }, transferables);
      } catch (err) {
        clearTimeout(timer);
        this._pendingWorkerCalls.delete(id);
        reject(err);
      }
    });
  }

  async _tryInitWorker({ tcnModelUrl, legacyModelUrl, wasmPaths }) {
    if (typeof Worker === 'undefined') {
      return { ok: false, error: 'Web Worker API unavailable.' };
    }

    let worker;
    try {
      worker = new Worker(new URL('./onnxWorker.js', import.meta.url), { type: 'module' });
    } catch (spawnErr) {
      return { ok: false, error: spawnErr?.message || String(spawnErr) };
    }

    this._worker = worker;

    worker.onmessage = (event) => {
      const msg = event?.data;
      if (!msg || typeof msg !== 'object') return;
      const pending = this._pendingWorkerCalls.get(msg.id);
      if (!pending) return;
      clearTimeout(pending.timer);
      this._pendingWorkerCalls.delete(msg.id);
      if (msg.ok) {
        pending.resolve(msg.data);
      } else {
        pending.reject(new Error(msg.error || 'ONNX Web Worker operation failed.'));
      }
    };

    worker.onerror = (errEvent) => {
      const msg = errEvent?.message || 'ONNX Web Worker runtime error.';
      this._terminateWorker();
      this.initError = msg;
    };

    worker.onmessageerror = () => {
      this._terminateWorker();
      this.initError = 'ONNX Web Worker message deserialization error.';
    };

    try {
      const res = await this._postToWorker(
        'init',
        { tcnModelUrl, legacyModelUrl, wasmPaths },
        [],
        this.workerInitTimeoutMs
      );
      if (!res || (!res.tcnReady && !res.legacyReady)) {
        this._terminateWorker();
        return { ok: false, error: 'ONNX Web Worker initialized without active sessions.' };
      }

      this._workerReady = true;
      this._workerTcnReady = Boolean(res.tcnReady);
      this._workerLegacyReady = Boolean(res.legacyReady);
      this._workerProvider = res.executionProvider || 'wasm';
      return { ok: true, data: res };
    } catch (err) {
      this._terminateWorker();
      return { ok: false, error: err?.message || String(err) };
    }
  }

  async _createSessionWithProviders(ort, modelUrl) {
    const canTryWebGpu = typeof navigator !== 'undefined' && Boolean(navigator.gpu);
    if (canTryWebGpu) {
      try {
        const adapter = await navigator.gpu.requestAdapter?.();
        if (adapter) {
          const gpuSession = await ort.InferenceSession.create(modelUrl, {
            executionProviders: ['webgpu'],
            graphOptimizationLevel: 'all',
          });
          return { session: gpuSession, backend: 'webgpu', engine: 'onnxruntime-web-webgpu' };
        }
      } catch {
        // Gracefully fall back to WASM
      }
    }

    const wasmSession = await ort.InferenceSession.create(modelUrl, {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    });
    return { session: wasmSession, backend: 'wasm', engine: 'onnxruntime-web-wasm' };
  }

  async init(overrides = {}) {
    if (this.ready) return this.getStatus();

    const tcnModelUrl = overrides.tcnModelUrl || overrides.modelUrl || this.tcnModelUrl;
    const legacyModelUrl = overrides.legacyModelUrl || this.legacyModelUrl;
    const wasmPaths = overrides.wasmPaths || this.wasmPaths;
    const useWorker =
      overrides.useWorker !== undefined ? overrides.useWorker !== false : this.useWorker;
    this.tcnModelUrl = tcnModelUrl;
    this.legacyModelUrl = legacyModelUrl;
    this.modelUrl = tcnModelUrl;
    this.wasmPaths = wasmPaths;

    try {
      if (typeof window === 'undefined') {
        throw new Error('Non-browser environment; using exact float32-parity deterministic JS fallback.');
      }

      // 0. Preferred v3.0 path: off-main-thread ONNX Runtime Web Worker (zero UI jank)
      if (useWorker && typeof Worker !== 'undefined') {
        const workerInit = await this._tryInitWorker({
          tcnModelUrl,
          legacyModelUrl,
          wasmPaths,
        });
        if (workerInit.ok) {
          this.backend = 'onnxruntime-web-worker';
          this.inferenceEngine = 'onnxruntime-web-worker';
          this.modelArch = this._workerTcnReady ? 'tcn-attention-30x24' : 'mlp-16x24x5';
          this.initError = workerInit.data?.tcnError || null;
          this.ready = true;

          // Warm-up pass inside worker so first real exam inference is sub-2ms
          if (this._workerTcnReady) {
            await this.evaluate(new Float32Array(TEMPORAL_SEQ_LENGTH));
          } else if (this._workerLegacyReady) {
            await this.evaluate(new Float32Array(16));
          }

          return this.getStatus();
        }
      }

      // 1. Main-thread onnxruntime-web fallback (WebGPU -> WASM)
      const ort = await import('onnxruntime-web');
      if (ort?.env?.wasm) {
        ort.env.wasm.wasmPaths = wasmPaths;
        ort.env.wasm.numThreads = 1;
        ort.env.wasm.proxy = false;
      }

      this.ort = ort;

      // Load primary v2.0 1D Dilated TCN + Additive Temporal Attention model (WebGPU -> WASM)
      try {
        const created = await this._createSessionWithProviders(ort, tcnModelUrl);
        this.session = created.session;
        this.backend = created.backend;
        this.inferenceEngine = created.engine;
        this.modelArch = 'tcn-attention-30x24';
        this.initError = null;
      } catch (tcnErr) {
        this.session = null;
        this.initError = tcnErr?.message || String(tcnErr);
      }

      // Also load legacy 16-dim MLP session as secondary fallback / unit-test compat
      try {
        const legacyCreated = await this._createSessionWithProviders(ort, legacyModelUrl);
        this.legacySession = legacyCreated.session;
        if (!this.session) {
          this.backend = legacyCreated.backend;
          this.inferenceEngine = legacyCreated.engine;
        }
      } catch {
        this.legacySession = null;
      }

      if (!this.session && !this.legacySession) {
        this.backend = 'js-fallback';
        this.inferenceEngine = 'js-fallback';
      }

      this.ready = true;

      // Warm-up pass so first real exam inference is sub-2ms
      if (this.session) {
        await this.evaluate(new Float32Array(TEMPORAL_SEQ_LENGTH));
      } else if (this.legacySession) {
        await this.evaluate(new Float32Array(16));
      }
    } catch (err) {
      this._terminateWorker();
      this.ort = null;
      this.session = null;
      this.legacySession = null;
      this.backend = 'js-fallback';
      this.inferenceEngine = 'js-fallback';
      this.modelArch = 'tcn-attention-30x24';
      this.ready = true;
      this.initError = err?.message || String(err);
    }

    return this.getStatus();
  }

  getStatus() {
    return {
      ready: this.ready,
      backend: this.backend,
      inferenceEngine: this.inferenceEngine,
      modelArch: this.modelArch,
      modelUrl: this.tcnModelUrl,
      legacyModelUrl: this.legacyModelUrl,
      modelVersion: temporalTcnWeights.version,
      validationAccuracy: temporalTcnWeights.metrics?.validationAccuracy ?? null,
      attentionLocalizationHitRate: temporalTcnWeights.metrics?.attentionLocalizationHitRate ?? null,
      tcnSessionReady: Boolean(this.session || this._workerTcnReady),
      legacySessionReady: Boolean(this.legacySession || this._workerLegacyReady),
      workerActive: Boolean(this._worker && this._workerReady),
      workerExecutionProvider: this._workerProvider,
      initError: this.initError,
    };
  }

  async _evaluateLegacy16(rawFeatures) {
    const features = new Float32Array(16);
    for (let i = 0; i < 16; i += 1) {
      features[i] = clamp01(Number(rawFeatures?.[i] ?? 0));
    }

    const t0 = nowMs();
    let probs = null;
    let engineUsed = 'js-fallback';
    let backendUsed = 'js-fallback';

    if (this._worker && this._workerReady && this._workerLegacyReady) {
      try {
        const transferFeatures = new Float32Array(features);
        const out = await this._postToWorker(
          'predict_mlp',
          { features: transferFeatures, dims: [1, 16] },
          [transferFeatures.buffer]
        );
        probs = Array.from(out.probabilities, (v) => clamp01(Number(v)));
        engineUsed = 'onnxruntime-web-worker';
        backendUsed = 'onnxruntime-web-worker';
      } catch (workerErr) {
        this.initError = workerErr?.message || String(workerErr);
        probs = null;
      }
    }

    if (!probs && this.legacySession && this.ort) {
      try {
        const inputTensor = new this.ort.Tensor('float32', features, [1, 16]);
        const outputs = await this.legacySession.run({ features: inputTensor });
        const outTensor = outputs.probabilities || Object.values(outputs)[0];
        probs = Array.from(outTensor.data, (v) => clamp01(Number(v)));
        engineUsed = this.inferenceEngine;
        backendUsed = this.backend;
      } catch (runtimeErr) {
        this.initError = runtimeErr?.message || String(runtimeErr);
        probs = null;
      }
    }

    if (!probs) {
      probs = runJsFallbackForward(features);
      engineUsed = 'js-fallback';
      backendUsed = 'js-fallback';
    }

    const latencyMs = Number((nowMs() - t0).toFixed(2));
    const sumP = probs.reduce((a, b) => a + b, 0) || 1;
    const normalizedProbs = probs.map((p) => Number((p / sumP).toFixed(4)));

    const probabilities = {};
    let dominantIndex = 0;
    for (let c = 0; c < RISK_CLASSES.length; c += 1) {
      probabilities[RISK_CLASSES[c]] = normalizedProbs[c];
      if (normalizedProbs[c] > normalizedProbs[dominantIndex]) {
        dominantIndex = c;
      }
    }

    const severityPenalty = computeSeverityPenalty(features);
    const rawTrust = Math.round(100 * normalizedProbs[0] - severityPenalty);
    const trustScore = Math.max(0, Math.min(100, rawTrust));
    const riskLevel = computeRiskLevel(trustScore);
    const dominantRisk = RISK_CLASSES[dominantIndex];
    const topContributingFactors = computeTopContributingFactors(features, normalizedProbs);

    const featureMap = {};
    for (let i = 0; i < FEATURE_NAMES.length; i += 1) {
      featureMap[FEATURE_NAMES[i]] = Number(features[i].toFixed(3));
    }

    const result = {
      trustScore,
      riskLevel,
      probabilities,
      probabilitiesArray: normalizedProbs,
      dominantRisk,
      dominantRiskLabel: RISK_CLASS_LABELS[dominantRisk],
      topContributingFactors,
      features: Array.from(features, (v) => Number(v.toFixed(3))),
      featureMap,
      modelArch: 'mlp-16x24x5',
      backend: backendUsed,
      inferenceEngine: engineUsed,
      latencyMs,
      timestamp: new Date().toISOString(),
    };

    this.lastResult = result;
    return result;
  }

  async _evaluateTemporalTcn(rawSequence, activeSampleSteps = null) {
    const sequence = normalizeSequenceInput(rawSequence);

    const t0 = nowMs();
    let probs = null;
    let attn = null;
    let engineUsed = 'js-fallback';
    let backendUsed = 'js-fallback';

    if (this._worker && this._workerReady && this._workerTcnReady) {
      try {
        // Copy before transferring so `sequence` remains readable on main thread for attribution
        const transferSequence = new Float32Array(sequence);
        const out = await this._postToWorker(
          'predict_tcn',
          {
            sequence: transferSequence,
            dims: [1, TEMPORAL_WINDOW_STEPS, TEMPORAL_FEATURE_COUNT],
          },
          [transferSequence.buffer]
        );
        probs = Array.from(out.probabilities, (v) => clamp01(Number(v)));
        attn = out.attentionWeights
          ? Array.from(out.attentionWeights, (v) => clamp01(Number(v)))
          : new Array(TEMPORAL_WINDOW_STEPS).fill(1 / TEMPORAL_WINDOW_STEPS);
        engineUsed = 'onnxruntime-web-worker';
        backendUsed = 'onnxruntime-web-worker';
      } catch (workerErr) {
        this.initError = workerErr?.message || String(workerErr);
        probs = null;
        attn = null;
      }
    }

    if (!probs && this.session && this.ort) {
      try {
        const inputTensor = new this.ort.Tensor('float32', sequence, [
          1,
          TEMPORAL_WINDOW_STEPS,
          TEMPORAL_FEATURE_COUNT,
        ]);
        const outputs = await this.session.run({ sequence: inputTensor });
        const probTensor = outputs.probabilities || Object.values(outputs)[0];
        const attnTensor = outputs.attention_weights || Object.values(outputs)[1];
        probs = Array.from(probTensor.data, (v) => clamp01(Number(v)));
        attn = attnTensor
          ? Array.from(attnTensor.data, (v) => clamp01(Number(v)))
          : new Array(TEMPORAL_WINDOW_STEPS).fill(1 / TEMPORAL_WINDOW_STEPS);
        engineUsed = this.inferenceEngine;
        backendUsed = this.backend;
      } catch (runtimeErr) {
        this.initError = runtimeErr?.message || String(runtimeErr);
        probs = null;
        attn = null;
      }
    }

    if (!probs) {
      const fb = runTemporalTcnFallbackForward(sequence);
      probs = fb.probabilities;
      attn = fb.attentionWeights;
      engineUsed = 'js-fallback';
      backendUsed = 'js-fallback';
    }

    const latencyMs = Number((nowMs() - t0).toFixed(2));

    // Defensive normalization
    const sumP = probs.reduce((a, b) => a + b, 0) || 1;
    const normalizedProbs = probs.map((p) => Number((p / sumP).toFixed(4)));

    const sumA = attn.reduce((a, b) => a + b, 0) || 1;
    const attentionWeights = attn.map((a) => Number((a / sumA).toFixed(4)));

    const probabilities = {};
    let dominantIndex = 0;
    for (let c = 0; c < TEMPORAL_RISK_CLASSES.length; c += 1) {
      probabilities[TEMPORAL_RISK_CLASSES[c]] = normalizedProbs[c];
      if (normalizedProbs[c] > normalizedProbs[dominantIndex]) {
        dominantIndex = c;
      }
    }

    let peakSecondOffset = 0;
    for (let t = 1; t < attentionWeights.length; t += 1) {
      if (attentionWeights[t] > attentionWeights[peakSecondOffset]) {
        peakSecondOffset = t;
      }
    }
    const peakSecondsAgo = TEMPORAL_WINDOW_STEPS - 1 - peakSecondOffset;

    const severityPenalty = computeTemporalSeverityPenalty(sequence, normalizedProbs);
    const rawTrust = Math.round(100 * normalizedProbs[0] - severityPenalty);
    const trustScore = Math.max(0, Math.min(100, rawTrust));
    const riskLevel = computeRiskLevel(trustScore);
    const dominantRisk = TEMPORAL_RISK_CLASSES[dominantIndex];
    const cheatBenchState = computeCheatBenchState(
      normalizedProbs,
      dominantIndex,
      trustScore,
      attentionWeights
    );
    const topContributingFactors = computeTemporalTopContributingFactors(
      sequence,
      normalizedProbs,
      attentionWeights
    );
    const { features, featureMap } = summarizeTemporalFeatures(
      sequence,
      attentionWeights,
      activeSampleSteps
    );

    const result = {
      probabilities,
      probabilitiesArray: normalizedProbs,
      attentionWeights,
      peakSecondOffset,
      peakSecondsAgo,
      cheatBenchState,
      trustScore,
      riskLevel,
      dominantRisk,
      dominantRiskLabel: RISK_CLASS_LABELS[dominantRisk] || dominantRisk,
      topContributingFactors,
      features,
      featureMap,
      modelArch: 'tcn-attention-30x24',
      backend: backendUsed,
      inferenceEngine: engineUsed,
      latencyMs,
      timestamp: new Date().toISOString(),
    };

    this.lastResult = result;
    return result;
  }

  /**
   * Evaluates either:
   *  - A `TemporalRiskAggregator` instance (or object with `buildTemporalSequence()`) -> TCN-Attention [1, 30, 24]
   *  - A 720-float `Float32Array`/Array or `[30][24]` 2D sequence                     -> TCN-Attention [1, 30, 24]
   *  - A legacy 16-float `Float32Array`/Array                                         -> Legacy MLP [1, 16]
   */
  async evaluate(aggregatorOrInput, now = Date.now()) {
    if (!this.ready) {
      await this.init();
    }

    if (aggregatorOrInput && typeof aggregatorOrInput.buildTemporalSequence === 'function') {
      const seq = aggregatorOrInput.buildTemporalSequence(now);
      const activeSteps =
        typeof aggregatorOrInput._countActiveSeconds === 'function'
          ? aggregatorOrInput._countActiveSeconds(now)
          : null;
      return this._evaluateTemporalTcn(seq, activeSteps);
    }

    const isFlat720 =
      aggregatorOrInput &&
      typeof aggregatorOrInput.length === 'number' &&
      aggregatorOrInput.length === TEMPORAL_SEQ_LENGTH;
    const is2D30x24 =
      Array.isArray(aggregatorOrInput) &&
      aggregatorOrInput.length === TEMPORAL_WINDOW_STEPS &&
      Array.isArray(aggregatorOrInput[0]) &&
      aggregatorOrInput[0].length === TEMPORAL_FEATURE_COUNT;

    if (isFlat720 || is2D30x24) {
      return this._evaluateTemporalTcn(aggregatorOrInput);
    }

    return this._evaluateLegacy16(aggregatorOrInput);
  }

  dispose() {
    this._terminateWorker({ notifyDispose: true });
    for (const sess of [this.session, this.legacySession]) {
      if (sess && typeof sess.release === 'function') {
        try {
          sess.release();
        } catch {
          // Ignore release errors
        }
      }
    }
    this.session = null;
    this.legacySession = null;
    this.ready = false;
    this.backend = 'uninitialized';
    this.inferenceEngine = 'uninitialized';
  }
}

/**
 * Stateful 30-second sliding-window multimodal telemetry aggregator.
 * Produces both:
 *  - `buildTemporalSequence(now)`: 1 Hz `[30, 24]` `Float32Array(720)` for `integrity_temporal_tcn.onnx`
 *  - `buildFeatureVector(now)`:    legacy 16-dim `Float32Array(16)` for `integrity_decision.onnx`
 */
export class TemporalRiskAggregator {
  constructor({
    windowMs = 30_000,
    browserWindowMs = 120_000,
    accommodation = 'none',
    strictness = 'standard_mba',
  } = {}) {
    this.windowMs = windowMs;
    this.browserWindowMs = browserWindowMs;
    this.setAccommodation(accommodation);
    this.setStrictness(strictness);
    this.reset();
  }

  setAccommodation(presetOrObj) {
    if (typeof presetOrObj === 'string') {
      this.accommodation = ACCOMMODATION_PRESETS[presetOrObj] || ACCOMMODATION_PRESETS.none;
    } else if (presetOrObj && typeof presetOrObj === 'object') {
      this.accommodation = { ...ACCOMMODATION_PRESETS.none, ...presetOrObj };
    } else {
      this.accommodation = ACCOMMODATION_PRESETS.none;
    }
    return this.accommodation;
  }

  setStrictness(profileOrObj) {
    if (typeof profileOrObj === 'string') {
      this.strictness = STRICTNESS_PROFILES[profileOrObj] || STRICTNESS_PROFILES.standard_mba;
    } else if (profileOrObj && typeof profileOrObj === 'object') {
      this.strictness = { ...STRICTNESS_PROFILES.standard_mba, ...profileOrObj };
    } else {
      this.strictness = STRICTNESS_PROFILES.standard_mba;
    }
    return this.strictness;
  }

  reset() {
    this.visionSamples = [];
    this.audioSamples = [];
    this.browserEvents = [];
    this.companionSamples = [];
    this.latencySamples = [];
    this.keystrokeSamples = [];
    this.overlaySamples = [];
    this.gazeAwayStreakStart = null;
    this.environmentSpoofFlag = 0;
    this.companionState = {
      required: Boolean(this.strictness?.requireCompanion),
      connected: false,
      tamperScore: 0,
      lastSeenAt: null,
    };
  }

  _prune(now) {
    const cutoff = now - this.windowMs;
    const browserCutoff = now - this.browserWindowMs;

    while (this.visionSamples.length && this.visionSamples[0].ts < cutoff) {
      this.visionSamples.shift();
    }
    while (this.audioSamples.length && this.audioSamples[0].ts < cutoff) {
      this.audioSamples.shift();
    }
    while (this.companionSamples.length && this.companionSamples[0].ts < cutoff) {
      this.companionSamples.shift();
    }
    while (this.overlaySamples.length && this.overlaySamples[0].ts < cutoff) {
      this.overlaySamples.shift();
    }
    while (this.browserEvents.length && this.browserEvents[0].ts < browserCutoff) {
      this.browserEvents.shift();
    }
    while (this.latencySamples.length && this.latencySamples[0].ts < browserCutoff) {
      this.latencySamples.shift();
    }
    while (this.keystrokeSamples.length && this.keystrokeSamples[0].ts < browserCutoff) {
      this.keystrokeSamples.shift();
    }
  }

  pushVisionSample(vision = {}, now = Date.now()) {
    const gazeThresholdMs =
      (this.strictness.gazeThresholdSec || 3.0) *
      1000 *
      (this.accommodation.gazeToleranceMultiplier || 1.0);

    const lookingAwayNow = Boolean(vision.gaze?.lookingAway);
    let sustainedGazeAway = false;
    if (lookingAwayNow) {
      if (this.gazeAwayStreakStart === null) this.gazeAwayStreakStart = now;
      sustainedGazeAway = now - this.gazeAwayStreakStart >= gazeThresholdMs;
    } else {
      this.gazeAwayStreakStart = null;
    }

    const yaw = Math.abs(vision.headPose?.yaw ?? 0);
    const pitch = vision.headPose?.pitch ?? 0;
    const yawLimit = 32 * Math.min(1.6, Math.sqrt(this.accommodation.gazeToleranceMultiplier || 1));
    const headPoseExtreme = yaw > yawLimit || pitch < -25 || pitch > 28;

    let phoneConf = clamp01(vision.phoneObjectConf ?? vision.phone_object_conf ?? 0);
    let notesConf = clamp01(vision.notesBookConf ?? vision.notes_book_conf ?? 0);
    const objects = Array.isArray(vision.objects) ? vision.objects : [];
    for (const obj of objects) {
      const cat = obj.category || '';
      const conf = clamp01(obj.confidence ?? obj.score ?? 0);
      if (cat === 'phone') {
        phoneConf = Math.max(phoneConf, conf);
      } else if (cat === 'notes' || cat === 'secondary_screen') {
        notesConf = Math.max(notesConf, conf);
      }
    }

    // Financial calculator accommodation softens low-confidence small handheld false alarms
    if (this.accommodation.allowExternalCalculator && phoneConf > 0 && phoneConf < 0.65) {
      phoneConf *= 0.45;
    }

    const handSuspicious = Boolean(
      vision.hands?.nearEarOrFace || vision.hands?.holdingObjectZone || vision.hands?.offDesk
    );

    const identityDrift = clamp01(
      vision.identityDrift ??
        vision.identity_drift_score ??
        vision.biometrics?.identityDrift ??
        0
    );

    const livenessSpoofProb = clamp01(
      vision.livenessSpoofProb ??
        vision.liveness_spoof_prob ??
        vision.spoofProbability ??
        vision.liveness?.spoofProbability ??
        vision.liveness?.spoofProb ??
        vision.biometrics?.spoofProbability ??
        (vision.liveness?.isSpoof ? 0.9 : 0)
    );

    let handObjectInteraction = clamp01(
      vision.handObjectInteraction ??
        vision.hand_object_interaction ??
        vision.hoiScore ??
        vision.hands?.handObjectInteraction ??
        vision.hands?.hoiScore ??
        vision.hoi?.score ??
        0
    );
    if (handObjectInteraction === 0 && vision.hands?.holdingObjectZone && (phoneConf > 0.35 || notesConf > 0.35)) {
      handObjectInteraction = clamp01(Math.max(phoneConf, notesConf) * 0.85);
    }

    const overlayGazeDomMismatch = clamp01(
      vision.overlayGazeDomMismatch ??
        vision.overlay_gaze_dom_mismatch ??
        vision.gaze?.overlayGazeDomMismatch ??
        vision.gaze?.overlayMismatch ??
        vision.gaze?.offDomFixation ??
        0
    );

    let lightingQualityDeficit =
      vision.lightingQualityDeficit ??
      vision.lighting_quality_deficit ??
      vision.lightingDeficit ??
      vision.lighting?.lightingDeficit ??
      vision.lighting?.deficit ??
      null;
    if (lightingQualityDeficit === null) {
      if (vision.lightingQuality != null) {
        lightingQualityDeficit = 1 - Number(vision.lightingQuality);
      } else if (vision.lighting?.lightingQuality != null) {
        lightingQualityDeficit = 1 - Number(vision.lighting.lightingQuality);
      } else if (vision.lighting?.meanLuma != null) {
        lightingQualityDeficit = (85 - Number(vision.lighting.meanLuma)) / 70;
      } else {
        lightingQualityDeficit = 0;
      }
    }

    this.visionSamples.push({
      ts: now,
      faceMissing: (vision.faceCount ?? 1) === 0 ? 1 : 0,
      multiFace: (vision.faceCount ?? 1) >= 2 ? 1 : 0,
      sustainedGazeAway: sustainedGazeAway ? 1 : 0,
      headPoseExtreme: headPoseExtreme ? 1 : 0,
      identityDrift,
      livenessSpoofProb,
      phoneConf,
      notesConf,
      handSuspicious: handSuspicious ? 1 : 0,
      handObjectInteraction,
      overlayGazeDomMismatch,
      lightingQualityDeficit: clamp01(Number(lightingQualityDeficit)),
    });

    this._prune(now);
  }

  pushVision(vision = {}, now = Date.now()) {
    return this.pushVisionSample(vision, now);
  }

  pushAudioSample(audio = {}, now = Date.now()) {
    const speechActive = Boolean(
      audio.speechActive ||
        audio.classification === 'speech_self' ||
        audio.classification === 'whisper' ||
        audio.classification === 'external_voice_suspected' ||
        audio.secondSpeakerDetected
    );

    let lipSyncMismatch = Boolean(
      audio.lipSyncMismatch || audio.classification === 'external_voice_suspected'
    );

    let speakerVoiceprintDrift = clamp01(
      audio.speakerVoiceprintDrift ??
        audio.speaker_voiceprint_drift ??
        audio.voiceprintDrift ??
        audio.voiceprint?.drift ??
        (audio.secondSpeakerDetected ? 0.85 : 0)
    );

    // Screen reader accommodation legitimately creates synthesized speech without lip motion
    if (this.accommodation.allowScreenReader) {
      lipSyncMismatch = false;
      speakerVoiceprintDrift = 0;
    }

    const speechProbability = clamp01(
      audio.sileroProb ?? audio.speechProbability ?? (speechActive ? 0.85 : 0)
    );

    this.audioSamples.push({
      ts: now,
      speechActive: speechActive ? 1 : 0,
      lipSyncMismatch: lipSyncMismatch ? 1 : 0,
      speakerVoiceprintDrift,
      confidence: speechProbability,
    });

    this._prune(now);
  }

  pushAudio(audio = {}, now = Date.now()) {
    return this.pushAudioSample(audio, now);
  }

  pushBrowserEvent(eventType, metadata = {}, now = Date.now()) {
    const type = String(eventType || '').toLowerCase();

    if (
      type.includes('virtual_camera') ||
      type.includes('multi_monitor') ||
      type.includes('vm_renderer') ||
      type.includes('environment_spoof')
    ) {
      this.environmentSpoofFlag = 1;
    }

    if (type.includes('overlay') || type.includes('off_dom')) {
      const score = clamp01(
        Number(metadata.overlayGazeDomMismatch ?? metadata.score ?? metadata.confidence ?? 0.85)
      );
      this.overlaySamples.push({ ts: now, score });
    }

    if (
      type.includes('keystroke') ||
      type.includes('typing_anomaly') ||
      type.includes('synthetic_input') ||
      metadata.keystrokeAnomalyScore != null
    ) {
      const kScore = clamp01(
        Number(metadata.keystrokeAnomalyScore ?? metadata.anomalyScore ?? metadata.confidence ?? 0.82)
      );
      this.keystrokeSamples.push({ ts: now, score: kScore });
    }

    let bucket = null;
    if (type.includes('tab_switch') || type.includes('visibility') || type.includes('blur')) {
      bucket = 'tab_blur';
    } else if (type.includes('fullscreen') || type.includes('screen_share')) {
      bucket = 'fullscreen_exit';
    } else if (
      type.includes('clipboard') ||
      type.includes('copy') ||
      type.includes('paste') ||
      type.includes('cut') ||
      type.includes('devtools') ||
      type.includes('synthetic_input') ||
      type.includes('shortcut') ||
      type.includes('contextmenu')
    ) {
      bucket = 'clipboard_devtools';
    }

    if (bucket) {
      this.browserEvents.push({
        ts: now,
        bucket,
        eventType: type,
        weight: Number(metadata.weight ?? 1),
      });
    }

    this._prune(now);
  }

  setEnvironmentDiagnostics(diagnostics = {}) {
    const spoofDetected = Boolean(
      diagnostics.virtualCameraDetected ||
        diagnostics.multiMonitorDetected ||
        diagnostics.vmRendererDetected
    );
    this.environmentSpoofFlag = spoofDetected ? 1 : 0;
  }

  pushCompanionSample(payload = {}, now = Date.now()) {
    let tamper = clamp01(payload.tamperScore ?? payload.companionTamperScore ?? 0);
    const status = String(payload.status || 'ok').toLowerCase();
    const tiltDelta = Math.abs(Number(payload.tiltDelta ?? 0));

    if (
      status === 'disconnected' ||
      status === 'backgrounded' ||
      payload.backgrounded ||
      payload.disconnected
    ) {
      tamper = 1.0;
    } else if (status === 'moved' || status === 'tilted' || tiltDelta > 18) {
      tamper = Math.max(tamper, Math.min(1.0, 0.55 + Math.max(0, tiltDelta - 18) / 60));
    } else if (tiltDelta > 10) {
      tamper = Math.max(tamper, 0.25);
    }

    let phoneConf = 0;
    let notesConf = 0;
    if (Array.isArray(payload.objects)) {
      for (const obj of payload.objects) {
        const conf = clamp01(obj.confidence ?? obj.score ?? 0);
        const cat = obj.category || '';
        const label = String(obj.label || '').toLowerCase();
        if (cat === 'phone' || label.includes('phone')) {
          phoneConf = Math.max(phoneConf, conf);
        } else if (
          cat === 'notes' ||
          cat === 'secondary_screen' ||
          label.includes('book') ||
          label.includes('laptop') ||
          label.includes('tablet')
        ) {
          notesConf = Math.max(notesConf, conf);
        }
      }
    }

    const companionObjectConf = clamp01(
      payload.companionObjectConf ??
        payload.companion_object_conf ??
        Math.max(phoneConf, notesConf)
    );
    const motionScore = clamp01(Number(payload.motionScore ?? 0));
    const explicitDisagreement = clamp01(
      Number(payload.dualCamDisagreement ?? payload.dual_cam_disagreement ?? 0)
    );

    this.companionState = {
      ...this.companionState,
      connected: status !== 'disconnected',
      tamperScore: tamper,
      lastSeenAt: now,
    };

    this.companionSamples.push({
      ts: now,
      tamper,
      phoneConf,
      notesConf,
      companionObjectConf,
      motionScore,
      dualCamDisagreement: explicitDisagreement,
    });

    this._prune(now);
  }

  pushCompanion(payload = {}, now = Date.now()) {
    return this.pushCompanionSample(payload, now);
  }

  pushAnswerLatency(anomalyScore, now = Date.now()) {
    this.latencySamples.push({
      ts: now,
      score: clamp01(Number(anomalyScore ?? 0)),
    });
    this._prune(now);
  }

  pushKeystrokeAnomaly(anomalyScore, now = Date.now()) {
    this.keystrokeSamples.push({
      ts: now,
      score: clamp01(Number(anomalyScore ?? 0)),
    });
    this._prune(now);
  }

  /**
   * Deterministic Red-Team Demo Trigger helper so faculty/reviewers can exercise
   * the real ONNX Runtime Web TCN-Attention model live across all 9 threat scenarios.
   */
  injectDemoScenario(scenario, now = Date.now()) {
    if (scenario === 'reset' || scenario === 'clear') {
      this.reset();
      return;
    }

    if (scenario === 'phone_detected') {
      for (let k = 0; k < 6; k += 1) {
        this.pushVisionSample(
          {
            faceCount: 1,
            gaze: { lookingAway: true },
            headPose: { yaw: 24, pitch: -22, roll: 4 },
            hands: { holdingObjectZone: true, offDesk: true, handObjectInteraction: 0.86 },
            objects: [{ label: 'cell phone', category: 'phone', confidence: 0.91 }],
          },
          now - (5 - k) * 900
        );
      }
    } else if (scenario === 'gaze_notes') {
      this.gazeAwayStreakStart = now - 9000;
      for (let k = 0; k < 8; k += 1) {
        this.pushVisionSample(
          {
            faceCount: 1,
            gaze: { lookingAway: true },
            headPose: { yaw: 40, pitch: -28, roll: 5 },
            hands: { holdingObjectZone: true, handObjectInteraction: 0.78 },
            objects: [{ label: 'book', category: 'notes', confidence: 0.84 }],
          },
          now - (7 - k) * 900
        );
      }
    } else if (scenario === 'external_voice') {
      for (let k = 0; k < 8; k += 1) {
        this.pushAudioSample(
          {
            speechActive: true,
            lipSyncMismatch: true,
            classification: 'external_voice_suspected',
            speechProbability: 0.92,
          },
          now - (7 - k) * 600
        );
      }
    } else if (scenario === 'multi_face') {
      for (let k = 0; k < 6; k += 1) {
        this.pushVisionSample(
          {
            faceCount: 2,
            gaze: { lookingAway: true },
            headPose: { yaw: 18, pitch: 0, roll: 0 },
          },
          now - (5 - k) * 700
        );
      }
    } else if (scenario === 'tab_switch') {
      this.pushBrowserEvent('tab_switch', { weight: 1 }, now - 4000);
      this.pushBrowserEvent('window_blur', { weight: 1 }, now - 2500);
      this.pushBrowserEvent('fullscreen_exit', { weight: 1 }, now - 1500);
      this.pushBrowserEvent('clipboard_paste', { weight: 1 }, now - 500);
    } else if (scenario === 'companion_tamper') {
      this.pushCompanionSample({ status: 'backgrounded', tiltDelta: 42, backgrounded: true }, now);
    } else if (scenario === 'face_spoof') {
      for (let k = 0; k < 6; k += 1) {
        this.pushVisionSample(
          {
            faceCount: 1,
            gaze: { lookingAway: false },
            headPose: { yaw: 3, pitch: -2, roll: 0 },
            identityDrift: 0.84,
            livenessSpoofProb: 0.92,
          },
          now - (5 - k) * 900
        );
      }
    } else if (scenario === 'second_speaker') {
      for (let k = 0; k < 7; k += 1) {
        this.pushAudioSample(
          {
            speechActive: true,
            lipSyncMismatch: false,
            speechProbability: 0.91,
            speakerVoiceprintDrift: 0.88,
            secondSpeakerDetected: true,
            classification: 'speech_self',
          },
          now - (6 - k) * 700
        );
      }
    } else if (scenario === 'invisible_overlay') {
      for (let k = 0; k < 7; k += 1) {
        const ts = now - (6 - k) * 900;
        this.pushVisionSample(
          {
            faceCount: 1,
            gaze: { lookingAway: false, overlayGazeDomMismatch: 0.89 },
            headPose: { yaw: 6, pitch: -4, roll: 0 },
            overlayGazeDomMismatch: 0.89,
          },
          ts
        );
        if (k >= 2) {
          this.pushAnswerLatency(0.86, ts);
          this.pushKeystrokeAnomaly(0.80, ts);
        }
      }
    }
  }

  _countActiveSeconds(now = Date.now()) {
    const active = new Set();
    const recordTs = (ts) => {
      const ageMs = now - ts;
      if (ageMs >= 0 && ageMs < this.windowMs) {
        active.add(Math.min(TEMPORAL_WINDOW_STEPS - 1, Math.floor(ageMs / 1000)));
      }
    };
    for (const s of this.visionSamples) recordTs(s.ts);
    for (const s of this.audioSamples) recordTs(s.ts);
    for (const s of this.companionSamples) recordTs(s.ts);
    return active.size || TEMPORAL_WINDOW_STEPS;
  }

  /**
   * Builds the 1 Hz `[30, 24]` temporal sequence (`Float32Array(720)`) for
   * `integrity_temporal_tcn.onnx` over `[now - 29s .. now]`.
   * Timestep `t = 0` is 29 seconds ago; `t = 29` is the current second.
   */
  buildTemporalSequence(now = Date.now()) {
    this._prune(now);

    const T = TEMPORAL_WINDOW_STEPS;
    const F = TEMPORAL_FEATURE_COUNT;
    const seq = new Float32Array(T * F);

    const toBucket = (ts) => {
      const ageMs = now - ts;
      if (ageMs < 0) return T - 1;
      if (ageMs >= this.windowMs) return -1;
      const secAgo = Math.floor(ageMs / 1000);
      const b = T - 1 - secAgo;
      return b < 0 ? 0 : b >= T ? T - 1 : b;
    };

    // Per-second accumulators for vision, audio, companion
    const vCount = new Uint16Array(T);
    const vFaceMiss = new Float32Array(T);
    const vMultiFace = new Float32Array(T);
    const vGaze = new Float32Array(T);
    const vHead = new Float32Array(T);
    const vIdDrift = new Float32Array(T);
    const vSpoof = new Float32Array(T);
    const vPhone = new Float32Array(T);
    const vNotes = new Float32Array(T);
    const vHand = new Float32Array(T);
    const vHoi = new Float32Array(T);
    const vOverlay = new Float32Array(T);
    const vLight = new Float32Array(T);

    for (const s of this.visionSamples) {
      const t = toBucket(s.ts);
      if (t < 0) continue;
      vCount[t] += 1;
      vFaceMiss[t] += s.faceMissing;
      vMultiFace[t] += s.multiFace;
      vGaze[t] += s.sustainedGazeAway;
      vHead[t] += s.headPoseExtreme;
      if (s.identityDrift > vIdDrift[t]) vIdDrift[t] = s.identityDrift;
      if (s.livenessSpoofProb > vSpoof[t]) vSpoof[t] = s.livenessSpoofProb;
      if (s.phoneConf > vPhone[t]) vPhone[t] = s.phoneConf;
      if (s.notesConf > vNotes[t]) vNotes[t] = s.notesConf;
      vHand[t] += s.handSuspicious;
      if (s.handObjectInteraction > vHoi[t]) vHoi[t] = s.handObjectInteraction;
      if (s.overlayGazeDomMismatch > vOverlay[t]) vOverlay[t] = s.overlayGazeDomMismatch;
      vLight[t] += s.lightingQualityDeficit;
    }

    const gazeTol = this.accommodation.gazeToleranceMultiplier || 1.0;
    for (let t = 0; t < T; t += 1) {
      if (vCount[t] > 0) {
        const c = vCount[t];
        const base = t * F;
        seq[base + 0] = clamp01(vFaceMiss[t] / c);
        seq[base + 1] = clamp01(vMultiFace[t] / c);
        seq[base + 2] = clamp01(vGaze[t] / c / (gazeTol > 1 ? gazeTol : 1));
        seq[base + 3] = clamp01(vHead[t] / c / (gazeTol > 1 ? Math.sqrt(gazeTol) : 1));
        seq[base + 4] = clamp01(vIdDrift[t]);
        seq[base + 5] = clamp01(vSpoof[t]);
        seq[base + 6] = clamp01(vPhone[t]);
        seq[base + 7] = clamp01(vNotes[t]);
        seq[base + 8] = clamp01(vHand[t] / c);
        seq[base + 9] = clamp01(vHoi[t]);
        seq[base + 20] = clamp01(vOverlay[t]);
        seq[base + 23] = clamp01(vLight[t] / c);
      }
    }

    // Bridge 1-second gaps between adjacent continuous vision samples (e.g. 1.5s poll loop)
    for (let t = 1; t < T - 1; t += 1) {
      if (vCount[t] === 0 && vCount[t - 1] > 0 && vCount[t + 1] > 0) {
        const prev = (t - 1) * F;
        const curr = t * F;
        const next = (t + 1) * F;
        for (const f of [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 20, 23]) {
          seq[curr + f] = 0.5 * (seq[prev + f] + seq[next + f]);
        }
      }
    }

    // Audio per-second buckets
    const aCount = new Uint16Array(T);
    const aSpeech = new Float32Array(T);
    const aMismatch = new Float32Array(T);
    const aVoiceprint = new Float32Array(T);

    for (const s of this.audioSamples) {
      const t = toBucket(s.ts);
      if (t < 0) continue;
      aCount[t] += 1;
      aSpeech[t] += Math.max(s.speechActive * 0.75, s.confidence);
      aMismatch[t] += s.lipSyncMismatch;
      if (s.speakerVoiceprintDrift > aVoiceprint[t]) aVoiceprint[t] = s.speakerVoiceprintDrift;
    }

    const audioTol = this.accommodation.audioToleranceMultiplier || 1.0;
    for (let t = 0; t < T; t += 1) {
      if (aCount[t] > 0) {
        const c = aCount[t];
        const base = t * F;
        let speechVal = clamp01(aSpeech[t] / c);
        let mismatchVal = clamp01(aMismatch[t] / c);
        let voiceDriftVal = clamp01(aVoiceprint[t]);
        if (audioTol > 1.0) {
          speechVal = clamp01(speechVal / audioTol);
          if (this.accommodation.allowScreenReader) {
            mismatchVal = 0;
            voiceDriftVal = 0;
          } else {
            mismatchVal = clamp01(mismatchVal / Math.sqrt(audioTol));
          }
        }
        seq[base + 10] = speechVal;
        seq[base + 11] = mismatchVal;
        seq[base + 12] = voiceDriftVal;
      }
    }

    // Companion camera per-second buckets + automatic dual-camera disagreement check
    for (const c of this.companionSamples) {
      const t = toBucket(c.ts);
      if (t < 0) continue;
      const base = t * F;
      seq[base + 6] = Math.max(seq[base + 6], clamp01(c.phoneConf));
      seq[base + 7] = Math.max(seq[base + 7], clamp01(c.notesConf));
      seq[base + 17] = Math.max(seq[base + 17], clamp01(c.tamper));
      seq[base + 18] = Math.max(seq[base + 18], clamp01(c.companionObjectConf));

      let disagreement = c.dualCamDisagreement;
      const frontCalm =
        seq[base + 2] < 0.25 && seq[base + 6] < 0.25 && seq[base + 8] < 0.25;
      if (frontCalm && (c.companionObjectConf > 0.45 || c.motionScore > 0.55)) {
        disagreement = Math.max(
          disagreement,
          clamp01(Math.max(c.companionObjectConf * 0.9, c.motionScore > 0.55 ? c.motionScore : 0))
        );
      }
      seq[base + 19] = Math.max(seq[base + 19], clamp01(disagreement));
    }

    // Explicit overlay events (if pushed via pushBrowserEvent)
    for (const ov of this.overlaySamples) {
      const t = toBucket(ov.ts);
      if (t < 0) continue;
      for (let dt = 0; dt < 3 && t + dt < T; dt += 1) {
        const base = (t + dt) * F;
        seq[base + 20] = Math.max(seq[base + 20], ov.score * (1 - dt * 0.12));
      }
    }

    // Discrete browser events (localized impact footprint + cumulative normalization)
    let tabCum = 0;
    let fsCum = 0;
    let clipCum = 0;
    for (const ev of this.browserEvents) {
      if (ev.bucket === 'tab_blur') tabCum += ev.weight;
      else if (ev.bucket === 'fullscreen_exit') fsCum += ev.weight;
      else if (ev.bucket === 'clipboard_devtools') clipCum += ev.weight;

      const t = toBucket(ev.ts);
      if (t >= 0) {
        const idx = ev.bucket === 'tab_blur' ? 13 : ev.bucket === 'fullscreen_exit' ? 14 : 15;
        const norm =
          ev.bucket === 'tab_blur'
            ? clamp01(Math.max(0.62, tabCum / 3))
            : ev.bucket === 'fullscreen_exit'
              ? clamp01(Math.max(0.65, fsCum / 2))
              : clamp01(Math.max(0.58, clipCum / 3));
        // Paint a compact 4-second violation footprint at the event's exact temporal location
        for (let dt = 0; dt < 4 && t + dt < T; dt += 1) {
          const base = (t + dt) * F;
          seq[base + idx] = Math.max(seq[base + idx], clamp01(norm * (1 - dt * 0.08)));
        }
      } else {
        // Event is older than 30s but still inside 120s browser memory window: subtle residual at t=0..1
        const idx = ev.bucket === 'tab_blur' ? 13 : ev.bucket === 'fullscreen_exit' ? 14 : 15;
        const norm =
          ev.bucket === 'tab_blur'
            ? clamp01(tabCum / 3)
            : ev.bucket === 'fullscreen_exit'
              ? clamp01(fsCum / 2)
              : clamp01(clipCum / 3);
        seq[0 * F + idx] = Math.max(seq[0 * F + idx], norm * 0.45);
        seq[1 * F + idx] = Math.max(seq[1 * F + idx], norm * 0.35);
      }
    }

    // Persistent environment spoof flag (virtual cam / VM / multi-monitor)
    if (this.environmentSpoofFlag > 0) {
      for (let t = 0; t < T; t += 1) {
        seq[t * F + 16] = clamp01(this.environmentSpoofFlag);
      }
    }

    // Keystroke rhythm anomaly samples (idx 21)
    for (const k of this.keystrokeSamples) {
      const t = toBucket(k.ts);
      if (t >= 0) {
        for (let dt = 0; dt < 3 && t + dt < T; dt += 1) {
          const base = (t + dt) * F;
          seq[base + 21] = Math.max(seq[base + 21], clamp01(k.score * (1 - dt * 0.1)));
        }
      }
    }

    // Answer latency anomaly samples (idx 22)
    for (const l of this.latencySamples) {
      const t = toBucket(l.ts);
      if (t >= 0) {
        for (let dt = 0; dt < 3 && t + dt < T; dt += 1) {
          const base = (t + dt) * F;
          seq[base + 22] = Math.max(seq[base + 22], clamp01(l.score * (1 - dt * 0.1)));
        }
      }
    }

    return seq;
  }

  /**
   * Backward-compatible 16-dimensional aggregated feature vector for legacy `integrity_decision.onnx`.
   */
  buildFeatureVector(now = Date.now()) {
    this._prune(now);

    const vLen = this.visionSamples.length;
    let faceMissing = 0;
    let multiFace = 0;
    let gazeAway = 0;
    let headExtreme = 0;
    let identityDriftMax = 0;
    let phoneConfMax = 0;
    let notesConfMax = 0;
    let handSuspicious = 0;

    if (vLen > 0) {
      for (const s of this.visionSamples) {
        faceMissing += s.faceMissing;
        multiFace += s.multiFace;
        gazeAway += s.sustainedGazeAway;
        headExtreme += s.headPoseExtreme;
        identityDriftMax = Math.max(identityDriftMax, s.identityDrift);
        phoneConfMax = Math.max(phoneConfMax, s.phoneConf);
        notesConfMax = Math.max(notesConfMax, s.notesConf);
        handSuspicious += s.handSuspicious;
      }
      faceMissing /= vLen;
      multiFace /= vLen;
      gazeAway /= vLen;
      headExtreme /= vLen;
      handSuspicious /= vLen;
    }

    const gazeTol = this.accommodation.gazeToleranceMultiplier || 1.0;
    if (gazeTol > 1.0) {
      gazeAway = clamp01(gazeAway / gazeTol);
      headExtreme = clamp01(headExtreme / Math.sqrt(gazeTol));
    }

    const aLen = this.audioSamples.length;
    let audioSpeech = 0;
    let audioMismatch = 0;
    if (aLen > 0) {
      let speechCount = 0;
      let mismatchCount = 0;
      for (const s of this.audioSamples) {
        speechCount += s.speechActive;
        mismatchCount += s.lipSyncMismatch;
      }
      audioSpeech = speechCount / aLen;
      audioMismatch = speechCount > 0 ? mismatchCount / speechCount : 0;
    }

    const audioTol = this.accommodation.audioToleranceMultiplier || 1.0;
    if (audioTol > 1.0) {
      audioSpeech = clamp01(audioSpeech / audioTol);
      if (this.accommodation.allowScreenReader) {
        audioMismatch = 0;
      } else {
        audioMismatch = clamp01(audioMismatch / Math.sqrt(audioTol));
      }
    }

    let companionTamper = 0;
    for (const c of this.companionSamples) {
      companionTamper = Math.max(companionTamper, c.tamper);
      phoneConfMax = Math.max(phoneConfMax, c.phoneConf);
      notesConfMax = Math.max(notesConfMax, c.notesConf);
    }

    let tabBlurCount = 0;
    let fullscreenExitCount = 0;
    let clipboardDevtoolsCount = 0;
    for (const ev of this.browserEvents) {
      if (ev.bucket === 'tab_blur') tabBlurCount += ev.weight;
      else if (ev.bucket === 'fullscreen_exit') fullscreenExitCount += ev.weight;
      else if (ev.bucket === 'clipboard_devtools') clipboardDevtoolsCount += ev.weight;
    }

    let answerLatencyMax = 0;
    for (const l of this.latencySamples) {
      answerLatencyMax = Math.max(answerLatencyMax, l.score);
    }

    const vec = new Float32Array(16);
    vec[0] = clamp01(faceMissing);
    vec[1] = clamp01(multiFace);
    vec[2] = clamp01(gazeAway);
    vec[3] = clamp01(headExtreme);
    vec[4] = clamp01(identityDriftMax);
    vec[5] = clamp01(phoneConfMax);
    vec[6] = clamp01(notesConfMax);
    vec[7] = clamp01(handSuspicious);
    vec[8] = clamp01(audioSpeech);
    vec[9] = clamp01(audioMismatch);
    vec[10] = clamp01(tabBlurCount / 3);
    vec[11] = clamp01(fullscreenExitCount / 2);
    vec[12] = clamp01(clipboardDevtoolsCount / 3);
    vec[13] = clamp01(this.environmentSpoofFlag);
    vec[14] = clamp01(companionTamper);
    vec[15] = clamp01(answerLatencyMax);

    return vec;
  }

  getWindowStats(now = Date.now()) {
    this._prune(now);
    return {
      visionSampleCount: this.visionSamples.length,
      audioSampleCount: this.audioSamples.length,
      browserEventCount: this.browserEvents.length,
      companionSampleCount: this.companionSamples.length,
      keystrokeSampleCount: this.keystrokeSamples.length,
      accommodationId: this.accommodation.id,
      strictnessId: this.strictness.id,
    };
  }

  async evaluateWith(engine, now = Date.now()) {
    const decision = await engine.evaluate(this, now);
    return {
      ...decision,
      windowStats: this.getWindowStats(now),
    };
  }
}

export const defaultDecisionEngine = new OnnxDecisionEngine();
export default OnnxDecisionEngine;
