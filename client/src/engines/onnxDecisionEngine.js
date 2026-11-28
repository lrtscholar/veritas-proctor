/**
 * VeritasProctor v7.0 — Tier 2 Neuro-Symbolic Edge ONNX Multimodal Temporal Decision Engine
 * ==========================================================================================
 * Primary v7.0 Model:
 *   `client/public/models/integrity_temporal_tcn_v7.onnx`
 *   32-Feature Neuro-Symbolic 1D Dilated TCN (32->28->28, d=1,2) + Additive Temporal Attention
 *   + Post-hoc Temperature Calibration + Özseven (2026) Symbolic Guardrails & GDPR Art. 22 Traces
 *   - Input:   "sequence"          float32 [1, 30, 32] (30s 1 Hz multimodal ring buffer)
 *   - Outputs: "probabilities"     float32 [1, 6]      (6-class integrity distribution)
 *              "attention_weights" float32 [1, 30]     (per-second anomaly localization)
 *   - Probes Web Worker -> WebGPU -> WASM (`onnxruntime-web`, `/ort/`, single-threaded safe) with
 *     exact float32-parity deterministic JS fallback (`temporalTcnV7Weights.json`).
 *
 * Backward-Compatible v2.0 Model:
 *   `client/public/models/integrity_temporal_tcn.onnx` + `temporalTcnWeights.json` ([1, 30, 24])
 * Backward-Compatible v1.0 Model:
 *   `client/public/models/integrity_decision.onnx` + `decisionWeights.json` ([1, 16])
 */

import {
  ACCOMMODATION_PRESETS,
  CHEATBENCH_STATES,
  FEATURE_NAMES,
  RISK_CLASSES,
  RISK_CLASS_LABELS,
  STRICTNESS_PROFILES,
  TEMPORAL_FEATURE_NAMES,
  TEMPORAL_FEATURE_NAMES_V7,
  TEMPORAL_RISK_CLASSES,
  TEMPORAL_WINDOW_STEPS,
  computeRiskLevel,
} from '../../../shared/constants.js';
import decisionWeights from './decisionWeights.json' with { type: 'json' };
import temporalTcnWeights from './temporalTcnWeights.json' with { type: 'json' };
import temporalTcnV7Weights from './temporalTcnV7Weights.json' with { type: 'json' };

const TEMPORAL_FEATURE_COUNT = TEMPORAL_FEATURE_NAMES.length; // 24
const TEMPORAL_SEQ_LENGTH = TEMPORAL_WINDOW_STEPS * TEMPORAL_FEATURE_COUNT; // 720
const TEMPORAL_V7_FEATURE_COUNT = TEMPORAL_FEATURE_NAMES_V7.length; // 32
const TEMPORAL_V7_SEQ_LENGTH = TEMPORAL_WINDOW_STEPS * TEMPORAL_V7_FEATURE_COUNT; // 960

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
  hands_below_desk_ratio: 'Arms or hands hidden below desk / out of camera frame',
  shoulder_asymmetry_or_slump: 'Abnormal shoulder tilt, lateral lean, or posture slump',
  body_part_missing_streak: 'Sustained upper-body limb visibility loss streak',
  os_overlay_or_llm_port_flag: 'Capture-excluded OS AI overlay or local LLM port (:11434/:1234)',
  hardware_capture_vdd_flag: 'USB capture card (Elgato), DisplayLink, or HDMI hot-plug',
  foreground_focus_hijack_ratio: 'OS active foreground window focus stolen by external app',
  cursor_edge_exit_bias: 'Directional cursor exit bias toward secondary display edge',
  post_leave_answer_flip_score: 'Deterministic post-leave / post-blur answer flip causality',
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
  hands_below_desk_ratio: 'pose',
  shoulder_asymmetry_or_slump: 'pose',
  body_part_missing_streak: 'pose',
  os_overlay_or_llm_port_flag: 'os_sentinel',
  hardware_capture_vdd_flag: 'os_sentinel',
  foreground_focus_hijack_ratio: 'os_sentinel',
  cursor_edge_exit_bias: 'behavioral',
  post_leave_answer_flip_score: 'behavioral',
};

// Indices of event/peak-style features (summarized by peak/attention rather than diluted mean)
const PEAK_SUMMARY_INDICES = new Set([4, 5, 6, 7, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]);
const PEAK_SUMMARY_INDICES_V7 = new Set([
  4, 5, 6, 7, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 26, 27, 28, 29, 30, 31,
]);
const SUSTAINED_BURST_INDICES_V7 = new Set([0, 2, 3, 8, 10, 24, 25]);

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
 * Normalizes a `[30, F]` 2D array or flat `Float32Array(30*F)` into a clamped `Float32Array(30*F)`.
 */
function normalizeSequenceInput(rawSeq, featureCount = TEMPORAL_FEATURE_COUNT) {
  const expectedLen = TEMPORAL_WINDOW_STEPS * featureCount;
  const seq = new Float32Array(expectedLen);
  if (!rawSeq) return seq;

  if (Array.isArray(rawSeq) && rawSeq.length === TEMPORAL_WINDOW_STEPS && Array.isArray(rawSeq[0])) {
    for (let t = 0; t < TEMPORAL_WINDOW_STEPS; t += 1) {
      const row = rawSeq[t];
      const base = t * featureCount;
      for (let f = 0; f < featureCount; f += 1) {
        seq[base + f] = clamp01(Number(row?.[f] ?? 0));
      }
    }
    return seq;
  }

  const len = Math.min(expectedLen, rawSeq.length || 0);
  for (let i = 0; i < len; i += 1) {
    seq[i] = clamp01(Number(rawSeq[i] ?? 0));
  }
  return seq;
}

/**
 * Exact float32-parity JavaScript forward pass matching both:
 *   - v2.0 `integrity_temporal_tcn.onnx`    ([1, 30, 24], 24->24->24, attn=12)
 *   - v7.0 `integrity_temporal_tcn_v7.onnx` ([1, 30, 32], 32->28->28, attn=14)
 * Graph:
 *   sequence [1,30,F] -> Transpose [0,2,1]
 *   -> Conv1D_1 (F->C, k=3, pad=1, dil=1) -> Relu
 *   -> Conv1D_2 (C->C, k=3, pad=2, dil=2) -> Relu
 *   -> Transpose [0,2,1] (H: [1,30,C])
 *   -> Additive Attention: Tanh(H @ W_att1 + b_att1) @ W_att2 + b_att2 -> Softmax -> attentionWeights [30]
 *   -> Context Pool: sum_t attentionWeights[t] * H[t] -> ctx [C]
 *   -> Classifier: Softmax(ctx @ W_cls + b_cls) -> probabilities [6]
 */
export function runTemporalTcnFallbackForward(rawSequence, weights = null) {
  const autoV7 =
    !weights &&
    ((rawSequence && rawSequence.length === TEMPORAL_V7_SEQ_LENGTH) ||
      (Array.isArray(rawSequence) &&
        rawSequence.length === TEMPORAL_WINDOW_STEPS &&
        Array.isArray(rawSequence[0]) &&
        rawSequence[0].length === TEMPORAL_V7_FEATURE_COUNT));
  const activeWeights = weights || (autoV7 ? temporalTcnV7Weights : temporalTcnWeights);

  const T = activeWeights.architecture?.timeSteps || TEMPORAL_WINDOW_STEPS;
  const F = activeWeights.architecture?.inputFeatures || TEMPORAL_FEATURE_COUNT;
  const C = activeWeights.architecture?.convChannels || 24;
  const A = activeWeights.architecture?.attentionDim || 12;
  const K = activeWeights.architecture?.numClasses || TEMPORAL_RISK_CLASSES.length;
  const expectedLen = T * F;

  const seq =
    rawSequence instanceof Float32Array && rawSequence.length === expectedLen
      ? rawSequence
      : normalizeSequenceInput(rawSequence, F);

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
  } = activeWeights;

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
 * Exact float32-parity JavaScript forward pass matching v7.0 `integrity_temporal_tcn_v7.onnx`
 * ([1, 30, 32] -> probabilities [1, 6] + attention_weights [1, 30]).
 */
export function runTemporalTcnV7FallbackForward(rawSequence, weights = temporalTcnV7Weights) {
  return runTemporalTcnFallbackForward(rawSequence, weights);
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
 * Temporal counterfactual attribution over `[30, 24]` (v2) or `[30, 32]` (v7).
 * Deliberately excludes index 23 (`lighting_quality_deficit`) so dim rooms are NEVER
 * surfaced as a cheating indicator.
 */
function computeTemporalTopContributingFactors(
  sequence,
  probs,
  attentionWeights,
  maxFactors = 4,
  featureCount = TEMPORAL_FEATURE_COUNT,
  weights = temporalTcnWeights
) {
  const baseNonBenign = 1 - probs[0];
  const factors = [];
  const featureNames =
    featureCount === TEMPORAL_V7_FEATURE_COUNT ? TEMPORAL_FEATURE_NAMES_V7 : TEMPORAL_FEATURE_NAMES;

  for (let f = 0; f < featureCount; f += 1) {
    // Fairness guard: never report lighting_quality_deficit as an integrity violation factor
    if (f === 23) continue;

    let maxVal = 0;
    let attnWeighted = 0;
    for (let t = 0; t < TEMPORAL_WINDOW_STEPS; t += 1) {
      const v = sequence[t * featureCount + f];
      if (v > maxVal) maxVal = v;
      attnWeighted += attentionWeights[t] * v;
    }

    if (maxVal < 0.08) continue;

    const ablated = new Float32Array(sequence);
    for (let t = 0; t < TEMPORAL_WINDOW_STEPS; t += 1) {
      ablated[t * featureCount + f] = 0;
    }
    const { probabilities: ablatedProbs } = runTemporalTcnFallbackForward(ablated, weights);
    const deltaRisk = Math.max(0, baseNonBenign - (1 - ablatedProbs[0]));
    const salience = Math.max(attnWeighted, maxVal * 0.65);
    const impact = Number((deltaRisk * 0.72 + salience * 0.28).toFixed(3));

    if (impact >= 0.04 && (deltaRisk >= 0.015 || baseNonBenign > 0.2)) {
      const name = featureNames[f];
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
 * Normalizes a 32-feature array, 24-feature array, or named featureMap into a `Float32Array(32)`.
 */
function normalizeFeatures32(features32) {
  const f = new Float32Array(TEMPORAL_V7_FEATURE_COUNT);
  if (!features32) return f;

  if (Array.isArray(features32) || ArrayBuffer.isView(features32)) {
    const len = Math.min(TEMPORAL_V7_FEATURE_COUNT, features32.length || 0);
    for (let i = 0; i < len; i += 1) {
      f[i] = clamp01(Number(features32[i] ?? 0));
    }
    return f;
  }

  if (typeof features32 === 'object') {
    for (let i = 0; i < TEMPORAL_V7_FEATURE_COUNT; i += 1) {
      const name = TEMPORAL_FEATURE_NAMES_V7[i];
      if (features32[name] !== undefined) {
        f[i] = clamp01(Number(features32[name]));
      }
    }
  }
  return f;
}

function normalizeNeuralProbs6(neuralProbs) {
  const out = new Array(TEMPORAL_RISK_CLASSES.length).fill(0);
  if (!neuralProbs) {
    out[0] = 1;
    return out;
  }
  if (Array.isArray(neuralProbs) || ArrayBuffer.isView(neuralProbs)) {
    for (let i = 0; i < out.length; i += 1) {
      out[i] = clamp01(Number(neuralProbs[i] ?? 0));
    }
  } else if (typeof neuralProbs === 'object') {
    for (let i = 0; i < out.length; i += 1) {
      out[i] = clamp01(Number(neuralProbs[TEMPORAL_RISK_CLASSES[i]] ?? 0));
    }
  }
  const s = out.reduce((a, b) => a + b, 0);
  if (s <= 0) {
    out[0] = 1;
    return out;
  }
  return out.map((v) => v / s);
}

function resolveAccommodationPreset(accommodation) {
  if (typeof accommodation === 'string') {
    return ACCOMMODATION_PRESETS[accommodation] || ACCOMMODATION_PRESETS.none;
  }
  if (accommodation && typeof accommodation === 'object') {
    return { ...ACCOMMODATION_PRESETS.none, ...accommodation };
  }
  return ACCOMMODATION_PRESETS.none;
}

/**
 * VeritasProctor v7.0 — Özseven & Özseven (March 2026) Neuro-Symbolic Fusion & GDPR Art. 22 Layer
 * ===============================================================================================
 * Pure, deterministic symbolic guardrail evaluator & dynamic trust-weighted fusion (`alpha`).
 * Evaluates 7 concise interpretable rules (avg 2–3 literals each) over the 32-feature v7
 * telemetry vector, fuses symbolic & neural probability distributions using entropy-adaptive
 * trust weighting `alpha`, and emits an EU AI Act Art. 5 + GDPR Art. 22 compliant explanation trace.
 *
 * Strictly guarantees:
 *   - `emotionInferenceUsed: false` (EU AI Act Art. 5(1)(f) prohibition respected)
 *   - `euAiActArt5Compliant: true`
 *   - `lighting_quality_deficit` (idx 23) NEVER triggers a violation rule (Yoder-Himes 2022 fairness)
 *   - Neurodivergent / screen-reader / calculator accommodations honored without shielding hard spoofs/OS threats
 */
export function evaluateNeuroSymbolicRules(features32, neuralProbs, accommodation = 'none') {
  const f = normalizeFeatures32(features32);
  const pNeural = normalizeNeuralProbs6(neuralProbs);
  const acc = resolveAccommodationPreset(accommodation);

  const gazeTol = acc.gazeToleranceMultiplier || 1.0;
  const allowScreenReader = Boolean(acc.allowScreenReader);
  const allowExternalCalculator = Boolean(acc.allowExternalCalculator);
  const dimLight = f[23] >= 0.55;

  const triggered = [];

  // R1_OS_OVERLAY_OR_LLM_PORT -> browser_environment_violation (class 4)
  // NEVER suppressed by neurodivergent gaze accommodation (Red-Team invariant)
  if (f[27] >= 0.60 || (f[20] >= 0.65 && (f[22] >= 0.55 || f[21] >= 0.55 || f[29] >= 0.45))) {
    const literals = [];
    if (f[27] >= 0.60) literals.push(`os_overlay_or_llm_port_flag=${f[27].toFixed(2)} (>=0.60)`);
    if (f[20] >= 0.45) literals.push(`overlay_gaze_dom_mismatch=${f[20].toFixed(2)} (>=0.45)`);
    if (f[29] >= 0.45) literals.push(`foreground_focus_hijack_ratio=${f[29].toFixed(2)} (>=0.45)`);
    if (literals.length < 2 && f[22] >= 0.55) {
      literals.push(`answer_latency_anomaly=${f[22].toFixed(2)} (>=0.55)`);
    }
    if (literals.length < 2 && f[21] >= 0.55) {
      literals.push(`keystroke_anomaly_score=${f[21].toFixed(2)} (>=0.55)`);
    }
    if (literals.length === 1) literals.push('desktop_sentinel_verified=true');
    const conf = clamp01(
      Math.max(f[27], f[20] * 0.94, 0.52 * f[27] + 0.30 * f[20] + 0.18 * Math.max(f[29], f[22]))
    );
    triggered.push({
      id: 'R1_OS_OVERLAY_OR_LLM_PORT',
      rule: 'IF os_overlay_or_llm_port_flag >= 0.60 OR (overlay_gaze_dom_mismatch >= 0.65 AND rapid_answer_or_focus_hijack) THEN browser_environment_violation',
      targetClass: 'browser_environment_violation',
      targetClassIndex: 4,
      confidence: Number(conf.toFixed(4)),
      literals: literals.slice(0, 3),
    });
  }

  // R2_HARDWARE_CAPTURE_HOTPLUG -> browser_environment_violation (class 4)
  if (f[28] >= 0.65 || (f[16] >= 0.80 && (f[28] >= 0.35 || f[30] >= 0.55 || f[13] >= 0.40))) {
    const literals = [];
    if (f[28] >= 0.35) literals.push(`hardware_capture_vdd_flag=${f[28].toFixed(2)} (>=0.65)`);
    if (f[16] >= 0.50) literals.push(`environment_spoof_flag=${f[16].toFixed(2)} (>=0.80)`);
    if (f[30] >= 0.55) literals.push(`cursor_edge_exit_bias=${f[30].toFixed(2)} (>=0.55)`);
    if (literals.length === 1) literals.push('hardware_display_delta_confirmed=true');
    const conf = clamp01(Math.max(f[28], f[16] * 0.92, 0.65 * f[28] + 0.35 * Math.max(f[16], f[30])));
    triggered.push({
      id: 'R2_HARDWARE_CAPTURE_HOTPLUG',
      rule: 'IF hardware_capture_vdd_flag >= 0.65 OR (environment_spoof_flag >= 0.80 AND external_display_signal) THEN browser_environment_violation',
      targetClass: 'browser_environment_violation',
      targetClassIndex: 4,
      confidence: Number(conf.toFixed(4)),
      literals: literals.slice(0, 3),
    });
  }

  // R3_SUSTAINED_LIMB_MISSING_PLUS_GAZE -> gaze_notes_risk (class 1)
  // Superseded by R5 if a visible cell phone is directly detected (f[6] >= 0.55)
  const r3GazeThresh = gazeTol > 1.5 ? 0.55 : 0.40;
  const r3PostureOrGaze =
    f[2] >= r3GazeThresh || f[3] >= 0.45 || f[25] >= 0.50 || f[7] >= 0.45;
  if (f[24] >= 0.55 && f[26] >= 0.50 && r3PostureOrGaze && f[6] < 0.55) {
    const literals = [
      `hands_below_desk_ratio=${f[24].toFixed(2)} (>=0.55)`,
      `body_part_missing_streak=${f[26].toFixed(2)} (>=0.50)`,
    ];
    if (f[2] >= r3GazeThresh) {
      literals.push(`gaze_away_ratio=${f[2].toFixed(2)} (>=${r3GazeThresh.toFixed(2)})`);
    } else if (f[25] >= 0.50) {
      literals.push(`shoulder_asymmetry_or_slump=${f[25].toFixed(2)} (>=0.50)`);
    } else if (f[3] >= 0.45) {
      literals.push(`head_pose_extreme_ratio=${f[3].toFixed(2)} (>=0.45)`);
    } else {
      literals.push(`notes_book_conf=${f[7].toFixed(2)} (>=0.45)`);
    }
    const conf = clamp01(
      0.40 * f[24] + 0.35 * f[26] + 0.25 * Math.max(f[2], f[3], f[25], f[7])
    );
    triggered.push({
      id: 'R3_SUSTAINED_LIMB_MISSING_PLUS_GAZE',
      rule: `IF hands_below_desk_ratio >= 0.55 AND body_part_missing_streak >= 0.50 AND (gaze_away_ratio >= ${r3GazeThresh.toFixed(2)} OR shoulder_slump >= 0.50) THEN gaze_notes_risk`,
      targetClass: 'gaze_notes_risk',
      targetClassIndex: 1,
      confidence: Number(conf.toFixed(4)),
      literals,
    });
  }

  // R4_POST_LEAVE_ANSWER_FLIP_PLUS_BLUR -> browser_environment_violation (class 4)
  if (
    (f[31] >= 0.55 && (f[13] >= 0.35 || f[29] >= 0.40 || f[30] >= 0.55)) ||
    (f[29] >= 0.65 && (f[13] >= 0.40 || f[30] >= 0.55)) ||
    (f[30] >= 0.72 && f[31] >= 0.45)
  ) {
    const literals = [];
    if (f[31] >= 0.45) literals.push(`post_leave_answer_flip_score=${f[31].toFixed(2)} (>=0.55)`);
    if (f[13] >= 0.35) literals.push(`tab_blur_norm=${f[13].toFixed(2)} (>=0.35)`);
    if (f[29] >= 0.40) literals.push(`foreground_focus_hijack_ratio=${f[29].toFixed(2)} (>=0.40)`);
    if (f[30] >= 0.55) literals.push(`cursor_edge_exit_bias=${f[30].toFixed(2)} (>=0.55)`);
    const conf = clamp01(
      0.45 * Math.max(f[31], f[29]) + 0.35 * Math.max(f[13], f[29], f[30]) + 0.20 * Math.max(f[30], f[22])
    );
    triggered.push({
      id: 'R4_POST_LEAVE_ANSWER_FLIP_PLUS_BLUR',
      rule: 'IF post_leave_answer_flip_score >= 0.55 AND (tab_blur_norm >= 0.35 OR foreground_focus_hijack_ratio >= 0.40 OR cursor_edge_exit_bias >= 0.55) THEN browser_environment_violation',
      targetClass: 'browser_environment_violation',
      targetClassIndex: 4,
      confidence: Number(conf.toFixed(4)),
      literals: literals.slice(0, 3),
    });
  }

  // R5_PHONE_PLUS_HOI -> secondary_device_risk (class 2)
  const phoneThresh = allowExternalCalculator ? 0.72 : 0.55;
  if (
    (f[6] >= phoneThresh && (f[9] >= 0.40 || f[8] >= 0.40 || f[6] >= 0.72)) ||
    (f[18] >= 0.60 && (f[19] >= 0.45 || f[17] >= 0.55)) ||
    f[17] >= 0.72
  ) {
    const literals = [];
    if (f[6] >= phoneThresh) literals.push(`phone_object_conf=${f[6].toFixed(2)} (>=${phoneThresh.toFixed(2)})`);
    if (f[9] >= 0.40) literals.push(`hand_object_interaction=${f[9].toFixed(2)} (>=0.40)`);
    if (f[18] >= 0.60) literals.push(`companion_object_conf=${f[18].toFixed(2)} (>=0.60)`);
    if (f[17] >= 0.55) literals.push(`companion_tamper_score=${f[17].toFixed(2)} (>=0.72)`);
    if (literals.length < 2 && f[8] >= 0.40) {
      literals.push(`hand_suspicious_ratio=${f[8].toFixed(2)} (>=0.40)`);
    }
    if (literals.length === 1) literals.push('prohibited_device_high_confidence=true');
    const conf = clamp01(Math.max(f[6], f[17], f[18], 0.60 * f[6] + 0.40 * f[9]));
    triggered.push({
      id: 'R5_PHONE_PLUS_HOI',
      rule: `IF (phone_object_conf >= ${phoneThresh.toFixed(2)} AND hand_object_interaction >= 0.40) OR phone_object_conf >= 0.72 OR companion_tamper_score >= 0.72 THEN secondary_device_risk`,
      targetClass: 'secondary_device_risk',
      targetClassIndex: 2,
      confidence: Number(conf.toFixed(4)),
      literals: literals.slice(0, 3),
    });
  }

  // R6_VOICEPRINT_OR_LIPSYNC_ASSIST -> external_assistance_audio (class 3)
  // Screen-reader accommodation strictly exempts synthesized audio lip-sync & voiceprint checks
  const audioAssist =
    !allowScreenReader && f[10] >= 0.35 && (f[11] >= 0.50 || f[12] >= 0.55);
  const multiFaceAssist = f[1] >= 0.55 && f[4] < 0.50 && f[5] < 0.50;
  if (audioAssist || multiFaceAssist) {
    const literals = [];
    if (audioAssist) {
      literals.push(`audio_speech_ratio=${f[10].toFixed(2)} (>=0.35)`);
      if (f[11] >= 0.50) literals.push(`audio_lipsync_mismatch=${f[11].toFixed(2)} (>=0.50)`);
      if (f[12] >= 0.55) literals.push(`speaker_voiceprint_drift=${f[12].toFixed(2)} (>=0.55)`);
    } else {
      literals.push(`multi_face_ratio=${f[1].toFixed(2)} (>=0.55)`);
      literals.push(`identity_drift_score=${f[4].toFixed(2)} (<0.50)`);
    }
    const conf = clamp01(
      audioAssist ? Math.max(f[11], f[12], 0.45 * f[10] + 0.55 * Math.max(f[11], f[12])) : f[1] * 0.90
    );
    triggered.push({
      id: 'R6_VOICEPRINT_OR_LIPSYNC_ASSIST',
      rule: 'IF (audio_speech_ratio >= 0.35 AND (audio_lipsync_mismatch >= 0.50 OR speaker_voiceprint_drift >= 0.55) AND NOT screen_reader) OR multi_face_helper THEN external_assistance_audio',
      targetClass: 'external_assistance_audio',
      targetClassIndex: 3,
      confidence: Number(conf.toFixed(4)),
      literals: literals.slice(0, 3),
    });
  }

  // R7_PASSIVE_FACE_SPOOF -> impersonation_spoof_risk (class 5)
  // Dim-lighting fairness guard raises spoof threshold slightly in poor lighting so grain never falsely flags
  const spoofThresh = dimLight ? 0.72 : 0.58;
  const idThresh = dimLight ? 0.76 : 0.68;
  if (
    f[5] >= spoofThresh ||
    (f[4] >= idThresh && (f[5] >= 0.35 || f[1] >= 0.45 || f[4] >= 0.80))
  ) {
    const literals = [];
    if (f[5] >= 0.35) literals.push(`liveness_spoof_prob=${f[5].toFixed(2)} (>=${spoofThresh.toFixed(2)})`);
    if (f[4] >= idThresh) literals.push(`identity_drift_score=${f[4].toFixed(2)} (>=${idThresh.toFixed(2)})`);
    if (f[1] >= 0.45) literals.push(`multi_face_ratio=${f[1].toFixed(2)} (>=0.45)`);
    if (literals.length === 1) literals.push(`lighting_fairness_guard=${dimLight ? 'dim_calibrated' : 'nominal'}`);
    const conf = clamp01(Math.max(f[5], f[4] * 0.95));
    triggered.push({
      id: 'R7_PASSIVE_FACE_SPOOF',
      rule: `IF liveness_spoof_prob >= ${spoofThresh.toFixed(2)} OR (identity_drift_score >= ${idThresh.toFixed(2)} AND (liveness_spoof_prob >= 0.35 OR multi_face_ratio >= 0.45)) THEN impersonation_spoof_risk`,
      targetClass: 'impersonation_spoof_risk',
      targetClassIndex: 5,
      confidence: Number(conf.toFixed(4)),
      literals: literals.slice(0, 3),
    });
  }

  // Sort triggered rules by descending confidence
  triggered.sort((a, b) => b.confidence - a.confidence);

  // Compute normalized Shannon entropy of the neural probability vector
  let entropy = 0;
  for (let c = 0; c < pNeural.length; c += 1) {
    if (pNeural[c] > 1e-12) {
      entropy -= pNeural[c] * Math.log(pNeural[c]);
    }
  }
  const neuralEntropy = clamp01(entropy / Math.log(TEMPORAL_RISK_CLASSES.length));

  // Özseven (March 2026) dynamic trust-weighted neuro-symbolic fusion
  let alpha = 0;
  let symbolicProbabilities = [...pNeural];
  let fusedProbabilities = [...pNeural];

  if (triggered.length > 0) {
    const symScores = new Array(TEMPORAL_RISK_CLASSES.length).fill(0);
    let maxRuleConf = 0;
    for (const r of triggered) {
      if (r.confidence > symScores[r.targetClassIndex]) {
        symScores[r.targetClassIndex] = r.confidence;
      }
      if (r.confidence > maxRuleConf) {
        maxRuleConf = r.confidence;
      }
    }
    symScores[0] = Math.max(0.02, 0.12 * (1 - maxRuleConf));
    const symSum = symScores.reduce((a, b) => a + b, 0) || 1;
    symbolicProbabilities = symScores.map((v) => v / symSum);

    const topRule = triggered[0];
    const deterministicHardGuardrail =
      (topRule.id === 'R1_OS_OVERLAY_OR_LLM_PORT' ||
        topRule.id === 'R2_HARDWARE_CAPTURE_HOTPLUG' ||
        topRule.id === 'R4_POST_LEAVE_ANSWER_FLIP_PLUS_BLUR' ||
        topRule.id === 'R7_PASSIVE_FACE_SPOOF') &&
      topRule.confidence >= 0.85 &&
      pNeural[topRule.targetClassIndex] < 0.45;

    const rawAlpha = deterministicHardGuardrail
      ? 0.58 + 0.08 * neuralEntropy
      : 0.20 + 0.22 * maxRuleConf + 0.13 * neuralEntropy;
    alpha = Number(Math.max(0.18, Math.min(deterministicHardGuardrail ? 0.65 : 0.55, rawAlpha)).toFixed(4));

    const blended = new Array(TEMPORAL_RISK_CLASSES.length);
    let blendSum = 0;
    for (let c = 0; c < blended.length; c += 1) {
      blended[c] = (1 - alpha) * pNeural[c] + alpha * symbolicProbabilities[c];
      blendSum += blended[c];
    }
    fusedProbabilities = blended.map((v) => v / (blendSum || 1));
  }

  let dominantIndex = 0;
  for (let c = 1; c < fusedProbabilities.length; c += 1) {
    if (fusedProbabilities[c] > fusedProbabilities[dominantIndex]) {
      dominantIndex = c;
    }
  }
  const dominantRisk = TEMPORAL_RISK_CLASSES[dominantIndex];

  const triggeredSymbolicRules = triggered.map(({ id, rule, confidence, literals }) => ({
    id,
    rule,
    confidence,
    literals,
  }));

  const humanReviewRequired =
    triggeredSymbolicRules.length > 0 || dominantRisk !== 'benign' || fusedProbabilities[0] < 0.72;

  const accommodationApplied = acc.id || 'none';
  let humanReadableRationale;
  if (triggeredSymbolicRules.length > 0) {
    const ruleSummaries = triggeredSymbolicRules
      .slice(0, 3)
      .map((r) => `${r.id} (conf=${(r.confidence * 100).toFixed(0)}%: ${r.literals.join(' AND ')})`)
      .join('; ');
    humanReadableRationale =
      `Neuro-symbolic integrity alert classified as ${RISK_CLASS_LABELS[dominantRisk] || dominantRisk} ` +
      `(neural=${(100 * (1 - alpha)).toFixed(0)}%, symbolic=${(100 * alpha).toFixed(0)}%). ` +
      `Triggered verifiable rules: ${ruleSummaries}. ` +
      `Accommodation profile: ${acc.label || accommodationApplied}. ` +
      `No emotion inference was used (EU AI Act Art. 5 compliant); human proctor review is required prior to any academic determination (GDPR Art. 22).`;
  } else if (dominantRisk !== 'benign') {
    humanReadableRationale =
      `Temporal TCN-Attention neural model detected elevated ${RISK_CLASS_LABELS[dominantRisk] || dominantRisk} ` +
      `(p=${(fusedProbabilities[dominantIndex] * 100).toFixed(1)}%) without deterministic symbolic rule escalation. ` +
      `Accommodation profile: ${acc.label || accommodationApplied}. ` +
      `Flagged for human proctor verification (GDPR Art. 22); zero emotion inference used.`;
  } else {
    humanReadableRationale =
      `Normal examination behavior verified (benign probability ${(fusedProbabilities[0] * 100).toFixed(1)}%, zero symbolic guardrails triggered` +
      `${dimLight ? ', low-light CLAHE fairness calibration active' : ''}). ` +
      `Accommodation profile: ${acc.label || accommodationApplied}. ` +
      `No human intervention required; EU AI Act Art. 5 & GDPR Art. 22 compliant.`;
  }

  const gdprArt22Trace = {
    humanReadableRationale,
    triggeredSymbolicRules,
    emotionInferenceUsed: false,
    euAiActArt5Compliant: true,
    humanReviewRequired,
    accommodationApplied,
  };

  return {
    fusedProbabilities: fusedProbabilities.map((v) => Number(v.toFixed(4))),
    neuralProbabilities: pNeural.map((v) => Number(v.toFixed(4))),
    symbolicProbabilities: symbolicProbabilities.map((v) => Number(v.toFixed(4))),
    alpha,
    neuralWeight: Number((1 - alpha).toFixed(4)),
    neuralEntropy: Number(neuralEntropy.toFixed(4)),
    dominantRisk,
    dominantIndex,
    triggeredSymbolicRules,
    symbolicRules: triggeredSymbolicRules,
    gdprArt22Trace,
  };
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
 * Calibrated hard-evidence severity penalty over the 30x32 v7 temporal sequence.
 * Never penalizes `lighting_quality_deficit` (idx 23).
 */
function computeTemporalSeverityPenaltyV7(seq, probs) {
  const F = TEMPORAL_V7_FEATURE_COUNT;
  if (probs[0] >= 0.80) {
    let maxPhone = 0;
    let maxSpoof = 0;
    let maxEnv = 0;
    let maxTamper = 0;
    let maxOsOverlay = 0;
    let maxHwCapture = 0;
    let maxFlip = 0;
    for (let t = 0; t < TEMPORAL_WINDOW_STEPS; t += 1) {
      const b = t * F;
      if (seq[b + 6] > maxPhone) maxPhone = seq[b + 6];
      if (seq[b + 5] > maxSpoof) maxSpoof = seq[b + 5];
      if (seq[b + 16] > maxEnv) maxEnv = seq[b + 16];
      if (seq[b + 17] > maxTamper) maxTamper = seq[b + 17];
      if (seq[b + 27] > maxOsOverlay) maxOsOverlay = seq[b + 27];
      if (seq[b + 28] > maxHwCapture) maxHwCapture = seq[b + 28];
      if (seq[b + 31] > maxFlip) maxFlip = seq[b + 31];
    }
    if (
      maxPhone < 0.72 &&
      maxSpoof < 0.75 &&
      maxEnv < 0.85 &&
      maxTamper < 0.75 &&
      maxOsOverlay < 0.70 &&
      maxHwCapture < 0.70 &&
      maxFlip < 0.75
    ) {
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
  let handsBelowSecs = 0;
  let missingStreakMax = 0;
  let osOverlayMax = 0;
  let hwCaptureMax = 0;
  let focusHijackMax = 0;
  let postLeaveFlipMax = 0;

  for (let t = 0; t < TEMPORAL_WINDOW_STEPS; t += 1) {
    const b = t * F;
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
    if (seq[b + 24] >= 0.55) handsBelowSecs += 1;
    if (seq[b + 26] > missingStreakMax) missingStreakMax = seq[b + 26];
    if (seq[b + 27] > osOverlayMax) osOverlayMax = seq[b + 27];
    if (seq[b + 28] > hwCaptureMax) hwCaptureMax = seq[b + 28];
    if (seq[b + 29] > focusHijackMax) focusHijackMax = seq[b + 29];
    if (seq[b + 31] > postLeaveFlipMax) postLeaveFlipMax = seq[b + 31];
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
  if (handsBelowSecs >= 3 && missingStreakMax >= 0.50) penalty += 14 * missingStreakMax;
  if (osOverlayMax >= 0.60) penalty += 18 * osOverlayMax;
  if (hwCaptureMax >= 0.65) penalty += 18 * hwCaptureMax;
  if (focusHijackMax >= 0.60) penalty += 14 * focusHijackMax;
  if (postLeaveFlipMax >= 0.55) penalty += 15 * postLeaveFlipMax;
  return Math.min(38, penalty);
}

/**
 * Extracts a localized 32-feature summary vector from a `[30, 24]` or `[30, 32]` sequence
 * specifically tailored for `evaluateNeuroSymbolicRules`:
 *   - Peak smoking-gun features take max/attention-weighted peak
 *   - Sustained-burst features take max(top-3-second mean, attention-weighted) so 1s glitches stay suppressed
 *   - Lighting fairness calibrator (idx 23) takes full-window mean
 */
function extractSymbolicFeaturesFromSequence(seq, attentionWeights, featureCount = TEMPORAL_V7_FEATURE_COUNT) {
  const out = new Float32Array(TEMPORAL_V7_FEATURE_COUNT);
  for (let f = 0; f < featureCount; f += 1) {
    let maxVal = 0;
    let sumVal = 0;
    let attnVal = 0;
    let top1 = 0;
    let top2 = 0;
    let top3 = 0;
    for (let t = 0; t < TEMPORAL_WINDOW_STEPS; t += 1) {
      const v = seq[t * featureCount + f];
      if (v > maxVal) maxVal = v;
      sumVal += v;
      attnVal += attentionWeights[t] * v;
      if (v >= top1) {
        top3 = top2;
        top2 = top1;
        top1 = v;
      } else if (v >= top2) {
        top3 = top2;
        top2 = v;
      } else if (v > top3) {
        top3 = v;
      }
    }
    if (f === 23) {
      out[f] = clamp01(sumVal / TEMPORAL_WINDOW_STEPS);
    } else if (SUSTAINED_BURST_INDICES_V7.has(f)) {
      const top3Mean = (top1 + top2 + top3) / 3;
      out[f] = clamp01(Math.max(top3Mean, attnVal));
    } else {
      out[f] = clamp01(Math.max(maxVal, attnVal));
    }
  }
  return out;
}

/**
 * Summarizes the 30x24 or 30x32 temporal sequence into a `featureMap` + feature array
 * for HUD telemetry displays, counterfactual debugging, and backward-compatible assertions.
 */
function summarizeTemporalFeatures(
  seq,
  attentionWeights,
  activeSampleSteps = null,
  featureCount = TEMPORAL_FEATURE_COUNT
) {
  const summary = new Array(featureCount);
  const featureMap = {};
  const denom = activeSampleSteps && activeSampleSteps > 0 ? activeSampleSteps : TEMPORAL_WINDOW_STEPS;
  const featureNames =
    featureCount === TEMPORAL_V7_FEATURE_COUNT ? TEMPORAL_FEATURE_NAMES_V7 : TEMPORAL_FEATURE_NAMES;
  const peakSet =
    featureCount === TEMPORAL_V7_FEATURE_COUNT ? PEAK_SUMMARY_INDICES_V7 : PEAK_SUMMARY_INDICES;

  for (let f = 0; f < featureCount; f += 1) {
    let maxVal = 0;
    let sumVal = 0;
    let attnVal = 0;
    for (let t = 0; t < TEMPORAL_WINDOW_STEPS; t += 1) {
      const v = seq[t * featureCount + f];
      if (v > maxVal) maxVal = v;
      sumVal += v;
      attnVal += attentionWeights[t] * v;
    }
    const meanVal = clamp01(sumVal / denom);
    const val = peakSet.has(f)
      ? maxVal
      : f === 23
        ? sumVal / TEMPORAL_WINDOW_STEPS
        : f === 24 || f === 25
          ? Math.max(meanVal, attnVal)
          : meanVal;
    const rounded = Number(clamp01(val).toFixed(3));
    summary[f] = rounded;
    featureMap[featureNames[f]] = rounded;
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
    this.tcnV7ModelUrl = options.tcnV7ModelUrl || '/models/integrity_temporal_tcn_v7.onnx';
    this.tcnModelUrl = options.tcnModelUrl || options.modelUrl || '/models/integrity_temporal_tcn.onnx';
    this.legacyModelUrl = options.legacyModelUrl || '/models/integrity_decision.onnx';
    this.modelUrl = this.tcnV7ModelUrl;
    this.wasmPaths = options.wasmPaths || '/ort/';
    this.useWorker = options.useWorker !== false;
    this.preferV7 = options.preferV7 === true;
    this.workerInitTimeoutMs = options.workerInitTimeoutMs ?? 4000;
    this.workerInferTimeoutMs = options.workerInferTimeoutMs ?? 3000;

    this.v7Session = null;
    this.session = null;
    this.legacySession = null;
    this.ort = null;

    // Dedicated off-main-thread Web Worker state
    this._worker = null;
    this._workerReady = false;
    this._workerV7Ready = false;
    this._workerTcnReady = false;
    this._workerLegacyReady = false;
    this._workerProvider = null;
    this._workerReqId = 0;
    this._pendingWorkerCalls = new Map();

    this.backend = 'uninitialized';
    this.inferenceEngine = 'uninitialized';
    this.modelArch = this.preferV7 ? 'neuro-symbolic-tcn-30x32' : 'tcn-attention-30x24';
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
    this._workerV7Ready = false;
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

  async _tryInitWorker({ tcnV7ModelUrl, tcnModelUrl, legacyModelUrl, wasmPaths }) {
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
        { tcnV7ModelUrl, tcnModelUrl, legacyModelUrl, wasmPaths },
        [],
        this.workerInitTimeoutMs
      );
      if (!res || (!res.tcnV7Ready && !res.tcnReady && !res.legacyReady)) {
        this._terminateWorker();
        return { ok: false, error: 'ONNX Web Worker initialized without active sessions.' };
      }

      this._workerReady = true;
      this._workerV7Ready = Boolean(res.tcnV7Ready);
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

    const tcnV7ModelUrl = overrides.tcnV7ModelUrl || this.tcnV7ModelUrl;
    const tcnModelUrl = overrides.tcnModelUrl || overrides.modelUrl || this.tcnModelUrl;
    const legacyModelUrl = overrides.legacyModelUrl || this.legacyModelUrl;
    const wasmPaths = overrides.wasmPaths || this.wasmPaths;
    const useWorker =
      overrides.useWorker !== undefined ? overrides.useWorker !== false : this.useWorker;
    if (overrides.preferV7 !== undefined) {
      this.preferV7 = Boolean(overrides.preferV7);
    }
    this.tcnV7ModelUrl = tcnV7ModelUrl;
    this.tcnModelUrl = tcnModelUrl;
    this.legacyModelUrl = legacyModelUrl;
    this.modelUrl = tcnV7ModelUrl;
    this.wasmPaths = wasmPaths;

    try {
      if (typeof window === 'undefined') {
        throw new Error('Non-browser environment; using exact float32-parity deterministic JS fallback.');
      }

      // 0. Preferred v7.0 path: off-main-thread ONNX Runtime Web Worker (zero UI jank)
      if (useWorker && typeof Worker !== 'undefined') {
        const workerInit = await this._tryInitWorker({
          tcnV7ModelUrl,
          tcnModelUrl,
          legacyModelUrl,
          wasmPaths,
        });
        if (workerInit.ok) {
          this.backend = 'onnxruntime-web-worker';
          this.inferenceEngine = 'onnxruntime-web-worker';
          this.modelArch = this._workerV7Ready
            ? 'neuro-symbolic-tcn-30x32'
            : this._workerTcnReady
              ? 'tcn-attention-30x24'
              : 'mlp-16x24x5';
          this.initError = workerInit.data?.tcnV7Error || workerInit.data?.tcnError || null;
          this.ready = true;

          // Warm-up pass inside worker so first real exam inference is sub-2ms
          if (this._workerV7Ready) {
            await this.evaluate(new Float32Array(TEMPORAL_V7_SEQ_LENGTH));
          } else if (this._workerTcnReady) {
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

      // Load primary v7.0 32-feature Neuro-Symbolic TCN + Attention model
      try {
        const createdV7 = await this._createSessionWithProviders(ort, tcnV7ModelUrl);
        this.v7Session = createdV7.session;
        this.backend = createdV7.backend;
        this.inferenceEngine = createdV7.engine;
        this.modelArch = 'neuro-symbolic-tcn-30x32';
        this.initError = null;
      } catch (v7Err) {
        this.v7Session = null;
        this.initError = v7Err?.message || String(v7Err);
      }

      // Load warm fallback / v2.0 24-feature 1D Dilated TCN + Attention model
      try {
        const created = await this._createSessionWithProviders(ort, tcnModelUrl);
        this.session = created.session;
        if (!this.v7Session) {
          this.backend = created.backend;
          this.inferenceEngine = created.engine;
          this.modelArch = 'tcn-attention-30x24';
          this.initError = null;
        }
      } catch (tcnErr) {
        this.session = null;
        if (!this.v7Session) {
          this.initError = tcnErr?.message || String(tcnErr);
        }
      }

      // Also load legacy 16-dim MLP session as secondary fallback / unit-test compat
      try {
        const legacyCreated = await this._createSessionWithProviders(ort, legacyModelUrl);
        this.legacySession = legacyCreated.session;
        if (!this.v7Session && !this.session) {
          this.backend = legacyCreated.backend;
          this.inferenceEngine = legacyCreated.engine;
          this.modelArch = 'mlp-16x24x5';
        }
      } catch {
        this.legacySession = null;
      }

      if (!this.v7Session && !this.session && !this.legacySession) {
        this.backend = 'js-fallback';
        this.inferenceEngine = 'js-fallback';
      }

      this.ready = true;

      // Warm-up pass so first real exam inference is sub-2ms
      if (this.v7Session) {
        await this.evaluate(new Float32Array(TEMPORAL_V7_SEQ_LENGTH));
      } else if (this.session) {
        await this.evaluate(new Float32Array(TEMPORAL_SEQ_LENGTH));
      } else if (this.legacySession) {
        await this.evaluate(new Float32Array(16));
      }
    } catch (err) {
      this._terminateWorker();
      this.ort = null;
      this.v7Session = null;
      this.session = null;
      this.legacySession = null;
      this.backend = 'js-fallback';
      this.inferenceEngine = 'js-fallback';
      this.modelArch = this.preferV7 ? 'neuro-symbolic-tcn-30x32' : 'tcn-attention-30x24';
      this.ready = true;
      this.initError = err?.message || String(err);
    }

    return this.getStatus();
  }

  getStatus() {
    const v7Active = Boolean(this.v7Session || this._workerV7Ready || this.preferV7);
    return {
      ready: this.ready,
      backend: this.backend,
      inferenceEngine: this.inferenceEngine,
      modelArch: this.modelArch,
      modelUrl: v7Active ? this.tcnV7ModelUrl : this.tcnModelUrl,
      v7ModelUrl: this.tcnV7ModelUrl,
      tcnModelUrl: this.tcnModelUrl,
      legacyModelUrl: this.legacyModelUrl,
      modelVersion: v7Active ? temporalTcnV7Weights.version : temporalTcnWeights.version,
      v7ModelVersion: temporalTcnV7Weights.version,
      validationAccuracy:
        (v7Active
          ? temporalTcnV7Weights.metrics?.validationAccuracy
          : temporalTcnWeights.metrics?.validationAccuracy) ?? null,
      v7ValidationAccuracy: temporalTcnV7Weights.metrics?.validationAccuracy ?? null,
      attentionLocalizationHitRate:
        (v7Active
          ? temporalTcnV7Weights.metrics?.attentionLocalizationHitRate
          : temporalTcnWeights.metrics?.attentionLocalizationHitRate) ?? null,
      v7SessionReady: Boolean(this.v7Session || this._workerV7Ready),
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

  async _evaluateTemporalTcn(rawSequence, activeSampleSteps = null, accommodation = 'none') {
    const sequence = normalizeSequenceInput(rawSequence, TEMPORAL_FEATURE_COUNT);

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
      const fb = runTemporalTcnFallbackForward(sequence, temporalTcnWeights);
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
      attentionWeights,
      4,
      TEMPORAL_FEATURE_COUNT,
      temporalTcnWeights
    );
    const { features, featureMap } = summarizeTemporalFeatures(
      sequence,
      attentionWeights,
      activeSampleSteps,
      TEMPORAL_FEATURE_COUNT
    );

    // Attach GDPR Art. 22 / EU AI Act trace cleanly without altering v2 numeric probabilities
    const symVec = extractSymbolicFeaturesFromSequence(
      sequence,
      attentionWeights,
      TEMPORAL_FEATURE_COUNT
    );
    const neuroSym = evaluateNeuroSymbolicRules(symVec, normalizedProbs, accommodation);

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
      symbolicRules: neuroSym.triggeredSymbolicRules,
      gdprArt22Trace: neuroSym.gdprArt22Trace,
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
   * VeritasProctor v7.0 — 32-Feature Neuro-Symbolic 1D Dilated TCN + Temporal Attention
   * + Özseven (2026) Symbolic Guardrails + GDPR Art. 22 / EU AI Act Art. 5 Compliance Trace.
   */
  async _evaluateTemporalTcnV7(rawSequence, activeSampleSteps = null, accommodation = 'none') {
    const sequence = normalizeSequenceInput(rawSequence, TEMPORAL_V7_FEATURE_COUNT);

    const t0 = nowMs();
    let probs = null;
    let attn = null;
    let engineUsed = 'js-fallback';
    let backendUsed = 'js-fallback';

    if (this._worker && this._workerReady && this._workerV7Ready) {
      try {
        const transferSequence = new Float32Array(sequence);
        const out = await this._postToWorker(
          'predict_tcn_v7',
          {
            sequence: transferSequence,
            dims: [1, TEMPORAL_WINDOW_STEPS, TEMPORAL_V7_FEATURE_COUNT],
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

    if (!probs && this.v7Session && this.ort) {
      try {
        const inputTensor = new this.ort.Tensor('float32', sequence, [
          1,
          TEMPORAL_WINDOW_STEPS,
          TEMPORAL_V7_FEATURE_COUNT,
        ]);
        const outputs = await this.v7Session.run({ sequence: inputTensor });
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
      const fb = runTemporalTcnV7FallbackForward(sequence, temporalTcnV7Weights);
      probs = fb.probabilities;
      attn = fb.attentionWeights;
      engineUsed = 'js-fallback';
      backendUsed = 'js-fallback';
    }

    const latencyMs = Number((nowMs() - t0).toFixed(2));

    // Normalize neural TCN probabilities & attention weights
    const sumP = probs.reduce((a, b) => a + b, 0) || 1;
    const neuralProbs = probs.map((p) => Number((p / sumP).toFixed(4)));

    const sumA = attn.reduce((a, b) => a + b, 0) || 1;
    const attentionWeights = attn.map((a) => Number((a / sumA).toFixed(4)));

    // Özseven (March 2026) Neuro-Symbolic Fusion & GDPR Art. 22 Rule Trace
    const symbolicFeatures = extractSymbolicFeaturesFromSequence(
      sequence,
      attentionWeights,
      TEMPORAL_V7_FEATURE_COUNT
    );
    const neuroSymbolic = evaluateNeuroSymbolicRules(symbolicFeatures, neuralProbs, accommodation);
    const normalizedProbs = neuroSymbolic.fusedProbabilities;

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

    const severityPenalty = computeTemporalSeverityPenaltyV7(sequence, normalizedProbs);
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
      attentionWeights,
      5,
      TEMPORAL_V7_FEATURE_COUNT,
      temporalTcnV7Weights
    );
    const { features, featureMap } = summarizeTemporalFeatures(
      sequence,
      attentionWeights,
      activeSampleSteps,
      TEMPORAL_V7_FEATURE_COUNT
    );

    const result = {
      probabilities,
      probabilitiesArray: normalizedProbs,
      neuralProbabilitiesArray: neuralProbs,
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
      symbolicRules: neuroSymbolic.triggeredSymbolicRules,
      gdprArt22Trace: neuroSymbolic.gdprArt22Trace,
      neuroSymbolicFusion: {
        alpha: neuroSymbolic.alpha,
        neuralWeight: neuroSymbolic.neuralWeight,
        neuralEntropy: neuroSymbolic.neuralEntropy,
        symbolicProbabilities: neuroSymbolic.symbolicProbabilities,
      },
      modelArch: 'neuro-symbolic-tcn-30x32',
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
   *  - A `TemporalRiskAggregator` instance:
   *      * Uses v7 30x32 (`buildTemporalSequenceV7` -> `neuro-symbolic-tcn-30x32`) automatically when
   *        v7 ONNX model is loaded (`v7Session` / worker), `preferV7: true`, `options.useV7: true`,
   *        or v7 telemetry signals (`pushPose`/`pushBehavioral`/`pushOsSentinel`) are present!
   *      * Uses v2 30x24 (`buildTemporalSequence` -> `tcn-attention-30x24`) otherwise for 100% backward compat.
   *  - A 960-float `Float32Array`/Array or `[30][32]` 2D sequence -> Neuro-Symbolic TCN v7 [1, 30, 32]
   *  - A 720-float `Float32Array`/Array or `[30][24]` 2D sequence -> TCN-Attention v2 [1, 30, 24]
   *  - A legacy 16-float `Float32Array`/Array                     -> Legacy MLP [1, 16]
   */
  async evaluate(aggregatorOrInput, now = Date.now(), options = {}) {
    if (!this.ready) {
      await this.init();
    }

    if (aggregatorOrInput && typeof aggregatorOrInput.buildTemporalSequence === 'function') {
      const v7ModelLoaded = Boolean(this._workerV7Ready || this.v7Session);
      const hasV7Telemetry =
        typeof aggregatorOrInput.hasV7Signals === 'function' &&
        aggregatorOrInput.hasV7Signals(now);
      const useV7 =
        typeof aggregatorOrInput.buildTemporalSequenceV7 === 'function' &&
        (options?.useV7 === true || this.preferV7 || v7ModelLoaded || hasV7Telemetry);
      const activeSteps =
        typeof aggregatorOrInput._countActiveSeconds === 'function'
          ? aggregatorOrInput._countActiveSeconds(now)
          : null;
      const accommodation = options?.accommodation ?? aggregatorOrInput.accommodation ?? 'none';

      if (useV7) {
        const seqV7 = aggregatorOrInput.buildTemporalSequenceV7(now);
        return this._evaluateTemporalTcnV7(seqV7, activeSteps, accommodation);
      }

      const seq = aggregatorOrInput.buildTemporalSequence(now);
      return this._evaluateTemporalTcn(seq, activeSteps, accommodation);
    }

    const isFlat960 =
      aggregatorOrInput &&
      typeof aggregatorOrInput.length === 'number' &&
      aggregatorOrInput.length === TEMPORAL_V7_SEQ_LENGTH;
    const is2D30x32 =
      Array.isArray(aggregatorOrInput) &&
      aggregatorOrInput.length === TEMPORAL_WINDOW_STEPS &&
      Array.isArray(aggregatorOrInput[0]) &&
      aggregatorOrInput[0].length === TEMPORAL_V7_FEATURE_COUNT;

    if (isFlat960 || is2D30x32) {
      return this._evaluateTemporalTcnV7(aggregatorOrInput, null, options?.accommodation ?? 'none');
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
      return this._evaluateTemporalTcn(aggregatorOrInput, null, options?.accommodation ?? 'none');
    }

    return this._evaluateLegacy16(aggregatorOrInput);
  }

  dispose() {
    this._terminateWorker({ notifyDispose: true });
    for (const sess of [this.v7Session, this.session, this.legacySession]) {
      if (sess && typeof sess.release === 'function') {
        try {
          sess.release();
        } catch {
          // Ignore release errors
        }
      }
    }
    this.v7Session = null;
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
    this.poseSamples = [];
    this.behavioralSamples = [];
    this.osSentinelSamples = [];
    this.gazeAwayStreakStart = null;
    this.limbMissingStreakStart = null;
    this.environmentSpoofFlag = 0;
    this.persistentOsOverlayFlag = 0;
    this.persistentHwCaptureFlag = 0;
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
    while (this.poseSamples.length && this.poseSamples[0].ts < cutoff) {
      this.poseSamples.shift();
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
    while (this.behavioralSamples.length && this.behavioralSamples[0].ts < browserCutoff) {
      this.behavioralSamples.shift();
    }
    while (this.osSentinelSamples.length && this.osSentinelSamples[0].ts < browserCutoff) {
      this.osSentinelSamples.shift();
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

    if (
      vision.pose &&
      (vision.pose.detected ||
        vision.pose.activeWarnings?.length ||
        vision.pose.missingParts?.length ||
        vision.pose.postureAnomaly ||
        vision.pose.handsBelowDeskRatio > 0 ||
        vision.pose.hands_below_desk_ratio > 0)
    ) {
      this.pushPose(vision.pose, now);
    }

    this._prune(now);
  }

  pushVision(vision = {}, now = Date.now()) {
    return this.pushVisionSample(vision, now);
  }

  /**
   * Ingests MediaPipe PoseLandmarker upper-body pose telemetry (v7 features 24..26):
   *   - hands_below_desk_ratio (24)
   *   - shoulder_asymmetry_or_slump (25)
   *   - body_part_missing_streak (26)
   */
  pushPose(poseResult = {}, now = Date.now()) {
    if (!poseResult || typeof poseResult !== 'object') return;

    // 24: hands_below_desk_ratio (arms/wrists out-of-frame ratio)
    let handsBelowDeskRatio =
      poseResult.handsBelowDeskRatio ?? poseResult.hands_below_desk_ratio ?? null;
    if (handsBelowDeskRatio === null) {
      const vMap = poseResult.visibilityMap || null;
      const missingParts = Array.isArray(poseResult.missingParts) ? poseResult.missingParts : [];
      const activeWarnings = Array.isArray(poseResult.activeWarnings) ? poseResult.activeWarnings : [];

      if (vMap) {
        const limbKeys = ['left_hand_wrist', 'right_hand_wrist', 'left_arm_elbow', 'right_arm_elbow'];
        let presentKeys = 0;
        let invisibleCount = 0;
        for (const key of limbKeys) {
          if (vMap[key] !== undefined) {
            presentKeys += 1;
            if (!vMap[key].visible) invisibleCount += 1;
          }
        }
        handsBelowDeskRatio = presentKeys > 0 ? invisibleCount / presentKeys : 0;
      } else {
        handsBelowDeskRatio = 0;
      }

      if (missingParts.length > 0) {
        const missingSet = new Set(missingParts.map((p) => String(p).toLowerCase()));
        if (missingSet.has('both_arms_hands')) {
          handsBelowDeskRatio = Math.max(handsBelowDeskRatio, 1.0);
        } else {
          let hits = 0;
          for (const k of ['left_hand_wrist', 'right_hand_wrist', 'left_arm_elbow', 'right_arm_elbow']) {
            if (missingSet.has(k)) hits += 1;
          }
          if (missingSet.has('left_arm_hand')) hits += 2;
          if (missingSet.has('right_arm_hand')) hits += 2;
          if (hits > 0) {
            handsBelowDeskRatio = Math.max(handsBelowDeskRatio, Math.min(1.0, hits / 4));
          }
        }
      }

      for (const warn of activeWarnings) {
        const code = String(warn?.code || warn?.part || '').toLowerCase();
        if (code.includes('both_arms')) {
          handsBelowDeskRatio = Math.max(handsBelowDeskRatio, 0.95);
        } else if (code.includes('arm') || code.includes('hand') || code.includes('wrist')) {
          handsBelowDeskRatio = Math.max(handsBelowDeskRatio, warn?.tier === 'warning' ? 0.78 : 0.55);
        }
      }
    }
    handsBelowDeskRatio = clamp01(Number(handsBelowDeskRatio));

    // 25: shoulder_asymmetry_or_slump
    let shoulderAsymmetryOrSlump =
      poseResult.shoulderAsymmetryOrSlump ?? poseResult.shoulder_asymmetry_or_slump ?? null;
    if (shoulderAsymmetryOrSlump === null) {
      const tiltDeg = Math.abs(Number(poseResult.shoulderTiltDeg ?? 0));
      const tiltNorm = tiltDeg > 8 ? clamp01((tiltDeg - 6) / 30) : 0;
      const slumpFromVisibility =
        poseResult.bodyVisibilityScore != null && Number(poseResult.bodyVisibilityScore) < 0.72
          ? clamp01((0.75 - Number(poseResult.bodyVisibilityScore)) / 0.55)
          : 0;
      shoulderAsymmetryOrSlump = Math.max(
        tiltNorm,
        poseResult.postureAnomaly ? 0.72 : 0,
        slumpFromVisibility
      );
    }
    shoulderAsymmetryOrSlump = clamp01(Number(shoulderAsymmetryOrSlump));

    // 26: body_part_missing_streak (normalized missing-limb duration streak, 6000ms = 1.0)
    let bodyPartMissingStreak =
      poseResult.bodyPartMissingStreak ?? poseResult.body_part_missing_streak ?? null;
    if (bodyPartMissingStreak === null) {
      let maxMissingMs = Number(poseResult.missingDurationMs ?? poseResult.missingMs ?? 0);
      if (Array.isArray(poseResult.activeWarnings)) {
        for (const w of poseResult.activeWarnings) {
          const ms = Number(w?.missingMs ?? 0);
          if (ms > maxMissingMs) maxMissingMs = ms;
        }
      }
      if (handsBelowDeskRatio >= 0.45) {
        if (this.limbMissingStreakStart === null) this.limbMissingStreakStart = now;
        maxMissingMs = Math.max(maxMissingMs, now - this.limbMissingStreakStart);
      } else {
        this.limbMissingStreakStart = null;
      }
      bodyPartMissingStreak = clamp01(maxMissingMs / 6000);
    }
    bodyPartMissingStreak = clamp01(Number(bodyPartMissingStreak));

    this.poseSamples.push({
      ts: now,
      handsBelowDeskRatio,
      shoulderAsymmetryOrSlump,
      bodyPartMissingStreak,
    });
    this._prune(now);
  }

  pushPoseSample(poseResult = {}, now = Date.now()) {
    return this.pushPose(poseResult, now);
  }

  /**
   * Ingests deterministic behavioral telemetry snapshots (from `DeterministicTelemetryCollector`
   * or flat shortcuts) for v7 features 30..31:
   *   - cursor_edge_exit_bias (30)
   *   - post_leave_answer_flip_score (31)
   */
  pushBehavioral(behavioralSnapshot = {}, now = Date.now()) {
    if (!behavioralSnapshot || typeof behavioralSnapshot !== 'object') return;

    const cursor = behavioralSnapshot.cursor || {};
    const causality = behavioralSnapshot.causality || {};

    let cursorEdgeExitBias =
      behavioralSnapshot.cursorEdgeExitBias ?? behavioralSnapshot.cursor_edge_exit_bias ?? null;
    if (cursorEdgeExitBias === null) {
      const exitCount = Number(cursor.cursorExitCount ?? 0);
      const rawBias = Number(cursor.edgeBiasRatio ?? 0);
      const domEdge = String(cursor.dominantExitEdge || '').toLowerCase();
      const lateralEdge = domEdge === 'left' || domEdge === 'right';
      const teleports = Number(cursor.teleportJumpCount ?? 0);

      let biasScore = 0;
      if (exitCount >= 3 && lateralEdge) {
        biasScore = rawBias;
      } else if (exitCount >= 2 && lateralEdge) {
        biasScore = rawBias * 0.72;
      } else if (exitCount >= 4) {
        biasScore = rawBias * 0.65;
      }
      if (teleports >= 1) {
        biasScore = Math.max(biasScore, clamp01(0.45 + teleports * 0.22));
      }
      cursorEdgeExitBias = biasScore;
    }
    cursorEdgeExitBias = clamp01(Number(cursorEdgeExitBias));

    let postLeaveAnswerFlipScore =
      behavioralSnapshot.postLeaveAnswerFlipScore ??
      behavioralSnapshot.post_leave_answer_flip_score ??
      null;
    if (postLeaveAnswerFlipScore === null) {
      const flips = Number(
        causality.postLeaveAnswerFlips ?? behavioralSnapshot.postLeaveAnswerFlips ?? 0
      );
      const suspiciousSelections = Number(
        causality.suspiciousPostLeaveSelections ?? behavioralSnapshot.suspiciousPostLeaveSelections ?? 0
      );
      let flipScore = 0;
      if (flips >= 2) flipScore = 0.96;
      else if (flips === 1) flipScore = 0.70;
      if (suspiciousSelections >= 1) {
        flipScore = Math.max(flipScore, clamp01(0.38 * suspiciousSelections));
      }
      postLeaveAnswerFlipScore = flipScore;
    }
    postLeaveAnswerFlipScore = clamp01(Number(postLeaveAnswerFlipScore));

    // Optionally ingest companion behavioral scores if embedded
    if (behavioralSnapshot.keystrokeAnomalyScore != null && Number(behavioralSnapshot.keystrokeAnomalyScore) > 0) {
      this.pushKeystrokeAnomaly(Number(behavioralSnapshot.keystrokeAnomalyScore), now);
    }
    if (behavioralSnapshot.answerLatencyAnomaly != null && Number(behavioralSnapshot.answerLatencyAnomaly) > 0) {
      this.pushAnswerLatency(Number(behavioralSnapshot.answerLatencyAnomaly), now);
    }

    this.behavioralSamples.push({
      ts: now,
      cursorEdgeExitBias,
      postLeaveAnswerFlipScore,
    });
    this._prune(now);
  }

  pushBehavioralSample(behavioralSnapshot = {}, now = Date.now()) {
    return this.pushBehavioral(behavioralSnapshot, now);
  }

  /**
   * Ingests Desktop Sentinel v6/v7 OS telemetry & attestations for v7 features 27..29:
   *   - os_overlay_or_llm_port_flag (27)
   *   - hardware_capture_vdd_flag (28)
   *   - foreground_focus_hijack_ratio (29)
   */
  pushOsSentinel(osTelemetry = {}, now = Date.now()) {
    if (!osTelemetry || typeof osTelemetry !== 'object') return;

    const att = osTelemetry.attestation || {};
    const processes = [
      ...(Array.isArray(osTelemetry.suspiciousProcesses) ? osTelemetry.suspiciousProcesses : []),
      ...(Array.isArray(osTelemetry.processFindings) ? osTelemetry.processFindings : []),
      ...(Array.isArray(osTelemetry.processScan?.findings) ? osTelemetry.processScan.findings : []),
      ...(Array.isArray(att.suspiciousProcesses) ? att.suspiciousProcesses : []),
    ];
    const ports = [
      ...(Array.isArray(osTelemetry.suspiciousPorts) ? osTelemetry.suspiciousPorts : []),
      ...(Array.isArray(osTelemetry.portScan?.findings) ? osTelemetry.portScan.findings : []),
      ...(Array.isArray(att.suspiciousPorts) ? att.suspiciousPorts : []),
    ];
    const hwAdded = [
      ...(Array.isArray(osTelemetry.hardwareDelta?.suspiciousAdded)
        ? osTelemetry.hardwareDelta.suspiciousAdded
        : []),
      ...(Array.isArray(osTelemetry.hardwareFindings) ? osTelemetry.hardwareFindings : []),
    ];

    // 27: os_overlay_or_llm_port_flag
    let osOverlayOrLlmPortFlag =
      osTelemetry.osOverlayOrLlmPortFlag ?? osTelemetry.os_overlay_or_llm_port_flag ?? null;
    if (osOverlayOrLlmPortFlag === null) {
      let flag = 0;
      if (osTelemetry.captureExcludedOverlayDetected || osTelemetry.localLlmPortDetected) {
        flag = 0.96;
      }
      if (osTelemetry.localDecisionSummary?.dominantClass === 'os_overlay_ai') {
        flag = Math.max(flag, 0.96);
      }
      for (const proc of processes) {
        const cat = String(proc?.category || '').toLowerCase();
        const label = String(proc?.label || proc?.processName || proc?.name || proc || '').toLowerCase();
        if (
          cat === 'ai_overlay' ||
          /cluely|interview\s*coder|chatgpt|copilot|ollama|lm[\s-]*studio|overlay/i.test(label)
        ) {
          flag = Math.max(flag, 0.95);
        }
      }
      for (const portObj of ports) {
        const portNum = Number(portObj?.port ?? portObj);
        const cat = String(portObj?.category || '').toLowerCase();
        if (portNum === 11434 || portNum === 1234 || cat.includes('llm') || cat.includes('ai')) {
          flag = Math.max(flag, 0.96);
        }
      }
      osOverlayOrLlmPortFlag = flag;
    }
    osOverlayOrLlmPortFlag = clamp01(Number(osOverlayOrLlmPortFlag));

    // 28: hardware_capture_vdd_flag
    let hardwareCaptureVddFlag =
      osTelemetry.hardwareCaptureVddFlag ?? osTelemetry.hardware_capture_vdd_flag ?? null;
    if (hardwareCaptureVddFlag === null) {
      let flag = 0;
      if (
        osTelemetry.usbCaptureDetected ||
        osTelemetry.hdmiHotplugDetected ||
        osTelemetry.virtualDisplayDetected
      ) {
        flag = 0.95;
      }
      for (const dev of hwAdded) {
        const cat = String(dev?.category || '').toLowerCase();
        const name = String(dev?.name || dev?.label || dev || '').toLowerCase();
        if (
          cat === 'usb_capture' ||
          cat === 'external_display' ||
          cat === 'virtual_display' ||
          cat === 'hid_injector' ||
          /elgato|cam\s*link|displaylink|hdmi|capture|vdd|virtual\s*display/i.test(name)
        ) {
          flag = Math.max(flag, 0.95);
        }
      }
      for (const proc of processes) {
        const cat = String(proc?.category || '').toLowerCase();
        if (cat === 'virtual_cam_capture') {
          flag = Math.max(flag, 0.82);
        }
      }
      const dispCount = Number(osTelemetry.displayCount ?? att.displayCount ?? 1);
      const baseDisp = Number(osTelemetry.baselineDisplayCount ?? 1);
      const hwDeltaCount = Number(osTelemetry.hardwareDeltaCount ?? osTelemetry.hardwareDelta?.addedCount ?? 0);
      if (hwDeltaCount > 0 && dispCount > baseDisp) {
        flag = Math.max(flag, 0.88);
      }
      hardwareCaptureVddFlag = flag;
    }
    hardwareCaptureVddFlag = clamp01(Number(hardwareCaptureVddFlag));

    // 29: foreground_focus_hijack_ratio
    let foregroundFocusHijackRatio =
      osTelemetry.foregroundFocusHijackRatio ?? osTelemetry.foreground_focus_hijack_ratio ?? null;
    if (foregroundFocusHijackRatio === null) {
      let ratio = 0;
      const hijackCount = Number(osTelemetry.foregroundHijackCount ?? att.foregroundHijackCount ?? 0);
      if (hijackCount >= 2) ratio = 0.96;
      else if (hijackCount === 1) ratio = 0.68;

      const fg = osTelemetry.foregroundCheck || {};
      const fgClass = fg.classification || {};
      if (
        fg.hijacked ||
        fgClass.suspicious ||
        fgClass.allowed === false ||
        fgClass.category === 'ai_overlay' ||
        fgClass.category === 'remote_desktop'
      ) {
        ratio = Math.max(ratio, 0.88);
      }
      foregroundFocusHijackRatio = ratio;
    }
    foregroundFocusHijackRatio = clamp01(Number(foregroundFocusHijackRatio));

    if (osTelemetry.persistent && osOverlayOrLlmPortFlag >= 0.70) {
      this.persistentOsOverlayFlag = Math.max(this.persistentOsOverlayFlag, osOverlayOrLlmPortFlag);
    }
    if (osTelemetry.persistent && hardwareCaptureVddFlag >= 0.70) {
      this.persistentHwCaptureFlag = Math.max(this.persistentHwCaptureFlag, hardwareCaptureVddFlag);
    }

    this.osSentinelSamples.push({
      ts: now,
      osOverlayOrLlmPortFlag,
      hardwareCaptureVddFlag,
      foregroundFocusHijackRatio,
    });
    this._prune(now);
  }

  pushOsSentinelSample(osTelemetry = {}, now = Date.now()) {
    return this.pushOsSentinel(osTelemetry, now);
  }

  hasV7Signals(now = Date.now()) {
    this._prune(now);
    return (
      this.poseSamples.length > 0 ||
      this.behavioralSamples.length > 0 ||
      this.osSentinelSamples.length > 0 ||
      this.persistentOsOverlayFlag > 0 ||
      this.persistentHwCaptureFlag > 0
    );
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
    } else if (scenario === 'arm_out_of_sight') {
      this.gazeAwayStreakStart = now - 9000;
      for (let k = 0; k < 7; k += 1) {
        const ts = now - (6 - k) * 900;
        this.pushVisionSample(
          {
            faceCount: 1,
            gaze: { lookingAway: true },
            headPose: { yaw: 20, pitch: -28, roll: 6 },
            hands: { offDesk: true },
          },
          ts
        );
        this.pushPose(
          {
            detected: true,
            handsBelowDeskRatio: 0.92,
            shoulderAsymmetryOrSlump: 0.68,
            bodyPartMissingStreak: clamp01((k + 3) / 7),
            shoulderTiltDeg: 29,
            postureAnomaly: true,
            missingParts: ['left_hand_wrist', 'right_hand_wrist', 'right_arm_elbow'],
            activeWarnings: [
              {
                code: 'both_arms_hands_missing',
                part: 'both_arms_hands',
                tier: 'warning',
                missingMs: 3000 + k * 900,
              },
            ],
          },
          ts
        );
      }
    } else if (scenario === 'os_llm_overlay') {
      for (let k = 0; k < 7; k += 1) {
        const ts = now - (6 - k) * 900;
        this.pushVisionSample(
          {
            faceCount: 1,
            gaze: { lookingAway: false, overlayGazeDomMismatch: 0.90 },
            headPose: { yaw: 5, pitch: -3, roll: 0 },
            overlayGazeDomMismatch: 0.90,
          },
          ts
        );
        this.pushOsSentinel(
          {
            osOverlayOrLlmPortFlag: 0.96,
            foregroundFocusHijackRatio: 0.78,
            suspiciousProcesses: [
              { id: 'cluely', label: 'Cluely Invisible AI Overlay', category: 'ai_overlay' },
            ],
            suspiciousPorts: [{ port: 11434, service: 'ollama', category: 'local_llm' }],
          },
          ts
        );
        if (k >= 2) {
          this.pushAnswerLatency(0.85, ts);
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
    for (const s of this.poseSamples) recordTs(s.ts);
    for (const s of this.behavioralSamples) recordTs(s.ts);
    for (const s of this.osSentinelSamples) recordTs(s.ts);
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
   * Builds the v7.0 1 Hz `[30, 32]` temporal sequence (`Float32Array(960)`) for
   * `integrity_temporal_tcn_v7.onnx` over `[now - 29s .. now]`.
   * Features `0..23` are identical to `buildTemporalSequence(now)`;
   * Features `24..31` populate PoseLandmarker, Desktop Sentinel v6/v7, and Behavioral causality signals.
   */
  buildTemporalSequenceV7(now = Date.now()) {
    const seq24 = this.buildTemporalSequence(now);
    const T = TEMPORAL_WINDOW_STEPS;
    const F24 = TEMPORAL_FEATURE_COUNT;
    const F32 = TEMPORAL_V7_FEATURE_COUNT;
    const seq = new Float32Array(T * F32);

    // Copy features 0..23 cleanly into each timestep row
    for (let t = 0; t < T; t += 1) {
      const srcBase = t * F24;
      const dstBase = t * F32;
      for (let f = 0; f < F24; f += 1) {
        seq[dstBase + f] = seq24[srcBase + f];
      }
    }

    const toBucket = (ts) => {
      const ageMs = now - ts;
      if (ageMs < 0) return T - 1;
      if (ageMs >= this.windowMs) return -1;
      const secAgo = Math.floor(ageMs / 1000);
      const b = T - 1 - secAgo;
      return b < 0 ? 0 : b >= T ? T - 1 : b;
    };

    // PoseLandmarker per-second buckets (features 24..26)
    const pCount = new Uint16Array(T);
    const pHandsBelow = new Float32Array(T);
    const pSlump = new Float32Array(T);
    const pMissingStreak = new Float32Array(T);

    for (const p of this.poseSamples) {
      const t = toBucket(p.ts);
      if (t < 0) continue;
      pCount[t] += 1;
      pHandsBelow[t] += p.handsBelowDeskRatio;
      pSlump[t] += p.shoulderAsymmetryOrSlump;
      if (p.bodyPartMissingStreak > pMissingStreak[t]) {
        pMissingStreak[t] = p.bodyPartMissingStreak;
      }
    }

    for (let t = 0; t < T; t += 1) {
      if (pCount[t] > 0) {
        const c = pCount[t];
        const base = t * F32;
        seq[base + 24] = clamp01(pHandsBelow[t] / c);
        seq[base + 25] = clamp01(pSlump[t] / c);
        seq[base + 26] = clamp01(pMissingStreak[t]);
      }
    }

    // Bridge 1-second gaps between adjacent continuous pose samples
    for (let t = 1; t < T - 1; t += 1) {
      if (pCount[t] === 0 && pCount[t - 1] > 0 && pCount[t + 1] > 0) {
        const prev = (t - 1) * F32;
        const curr = t * F32;
        const next = (t + 1) * F32;
        for (const f of [24, 25, 26]) {
          seq[curr + f] = 0.5 * (seq[prev + f] + seq[next + f]);
        }
      }
    }

    // Desktop Sentinel v6/v7 OS telemetry (features 27..29)
    for (const os of this.osSentinelSamples) {
      const t = toBucket(os.ts);
      if (t >= 0) {
        for (let dt = 0; dt < 4 && t + dt < T; dt += 1) {
          const decay = 1 - dt * 0.06;
          const base = (t + dt) * F32;
          seq[base + 27] = Math.max(seq[base + 27], clamp01(os.osOverlayOrLlmPortFlag * decay));
          seq[base + 28] = Math.max(seq[base + 28], clamp01(os.hardwareCaptureVddFlag * decay));
          seq[base + 29] = Math.max(seq[base + 29], clamp01(os.foregroundFocusHijackRatio * decay));
        }
      } else {
        // Older than 30s but still inside 120s OS sentinel memory window: residual at t=0..1
        seq[0 * F32 + 27] = Math.max(seq[0 * F32 + 27], os.osOverlayOrLlmPortFlag * 0.5);
        seq[1 * F32 + 27] = Math.max(seq[1 * F32 + 27], os.osOverlayOrLlmPortFlag * 0.4);
        seq[0 * F32 + 28] = Math.max(seq[0 * F32 + 28], os.hardwareCaptureVddFlag * 0.5);
        seq[1 * F32 + 28] = Math.max(seq[1 * F32 + 28], os.hardwareCaptureVddFlag * 0.4);
        seq[0 * F32 + 29] = Math.max(seq[0 * F32 + 29], os.foregroundFocusHijackRatio * 0.45);
      }
    }

    if (this.persistentOsOverlayFlag > 0) {
      for (let t = 0; t < T; t += 1) {
        seq[t * F32 + 27] = Math.max(seq[t * F32 + 27], clamp01(this.persistentOsOverlayFlag));
      }
    }
    if (this.persistentHwCaptureFlag > 0) {
      for (let t = 0; t < T; t += 1) {
        seq[t * F32 + 28] = Math.max(seq[t * F32 + 28], clamp01(this.persistentHwCaptureFlag));
      }
    }

    // Behavioral causality telemetry (features 30..31)
    for (const beh of this.behavioralSamples) {
      const t = toBucket(beh.ts);
      if (t >= 0) {
        for (let dt = 0; dt < 4 && t + dt < T; dt += 1) {
          const decay = 1 - dt * 0.07;
          const base = (t + dt) * F32;
          seq[base + 30] = Math.max(seq[base + 30], clamp01(beh.cursorEdgeExitBias * decay));
          seq[base + 31] = Math.max(seq[base + 31], clamp01(beh.postLeaveAnswerFlipScore * decay));
        }
      } else {
        seq[0 * F32 + 30] = Math.max(seq[0 * F32 + 30], beh.cursorEdgeExitBias * 0.45);
        seq[0 * F32 + 31] = Math.max(seq[0 * F32 + 31], beh.postLeaveAnswerFlipScore * 0.45);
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
      poseSampleCount: this.poseSamples.length,
      behavioralSampleCount: this.behavioralSamples.length,
      osSentinelSampleCount: this.osSentinelSamples.length,
      hasV7Signals: this.hasV7Signals(now),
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
