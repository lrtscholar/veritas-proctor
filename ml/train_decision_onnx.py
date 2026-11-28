#!/usr/bin/env python3
"""
VeritasProctor — Tier 2 Edge ONNX Multimodal Temporal Integrity Model Trainer
=============================================================================
Zero-external-dependency Python 3 trainer & ONNX Protocol Buffers serializer.

Trains a calibrated 2-layer MLP (16 -> 24 [ReLU] -> 5 [Softmax]) on 3,000
synthetic multimodal temporal telemetry windows across 5 proctoring classes,
including hard-negative benign samples (thinking glances, reading aloud,
posture shifts, benign ambient room sound) to minimize false positives.

Outputs:
  1. client/public/models/integrity_decision.onnx
     - ONNX IR version 7, Opset 13
     - Graph: MatMul -> Add -> Relu -> MatMul -> Add -> Softmax(axis=1)
     - Input:  "features"      float32 [1, 16]
     - Output: "probabilities" float32 [1, 5]
  2. client/src/engines/decisionWeights.json
     - Exact same model weights, metadata, feature names, and validation metrics
       for deterministic browser JS fallback parity when WASM is unavailable.
"""

import json
import math
import os
import random
import struct
from pathlib import Path

SEED = 42

FEATURE_NAMES = [
    "face_missing_ratio",
    "multi_face_ratio",
    "gaze_away_ratio",
    "head_pose_extreme_ratio",
    "identity_drift_score",
    "phone_object_conf",
    "notes_book_conf",
    "hand_suspicious_ratio",
    "audio_speech_ratio",
    "audio_lipsync_mismatch",
    "tab_blur_norm",
    "fullscreen_exit_norm",
    "clipboard_devtools_norm",
    "environment_spoof_flag",
    "companion_tamper_score",
    "answer_latency_anomaly",
]

RISK_CLASSES = [
    "benign",
    "gaze_notes_risk",
    "secondary_device_risk",
    "external_assistance_audio",
    "browser_environment_violation",
]

INPUT_DIM = 16
HIDDEN_DIM = 24
NUM_CLASSES = 5


def clamp01(v: float) -> float:
    return 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)


def rand_u(rng: random.Random, lo: float, hi: float) -> float:
    return lo + (hi - lo) * rng.random()


def base_noise(rng: random.Random) -> list[float]:
    """Subtle baseline sensor jitter expected during normal webcam/audio monitoring."""
    return [
        rand_u(rng, 0.0, 0.03),   # 0 face_missing_ratio
        0.0,                      # 1 multi_face_ratio
        rand_u(rng, 0.0, 0.08),   # 2 gaze_away_ratio
        rand_u(rng, 0.0, 0.07),   # 3 head_pose_extreme_ratio
        rand_u(rng, 0.0, 0.12),   # 4 identity_drift_score
        rand_u(rng, 0.0, 0.02),   # 5 phone_object_conf
        rand_u(rng, 0.0, 0.02),   # 6 notes_book_conf
        rand_u(rng, 0.0, 0.05),   # 7 hand_suspicious_ratio
        rand_u(rng, 0.0, 0.05),   # 8 audio_speech_ratio
        rand_u(rng, 0.0, 0.03),   # 9 audio_lipsync_mismatch
        0.0,                      # 10 tab_blur_norm
        0.0,                      # 11 fullscreen_exit_norm
        0.0,                      # 12 clipboard_devtools_norm
        0.0,                      # 13 environment_spoof_flag
        0.0,                      # 14 companion_tamper_score
        rand_u(rng, 0.0, 0.08),   # 15 answer_latency_anomaly
    ]


def generate_dataset(n_total: int = 3600, seed: int = SEED):
    """
    Generate a balanced 3,600-sample synthetic dataset across all 5 classes,
    with deliberate hard-negative benign scenarios to calibrate false positives
    AND single-modality smoking-gun samples to close bypass edge cases.
    """
    rng = random.Random(seed)
    samples = []

    counts = {
        0: 1000,  # benign (450 clean + 550 hard negatives)
        1: 650,   # gaze_notes_risk
        2: 650,   # secondary_device_risk
        3: 650,   # external_assistance_audio
        4: 650,   # browser_environment_violation
    }
    assert sum(counts.values()) == n_total

    # Class 0: Benign (normal exam behavior + realistic hard negatives)
    for i in range(counts[0]):
        x = base_noise(rng)
        if i < 450:
            # Clean attentive candidate
            x[2] = rand_u(rng, 0.0, 0.14)
            x[3] = rand_u(rng, 0.0, 0.12)
            x[4] = rand_u(rng, 0.0, 0.18)
            x[7] = rand_u(rng, 0.0, 0.10)
            x[8] = rand_u(rng, 0.0, 0.08)
        elif i < 600:
            # Hard negative 1: Brief thinking glance away / looking up while calculating
            x[2] = rand_u(rng, 0.12, 0.28)
            x[3] = rand_u(rng, 0.10, 0.25)
            x[7] = rand_u(rng, 0.0, 0.14)
        elif i < 740:
            # Hard negative 2: Candidate reading question aloud (lips moving -> low mismatch!)
            x[8] = rand_u(rng, 0.14, 0.36)
            x[9] = rand_u(rng, 0.0, 0.12)
            x[2] = rand_u(rng, 0.0, 0.15)
        elif i < 870:
            # Hard negative 3: Adjusting glasses / posture / brief scratch near face
            x[7] = rand_u(rng, 0.10, 0.26)
            x[0] = rand_u(rng, 0.0, 0.12)
            x[3] = rand_u(rng, 0.05, 0.20)
            x[4] = rand_u(rng, 0.05, 0.26)
        else:
            # Hard negative 4: Quick easy MCQ answer or momentary OS notification/ambient sound
            x[15] = rand_u(rng, 0.10, 0.32)
            x[8] = rand_u(rng, 0.05, 0.20)
            x[9] = rand_u(rng, 0.0, 0.15)
            x[10] = rand_u(rng, 0.0, 0.16)
        samples.append(([clamp01(v) for v in x], 0))

    # Class 1: Gaze / Unauthorized Notes / Reference Material / Absence Risk
    for i in range(counts[1]):
        x = base_noise(rng)
        mode = i % 6
        if mode == 0:
            # Sustained off-screen gaze + extreme head turn
            x[2] = rand_u(rng, 0.48, 0.98)
            x[3] = rand_u(rng, 0.42, 0.95)
            x[6] = rand_u(rng, 0.0, 0.45)
            x[7] = rand_u(rng, 0.05, 0.35)
        elif mode == 1:
            # Book / notebook directly detected on camera + looking down
            x[6] = rand_u(rng, 0.52, 0.99)
            x[2] = rand_u(rng, 0.25, 0.85)
            x[3] = rand_u(rng, 0.22, 0.80)
        elif mode == 2:
            # Repeatedly glancing down at desk notes + hand writing/flipping
            x[2] = rand_u(rng, 0.45, 0.92)
            x[3] = rand_u(rng, 0.35, 0.88)
            x[6] = rand_u(rng, 0.35, 0.92)
            x[7] = rand_u(rng, 0.22, 0.58)
            x[15] = rand_u(rng, 0.10, 0.50)
        elif mode == 3:
            # Face dipping out of frame repeatedly while consulting hidden notes
            x[0] = rand_u(rng, 0.35, 0.85)
            x[2] = rand_u(rng, 0.40, 0.90)
            x[3] = rand_u(rng, 0.45, 0.95)
            x[6] = rand_u(rng, 0.20, 0.80)
        elif mode == 4:
            # Solo smoking gun: Open book/notes detected clearly even while looking at screen
            x[6] = rand_u(rng, 0.62, 1.00)
            x[2] = rand_u(rng, 0.0, 0.30)
            x[3] = rand_u(rng, 0.0, 0.25)
        else:
            # Solo smoking gun: Sustained absence / camera covered (candidate leaves frame)
            x[0] = rand_u(rng, 0.55, 1.00)
        samples.append(([clamp01(v) for v in x], 1))

    # Class 2: Secondary Device / Phone / Companion Tamper Risk
    for i in range(counts[2]):
        x = base_noise(rng)
        mode = i % 6
        if mode == 0:
            # Smartphone detected in frame (primary or peripheral cam)
            x[5] = rand_u(rng, 0.52, 0.99)
            x[7] = rand_u(rng, 0.25, 0.85)
            x[2] = rand_u(rng, 0.20, 0.72)
            x[15] = rand_u(rng, 0.15, 0.70)
        elif mode == 1:
            # Paired companion phone picked up / tilted / backgrounded during exam
            x[14] = rand_u(rng, 0.50, 1.00)
            x[5] = rand_u(rng, 0.15, 0.85)
            x[2] = rand_u(rng, 0.15, 0.65)
            x[7] = rand_u(rng, 0.20, 0.75)
        elif mode == 2:
            # Companion phone disconnected/tampered + burst rapid answers
            x[14] = rand_u(rng, 0.75, 1.00)
            x[15] = rand_u(rng, 0.40, 0.98)
            x[2] = rand_u(rng, 0.10, 0.55)
            x[7] = rand_u(rng, 0.15, 0.65)
        elif mode == 3:
            # Phone held off-desk below webcam with hand reach & head tilt
            x[5] = rand_u(rng, 0.48, 0.96)
            x[7] = rand_u(rng, 0.45, 0.96)
            x[3] = rand_u(rng, 0.25, 0.75)
            x[14] = rand_u(rng, 0.0, 0.70)
        elif mode == 4:
            # Solo smoking gun: Phone object clearly detected even while facing screen
            x[5] = rand_u(rng, 0.58, 1.00)
            x[7] = rand_u(rng, 0.0, 0.25)
        else:
            # Solo smoking gun: Companion smartphone moved/tilted/backgrounded/disconnected alone
            x[14] = rand_u(rng, 0.58, 1.00)
        samples.append(([clamp01(v) for v in x], 2))

    # Class 3: External Assistance / Audio Lip-Sync Mismatch / Multi-Face / Impersonation
    for i in range(counts[3]):
        x = base_noise(rng)
        mode = i % 6
        if mode == 0:
            # External voice / audio playback while student lips are stationary
            x[8] = rand_u(rng, 0.42, 0.98)
            x[9] = rand_u(rng, 0.48, 1.00)
            x[7] = rand_u(rng, 0.05, 0.45)
        elif mode == 1:
            # Second person entering camera view (multi-face), with or without audible speech
            x[1] = rand_u(rng, 0.35, 1.00)
            if (i // 6) % 2 == 0:
                x[8] = rand_u(rng, 0.25, 0.90)
                x[9] = rand_u(rng, 0.25, 0.85)
            else:
                x[8] = rand_u(rng, 0.0, 0.15)
                x[9] = rand_u(rng, 0.0, 0.10)
            x[2] = rand_u(rng, 0.05, 0.65)
        elif mode == 2:
            # Earpiece coaching: hand near ear + audio speech + lip-sync mismatch
            x[7] = rand_u(rng, 0.45, 0.95)
            x[8] = rand_u(rng, 0.35, 0.92)
            x[9] = rand_u(rng, 0.45, 0.98)
            x[15] = rand_u(rng, 0.20, 0.75)
        elif mode == 3:
            # Identity drift / candidate swap / second face entering
            x[4] = rand_u(rng, 0.62, 1.00)
            x[1] = rand_u(rng, 0.15, 0.85)
            x[0] = rand_u(rng, 0.10, 0.55)
            x[8] = rand_u(rng, 0.15, 0.70)
        elif mode == 4:
            # Solo smoking gun: Silent second face in camera frame
            x[1] = rand_u(rng, 0.38, 1.00)
        else:
            # Solo smoking gun: Silent candidate impersonation / high identity drift
            x[4] = rand_u(rng, 0.65, 1.00)
        samples.append(([clamp01(v) for v in x], 3))

    # Class 4: Browser / Environment Integrity Breach
    for i in range(counts[4]):
        x = base_noise(rng)
        mode = i % 6
        if mode == 0:
            # Tab switching / app focus steal (ChatGPT / secondary browser window)
            x[10] = rand_u(rng, 0.45, 1.00)
            x[11] = rand_u(rng, 0.20, 1.00)
            x[12] = rand_u(rng, 0.15, 0.90)
            x[15] = rand_u(rng, 0.20, 0.88)
        elif mode == 1:
            # Fullscreen exit + clipboard / DevTools / synthetic paste injection
            x[11] = rand_u(rng, 0.50, 1.00)
            x[12] = rand_u(rng, 0.45, 1.00)
            x[10] = rand_u(rng, 0.25, 0.95)
            x[15] = rand_u(rng, 0.25, 0.92)
        elif mode == 2:
            # Environment spoofing: virtual camera / multi-monitor / VM renderer
            x[13] = rand_u(rng, 0.85, 1.00)
            x[10] = rand_u(rng, 0.0, 0.70)
            x[11] = rand_u(rng, 0.0, 0.60)
            x[12] = rand_u(rng, 0.0, 0.55)
        elif mode == 3:
            # Heavy clipboard / DevTools probing + rapid burst answers
            x[12] = rand_u(rng, 0.55, 1.00)
            x[10] = rand_u(rng, 0.30, 0.95)
            x[15] = rand_u(rng, 0.40, 0.98)
        elif mode == 4:
            # Solo smoking gun: Virtual camera / multi-monitor / VM environment spoof alone
            x[13] = rand_u(rng, 0.85, 1.00)
        else:
            # Solo smoking gun: Repeated tab switches or fullscreen exits alone
            if (i // 6) % 2 == 0:
                x[10] = rand_u(rng, 0.60, 1.00)
            else:
                x[11] = rand_u(rng, 0.60, 1.00)
        samples.append(([clamp01(v) for v in x], 4))

    rng.shuffle(samples)
    return samples


def stratified_split(samples, val_ratio: float = 0.20):
    by_class = {c: [] for c in range(NUM_CLASSES)}
    for x, y in samples:
        by_class[y].append((x, y))
    train, val = [], []
    for c in range(NUM_CLASSES):
        bucket = by_class[c]
        cut = int(len(bucket) * (1.0 - val_ratio))
        train.extend(bucket[:cut])
        val.extend(bucket[cut:])
    rng = random.Random(SEED + 1)
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def softmax(logits: list[float]) -> list[float]:
    m = max(logits)
    exps = [math.exp(v - m) for v in logits]
    s = sum(exps)
    return [e / s for e in exps]


def forward_single(x, W1, b1, W2, b2):
    # h1_pre[j] = sum_i x[i] * W1[i][j] + b1[j]
    h1_pre = [b1[j] for j in range(HIDDEN_DIM)]
    for i in range(INPUT_DIM):
        xi = x[i]
        if xi != 0.0:
            row = W1[i]
            for j in range(HIDDEN_DIM):
                h1_pre[j] += xi * row[j]
    h1 = [v if v > 0.0 else 0.0 for v in h1_pre]

    logits = [b2[c] for c in range(NUM_CLASSES)]
    for j in range(HIDDEN_DIM):
        hj = h1[j]
        if hj != 0.0:
            row = W2[j]
            for c in range(NUM_CLASSES):
                logits[c] += hj * row[c]

    probs = softmax(logits)
    return h1_pre, h1, logits, probs


def evaluate(dataset, W1, b1, W2, b2):
    correct = 0
    loss_sum = 0.0
    conf = [[0] * NUM_CLASSES for _ in range(NUM_CLASSES)]
    for x, y in dataset:
        _, _, _, probs = forward_single(x, W1, b1, W2, b2)
        pred = max(range(NUM_CLASSES), key=lambda c: probs[c])
        if pred == y:
            correct += 1
        conf[y][pred] += 1
        loss_sum += -math.log(max(probs[y], 1e-12))
    acc = correct / len(dataset)
    avg_loss = loss_sum / len(dataset)
    return acc, avg_loss, conf


def train_mlp(
    train_data,
    val_data,
    epochs: int = 75,
    batch_size: int = 32,
    lr: float = 0.006,
    l2: float = 3.0e-3,
    label_smoothing: float = 0.04,
):
    rng = random.Random(SEED + 7)
    # He initialization for ReLU layer 1, Xavier for output layer 2
    s1 = math.sqrt(2.0 / INPUT_DIM)
    s2 = math.sqrt(2.0 / (HIDDEN_DIM + NUM_CLASSES))
    W1 = [[rng.gauss(0.0, s1) for _ in range(HIDDEN_DIM)] for _ in range(INPUT_DIM)]
    b1 = [0.0] * HIDDEN_DIM
    W2 = [[rng.gauss(0.0, s2) for _ in range(NUM_CLASSES)] for _ in range(HIDDEN_DIM)]
    b2 = [0.0] * NUM_CLASSES

    # Adam state tensors
    mW1 = [[0.0] * HIDDEN_DIM for _ in range(INPUT_DIM)]
    vW1 = [[0.0] * HIDDEN_DIM for _ in range(INPUT_DIM)]
    mb1 = [0.0] * HIDDEN_DIM
    vb1 = [0.0] * HIDDEN_DIM
    mW2 = [[0.0] * NUM_CLASSES for _ in range(HIDDEN_DIM)]
    vW2 = [[0.0] * NUM_CLASSES for _ in range(HIDDEN_DIM)]
    mb2 = [0.0] * NUM_CLASSES
    vb2 = [0.0] * NUM_CLASSES

    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step = 0
    best_val_loss = float("inf")
    best_weights = None

    smooth_other = label_smoothing / (NUM_CLASSES - 1)
    smooth_target = 1.0 - label_smoothing

    for epoch in range(1, epochs + 1):
        rng.shuffle(train_data)
        curr_lr = lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * (epoch - 1) / epochs)))

        for start in range(0, len(train_data), batch_size):
            batch = train_data[start : start + batch_size]
            bsz = len(batch)

            gW1 = [[0.0] * HIDDEN_DIM for _ in range(INPUT_DIM)]
            gb1 = [0.0] * HIDDEN_DIM
            gW2 = [[0.0] * NUM_CLASSES for _ in range(HIDDEN_DIM)]
            gb2 = [0.0] * NUM_CLASSES

            for x, y in batch:
                # Subtle Gaussian feature jitter during training for smooth decision boundaries
                xj = [clamp01(v + rng.gauss(0.0, 0.025)) for v in x]
                h1_pre, h1, _, probs = forward_single(xj, W1, b1, W2, b2)

                # Label-smoothed cross-entropy gradient: dL/dlogits = probs - target_dist
                dlogits = [probs[c] - (smooth_target if c == y else smooth_other) for c in range(NUM_CLASSES)]

                for c in range(NUM_CLASSES):
                    gb2[c] += dlogits[c]

                dh1 = [0.0] * HIDDEN_DIM
                for j in range(HIDDEN_DIM):
                    hj = h1[j]
                    w2_row = W2[j]
                    gw2_row = gW2[j]
                    acc_dh = 0.0
                    for c in range(NUM_CLASSES):
                        dc = dlogits[c]
                        gw2_row[c] += hj * dc
                        acc_dh += w2_row[c] * dc
                    dh1[j] = acc_dh if h1_pre[j] > 0.0 else 0.0

                for j in range(HIDDEN_DIM):
                    gb1[j] += dh1[j]

                for i in range(INPUT_DIM):
                    xi = xj[i]
                    if xi != 0.0:
                        gw1_row = gW1[i]
                        for j in range(HIDDEN_DIM):
                            gw1_row[j] += xi * dh1[j]

            step += 1
            b1_corr = 1.0 - (beta1 ** step)
            b2_corr = 1.0 - (beta2 ** step)
            inv_bsz = 1.0 / bsz

            for i in range(INPUT_DIM):
                for j in range(HIDDEN_DIM):
                    g = gW1[i][j] * inv_bsz + l2 * W1[i][j]
                    mW1[i][j] = beta1 * mW1[i][j] + (1.0 - beta1) * g
                    vW1[i][j] = beta2 * vW1[i][j] + (1.0 - beta2) * g * g
                    W1[i][j] -= curr_lr * (mW1[i][j] / b1_corr) / (math.sqrt(vW1[i][j] / b2_corr) + eps)

            for j in range(HIDDEN_DIM):
                g = gb1[j] * inv_bsz
                mb1[j] = beta1 * mb1[j] + (1.0 - beta1) * g
                vb1[j] = beta2 * vb1[j] + (1.0 - beta2) * g * g
                b1[j] -= curr_lr * (mb1[j] / b1_corr) / (math.sqrt(vb1[j] / b2_corr) + eps)

            for j in range(HIDDEN_DIM):
                for c in range(NUM_CLASSES):
                    g = gW2[j][c] * inv_bsz + l2 * W2[j][c]
                    mW2[j][c] = beta1 * mW2[j][c] + (1.0 - beta1) * g
                    vW2[j][c] = beta2 * vW2[j][c] + (1.0 - beta2) * g * g
                    W2[j][c] -= curr_lr * (mW2[j][c] / b1_corr) / (math.sqrt(vW2[j][c] / b2_corr) + eps)

            for c in range(NUM_CLASSES):
                g = gb2[c] * inv_bsz
                mb2[c] = beta1 * mb2[c] + (1.0 - beta1) * g
                vb2[c] = beta2 * vb2[c] + (1.0 - beta2) * g * g
                b2[c] -= curr_lr * (mb2[c] / b1_corr) / (math.sqrt(vb2[c] / b2_corr) + eps)

        val_acc, val_loss, _ = evaluate(val_data, W1, b1, W2, b2)
        if val_loss <= best_val_loss:
            best_val_loss = val_loss
            best_weights = (
                [row[:] for row in W1],
                b1[:],
                [row[:] for row in W2],
                b2[:],
            )
        if epoch in (1, 15, 30, 50, epochs):
            tr_acc, tr_loss, _ = evaluate(train_data, W1, b1, W2, b2)
            print(
                f"Epoch {epoch:3d}/{epochs} | "
                f"train_loss={tr_loss:.4f} train_acc={tr_acc * 100:5.2f}% | "
                f"val_loss={val_loss:.4f} val_acc={val_acc * 100:5.2f}%"
            )

    return best_weights


# ============================================================================
# Pure-Python ONNX Protocol Buffers Binary Serializer (IR v7, Opset 13)
# ============================================================================

def _encode_varint(value: int) -> bytes:
    if value < 0:
        value &= (1 << 64) - 1
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            break
    return bytes(out)


def _field_varint(field_num: int, value: int) -> bytes:
    return _encode_varint((field_num << 3) | 0) + _encode_varint(value)


def _field_bytes(field_num: int, payload: bytes) -> bytes:
    return _encode_varint((field_num << 3) | 2) + _encode_varint(len(payload)) + payload


def _field_string(field_num: int, text: str) -> bytes:
    return _field_bytes(field_num, text.encode("utf-8"))


def _make_tensor_proto(name: str, dims: list[int], flat_floats: list[float]) -> bytes:
    """Serialize onnx.TensorProto with FLOAT (data_type=1) and little-endian raw_data."""
    buf = bytearray()
    for d in dims:
        buf.extend(_field_varint(1, d))  # repeated int64 dims
    buf.extend(_field_varint(2, 1))      # int32 data_type = TensorProto.FLOAT (1)
    buf.extend(_field_string(8, name))   # string name
    raw = struct.pack("<" + "f" * len(flat_floats), *flat_floats)
    buf.extend(_field_bytes(9, raw))     # bytes raw_data
    return bytes(buf)


def _make_value_info_proto(name: str, dims: list[int], elem_type: int = 1) -> bytes:
    """Serialize onnx.ValueInfoProto for a float32 tensor with fixed shape."""
    shape_buf = bytearray()
    for d in dims:
        dim_msg = _field_varint(1, d)            # TensorShapeProto.Dimension.dim_value = 1
        shape_buf.extend(_field_bytes(1, dim_msg))  # TensorShapeProto.dim = 1

    tensor_type_buf = bytearray()
    tensor_type_buf.extend(_field_varint(1, elem_type))        # TypeProto.Tensor.elem_type = 1
    tensor_type_buf.extend(_field_bytes(2, bytes(shape_buf)))  # TypeProto.Tensor.shape = 2

    type_proto = _field_bytes(1, bytes(tensor_type_buf))  # TypeProto.tensor_type = 1

    vi = bytearray()
    vi.extend(_field_string(1, name))       # ValueInfoProto.name = 1
    vi.extend(_field_bytes(2, type_proto))  # ValueInfoProto.type = 2
    return bytes(vi)


def _make_int_attribute_proto(name: str, val: int) -> bytes:
    """Serialize onnx.AttributeProto of type INT (2)."""
    buf = bytearray()
    buf.extend(_field_string(1, name))  # name = 1
    buf.extend(_field_varint(3, val))   # i = 3
    buf.extend(_field_varint(20, 2))    # type = 20 (AttributeType.INT = 2)
    return bytes(buf)


def _make_node_proto(op_type: str, inputs: list[str], outputs: list[str], name: str, attrs=None) -> bytes:
    buf = bytearray()
    for inp in inputs:
        buf.extend(_field_string(1, inp))
    for outp in outputs:
        buf.extend(_field_string(2, outp))
    buf.extend(_field_string(3, name))
    buf.extend(_field_string(4, op_type))
    if attrs:
        for attr in attrs:
            buf.extend(_field_bytes(5, attr))
    return bytes(buf)


def serialize_onnx_mlp(W1, b1, W2, b2) -> bytes:
    """
    Build a spec-compliant ONNX binary protobuf file:
      IR version 7, Opset 13
      features [1, 16] -> MatMul(W1) -> Add(b1) -> Relu -> MatMul(W2) -> Add(b2) -> Softmax(axis=1) -> probabilities [1, 5]
    """
    flat_w1 = [W1[i][j] for i in range(INPUT_DIM) for j in range(HIDDEN_DIM)]
    flat_w2 = [W2[j][c] for j in range(HIDDEN_DIM) for c in range(NUM_CLASSES)]

    initializers = [
        _make_tensor_proto("W1", [INPUT_DIM, HIDDEN_DIM], flat_w1),
        _make_tensor_proto("b1", [HIDDEN_DIM], list(b1)),
        _make_tensor_proto("W2", [HIDDEN_DIM, NUM_CLASSES], flat_w2),
        _make_tensor_proto("b2", [NUM_CLASSES], list(b2)),
    ]

    nodes = [
        _make_node_proto("MatMul", ["features", "W1"], ["h1_mm"], "fc1_matmul"),
        _make_node_proto("Add", ["h1_mm", "b1"], ["h1_add"], "fc1_add"),
        _make_node_proto("Relu", ["h1_add"], ["h1_relu"], "fc1_relu"),
        _make_node_proto("MatMul", ["h1_relu", "W2"], ["logits_mm"], "fc2_matmul"),
        _make_node_proto("Add", ["logits_mm", "b2"], ["logits"], "fc2_add"),
        _make_node_proto(
            "Softmax",
            ["logits"],
            ["probabilities"],
            "out_softmax",
            attrs=[_make_int_attribute_proto("axis", 1)],
        ),
    ]

    graph_buf = bytearray()
    for node in nodes:
        graph_buf.extend(_field_bytes(1, node))        # GraphProto.node = 1
    graph_buf.extend(_field_string(2, "VeritasIntegrityMLP"))  # GraphProto.name = 2
    for init in initializers:
        graph_buf.extend(_field_bytes(5, init))        # GraphProto.initializer = 5
    graph_buf.extend(
        _field_string(
            10,
            "VeritasProctor 16->24->5 multimodal sliding-window integrity decision MLP.",
        )
    )
    graph_buf.extend(_field_bytes(11, _make_value_info_proto("features", [1, INPUT_DIM], 1)))
    graph_buf.extend(_field_bytes(12, _make_value_info_proto("probabilities", [1, NUM_CLASSES], 1)))

    # OperatorSetIdProto: domain="" (default ai.onnx), version=13
    opset_proto = _field_varint(2, 13)

    model_buf = bytearray()
    model_buf.extend(_field_varint(1, 7))  # ir_version = 7
    model_buf.extend(_field_string(2, "veritas-proctor-edge-ml"))  # producer_name
    model_buf.extend(_field_string(3, "1.0.0"))                    # producer_version
    model_buf.extend(_field_string(4, "edu.southerncollege.veritasproctor"))  # domain
    model_buf.extend(_field_varint(5, 1))                          # model_version
    model_buf.extend(
        _field_string(
            6,
            "Tier-2 Multimodal Temporal Integrity Decision Model for VeritasProctor (Southern College MBA).",
        )
    )
    model_buf.extend(_field_bytes(7, bytes(graph_buf)))            # graph
    model_buf.extend(_field_bytes(8, opset_proto))                 # opset_import
    return bytes(model_buf)


def quantize_float32_matrix(mat):
    """Round weights through IEEE 754 float32 so JSON fallback matches ONNX binary bit-for-bit."""
    return [[struct.unpack("<f", struct.pack("<f", v))[0] for v in row] for row in mat]


def quantize_float32_vector(vec):
    return [struct.unpack("<f", struct.pack("<f", v))[0] for v in vec]


def main():
    repo_root = Path(__file__).resolve().parent.parent
    onnx_out = repo_root / "client" / "public" / "models" / "integrity_decision.onnx"
    weights_out = repo_root / "client" / "src" / "engines" / "decisionWeights.json"

    onnx_out.parent.mkdir(parents=True, exist_ok=True)
    weights_out.parent.mkdir(parents=True, exist_ok=True)

    print("Generating 3,600-sample multimodal proctoring dataset (with hard-negative benign & single-vector smoking-gun samples)...")
    dataset = generate_dataset(n_total=3600, seed=SEED)
    train_data, val_data = stratified_split(dataset, val_ratio=0.20)
    print(f"Split: {len(train_data)} train / {len(val_data)} validation samples")

    print(f"Training MLP ({INPUT_DIM} -> {HIDDEN_DIM} [ReLU] -> {NUM_CLASSES} [Softmax])...")
    W1, b1, W2, b2 = train_mlp(train_data, val_data)

    # Align JSON and ONNX weights strictly to IEEE-754 float32
    W1_f32 = quantize_float32_matrix(W1)
    b1_f32 = quantize_float32_vector(b1)
    W2_f32 = quantize_float32_matrix(W2)
    b2_f32 = quantize_float32_vector(b2)

    train_acc, train_loss, _ = evaluate(train_data, W1_f32, b1_f32, W2_f32, b2_f32)
    val_acc, val_loss, val_conf = evaluate(val_data, W1_f32, b1_f32, W2_f32, b2_f32)

    print("\n=== Final Float32 Model Evaluation ===")
    print(f"Train Accuracy:      {train_acc * 100:.2f}% (loss={train_loss:.4f})")
    print(f"Validation Accuracy: {val_acc * 100:.2f}% (loss={val_loss:.4f})")
    print("Validation Confusion Matrix (rows=true, cols=pred):")
    for idx, row in enumerate(val_conf):
        print(f"  [{idx}] {RISK_CLASSES[idx]:30s}: {row}")

    assert val_acc >= 0.95, f"Validation accuracy {val_acc:.4f} below 95% target!"

    # Sanity-check representative clinical/proctoring test vectors
    smoke_vectors = {
        "clean_student": [0.0, 0.0, 0.05, 0.04, 0.06, 0.0, 0.0, 0.02, 0.02, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "hard_neg_thinking_glance": [0.0, 0.0, 0.22, 0.18, 0.08, 0.0, 0.0, 0.05, 0.04, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "gaze_and_book": [0.0, 0.0, 0.75, 0.70, 0.08, 0.0, 0.85, 0.25, 0.02, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.15],
        "phone_and_companion_tamper": [0.0, 0.0, 0.35, 0.30, 0.06, 0.90, 0.0, 0.65, 0.02, 0.0, 0.0, 0.0, 0.0, 0.0, 0.85, 0.45],
        "external_voice_lipsync_mismatch": [0.0, 0.40, 0.20, 0.10, 0.10, 0.0, 0.0, 0.20, 0.80, 0.90, 0.0, 0.0, 0.0, 0.0, 0.0, 0.20],
        "tab_switch_devtools": [0.0, 0.0, 0.10, 0.05, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.90, 0.80, 0.85, 0.0, 0.0, 0.60],
    }
    print("\nSmoke Test Predictions:")
    for label, vec in smoke_vectors.items():
        _, _, _, p = forward_single(vec, W1_f32, b1_f32, W2_f32, b2_f32)
        best = max(range(NUM_CLASSES), key=lambda c: p[c])
        print(f"  {label:32s} -> {RISK_CLASSES[best]:30s} (p={p[best]:.4f}, benign={p[0]:.4f})")

    # Export binary ONNX file
    onnx_bytes = serialize_onnx_mlp(W1_f32, b1_f32, W2_f32, b2_f32)
    onnx_out.write_bytes(onnx_bytes)
    print(f"\nSaved ONNX model -> {onnx_out} ({len(onnx_bytes)} bytes)")

    # Export exact same float32 weights for deterministic JS fallback
    weights_payload = {
        "modelName": "VeritasIntegrityMLP",
        "version": "1.0.0",
        "irVersion": 7,
        "opsetVersion": 13,
        "architecture": {
            "inputDim": INPUT_DIM,
            "hiddenDim": HIDDEN_DIM,
            "numClasses": NUM_CLASSES,
            "activation": "Relu",
            "outputActivation": "Softmax",
        },
        "inputName": "features",
        "outputName": "probabilities",
        "featureNames": FEATURE_NAMES,
        "riskClasses": RISK_CLASSES,
        "metrics": {
            "datasetSize": len(dataset),
            "trainAccuracy": round(train_acc, 4),
            "validationAccuracy": round(val_acc, 4),
            "validationLoss": round(val_loss, 4),
        },
        "W1": W1_f32,
        "b1": b1_f32,
        "W2": W2_f32,
        "b2": b2_f32,
    }
    weights_out.write_text(json.dumps(weights_payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved JSON weights -> {weights_out} ({os.path.getsize(weights_out)} bytes)")


if __name__ == "__main__":
    main()
