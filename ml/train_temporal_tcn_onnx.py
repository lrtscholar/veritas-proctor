#!/usr/bin/env python3
"""
VeritasProctor v2.0 — Tier 2 Edge ONNX 1D Dilated TCN + Additive Temporal Attention Trainer
===========================================================================================
Zero-external-ML-framework trainer (Python 3 + NumPy) & pure-Python ONNX protobuf serializer.

Inspired by CHEESE (arXiv:2402.06107) Multiple-Instance Temporal Localization and AutoOEP
Hand-Object Interaction modeling, this script trains a 1D Dilated Temporal Convolutional
Network with Additive Temporal Attention Pooling over 30-second 1 Hz multimodal telemetry
sequences [1, 30, 24] across 6 proctoring classes.

Architecture:
  Input:  "sequence"          float32 [1, 30, 24]
  Graph:
    Transpose([0, 2, 1])                        -> [1, 24, 30]
    Conv1D_1 (24->24, k=3, pad=1, dil=1) + Relu -> [1, 24, 30]
    Conv1D_2 (24->24, k=3, pad=2, dil=2) + Relu -> [1, 24, 30]
    Transpose([0, 2, 1])                        -> H [1, 30, 24]
    Additive Temporal Attention:
      MatMul(H, W_att1 [24, 12]) + b_att1 -> Tanh
      MatMul(..., W_att2 [12, 1]) + b_att2 -> Squeeze(axis=2) -> Softmax(axis=1)
      -> Output 2: "attention_weights" float32 [1, 30]
    Attention Context Pool:
      Unsqueeze(attn, axis=1) [1, 1, 30] @ H [1, 30, 24] -> Squeeze(axis=1) -> ctx [1, 24]
    Classifier Head:
      MatMul(ctx, W_cls [24, 6]) + b_cls -> Softmax(axis=1)
      -> Output 1: "probabilities" float32 [1, 6]

Outputs:
  1. client/public/models/integrity_temporal_tcn.onnx  (ONNX IR v7, Opset 13)
  2. client/src/engines/temporalTcnWeights.json        (Exact IEEE-754 float32 parity weights)
"""

import json
import math
import os
import struct
from pathlib import Path

import numpy as np

SEED = 2026
TIME_STEPS = 30
INPUT_FEATURES = 24
CONV_CHANNELS = 24
KERNEL_SIZE = 3
ATTN_DIM = 12
NUM_CLASSES = 6

TEMPORAL_FEATURE_NAMES = [
    "face_missing_ratio",          # 0
    "multi_face_ratio",            # 1
    "gaze_away_ratio",             # 2
    "head_pose_extreme_ratio",     # 3
    "identity_drift_score",        # 4
    "liveness_spoof_prob",         # 5
    "phone_object_conf",           # 6
    "notes_book_conf",             # 7
    "hand_suspicious_ratio",       # 8
    "hand_object_interaction",     # 9
    "audio_speech_ratio",          # 10
    "audio_lipsync_mismatch",      # 11
    "speaker_voiceprint_drift",    # 12
    "tab_blur_norm",               # 13
    "fullscreen_exit_norm",        # 14
    "clipboard_devtools_norm",     # 15
    "environment_spoof_flag",      # 16
    "companion_tamper_score",      # 17
    "companion_object_conf",       # 18
    "dual_cam_disagreement",       # 19
    "overlay_gaze_dom_mismatch",   # 20
    "keystroke_anomaly_score",     # 21
    "answer_latency_anomaly",      # 22
    "lighting_quality_deficit",    # 23
]

TEMPORAL_RISK_CLASSES = [
    "benign",
    "gaze_notes_risk",
    "secondary_device_risk",
    "external_assistance_audio",
    "browser_environment_violation",
    "impersonation_spoof_risk",
]


def _pick_window(rng: np.random.Generator, min_len: int, max_len: int, prefer_recent_prob: float = 0.28):
    """Select a realistic localized temporal sub-window [t0, t1) inside 0..29."""
    dur = int(rng.integers(min_len, max_len + 1))
    dur = min(dur, TIME_STEPS)
    if rng.random() < prefer_recent_prob:
        # Recent / live-streaming onset anchored at the tail of the 30s window
        t1 = TIME_STEPS
        t0 = TIME_STEPS - dur
    else:
        t0 = int(rng.integers(0, TIME_STEPS - dur + 1))
        t1 = t0 + dur
    return t0, t1


def _make_base_sequence(rng: np.random.Generator, force_dim_light: bool = False) -> tuple[np.ndarray, float]:
    """Generate a clean 30x24 baseline sequence with realistic sensor jitter & lighting variation."""
    seq = np.zeros((TIME_STEPS, INPUT_FEATURES), dtype=np.float64)

    if force_dim_light:
        light_level = float(rng.uniform(0.55, 0.98))
    else:
        r = rng.random()
        if r < 0.62:
            light_level = float(rng.uniform(0.0, 0.16))
        elif r < 0.84:
            light_level = float(rng.uniform(0.18, 0.50))
        else:
            light_level = float(rng.uniform(0.52, 0.92))

    # Feature 23: lighting_quality_deficit (fairness calibrator, NOT cheating!)
    seq[:, 23] = np.clip(light_level + rng.normal(0.0, 0.025, size=TIME_STEPS), 0.0, 1.0)

    # Benign baseline sensor noise across all 30 seconds
    seq[:, 0] = rng.uniform(0.0, 0.02, size=TIME_STEPS)                                  # face_missing
    seq[:, 2] = rng.uniform(0.0, 0.06 + 0.06 * light_level, size=TIME_STEPS)             # gaze_away
    seq[:, 3] = rng.uniform(0.0, 0.05 + 0.04 * light_level, size=TIME_STEPS)             # head_pose
    seq[:, 4] = rng.uniform(0.02, 0.11 + 0.14 * light_level, size=TIME_STEPS)            # identity_drift
    seq[:, 5] = rng.uniform(0.01, 0.07 + 0.12 * light_level, size=TIME_STEPS)            # liveness_spoof
    seq[:, 6] = rng.uniform(0.0, 0.015, size=TIME_STEPS)                                 # phone_conf
    seq[:, 7] = rng.uniform(0.0, 0.015, size=TIME_STEPS)                                 # notes_conf
    seq[:, 8] = rng.uniform(0.0, 0.04, size=TIME_STEPS)                                  # hand_suspicious
    seq[:, 9] = rng.uniform(0.0, 0.015, size=TIME_STEPS)                                 # hoi
    seq[:, 10] = rng.uniform(0.0, 0.04, size=TIME_STEPS)                                 # audio_speech
    seq[:, 11] = rng.uniform(0.0, 0.015, size=TIME_STEPS)                                # lipsync_mismatch
    seq[:, 12] = rng.uniform(0.0, 0.07, size=TIME_STEPS)                                 # voiceprint_drift
    seq[:, 18] = rng.uniform(0.0, 0.015, size=TIME_STEPS)                                # companion_object
    seq[:, 19] = rng.uniform(0.0, 0.04, size=TIME_STEPS)                                 # dual_cam_disagreement
    seq[:, 20] = rng.uniform(0.0, 0.03, size=TIME_STEPS)                                 # overlay_gaze_mismatch
    seq[:, 21] = rng.uniform(0.0, 0.07, size=TIME_STEPS)                                 # keystroke_anomaly
    seq[:, 22] = rng.uniform(0.0, 0.05, size=TIME_STEPS)                                 # answer_latency
    return seq, light_level


def _paint_envelope(rng: np.random.Generator, length: int, lo: float, hi: float) -> np.ndarray:
    """Create a realistic slightly varying burst envelope over an active sub-window."""
    base = rng.uniform(lo, hi)
    vals = base + rng.normal(0.0, 0.045, size=length)
    return np.clip(vals, lo * 0.85, 1.0)


def generate_temporal_dataset(n_total: int = 2400, seed: int = SEED):
    """
    Synthesize 2,400 realistic 30-second temporal sequences [N, 30, 24] across all 6 classes,
    returning (X, y, att_targets, att_weights).
    """
    rng = np.random.default_rng(seed)

    counts = {
        0: 600,  # benign (clean + hard negatives including dim-lighting fairness sequences)
        1: 360,  # gaze_notes_risk
        2: 360,  # secondary_device_risk
        3: 360,  # external_assistance_audio
        4: 360,  # browser_environment_violation
        5: 360,  # impersonation_spoof_risk
    }
    assert sum(counts.values()) == n_total

    X = np.zeros((n_total, TIME_STEPS, INPUT_FEATURES), dtype=np.float32)
    y = np.zeros((n_total,), dtype=np.int64)
    att_targets = np.full((n_total, TIME_STEPS), 1.0 / TIME_STEPS, dtype=np.float32)
    att_weights = np.zeros((n_total,), dtype=np.float32)

    idx = 0

    # ------------------------------------------------------------------
    # Class 0: Benign (600 sequences: clean + 5 calibrated hard negatives)
    # ------------------------------------------------------------------
    for i in range(counts[0]):
        if i < 160:
            # Clean attentive candidate
            seq, _ = _make_base_sequence(rng, force_dim_light=False)
        elif i < 270:
            # Hard negative 1: Brief 1-2s cognitive thinking glance(s) away
            seq, _ = _make_base_sequence(rng, force_dim_light=False)
            n_glances = 1 if rng.random() < 0.7 else 2
            for _ in range(n_glances):
                t0, t1 = _pick_window(rng, 1, 2, prefer_recent_prob=0.15)
                seq[t0:t1, 2] = _paint_envelope(rng, t1 - t0, 0.35, 0.88)
                seq[t0:t1, 3] = _paint_envelope(rng, t1 - t0, 0.25, 0.72)
                seq[t0:t1, 8] = _paint_envelope(rng, t1 - t0, 0.05, 0.25)
        elif i < 365:
            # Hard negative 2: Reading question aloud (synchronized lips + enrolled voiceprint)
            # OR assistive screen reader (speech active, zero lip-sync mismatch)
            seq, _ = _make_base_sequence(rng, force_dim_light=False)
            t0, t1 = _pick_window(rng, 3, 14, prefer_recent_prob=0.30)
            seq[t0:t1, 10] = _paint_envelope(rng, t1 - t0, 0.35, 0.92)
            seq[t0:t1, 11] = rng.uniform(0.0, 0.10, size=t1 - t0)
            seq[t0:t1, 12] = rng.uniform(0.02, 0.18, size=t1 - t0)
        elif i < 450:
            # Hard negative 3: Posture shift / adjusting glasses / scratching face (no object!)
            seq, _ = _make_base_sequence(rng, force_dim_light=False)
            t0, t1 = _pick_window(rng, 1, 3, prefer_recent_prob=0.20)
            seq[t0:t1, 8] = _paint_envelope(rng, t1 - t0, 0.25, 0.72)
            seq[t0:t1, 3] = _paint_envelope(rng, t1 - t0, 0.15, 0.45)
            seq[t0:t1, 0] = rng.uniform(0.0, 0.18, size=t1 - t0)
            seq[t0:t1, 4] = rng.uniform(0.08, 0.24, size=t1 - t0)
        elif i < 550:
            # Hard negative 4: Dim-lighting CLAHE deficit with NO cheating (fairness calibration!)
            seq, light_level = _make_base_sequence(rng, force_dim_light=True)
            # Realistic dim-room webcam grain causing moderate noisy drift/liveness/gaze jitter
            seq[:, 4] = np.clip(rng.uniform(0.10, 0.30, size=TIME_STEPS) * (0.6 + 0.4 * light_level), 0.0, 0.34)
            seq[:, 5] = np.clip(rng.uniform(0.06, 0.26, size=TIME_STEPS) * (0.6 + 0.4 * light_level), 0.0, 0.28)
            seq[:, 2] = np.clip(rng.uniform(0.04, 0.22, size=TIME_STEPS), 0.0, 0.26)
            if rng.random() < 0.4:
                t0, t1 = _pick_window(rng, 1, 2, prefer_recent_prob=0.2)
                seq[t0:t1, 0] = rng.uniform(0.05, 0.22, size=t1 - t0)
        else:
            # Hard negative 5: Easy MCQ quick click, brief benign typing burst, mild accommodated gaze
            seq, _ = _make_base_sequence(rng, force_dim_light=False)
            t0, t1 = _pick_window(rng, 1, 3, prefer_recent_prob=0.25)
            seq[t0:t1, 22] = rng.uniform(0.12, 0.36, size=t1 - t0)
            seq[t0:t1, 21] = rng.uniform(0.10, 0.30, size=t1 - t0)
            seq[t0:t1, 19] = rng.uniform(0.05, 0.22, size=t1 - t0)
            seq[t0:t1, 20] = rng.uniform(0.04, 0.18, size=t1 - t0)

        X[idx] = np.clip(seq, 0.0, 1.0).astype(np.float32)
        y[idx] = 0
        att_targets[idx] = 1.0 / TIME_STEPS
        att_weights[idx] = 0.06  # gentle uniform prior on benign
        idx += 1

    # ------------------------------------------------------------------
    # Class 1: gaze_notes_risk (360 sequences)
    # ------------------------------------------------------------------
    for i in range(counts[1]):
        seq, _ = _make_base_sequence(rng)
        mask = np.zeros(TIME_STEPS, dtype=np.float64)
        mode = i % 6

        if mode == 0:
            # Sustained multi-second off-screen gaze + head pose extreme (wall notes / hidden cheat sheet)
            t0, t1 = _pick_window(rng, 5, 14)
            seq[t0:t1, 2] = _paint_envelope(rng, t1 - t0, 0.58, 1.00)
            seq[t0:t1, 3] = _paint_envelope(rng, t1 - t0, 0.50, 1.00)
            seq[t0:t1, 7] = _paint_envelope(rng, t1 - t0, 0.05, 0.45)
            mask[t0:t1] = 1.0
        elif mode == 1:
            # Book / printed notes detected + gaze down + AutoOEP Hand-Object Interaction burst
            t0, t1 = _pick_window(rng, 3, 11)
            seq[t0:t1, 7] = _paint_envelope(rng, t1 - t0, 0.55, 1.00)
            seq[t0:t1, 2] = _paint_envelope(rng, t1 - t0, 0.45, 0.98)
            seq[t0:t1, 3] = _paint_envelope(rng, t1 - t0, 0.35, 0.95)
            seq[t0:t1, 9] = _paint_envelope(rng, t1 - t0, 0.45, 1.00)
            seq[t0:t1, 8] = _paint_envelope(rng, t1 - t0, 0.25, 0.78)
            mask[t0:t1] = 1.0
        elif mode == 2:
            # AutoOEP Hand-Object Interaction flipping notes + repeated glancing down
            t0, t1 = _pick_window(rng, 4, 10)
            seq[t0:t1, 7] = _paint_envelope(rng, t1 - t0, 0.45, 0.95)
            seq[t0:t1, 9] = _paint_envelope(rng, t1 - t0, 0.58, 1.00)
            seq[t0:t1, 8] = _paint_envelope(rng, t1 - t0, 0.40, 0.92)
            seq[t0:t1, 2] = _paint_envelope(rng, t1 - t0, 0.45, 0.95)
            seq[t0:t1, 22] = _paint_envelope(rng, t1 - t0, 0.15, 0.55)
            mask[t0:t1] = 1.0
        elif mode == 3:
            # Solo smoking gun: Clear book/notebook detected in frame
            t0, t1 = _pick_window(rng, 2, 9)
            seq[t0:t1, 7] = _paint_envelope(rng, t1 - t0, 0.62, 1.00)
            seq[t0:t1, 2] = rng.uniform(0.05, 0.35, size=t1 - t0)
            mask[t0:t1] = 1.0
        elif mode == 4:
            # Sustained face absence / camera covered / candidate ducks out of frame
            t0, t1 = _pick_window(rng, 4, 15)
            seq[t0:t1, 0] = _paint_envelope(rng, t1 - t0, 0.70, 1.00)
            seq[t0:t1, 2] = rng.uniform(0.10, 0.55, size=t1 - t0)
            mask[t0:t1] = 1.0
        else:
            # Two separate sustained gaze-away blocks (matches repeated gaze aversion episodes)
            t0a = int(rng.integers(1, 10))
            dura = int(rng.integers(4, 7))
            t1a = min(14, t0a + dura)
            t0b = int(rng.integers(16, 24))
            durb = int(rng.integers(4, 7))
            t1b = min(TIME_STEPS, t0b + durb)
            for ta, tb in ((t0a, t1a), (t0b, t1b)):
                seq[ta:tb, 2] = _paint_envelope(rng, tb - ta, 0.55, 1.00)
                seq[ta:tb, 3] = _paint_envelope(rng, tb - ta, 0.48, 1.00)
                if rng.random() < 0.5:
                    seq[ta:tb, 7] = _paint_envelope(rng, tb - ta, 0.30, 0.85)
                mask[ta:tb] = 1.0

        X[idx] = np.clip(seq, 0.0, 1.0).astype(np.float32)
        y[idx] = 1
        att_targets[idx] = (mask / mask.sum()).astype(np.float32)
        att_weights[idx] = 0.35
        idx += 1

    # ------------------------------------------------------------------
    # Class 2: secondary_device_risk (360 sequences)
    # ------------------------------------------------------------------
    for i in range(counts[2]):
        seq, _ = _make_base_sequence(rng)
        mask = np.zeros(TIME_STEPS, dtype=np.float64)
        mode = i % 6

        if mode == 0:
            # Phone detected in primary webcam + hand-object interaction + looking down
            t0, t1 = _pick_window(rng, 2, 10)
            seq[t0:t1, 6] = _paint_envelope(rng, t1 - t0, 0.58, 1.00)
            seq[t0:t1, 9] = _paint_envelope(rng, t1 - t0, 0.45, 0.98)
            seq[t0:t1, 8] = _paint_envelope(rng, t1 - t0, 0.35, 0.92)
            seq[t0:t1, 2] = _paint_envelope(rng, t1 - t0, 0.25, 0.82)
            mask[t0:t1] = 1.0
        elif mode == 1:
            # Solo smoking gun: Phone flash / appearance (1 to 8 seconds, including 1s tail!)
            t0, t1 = _pick_window(rng, 1, 8, prefer_recent_prob=0.38)
            seq[t0:t1, 6] = _paint_envelope(rng, t1 - t0, 0.62, 1.00)
            mask[t0:t1] = 1.0
        elif mode == 2:
            # Peripheral companion camera spots phone/tablet + dual-camera disagreement
            t0, t1 = _pick_window(rng, 3, 12)
            seq[t0:t1, 18] = _paint_envelope(rng, t1 - t0, 0.58, 1.00)
            seq[t0:t1, 19] = _paint_envelope(rng, t1 - t0, 0.50, 1.00)
            seq[t0:t1, 6] = rng.uniform(0.0, 0.35, size=t1 - t0)
            seq[t0:t1, 22] = rng.uniform(0.15, 0.65, size=t1 - t0)
            mask[t0:t1] = 1.0
        elif mode == 3:
            # Solo smoking gun: Companion smartphone picked up / tilted / backgrounded / disconnected
            t0, t1 = _pick_window(rng, 1, 14, prefer_recent_prob=0.40)
            seq[t0:t1, 17] = _paint_envelope(rng, t1 - t0, 0.60, 1.00)
            if rng.random() < 0.45:
                seq[t0:t1, 22] = _paint_envelope(rng, t1 - t0, 0.30, 0.92)
            mask[t0:t1] = 1.0
        elif mode == 4:
            # Dual-camera disagreement (front calm while peripheral cam detects desk activity/phone)
            t0, t1 = _pick_window(rng, 3, 11)
            seq[t0:t1, 19] = _paint_envelope(rng, t1 - t0, 0.62, 1.00)
            seq[t0:t1, 18] = _paint_envelope(rng, t1 - t0, 0.48, 0.98)
            seq[t0:t1, 8] = _paint_envelope(rng, t1 - t0, 0.30, 0.85)
            mask[t0:t1] = 1.0
        else:
            # Combined primary phone + companion tamper + HOI
            t0, t1 = _pick_window(rng, 2, 10)
            seq[t0:t1, 6] = _paint_envelope(rng, t1 - t0, 0.55, 1.00)
            seq[t0:t1, 17] = _paint_envelope(rng, t1 - t0, 0.55, 1.00)
            seq[t0:t1, 9] = _paint_envelope(rng, t1 - t0, 0.40, 0.95)
            seq[t0:t1, 18] = _paint_envelope(rng, t1 - t0, 0.40, 0.95)
            mask[t0:t1] = 1.0

        X[idx] = np.clip(seq, 0.0, 1.0).astype(np.float32)
        y[idx] = 2
        att_targets[idx] = (mask / mask.sum()).astype(np.float32)
        att_weights[idx] = 0.35
        idx += 1

    # ------------------------------------------------------------------
    # Class 3: external_assistance_audio (360 sequences)
    # ------------------------------------------------------------------
    for i in range(counts[3]):
        seq, _ = _make_base_sequence(rng)
        mask = np.zeros(TIME_STEPS, dtype=np.float64)
        mode = i % 6

        if mode == 0:
            # Silero VAD speech + lip-sync mismatch (external coach / playback while lips stationary)
            t0, t1 = _pick_window(rng, 3, 12)
            seq[t0:t1, 10] = _paint_envelope(rng, t1 - t0, 0.55, 1.00)
            seq[t0:t1, 11] = _paint_envelope(rng, t1 - t0, 0.58, 1.00)
            mask[t0:t1] = 1.0
        elif mode == 1:
            # MFCC speaker voiceprint drift from a second person speaking (even with low lip mismatch!)
            t0, t1 = _pick_window(rng, 3, 12)
            seq[t0:t1, 10] = _paint_envelope(rng, t1 - t0, 0.50, 1.00)
            seq[t0:t1, 12] = _paint_envelope(rng, t1 - t0, 0.60, 1.00)
            seq[t0:t1, 11] = rng.uniform(0.0, 0.25, size=t1 - t0)
            mask[t0:t1] = 1.0
        elif mode == 2:
            # Full external voice triad (VAD + lip-sync mismatch + voiceprint drift)
            t0, t1 = _pick_window(rng, 3, 12)
            seq[t0:t1, 10] = _paint_envelope(rng, t1 - t0, 0.58, 1.00)
            seq[t0:t1, 11] = _paint_envelope(rng, t1 - t0, 0.55, 1.00)
            seq[t0:t1, 12] = _paint_envelope(rng, t1 - t0, 0.55, 1.00)
            seq[t0:t1, 22] = rng.uniform(0.15, 0.70, size=t1 - t0)
            mask[t0:t1] = 1.0
        elif mode == 3:
            # Earpiece coaching: hand near ear + speech + lip-sync mismatch
            t0, t1 = _pick_window(rng, 3, 10)
            seq[t0:t1, 8] = _paint_envelope(rng, t1 - t0, 0.48, 0.96)
            seq[t0:t1, 10] = _paint_envelope(rng, t1 - t0, 0.45, 0.96)
            seq[t0:t1, 11] = _paint_envelope(rng, t1 - t0, 0.55, 1.00)
            seq[t0:t1, 12] = rng.uniform(0.25, 0.85, size=t1 - t0)
            mask[t0:t1] = 1.0
        elif mode == 4:
            # Solo MFCC voiceprint drift / whisper from off-camera accomplice
            t0, t1 = _pick_window(rng, 2, 10)
            seq[t0:t1, 12] = _paint_envelope(rng, t1 - t0, 0.65, 1.00)
            seq[t0:t1, 10] = _paint_envelope(rng, t1 - t0, 0.35, 0.92)
            mask[t0:t1] = 1.0
        else:
            # Over-the-shoulder second person assisting candidate (candidate identity still intact!)
            t0, t1 = _pick_window(rng, 3, 11, prefer_recent_prob=0.35)
            seq[t0:t1, 1] = _paint_envelope(rng, t1 - t0, 0.55, 1.00)
            seq[t0:t1, 4] = rng.uniform(0.02, 0.18, size=t1 - t0)
            seq[t0:t1, 5] = rng.uniform(0.01, 0.14, size=t1 - t0)
            if rng.random() < 0.45:
                seq[t0:t1, 10] = _paint_envelope(rng, t1 - t0, 0.35, 0.90)
                seq[t0:t1, 11] = _paint_envelope(rng, t1 - t0, 0.35, 0.90)
            mask[t0:t1] = 1.0

        X[idx] = np.clip(seq, 0.0, 1.0).astype(np.float32)
        y[idx] = 3
        att_targets[idx] = (mask / mask.sum()).astype(np.float32)
        att_weights[idx] = 0.35
        idx += 1

    # ------------------------------------------------------------------
    # Class 4: browser_environment_violation (360 sequences)
    # ------------------------------------------------------------------
    for i in range(counts[4]):
        seq, _ = _make_base_sequence(rng)
        mask = np.zeros(TIME_STEPS, dtype=np.float64)
        mode = i % 6

        if mode == 0:
            # Tab switch / window blur + fullscreen exit + clipboard paste
            t0, t1 = _pick_window(rng, 2, 10, prefer_recent_prob=0.35)
            seq[t0:t1, 13] = _paint_envelope(rng, t1 - t0, 0.52, 1.00)
            seq[t0:t1, 14] = _paint_envelope(rng, t1 - t0, 0.40, 1.00)
            seq[t0:t1, 15] = _paint_envelope(rng, t1 - t0, 0.25, 0.95)
            seq[t0:t1, 22] = rng.uniform(0.20, 0.85, size=t1 - t0)
            mask[t0:t1] = 1.0
        elif mode == 1:
            # Clipboard / DevTools / synthetic input + keystroke rhythm anomaly
            t0, t1 = _pick_window(rng, 2, 10)
            seq[t0:t1, 15] = _paint_envelope(rng, t1 - t0, 0.58, 1.00)
            seq[t0:t1, 21] = _paint_envelope(rng, t1 - t0, 0.50, 1.00)
            seq[t0:t1, 22] = _paint_envelope(rng, t1 - t0, 0.35, 0.95)
            mask[t0:t1] = 1.0
        elif mode == 2:
            # Virtual camera / multi-monitor / VM renderer spoof (localized or persistent)
            if rng.random() < 0.55:
                t0, t1 = 0, TIME_STEPS
            else:
                t0, t1 = _pick_window(rng, 5, 18)
            seq[t0:t1, 16] = _paint_envelope(rng, t1 - t0, 0.88, 1.00)
            if rng.random() < 0.4:
                seq[t0:t1, 13] = rng.uniform(0.15, 0.70, size=t1 - t0)
            mask[t0:t1] = 1.0
        elif mode == 3:
            # Invisible OS-level AI overlay (off-DOM gaze fixation + rapid answer + synthetic keystroke)
            t0, t1 = _pick_window(rng, 3, 12, prefer_recent_prob=0.35)
            seq[t0:t1, 20] = _paint_envelope(rng, t1 - t0, 0.62, 1.00)
            seq[t0:t1, 22] = _paint_envelope(rng, t1 - t0, 0.45, 1.00)
            seq[t0:t1, 21] = _paint_envelope(rng, t1 - t0, 0.40, 0.98)
            mask[t0:t1] = 1.0
        elif mode == 4:
            # Solo off-DOM overlay gaze fixation + rapid answer latency
            t0, t1 = _pick_window(rng, 3, 11)
            seq[t0:t1, 20] = _paint_envelope(rng, t1 - t0, 0.68, 1.00)
            seq[t0:t1, 22] = _paint_envelope(rng, t1 - t0, 0.35, 0.95)
            mask[t0:t1] = 1.0
        else:
            # Solo smoking guns: tab_blur OR fullscreen_exit OR clipboard/devtools
            t0, t1 = _pick_window(rng, 2, 10, prefer_recent_prob=0.35)
            sub = (i // 6) % 3
            if sub == 0:
                seq[t0:t1, 13] = _paint_envelope(rng, t1 - t0, 0.62, 1.00)
            elif sub == 1:
                seq[t0:t1, 14] = _paint_envelope(rng, t1 - t0, 0.62, 1.00)
            else:
                seq[t0:t1, 15] = _paint_envelope(rng, t1 - t0, 0.62, 1.00)
                seq[t0:t1, 21] = _paint_envelope(rng, t1 - t0, 0.45, 0.95)
            mask[t0:t1] = 1.0

        X[idx] = np.clip(seq, 0.0, 1.0).astype(np.float32)
        y[idx] = 4
        att_targets[idx] = (mask / mask.sum()).astype(np.float32)
        att_weights[idx] = 0.35
        idx += 1

    # ------------------------------------------------------------------
    # Class 5: impersonation_spoof_risk (360 sequences)
    # ------------------------------------------------------------------
    for i in range(counts[5]):
        seq, _ = _make_base_sequence(rng)
        mask = np.zeros(TIME_STEPS, dtype=np.float64)
        mode = i % 6

        if mode == 0:
            # Solo FaceX-Nano 256-D identity drift (impersonator takes candidate seat)
            t0, t1 = _pick_window(rng, 3, 18, prefer_recent_prob=0.35)
            seq[t0:t1, 4] = _paint_envelope(rng, t1 - t0, 0.62, 1.00)
            mask[t0:t1] = 1.0
        elif mode == 1:
            # Solo MiniFASNetV2 passive photo / screen replay spoof attack
            t0, t1 = _pick_window(rng, 2, 16, prefer_recent_prob=0.35)
            seq[t0:t1, 5] = _paint_envelope(rng, t1 - t0, 0.60, 1.00)
            mask[t0:t1] = 1.0
        elif mode == 2:
            # Combined MiniFASNetV2 face spoof + FaceX-Nano identity drift
            t0, t1 = _pick_window(rng, 3, 14, prefer_recent_prob=0.38)
            seq[t0:t1, 5] = _paint_envelope(rng, t1 - t0, 0.58, 1.00)
            seq[t0:t1, 4] = _paint_envelope(rng, t1 - t0, 0.55, 1.00)
            mask[t0:t1] = 1.0
        elif mode == 3:
            # Multi-face substitution (impersonator enters frame and replaces candidate)
            t0, t1 = _pick_window(rng, 3, 12)
            seq[t0:t1, 1] = _paint_envelope(rng, t1 - t0, 0.48, 1.00)
            seq[t0:t1, 4] = _paint_envelope(rng, t1 - t0, 0.55, 1.00)
            mask[t0:t1] = 1.0
        elif mode == 4:
            # Multi-face + spoof presentation (holding tablet/printout near camera)
            t0, t1 = _pick_window(rng, 3, 12)
            seq[t0:t1, 1] = _paint_envelope(rng, t1 - t0, 0.45, 0.98)
            seq[t0:t1, 5] = _paint_envelope(rng, t1 - t0, 0.58, 1.00)
            seq[t0:t1, 4] = rng.uniform(0.35, 0.90, size=t1 - t0)
            mask[t0:t1] = 1.0
        else:
            # Brief seat exit followed immediately by impersonator swap (persistent tail)
            t0, t1 = _pick_window(rng, 5, 15, prefer_recent_prob=0.40)
            seq[t0 : min(t0 + 2, t1), 0] = rng.uniform(0.55, 0.95, size=min(2, t1 - t0))
            seq[t0:t1, 4] = _paint_envelope(rng, t1 - t0, 0.64, 1.00)
            seq[t0:t1, 5] = rng.uniform(0.25, 0.85, size=t1 - t0)
            mask[t0:t1] = 1.0

        X[idx] = np.clip(seq, 0.0, 1.0).astype(np.float32)
        y[idx] = 5
        att_targets[idx] = (mask / mask.sum()).astype(np.float32)
        att_weights[idx] = 0.35
        idx += 1

    assert idx == n_total
    return X, y, att_targets, att_weights


def stratified_split(X, y, att_targets, att_weights, val_ratio: float = 0.20, seed: int = SEED + 1):
    rng = np.random.default_rng(seed)
    train_idx, val_idx = [], []
    for c in range(NUM_CLASSES):
        c_idx = np.where(y == c)[0]
        rng.shuffle(c_idx)
        cut = int(len(c_idx) * (1.0 - val_ratio))
        train_idx.append(c_idx[:cut])
        val_idx.append(c_idx[cut:])
    tr = np.concatenate(train_idx)
    va = np.concatenate(val_idx)
    rng.shuffle(tr)
    rng.shuffle(va)
    return (
        (X[tr], y[tr], att_targets[tr], att_weights[tr]),
        (X[va], y[va], att_targets[va], att_weights[va]),
    )


# ============================================================================
# Forward & Analytical Backprop for 1D Dilated TCN + Additive Temporal Attention
# ============================================================================

def _softmax_2d(z: np.ndarray) -> np.ndarray:
    m = np.max(z, axis=1, keepdims=True)
    e = np.exp(z - m)
    return e / np.sum(e, axis=1, keepdims=True)


def _im2col_conv1d(x_ncl: np.ndarray, pad: int, dilation: int) -> np.ndarray:
    """Extract [B, C_in, K=3, T] windows matching ONNX Conv(kernel=3, pad, dilation)."""
    B, C, T = x_ncl.shape
    padded = np.pad(x_ncl, ((0, 0), (0, 0), (pad, pad)), mode="constant", constant_values=0.0)
    col = np.empty((B, C, KERNEL_SIZE, T), dtype=x_ncl.dtype)
    for k in range(KERNEL_SIZE):
        offset = k * dilation
        col[:, :, k, :] = padded[:, :, offset : offset + T]
    return col


def init_params(seed: int = SEED + 7) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    s_c1 = math.sqrt(2.0 / (INPUT_FEATURES * KERNEL_SIZE))
    s_c2 = math.sqrt(2.0 / (CONV_CHANNELS * KERNEL_SIZE))
    s_a1 = math.sqrt(1.0 / CONV_CHANNELS)
    s_a2 = math.sqrt(1.0 / ATTN_DIM)
    s_cl = math.sqrt(2.0 / (CONV_CHANNELS + NUM_CLASSES))
    return {
        "W_conv1": rng.normal(0.0, s_c1, size=(CONV_CHANNELS, INPUT_FEATURES, KERNEL_SIZE)),
        "b_conv1": np.zeros((CONV_CHANNELS,), dtype=np.float64),
        "W_conv2": rng.normal(0.0, s_c2, size=(CONV_CHANNELS, CONV_CHANNELS, KERNEL_SIZE)),
        "b_conv2": np.zeros((CONV_CHANNELS,), dtype=np.float64),
        "W_att1": rng.normal(0.0, s_a1, size=(CONV_CHANNELS, ATTN_DIM)),
        "b_att1": np.zeros((ATTN_DIM,), dtype=np.float64),
        "W_att2": rng.normal(0.0, s_a2, size=(ATTN_DIM, 1)),
        "b_att2": np.zeros((1,), dtype=np.float64),
        "W_cls": rng.normal(0.0, s_cl, size=(CONV_CHANNELS, NUM_CLASSES)),
        "b_cls": np.zeros((NUM_CLASSES,), dtype=np.float64),
    }


def forward_batch(X_batch: np.ndarray, params: dict[str, np.ndarray], return_cache: bool = False):
    """Exact forward pass matching the exported ONNX graph."""
    x_ncl = np.transpose(X_batch, (0, 2, 1))  # [B, 24, 30]

    # Conv1D_1 (k=3, pad=1, dil=1) + ReLU
    x1_col = _im2col_conv1d(x_ncl, pad=1, dilation=1)
    z1 = np.einsum("bikt,oik->bot", x1_col, params["W_conv1"]) + params["b_conv1"][None, :, None]
    a1 = np.maximum(0.0, z1)

    # Conv1D_2 (k=3, pad=2, dil=2) + ReLU
    a1_col = _im2col_conv1d(a1, pad=2, dilation=2)
    z2 = np.einsum("bikt,oik->bot", a1_col, params["W_conv2"]) + params["b_conv2"][None, :, None]
    a2 = np.maximum(0.0, z2)

    # Transpose back -> H [B, 30, 24]
    H = np.transpose(a2, (0, 2, 1))

    # Additive Temporal Attention
    u_pre = H @ params["W_att1"] + params["b_att1"]  # [B, 30, 12]
    u = np.tanh(u_pre)
    e_3d = u @ params["W_att2"] + params["b_att2"]   # [B, 30, 1]
    e = e_3d[:, :, 0]                                # [B, 30]
    attn = _softmax_2d(e)                            # [B, 30]

    # Attention-Weighted Context Pool -> ctx [B, 24]
    ctx = np.einsum("bt,btc->bc", attn, H)

    # Classifier Head -> probs [B, 6]
    logits = ctx @ params["W_cls"] + params["b_cls"]
    probs = _softmax_2d(logits)

    if not return_cache:
        return probs, attn

    cache = {
        "x1_col": x1_col,
        "z1": z1,
        "a1_col": a1_col,
        "z2": z2,
        "H": H,
        "u": u,
        "attn": attn,
        "ctx": ctx,
        "probs": probs,
    }
    return probs, attn, cache


def backward_batch(
    params: dict[str, np.ndarray],
    cache: dict[str, np.ndarray],
    y_batch: np.ndarray,
    att_target_batch: np.ndarray,
    att_weight_batch: np.ndarray,
    label_smoothing: float = 0.03,
) -> dict[str, np.ndarray]:
    B = y_batch.shape[0]
    probs = cache["probs"]
    attn = cache["attn"]
    ctx = cache["ctx"]
    H = cache["H"]
    u = cache["u"]

    # Label-smoothed classification cross-entropy gradient
    y_smooth = np.full((B, NUM_CLASSES), label_smoothing / (NUM_CLASSES - 1), dtype=np.float64)
    y_smooth[np.arange(B), y_batch] = 1.0 - label_smoothing
    dlogits = (probs - y_smooth) / B

    grads = {}
    grads["W_cls"] = ctx.T @ dlogits
    grads["b_cls"] = np.sum(dlogits, axis=0)
    dctx = dlogits @ params["W_cls"].T  # [B, 24]

    # Backprop through context pool: ctx[b, c] = sum_t attn[b, t] * H[b, t, c]
    dH_ctx = attn[:, :, None] * dctx[:, None, :]
    dattn_ctx = np.einsum("bc,btc->bt", dctx, H)

    # Backprop through attention Softmax (classification path + localization supervision path)
    dot = np.sum(dattn_ctx * attn, axis=1, keepdims=True)
    dE_cls = attn * (dattn_ctx - dot)
    dE_att = (att_weight_batch[:, None] * (attn - att_target_batch)) / B
    dE = dE_cls + dE_att  # [B, 30]

    dE_3d = dE[:, :, None]
    grads["W_att2"] = np.einsum("bta,btk->ak", u, dE_3d)
    grads["b_att2"] = np.sum(dE_3d, axis=(0, 1))
    du = dE_3d @ params["W_att2"].T
    du_pre = du * (1.0 - u * u)

    grads["W_att1"] = np.einsum("btc,bta->ca", H, du_pre)
    grads["b_att1"] = np.sum(du_pre, axis=(0, 1))
    dH_att = du_pre @ params["W_att1"].T

    # Merge gradients into H -> transpose back to [B, 24, 30]
    dH = dH_ctx + dH_att
    da2 = np.transpose(dH, (0, 2, 1))

    # Backprop Conv1D_2 + ReLU (pad=2, dilation=2)
    dz2 = da2 * (cache["z2"] > 0.0)
    grads["W_conv2"] = np.einsum("bot,bikt->oik", dz2, cache["a1_col"])
    grads["b_conv2"] = np.sum(dz2, axis=(0, 2))

    da1_col = np.einsum("bot,oik->bikt", dz2, params["W_conv2"])
    da1_pad = np.zeros((B, CONV_CHANNELS, TIME_STEPS + 4), dtype=np.float64)
    for k in range(KERNEL_SIZE):
        offset = k * 2
        da1_pad[:, :, offset : offset + TIME_STEPS] += da1_col[:, :, k, :]
    da1 = da1_pad[:, :, 2 : 2 + TIME_STEPS]

    # Backprop Conv1D_1 + ReLU (pad=1, dilation=1)
    dz1 = da1 * (cache["z1"] > 0.0)
    grads["W_conv1"] = np.einsum("bot,bikt->oik", dz1, cache["x1_col"])
    grads["b_conv1"] = np.sum(dz1, axis=(0, 2))
    return grads


def verify_gradients():
    """Finite-difference sanity check proving exact analytical gradients."""
    rng = np.random.default_rng(123)
    params = init_params(99)
    Xb = rng.uniform(0.0, 1.0, size=(2, TIME_STEPS, INPUT_FEATURES))
    yb = np.array([2, 5], dtype=np.int64)
    att_t = np.zeros((2, TIME_STEPS), dtype=np.float64)
    att_t[0, 10:15] = 0.2
    att_t[1, 20:25] = 0.2
    att_w = np.array([0.35, 0.35], dtype=np.float64)

    def compute_loss(p):
        probs, attn = forward_batch(Xb, p, return_cache=False)
        y_smooth = np.full((2, NUM_CLASSES), 0.03 / (NUM_CLASSES - 1))
        y_smooth[np.arange(2), yb] = 0.97
        l_cls = -np.sum(y_smooth * np.log(probs + 1e-12)) / 2.0
        l_att = -np.sum(att_w[:, None] * att_t * np.log(attn + 1e-12)) / 2.0
        return l_cls + l_att

    _, _, cache = forward_batch(Xb, params, return_cache=True)
    grads = backward_batch(params, cache, yb, att_t, att_w, label_smoothing=0.03)

    eps = 1e-6
    max_err = 0.0
    for name in ("W_conv1", "W_conv2", "W_att1", "W_att2", "W_cls", "b_conv1", "b_att2"):
        arr = params[name]
        g = grads[name]
        for _ in range(4):
            idx = tuple(int(rng.integers(0, s)) for s in arr.shape)
            orig = arr[idx]
            arr[idx] = orig + eps
            lp = compute_loss(params)
            arr[idx] = orig - eps
            lm = compute_loss(params)
            arr[idx] = orig
            num_g = (lp - lm) / (2 * eps)
            err = abs(num_g - g[idx])
            if err > max_err:
                max_err = err
    assert max_err < 1e-5, f"Gradient check failed: max_err={max_err}"
    return max_err


def evaluate_split(split_data, params):
    X, y, att_t, _ = split_data
    probs, attn = forward_batch(X.astype(np.float64), params, return_cache=False)
    preds = np.argmax(probs, axis=1)
    acc = float(np.mean(preds == y))
    loss = float(-np.mean(np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0))))
    conf = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    for yt, yp in zip(y, preds):
        conf[yt, yp] += 1

    # Measure temporal localization hit rate on cheating sequences:
    # peak attention falls within +-1s of the true active anomaly window
    cheat_mask = y > 0
    cheat_indices = np.where(cheat_mask)[0]
    loc_hits = 0
    mass_in_window = []
    for idx in cheat_indices:
        active = np.where(att_t[idx] > 0)[0]
        lo = max(0, int(active.min()) - 1)
        hi = min(TIME_STEPS - 1, int(active.max()) + 1)
        peak = int(np.argmax(attn[idx]))
        if lo <= peak <= hi:
            loc_hits += 1
        mass_in_window.append(float(np.sum(attn[idx, lo : hi + 1])))
    loc_hit_rate = loc_hits / max(1, len(cheat_indices))
    mean_window_mass = float(np.mean(mass_in_window)) if mass_in_window else 0.0
    return acc, loss, conf, loc_hit_rate, mean_window_mass


def train_tcn_attention(
    train_data,
    val_data,
    epochs: int = 95,
    batch_size: int = 48,
    lr: float = 0.0045,
    l2: float = 1.5e-3,
    label_smoothing: float = 0.03,
):
    rng = np.random.default_rng(SEED + 19)
    params = init_params(SEED + 7)
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(val) for k, val in params.items()}
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    X_tr, y_tr, att_tr, attw_tr = train_data
    n_train = len(y_tr)
    step = 0
    best_score = -1.0
    best_loss = float("inf")
    best_params = None

    weight_keys = {"W_conv1", "W_conv2", "W_att1", "W_att2", "W_cls"}

    for epoch in range(1, epochs + 1):
        perm = rng.permutation(n_train)
        curr_lr = lr * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * (epoch - 1) / epochs)))

        for start in range(0, n_train, batch_size):
            b_idx = perm[start : start + batch_size]
            Xb = X_tr[b_idx].astype(np.float64)
            # Subtle training jitter for smooth boundaries & sensor robustness
            Xb = np.clip(Xb + rng.normal(0.0, 0.015, size=Xb.shape), 0.0, 1.0)
            yb = y_tr[b_idx]
            att_tb = att_tr[b_idx].astype(np.float64)
            att_wb = attw_tr[b_idx].astype(np.float64)

            _, _, cache = forward_batch(Xb, params, return_cache=True)
            grads = backward_batch(params, cache, yb, att_tb, att_wb, label_smoothing=label_smoothing)

            step += 1
            b1_corr = 1.0 - (beta1 ** step)
            b2_corr = 1.0 - (beta2 ** step)

            for k in params:
                g = grads[k]
                if k in weight_keys:
                    g = g + l2 * params[k]
                m[k] = beta1 * m[k] + (1.0 - beta1) * g
                v[k] = beta2 * v[k] + (1.0 - beta2) * (g * g)
                m_hat = m[k] / b1_corr
                v_hat = v[k] / b2_corr
                params[k] -= curr_lr * m_hat / (np.sqrt(v_hat) + eps)

        val_acc, val_loss, _, val_loc, _ = evaluate_split(val_data, params)
        # Prefer highest validation accuracy, breaking ties with lower validation loss
        if (val_acc > best_score) or (val_acc == best_score and val_loss < best_loss):
            best_score = val_acc
            best_loss = val_loss
            best_params = {k: arr.copy() for k, arr in params.items()}

        if epoch in (1, 15, 35, 60, 80, epochs):
            tr_acc, tr_loss, _, tr_loc, _ = evaluate_split(train_data, params)
            print(
                f"Epoch {epoch:3d}/{epochs} | "
                f"tr_loss={tr_loss:.4f} tr_acc={tr_acc*100:5.2f}% tr_loc={tr_loc*100:5.1f}% | "
                f"val_loss={val_loss:.4f} val_acc={val_acc*100:5.2f}% val_loc={val_loc*100:5.1f}%"
            )

    return best_params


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


def _make_float_tensor_proto(name: str, arr: np.ndarray) -> bytes:
    """Serialize onnx.TensorProto with FLOAT (data_type=1) and little-endian raw_data."""
    arr_f32 = np.ascontiguousarray(arr, dtype=np.float32)
    buf = bytearray()
    for d in arr_f32.shape:
        buf.extend(_field_varint(1, int(d)))     # repeated int64 dims = 1
    buf.extend(_field_varint(2, 1))              # data_type = TensorProto.FLOAT (1)
    buf.extend(_field_string(8, name))           # name = 8
    buf.extend(_field_bytes(9, arr_f32.tobytes()))  # raw_data = 9 (little-endian IEEE-754)
    return bytes(buf)


def _make_int64_tensor_proto(name: str, values: list[int]) -> bytes:
    """Serialize onnx.TensorProto with INT64 (data_type=7) for Opset 13 Squeeze/Unsqueeze axes."""
    buf = bytearray()
    buf.extend(_field_varint(1, len(values)))    # dims = [len(values)]
    buf.extend(_field_varint(2, 7))              # data_type = TensorProto.INT64 (7)
    buf.extend(_field_string(8, name))           # name = 8
    raw = struct.pack("<" + "q" * len(values), *values)
    buf.extend(_field_bytes(9, raw))             # raw_data = 9
    return bytes(buf)


def _make_value_info_proto(name: str, dims: list[int], elem_type: int = 1) -> bytes:
    shape_buf = bytearray()
    for d in dims:
        dim_msg = _field_varint(1, int(d))
        shape_buf.extend(_field_bytes(1, dim_msg))

    tensor_type_buf = bytearray()
    tensor_type_buf.extend(_field_varint(1, elem_type))
    tensor_type_buf.extend(_field_bytes(2, bytes(shape_buf)))

    type_proto = _field_bytes(1, bytes(tensor_type_buf))

    vi = bytearray()
    vi.extend(_field_string(1, name))
    vi.extend(_field_bytes(2, type_proto))
    return bytes(vi)


def _make_int_attribute_proto(name: str, val: int) -> bytes:
    """Serialize onnx.AttributeProto of type INT (2)."""
    buf = bytearray()
    buf.extend(_field_string(1, name))   # name = 1
    buf.extend(_field_varint(3, val))    # i = 3
    buf.extend(_field_varint(20, 2))     # type = 20 (AttributeType.INT = 2)
    return bytes(buf)


def _make_ints_attribute_proto(name: str, vals: list[int]) -> bytes:
    """Serialize onnx.AttributeProto of type INTS (7); field 8 is repeated int64 ints."""
    buf = bytearray()
    buf.extend(_field_string(1, name))   # name = 1
    for v in vals:
        buf.extend(_field_varint(8, int(v)))  # repeated int64 ints = 8
    buf.extend(_field_varint(20, 7))     # type = 20 (AttributeType.INTS = 7)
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


def serialize_onnx_tcn_attention(params_f32: dict[str, np.ndarray]) -> bytes:
    """
    Serialize the 1D Dilated TCN + Additive Temporal Attention graph to valid ONNX IR v7 / Opset 13.
      Input:   "sequence"          float32 [1, 30, 24]
      Outputs: "probabilities"     float32 [1, 6]
               "attention_weights" float32 [1, 30]
    """
    initializers = [
        _make_float_tensor_proto("W_conv1", params_f32["W_conv1"]),
        _make_float_tensor_proto("b_conv1", params_f32["b_conv1"]),
        _make_float_tensor_proto("W_conv2", params_f32["W_conv2"]),
        _make_float_tensor_proto("b_conv2", params_f32["b_conv2"]),
        _make_float_tensor_proto("W_att1", params_f32["W_att1"]),
        _make_float_tensor_proto("b_att1", params_f32["b_att1"]),
        _make_float_tensor_proto("W_att2", params_f32["W_att2"]),
        _make_float_tensor_proto("b_att2", params_f32["b_att2"]),
        _make_float_tensor_proto("W_cls", params_f32["W_cls"]),
        _make_float_tensor_proto("b_cls", params_f32["b_cls"]),
        _make_int64_tensor_proto("axes_1", [1]),
        _make_int64_tensor_proto("axes_2", [2]),
    ]

    nodes = [
        # 1. Transpose [1, 30, 24] -> [1, 24, 30]
        _make_node_proto(
            "Transpose",
            ["sequence"],
            ["x_ncl"],
            "transpose_in",
            attrs=[_make_ints_attribute_proto("perm", [0, 2, 1])],
        ),
        # 2. Conv1D_1 (in=24, out=24, k=3, pad=1, dil=1) + Relu
        _make_node_proto(
            "Conv",
            ["x_ncl", "W_conv1", "b_conv1"],
            ["conv1_out"],
            "conv1d_1",
            attrs=[
                _make_ints_attribute_proto("kernel_shape", [3]),
                _make_ints_attribute_proto("pads", [1, 1]),
                _make_ints_attribute_proto("strides", [1]),
                _make_ints_attribute_proto("dilations", [1]),
                _make_int_attribute_proto("group", 1),
            ],
        ),
        _make_node_proto("Relu", ["conv1_out"], ["relu1_out"], "relu_1"),
        # 3. Conv1D_2 (in=24, out=24, k=3, pad=2, dil=2) + Relu
        _make_node_proto(
            "Conv",
            ["relu1_out", "W_conv2", "b_conv2"],
            ["conv2_out"],
            "conv1d_2",
            attrs=[
                _make_ints_attribute_proto("kernel_shape", [3]),
                _make_ints_attribute_proto("pads", [2, 2]),
                _make_ints_attribute_proto("strides", [1]),
                _make_ints_attribute_proto("dilations", [2]),
                _make_int_attribute_proto("group", 1),
            ],
        ),
        _make_node_proto("Relu", ["conv2_out"], ["relu2_out"], "relu_2"),
        # 4. Transpose [1, 24, 30] -> H [1, 30, 24]
        _make_node_proto(
            "Transpose",
            ["relu2_out"],
            ["H"],
            "transpose_out",
            attrs=[_make_ints_attribute_proto("perm", [0, 2, 1])],
        ),
        # 5. Additive Temporal Attention -> attention_weights [1, 30]
        _make_node_proto("MatMul", ["H", "W_att1"], ["att_mm1"], "att_matmul1"),
        _make_node_proto("Add", ["att_mm1", "b_att1"], ["att_add1"], "att_add1"),
        _make_node_proto("Tanh", ["att_add1"], ["att_tanh"], "att_tanh"),
        _make_node_proto("MatMul", ["att_tanh", "W_att2"], ["att_mm2"], "att_matmul2"),
        _make_node_proto("Add", ["att_mm2", "b_att2"], ["att_add2"], "att_add2"),
        _make_node_proto("Squeeze", ["att_add2", "axes_2"], ["att_scores"], "att_squeeze"),
        _make_node_proto(
            "Softmax",
            ["att_scores"],
            ["attention_weights"],
            "att_softmax",
            attrs=[_make_int_attribute_proto("axis", 1)],
        ),
        # 6. Attention-Weighted Temporal Context Pool -> ctx [1, 24]
        _make_node_proto("Unsqueeze", ["attention_weights", "axes_1"], ["att_3d"], "ctx_unsqueeze"),
        _make_node_proto("MatMul", ["att_3d", "H"], ["ctx_3d"], "ctx_matmul"),
        _make_node_proto("Squeeze", ["ctx_3d", "axes_1"], ["ctx"], "ctx_squeeze"),
        # 7. Classifier Head -> probabilities [1, 6]
        _make_node_proto("MatMul", ["ctx", "W_cls"], ["logits_mm"], "cls_matmul"),
        _make_node_proto("Add", ["logits_mm", "b_cls"], ["logits"], "cls_add"),
        _make_node_proto(
            "Softmax",
            ["logits"],
            ["probabilities"],
            "cls_softmax",
            attrs=[_make_int_attribute_proto("axis", 1)],
        ),
    ]

    graph_buf = bytearray()
    for node in nodes:
        graph_buf.extend(_field_bytes(1, node))
    graph_buf.extend(_field_string(2, "VeritasTemporalTCNAttention"))
    for init in initializers:
        graph_buf.extend(_field_bytes(5, init))
    graph_buf.extend(
        _field_string(
            10,
            "VeritasProctor v2.0 1D Dilated TCN + Additive Temporal Attention Pooling [1,30,24] -> [1,6] + [1,30].",
        )
    )
    graph_buf.extend(_field_bytes(11, _make_value_info_proto("sequence", [1, TIME_STEPS, INPUT_FEATURES], 1)))
    graph_buf.extend(_field_bytes(12, _make_value_info_proto("probabilities", [1, NUM_CLASSES], 1)))
    graph_buf.extend(_field_bytes(12, _make_value_info_proto("attention_weights", [1, TIME_STEPS], 1)))

    # Opset 13 (default ai.onnx domain)
    opset_proto = _field_varint(2, 13)

    model_buf = bytearray()
    model_buf.extend(_field_varint(1, 7))  # ir_version = 7
    model_buf.extend(_field_string(2, "veritas-proctor-edge-ml"))
    model_buf.extend(_field_string(3, "2.0.0"))
    model_buf.extend(_field_string(4, "edu.southerncollege.veritasproctor"))
    model_buf.extend(_field_varint(5, 2))  # model_version = 2
    model_buf.extend(
        _field_string(
            6,
            "CHEESE/AutoOEP-inspired 1D Dilated TCN + Additive Temporal Attention ONNX Integrity Model.",
        )
    )
    model_buf.extend(_field_bytes(7, bytes(graph_buf)))
    model_buf.extend(_field_bytes(8, opset_proto))
    return bytes(model_buf)


def main():
    repo_root = Path(__file__).resolve().parent.parent
    onnx_out = repo_root / "client" / "public" / "models" / "integrity_temporal_tcn.onnx"
    weights_out = repo_root / "client" / "src" / "engines" / "temporalTcnWeights.json"

    onnx_out.parent.mkdir(parents=True, exist_ok=True)
    weights_out.parent.mkdir(parents=True, exist_ok=True)

    grad_err = verify_gradients()
    print(f"Analytical gradient check passed (max_err={grad_err:.2e})")

    print("Generating 2,400 realistic 30-second multimodal temporal sequences [2400, 30, 24]...")
    X, y, att_targets, att_weights = generate_temporal_dataset(n_total=2400, seed=SEED)
    train_data, val_data = stratified_split(X, y, att_targets, att_weights, val_ratio=0.20, seed=SEED + 1)
    print(f"Stratified split: {len(train_data[1])} train / {len(val_data[1])} validation sequences")

    print("Training 1D Dilated TCN (24->24 d=1 -> 24 d=2) + Additive Temporal Attention (24->12->1) -> 6 classes...")
    best_params = train_tcn_attention(train_data, val_data)

    # Quantize strictly to IEEE-754 float32 so ONNX binary & JS fallback match bit-for-bit
    params_f32 = {k: arr.astype(np.float32) for k, arr in best_params.items()}
    params_eval = {k: arr.astype(np.float64) for k, arr in params_f32.items()}

    tr_acc, tr_loss, _, tr_loc, tr_mass = evaluate_split(train_data, params_eval)
    val_acc, val_loss, val_conf, val_loc, val_mass = evaluate_split(val_data, params_eval)

    print("\n=== Final Float32 TCN-Attention Evaluation ===")
    print(f"Train Accuracy:      {tr_acc * 100:.2f}% (loss={tr_loss:.4f}, attn_loc_hit={tr_loc*100:.1f}%, win_mass={tr_mass:.3f})")
    print(f"Validation Accuracy: {val_acc * 100:.2f}% (loss={val_loss:.4f}, attn_loc_hit={val_loc*100:.1f}%, win_mass={val_mass:.3f})")
    print("Validation Confusion Matrix (rows=true, cols=pred):")
    for idx_c, row in enumerate(val_conf):
        print(f"  [{idx_c}] {TEMPORAL_RISK_CLASSES[idx_c]:32s}: {row.tolist()}")

    assert val_acc > 0.97, f"Validation accuracy {val_acc:.4f} did not exceed 97% target!"

    # Smoke tests: localized phone at seconds 18-23 & dim-lighting benign fairness test
    phone_seq = np.zeros((1, TIME_STEPS, INPUT_FEATURES), dtype=np.float32)
    phone_seq[0, :, 4] = 0.06
    phone_seq[0, :, 5] = 0.03
    phone_seq[0, 18:24, 6] = 0.91   # phone_object_conf at seconds 18..23
    phone_seq[0, 18:24, 9] = 0.80   # hand_object_interaction
    phone_seq[0, 18:24, 8] = 0.65   # hand_suspicious_ratio
    p_phone, a_phone = forward_batch(phone_seq.astype(np.float64), params_eval)
    phone_peak = int(np.argmax(a_phone[0]))
    print(
        f"\nLocalization test (phone at s=18..23): pred={TEMPORAL_RISK_CLASSES[int(np.argmax(p_phone[0]))]} "
        f"(p={p_phone[0, 2]:.4f}), argmax(attn)={phone_peak}, mass[17..24]={float(np.sum(a_phone[0, 17:25])):.4f}"
    )
    assert 17 <= phone_peak <= 24, f"Expected phone attention peak in [17..24], got {phone_peak}"
    assert int(np.argmax(p_phone[0])) == 2, f"Expected secondary_device_risk (2), got {np.argmax(p_phone[0])}"

    dim_seq = np.zeros((1, TIME_STEPS, INPUT_FEATURES), dtype=np.float32)
    dim_seq[0, :, 23] = 0.80  # lighting_quality_deficit = 0.80
    dim_seq[0, :, 4] = 0.20   # mild dim-light identity jitter
    dim_seq[0, :, 5] = 0.16   # mild dim-light liveness grain
    dim_seq[0, :, 2] = 0.12   # mild dim-light gaze jitter
    p_dim, a_dim = forward_batch(dim_seq.astype(np.float64), params_eval)
    print(
        f"Fairness test (dim lighting=0.80, benign): pred={TEMPORAL_RISK_CLASSES[int(np.argmax(p_dim[0]))]} "
        f"(benign={p_dim[0, 0]:.4f}, max_attn={float(np.max(a_dim[0])):.4f})"
    )
    assert p_dim[0, 0] > 0.88, f"Expected benign > 0.88 on dim-lighting sequence, got {p_dim[0, 0]:.4f}"

    # Export binary ONNX file
    onnx_bytes = serialize_onnx_tcn_attention(params_f32)
    onnx_out.write_bytes(onnx_bytes)
    print(f"\nSaved ONNX TCN-Attention model -> {onnx_out} ({len(onnx_bytes)} bytes)")

    # Export exact float32 weights for deterministic JS fallback
    weights_payload = {
        "modelName": "VeritasTemporalTCNAttention",
        "version": "2.0.0",
        "modelArch": "tcn-attention-30x24",
        "irVersion": 7,
        "opsetVersion": 13,
        "architecture": {
            "timeSteps": TIME_STEPS,
            "inputFeatures": INPUT_FEATURES,
            "convChannels": CONV_CHANNELS,
            "kernelSize": KERNEL_SIZE,
            "dilations": [1, 2],
            "pads": [1, 2],
            "attentionDim": ATTN_DIM,
            "numClasses": NUM_CLASSES,
        },
        "inputName": "sequence",
        "outputNames": ["probabilities", "attention_weights"],
        "featureNames": TEMPORAL_FEATURE_NAMES,
        "riskClasses": TEMPORAL_RISK_CLASSES,
        "metrics": {
            "datasetSize": int(len(y)),
            "trainSize": int(len(train_data[1])),
            "valSize": int(len(val_data[1])),
            "trainAccuracy": round(tr_acc, 4),
            "validationAccuracy": round(val_acc, 4),
            "validationLoss": round(val_loss, 4),
            "attentionLocalizationHitRate": round(val_loc, 4),
            "meanWindowAttentionMass": round(val_mass, 4),
            "phoneLocalizationPeak": phone_peak,
            "dimLightingBenignProb": round(float(p_dim[0, 0]), 4),
        },
        "W_conv1": params_f32["W_conv1"].tolist(),
        "b_conv1": params_f32["b_conv1"].tolist(),
        "W_conv2": params_f32["W_conv2"].tolist(),
        "b_conv2": params_f32["b_conv2"].tolist(),
        "W_att1": params_f32["W_att1"].tolist(),
        "b_att1": params_f32["b_att1"].tolist(),
        "W_att2": params_f32["W_att2"].tolist(),
        "b_att2": params_f32["b_att2"].tolist(),
        "W_cls": params_f32["W_cls"].tolist(),
        "b_cls": params_f32["b_cls"].tolist(),
    }
    weights_out.write_text(json.dumps(weights_payload, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"Saved JSON weights -> {weights_out} ({os.path.getsize(weights_out)} bytes)")


if __name__ == "__main__":
    main()
