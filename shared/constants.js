export const INSTITUTION = {
  name: 'Southern College',
  school: 'School of Business — MBA Program',
  platformName: 'VeritasProctor',
  version: '1.0.0',
  honorPledge:
    'On my honor as a Southern College MBA candidate, I affirm that I will complete this examination independently without unauthorized devices, external assistance, AI tools, or prohibited materials, and I consent to privacy-preserving edge integrity monitoring for this assessment.',
};

export const STRICTNESS_PROFILES = {
  adaptive: {
    id: 'adaptive',
    label: 'Low-Stakes Adaptive',
    description: 'Browser guard + periodic primary webcam ONNX checks; companion camera optional.',
    requireCompanion: false,
    requireScreenShare: false,
    gazeThresholdSec: 5.0,
    audioSensitivity: 0.65,
    autoPauseCriticalCount: 5,
  },
  standard_mba: {
    id: 'standard_mba',
    label: 'Standard MBA Closed-Book',
    description: 'Full primary webcam (face, gaze, hands, objects), audio/lip-sync, browser lock, and recommended mobile peripheral camera.',
    requireCompanion: true,
    requireScreenShare: false,
    gazeThresholdSec: 3.0,
    audioSensitivity: 0.5,
    autoPauseCriticalCount: 3,
  },
  high_stakes: {
    id: 'high_stakes',
    label: 'High-Stakes Dual-Camera + Screen Lock',
    description: 'Mandatory dual-camera (primary + smartphone peripheral with gyroscope lock), screen share, continuous biometric check, and Safe Exam Browser compatibility.',
    requireCompanion: true,
    requireScreenShare: true,
    gazeThresholdSec: 2.2,
    audioSensitivity: 0.42,
    autoPauseCriticalCount: 2,
  },
};

export const ACCOMMODATION_PRESETS = {
  none: {
    id: 'none',
    label: 'Standard (No Accommodations)',
    extraTimeMultiplier: 1.0,
    gazeToleranceMultiplier: 1.0,
    audioToleranceMultiplier: 1.0,
    allowBreaks: false,
    allowScreenReader: false,
    allowExternalCalculator: false,
  },
  neurodivergent_gaze: {
    id: 'neurodivergent_gaze',
    label: 'Neurodivergent / ADHD Gaze & Movement Buffer',
    extraTimeMultiplier: 1.5,
    gazeToleranceMultiplier: 2.4,
    audioToleranceMultiplier: 1.35,
    allowBreaks: true,
    allowScreenReader: false,
    allowExternalCalculator: false,
  },
  screen_reader_assistive: {
    id: 'screen_reader_assistive',
    label: 'Assistive Technology / Screen Reader',
    extraTimeMultiplier: 1.5,
    gazeToleranceMultiplier: 2.0,
    audioToleranceMultiplier: 2.2,
    allowBreaks: true,
    allowScreenReader: true,
    allowExternalCalculator: false,
  },
  quantitative_financial_calc: {
    id: 'quantitative_financial_calc',
    label: 'Approved Physical Financial Calculator (HP 12C / BA II Plus)',
    extraTimeMultiplier: 1.0,
    gazeToleranceMultiplier: 1.6,
    audioToleranceMultiplier: 1.0,
    allowBreaks: false,
    allowScreenReader: false,
    allowExternalCalculator: true,
  },
};

export const FEATURE_NAMES = [
  'face_missing_ratio',
  'multi_face_ratio',
  'gaze_away_ratio',
  'head_pose_extreme_ratio',
  'identity_drift_score',
  'phone_object_conf',
  'notes_book_conf',
  'hand_suspicious_ratio',
  'audio_speech_ratio',
  'audio_lipsync_mismatch',
  'tab_blur_norm',
  'fullscreen_exit_norm',
  'clipboard_devtools_norm',
  'environment_spoof_flag',
  'companion_tamper_score',
  'answer_latency_anomaly',
];

export const RISK_CLASSES = [
  'benign',
  'gaze_notes_risk',
  'secondary_device_risk',
  'external_assistance_audio',
  'browser_environment_violation',
];

export const RISK_CLASS_LABELS = {
  benign: 'Normal Exam Behavior',
  gaze_notes_risk: 'Off-Screen Gaze / Notes Risk',
  secondary_device_risk: 'Unauthorized Device / Phone Risk',
  external_assistance_audio: 'External Assistance / Audio Anomaly',
  browser_environment_violation: 'Browser / Environment Integrity Breach',
  impersonation_spoof_risk: 'Identity Mismatch / Face Spoof Risk',
};

export const TEMPORAL_WINDOW_STEPS = 30;

export const TEMPORAL_FEATURE_NAMES = [
  'face_missing_ratio',          // 0: fraction of frames with 0 faces in 1s bucket
  'multi_face_ratio',            // 1: fraction of frames with >=2 faces
  'gaze_away_ratio',             // 2: off-screen gaze indicator
  'head_pose_extreme_ratio',     // 3: |yaw|>32 or pitch out of range
  'identity_drift_score',        // 4: FaceX-Nano 256-D cosine drift from baseline selfie
  'liveness_spoof_prob',         // 5: MiniFASNetV2 passive photo/replay spoof probability
  'phone_object_conf',           // 6: YOLOX-Nano / MediaPipe phone detection confidence
  'notes_book_conf',             // 7: book / notebook / secondary laptop confidence
  'hand_suspicious_ratio',       // 8: hands near ear/face or off-desk reach
  'hand_object_interaction',     // 9: AutoOEP Hand-Object Interaction (HOI) proximity/IoU
  'audio_speech_ratio',          // 10: Silero VAD v5 neural speech probability
  'audio_lipsync_mismatch',      // 11: speech active while jaw/lips stationary
  'speaker_voiceprint_drift',    // 12: MFCC cosine drift vs enrolled candidate voiceprint
  'tab_blur_norm',               // 13: tab switch / window blur signal
  'fullscreen_exit_norm',        // 14: fullscreen exit / screen-share termination
  'clipboard_devtools_norm',     // 15: clipboard / DevTools / synthetic input attempts
  'environment_spoof_flag',      // 16: virtual camera / multi-monitor / VM flag
  'companion_tamper_score',      // 17: mobile peripheral tilt / background / disconnect
  'companion_object_conf',       // 18: unauthorized device/notes seen by peripheral phone cam
  'dual_cam_disagreement',       // 19: front webcam calm while peripheral cam shows motion/activity
  'overlay_gaze_dom_mismatch',   // 20: off-DOM corner gaze fixation (invisible AI overlay pattern)
  'keystroke_anomaly_score',     // 21: dwell/flight rhythm deviation or synthetic burst
  'answer_latency_anomaly',      // 22: suspiciously rapid answer on complex MBA item
  'lighting_quality_deficit',    // 23: low-light CLAHE deficit (fairness calibrator, NOT guilt!)
];

export const TEMPORAL_FEATURE_NAMES_V7 = [
  ...TEMPORAL_FEATURE_NAMES,
  'hands_below_desk_ratio',        // 24: PoseLandmarker arms/wrists out-of-frame ratio
  'shoulder_asymmetry_or_slump',   // 25: PoseLandmarker posture tilt/slump
  'body_part_missing_streak',      // 26: normalized missing-limb duration streak
  'os_overlay_or_llm_port_flag',   // 27: Desktop Sentinel v6/v7 capture-excluded overlay or local LLM port (:11434/:1234)
  'hardware_capture_vdd_flag',     // 28: USB capture card / Elgato / DisplayLink / HDMI hot-plug
  'foreground_focus_hijack_ratio', // 29: OS active foreground window stolen by external app
  'cursor_edge_exit_bias',         // 30: second-monitor right/left boundary cursor exit bias
  'post_leave_answer_flip_score',  // 31: deterministic post-blur/post-exit answer flip causality
];

export const TEMPORAL_RISK_CLASSES = [
  'benign',
  'gaze_notes_risk',
  'secondary_device_risk',
  'external_assistance_audio',
  'browser_environment_violation',
  'impersonation_spoof_risk',
];

export const CHEATBENCH_STATES = {
  BENIGN: 'benign',
  ATTEMPT: 'attempt',
  CONFIRMED: 'confirmed',
};

export const EVENT_SOURCES = {
  PRIMARY_CAM: 'primary_cam',
  COMPANION_CAM: 'companion_cam',
  AUDIO: 'audio',
  BROWSER: 'browser',
  ONNX_DECISION: 'onnx_decision',
  PROCTOR: 'proctor',
};

export const EVENT_SEVERITIES = {
  INFO: 'info',
  LOW: 'low',
  MEDIUM: 'medium',
  HIGH: 'high',
  CRITICAL: 'critical',
};

export const PROHIBITED_OBJECT_MAP = {
  'cell phone': { category: 'phone', severity: 'critical', label: 'Cell Phone Detected' },
  'mobile phone': { category: 'phone', severity: 'critical', label: 'Mobile Phone Detected' },
  smartphone: { category: 'phone', severity: 'critical', label: 'Smartphone Detected' },
  remote: { category: 'phone', severity: 'high', label: 'Handheld Electronic Device Detected' },
  book: { category: 'notes', severity: 'high', label: 'Book / Reference Material Detected' },
  notebook: { category: 'notes', severity: 'high', label: 'Notebook / Printed Notes Detected' },
  laptop: { category: 'secondary_screen', severity: 'critical', label: 'Secondary Laptop Detected' },
  tablet: { category: 'secondary_screen', severity: 'critical', label: 'Tablet Device Detected' },
  tv: { category: 'secondary_screen', severity: 'high', label: 'External Display / Monitor Detected' },
  headphones: { category: 'audio_device', severity: 'high', label: 'Headphones / Earbuds Detected' },
};

export const VIRTUAL_CAMERA_PATTERNS = [
  /obs\s*virtual/i,
  /manycam/i,
  /snap\s*camera/i,
  /camtwist/i,
  /droidcam/i,
  /iriun/i,
  /epoccam/i,
  /xsplit\s*vcam/i,
  /youcam/i,
  /mmhmm/i,
  /loom/i,
  /virtual\s*cam/i,
  /ndi\s*video/i,
];

export function computeRiskLevel(trustScore) {
  if (trustScore >= 82) return 'LOW';
  if (trustScore >= 62) return 'ELEVATED';
  if (trustScore >= 40) return 'HIGH';
  return 'CRITICAL';
}
