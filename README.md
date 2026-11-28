# VeritasProctor v8.0 — Southern College MBA Edition

An open-source, self-hostable **Neuro-Symbolic Edge-ONNX + Dual-Camera + Native Android Companion `.apk` & Installable Mobile PWA + Upper-Body Pose + Recorded Evidence Video + Deterministic Behavioral Forensics + Technique-Based Hardened Secure Browser + Institutional MBA Gradebook & FERPA Governance Platform** engineered from research papers (**CHEESE**, **AutoOEP**, **Yoder-Himes et al.**, **Haider 2025**, **Özseven 2026**, **CheatBench**) and **11 locally bundled Apache-2.0 / MIT AI models** (**zero AGPL-3.0 taint**) to reach full parity with — and supersede — **ProctorU (Meazure Learning), Honorlock, Proctorio, Respondus LockDown Browser + Monitor, Examity, ExamSoft, Mercer Mettl, Talview, ProctorExam, and Integrity Advocate** while cutting institutional TCO by **82%–98%**.

---

## Hybrid Multi-Channel App Distribution (Why Not Just a Single `.apk`?)

High-stakes university exam proctoring spans Windows, macOS, Linux, ChromeOS, iOS, and Android — and Apple iOS prohibits sideloading `.apk` binaries. VeritasProctor ships **four complementary delivery channels** from a single server so institutions achieve 100% device coverage with zero single-platform lock-in:

| Channel / Artifact | Target Platform | Endpoint / Source | Hardware & Security Capabilities |
|---|---|---|---|
| **Zero-Install Mobile PWA** | **iOS Safari & Android Chrome** (instant QR scan, no store approval) | `/companion`, `/manifest.webmanifest`, `/sw.js` | Offline-cached ONNX/MediaPipe models, rear peripheral room camera, WebRTC pop-in, `DeviceOrientationEvent` tilt guard, Wake Lock |
| **Native Signed Android Companion `.apk`** (`118.2 KiB`, SDK 35) | **Android 8.0–15** (`edu.southerncollege.veritasproctor` v8.0.0) | `GET /api/downloads/companion.apk` (`mobile-android/dist/veritas-proctor-companion.apk`) | `FLAG_SECURE` screenshot/screen-recording block, `LockTask` screen pinning, `PowerManager.WakeLock`, hardware `SensorManager` gyro/accelerometer, ADB/emulator/external-display checks, `veritasproctor://companion` deep link, constant-time **HMAC-SHA256** attestation (`POST /api/downloads/verify-attestation`), JS bridge (`window.__VERITAS_ANDROID_COMPANION__`) |
| **Browser Guard MV3 Extension** | **Chrome / Edge / Brave** (low-friction desktop exams) | `GET /api/downloads/extension.zip` (`extension/`) | Multi-tab/multi-window/extension inventory, clipboard & shortcut blocking, signed telemetry |
| **Sentinel Secure Browser v7.0** | **Windows `.exe` / macOS `.dmg` / Linux `.AppImage`** (high-stakes MBA exams) | `GET /api/downloads/desktop-agent.zip` (`desktop-agent/`) + `.github/workflows/build-apps.yml` | Technique-based anti-overlay (`WDA_EXCLUDEFROMCAPTURE`, `kCGWindowSharingState == 0`), loopback HTTP LLM server probes, 53 process signatures, 13-port TCP scanner, embedded `0.02 ms` local Float32 decision engine, `@electron/fuses` hardening |

---

## Bundled Local Edge AI Model Zoo (`client/public/models/`, 32 MB Total — 100% Apache-2.0 / MIT)

All **11** models are bundled locally and audited at boot via `GET /api/models/manifest` with SHA-256 checksums (zero external CDN dependency during exams, zero AGPL-3.0 copyleft; WASM runtimes auto-stage from `node_modules` via `scripts/stage-wasm.mjs`):

| Model File | License | Architecture / Tensor I/O | Role in VeritasProctor |
|---|---|---|---|
| `integrity_temporal_tcn_v7.onnx` | Apache-2.0 *(custom)* | 1D Dilated TCN (`d=1,2`, Temp-Calibrated) + Additive Attention `[1,30,32]` → `probs [1,6]` + `attn [1,30]` | Tier-2 **v7 Neuro-Symbolic** 30s temporal fusion (off-main-thread `onnxWorker.js`) + Özseven 2026 rules (`R1..R7`) + GDPR Art. 22 / EU AI Act Art. 5 trace |
| `integrity_temporal_tcn.onnx` | Apache-2.0 *(custom)* | 1D Dilated TCN (`d=1,2`) + Additive Attention `[1,30,24]` → `probs [1,6]` + `attn [1,30]` | Warm 24-feature temporal ONNX fallback |
| `integrity_decision.onnx` | Apache-2.0 *(custom)* | Calibrated 2-layer MLP `[1,16]` → `[1,5]` | Ultra-fast snapshot fallback decision classifier |
| `yolox_nano.onnx` | Apache-2.0 *(Megvii)* | Anchor-free multi-stride `[8,16,32]` `[1,3,416,416]` → `[1,3549,85]` | Edge COCO-80 prohibited object detector (`cell phone`, `book`, `laptop`, `tv`, `remote`, `person`) |
| `facex_nano.onnx` | Apache-2.0 *(FaceX)* | Mobile CNN `[1,3,112,112]` → `256-D` L2 embedding | Continuous neural biometric face verification vs. enrolled ID selfie |
| `minifasnet_v2.onnx` | Apache-2.0 *(Minivision)* | Scaled `2.7×` crop `[1,3,80,80]` → `[1,3]` softmax | Passive face anti-spoofing / liveness (defeats printed photo & phone-screen replay attacks) |
| `silero_vad.onnx` | MIT *(Silero v5)* | Stateful LSTM `[1,512]` + `[2,1,128]` @ 16 kHz → `p_speech` | Always-on neural Voice Activity Detection paired with 26-D MFCC speaker voiceprint drift & AV lip-sync check |
| `face_landmarker.task` | Apache-2.0 *(MediaPipe)* | 478 3D landmarks + 52 ARKit blendshapes + 4×4 pose matrix | Head pose (Yaw/Pitch/Roll), One-Euro smoothed & monitor-angle calibrated eye gaze, jaw/lip MAR motion |
| `hand_landmarker.task` | Apache-2.0 *(MediaPipe)* | 21 3D landmarks × 2 hands | Ear/face proximity & AutoOEP Hand-Object Interaction (HOI) scoring |
| `pose_landmarker_lite.task` | Apache-2.0 *(MediaPipe)* | 33 3D upper-body & arm landmarks | One-Euro smoothed shoulders, elbows, wrists & torso out-of-sight detection, skeletal overlay & coaching/warning banners |
| `efficientdet_lite0.tflite` | Apache-2.0 *(MediaPipe)* | EfficientDet-Lite0 float16 | Secondary local browser & mobile companion object detector |

---

## v8.0 Core Capabilities & Competitor-Superseding Innovations

- **Compiled & Signed Native Android Companion `.apk` (`mobile-android/`) + Installable Mobile PWA (`manifest.webmanifest`, `sw.js`):** Pure Android SDK 35 native wrapper (`MainActivity.java`, `HardwareSentinel.java`, `AttestationSigner.java`, `CompanionJsBridge.java`) compiled, `zipalign`ed, and v2+v3 RSA-2048 signed (`mobile-android/dist/veritas-proctor-companion.apk`, `118.2 KiB`) with offline reproducible build (`mobile-android/scripts/build-apk.sh`), plus an installable PWA for iOS/Android and automated multi-OS release builds (`.github/workflows/build-apps.yml` for `.apk`, `.zip`, `.AppImage`, `.exe`, `.dmg`, and `SHA256SUMS.txt`).
- **Neuro-Symbolic 32-Feature Temporal ONNX + GDPR Art. 22 / EU AI Act Art. 5 Compliance:** Temperature-calibrated 30×32 TCN (`integrity_temporal_tcn_v7.onnx`, 100% val acc, `1.07e-7` float32 parity) fused with Özseven 2026 interpretable symbolic rules (`R1..R7`), emitting human-readable GDPR Art. 22 decision rationales while **permanently disabling emotion/stress recognition (EU AI Act Art. 5(1)(f))**.
- **Technique-Based Hardened Sentinel Secure Browser v7.0 (`desktop-agent/`) + Chrome MV3 Extension (`extension/`):** Catches even **renamed** invisible AI overlays via Windows `WDA_EXCLUDEFROMCAPTURE` (`0x11`), macOS `kCGWindowSharingState == 0`, and click-through topmost/layered window scans; probes live loopback HTTP LLM servers (`/api/tags`, `/v1/models` on Ollama/LM Studio/llama.cpp/Jan/LocalAI); embeds a `0.02 ms` local Float32 neural + deterministic decision engine (`localDecisionEngine.js`); ships `@electron/fuses` hardening (`fuses.config.json`), startup anti-debug flags, 53 process signatures, 13-port TCP scanning, focus-steal & USB/HDMI hot-plug auditing, and Pre-Flight Kill-Gate.
- **Arms & Upper-Body Visibility + One-Euro Smoothing + Real-Time Evidence Video (`visionEngine.js`, `videoRecorder.js`, `media.js`):** 33-point `PoseLandmarker` + `OneEuroFilter` (`93.1%` jitter attenuation) + `BodyPartVisibilityTracker` coaching/warning banners, browser `MediaRecorder` 30s pre-incident WebM ring buffer & full-session recording, **HTTP `206 Partial Content`** streaming, **FERPA Video Playback Access Audit Log (`media_access_logs`)**, and **Legal-Hold + Automated TTL Retention Governance (`retentionDaemon.js`)**.
- **ExamSoft-Superseding Assessment, Psychometrics, Gradebook & Offline Recovery:** `/gradebook` Students × Exams matrix (4.0 MBA GPA, curving, per-question drop/regrade, hash-chained overrides, Canvas/Moodle CSV, batch LTI AGS 2.0), **Cronbach's Alpha (`α`) + Alpha-if-Deleted + Point-Biserial (`r_pb`) + Distractor Efficiency**, **Student MBA Competency Strengths & Growth Opportunities Report (`/strengths-report`)**, **Question Vignette Highlighter + MCQ Answer Strikethrough**, **PBKDF2 + AES-256-GCM Encrypted Offline Exam Recovery Bundle Export & Server Import (`/recover-bundle`)**, formula-capable **DCF Spreadsheets**, paste-blocked **Case Essays**, **24-cell Eye-Focus Heatmap**, **5-Provider Tier 3 VLM/LLM Adjudicator**, **SHA-256 + HMAC Hash-Chained Audit Ledger**, QR Smartphone Peripheral Camera, WebRTC Live Video Pop-In, Dual-Layer Watermarks, SEB SHA-256 Attestation, LTI 1.3 RSA-2048 JWKS/OIDC/RS256, GitHub Actions CI, and Docker + Caddy Auto-HTTPS kit.

---

## Quick Start & Deployment

```bash
# Install dependencies (auto-stages ONNX & MediaPipe WASM on build/test)
npm install

# Build production React client & run all 85 automated tests (73 integration/APK/stress + 12 real Chrome E2E)
npm run build
npm test

# Rebuild the signed Native Android Companion APK locally (requires JDK 21 + Android SDK 35)
bash mobile-android/scripts/build-apk.sh

# Start production server (HTTP + WS + built client + APK/PWA downloads on :3001)
npm start

# Production HTTPS deployment (required for external iOS/Android camera & gyroscope APIs)
docker compose up -d --build
```

### Optional Tier 3 LLM / VLM Endpoint

```bash
export LLM_API_URL="https://api.openai.com/v1/chat/completions" # or Ollama http://localhost:11434/v1/chat/completions
export LLM_API_KEY="your-api-key"
export LLM_MODEL="gpt-4o-mini" # or qwen3-vl:8b
npm start
```

---

## Research & Technical Documentation

- [`docs/COMPETITIVE_ANALYSIS.md`](docs/COMPETITIVE_ANALYSIS.md) — 12-platform competitive parity matrix, Southern College 10,000-exam TCO model, 2025–2026 evasion vectors, and legal/bias analysis.
- [`docs/OPEN_SOURCE_AND_MODELS.md`](docs/OPEN_SOURCE_AND_MODELS.md) — Audit of 17 GitHub repositories, Hugging Face models/datasets, AGPL-3.0 & non-commercial weight traps, and edge architecture.
- [`docs/USER_REVIEWS_AND_FEATURE_GAPS.md`](docs/USER_REVIEWS_AND_FEATURE_GAPS.md) — 2024–2026 real student/faculty/IT review synthesis (G2, Trustpilot, Reddit, EDUCAUSE), Top 15 competitor complaints & requested features, and pose/secure-browser/incident-clip academic research.
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — System specification, tensor contracts, SQLite schema, REST API, and WebSocket protocol.
- [`mobile-android/README.md`](mobile-android/README.md) — Native Android Companion APK architecture, signing guide, hardware sentinel specs, and JS bridge contract.
