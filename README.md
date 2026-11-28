# VeritasProctor v5.0 — Southern College MBA Edition

An open-source, self-hostable **Edge-ONNX + Dual-Camera + Deterministic Behavioral Forensics + Downloadable Browser Guard / Desktop Kiosk AI Proctoring & Multi-Format MBA Assessment Platform** hardened for high-stakes institutional examinations, built from research papers (**CHEESE**, **AutoOEP**, **Yoder-Himes et al.**, **CheatBench**) and **9 locally bundled Apache-2.0 / MIT AI models** (**zero AGPL-3.0 taint**) to reach full feature parity with **ProctorU (Meazure Learning), Honorlock, Proctorio, Respondus LockDown Browser + Monitor, Examity, ExamSoft, Mercer Mettl, Talview, ProctorExam, and Integrity Advocate** — while cutting institutional TCO by **82%–98%**.

---

## Bundled Local Edge AI Model Zoo (`client/public/models/`, 27 MB Total — 100% Apache-2.0 / MIT)

All 9 models are bundled locally and audited at boot via `GET /api/models/manifest` with SHA-256 checksums (zero external CDN dependency during exams, zero AGPL-3.0 copyleft; WASM runtimes auto-stage from `node_modules` via `scripts/stage-wasm.mjs`):

| Model File | License | Architecture / Tensor I/O | Role in VeritasProctor |
|---|---|---|---|
| `integrity_temporal_tcn.onnx` | Apache-2.0 *(custom)* | 1D Dilated TCN (`d=1,2`) + Additive Temporal Attention `[1,30,24]` → `probs [1,6]` + `attn [1,30]` | Tier-2 30-second temporal fusion (runs off-main-thread in `onnxWorker.js`), peak-second MIL localization & CheatBench `benign`/`attempt`/`confirmed` scoring |
| `integrity_decision.onnx` | Apache-2.0 *(custom)* | Calibrated 2-layer MLP `[1,16]` → `[1,5]` | Ultra-fast snapshot fallback decision classifier |
| `yolox_nano.onnx` | Apache-2.0 *(Megvii)* | Anchor-free multi-stride `[8,16,32]` `[1,3,416,416]` → `[1,3549,85]` | Edge COCO-80 prohibited object detector (`cell phone`, `book`, `laptop`, `tv`, `remote`, `person`) |
| `facex_nano.onnx` | Apache-2.0 *(FaceX)* | Mobile CNN `[1,3,112,112]` → `256-D` L2 embedding | Continuous neural biometric face verification vs. enrolled ID selfie |
| `minifasnet_v2.onnx` | Apache-2.0 *(Minivision)* | Scaled `2.7×` crop `[1,3,80,80]` → `[1,3]` softmax | Passive face anti-spoofing / liveness (defeats printed photo & phone-screen replay attacks) |
| `silero_vad.onnx` | MIT *(Silero v5)* | Stateful LSTM `[1,512]` + `[2,1,128]` @ 16 kHz → `p_speech` | Always-on neural Voice Activity Detection paired with 26-D MFCC speaker voiceprint drift & AV lip-sync check |
| `face_landmarker.task` | Apache-2.0 *(MediaPipe)* | 478 3D landmarks + 52 ARKit blendshapes + 4×4 pose matrix | Head pose (Yaw/Pitch/Roll), personal monitor-angle calibrated eye gaze, jaw/lip MAR motion |
| `hand_landmarker.task` | Apache-2.0 *(MediaPipe)* | 21 3D landmarks × 2 hands | Ear/face proximity & AutoOEP Hand-Object Interaction (HOI) scoring |
| `efficientdet_lite0.tflite` | Apache-2.0 *(MediaPipe)* | EfficientDet-Lite0 float16 | Secondary local browser & mobile companion object detector |

---

## High-Stakes Reliability, Multi-Format Assessments, Downloadable Add-Ons & Forensics

- **Multi-Format Graduate MBA Assessments (`MBA 640`, `MBA 615`, `MBA 670`, `MBA 690 Capstone`):** Supports deterministic per-session shuffled **Multiple-Choice**, formula-capable **Financial Modeling Spreadsheets** (`=SUM`, `=AVERAGE`, `=NPV`, cell references, cycle protection, tolerance-based auto-grading with `expectedTargets` stripped from students), and **Executive Case Essays** (paste/drop blocking, deterministic Keystroke-Cadence Authorship Forensics, and interactive **Faculty Rubric Grading** via `/api/sessions/:id/grade-rubric`).
- **5-Provider Tier 3 VLM / LLM Adjudicator (`/api/admin/llm-config`):** Supports **Local Expert Engine** (zero-API deterministic fallback), **OpenAI / OpenRouter**, **Anthropic Claude**, **Google Gemini**, and **Self-Hosted Ollama / vLLM** (`qwen3-vl:8b` / `llama3.2-vision`) with optional base64 flagged keyframe bundling, masked API key storage, and live connection/dry-run testing right from `/admin`.
- **Downloadable Security Add-Ons (Live `.zip` Distribution via `/admin` & `/api/downloads/*`):**
  - **Browser Guard MV3 Extension (`extension/`):** Load-unpacked Chrome/Edge/Brave extension auditing split-screen windows, open tabs, 23 banned AI/solver extensions, 20 prohibited domains, physical displays, and active window focus with signed `SHA-256` attestations.
  - **Sentinel Desktop Kiosk & OS Agent (`desktop-agent/`):** Cross-platform Electron Kiosk (`setContentProtection(true)`, clipboard wipe, display hot-plug guard) + 53-signature OS Process Sentinel catching `Cluely`, `Interview Coder`, `OBS`, `TeamViewer`, `AnyDesk`, `Discord`, `VMware`, `VirtualBox`, `Wireshark`, and `Cheat Engine` with `HMAC-SHA256` attestations.
- **Deterministic Behavioral Telemetry & Cohort Z-Score Inference (`telemetryCollector.js` + `behavioralAnalytics.js`):** 24-cell (6×4) spatial screen **Eye-Focus Heatmap** + 4 off-screen perimeter zones, Shannon gaze entropy, millisecond main-window active duty cycle, cursor boundary exit edge bias (second-monitor inference) & teleportation jump detection, per-question dwell/WPM micro-timelines, **post-blur/post-exit answer-flip causality**, and accommodation-adjusted **Cohort Z-Scores** fused into Tier 3 Adjudication.
- **Tamper-Evident Cryptographic Audit Chain:** Every telemetry event, proctor action, break, rubric grade, and appeal is chained via **SHA-256 (`prev_hash` → `event_hash`) + HMAC-SHA256 signature** in SQLite WAL mode (stress-tested at 20 concurrent examinees / 100 parallel writes with 0 errors), independently verifiable via `GET /api/sessions/:id/verify-chain`.
- **Server-Authoritative Clock, Crash Recovery, Hardware Resilience & Enterprise Interop:** Zero exam seconds lost on proctor pauses or **Supervised ADA Breaks (`on_break`)**, **Single-Active-Session Lease Lock (`X-Veritas-Lease`)**, **Off-Main-Thread ONNX Web Worker**, **4-Tier Hysteresis `PerformanceGovernor`** + automatic Software-WebGL CPU XNNPACK routing, **1.5s Gaze Calibration**, **12s Companion Reconnect Grace**, **IndexedDB Offline Sync Queue**, **RBAC WebRTC Live Video Pop-In**, **Dual-Layer Steganographic + Canvas Micro-Dot (`VP-XXXX-XXXX-XX`) Watermarks**, ETH Zurich **Safe Exam Browser (`.seb` + SHA-256 attestation)**, **LTI 1.3 (RSA-2048 JWKS + OIDC + RS256 + IMS AGS 2.0)**, sliding-window rate limiting, GitHub Actions CI (`.github/workflows/ci.yml`), and **Docker + Caddy Auto-HTTPS** deployment kit.

---

## Quick Start & Deployment

```bash
# Install dependencies (auto-stages ONNX & MediaPipe WASM on build/test)
npm install

# Stage browser WASM assets explicitly (optional; runs automatically on prebuild/pretest)
npm run stage:wasm

# (Optional) Re-train & export both custom ONNX decision models
python3 ml/train_decision_onnx.py
python3 ml/train_temporal_tcn_onnx.py

# Build production React client & run all 71 automated tests (62 integration/stress + 9 real Chrome E2E)
npm run build
npm test

# Start production server (HTTP + WS + built client on :3001)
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
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — System specification, tensor contracts, SQLite schema, REST API, and WebSocket protocol.
