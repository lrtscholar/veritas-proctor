# VeritasProctor v6.0 — Southern College MBA Edition

An open-source, self-hostable **Edge-ONNX + Dual-Camera + Upper-Body Pose + Recorded Evidence Video + Deterministic Behavioral Forensics + Hardened Secure Browser + Institutional MBA Gradebook Platform** engineered from research papers (**CHEESE**, **AutoOEP**, **Yoder-Himes et al.**, **Haider 2025**, **Özseven 2026**, **CheatBench**) and **10 locally bundled Apache-2.0 / MIT AI models** (**zero AGPL-3.0 taint**) to reach full parity with — and supersede — **ProctorU (Meazure Learning), Honorlock, Proctorio, Respondus LockDown Browser + Monitor, Examity, ExamSoft, Mercer Mettl, Talview, ProctorExam, and Integrity Advocate** while cutting institutional TCO by **82%–98%**.

---

## Bundled Local Edge AI Model Zoo (`client/public/models/`, 32 MB Total — 100% Apache-2.0 / MIT)

All **10** models are bundled locally and audited at boot via `GET /api/models/manifest` with SHA-256 checksums (zero external CDN dependency during exams, zero AGPL-3.0 copyleft; WASM runtimes auto-stage from `node_modules` via `scripts/stage-wasm.mjs`):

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
| `pose_landmarker_lite.task` | Apache-2.0 *(MediaPipe)* | 33 3D upper-body & arm landmarks | Shoulders, elbows, wrists & torso out-of-sight detection, skeletal overlay & polite student coaching/warning banners |
| `efficientdet_lite0.tflite` | Apache-2.0 *(MediaPipe)* | EfficientDet-Lite0 float16 | Secondary local browser & mobile companion object detector |

---

## v6.0 Core Capabilities & Competitor-Superseding Innovations

- **Arms & Upper-Body Visibility Tracking + Coaching Warnings (`visionEngine.js`):** Local MediaPipe `PoseLandmarker` (33 landmarks) + `BodyPartVisibilityTracker` continuously monitors head, shoulders, elbows, wrists, and hands (cross-corroborated with `HandLandmarker`) — immediately presenting specific student coaching/warning guidance when a limb drops out of sight (`>= 2.5s` coaching → `>= 6.0s` formal alert + annotated snapshot + incident video clip).
- **Real-Time Annotated Evidence Snapshots & HTTP 206 Video Replay (`videoRecorder.js`, `server/routes/media.js`):** Browser `MediaRecorder` runs either a privacy-first **30s pre-incident WebM ring buffer** (preserving EBML headers & sealing targeted incident clips on flagged behavior) or **full-session review recording**, streaming over **HTTP `206 Partial Content`** byte ranges into the Proctor Forensic Inspector's HTML5 `<video>` player alongside a live WebSocket **Real-Time Evidence Snapshot Feed** & lightbox.
- **Institutional MBA Gradebook & Grading Suite (`/gradebook`, `server/routes/gradebook.js`):** Multi-exam MBA roster matrix with Letter Grades, 4.0 GPA, Integrity Hold tracking, Exam Curving (`flat`, `sqrt`, `target_mean`, `reset`), **Per-Question Item Regrade / Drop** (`grant_all`, `drop_item`, `restore`), hash-chained **Audited Grade Overrides**, **Canvas / Blackboard / Moodle CSV Export**, and **Batch IMS LTI AGS 2.0** passback previews.
- **Hardened Native Secure Browser v6.0 (`desktop-agent/`) + Chrome MV3 Extension (`extension/`):** Downloadable `.zip` packages served from `/admin` & `/api/downloads/*`. Sentinel Secure Browser v6.0 embeds its own **Lightweight Local Neural + Deterministic Decision Engine** (`localDecisionEngine.js`, `0.02 ms` inference), **Local AI/LLM & RDP Port Scanner** (Ollama `:11434`, LM Studio `:1234`, vLLM `:8000`, VNC `:5900`, RDP `:3389`), active foreground focus-steal auditor, USB/HDMI capture-card hot-plug detector, Pre-Flight Kill-Gate, strict origin allowlist, `setContentProtection(true)`, and 53 OS process/overlay signatures (`Cluely`, `Interview Coder`, `OBS`, `TeamViewer`, `VMware`, `Cheat Engine`).
- **Multi-Format MBA Assessments, 5-Provider VLM/LLM & Behavioral Forensics:** Shuffled MCQs (with ExamSoft-loved **Answer Choice Strikethrough**), formula-capable **3-Year DCF Financial Modeling Spreadsheets**, paste-blocked **Case Essays** (keystroke authorship forensics + Faculty Rubric Grader), 24-cell **Eye-Focus Heatmap** + Cohort Z-Scores, **5-Provider Tier 3 VLM/LLM Adjudicator** (Local Expert, OpenAI, Anthropic, Gemini, Ollama), **SHA-256 + HMAC Hash-Chained Audit Ledger**, Server-Authoritative Clock, Single-Session Leases, Supervised ADA Breaks, QR Smartphone Peripheral Camera, WebRTC Live Video Pop-In, Dual-Layer Watermarks, SEB SHA-256 Attestation, LTI 1.3 RSA-2048 JWKS/OIDC/RS256, GitHub Actions CI, and Docker + Caddy Auto-HTTPS kit.

---

## Quick Start & Deployment

```bash
# Install dependencies (auto-stages ONNX & MediaPipe WASM on build/test)
npm install

# Build production React client & run all 77 automated tests (66 integration/stress + 11 real Chrome E2E)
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
- [`docs/USER_REVIEWS_AND_FEATURE_GAPS.md`](docs/USER_REVIEWS_AND_FEATURE_GAPS.md) — 2024–2026 real student/faculty/IT review synthesis (G2, Trustpilot, Reddit, EDUCAUSE), Top 15 competitor complaints & requested features, and pose/secure-browser/incident-clip academic research.
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — System specification, tensor contracts, SQLite schema, REST API, and WebSocket protocol.
