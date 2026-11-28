# VeritasProctor — System Architecture & API Contract
**Institution Target:** Southern College — School of Business (MBA Proctored Assessment Suite)  
**Version:** 1.0.0

---

## 1. Architectural Philosophy: Parity + Superseding Innovations

VeritasProctor is designed to reach **full functional parity** with ProctorU (Meazure Learning), Honorlock, Proctorio, Respondus LockDown Browser + Monitor, ExamSoft, ProctorExam, and Integrity Advocate — and **supersede** them on cost, privacy, accuracy, peripheral visibility, and due process:

1. **Edge-First ONNX & WASM Privacy Engine**: All continuous video/audio analysis runs locally in the student's browser via `onnxruntime-web` + `@mediapipe/tasks-vision` + Web Audio API. Zero raw video streams are uploaded unless an anomaly threshold is crossed or a proctor activates Live Pop-In.
2. **Dual-Use Mobile Peripheral Camera (`/companion`)**: Students pair their smartphone via a signed QR code / 6-digit code. Placing the phone at a 45°–90° side/rear view monitors their desk surface, hands, laptop screen, and room periphery — **simultaneously neutralizing the smartphone as a cheating device** (enforced via Screen Wake Lock, visibility tracking, and DeviceOrientation/Motion gyroscope tamper alerts!).
3. **3-Tier Multimodal Integrity Pipeline**:
   - **Tier 1 (Sub-50ms Edge Detectors)**:
     - Primary Webcam: MediaPipe `FaceLandmarker` (478 3D landmarks, head pose yaw/pitch/roll, eye gaze blendshapes, jaw/lip motion, baseline face-identity geometry hash), MediaPipe `HandLandmarker` (21 landmarks × 2 hands, hand-to-face/ear/off-desk zone tracking), plus pluggable **ONNX Runtime Web YOLOv8/COCO Object Detector** & MediaPipe `ObjectDetector` (phone, book, laptop, remote, headphones, extra person).
     - Mobile Peripheral Camera: Periodic edge object/motion scanning + live thumbnail stream to proctor + gyroscope tilt/pickup tamper guard.
     - Audio Engine: Web Audio API VAD + spectral voice/whisper classifier + **Audio-Lip-Sync Cross-Check** (detects speech heard when student's lips are stationary → external speaker, coach, or audio playback leak!).
     - Browser Integrity Guard: Fullscreen enforcement, Page Visibility/blur, clipboard/context/DevTools lock, multi-monitor check (`screen.isExtended`), virtual camera detection (OBS/ManyCam/DroidCam/Snap), WebGL VM renderer check, synthetic input (`isTrusted`) check, optional Screen Share (`getDisplayMedia`), and answer-timing anomaly heuristics.
   - **Tier 2 (Trained ONNX Temporal Decision Model — `client/public/models/integrity_decision.onnx`)**:
     - A real neural MLP exported to ONNX format (`opset 13`) consuming a 16-dimensional normalized temporal feature vector over a sliding 30-second window (with accommodation-aware multipliers for neurodivergent gaze, permitted financial calculator, etc.) and outputting calibrated probabilities across 5 risk classes:
       `[0: benign, 1: gaze_notes_risk, 2: secondary_device_risk, 3: external_assistance_audio, 4: browser_environment_violation]`.
     - Runs in-browser via `onnxruntime-web` (with identical deterministic JS math parity fallback if WASM fails to load) AND verifiable on Node via `onnxruntime-node`.
   - **Tier 3 (LLM / VLM Contextual Adjudicator & Proctor Copilot)**:
     - Server-side service (`server/services/llmAdjudicator.js`) that takes a session's chronological multimodal incident clusters + accommodation profile and produces:
       1. False-positive triage (separating benign thinking/glancing from corroborated multi-signal events),
       2. Plain-English executive summary for Southern College MBA faculty,
       3. Recommended human action (`Clear`, `Review Flagged Clips`, `Live Pop-In Check`, `Formal Academic Integrity Review`),
       4. Itemized evidence narrative.
     - Supports any OpenAI-compatible API (`LLM_API_URL`, `LLM_API_KEY`, `LLM_MODEL` env vars — OpenAI, OpenRouter, Ollama, vLLM) AND ships with a thorough deterministic multi-factor expert adjudicator fallback so it works 100% out-of-the-box with zero external API keys!
4. **Proactive Forensic Invisible Watermarking** (Supersedes Honorlock's reactive "Search & Destroy"):
   - Every exam question rendered to a student contains invisible zero-width Unicode steganographic tokens encoding `sessionId + studentId + questionId`, verifiable via `/api/forensics/decode` so leaked exam text immediately traces back to the exact session!
5. **Enterprise Interoperability**:
   - **Safe Exam Browser (SEB) `.seb` Configuration Export** (`/api/exams/:id/seb-config`) with Browser Exam Key verification support.
   - **LTI 1.3 Launch & Grade Passback Readiness** (`/api/lti/config`, `/api/lti/launch-preview`) for Canvas, Blackboard, Moodle, and Brightspace.
   - **Psychometric Item Analysis** (Difficulty index *p*, Discrimination index *r*, distractor distribution, median response time per MBA question — parity with ExamSoft!).

---

## 2. Directory Layout & Ownership Map

```text
veritas-proctor/
├── docs/
│   ├── ARCHITECTURE.md            # This contract (Orchestrator)
│   ├── COMPETITIVE_ANALYSIS.md    # Competitive research & TCO (Swarm Agent 1)
│   └── OPEN_SOURCE_AND_MODELS.md  # GitHub & HuggingFace survey (Swarm Agent 2)
├── ml/
│   └── train_decision_onnx.py     # Trains & exports integrity_decision.onnx (Edge AI Agent)
├── shared/
│   └── constants.js               # Shared event types, risk weights, accommodation presets, feature indices (Backend Agent)
├── server/
│   ├── index.js                   # Express HTTP + WS server + static client serving
│   ├── db.js                      # Node 22 node:sqlite schema, queries, seed data
│   ├── seed.js                    # Southern College MBA exams (MBA 640, MBA 615, MBA 670), sample students & completed demo sessions
│   ├── wsHub.js                   # WebSocket hub (student, companion, proctor rooms + live pop-in + frame relay)
│   ├── routes/
│   │   ├── auth.js                # Student/Proctor/Admin sign-in + demo accounts
│   │   ├── exams.js               # Exam CRUD, MBA questions, watermarked delivery, SEB .seb download, psychometrics
│   │   ├── sessions.js            # Session lifecycle, onboarding steps, pairing codes, telemetry events, snapshots, answers, submit
│   │   ├── proctor.js             # Live proctor fleet, incident dispositions, LLM adjudication, audit export, forensics decode
│   │   └── lti.js                 # LTI 1.3 discovery config & simulated LMS launch endpoint
│   └── services/
│       ├── llmAdjudicator.js      # Tier 3 LLM/VLM API + rich deterministic fallback adjudicator
│       ├── watermark.js           # Zero-width steganographic watermark encoder/decoder
│       └── sebConfig.js           # Safe Exam Browser XML/plist .seb configuration generator
├── client/
│   ├── vite.config.js             # Vite config proxying /api and /ws to localhost:3001
│   ├── index.html                 # Entry HTML with Google Fonts (Source Serif 4, Inter, JetBrains Mono)
│   ├── public/
│   │   └── models/
│   │       └── integrity_decision.onnx
│   └── src/
│       ├── main.jsx
│       ├── App.jsx                # Clean hash/path router: /, /exam/:sessionId, /companion, /companion/:code, /proctor, /admin
│       ├── styles/
│       │   ├── tokens.css         # Institutional academic color/type/spacing tokens
│       │   └── global.css         # Full responsive Vanilla CSS design system
│       ├── engines/
│       │   ├── onnxDecisionEngine.js   # Tier 2 ONNX Runtime Web inference (integrity_decision.onnx) + sliding-window feature extractor
│       │   ├── visionEngine.js         # MediaPipe FaceLandmarker + HandLandmarker + ObjectDetector + pluggable YOLOv8 ONNX runner
│       │   ├── audioEngine.js          # Web Audio VAD + spectral voice classifier + audio-lip-sync mismatch detector
│       │   ├── browserGuard.js         # Fullscreen, visibility, clipboard, DevTools, virtual cam, multi-monitor, VM, screen-share guard
│       │   ├── companionEngine.js      # Mobile phone Wake Lock, gyroscope/motion tamper guard, peripheral capture & analysis
│       │   └── apiClient.js            # Fetch wrapper + auto-reconnecting WebSocket client
│       ├── components/
│       │   ├── TopNav.jsx
│       │   ├── FinancialCalculator.jsx # Built-in permitted MBA calculator & scratchpad
│       │   ├── OnboardingWizard.jsx    # 6-step pre-exam verification + QR mobile pairing
│       │   ├── LiveTelemetryHud.jsx    # Calm student-facing sensor transparency bar + Red-Team Demo Trigger drawer
│       │   └── ProctorChatDrawer.jsx   # Real-time Live Pop-In Proctor chat & pause modal
│       └── pages/
│           ├── HomePortal.jsx          # Institutional portal: Student exam launch, Proctor login, Admin console, Companion entry
│           ├── ExamSessionPage.jsx     # Onboarding -> Locked-down MBA MCQ exam room -> Post-submit confirmation
│           ├── CompanionPage.jsx       # Mobile-first peripheral camera pairing & live room-monitor screen
│           ├── ProctorDashboard.jsx    # Live proctor grid, Live Pop-In chat/pause, Forensic Review Timeline, LLM Dossier, Psychometrics
│           └── AdminConsole.jsx        # Exam builder, proctoring strictness profiles, accommodations, LTI 1.3 & SEB config, watermark decoder
└── tests/
    └── integration.test.js        # End-to-end API, WebSocket, ONNX model, watermark & SEB verification suite
```

---

## 3. Shared Feature Vector & ONNX Decision Model Contract (`shared/constants.js`)

The Tier 2 ONNX model `integrity_decision.onnx` expects input tensor `"features"` of shape `[1, 16]` (`float32`, each feature scaled to `[0.0, 1.0]`):

| Index | Feature Name | Definition (30s Sliding Window) |
|---|---|---|
| 0 | `face_missing_ratio` | Fraction of frames with 0 faces detected |
| 1 | `multi_face_ratio` | Fraction of frames with >= 2 faces detected |
| 2 | `gaze_away_ratio` | Fraction of frames with sustained off-screen gaze (> 2.5s) |
| 3 | `head_pose_extreme_ratio` | Fraction of frames with |yaw| > 32° or pitch < -25° / > 28° |
| 4 | `identity_drift_score` | Cosine/L2 facial geometry drift from baseline ID selfie (0 = match, 1 = mismatch) |
| 5 | `phone_object_conf` | Max confidence of unauthorized cell phone / mobile device (primary OR peripheral cam) |
| 6 | `notes_book_conf` | Max confidence of unauthorized book / notebook / extra laptop / tablet |
| 7 | `hand_suspicious_ratio` | Fraction of frames with hands near ear (earpiece check) or holding hidden object / off-desk reach |
| 8 | `audio_speech_ratio` | Fraction of audio frames with active speech VAD |
| 9 | `audio_lipsync_mismatch` | Ratio of speech-active frames where student's jaw/lips are stationary (external voice / playback!) |
| 10 | `tab_blur_norm` | Normalized count of tab switches / window blurs in last 120s (`min(count / 3, 1)`) |
| 11 | `fullscreen_exit_norm` | Normalized count of fullscreen exits / screen-share stops (`min(count / 2, 1)`) |
| 12 | `clipboard_devtools_norm` | Normalized count of copy/paste/DevTools/synthetic-input attempts (`min(count / 3, 1)`) |
| 13 | `environment_spoof_flag` | `1.0` if virtual camera, multi-monitor, or VM renderer detected; `0.0` otherwise |
| 14 | `companion_tamper_score` | `0.0` if phone paired & stationary; `0.5` if phone tilted/moved; `1.0` if phone disconnected/backgrounded during exam |
| 15 | `answer_latency_anomaly` | Behavioral anomaly score (`0.0` normal, up to `1.0` for burst-answering complex MBA questions in < 4s) |

Output tensor `"probabilities"` of shape `[1, 5]` (`float32`, softmax probabilities summing to `1.0`):
- `0`: `benign`
- `1`: `gaze_notes_risk`
- `2`: `secondary_device_risk`
- `3`: `external_assistance_audio`
- `4`: `browser_environment_violation`

Composite **Integrity Trust Score (0–100)**:
`trustScore = Math.round(100 * probabilities[0] - severityPenalty)` clamped to `[0, 100]`.
Risk Tier: `>= 82` → `LOW`, `62–81` → `ELEVATED`, `40–61` → `HIGH`, `< 40` → `CRITICAL`.

---

## 4. Database Schema (SQLite via `node:sqlite`)

Tables in `server/data/veritas.db`:
1. `users` (`id`, `email`, `name`, `role` [`student`|`proctor`|`admin`], `student_id_code`, `program`, `accommodations_json`, `created_at`)
2. `exams` (`id`, `code`, `title`, `course`, `instructor`, `duration_minutes`, `strictness_profile` [`adaptive`|`standard_mba`|`high_stakes`], `require_companion`, `require_screen_share`, `allow_calculator`, `allow_scratchpad`, `seb_browser_key`, `questions_json`, `created_at`)
3. `sessions` (`id`, `exam_id`, `user_id`, `pairing_code`, `status` [`onboarding`|`in_progress`|`paused`|`submitted`|`terminated`], `onboarding_json`, `id_photo_data`, `room_scan_data`, `device_diagnostics_json`, `companion_connected`, `companion_status_json`, `trust_score`, `risk_level`, `risk_breakdown_json`, `answers_json`, `question_timings_json`, `score_percent`, `llm_adjudication_json`, `human_disposition` [`pending`|`cleared`|`flagged_review`|`confirmed_violation`|`appeal_requested`], `reviewer_notes`, `started_at`, `submitted_at`, `created_at`)
4. `events` (`id`, `session_id`, `timestamp`, `source` [`primary_cam`|`companion_cam`|`audio`|`browser`|`onnx_decision`|`proctor`], `event_type`, `severity` [`info`|`low`|`medium`|`high`|`critical`], `confidence`, `description`, `metadata_json`, `snapshot_data`, `disposition` [`unreviewed`|`dismissed_fp`|`confirmed`])
5. `chat_messages` (`id`, `session_id`, `sender_role` [`proctor`|`student`|`system`], `sender_name`, `message`, `created_at`)

---

## 5. REST API Contract (Port `3001`)

### Health & Auth
- `GET /api/health` → `{ status: "ok", version, onnxReady, llmMode, activeSessions }`
- `GET /api/auth/demo-users` → list of seeded Southern College MBA students, proctors, admins
- `POST /api/auth/login` → `{ email, name?, role?, studentIdCode? }` → `{ user, token }`

### Exams & Enterprise Interop
- `GET /api/exams` → list of exams (with question count, strictness, stats)
- `GET /api/exams/:id` → exam details (admin/proctor view includes correct answers; student view strips correct answers)
- `POST /api/exams` → create new exam
- `PUT /api/exams/:id` → update exam settings / strictness / questions
- `GET /api/exams/:id/seb-config` → downloads valid Safe Exam Browser `.seb` XML/plist configuration file
- `GET /api/exams/:id/psychometrics` → ExamSoft-parity item analytics (p-value difficulty, discrimination index, option distribution, median timing)

### Exam Sessions & Telemetry
- `POST /api/sessions` → `{ examId, userId, accommodations? }` → creates session with 6-char `pairingCode` + QR data URL (`qrDataUrl`)
- `GET /api/sessions` → list all sessions (filterable by `status`, `examId`)
- `GET /api/sessions/:id` → full session state + watermarked exam questions (if student) + recent events + chat messages
- `GET /api/sessions/by-code/:pairingCode` → look up session for Mobile Companion pairing
- `POST /api/sessions/:id/onboarding` → save onboarding step (`idPhotoData`, `roomScanData`, `deviceDiagnostics`, `honorPledge`, `accommodations`, `companionVerified`)
- `POST /api/sessions/:id/start` → transitions session to `in_progress`, stamps `started_at`
- `POST /api/sessions/:id/events` → ingest telemetry event (`source`, `eventType`, `severity`, `confidence`, `description`, `metadata`, `snapshotData`, `trustScore`, `riskLevel`, `riskBreakdown`)
- `POST /api/sessions/:id/answers` → save answer + question dwell timing (`questionId`, `selectedOption`, `dwellMs`)
- `POST /api/sessions/:id/submit` → grades MCQ exam, computes final trust score, triggers Tier 3 LLM adjudication, returns result summary

### Proctor Command Center & Forensics
- `POST /api/sessions/:id/proctor-action` → `{ action: "pause"|"resume"|"terminate"|"warn", message?, proctorName }`
- `POST /api/sessions/:id/adjudicate` → re-runs Tier 3 LLM/VLM adjudicator on full session timeline
- `PATCH /api/sessions/:id/disposition` → `{ humanDisposition, reviewerNotes }`
- `PATCH /api/events/:eventId/disposition` → `{ disposition: "dismissed_fp"|"confirmed"|"unreviewed" }`
- `GET /api/sessions/:id/report` → complete Accreditation Audit Dossier JSON
- `POST /api/forensics/decode` → `{ text }` → decodes invisible steganographic watermark to reveal `{ sessionId, studentCode, examCode, questionId }`

### LTI 1.3 Readiness
- `GET /api/lti/config` → IMS Global LTI 1.3 Tool Configuration JSON (Canvas / Moodle / Blackboard / Brightspace)
- `POST /api/lti/launch-preview` → validates simulated LTI 1.3 OIDC launch payload and creates/returns deep-linked exam session

---

## 6. WebSocket Protocol (`ws://host/ws`)

Query parameters on connect: `?role=student|companion|proctor&sessionId=<id>&code=<pairingCode>`

Message JSON schema `{ type, sessionId, payload, timestamp }`:
- `session_joined`: ack with current companion/proctor presence
- `companion_paired` / `companion_disconnected`: real-time sync between smartphone, student desktop, and proctor console
- `companion_telemetry`: `{ tiltDelta, lightLevel, motionScore, objects, status, thumbnailDataUrl }` from smartphone → desktop & proctor
- `primary_frame`: low-FPS (0.5 FPS or on-flag) compressed JPEG preview thumbnail + live ONNX telemetry from student → proctor
- `telemetry_alert`: real-time flagged incident broadcast to proctor dashboard
- `proctor_chat`: bidirectional Live Pop-In chat between proctor and student
- `proctor_control`: `{ action: "pause"|"resume"|"terminate"|"warn", message }` pushed immediately to student exam room!
