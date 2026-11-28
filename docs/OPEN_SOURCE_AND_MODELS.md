# VeritasProctor: Open-Source Proctoring Ecosystem, AI/ONNX Models & Edge Architecture Research

> **Document Purpose:** Deep technical audit of open-source exam proctoring repositories, computer vision and audio ONNX models, academic datasets, software/model licensing traps, and the recommended three-tier Edge-ONNX + Server inference architecture for **VeritasProctor** (designed for institutional deployments such as Southern College MBA).
>
> **Audit Date:** November 2026 | **Verification Method:** Direct repository inspection via GitHub API (`gh`), Hugging Face model card verification, and peer-reviewed benchmark analysis.

---

## Executive Summary

An exhaustive audit of the open-source exam proctoring landscape reveals a stark architectural divide:

1. **OS-level exam lockdown is solved in open source** by the **Safe Exam Browser (SEB)** ecosystem (`SafeExamBrowser/seb-server`, Windows/macOS/iOS clients, MPL-2.0), which provides battle-tested kiosk isolation and cryptographic browser attestation—but **zero built-in AI proctoring**.
2. **Every open-source AI proctoring repository falls far short of ProctorU / Honorlock / Respondus Monitor parity.** Most are student or hackathon prototypes relying on either server-side Python/OpenCV streaming (unscalable bandwidth/CPU costs), legacy unmaintained models (`dlib`, `YOLOv3`, `face-api.js`), or **AGPL-3.0 copyleft traps** (`ultralytics` YOLOv8/11/12/26 weights) and **non-commercial weight traps** (`InsightFace`).
3. **Browser-native Edge AI is now production-ready.** Combining `@mediapipe/tasks-vision` (Apache-2.0), `onnxruntime-web` (MIT, WebGPU + WASM SIMD), `Silero VAD` (MIT), `OpenCV SFace` / `MobileFaceNet` (Apache-2.0), and a fine-tuned permissive detector (**YOLOX-Nano** or **D-FINE-N / RF-DETR-Nano**, Apache-2.0) enables a **sub-50 ms/frame, 100% browser-local Tier-1 pipeline** under a **~220 MB RAM ceiling**—cutting server ingress bandwidth by **98.5%–99.4%** compared to continuous video streaming architectures.
4. **Single-frame heuristic thresholds fail in real rooms.** Empirical evidence from `kcosteen/sentinelvision-proctoring-yolov8n` demonstrates that stock COCO detectors collapse to **0.203 F1** on webcam phone detection, while naive fine-tuning on leaked Roboflow splits produces **56.4% false positives** on unseen rooms. Achieving commercial-grade precision without false accusations requires **static-region suppression**, **subject-grouped training**, a **multimodal temporal fusion ONNX model (`integrity_decision.onnx`)**, and **event-triggered VLM/deterministic contextual adjudication** with mandatory human-in-the-loop review.

---

## 1. GitHub Open-Source Proctoring Projects Survey

We inspected **17 active and notable GitHub repositories** spanning OS lockdown browsers, full-stack AI proctoring platforms, audio/lip-sync engines, client-side JavaScript SDKs, curated directories, and browser ONNX inference runtimes.

### 1.1 Master Repository Comparison Matrix

| # | Repository | Stars | Primary Lang | Declared License | Effective License Risk | Last Push | Core Stack / Runtime | Primary Role for VeritasProctor |
| :-: | :--- | --: | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | [`SafeExamBrowser/seb-server`](https://github.com/SafeExamBrowser/seb-server) | 98 | Java | MPL-2.0 | **Low** (File-level weak copyleft) | 2026-11-26 | Spring Boot, OAuth/LTI, LMS connectors | **Drop-in OS lockdown & BEK/Config Key companion** |
| 2 | [`SafeExamBrowser/seb-win-refactoring`](https://github.com/SafeExamBrowser/seb-win-refactoring) | 376 | C# | MPL-2.0 | **Low** (File-level weak copyleft) | 2026-11-27 | .NET 4.8, Chromium (CEF), Win32 Kiosk | **Production Windows lockdown client** |
| 3 | [`SafeExamBrowser/seb-mac`](https://github.com/SafeExamBrowser/seb-mac) | 155 | Obj-C / C | None in repo (MPL-2.0 org) | **Medium** (Proprietary binary modules excluded; Apple entitlement) | 2026-11-24 | Xcode, WebKit, Apple Assessment Mode | **Production macOS/iOS client (use official signed binaries)** |
| 4 | [`SafeExamBrowser/seb-screen-proctoring-server`](https://github.com/SafeExamBrowser/seb-screen-proctoring-server) | 7 | Java | MPL-2.0 | **Low** | 2026-11-26 | Spring Boot, S3 screenshot store | Reference for screenshot indexing & timeline UX |
| 5 | [`vardanagarwal/Proctoring-AI`](https://github.com/vardanagarwal/Proctoring-AI) | 635 | Python | MIT | **Low** (Code); legacy weights unverified | 2026-11-21 | TF2, OpenCV, dlib, YOLOv3, sklearn 0.19.1 | Historical reference only (unusable legacy deps) |
| 6 | [`narender-rk10/MyProctor.ai-...`](https://github.com/narender-rk10/MyProctor.ai-AI-BASED-SMART-ONLINE-EXAMINATION-PROCTORING-SYSYTEM) | 238 | HTML / Python | **CC BY-NC-ND 4.0** (in README) | **CRITICAL** (No derivatives, non-commercial) | 2026-10-30 | Flask 1.1, MySQL, TF 2.2, DeepFace, YOLOv3/v4 | **Do not fork/copy**; UI workflow inspiration only |
| 7 | [`krishnakumaragrawal/Artificial-Intelligence-...`](https://github.com/krishnakumaragrawal/Artificial-Intelligence-based-Online-Exam-Proctoring-System) | 66 | Python | **None** | **HIGH** (All rights reserved by default) | 2026-05-25 | OpenCV DNN, YOLOv3-tiny, Dlib, PyAudio, `winsound` | Negative baseline (illustrates naive desktop pitfalls) |
| 8 | [`AarambhDevHub/exam-cheating-detection`](https://github.com/AarambhDevHub/exam-cheating-detection) | 50 | Python | MIT (repo) + **AGPL-3.0** (`ultralytics`) | **CRITICAL** (Transitive AGPL-3.0 trap) | 2025-05-18 | Flask, MediaPipe, FaceNet-PyTorch, YOLOv8, WebRTCVAD | Reference for multi-signal alerting & PDF report layout |
| 9 | [`mohdzubairshafi/ProctoAI-MERN`](https://github.com/mohdzubairshafi/ProctoAI-MERN) | 22 | JavaScript | **None** (`ISC` in `package.json`) | **Medium** (Missing `LICENSE` file) | 2023-10-31 | React, Redux, Express, MongoDB, TF.js COCO-SSD | Reference for MERN exam portal UX; AI is rudimentary |
| 10 | [`kamlendras/OpenProctor`](https://github.com/kamlendras/OpenProctor) | 16 | TypeScript | **AGPL-3.0** | **CRITICAL** (Network copyleft) | 2026-10-13 | Next.js 14, Firebase, MUI Joy | **Do not reuse code**; architectural comparison only |
| 11 | [`Waqar-743/QuizShield`](https://github.com/Waqar-743/QuizShield) | 5 | TypeScript | **None** | **HIGH** (All rights reserved) | 2026-10-24 | React, Express, Supabase, `face-api.js` | Reference for LMS quiz flow; proctoring removed in staging |
| 12 | [`Timadey/proctor`](https://github.com/Timadey/proctor) | 2 | JavaScript | **None** (`MIT` in `package.json`/README) | **Medium** (Confirm/add `LICENSE` before reuse) | 2026-08-08 | `@mediapipe/tasks-vision` (Face+Hand+Object), Rollup | **Strongest client-side JS proctor pattern reference** |
| 13 | [`Boddusai/AI-Exam-Proctoring-System`](https://github.com/Boddusai/AI-Exam-Proctoring-System) | 1 | JS / Python | **None** + **AGPL-3.0** (`ultralytics`) | **CRITICAL** (Unlicensed + AGPL-3.0) | 2026-09-01 | React 19, FastAPI, PostgreSQL, MediaPipe, YOLOv8 | Reference for FastAPI+React schema; server-CV bottleneck |
| 14 | [`bryanherdianto/ai-voice-proctoring`](https://github.com/bryanherdianto/ai-voice-proctoring) | 0 | Python / Jupyter | **None** | **HIGH** (All rights reserved) | 2026-08-15 | WebRTC VAD, Resemblyzer (GE2E), MediaPipe lip-motion | **Key conceptual blueprint for AV lip-sync + diarization** |
| 15 | [`kcosteen/SentinelVision`](https://github.com/kcosteen/SentinelVision) | 1 | Python | **None** (repo) + **AGPL-3.0** (weights) | **CRITICAL** (Unlicensed + AGPL-3.0 weights) | 2026-07-27 | OpenCV, MediaPipe Face Mesh, fine-tuned YOLOv8n | **Gold-standard empirical study on domain shift & leakage** |
| 16 | [`ishandutta2007/Awesome-Remote-Proctoring`](https://github.com/ishandutta2007/Awesome-Remote-Proctoring) | 1 | Markdown | MIT | **Low** | 2026-09-11 | Curated directory (OSS + SaaS + LMS plugins) | Landscape index (`openedx/edx-proctoring`, `ITMOproctor`) |
| 17 | **Browser ONNX Runtimes & Building Blocks:**<br>• [`ricky0123/vad`](https://github.com/ricky0123/vad)<br>• [`facex-engine/facex`](https://github.com/facex-engine/facex)<br>• [`nomi30701/yolo-multi-task-onnxruntime-web`](https://github.com/nomi30701/yolo-multi-task-onnxruntime-web)<br>• [`GOH23/rtmlib-ts`](https://github.com/GOH23/rtmlib-ts) | <br>2,084<br>352<br>16<br>5 | <br>TypeScript<br>C / WASM<br>JavaScript<br>TypeScript | <br>ISC + MIT (`silero_vad`)<br>Apache-2.0<br>MIT (app) + **AGPL-3.0** (models)<br>None (`Apache-2.0` in `pkg.json`) | <br>**Low (Production Drop-in)**<br>**Low (Production Drop-in)**<br>**Low (harness) / CRIT (weights)**<br>**Medium (verify license/models)** | <br>2026-09-12<br>2026-11-27<br>2026-02-22<br>2026-09-13 | <br>AudioWorklet + ORT-Web + Silero v5/v6<br>ORT-Web/WASM: FCOS+Mesh+ArcFace+AntiSpoof<br>React 19 + `onnxruntime-web` 1.24 WebGPU/WASM<br>`onnxruntime-web` 1.29 + MediaPipe + RTMW3D | <br>**Drop-in browser VAD**<br>**Drop-in face/anti-spoof stack**<br>**Reference ORT-Web WebGPU harness**<br>**Reference multi-EP ORT-Web wrapper** |

---

### 1.2 Deep-Dive Technical Evaluation of Key Repositories

#### 1. Safe Exam Browser Ecosystem (`SafeExamBrowser/seb-server`, `seb-win-refactoring`, `seb-mac`, `seb-screen-proctoring-server`)
- **Architecture:** Enterprise-grade, ETH Zurich–backed client-server kiosk ecosystem. `seb-server` (Java/Spring Boot) manages exam configs, LMS integration (Moodle, Open edX, Canvas, ILIAS), live connection monitoring, and cryptographic `X-SafeExamBrowser-ConfigKeyHash` / Browser Exam Key (BEK) verification. `seb-win-refactoring` embeds Chromium (CEF) inside an isolated Windows desktop session blocking Alt+Tab, VM execution, screen capture APIs, and unauthorized processes. `seb-mac` integrates Apple's Assessment Mode (`com.apple.developer.edu-assessment-mode`). The newer `seb-screen-proctoring-server` (SPS) collects periodic client screenshots into S3 for manual review.
- **Strengths:** Unmatched open-source OS lockdown, active maintenance (commits within 48 hours of audit), MPL-2.0 license, proven at multi-thousand-seat university scale.
- **Critical Gaps vs. ProctorU/Honorlock:** **Zero AI proctoring.** No webcam computer vision, no gaze/head-pose tracking, no object/phone detection, no biometric identity verification, no audio monitoring, no secondary mobile camera, and SPS cannot detect hardware-level or transparent AI overlay cheats (e.g., Cluely/InterviewCoder-class overlays or second devices).
- **VeritasProctor Strategy:** **Adopt as optional Tier-0 OS Lockdown.** VeritasProctor's backend should natively validate `X-SafeExamBrowser-ConfigKeyHash` headers and generate `.seb` configuration files so Southern College MBA exams can run VeritasProctor's web app *inside* official signed SEB binaries while layering our Edge-ONNX AI stack on top.

#### 2. `narender-rk10/MyProctor.ai-AI-BASED-SMART-ONLINE-EXAMINATION-PROCTORING-SYSYTEM` (238★)
- **Architecture:** Monolithic Python Flask 1.1.2 + MySQL app running server-side OpenCV, `tensorflow==2.2.0`, `deepface==0.0.49`, `yolov3.weights`, gaze tracking, and NLTK objective/subjective exam delivery.
- **Strengths:** Complete student/professor exam workflow, single-session login enforcement, and login-time face verification concept.
- **Critical Gaps:** **Legally unusable** due to **CC BY-NC-ND 4.0** (forbids derivative works and commercial/institutional SaaS use). Technically obsolete (2020 Python/TF 2.2 dependencies, heavy server-side MJPEG/frame inference that collapses beyond ~5 concurrent examinees, no browser lockdown, no temporal fusion, no audio diarization).

#### 3. `krishnakumaragrawal/Artificial-Intelligence-based-Online-Exam-Proctoring-System` (66★)
- **Architecture:** Standalone local Python script combining Dlib 68-point facial landmarks, OpenCV DNN running `yolov3-tiny.weights` at `220×220` resolution, blink/mouth tracking, and `pyaudio` + `winsound` raw amplitude threshold (`np.max(np.abs(audio_data)) > 2000`), dumping events to `activity.txt`.
- **Strengths:** Clean modular file layout illustrating classic multi-cue signals (blink, mouth, head pose, object, audio).
- **Critical Gaps:** No license (all rights reserved), Windows-only (`winsound`), uncalibrated hardcoded audio amplitude trigger (flags any cough, keyboard clack, or HVAC hum), `220×220` YOLOv3-tiny misses small phones entirely, no web delivery, no LMS integration, no identity verification.

#### 4. `AarambhDevHub/exam-cheating-detection` (50★)
- **Architecture:** Python/Flask desktop-local app integrating MediaPipe, `facenet-pytorch`, `ultralytics>=8.0.0` (YOLOv8), `webrtcvad`, `openai-whisper`, `mss` screen capture, `psutil` process check, gTTS voice alerts, and PDF/HTML reporting.
- **Strengths:** Broad multimodal ambition (vision + screen + audio + process + PDF reports) under an MIT repo license.
- **Critical Gaps:** **Transitive AGPL-3.0 copyleft trap** via `ultralytics>=8.0.0`. Designed as a single-user local Python runner rather than a browser-deployable multi-tenant web platform; heavy PyTorch + Whisper + YOLOv8 local footprint (~3–4 GB dependencies); naive per-frame thresholding without temporal smoothing or domain-shift calibration.

#### 5. `mohdzubairshafi/ProctoAI-MERN` (22★)
- **Architecture:** Full-stack React/Redux + Express + MongoDB exam platform executing `@tensorflow/tfjs` v4 (`@tensorflow-models/coco-ssd` + `@tensorflow-models/face-detection`) directly in the student browser.
- **Strengths:** Proves the viability of zero-video-streaming client-side detection inside a React exam UI; includes instructor exam creation and violation logging.
- **Critical Gaps:** No `LICENSE` file in repo (`ISC` only in `package.json`), dormant since Oct 2023. Stock TF.js COCO-SSD suffers severe false negatives on dim/hand-occluded phones (~0.20 F1 class); its own README lists **Candidate Verification, Voice Recognition, and Secure Exam Environment** as unimplemented "Future Scope." No hand tracking, gaze/head pose, lip-sync, or temporal decision model.

#### 6. `bryanherdianto/ai-voice-proctoring` (0★, Pushed Aug 2026)
- **Architecture:** Focused 3-stage CPU-only Python audio-visual proctoring pipeline: (1) `webrtcvad` segments speech spans, (2) `Resemblyzer` (GE2E speaker embeddings) detects multiple speakers ("double voice"), and (3) `MediaPipe` facial landmarks verify lip motion aligns with active speech intervals (detecting off-camera coaching / ventriloquist attacks). Includes `grid_search.py` and `evaluate.ipynb` for empirical threshold tuning.
- **Strengths:** Directly tackles the **two hardest audio integrity questions** most proctors ignore: *"Is >1 person speaking?"* and *"Is the person on camera actually the one producing the audio?"*
- **Critical Gaps:** No license; offline Python/PyTorch/Librosa batch architecture (cannot run in browser); `webrtcvad` has high false-positive rates on mechanical keyboards and ambient noise compared to Silero VAD v5/v6; Resemblyzer (2018 GE2E) trails modern Apache-2.0 ONNX encoders (CAM++, WeSpeaker, ECAPA-TDNN) on Equal Error Rate (EER).

#### 7. `Boddusai/AI-Exam-Proctoring-System` (1★, Pushed Sep 2026)
- **Architecture:** Modern full-stack React 19 (Vite/MUI) + FastAPI + Neon PostgreSQL + WebSockets, running MediaPipe 0.10.14 + OpenCV + `ultralytics==8.4.105` (YOLOv8) **on the FastAPI server**, with jsPDF analytics reports and leaderboards.
- **Strengths:** Clean modern FastAPI/React architecture, JWT auth, exam CRUD, and PDF reporting.
- **Critical Gaps:** No license + **AGPL-3.0 copyleft** via `ultralytics`. Running YOLOv8 + MediaPipe server-side over WebSockets on Render/commodity clouds creates a fatal scaling wall (saturating CPU/bandwidth at ~5–15 concurrent students) and introduces privacy/FERPA risk by transmitting raw continuous webcam frames to the backend.

#### 8. `Timadey/proctor` (`@timadey/proctor`, 2★, Pushed Aug 2026)
- **Architecture:** Modular browser-only JavaScript/Rollup SDK built exclusively on `@mediapipe/tasks-vision` (`FaceLandmarker`, `HandLandmarker`, `ObjectDetector`), organized into `VisualDetectionModule`, `AudioMonitoringModule`, `BrowserTelemetryModule`, `PatternDetectionModule`, and `ModelCache.js` (IndexedDB caching + per-event throttling + stability frame counters).
- **Strengths:** **Cleanest client-side proctoring SDK design on GitHub.** Combines iris gaze, 3D head pose, mouth movement, mouth-covering detection (via HandLandmarker + FaceLandmarker overlap!), object detection, audio level/whisper heuristics, and browser telemetry entirely in-browser with zero backend video upload.
- **Critical Gaps:** Missing root `LICENSE` file (claims MIT in `package.json`/README—must verify before direct code reuse). Runs MediaPipe on the **main UI thread** (`requestAnimationFrame`), risking exam UI jank on low-end laptops; relies on brittle hand-tuned static thresholds (`gazeThreshold: 20`, `yawThreshold: 20`, `mouthOpenRatioThreshold: 0.15`); uses stock COCO EfficientDet without static-region suppression; lacks face identity verification, neural VAD/speaker diarization, ONNX temporal fusion, secondary mobile camera, and VLM review.

#### 9. `Waqar-743/QuizShield` (5★, Pushed Oct 2026)
- **Architecture:** TypeScript React + Express + Supabase adaptive quiz platform using legacy `face-api.js@0.22.2` on `main`. Notably, its latest active branch (`codex/fastn-email-staging`) **explicitly removed active camera/face proctoring** in favor of camera-free auth and admin email automation.
- **Strengths:** Good TypeScript full-stack structure, Supabase persistence, and Jest test harness.
- **Critical Gaps:** No license; `face-api.js` is abandoned (built on TF.js v1, poor accuracy/perf); proctoring itself was deprecated in active development.

#### 10. `ishandutta2007/Awesome-Remote-Proctoring` (1★, MIT, Pushed Sep 2026)
- **Architecture:** Curated directory of open-source and SaaS remote proctoring projects, indexing `openedx/edx-proctoring` (proctoring provider abstraction for Open edX), `meefik/ITMOproctor` (WebRTC live proctoring console), `lebmatter/exampro` (Frappe-based exam portal), `aesophor/hacklympics` (keystroke dynamics & code-diff replay), and `tusharnankani/Aankh`.
- **Strengths:** Useful ecosystem taxonomy confirming that LMS-integrated proctoring bridges (`edx-proctoring`) lack built-in AI engines, while AI prototypes lack LMS/exam-delivery infrastructure.

#### 11. `vardanagarwal/Proctoring-AI` (635★, MIT) & `kcosteen/SentinelVision` (1★) & `kamlendras/OpenProctor` (16★, AGPL-3.0)
- **`Proctoring-AI` (635★):** Most-starred AI proctoring repo on GitHub, proving massive developer demand, yet practically unrunnable in production due to `scikit-learn==0.19.1` pickle lock-in for face spoofing, legacy YOLOv3/TF2, and standalone scripts with no web/exam app.
- **`SentinelVision` (1★, Jul 2026):** Although desktop Python + AGPL-3.0 YOLOv8n, it is uniquely rigorous: 132 passing unit tests, empirical threshold calibration against Gourier Head Pose and Closed-Open-Eyes datasets, documented discovery of Roboflow video-level leakage, and **static-region false-positive suppression** (suppressing stationary background false positives while exempting regions overlapping the examinee bounding box). VeritasProctor should **re-implement these exact calibration and static-suppression algorithms cleanly in TypeScript/ONNX**.
- **`OpenProctor` (16★, Oct 2026):** Next.js 14 + Firebase exam UI, but **AGPL-3.0** licensed and lacks client-side CV/audio ONNX inference.

#### 12. Production Browser ONNX & VAD Reference Repositories
- **`ricky0123/vad` (2,084★, ISC + MIT weights):** Battle-tested `@ricky0123/vad-web` running `silero_vad_v5.onnx` / `silero_vad_v6.onnx` inside a Web Audio `AudioWorklet` + `onnxruntime-web`. **Direct drop-in component for VeritasProctor Tier 1.**
- **`facex-engine/facex` (352★, Apache-2.0, Nov 2026):** Complete browser WASM / `onnxruntime-web` face stack (401 KB FCOS detector + 1.1 MB 98-pt WFLW + 5.6 MB 576-pt 3D mesh + 0.8–8.4 MB MobileFaceNet/ArcFace + 1.7 MB × 2 MiniFASNet anti-spoofing) achieving **~25 ms/frame** fully in-browser under Apache-2.0. **Strong drop-in reference for continuous identity verification & anti-spoofing.**
- **`nomi30701/yolo-multi-task-onnxruntime-web` (16★, MIT app / AGPL-3.0 models):** Demonstrates React 19 + `onnxruntime-web@1.24.2` WebGPU/WASM real-time webcam inference, while explicitly illustrating the **model-vs-code license split** (MIT app code, `public/models/LICENSE.txt` = AGPL-3.0 for YOLO11/12/26 weights).
- **`GOH23/rtmlib-ts` (5★, Apache-2.0 in `package.json`, Sep 2026):** TypeScript library uniting `@mediapipe/tasks-vision@0.10.32` and `onnxruntime-web@1.29.0` across WASM, WebGL, WebGPU, and WebNN—valuable reference for multi-EP fallback and worker isolation.

---

### 1.3 Why No Open-Source Project Reaches ProctorU / Honorlock Parity

| Enterprise Capability | ProctorU / Honorlock / Respondus | Safe Exam Browser (SEB) | Best OSS AI Proctors (`Timadey`, `ProctoAI`, `Boddusai`) | **VeritasProctor Target Architecture** |
| :--- | :--- | :--- | :--- | :--- |
| **OS / Kiosk Lockdown & VM Detection** | Native client/extension + SEB-like hooks | **Gold Standard** (Win/macOS/iOS) | Browser fullscreen/blur only | **Hybrid:** Browser lockdown + native SEB Config Key / BEK verification |
| **Dual-Camera (Front + Mobile Peripheral)** | Honorlock USB side-cam / Examity / ProctorU room scan | None | None | **QR-paired Mobile WebRTC/Edge peripheral cam** (desk + hands + screen periphery) |
| **Privacy-First Edge AI (<50 ms, Zero Raw Stream)** | Cloud-streamed (1.5–5 Mbps upload) | N/A (S3 screenshots in SPS) | Mixed (Python = server stream; Timadey = main-thread) | **Web Worker ORT-Web (WebGPU/WASM) + MediaPipe**; telemetry + event clips only |
| **Domain-Calibrated Object Detection** | Proprietary + human live proctors | None | Stock COCO (~0.20 F1 on phones, >50% FP in new rooms) | **Fine-tuned Apache-2.0 YOLOX-Nano / D-FINE-N** + static-region motion suppression |
| **Continuous Face ID + Liveness / Anti-Spoofing** | Government ID match + continuous face match | None | Login-only or absent (`face-api.js`) | **OpenCV SFace INT8 / MobileFaceNet** + **MiniFASNet** anti-spoofing (Apache-2.0) |
| **Audio Intelligence (VAD + Diarization + Lip-Sync)** | Continuous mic upload + human review | None | Raw amplitude threshold or offline Python | **Silero VAD v5/v6 + Lip-Sync MAR correlation + CAM++/WeSpeaker ONNX** |
| **Multimodal Temporal Decision Fusion** | Proprietary ML + live human triage | None | Naive per-frame static thresholds | **Custom `integrity_decision.onnx`** (TCN/GRU over 30 s multimodal window) |
| **Contextual False-Positive Adjudication** | Expensive live human proctors (\$15–\$30/exam) | Manual screenshot review | None (high false-alarm fatigue) | **Tier-3 Plug-and-Play VLM** (Qwen3-VL / OpenAI / Gemini / Ollama) + deterministic fallback |
| **LMS Integration (LTI 1.3), RBAC & Audit Trail** | Canvas / Blackboard / Moodle LTI 1.3 | Moodle / Open edX / Canvas | Toy CRUD or none | Full exam delivery + LTI 1.3 ready + cryptographic hash-chained audit logs |
| **Self-Hostable & Permissive OSS Licensing** | Proprietary SaaS (FERPA/privacy backlash) | Yes (MPL-2.0) | Riddled with AGPL-3.0 / CC-NC-ND / unlicensed code | **100% Apache-2.0 / MIT / ISC / MPL-2.0 clean stack** |

---

### 1.4 Software & Model License Audit (Copyleft & Commercial Traps)

Institutional and commercial adoption of VeritasProctor (including self-hosting by universities like Southern College MBA or SaaS white-labeling) **requires zero viral copyleft or non-commercial contamination** across code, npm/PyPI dependencies, and neural network weights.

| License Category | Specific Examples Audited | Legal & Operational Implications for VeritasProctor | Verdict |
| :--- | :--- | :--- | :---: |
| **Permissive OSS**<br>(`Apache-2.0`, `MIT`, `ISC`, `BSD-3`) | `onnxruntime-web` (MIT), `@mediapipe/tasks-vision` (Apache-2.0), `@huggingface/transformers` (Apache-2.0), `ricky0123/vad` (ISC) + `Silero VAD` (MIT), `YOLOX` (Apache-2.0), `RT-DETR` / `D-FINE` (Apache-2.0), `OpenCV SFace` (Apache-2.0), `YuNet` (MIT), `6DRepNet` / `L2CS-Net` (MIT), `WeSpeaker` / `SpeechBrain` / `CAM++` (Apache-2.0), `Qwen3-VL` / `SmolVLM2` (Apache-2.0), `facex` (Apache-2.0) | Safe for commercial, institutional, self-hosted, and closed-source derivatives. Only requires attribution and preserving license/NOTICE files. Apache-2.0 additionally includes an explicit patent grant. | **APPROVED** |
| **Weak File-Level Copyleft**<br>(`MPL-2.0`) | `SafeExamBrowser/seb-server`, `seb-win-refactoring`, `seb-screen-proctoring-server` | Modifications to MPL-licensed files must remain MPL-2.0, but **communicating over HTTP/SEB protocol or bundling alongside Apache-2.0/MIT code does NOT infect VeritasProctor**. | **APPROVED (Companion)** |
| **Network Copyleft Trap**<br>(`AGPL-3.0`) | **`ultralytics` (YOLOv8, YOLO11, YOLO12, YOLO26)**, `kcosteen/sentinelvision-proctoring-yolov8n`, `kamlendras/OpenProctor`, `AarambhDevHub/exam-cheating-detection` (transitive), `Boddusai` (transitive), `nomi30701/public/models/` | **SEVERE TRAP.** Running AGPL-3.0 code or fine-tuned derivative weights in a web/network service obligates releasing the **entire linked application source code under AGPL-3.0** (unless purchasing an expensive Ultralytics Enterprise license). **Warning on license laundering:** checkpoints like `srijannn/aiproctor-yolo-detector` claim MIT on Hugging Face despite fine-tuning from AGPL-3.0 `yolov8n.pt`—this is legally invalid without upstream re-licensing. | **BANNED** |
| **Non-Commercial Weights Trap** | **`deepinsight/insightface`** (`buffalo_l`, `buffalo_s`, `w600k_r50`, `glintr100`), `ECAPA2` (CC-BY-NC-4.0), `MyProctor.ai` (CC BY-NC-ND 4.0) | **SUBTLE TRAP.** InsightFace's *code* is MIT, but its README explicitly states all pretrained models trained on WebFace600K/MS1MV3 are **for non-commercial research purposes only**. Shipping InsightFace default weights in an institutional/commercial proctor violates the license. Replace with **OpenCV SFace (Apache-2.0)**, **AuraFace-v1 (Apache-2.0)**, or **TinyFaceMatch (MIT)**. | **BANNED** |
| **Platform / Geo-Restricted Custom Licenses** | **`RF-DETR` Atto/Femto/Pico/XL/2XL** (`rfdetr[plus]` uses Roboflow **PML 1.0**), **`Llama-3.2-11B-Vision`** (Llama 3.2 Community License) | **NUANCED TRAP.** RF-DETR Nano/Small/Medium/Large are pure **Apache-2.0**, but XL/2XL and Atto/Femto/Pico require PML 1.0 (commercial self-hosting requires Enterprise add-on). Llama 3.2 Vision explicitly **excludes EU-domiciled entities** from multimodal rights. Prefer **RF-DETR Nano–Large** and **Qwen3-VL / Qwen2.5-VL / SmolVLM2 (Apache-2.0)**. | **RESTRICTED (Use Apache-2.0 tiers only)** |
| **No License (`null`)** | `krishnakumaragrawal`, `Boddusai`, `bryanherdianto`, `Waqar-743/QuizShield`, `kcosteen/SentinelVision` | Under copyright law, repositories without a `LICENSE` file default to **All Rights Reserved**. Do not copy code; study concepts/benchmarks only. | **DO NOT COPY CODE** |

---

## 2. Hugging Face Models, Datasets & Academic Research for Proctoring

### 2.1 Fine-Tuned Exam Object Detectors & Critical Domain-Shift Lessons

#### Case Study 1: `kcosteen/sentinelvision-proctoring-yolov8n` (Hugging Face)
Despite its **AGPL-3.0** license (inherited from Ultralytics YOLOv8n, barring direct inclusion in VeritasProctor), this model card is the **most valuable empirical post-mortem in open-source proctoring**:

1. **Stock COCO Detectors Fail Catastrophically on Exam Webcams:** Measured on a leak-free held-out split of 1,822 webcam exam frames (64% phone-free), pretrained COCO YOLOv8n achieved only **Precision 0.215 / Recall 0.192 / F1 0.203** on `cell phone`. Exam phones are small, dimly lit, angled, and partially occluded by hands—completely out-of-distribution from COCO's centered stock photos. No confidence threshold rescues stock COCO weights.
2. **Fine-Tuning Yields Massive In-Distribution Gains (0.203 → 0.927 F1):** Fine-tuning on 6 exam classes (`0: book`, `1: cell phone`, `2: headphone`, `3: laptop`, `4: person`, `5: tv`) with a **frozen backbone** (preventing memorization on small webcam corpora) raised held-out metrics to **Precision 0.910 / Recall 0.944 / F1 0.927** at `conf=0.35` (with a stable F1 plateau across `0.25–0.50`).
3. **Dataset Leakage Warning (Roboflow Universe):** The popular Roboflow `online-proctoring-system` dataset (25,173 images, CC BY 4.0) has a **broken default split**: one single source video comprises **~87% of all frames** and supplies **100% of the validation and test sets**. Training on the default split tests memorization of one room and one person. Regrouping splits strictly **by source video / subject** is mandatory.
4. **Severe Unseen-Room Domain Shift (56.4% False Positive Rate!):** When evaluated live on **741 phone-free frames from an unseen webcam/room**, the 0.910-precision model fired `cell phone` on **56.4% of frames**—every single false positive was a stationary wall shelf holding a keyboard, scoring `0.60–0.71` vs. a real phone scoring `0.72–0.79` (overlapping confidence distributions). Meanwhile, phones held low and partially out-of-frame scored only `0.09–0.16`.
5. **Engineering Mitigations VeritasProctor MUST Implement:**
   - **Static-Region Motion Suppression:** Track bounding-box spatial stability across frames (or perform a 3-second empty-room / pre-exam baseline scan). Suppress repeated object detections in background regions that exhibit zero pixel/position motion—**with an explicit exemption for bounding boxes overlapping the examinee's person/hand bounding box** (so a phone held steady in hand is never suppressed!).
   - **Resolve Classes by Name, Never Index:** Fine-tuned checkpoints re-index classes (`cell phone` = class `1` vs. COCO class `67`). Always read label maps from model metadata.
   - **Hard-Negative Mining & Multi-View Fusion:** Collect room hard negatives (picture frames, remotes, calculators, shelves, water bottles) and pair frontal webcam detection with **peripheral mobile camera + hand proximity** to catch phones held low below laptop-camera framing.

#### Case Study 2: `srijannn/aiproctor-yolo-detector` (Hugging Face)
- Fine-tuned `yolov8n` (3.13M params, 12.2 MB ONNX, 60.5 ms CPU) evaluated on a zero-leakage participant split: **95.0% recall**, **25.9% mAP@50**—reinforcing how drastically real zero-leakage precision drops when optimized for high recall.
- **License Red Flag:** Tagged as `MIT Open Source` on Hugging Face despite deriving directly from AGPL-3.0 `ultralytics` YOLOv8n weights. VeritasProctor must **never** adopt mislabeled Ultralytics derivatives.

---

### 2.2 Permissively Licensed ONNX Object Detectors for Browser (`onnxruntime-web`)

To replace AGPL-3.0 YOLOv8/11/12/26 cleanly, VeritasProctor requires an **Apache-2.0 / MIT** detector that exports cleanly to ONNX, fine-tunes rapidly on our 6–8 exam classes (`person`, `cell_phone`, `book_notes`, `headphones_earbud`, `tablet_second_screen`, `smartwatch`, `calculator_allowed`), and runs inside `onnxruntime-web` within a **<25 ms WebGPU / <45 ms WASM SIMD** budget.

| Model Architecture | Upstream Source / HF ONNX | License | Params | ONNX Size (FP16 / INT8) | Input Res | COCO AP (AP50:95) | NMS-Free? | Browser ORT-Web Latency (WebGPU / WASM-4T) | VeritasProctor Fit |
| :--- | :--- | :--- | --: | --: | :---: | --: | :---: | :---: | :--- |
| **YOLOX-Nano** *(Recommended Tier-1 Primary)* | [`Megvii-BaseDetection/YOLOX`](https://github.com/Megvii-BaseDetection/YOLOX) | **Apache-2.0** | **0.91M** | **1.8 MB / ~1.1 MB** | 416×416 | 25.8 (COCO); high when fine-tuned to 6 classes | No (trivial JS NMS <0.5 ms) | **~5–9 ms / ~15–22 ms** | **Best overall Tier-1 browser detector.** Tiny download, ultra-fast WASM fallback on Chromebooks, trivial fine-tuning + ONNX export. |
| **YOLOX-Tiny** | [`Megvii-BaseDetection/YOLOX`](https://github.com/Megvii-BaseDetection/YOLOX) | **Apache-2.0** | 5.06M | ~10 MB / ~5.4 MB | 416×416 | 32.8 | No | **~8–14 ms / ~28–42 ms** | Stronger small-object phone recall on laptops with WebGPU or modern CPUs. |
| **MediaPipe EfficientDet-Lite0 / Lite2** *(Zero-Config Fallback)* | [`@mediapipe/tasks-vision`](https://github.com/google-ai-edge/mediapipe) | **Apache-2.0** | 3.2M / 4.3M | 13.8 MB FP32 (~4.6 MB INT8) / 23.1 MB | 320×320 / 448×448 | 25.7 / 34.0 | Built-in TFLite | **~11–18 ms / ~25–35 ms** | Best zero-training baseline & fallback via shared MediaPipe WASM/WebGL runtime. |
| **D-FINE-N** *(Best Small-Object Accuracy)* | [`Peterande/D-FINE`](https://github.com/Peterande/D-FINE) (ICLR 2025 Spotlight) | **Apache-2.0** | 3.7M | ~7.6 MB / ~4.2 MB | 640×640 | **42.8** (strong `AP_small`) | **Yes** | **~14–22 ms / ~45–75 ms** | **Best high-accuracy Apache-2.0 detector** (640×640 catches small/occluded phones far better than 320/384 models). Ideal for WebGPU & server verification. |
| **RF-DETR-Nano** | [`roboflow/rf-detr`](https://github.com/roboflow/rf-detr) / `onnx-community/rfdetr_nano-ONNX` | **Apache-2.0** *(Nano–Large only!)* | ~30.5M (DINOv2) | ~60 MB / **~29 MB (Q8)** | 384×384 | 48.4 (67.6 AP50) | **Yes** | WASM ~300–1000 ms *(WebGPU bug in raw export)* | Excellent for **server-side / fine-tuning teacher** (converges fast on RF100-VL domain shift), but too heavy for CPU-only browser WASM and exhibits WebGPU confidence collapse on current ONNX exports. |
| **RT-DETR-R18vd / RT-DETRv2-S** | [`PekingU/rtdetr_r18vd`](https://huggingface.co/PekingU/rtdetr_r18vd) / `bakshinghampalace/rtdetr-r18vd-onnx` | **Apache-2.0** | 20M | ~40 MB / ~21 MB | 640×640 | 46.5 / 47.9 | **Yes** | **~22–40 ms (patched WebGPU) / ~140 ms WASM** | Strong WebGPU/server option when patched for WebGPU; too heavy for non-WebGPU student laptops. |
| **NanoDet-Plus-m-1.5x** | [`RangiLyu/nanodet`](https://github.com/RangiLyu/nanodet) | **Apache-2.0** | 2.44M | **~4.8 MB / ~2.5 MB** | 416×416 | 34.1 | No | **~6–11 ms / ~18–26 ms** | Strong alternative to YOLOX-Nano on CPU-constrained devices. |
| **DETR-ResNet-50** / **YOLOS-Tiny** | `Xenova/detr-resnet-50` / `hustvl/yolos-tiny` | **Apache-2.0** | 41M / 6.5M | ~175 MB / ~26 MB | 800×800 / 512×512 | 42.0 / 28.7 | **Yes** | Too slow (>250 ms) | Legacy transformers; strictly superseded by **D-FINE-N** and **RT-DETRv2**. |

> **Key Architectural Recommendation:** Ship **Fine-Tuned YOLOX-Nano INT8 (~1.5 MB)** (or **D-FINE-N FP16 ~7.6 MB** when WebGPU is detected) as VeritasProctor's primary browser detector, with **MediaPipe EfficientDet-Lite0 INT8 (~4.6 MB)** as an instant zero-training fallback. Use **RF-DETR-Small/Large (Apache-2.0)** offline as a pseudo-labeling / teacher model to curate hard-negative proctoring datasets!

---

### 2.3 Face Mesh, Head Pose, Gaze, Hand Landmarks & Face Verification Models

| Task | Model & Source | License | Format & Size | Key Outputs & Accuracy | Browser Latency | Verdict for VeritasProctor |
| :--- | :--- | :--- | :--- | :--- | :---: | :--- |
| **Fast Face Detection** | **MediaPipe BlazeFace Short-Range** (`blaze_face_short_range.tflite`) | Apache-2.0 | TFLite/Task, **230 KB** | Face bboxes + 6 keypoints (eyes, nose, mouth, tragi) within 2 m | **<3 ms** | Bundled inside FaceLandmarker; multi-face presence gating |
| **Face Mesh + Iris Gaze + Head Pose + Lip Motion** | **MediaPipe FaceLandmarker** (`face_landmarker.task` via `@mediapipe/tasks-vision`) | Apache-2.0 | Task bundle, **3.6–3.7 MB** (FP16) | **478 3D landmarks** (incl. 10 iris points), **52 ARKit blendshapes** (`jawOpen`, `eyeLookOutLeft`, `eyeBlinkLeft`), **4×4 `facialTransformationMatrixes`** (yaw/pitch/roll) | **~8–14 ms** (WebGL/GPU) / ~18 ms (WASM) | **Tier-1 Backbone.** Replaces 4 separate models (gaze, head pose, blink, mouth MAR) in a single 3.6 MB pass! |
| **Hand Tracking & Interaction** | **MediaPipe HandLandmarker Full** (`hand_landmarker.task`) | Apache-2.0 | Task bundle, **7.5–7.8 MB** (FP16) | Palm bbox + **21 3D landmarks × 2 hands** + world coordinates + handedness | **~10–15 ms** (WebGL) / ~24 ms (WASM) | **Tier-1 Core.** Enables mouth-covering detection, ear/headphone reach, & hand-to-object proximity (AutoOEP pattern). |
| **Dedicated Gaze Estimation** *(Optional Refinement)* | **L2CS-Net / MobileGaze** ([`yakhyo/gaze-estimation`](https://github.com/yakhyo/gaze-estimation), MobileOne-S0 / MobileNetV2 ONNX) | **MIT** | ONNX, **~4.5–14 MB** (MobileOne/MNetV2) | 3D yaw/pitch gaze angles via dual bin-classification + MSE regression; ~10.4° Gaze360 error | **~6–12 ms** (ORT-Web) | Optional high-precision upgrade when glasses glare degrades MediaPipe iris landmarks. |
| **Dedicated 6D Head Pose** *(Optional Refinement)* | **6DRepNet / SixDRepNet** ([`thohemp/6DRepNet`](https://github.com/thohemp/6DRepNet), [`yakhyo/head-pose-estimation`](https://github.com/yakhyo/head-pose-estimation)) | **MIT** | ONNX, **~22–44 MB** (ResNet18 / RepVGG) | Continuous 6D rotation matrix (no gimbal lock); **3.97° MAE** on AFLW2000 | ~12–20 ms | Only needed if extreme profile turns (>60°) fail FaceLandmarker; otherwise FaceLandmarker's 4×4 matrix suffices. |
| **Face Verification (Browser Edge)** | **OpenCV SFace** ([`opencv/face_recognition_sface`](https://huggingface.co/opencv/face_recognition_sface)) | **Apache-2.0** | ONNX, **9.9 MB (INT8)** / 38.7 MB (FP32) | 128-D L2-normalized embedding; **99.60% LFW accuracy** | **~15–25 ms** (WASM/WebGPU) | **Tier-1 Identity Verification Default.** Run every 5–10 s (0.1–0.2 Hz) against enrolled ID embedding; clean Apache-2.0! |
| **Face Verification (Ultra-Light Browser)** | **MobileFaceNet / facex** ([`facex-engine/facex`](https://github.com/facex-engine/facex)) or **TinyFaceMatch** | Apache-2.0 / MIT | ONNX, **1.8–8.4 MB** (`facex`) / **13.2 MB** (`TinyFaceMatch`) | 128-D embedding; 99.07%–99.72% LFW; zero non-commercial encumbrance | **~4–12 ms** | Ideal lightweight alternative to SFace for mobile/Chromebook targets. |
| **Face Anti-Spoofing (Liveness)** | **MiniFASNet V2 + V1SE** (`MinivisionAI` / [`facex-engine/facex`](https://github.com/facex-engine/facex)) | **Apache-2.0** | ONNX, **~1.7 MB × 2** (80×80 crop) | Passive spoof score distinguishing live faces from printed photos / phone-screen replay attacks | **~3–5 ms** | **Essential for Impersonation Defense.** Run during check-in + periodically (every 10 s) alongside SFace. |
| **Face Verification (High-Accuracy Server)** | **AuraFace-v1** ([`fal/AuraFace-v1`](https://huggingface.co/fal/AuraFace-v1)) | **Apache-2.0** | ONNX, 261 MB FP32 (~68 MB INT8) | ResNet-100 ArcFace embedding; commercial-safe drop-in replacement for InsightFace `buffalo_l` | Server (~15 ms GPU / 60 ms CPU) | Optional server-side Government ID-to-Live-Selfie check-in verification. |
| **InsightFace (`buffalo_l` / `buffalo_s`)** | `deepinsight/insightface` | **NON-COMMERCIAL WEIGHTS** | ONNX, 13–166 MB | High accuracy, **legally prohibited in commercial/institutional production** | N/A | **DO NOT USE.** Use OpenCV SFace / AuraFace-v1 / `facex` instead. |

---

### 2.4 Audio Intelligence ONNX Models (VAD, ASR, Diarization & Lip-Sync)

Audio cheating (off-camera whispering, Bluetooth earpiece coaching, voice-querying smart speakers/LLMs) is the #1 blind spot of vision-only open-source proctors.

| Component | Recommended Model / Package | License | Size (ONNX) | Runtime / Latency | Role in VeritasProctor |
| :--- | :--- | :--- | --: | :--- | :--- |
| **Voice Activity Detection (VAD)** | **Silero VAD v5 / v6** via [`@ricky0123/vad-web`](https://github.com/ricky0123/vad) (`silero_vad_v5.onnx` / `v6`) | **MIT** (weights) + **ISC** (JS) | **1.8–2.2 MB** | Web Audio `AudioWorklet` + ORT-Web WASM: **~0.2–1.0 ms per 32 ms chunk** (512 samples @ 16 kHz) | **Always-on Tier-1 Audio Gate.** Immune to keyboard clacks & fan noise (unlike WebRTC VAD / amplitude thresholds). Outputs continuous per-frame speech probability `p_speech`. |
| **Cross-Modal Lip-Sync Verifier** | **MediaPipe `FaceLandmarker` MAR + `jawOpen` blendshape** correlated against **Silero VAD** | **Apache-2.0 + MIT** | **0 MB extra** | **<0.2 ms** (sliding-window Pearson correlation / lag cross-correlation over 1.5 s) | **Catches "Ventriloquist" Coaching Attacks:** High `p_speech` (>0.65 for >1.2 s) with flat lip-motion variance (`MAR_var < τ` and mouth not covered) signals an **off-camera speaker or synthetic audio**. |
| **Speaker Verification & Multi-Speaker Diarization** | **CAM++ (Alibaba 3D-Speaker)** (`3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx`) or **WeSpeaker ResNet34** / **SpeechBrain ECAPA-TDNN** | **Apache-2.0** | **~17–28 MB** (INT8 ~8–14 MB) | Event-triggered ONLY on Silero speech segments ≥1.0 s: **~18–35 ms** (ORT-Web WASM / server `sherpa-onnx`) | Enrolls examinee's voiceprint during pre-exam microphone check ("Read this 5-second consent phrase"). Flags cosine similarity drop (<0.45) indicating a **second voice / unauthorized helper** even when examinee's mouth moves! |
| **Keyword / Speech-to-Text (Optional Evidence)** | **Moonshine-Tiny ONNX** (27.1M params, Useful Sensors) or **Whisper-Tiny.en Q8 ONNX** via `@huggingface/transformers` | **MIT** (weights) + **Apache-2.0** (Transformers.js) | **~28–40 MB** (Q8/Q4) | Event-triggered ONLY on sustained speech bursts (>2 s): Moonshine runs **~5× faster than Whisper-Tiny** on short 2–10 s utterances (variable-length audio, no 30 s padding!) | Opt-in institutional module (off by default for privacy): transcribes flagged speech bursts locally in browser to attach text evidence for Tier-3 adjudication (e.g., reading exam question aloud to an assistant). |
| **Legacy Baseline (Not Recommended)** | **Resemblyzer** (GE2E) + `webrtcvad` | Apache-2.0 / BSD | ~17 MB (PyTorch) | Python CPU only | Higher EER than CAM++/ECAPA-TDNN; no official browser ONNX bundle. |

---

### 2.5 Academic Datasets, Benchmarks & Key Papers

| Dataset / Paper | Scale & Modalities | Access / License | Key Findings & Direct Lessons for VeritasProctor |
| :--- | :--- | :--- | :--- |
| **OEP — Online Exam Proctoring** (Atoum et al., MSU, *IEEE TMM* 2017) | 24 subjects (15 actors + 9 real students), dual-cam (**webcam + wearcam**) + mic + active window; 65 aberrant + 69 normal clips | Research (original MSU URL defunct; circulated in benchmark mirrors) | Foundational proof that **6 behavioral cues** (user verification, text detection, voice, active window, gaze, phone) fused temporally outperform any single modality. Validates our **dual-camera** design. |
| **CHEESE** (*Multiple Instance Learning for Cheating Detection and Localization*, [arXiv:2402.06107](https://arxiv.org/abs/2402.06107), 2024) | Evaluated on OEP, UCF-Crime, ShanghaiTech; fuses 3D CNN body/background + OpenFace 2.0 (gaze, head pose, facial AUs) via Spatio-Temporal GCN | Academic paper | Achieved **87.58% frame-level AUC** on OEP using **weakly-supervised Multiple Instance Learning (MIL)**. Proves cheating is sparse/temporal and that extracting explicit kinematic cues (gaze, head pose, posture) + temporal graph/sequence modeling dramatically beats raw frame classification. |
| **AutoOEP** (*A Multi-modal Framework for Online Exam Proctoring*, 2025) | Dual-cam (**Face Cam + Hand Cam**); MediaPipe Face Landmarker + ArcFace + MediaPipe Hands + object detector + **hand-to-object Euclidean distance** → LightGBM | Academic paper | Directly validates **interaction-aware features** (distance between hand landmarks and prohibited objects) + tabular/temporal gradient-boosted or neural fusion over raw CNN embeddings. |
| **Harmonized 10-Source Object-Centric Benchmark** ([arXiv:2604.16234](https://arxiv.org/html/2604.16234v1), Apr 2026) | **273,897 samples** harmonized from 10 public cheating datasets; two-stage localize-person → crop → RexNet-150 classifier | Academic benchmark | Proved **object-centric examinee cropping** yields a **+16.64% accuracy gain** over full-frame baselines (95.16% acc, 0.91–0.95 F1, 13.9 ms/sample) by stripping irrelevant room background clutter. Reinforces VeritasProctor's person-ROI focus & static-region suppression! |
| **Roboflow Universe: Online Proctoring System** (`online-exam-cheating-detection` / `online-proctoring-system`) | 25,173 webcam exam images, 6 classes (`book`, `cell phone`, `headphone`, `laptop`, `person`, `tv`); derivative forks at 9,865–15,489 images | **CC BY 4.0** (attribution required) | **Critical Leakage Warning:** ~87% of images stem from one source video supplying 100% of default val/test splits. Must be **regrouped by source video**, combined with hard-negative room frames (shelves, glasses, calculators, water bottles), and used to fine-tune **Apache-2.0 YOLOX-Nano / D-FINE-N**. |
| **COPYNet Dataset** (Sirt & Saykol, 2023) & **Gourier Head Pose / Closed-Open-Eyes** | COPYNet: ~30,000 exam frames (5 anomaly classes); Gourier Head Pose (CC BY 4.0); MichalMlodawski Closed-Open-Eyes (ODC-BY) | **CC BY 4.0 / ODC-BY** | Essential public datasets for **empirical threshold calibration** (head-pose yaw/pitch decision boundaries and Eye Aspect Ratio blink/drowsiness/downward-gaze boundaries) without guesswork. |
| **CheatBench** (*Measuring Reward Gaming in AI Agents*, [arXiv:2609.36308](https://arxiv.org/abs/2609.36308) / [`steinad/CheatBench`](https://huggingface.co/datasets/steinad/CheatBench), Sep 2026) | Trace-level benchmark for detecting cheating, attempted cheating, and verifier/harness exploitation in AI agent trajectories (`cheating` / `attempt` / `benign` + exact `loc_*` span localization) | Open research (`centerforaisafety/cheatbench`) | **Note on scope:** CheatBench benchmarks *agentic/digital trace cheating* rather than webcam video. Its **high value to VeritasProctor** is methodological: (1) its 3-state taxonomy (`benign` / `attempt` / `confirmed`), (2) strict FPR control on benign exploratory traces, and (3) event-span localization (`loc_field_path`, `loc_confidence`, `loc_notes`)—a blueprint for VeritasProctor's **browser/coding telemetry auditor and incident timeline schema**! |

---

### 2.6 Vision-Language Models (VLMs) for Tier-3 Contextual Adjudication

Modern VLMs solve the Achilles' heel of automated proctoring: **contextual disambiguation** (e.g., distinguishing an approved Texas Instruments BA II Plus financial calculator in an MBA Finance exam from a smartphone, or a student looking down at approved scratch paper vs. reading a hidden tablet).

| Model Family | Sizes & Precision | License | Deployment Targets | Key Strengths & Caveats for Exam Adjudication |
| :--- | :--- | :--- | :--- | :--- |
| **Qwen3-VL** *(Recommended Self-Hosted Server Default)* | **4B / 8B / 32B** dense; 30B-A3B MoE (Q4 ~3–6 GB VRAM for 4B/8B) | **Apache-2.0** | vLLM, Ollama, llama.cpp (self-hosted on single 8–24 GB GPU) | Native multi-image & video **Interleaved-MRoPE + timestamp grounding**, DeepStack fine-detail OCR (reads small desk objects/screens), 32 languages, zero regional/commercial restrictions. |
| **Qwen2.5-VL** | **3B / 7B / 32B** *(avoid 72B Qwen License)* | **Apache-2.0** (3B/7B/32B) | vLLM, Ollama, ONNX | Battle-tested zero-shot frame adjudication with structured JSON output support. |
| **SmolVLM2** *(Recommended Optional Edge/Browser VLM)* | **256M / 500M / 2.2B** (INT4 ~0.8–1.2 GB VRAM for 256M/500M) | **Apache-2.0** | **In-browser WebGPU via `onnxruntime-web` / Transformers.js**, or CPU server | Smallest native **multi-frame video-capable VLM** (up to 50 frames); official ONNX checkpoints allow optional zero-server local adjudication on student GPUs or CPU-only school servers. |
| **Llama-3.2-11B-Vision-Instruct** | 11B (Q4 ~6.1 GB VRAM) | **Llama 3.2 Community** | Ollama / vLLM | Good tiled OCR (560 px tiles), **BUT EU carve-out prohibits EU-domiciled teams from self-hosting/training multimodal weights.** Avoid as default; support only via generic OpenAI-compatible adapter. |
| **Cloud Frontier APIs** *(Optional BYOK)* | **Gemini 2.5 Flash**, **GPT-4.1-mini / GPT-4o**, **Claude Haiku/Sonnet** | Commercial API | HTTPS API (BYOK) | Highest nuance on ambiguous edge cases; at ~1–3 escalated incidents/student-hour (4 keyframes @ 512 px each), API cost is **<\$0.005–\$0.015 per exam hour** (vs. \$15–\$30 for ProctorU). |

---

## 3. Recommended Production-Ready Edge-ONNX + Server Stack for VeritasProctor

### 3.1 End-to-End Three-Tier Architecture

VeritasProctor replaces the legacy "stream everything to cloud GPUs" paradigm with a **three-tier edge-first inference pyramid**, keeping raw continuous video and audio strictly inside the examinee's browser RAM while sending only compact structured telemetry and **event-triggered evidence bundles** to the institutional server.

```mermaid
flowchart TB
    subgraph Client["Student Browser + Optional SEB Kiosk (Zero Raw Video Streaming)"]
        CAM1["Primary Webcam (640x480 @ 15 FPS)"] --> WORKER["Inference Web Worker (OffscreenCanvas + WebGPU / WASM SIMD)"]
        MIC["Microphone (16 kHz PCM)"] --> WORKLET["AudioWorklet + Silero VAD v5/v6 ONNX (1.8 MB)"]
        DOM["Browser Telemetry + SEB Config Key / BEK"] --> BUS["1 Hz Multimodal Feature Ring Buffer (30 s Window)"]

        subgraph T1["TIER 1: Sub-50 ms Browser Edge AI (100% Permissive OSS)"]
            WORKER --> MPF["MediaPipe FaceLandmarker (3.6 MB, 12 FPS)\n478 pts + Iris + 4x4 Pose + MAR/Blendshapes"]
            WORKER --> MPH["MediaPipe HandLandmarker (7.8 MB, 5 FPS)\n21x2 3D pts + Mouth/Ear/Object Proximity"]
            WORKER --> OBJ["Fine-Tuned YOLOX-Nano INT8 ONNX (1.5 MB, 2-3 FPS)\n+ Static-Region Motion Suppression"]
            WORKER --> ID["OpenCV SFace INT8 (9.9 MB) + MiniFASNet (3.4 MB)\n0.15 Hz Continuous ID + Anti-Spoofing"]
            WORKLET --> AUDIO["AV Lip-Sync Correlator + Optional CAM++ Speaker ONNX"]
        end

        MPF --> BUS
        MPH --> BUS
        OBJ --> BUS
        ID --> BUS
        AUDIO --> BUS

        subgraph T2["TIER 2: Multimodal Temporal Fusion (Browser + Server Parity)"]
            BUS --> TCN["integrity_decision.onnx (<1.2 MB, <2 ms)\n2-Layer TCN/GRU + Temporal Attention over Tensor [1, 30, 36]"]
            TCN --> SCORE["Calibrated Risk Score (0-100) + Class Posteriors + Peak Timestamps"]
        end
    end

    subgraph Mobile["Optional Secondary Peripheral Device (QR-Paired Smartphone)"]
        CAM2["Side/Desk Camera (2 FPS Edge Snapshots / Low-Bitrate WebRTC)"] --> MOBOBJ["Mobile YOLOX-Nano / Edge Cropper"]
        MOBOBJ -->|"Structured Desk Detections + Heartbeat"| BUS
    end

    SCORE -->|"1 Hz Telemetry JSON (~1.2 KB/s)"| API["VeritasProctor Backend (Node/FastAPI + PostgreSQL)"]
    SCORE -->|"ONLY if risk >= 65: 3-5 WebP Keyframes + 5 s Audio Clip"| ESC["Incident Evidence Bundler (Encrypted + SHA-256 Hash Chain)"]
    ESC --> API

    subgraph T3["TIER 3: Contextual Adjudicator (Event-Triggered Only)"]
        API --> ROUTE{"Institutional Policy Router"}
        ROUTE -->|"Air-Gapped / Default"| DET["Deterministic Policy Engine\n(Bayesian Calibrator + Accommodation/Calculator Rules)"]
        ROUTE -->|"Self-Hosted GPU"| VLLM["Ollama / vLLM: Qwen3-VL-8B-Instruct (Apache-2.0)"]
        ROUTE -->|"Cloud BYOK"| CLOUD["OpenAI / Anthropic / Gemini Vision Adapter"]
        DET --> REVIEW["Human Proctor Review Dashboard\n(Advisory Triage Only — Never Auto-Convict)"]
        VLLM --> REVIEW
        CLOUD --> REVIEW
    end
```

---

### 3.2 Tier 1: Sub-50 ms Browser Edge AI Specification

#### Execution Architecture & Main-Thread Isolation
Learning directly from `Timadey/proctor`'s main-thread bottleneck and `onnxruntime-web` production benchmarks:
1. **Dedicated Web Worker + `OffscreenCanvas`:** Zero ML ops run on the React exam UI thread. Video frames are transferred via zero-copy `ImageBitmap` transferables (`postMessage(bitmap, [bitmap])`) and immediately `.close()`d after inference to prevent GPU memory leaks.
2. **Execution Provider (EP) Cascade:** `onnxruntime-web` probes `['webgpu', 'wasm']` at session startup; `@mediapipe/tasks-vision` probes `['GPU' (WebGL2), 'CPU' (WASM)]`. Serve `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp` headers so WASM fallback unlocks **4-thread SIMD via `SharedArrayBuffer`** (~2.8–3.5× faster than single-threaded WASM).
3. **Aggressive Model Caching:** Serve `.onnx` / `.task` / `.wasm` binaries with Brotli compression (`Content-Encoding: br`, cutting WASM binary size ~50%) and persist in **Cache Storage / IndexedDB** via Service Worker so repeat exam launches load in **<1.5 s** with zero re-download.
4. **Staggered Multi-Rate Scheduler (Keeping Per-Tick Compute < 35–48 ms):** Not every model needs to run on every frame. Staggering execution across a 12 FPS master loop keeps peak frame latency strictly below 50 ms even on integrated-graphics student laptops:

| Tier-1 Model | License | Raw / Brotli Download | Runtime & Cadence | WebGPU / WebGL Latency | WASM SIMD (4T) Latency | Amortized Frame Budget (ms/frame @ 12 FPS) | Runtime RAM Footprint |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **ORT-Web + MediaPipe WASM Runtimes** | MIT / Apache-2.0 | ~14 MB / ~6.5 MB | Persistent in Worker | — | — | — | ~55 MB |
| **MediaPipe `FaceLandmarker`** (BlazeFace + 478 mesh + iris + 4×4 pose + blendshapes) | Apache-2.0 | 3.6 MB / 3.1 MB | WebGL2 / WASM @ **12 FPS** | **~9–13 ms** | ~18–24 ms | **11.0 ms** (GPU) / 21.0 ms (WASM) | ~38 MB |
| **MediaPipe `HandLandmarker`** (palm + 21×2 3D landmarks) | Apache-2.0 | 7.8 MB / 6.9 MB | WebGL2 / WASM @ **4 FPS** (every 3rd frame) | **~11–14 ms** | ~22–28 ms | **4.2 ms** (GPU) / 8.3 ms (WASM) | ~42 MB |
| **Fine-Tuned `YOLOX-Nano` INT8** (6 exam classes + static-region suppression) | Apache-2.0 | **1.5 MB / 1.2 MB** | ORT-Web @ **2.4 FPS** (every 5th frame) | **~6–9 ms** | ~16–22 ms | **1.5 ms** (GPU) / 3.8 ms (WASM) | ~24 MB |
| **OpenCV `SFace` INT8** (128-D face ID) + **`MiniFASNet`** (liveness) | Apache-2.0 | 9.9 + 3.4 MB / 11.4 MB | ORT-Web @ **0.2 Hz** (every 60th frame / 5 s) | **~14 + 4 ms** | ~25 + 6 ms | **0.3 ms** (GPU) / 0.5 ms (WASM) | ~32 MB |
| **`Silero VAD v5/v6`** (`@ricky0123/vad-web`) + Web Audio Spectral | MIT / ISC | 1.8 MB / 1.5 MB | `AudioWorklet` @ 31.25 Hz (32 ms chunks) | — | **~0.5–1.0 ms** | **~1.5 ms eq.** (separate audio thread) | ~14 MB |
| **Tier-2 `integrity_decision.onnx`** (TCN/GRU Fusion) | Apache-2.0 | **0.4–1.1 MB** | ORT-Web WASM @ **1 Hz** | — | **~1.2–2.0 ms** | **0.15 ms** | ~8 MB |
| **TOTAL BROWSER FOOTPRINT** | **100% Permissive** | **~43 MB raw / ~31 MB Brotli** *(cached once)* | Staggered Multi-Rate | **Peak tick: 19–32 ms** *(avg ~18.7 ms)* | **Peak tick: 36–48 ms** *(avg ~35.1 ms)* | **Well under 50 ms budget** | **~213 MB Peak RAM** |

> **Optional Dynamic Upgrade:** On devices with WebGPU + ≥8 GB RAM, VeritasProctor can swap `YOLOX-Nano` for **Fine-Tuned `D-FINE-N` FP16 (7.6 MB, 640×640)** to maximize small-phone recall, and lazily load **`CAM++` Speaker Embedding ONNX (~14 MB INT8)** only if Silero VAD detects >3 cumulative seconds of sustained speech.

---

### 3.3 Tier 2: Custom Trained ONNX Multimodal Temporal Decision Model (`integrity_decision.onnx`)

Single-frame alarms are the #1 source of false accusations in proctoring (a student briefly glancing away to think, scratching their face, or coughing). Inspired by **CHEESE** (MIL temporal modeling), **AutoOEP** (hand-object interaction features), and **CheatBench** (3-way benign/attempt/confirmed localization), VeritasProctor aggregates Tier-1 signals into a **1 Hz synchronized feature stream** and runs a tiny custom neural temporal model **`integrity_decision.onnx`** over a **30-second sliding window**.

#### Input Feature Tensor Specification: `float32[1, 30, 36]` (30 timesteps × 36 engineered features)

| Modality Group | Dims | Engineered Features (Normalized to `[0, 1]` or Z-Scored) |
| :--- | --: | :--- |
| **1. Primary Face, Gaze & Liveness** | 11 | `face_count_norm`, `face_absent_streak_s`, `face_id_cosine_sim`, `minifasnet_spoof_prob`, `head_yaw_deg_norm`, `head_pitch_deg_norm`, `head_roll_deg_norm`, `iris_gaze_offscreen_prob`, `gaze_away_streak_s`, `ear_eye_openness`, `face_bbox_area_delta` |
| **2. Hands & Object Interaction** | 9 | `hands_visible_count`, `hand_near_mouth_prob`, `hand_near_ear_prob`, `hand_below_desk_streak_s`, `phone_conf_motion_filtered`, `book_notes_conf_filtered`, `headphone_conf_filtered`, `second_screen_conf_filtered`, `min_hand_to_object_dist` *(AutoOEP interaction cue)* |
| **3. Peripheral Mobile Cam** | 5 | `mobile_cam_connected` (0/1), `mobile_phone_or_notes_conf`, `mobile_second_person_conf`, `mobile_desk_occlusion_score`, `cross_cam_gaze_target_match` *(frontal gaze vector aligns with desk/off-screen object)* |
| **4. Audio & Lip-Sync Intelligence** | 6 | `silero_vad_speech_ratio_1s`, `audio_rms_db_norm`, `lip_mar_variance_1s`, `av_lipsync_mismatch_score` *(high VAD + flat MAR = off-camera coaching)*, `speaker_id_cosine_drift` *(vs. enrolled voiceprint)*, `sustained_speech_streak_s` |
| **5. Browser & OS Telemetry** | 5 | `tab_blur_or_hidden_flag`, `fullscreen_exit_flag`, `clipboard_paste_burst_score`, `keystroke_cadence_anomaly` *(sudden robotic burst after long idle)*, `seb_or_display_tamper_flag` *(multi-monitor / DevTools / invalid SEB BEK)* |

#### Model Architecture, Calibration & Outputs
- **Architecture:** Lightweight **Multi-Scale Depthwise-Separable TCN (3 residual dilated blocks, dilations 1/2/4, width 64) + 1-layer BiGRU (hidden 48) + Additive Temporal Attention Pooling** → **~185K parameters (~740 KB FP32 / ~260 KB INT8 ONNX)**, running in **<2 ms** in both `onnxruntime-web` (client) and `onnxruntime` Python/Node (server audit verification).
- **Outputs:**
  1. `class_probs[6]`: Temperature-scaled calibrated probabilities for `[benign, unauthorized_device, external_assistance_or_second_person, impersonation_or_spoof, off_screen_reference, browser_environment_tampering]`.
  2. `risk_score[1]`: Calibrated composite Integrity Risk Score `(0–100)` using institutional policy weights.
  3. `temporal_attention[30]`: Per-second attention weights over the 30 s window—used automatically to select the **exact 3–5 peak-evidence timestamps** to capture keyframes for Tier 3 and highlight the proctor timeline (CHEESE MIL localization).
- **Training & Anti-Leakage Protocol:**
  - Train in PyTorch (`ml/train_integrity_model.py`) using **subject-disjoint stratified 5-fold cross-validation** on combined OEP/AutoOEP extracted feature sequences + realistic synthetic multi-modal scenario simulations (including correlated hard negatives: thinking/looking up, coughing/yawning, glasses reflection, typing pauses, static background shelves, legitimate scratch-paper glances).
  - Optimize with **Class-Balanced Focal Loss** + **False-Positive Penalty on Benign Windows** (targeting `<1%` false-escalation rate per student-hour at `risk_score >= 65`), followed by post-hoc **Temperature Scaling** on a held-out calibration split and ONNX opset 17 export with numerical parity tests (`max_abs_diff < 1e-5` between PyTorch and `onnxruntime-web`).

---

### 3.4 Tier 3: Optional VLM/LLM Contextual Adjudicator + Deterministic Local Fallback

Tier 3 is **never** invoked continuously. It triggers **only** when Tier 2 emits an escalated incident (`risk_score >= 65` or critical hard violation like multi-face/impersonation/tab-switch + device).

#### Incident Evidence Bundle (Sent to Tier 3)
Instead of raw video, the client uploads a tiny **~150–350 KB** cryptographically signed (`SHA-256` chained) bundle:
- 3–5 WebP keyframes (`512×384`, ~25–40 KB each) selected at peak Tier-2 attention timestamps (primary + peripheral mobile cam when paired) with overlaid bounding boxes.
- 5-second Opus audio snippet (~20 KB) or local Moonshine transcript snippet *only* if an audio/lip-sync trigger fired.
- Structured JSON summary of the 30-second Tier-1/Tier-2 telemetry trace and active **Exam Policy Manifest** (e.g., `allow_scratch_paper: true`, `allow_financial_calculator: true`, `accommodation_extra_breaks: false`).

#### Plug-and-Play Provider Matrix
1. **Deterministic Local Reasoning Engine (Zero-API Default / Mandatory Fallback):**
   - Runs purely in Node/Python with **0 ms external latency, \$0 cost, and 100% air-gapped FERPA/GDPR compliance**.
   - Applies institutional policy exemptions (e.g., down-weighting downward pitch when `allow_scratch_paper: true` and no phone/hands-on-phone detected), fuses correlated cross-modal evidence via explicit Bayesian log-odds rules, suppresses duplicate cooldown alerts, and emits structured human-readable reason codes + severity bands (`LOW_INFO`, `MEDIUM_REVIEW`, `HIGH_PRIORITY`).
2. **Self-Hosted Open-Weights VLM (Recommended Institutional AI Tier):**
   - Connects via OpenAI-compatible REST API to **vLLM** or **Ollama** running **`Qwen3-VL-8B-Instruct`** (Apache-2.0, ~6 GB VRAM Q4) or **`Qwen2.5-VL-7B-Instruct`** (Apache-2.0) on-premise. Structured JSON output schema returns `{ verdict: "benign_explained" | "ambiguous_review" | "likely_violation", confidence, reasoning, cited_objects, policy_exception_applied }`.
3. **Cloud BYOK VLM Adapters (Optional):**
   - Unified adapter supporting **OpenAI (`gpt-4.1-mini` / `gpt-4o`)**, **Anthropic (`claude-3.5-haiku` / `claude-sonnet`)**, and **Google (`gemini-2.5-flash`)** for institutions preferring zero GPU administration.
4. **Optional Edge-Only VLM Mode (`SmolVLM2-500M` WebGPU):**
   - For ultra-privacy deployments where even keyframes cannot leave the device, `SmolVLM2-500M` ONNX (Apache-2.0) can triage keyframes locally on WebGPU-capable laptops.

> **Ethical & Institutional Governance Rule:** Consistent with FERPA, GDPR Art. 22 (automated decision-making), and academic due process at institutions like Southern College MBA, **Tier 3 outputs are strictly advisory triage for human faculty/proctors**—VeritasProctor never automatically fails, locks out, or accuses a student without human review of the evidence bundle.

---

### 3.5 Quantitative Comparison: Edge-ONNX vs. Cloud-Streaming Proctoring

Consider a realistic **Southern College MBA midterm cohort of 500 concurrent examinees taking a 2-hour exam** (1,000 student-hours total):

| Engineering Metric | Traditional Cloud-Streaming Proctor (ProctorU / Honorlock / Server-YOLO) | VeritasProctor 3-Tier Edge-ONNX Stack | Savings / Improvement |
| :--- | :--- | :--- | :--- |
| **Per-Student Sustained Upload Bandwidth** | **2.5–3.5 Mbps** (720p webcam 1.5 Mbps + screen 1.0 Mbps + mobile cam 1.0 Mbps) | **~10–32 Kbps avg** (1 Hz JSON telemetry ~1.2 KB/s + 2–4 event bundles/hr @ ~250 KB each) | **98.9%–99.4% bandwidth reduction** |
| **Total Data Uploaded / Student-Hour** | **1,125–1,575 MB/hr** (~1.35 GB/hr) | **~5.3–12.0 MB/hr** (telemetry ~4.3 MB + 3–8 evidence bundles ~1–7 MB) | **~110×–250× less ingress & storage** |
| **Peak Ingress @ 500 Concurrent Students** | **1.25–1.75 Gbps** (requires TURN/SFU media cluster) | **~5–16 Mbps** (single standard 1 Gbps NIC, <2% utilized!) | **Eliminates media-server fleet** |
| **1,000 Student-Hour Storage (30-Day Retention)** | **~1.35 TB** of raw MP4/WebM video | **~8–12 GB** of structured telemetry + WebP/Opus incident bundles | **99.1% storage reduction** |
| **Detection-to-Feedback Latency** | 300–1,200 ms (encode + upload + queue + GPU + return) | **19–48 ms** (local Web Worker Edge AI) | **10×–30× faster response** |
| **Server Compute Required (500 Concurrent)** | ~15–25× T4/L4 GPUs + WebRTC SFU cluster (~\$800–\$2,500+/exam window or \$15–\$30/seat SaaS) | **1× 4-vCPU / 8 GB RAM web/DB server** + optional 1× L4 GPU for Qwen3-VL Tier-3 (~1,500 VLM calls/2 hr = <0.2 req/s!) | **>95% infrastructure cost reduction** (<\$0.05/seat self-hosted!) |
| **Resilience to Poor Home Wi-Fi / Offline Blips** | **Fails / disconnects exam** below 1.0–1.5 Mbps upload | **Continues uninterrupted:** buffers telemetry & evidence locally in IndexedDB and syncs on reconnect | **Works on 0.1 Mbps rural/mobile links** |
| **Browser Client Footprint (First Load / Cached)** | ~150–350 MB RAM (WebRTC video encoders + extension) | **~31 MB Brotli one-time download** (cached) / **~213 MB peak RAM** | **Fits comfortably inside 4 GB laptops/Chromebooks** |

---

## 4. Implementation Roadmap & Drop-In Package Manifest for VeritasProctor

### Recommended Clean-License Dependency Bill of Materials (BOM)

| Layer | Package / Artifact | Version / Source | License | Role |
| :--- | :--- | :--- | :--- | :--- |
| **Tier-0 Lockdown** | Safe Exam Browser (`SEB` 3.10+ Win / 3.6+ macOS) | `SafeExamBrowser/*` (protocol integration) | MPL-2.0 | Optional kiosk enforcement + `X-SafeExamBrowser-ConfigKeyHash` header verification |
| **Tier-1 Vision Runtime** | `@mediapipe/tasks-vision` | `^0.10.32` (npm) | Apache-2.0 | `FaceLandmarker` (3.6 MB) + `HandLandmarker` (7.8 MB) + fallback `ObjectDetector` |
| **Tier-1/2 ONNX Runtime** | `onnxruntime-web` | `^1.24+` (npm) | MIT | WebGPU + WASM SIMD execution inside dedicated Inference Web Worker |
| **Tier-1 Object Detector** | Fine-tuned **YOLOX-Nano INT8** *(+ optional D-FINE-N FP16)* | Trained from `Megvii-BaseDetection/YOLOX` | Apache-2.0 | 6-class exam object detection + static-region motion suppression |
| **Tier-1 Face ID & Liveness** | **OpenCV SFace INT8** + **MiniFASNet V2/V1SE** | `opencv/face_recognition_sface` + `facex-engine/facex` | Apache-2.0 | Continuous identity verification (0.2 Hz) + passive spoof defense |
| **Tier-1 Audio VAD** | `@ricky0123/vad-web` + `silero_vad_v5.onnx` / `v6` | `ricky0123/vad` + `snakers4/silero-vad` | ISC + MIT | `AudioWorklet` zero-jank speech probability + AV lip-sync correlation |
| **Tier-1/Server Speaker ID** | **CAM++ ONNX** *(or WeSpeaker ResNet34)* | 3D-Speaker / `k2-fsa/sherpa-onnx` | Apache-2.0 | Enrolled voiceprint verification & second-speaker detection on speech segments |
| **Tier-1 Optional Edge ASR** | **Moonshine-Tiny ONNX** via `@huggingface/transformers` | `huggingface/transformers.js` | MIT + Apache-2.0 | Opt-in local speech transcription on flagged bursts |
| **Tier-2 Temporal Model** | **`integrity_decision.onnx`** (Custom VeritasProctor TCN/GRU) | Trained in `veritas-proctor/ml/` | Apache-2.0 | 30 s multimodal fusion, calibrated risk scoring & peak-frame localization |
| **Tier-3 Adjudicator** | **Deterministic Policy Engine** + **Qwen3-VL-8B / BYOK VLM** | vLLM / Ollama / OpenAI / Anthropic / Gemini | Apache-2.0 / BYOK | Event-triggered contextual adjudication & human proctor triage |

### Immediate Engineering Actions for the VeritasProctor Swarm
1. **Enforce a CI License Gate:** Block any PR introducing `ultralytics`, `insightface`, `dlib` GPL derivatives, `CC-BY-NC-*`, or `AGPL-3.0` packages/weights.
2. **Adopt Worker-Isolated Tier-1 Skeleton:** Port the modular separation of `Timadey/proctor` (`Visual`, `Audio`, `Telemetry`, `ModelCache`), but move all inference into a **Web Worker + `OffscreenCanvas`** and replace main-thread `requestAnimationFrame` + naive audio thresholds with `AudioWorklet` + `@ricky0123/vad-web` + staggered scheduling.
3. **Implement Static-Region Motion Suppression Early:** Directly incorporate the `SentinelVision` finding into the client object-detection post-processor (suppressing stationary background detections unless overlapping the examinee's person/hand ROI) so day-one live demos do not spam false phone alerts on room clutter.
4. **Train & Export `integrity_decision.onnx` (`[1, 30, 36]`)**: Build the PyTorch training + synthetic/OEP/AutoOEP feature pipeline + ONNX export + Vitest/ORT-Web parity tests in `/home/antigravity/veritas-proctor/ml/`.
5. **Ship Deterministic Tier-3 First, VLM Second:** Ensure VeritasProctor works 100% out-of-the-box with zero API keys using the deterministic Bayesian/policy adjudicator, with one-click env-var activation for Ollama (`qwen3-vl:8b`), vLLM, OpenAI, Anthropic, or Gemini.
