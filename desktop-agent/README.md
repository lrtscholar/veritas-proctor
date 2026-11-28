# VeritasProctor Sentinel Secure Browser (Southern College) — v6.0.0

**Next-Generation Native Cross-Platform Secure Browser, OS Threat Sentinel & Embedded Edge Decision Engine** built on Electron + Node.js 22 — engineered to surpass **Respondus LockDown Browser**, **ProctorU Guardian**, and **Safe Exam Browser** while executing 100% of OS risk scoring locally on the candidate's machine with zero cloud round-trip latency.

---

## Why v6.0 Surpasses Legacy Lockdown Browsers

| Capability | Respondus / SEB | ProctorU Guardian | VeritasProctor Sentinel v6.0 |
| --- | --- | --- | --- |
| Fullscreen Kiosk + Origin Allowlist | Yes | Yes | **Strict `will-navigate` + `will-redirect` + popup deny** |
| Low-Level Input Interception (`PrintScreen`, `Cmd+Shift+3/4/5`, `Ctrl+P`, `Alt+F4`) | Partial | Yes | **Full `before-input-event` + `globalShortcut` telemetry** |
| Prohibited OS Process Scanner (AI Overlays like Cluely / Interview Coder) | Basic | Partial | **53 boundary-aware threat signatures across 6 categories** |
| Local LLM & Remote-Desktop Port Scanner (Ollama `:11434`, LM Studio `:1234`, VNC, RDP, MITM) | No | No | **Native TCP listener auditor (`ss`/`lsof`/`netstat`)** |
| Active Foreground Window & Focus-Steal Auditor | No | Partial | **Cross-platform foreground window classifier** |
| Mid-Exam USB Capture / Display / BadUSB HID Hot-Plug Delta | Display only | Display only | **Full Display + Elgato/Cam Link + Storage + HID delta** |
| Pre-Flight Environment Kill-Gate | Basic | Partial | **Structured `runPreFlightSecurityAudit()` launch gate** |
| Embedded On-Device Neural + Deterministic Decision Engine | No | No | **12→16→4 Float32 MLP (< 0.3 ms) + hard-rule fusion + optional ONNX** |
| Cryptographically Signed Telemetry Attestation | Proprietary | Proprietary | **Verifiable HMAC-SHA256 v6 envelope (`X-Veritas-Desktop-Attestation`)** |

---

## Core Security Architecture (v6.0)

### 1. Embedded Local AI + Deterministic Decision Engine (`localDecisionEngine.js`)
Runs directly inside the Electron main process every **3 seconds** (and instantaneously on blocked shortcuts, focus loss, clipboard attempts, or hardware hot-plug events) with **< 0.3 ms latency** and **zero external native dependencies**:
- **Deterministic Hard-Rule Layer:** Enforces zero-ambiguity risk floors for stealth AI overlays (`Cluely`, `Interview Coder`, `ChatGPT`, `Claude`), local LLM TCP ports (`Ollama :11434`, `LM Studio :1234`), remote control (`TeamViewer`, `AnyDesk`, `VNC :5900/:5901`, `RDP :3389`), VM hypervisors, hot-plugged HDMI monitors, USB capture cards / HID key-injectors, foreground focus-stealing, and repeated escape shortcuts.
- **Calibrated Embedded Float32 Neural MLP (`12 -> 16 [ReLU] -> 4 [Softmax]`):** Consumes a 12-feature normalized OS telemetry vector (`aiOverlayProc`, `remoteAccessProc`, `virtualCamProc`, `messagingProc`, `vmHypervisorFlag`, `localLlmPort`, `remoteDesktopPort`, `extraDisplayOrHotplug`, `focusHijackRatio`, `shortcutAttemptNorm`, `clipboardAttemptNorm`, `pageRiskHint`) and predicts calibrated class probabilities across `['clean', 'os_overlay_ai', 'remote_collusion', 'environment_tamper']`.
- **Optional `onnxruntime-node` Acceleration:** Automatically accelerates neural inference if a compatible 12→4 `integrity_decision.onnx` model and `onnxruntime-node` are co-located, with seamless fallback to the built-in Float32 MLP.
- **Unified Enforcement Output:** Fuses neural probabilities and hard rules into `{ osRiskScore (0..100), osTrustScore (0..100), osRiskTier ('LOW'|'ELEVATED'|'HIGH'|'CRITICAL'), dominantClass, probabilities, deterministicTriggers[], recommendedAction ('ALLOW'|'WARN_CANDIDATE'|'LOCK_AND_ALERT_PROCTOR'|'TERMINATE_EXAM'), latencyMs, engine }`.

### 2. Pre-Flight Environment Kill-Gate (`runPreFlightSecurityAudit()`)
Before an MBA exam launches, `osSentinel.js` runs an atomic pre-flight audit combining:
1. Full 53-signature running process scan (`scanRunningProcesses()`)
2. Local TCP listening port scan (`scanLocalNetworkPorts()`)
3. Hardware/DMI/NIC OUI hypervisor check (`detectVmEnvironment()`)
4. Display topology & foreground window check (`getActiveForegroundWindow()`)

Returns `{ passed, blockers[], warnings[], summary, scannedAt }` so the exam launch screen blocks entry until disallowed background apps, local LLM servers, or secondary displays are closed.

### 3. Local LLM & Remote-Desktop Port Scanner (`SUSPICIOUS_PORTS`)
Parses Linux `ss -tlnp` / `netstat -tlnp`, macOS `lsof -nP -iTCP -sTCP:LISTEN`, and Windows `netstat -ano` cleanly (ignoring non-listening `ESTABLISHED`/`TIME_WAIT` sockets):
- **Local LLM Servers:** `:11434` (Ollama), `:1234` (LM Studio), `:8000` (vLLM / FastAPI LLM), `:5000` (LocalAI / TextGen WebUI), `:3000` (Open WebUI), `:8080` (llama.cpp server)
- **Remote Desktop Listeners:** `:5900` / `:5901` (VNC), `:3389` (Microsoft RDP), `:7070` (AnyDesk)
- **Local MITM / SOCKS Proxies:** `:1080` (SOCKS5), `:8888` (Fiddler/Charles), `:8081` (Intercepting MITM Proxy)

### 4. Foreground Focus-Steal & Hardware Hot-Plug Auditing
- **Foreground Window Auditor (`classifyForegroundWindow`, `getActiveForegroundWindow`):** Queries `xdotool` (Linux X11), `osascript` (macOS), or PowerShell Win32 `GetForegroundWindow` (Windows) with graceful `{ supported: false }` fallback, flagging `Cluely`, `ChatGPT`, `Claude`, `Discord`, `Terminal`, `Chrome`, `Safari`, `Notes`, or any unexpected external window stealing focus.
- **Hardware Hot-Plug Delta Detector (`detectHardwareDelta`):** Tracks baseline vs live peripherals to catch newly attached HDMI/DisplayPort monitors, USB video capture cards (`Elgato`, `Cam Link`, `AVerMedia`, `HDMI Capture`, `DisplayLink`), external USB storage, and HID keystroke injectors (`Rubber Ducky`, `Flipper Zero`, `Hak5`, `Teensy`, `BadUSB`) mid-exam.

### 5. OS Hardening & Renderer Bridge (`main.js` & `preload.js`)
- **BrowserWindow Hardening:** `kiosk: true`, `alwaysOnTop: true`, `contextIsolation: true`, `nodeIntegration: false`, `sandbox: true`, `devTools: false`, `setContentProtection(true)` (`WDA_EXCLUDEFROMCAPTURE` / `NSWindowSharingNone`).
- **Strict Origin Allowlist:** `will-navigate`, `will-redirect`, and `setWindowOpenHandler(() => ({ action: 'deny' }))` permit ONLY the configured Southern College exam origin.
- **Low-Level Input Blocking:** Intercepts `PrintScreen`, `F12`, `Ctrl/Cmd+Shift+I/J/C`, `Ctrl/Cmd+P`, `Alt+F4` (during active exam), `Cmd+Q`, `Alt+Tab`, `Cmd+Shift+3/4/5`, and clipboard shortcuts, feeding every blocked attempt straight into `DesktopLocalDecisionEngine`.
- **Cryptographic Attestation:** Signs v6 telemetry (`osRiskScore`, `osRiskTier`, `suspiciousPorts`, `hardwareDeltaCount`, `foregroundHijackCount`, `localDecisionSummary`) alongside all core fields under HMAC-SHA256 (`X-Veritas-Desktop-Attestation`), remaining 100% backward-compatible with v4 verifiers when optional v6 fields are omitted.
- **Frozen Renderer API (`window.__VERITAS_DESKTOP_AGENT__`):**
  - `version` (`"6.0.0"`) & `platform`
  - `runPreFlightAudit(options)`
  - `getLocalDecision()`
  - `getAttestation(options)`
  - `requestProcessScan()`
  - `setExamContext(context)`
  - `onSentinelUpdate(callback)`
  - `exitExamKiosk(options)`

---

## Quick Start (Development & Diagnostics)

```bash
cd desktop-agent
npm install
npm start -- --url=https://proctor.southerncollege.edu
```

For local development against a running VeritasProctor instance:
```bash
npm start -- --url=http://localhost:5173 --dev-window --allow-vm
```

Pure Node.js CLI diagnostics (no Electron GUI required):
```bash
# Live OS process, listening port, foreground window, VM & v6 HMAC attestation diagnostic
npm run sentinel:scan

# Full Pre-Flight Environment Kill-Gate report
npm run sentinel:preflight

# Local AI + Deterministic Decision Engine scenario benchmark
npm run sentinel:decision
```

---

## Packaging & Code Signing (Southern College IT)

Build native installers via `electron-builder`:

```bash
# Windows NSIS Installer (.exe)
npm run build:win

# macOS Universal Disk Image (.dmg)
npm run build:mac

# Linux Portable AppImage (.AppImage)
npm run build:linux
```

### Institutional Code Signing & Deployment
1. **Windows (Authenticode EV):** Configure `CSC_LINK` and `CSC_KEY_PASSWORD` before running `npm run build:win`.
2. **macOS (Developer ID + Notarization):** Set `APPLE_ID`, `APPLE_APP_SPECIFIC_PASSWORD`, `APPLE_TEAM_ID`, and `CSC_LINK` with `hardenedRuntime: true`.
3. **Shared Attestation Secret:** Configure `VERITAS_DESKTOP_ATTESTATION_SECRET` (or `VERITAS_JWT_SECRET`) identically on the VeritasProctor server and institutional build pipeline for end-to-end HMAC-SHA256 verification.
