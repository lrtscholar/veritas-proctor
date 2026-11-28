# VeritasProctor Sentinel Secure Browser (Southern College) — v7.0.0

**Next-Generation Native Cross-Platform Secure Browser, Technique-Based Anti-Overlay Sentinel, Active Loopback LLM Prober & Embedded Edge Decision Engine** built on Electron + Node.js 22 — engineered to surpass **Respondus LockDown Browser**, **ProctorU Guardian**, and **Safe Exam Browser** while neutralizing 2026 stealth AI evasion vectors (`Aiseptor 2026`, `ScreenComply Nov 2026`, `Glance AI`) 100% locally on the candidate's machine with zero cloud round-trip latency.

---

## Why v7.0 Surpasses Legacy Lockdown Browsers

| Capability | Respondus / SEB | ProctorU Guardian | VeritasProctor Sentinel v7.0 |
| --- | --- | --- | --- |
| Fullscreen Kiosk + Origin Allowlist | Yes | Yes | **Strict `will-navigate` + `will-redirect` + popup deny** |
| Electron Binary Hardening (`@electron/fuses`) | Proprietary / BEK drift | Proprietary | **`fuses.config.json` (`RunAsNode: false`, ASAR integrity, CLI inspect off)** |
| Low-Level Input Interception (`PrintScreen`, `Cmd+Shift+3/4/5`, `Ctrl+P`, `Alt+F4`) | Partial | Yes | **Full `before-input-event` + `globalShortcut` telemetry** |
| Prohibited OS Process Scanner (AI Overlays like Cluely / Interview Coder) | Basic | Partial | **53 boundary-aware threat signatures across 6 categories** |
| **Technique-Based Capture-Excluded Overlay Detection (Renamed-Binary Resilient)** | **No** | **No** | **`WDA_EXCLUDEFROMCAPTURE` (`0x11`), macOS `NSWindowSharingNone` / `windowLayer >= 25`, & click-through floating flags** |
| **Active Loopback HTTP Local-LLM Prober** | **No** | **No** | **Live `127.0.0.1` probes (`/api/tags`, `/v1/models`) catching renamed Ollama, LM Studio, llama.cpp/vLLM, Jan AI, LocalAI** |
| Local LLM & Remote-Desktop Port Scanner (Ollama `:11434`, LM Studio `:1234`, VNC, RDP, MITM) | No | No | **Native TCP listener auditor (`ss`/`lsof`/`netstat`)** |
| Active Foreground Window & Focus-Steal Auditor | No | Partial | **Cross-platform foreground window classifier** |
| Mid-Exam USB Capture / Display / BadUSB HID Hot-Plug Delta | Display only | Display only | **Full Display + Elgato/Cam Link + Storage + HID delta** |
| Pre-Flight Environment Kill-Gate | Basic | Partial | **Structured `runPreFlightSecurityAudit()` with overlay + loopback LLM blockers** |
| Embedded On-Device Neural + Deterministic Decision Engine | No | No | **12→16→4 Float32 MLP (< 0.3 ms) + hard-rule fusion + optional ONNX** |
| Cryptographically Signed Telemetry Attestation | Proprietary | Proprietary | **Verifiable HMAC-SHA256 v7 envelope (`X-Veritas-Desktop-Attestation`)** |

---

## Core Security Architecture (v7.0)

### 1. Technique-Based Capture-Excluded & Stealth Overlay Detector (`osSentinel.js`)
Modern stealth AI overlays (`Cluely`, `Interview Coder`, `OpenCluely`, `Glance AI`) evade name-list process scanners by renaming binaries to neutral system names such as `RuntimeBroker.exe` while applying OS capture-exclusion APIs so screen recordings appear completely clean. Sentinel v7.0 inspects structural OS window attributes directly via `classifyStealthOverlayWindows()` and `scanStealthOverlayWindows()`:
- **Windows (`WDA_EXCLUDEFROMCAPTURE` / `0x11`):** PowerShell Win32 P/Invoke `EnumWindows` + `GetWindowDisplayAffinity` + `GetWindowLong(GWL_EXSTYLE)` + `GetLayeredWindowAttributes` flags any non-VeritasProctor window setting `displayAffinity === 0x11` (`17`) or `WDA_MONITOR` (`0x01`) as `stealth_wda_exclude_from_capture` (`critical`).
- **macOS (`NSWindowSharingNone` & Elevated Floating Layers):** CoreGraphics `CGWindowListCopyWindowInfo` (JXA / Python Quartz fallback) flags external non-system windows with `kCGWindowSharingState === 0` or `kCGWindowLayer >= 25` as `stealth_macos_sharing_none_overlay` (`critical`).
- **Cross-Platform Click-Through Floating Overlays (Windows / Linux X11 `wmctrl`+`xprop`):** Flags windows combining `exStyleTopmost && exStyleLayered && exStyleNoActivate` as `stealth_topmost_layered_overlay` (`high`).
- **Self-Protection Exclusion:** Automatically ignores VeritasProctor's own `setContentProtection(true)` kiosk window (by PID and signed VeritasProctor process/title guard) with zero false positives, and gracefully returns `{ supported: false, findings: [] }` on headless environments.

### 2. Active Loopback HTTP Local-LLM Prober (`osSentinel.js`)
Air-gapped local LLMs generate zero outbound DNS/internet traffic and can bypass executable name lists via binary renaming. Sentinel v7.0 actively probes `LOOPBACK_LLM_ENDPOINTS` on `127.0.0.1` using Node 22 built-in `fetch` + `AbortSignal.timeout(450)` (strictly restricted to loopback hosts):
- `http://127.0.0.1:11434/api/tags` — **Ollama** (`models[]` JSON response)
- `http://127.0.0.1:1234/v1/models` — **LM Studio** (OpenAI-compatible `data[].id`)
- `http://127.0.0.1:8080/v1/models` — **llama.cpp / vLLM** (OpenAI-compatible `data[].id`)
- `http://127.0.0.1:1337/v1/models` — **Jan AI** (OpenAI-compatible `data[].id`)
- `http://127.0.0.1:5000/v1/models` — **LocalAI / TextGen WebUI** (OpenAI-compatible `data[].id`)

`classifyLoopbackLlmResponse(endpoint, statusCode, bodyText)` deterministically parses Ollama and OpenAI model catalog schemas while rejecting non-LLM HTTP services and HTML responses.

### 3. Embedded Local AI + Deterministic Decision Engine (`localDecisionEngine.js`)
Runs directly inside the Electron main process every **3 seconds** (and instantaneously on blocked shortcuts, focus loss, clipboard attempts, or hardware hot-plug events) with **< 0.3 ms latency** and **zero external native dependencies**:
- **v7.0 Immediate Kill-Rules:** Feeding `stealthOverlayScan` (e.g., renamed `RuntimeBroker.exe` with `WDA_EXCLUDEFROMCAPTURE` `0x11` or macOS `sharingState: 0`) OR `loopbackLlmProbe` (confirmed live `/api/tags` or `/v1/models` server) into `DesktopLocalDecisionEngine.evaluateTick(...)` **immediately** classifies `dominantClass: "os_overlay_ai"`, escalates `osRiskScore >= 95` (`CRITICAL`), and recommends `TERMINATE_EXAM`!
- **Deterministic Hard-Rule Layer:** Enforces zero-ambiguity risk floors for stealth AI overlays, live loopback LLM APIs, local LLM TCP ports, remote control (`TeamViewer`, `AnyDesk`, `VNC :5900/:5901`, `RDP :3389`), VM hypervisors, hot-plugged HDMI monitors, USB capture cards / HID key-injectors, foreground focus-stealing, and repeated escape shortcuts.
- **Calibrated Embedded Float32 Neural MLP (`12 -> 16 [ReLU] -> 4 [Softmax]`):** Consumes a 12-feature normalized OS telemetry vector and predicts calibrated class probabilities across `['clean', 'os_overlay_ai', 'remote_collusion', 'environment_tamper']` (with optional `onnxruntime-node` acceleration if `integrity_decision.onnx` is co-located).

### 4. Pre-Flight Environment Kill-Gate (`runPreFlightSecurityAudit()`)
Before an MBA exam launches, `osSentinel.js` runs an atomic pre-flight audit combining:
1. Full 53-signature running process scan (`scanRunningProcesses()`)
2. Local TCP listening port scan (`scanLocalNetworkPorts()`)
3. Active loopback HTTP Local-LLM probe (`probeLocalLlmHttpEndpoints()`)
4. Technique-based stealth & capture-excluded overlay window scan (`scanStealthOverlayWindows()`)
5. Hardware/DMI/NIC OUI hypervisor check (`detectVmEnvironment()`)
6. Display topology & foreground window check (`getActiveForegroundWindow()`)

Returns `{ passed, blockers[], warnings[], summary, scannedAt, stealthOverlayScan, loopbackLlmProbe, ... }` so the exam launch screen blocks entry until disallowed apps, stealth overlays, local LLM APIs, or secondary displays are cleared.

### 5. `@electron/fuses` Production Hardening (`fuses.config.json`) & Kiosk Lockdown (`main.js`)
To neutralize Electron binary-tampering attacks (`CVE-2024-23738..23743`, `ELECTRON_RUN_AS_NODE=1`, `NODE_OPTIONS` preload injection, `--inspect` attachment, and ASAR swapping), production builds flip all critical fuses defined in [`fuses.config.json`](./fuses.config.json):

| Electron Fuse | Production Setting | Security Rationale |
| --- | --- | --- |
| `RunAsNode` | `false` | Blocks `ELECTRON_RUN_AS_NODE=1` arbitrary Node.js execution |
| `EnableCookieEncryption` | `true` | Enforces OS keystore-backed cookie & auth token encryption |
| `EnableNodeOptionsEnvironmentVariable` | `false` | Ignores `NODE_OPTIONS` (`--require`/`--import`/`--inspect`) injection |
| `EnableNodeCliInspectArguments` | `false` | Disables `--inspect`, `--inspect-brk`, and `--inspect-port` |
| `EnableEmbeddedAsarIntegrityValidation` | `true` | Enforces SHA-256 ASAR header validation at boot |
| `OnlyLoadAppFromAsar` | `true` | Blocks unpacked filesystem override loading outside `app.asar` |

Complemented by runtime startup anti-debug checks in `main.js` (refusing `--remote-debugging-port` / `--inspect` switches in kiosk mode), strict `contextIsolation: true`, `nodeIntegration: false`, `sandbox: true`, `devTools: false`, `setContentProtection(true)`, strict origin allowlist, periodic clipboard wipe, and cryptographically signed HMAC-SHA256 attestation (`X-Veritas-Desktop-Attestation`) committing process, stealth overlay, port, loopback LLM, and local AI decision telemetry.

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
# Live OS process, listening port, loopback LLM HTTP probe, stealth overlay, foreground window, VM & HMAC attestation diagnostic
npm run sentinel:scan

# Full Pre-Flight Environment Kill-Gate report
npm run sentinel:preflight

# Local AI + Deterministic Decision Engine scenario benchmark (including renamed RuntimeBroker.exe stealth overlay & live Ollama HTTP)
npm run sentinel:decision

# Validate production @electron/fuses hardening profile
npm run sentinel:fuses-check
```

---

## Packaging, Fuses & Code Signing (Southern College IT)

Build native installers via `electron-builder` and apply `fuses.config.json` before final Authenticode / Apple Developer ID signing:

```bash
# Verify fuses.config.json policy gate
npm run sentinel:fuses-check

# Windows NSIS Installer (.exe)
npm run build:win

# macOS Universal Disk Image (.dmg)
npm run build:mac

# Linux Portable AppImage (.AppImage)
npm run build:linux
```

### Institutional Code Signing & Deployment
1. **Flip `@electron/fuses` Pre-Sign:** Run `@electron/fuses` using `fuses.config.json` in `electron-builder`'s `afterPack` hook prior to code signing (`resetAdHocDarwinSignature: true` on macOS).
2. **Windows (Authenticode EV):** Configure `CSC_LINK` and `CSC_KEY_PASSWORD` before running `npm run build:win`.
3. **macOS (Developer ID + Notarization):** Set `APPLE_ID`, `APPLE_APP_SPECIFIC_PASSWORD`, `APPLE_TEAM_ID`, and `CSC_LINK` with `hardenedRuntime: true`.
4. **Shared Attestation Secret:** Configure `VERITAS_DESKTOP_ATTESTATION_SECRET` (or `VERITAS_JWT_SECRET`) identically on the VeritasProctor server and institutional build pipeline for end-to-end HMAC-SHA256 verification.
