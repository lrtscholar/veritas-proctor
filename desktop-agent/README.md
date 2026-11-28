# VeritasProctor Sentinel Desktop (Southern College) — v4.0.0

**Native Cross-Platform Kiosk Browser & OS Threat Sentinel** built on Electron + Node.js 22 — engineered for full security parity with **ProctorU Guardian**, **Respondus LockDown Browser**, and **ExamSoft Examplify**, while keeping 100% of vision/audio inference private on the student's edge device.

---

## Security & Lockdown Capabilities

- **Fullscreen Kiosk Mode:** Launches `BrowserWindow` with `kiosk: true`, `alwaysOnTop: true`, `contextIsolation: true`, `nodeIntegration: false`, `sandbox: true`, and `devTools: false`.
- **OS Content Protection (`setContentProtection(true)`):** Enables native Windows `WDA_EXCLUDEFROMCAPTURE` / macOS `NSWindowSharingNone` anti-screenshot & anti-screen-recording flags.
- **Escape & DevTools Blocking:** Intercepts `F12`, `Ctrl+Shift+I`, `Cmd+Option+I`, `PrintScreen`, `Alt+F4`, `Cmd+Q`, external navigation, and popup windows during active exams.
- **Native OS Process Sentinel (`osSentinel.js`):** Scans running processes every 5 seconds (`ps -eo comm,args` on Linux/macOS, `tasklist /FO CSV /NH` on Windows) against **46 high-stakes threat signatures** across 6 categories:
  - **Invisible AI Overlays & Clients:** `cluely`, `interview-coder`, `parakeet`, `chatgpt`, `claude`, `perplexity`, `copilot`, `cursor`, `finalround`
  - **Remote Desktop & Screen Control:** `teamviewer`, `anydesk`, `rustdesk`, `parsec`, `vnc`, `splashtop`, `chrome-remote-desktop`, `logmein`
  - **Virtual Cameras & Screen Capture:** `obs`, `obs64`, `manycam`, `droidcam`, `snapcamera`, `camtwist`, `loom`, `bandicam`, `xsplit`, `camtasia`, `snagit`
  - **VM & Hypervisor Environments:** `vmware`, `virtualbox`, `vboxservice`, `qemu`, `parallels`, `prl_cc` (+ DMI & NIC OUI hypervisor probing)
  - **Messaging & Collusion:** `discord`, `slack`, `telegram`, `whatsapp`, `zoom`, `teams`, `skype`, `signal`
  - **Automation & Traffic Debuggers:** `autohotkey`, `wireshark`, `fiddler`, `cheatengine`, `charles`, `mitmproxy`, `burpsuite`
- **Hot-Plug Multi-Monitor Detection:** Watches `screen.getAllDisplays()` in real time and immediately alerts the exam room if an HDMI/USB-C display is attached mid-exam.
- **Periodic Clipboard Wipe:** Clears the OS clipboard every 2 seconds while an exam session is locked.
- **Cryptographic Desktop Attestation:** Injects `X-Veritas-Desktop-Attestation` (base64url-encoded HMAC-SHA256 signed envelope) on every request to the Southern College VeritasProctor origin and exposes `window.__VERITAS_DESKTOP_AGENT__` to the exam page.

---

## Quick Start (Development & Testing)

```bash
cd desktop-agent
npm install
npm start -- --url=https://proctor.southerncollege.edu
```

For local development against a running VeritasProctor instance:
```bash
npm start -- --url=http://localhost:5173
```

To run the pure-Node OS Sentinel process & VM diagnostic standalone (no Electron GUI required):
```bash
npm run sentinel:scan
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

### Institutional Code Signing & Notarization
1. **Windows (Authenticode EV):** Configure `CSC_LINK` (path/URL to Southern College EV `.pfx` certificate) and `CSC_KEY_PASSWORD` before running `npm run build:win` so SmartScreen trusts the installer without warnings.
2. **macOS (Developer ID + Notarization):** Set `APPLE_ID`, `APPLE_APP_SPECIFIC_PASSWORD`, `APPLE_TEAM_ID`, and `CSC_LINK` (Developer ID Application certificate) with `hardenedRuntime: true` enabled in `package.json`.
3. **Institutional Deployment:** Distribute the signed `.exe` via Microsoft Intune / SCCM, the `.dmg` via Jamf Pro, or host the artifacts directly from VeritasProctor's Institutional Add-Ons portal.
4. **Shared Attestation Secret:** Configure `VERITAS_DESKTOP_ATTESTATION_SECRET` (or `VERITAS_JWT_SECRET`) identically on the VeritasProctor server and institutional build environment so HMAC-SHA256 desktop attestations verify end-to-end.
