# VeritasProctor Browser Guard (Southern College) — v4.0.0

**Manifest V3 Browser Integrity Companion** for Google Chrome, Microsoft Edge, and Brave.  
Zero build step required — ready to load directly via **Load Unpacked** or enterprise **Group Policy / MDM**.

---

## Student & Faculty Quick Install (4 Steps — Load Unpacked)

1. **Download & Unzip** the `veritas-browser-guard-v4.0.0.zip` package to a permanent folder (for example, `Documents/VeritasProctorGuard`).
2. **Open the Extensions Manager** in your Chromium browser:
   - Chrome: navigate to `chrome://extensions`
   - Edge: navigate to `edge://extensions`
   - Brave: navigate to `brave://extensions`
3. **Enable Developer Mode** using the toggle in the top-right corner of the page.
4. Click **Load unpacked**, select the unzipped `extension/` folder (containing `manifest.json`), and verify **"VeritasProctor Browser Guard (Southern College)"** appears enabled. Pin it to your toolbar to inspect pre-exam readiness at any time.

---

## Southern College IT — Enterprise Force-Install (GPO / MDM)

For managed lab workstations and institutional Chromebooks, Southern College IT can deploy the signed `.crx` package automatically via Chrome Enterprise policies (`ExtensionInstallForcelist`):

### Windows Group Policy / Registry
```reg
Windows Registry Editor Version 5.00

[HKEY_LOCAL_MACHINE\SOFTWARE\Policies\Google\Chrome\ExtensionInstallForcelist]
"1"="<EXTENSION_ID>;https://proctor.southerncollege.edu/extensions/updates.xml"
```

### macOS MDM Configuration Profile (`.plist`)
```xml
<key>ExtensionInstallForcelist</key>
<array>
  <string>&lt;EXTENSION_ID&gt;;https://proctor.southerncollege.edu/extensions/updates.xml</string>
</array>
```

### Linux Managed Policy (`/etc/opt/chrome/policies/managed/veritas_proctor.json`)
```json
{
  "ExtensionInstallForcelist": [
    "<EXTENSION_ID>;https://proctor.southerncollege.edu/extensions/updates.xml"
  ]
}
```

---

## What VeritasProctor Browser Guard Audits (Active Exam Only)

- **Tab & Split-Screen Telemetry:** Counts open tabs/windows and flags split-screen multi-window setups (`openWindowCount > 1`).
- **Multi-Monitor Verification:** Queries `chrome.system.display.getInfo()` to verify single-display compliance.
- **Prohibited AI & Cheat Tab Detection:** Flags active tabs matching prohibited AI/homework-solver domains (`chatgpt.com`, `claude.ai`, `gemini.google.com`, `perplexity.ai`, `chegg.com`, `coursehero.com`, `brainly.com`, `gauthmath.com`, etc.) without collecting URLs of benign tabs.
- **Prohibited Extension Audit:** Inspects enabled extensions via `chrome.management.getAll()` against curated AI/OCR/answer-solver signatures (`chatgpt`, `monica`, `sider`, `merlin`, `harpa`, `gauth`, `chegg`, `quillbot`, `grammarly`, `screen capture`, `ocr`, `answer solver`, etc.).
- **Focus Integrity & SHA-256 Attestation:** Tracks cumulative `focusedMs` vs `unfocusedMs` and signs each audit with a deterministic Web Crypto `SHA-256` attestation digest delivered strictly via `window.postMessage` to the student's active VeritasProctor exam tab.

---

## Institutional Privacy Guarantee

> **Active only during proctored exams; zero background browsing history collected.**  
> Telemetry polling automatically suspends the moment an exam ends or the exam tab closes, and the extension makes zero outbound network requests to external servers.
