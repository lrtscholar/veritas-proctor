# VeritasProctor Android Companion (`edu.southerncollege.veritasproctor`)

**Version:** `8.0.0` (`versionCode 8`)  
**Targets:** Android 8.0 Oreo (`minSdk 26`) through Android 15 (`compileSdk 35` / `targetSdk 35`)  
**Institution:** Southern College School of Business — MBA Proctored Assessments  

---

## Security & Hardware Telemetry Architecture

VeritasProctor Android Companion transforms a candidate's smartphone into a cryptographically attested **360° peripheral side-camera** while neutralizing the handset as a secondary cheating device:

| Protection Layer | Native Android Mechanism |
|---|---|
| **Screenshot & Screen Recording Block** | `WindowManager.LayoutParams.FLAG_SECURE` applied prior to `setContentView` |
| **Display & CPU Wake Persistence** | `FLAG_KEEP_SCREEN_ON` + safely bounded `PowerManager.PARTIAL_WAKE_LOCK` (deterministically released in `onDestroy`) |
| **Gyroscope & Shake Tamper Guard** | `HardwareSentinel` (`Sensor.TYPE_ROTATION_VECTOR` with `TYPE_ACCELEROMETER` + `TYPE_MAGNETIC_FIELD` fallback & linear acceleration shake detection) calculating live pitch/roll/azimuth deviation from calibrated resting baseline (`> 18°` flags `companion_phone_moved`) |
| **OS Screen Pinning (LockTask)** | Native `startLockTask()` / `stopLockTask()` button and JS bridge controls (`requestScreenPinning()` / `stopScreenPinning()`) |
| **Background & Split-Screen Detection** | Lifecycle hooks (`onUserLeaveHint`, `onPause`, `onMultiWindowModeChanged`) increment `backgroundSwitchCount`, set `multiWindowDetected`, and immediately push `veritas-android-tamper` CustomEvents into the Exam Companion WebView |
| **External Display / Casting Audit** | `DisplayManager` & `DisplayListener` continuously count connected screens to detect Miracast/HDMI presentation displays |
| **Environment & Battery Telemetry** | `BatteryManager` (`batteryPct`, `charging`, `lowBatteryWarning < 20%` unplugged), `Settings.Global.ADB_ENABLED`, and `Build` emulator heuristics |
| **Cryptographic Attestation Bridge** | `@JavascriptInterface` injected at `window.__VERITAS_ANDROID_COMPANION__` signing deterministic 20-field canonical JSON with `javax.crypto.Mac` (`HmacSHA256`) |
| **Origin-Locked Hardened WebView** | Blocks external URL navigation escapes, disables file/content URI access, and auto-grants `CAMERA` / `RECORD_AUDIO` WebRTC capture strictly to the active exam server origin |

---

## JavaScript Bridge API (`window.__VERITAS_ANDROID_COMPANION__`)

| Method | Return Value |
|---|---|
| `getVersion()` | `"8.0.0"` |
| `getNativeTelemetryJson()` | Live JSON snapshot of orientation, tilt delta, shake magnitude, battery, displays, LockTask, ADB, emulator, and tamper counters |
| `calibrateBaseline()` | Resets resting orientation baseline to `0.0°` and returns `{"ok":true,"calibrated":true,"tiltDeltaDeg":0}` |
| `requestScreenPinning()` | Invokes Android `startLockTask()` safely on the UI thread |
| `stopScreenPinning()` | Invokes Android `stopLockTask()` safely on the UI thread |
| `getSignedAttestationJson(sessionId, pairingCode)` | Returns deterministic 20-field JSON envelope signed with `algorithm: "HMAC-SHA256"` and 64-hex `signature` |

### Deep-Link Pairing Protocol

Candidates can launch and auto-pair from an ExamRoom QR code using:

```text
veritasproctor://companion?server=https://proctor.southerncollege.edu&code=ABCDEF
```

---

## Installation Methods

### 1. Direct Browser Download from VeritasProctor `/admin` Console (Recommended for BYOD MBA Students)
1. Open the Southern College VeritasProctor portal on the Android device and navigate to `/admin` (or scan the companion download QR code).
2. Download `veritas-proctor-companion-v8.0.0.apk` (`GET /api/downloads/companion.apk`, verified via the `X-Veritas-APK-SHA256` response header). Institutional IT teams can also download the full Android Studio source bundle via `GET /api/downloads/android-source.zip`.
3. Tap the downloaded `.apk` and allow installation from your browser if prompted (**Settings → Install unknown apps**).
4. Launch **VeritasProctor Companion**, grant **Camera** and **Microphone** permissions, enter your campus server URL + 6-character pairing code (or tap **Connect** after scanning the ExamRoom QR deep-link), place the phone on a 45°–90° side stand, and tap **Calibrate Gyro** and **Pin Screen**.

### 2. USB / Campus Lab Deployment via `adb install`
```bash
adb install -r mobile-android/dist/veritas-proctor-companion.apk
```
Verify installation and inspect package metadata:
```bash
adb shell dumpsys package edu.southerncollege.veritasproctor | grep -E "versionCode|versionName"
```

### 3. Institutional MDM / Managed Google Play Private App (Microsoft Intune, Jamf, Android Enterprise)
1. Upload the production-signed `veritas-proctor-companion.apk` (signed with Southern College's institutional release keystore) to **Managed Google Play Console → Private Apps** (`edu.southerncollege.veritasproctor`).
2. Assign the private app to the **Southern College MBA Exam Loaner Devices** group in Microsoft Intune / Android Enterprise.
3. Optional Kiosk Enhancement: Add `edu.southerncollege.veritasproctor` to the MDM **LockTask Allowlist** (`DevicePolicyManager.setLockTaskPackages`) so **Pin Screen** locks without user confirmation prompts.

---

## Deterministic Offline Rebuild Instructions

Zero third-party Maven dependencies are required. The project compiles in under 5 seconds strictly against Android SDK 35 (`aapt2`, `d8`, `zipalign`, `apksigner`, `javac --release 11`, `keytool`):

```bash
# Default local build (auto-generates ephemeral keystore at /tmp/veritas-android-signing.jks)
bash mobile-android/scripts/build-apk.sh
```

Output artifact: `mobile-android/dist/veritas-proctor-companion.apk`

### Production Release Signing (Never Commit Keystores to Git)

Provide your institutional keystore via environment variables before running the build script:

```bash
export VERITAS_ANDROID_KEYSTORE=/secure/path/southern-college-release.jks
export VERITAS_ANDROID_KEYSTORE_PASSWORD="..."
export VERITAS_ANDROID_KEY_ALIAS="veritas-companion"
export VERITAS_ANDROID_KEY_PASSWORD="..."

bash mobile-android/scripts/build-apk.sh
```

### Opening in Android Studio

Standard Gradle files (`settings.gradle`, `build.gradle`, `gradle.properties`, `app/build.gradle`) are included so you can open `mobile-android/` directly in Android Studio Ladybug+ (`compileSdk 35`, `minSdk 26`, `targetSdk 35`, Java 11).

### Regenerating Launcher Icons

```bash
python3 mobile-android/scripts/generate-icons.py
```
