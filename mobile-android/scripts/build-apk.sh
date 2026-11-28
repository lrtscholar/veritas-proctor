#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# VeritasProctor Android Companion — Deterministic Offline SDK 35 APK Builder
# Package: edu.southerncollege.veritasproctor (v8.0.0, versionCode 8)
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
APP_DIR="$PROJECT_DIR/app/src/main"
DIST_DIR="$PROJECT_DIR/dist"
OUT_APK="$DIST_DIR/veritas-proctor-companion.apk"

ANDROID_HOME="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-/opt/android-sdk}}"
ANDROID_JAR="$ANDROID_HOME/platforms/android-35/android.jar"

# Prefer build-tools/35.0.0, falling back to latest installed 35.x build-tools (for CI runners)
if [[ -d "$ANDROID_HOME/build-tools/35.0.0" ]]; then
  BUILD_TOOLS="$ANDROID_HOME/build-tools/35.0.0"
else
  BUILD_TOOLS="$(find "$ANDROID_HOME/build-tools" -maxdepth 1 -type d -name '35.*' | sort -V | tail -n 1 || true)"
fi

if [[ -z "${BUILD_TOOLS:-}" || ! -x "$BUILD_TOOLS/aapt2" ]]; then
  echo "ERROR: Android SDK 35 build-tools not found under $ANDROID_HOME/build-tools" >&2
  exit 1
fi
if [[ ! -f "$ANDROID_JAR" ]]; then
  echo "ERROR: Android SDK 35 platform android.jar not found at $ANDROID_JAR" >&2
  exit 1
fi

AAPT2="$BUILD_TOOLS/aapt2"
D8="$BUILD_TOOLS/d8"
ZIPALIGN="$BUILD_TOOLS/zipalign"
APKSIGNER="$BUILD_TOOLS/apksigner"

# Keystore configuration (NEVER commits private signing keys inside Git)
KEYSTORE_PATH="${VERITAS_ANDROID_KEYSTORE:-/tmp/veritas-android-signing.jks}"
KEYSTORE_PASS="${VERITAS_ANDROID_KEYSTORE_PASSWORD:-veritas-southern-college-2026}"
KEY_ALIAS="${VERITAS_ANDROID_KEY_ALIAS:-veritas-companion}"
KEY_PASS="${VERITAS_ANDROID_KEY_PASSWORD:-$KEYSTORE_PASS}"

if [[ ! -f "$KEYSTORE_PATH" ]]; then
  echo "==> Generating local RSA-2048 signing keystore at $KEYSTORE_PATH"
  keytool -genkeypair -noprompt \
    -keystore "$KEYSTORE_PATH" \
    -storetype PKCS12 \
    -storepass "$KEYSTORE_PASS" \
    -keypass "$KEY_PASS" \
    -alias "$KEY_ALIAS" \
    -keyalg RSA \
    -keysize 2048 \
    -sigalg SHA256withRSA \
    -validity 10000 \
    -dname "CN=VeritasProctor Android Companion, OU=School of Business MBA, O=Southern College, L=Atlanta, ST=GA, C=US"
fi

WORK_DIR="$(mktemp -d /tmp/veritas-android-build.XXXXXX)"
trap 'rm -rf "$WORK_DIR"' EXIT

mkdir -p "$WORK_DIR/gen" "$WORK_DIR/classes" "$WORK_DIR/dex" "$DIST_DIR"

echo "==> [1/6] Compiling Android resources with aapt2..."
"$AAPT2" compile \
  --dir "$APP_DIR/res" \
  -o "$WORK_DIR/compiled_res.zip"

echo "==> [2/6] Linking resources & generating R.java (minSdk 26 / targetSdk 35)..."
"$AAPT2" link \
  -I "$ANDROID_JAR" \
  --manifest "$APP_DIR/AndroidManifest.xml" \
  --java "$WORK_DIR/gen" \
  --min-sdk-version 26 \
  --target-sdk-version 35 \
  --version-code 8 \
  --version-name "8.0.0" \
  --auto-add-overlay \
  -o "$WORK_DIR/unaligned.apk" \
  "$WORK_DIR/compiled_res.zip"

echo "==> [3/6] Compiling Java 11 sources with javac..."
mapfile -t JAVA_SOURCES < <(find "$WORK_DIR/gen" "$APP_DIR/java" -type f -name '*.java' | sort)
javac \
  --release 11 \
  -encoding UTF-8 \
  -classpath "$ANDROID_JAR" \
  -d "$WORK_DIR/classes" \
  "${JAVA_SOURCES[@]}"

echo "==> [4/6] Translating bytecode to Dalvik Executable (classes.dex) with d8..."
mapfile -t CLASS_FILES < <(find "$WORK_DIR/classes" -type f -name '*.class' | sort)
"$D8" \
  --release \
  --min-api 26 \
  --lib "$ANDROID_JAR" \
  --output "$WORK_DIR/dex" \
  "${CLASS_FILES[@]}"

echo "==> [5/6] Packing classes.dex & running 4-byte page alignment (zipalign -p 4)..."
python3 - "$WORK_DIR/unaligned.apk" "$WORK_DIR/dex/classes.dex" <<'PY'
import sys, zipfile
apk_path, dex_path = sys.argv[1], sys.argv[2]
with zipfile.ZipFile(apk_path, "a", compression=zipfile.ZIP_DEFLATED) as zf:
    zf.write(dex_path, arcname="classes.dex")
PY

"$ZIPALIGN" -p -f 4 "$WORK_DIR/unaligned.apk" "$WORK_DIR/aligned.apk"
"$ZIPALIGN" -c -p 4 "$WORK_DIR/aligned.apk"

echo "==> [6/6] Signing APK (APK Signature Scheme v1 + v2 + v3) with apksigner..."
"$APKSIGNER" sign \
  --ks "$KEYSTORE_PATH" \
  --ks-key-alias "$KEY_ALIAS" \
  --ks-pass "pass:$KEYSTORE_PASS" \
  --key-pass "pass:$KEY_PASS" \
  --v1-signing-enabled true \
  --v2-signing-enabled true \
  --v3-signing-enabled true \
  --v4-signing-enabled false \
  --out "$OUT_APK" \
  "$WORK_DIR/aligned.apk"

echo ""
echo "=============================================================================="
echo " VERIFICATION: apksigner verify --verbose --print-certs"
echo "=============================================================================="
"$APKSIGNER" verify --verbose --print-certs "$OUT_APK"

echo ""
echo "=============================================================================="
echo " VERIFICATION: aapt2 dump badging"
echo "=============================================================================="
"$AAPT2" dump badging "$OUT_APK"

APK_SIZE="$(stat -c%s "$OUT_APK")"
APK_SHA256="$(sha256sum "$OUT_APK" | awk '{print $1}')"

echo ""
echo "=============================================================================="
echo " BUILD SUCCESSFUL"
echo "   Output : $OUT_APK"
echo "   Size   : $APK_SIZE bytes"
echo "   SHA-256: $APK_SHA256"
echo "=============================================================================="
