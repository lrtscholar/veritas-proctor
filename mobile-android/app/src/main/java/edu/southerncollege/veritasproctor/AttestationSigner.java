package edu.southerncollege.veritasproctor;

import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.SecureRandom;
import java.time.Instant;
import java.time.ZoneOffset;
import java.time.format.DateTimeFormatter;
import javax.crypto.Mac;
import javax.crypto.spec.SecretKeySpec;

/**
 * Pure-Java deterministic JSON canonicalizer & HMAC-SHA256 attestation signer
 * for VeritasProctor Android Companion (Southern College MBA Edition).
 *
 * Zero Android framework dependencies so the exact signing algorithm can be
 * cross-verified directly against Node.js server/routes/downloads.js.
 */
public final class AttestationSigner {

    public static final String AGENT_NAME = "VeritasProctor Android Companion";
    public static final String AGENT_VERSION = "8.0.0";
    public static final String INSTITUTION = "Southern College";
    public static final String PACKAGE_NAME = "edu.southerncollege.veritasproctor";
    public static final String ALGORITHM = "HMAC-SHA256";
    public static final String SHARED_HMAC_SECRET = "veritas-proctor-southern-college-mba-hmac-key-v1";

    private static final char[] HEX_LOWER = "0123456789abcdef".toCharArray();
    private static final SecureRandom SECURE_RANDOM = new SecureRandom();
    private static final DateTimeFormatter ISO_UTC_FORMATTER =
            DateTimeFormatter.ofPattern("yyyy-MM-dd'T'HH:mm:ss.SSS'Z'").withZone(ZoneOffset.UTC);

    private AttestationSigner() {}

    /**
     * Immutable snapshot of native hardware telemetry used for canonical signing.
     */
    public static final class AttestationInput {
        public final String sessionId;
        public final String pairingCode;
        public final int androidSdk;
        public final String deviceHash;
        public final boolean flagSecureActive;
        public final boolean screenPinned;
        public final double tiltDeltaDeg;
        public final int batteryPct;
        public final boolean charging;
        public final int displayCount;
        public final int backgroundSwitchCount;
        public final boolean multiWindowDetected;
        public final boolean adbEnabled;
        public final boolean emulatorDetected;
        public final String issuedAt;
        public final String nonce;

        public AttestationInput(
                String sessionId,
                String pairingCode,
                int androidSdk,
                String deviceHash,
                boolean flagSecureActive,
                boolean screenPinned,
                double tiltDeltaDeg,
                int batteryPct,
                boolean charging,
                int displayCount,
                int backgroundSwitchCount,
                boolean multiWindowDetected,
                boolean adbEnabled,
                boolean emulatorDetected,
                String issuedAt,
                String nonce) {
            this.sessionId = normalizeNullable(sessionId);
            this.pairingCode = normalizePairingCode(pairingCode);
            this.androidSdk = androidSdk;
            this.deviceHash = deviceHash != null ? deviceHash : "";
            this.flagSecureActive = flagSecureActive;
            this.screenPinned = screenPinned;
            this.tiltDeltaDeg = tiltDeltaDeg;
            this.batteryPct = batteryPct;
            this.charging = charging;
            this.displayCount = Math.max(1, displayCount);
            this.backgroundSwitchCount = Math.max(0, backgroundSwitchCount);
            this.multiWindowDetected = multiWindowDetected;
            this.adbEnabled = adbEnabled;
            this.emulatorDetected = emulatorDetected;
            this.issuedAt = (issuedAt != null && !issuedAt.isEmpty()) ? issuedAt : nowIsoUtc();
            this.nonce = (nonce != null && !nonce.isEmpty()) ? nonce : generateNonceHex(12);
        }
    }

    public static String nowIsoUtc() {
        return ISO_UTC_FORMATTER.format(Instant.now());
    }

    public static String generateNonceHex(int numBytes) {
        byte[] bytes = new byte[Math.max(8, numBytes)];
        SECURE_RANDOM.nextBytes(bytes);
        return toHexLower(bytes);
    }

    public static String sha256Hex(String input) {
        try {
            MessageDigest md = MessageDigest.getInstance("SHA-256");
            byte[] digest = md.digest((input != null ? input : "").getBytes(StandardCharsets.UTF_8));
            return toHexLower(digest);
        } catch (Exception e) {
            throw new IllegalStateException("SHA-256 unavailable", e);
        }
    }

    public static String computeDeviceHash(String rawFingerprintMaterial) {
        String full = sha256Hex(rawFingerprintMaterial);
        return full.length() >= 32 ? full.substring(0, 32) : full;
    }

    public static String hmacSha256Hex(String canonicalPayload, String secret) {
        try {
            String key = (secret != null && !secret.isEmpty()) ? secret : SHARED_HMAC_SECRET;
            Mac mac = Mac.getInstance("HmacSHA256");
            SecretKeySpec spec = new SecretKeySpec(key.getBytes(StandardCharsets.UTF_8), "HmacSHA256");
            mac.init(spec);
            byte[] rawHmac = mac.doFinal(canonicalPayload.getBytes(StandardCharsets.UTF_8));
            return toHexLower(rawHmac);
        } catch (Exception e) {
            throw new IllegalStateException("HmacSHA256 signing failed", e);
        }
    }

    /**
     * Builds the deterministic ECMA-262 JSON canonical body across all 20 attestation fields.
     */
    public static String buildCanonicalJson(AttestationInput in) {
        StringBuilder sb = new StringBuilder(512);
        sb.append('{');
        appendStringField(sb, "agentName", AGENT_NAME, false);
        appendStringField(sb, "agentVersion", AGENT_VERSION, true);
        appendStringField(sb, "institution", INSTITUTION, true);
        appendStringField(sb, "packageName", PACKAGE_NAME, true);
        appendNullableStringField(sb, "sessionId", in.sessionId, true);
        appendNullableStringField(sb, "pairingCode", in.pairingCode, true);
        appendIntField(sb, "androidSdk", in.androidSdk, true);
        appendStringField(sb, "deviceHash", in.deviceHash, true);
        appendBoolField(sb, "flagSecureActive", in.flagSecureActive, true);
        appendBoolField(sb, "screenPinned", in.screenPinned, true);
        appendOneDecimalField(sb, "tiltDeltaDeg", in.tiltDeltaDeg, true);
        appendIntField(sb, "batteryPct", in.batteryPct, true);
        appendBoolField(sb, "charging", in.charging, true);
        appendIntField(sb, "displayCount", in.displayCount, true);
        appendIntField(sb, "backgroundSwitchCount", in.backgroundSwitchCount, true);
        appendBoolField(sb, "multiWindowDetected", in.multiWindowDetected, true);
        appendBoolField(sb, "adbEnabled", in.adbEnabled, true);
        appendBoolField(sb, "emulatorDetected", in.emulatorDetected, true);
        appendStringField(sb, "issuedAt", in.issuedAt, true);
        appendStringField(sb, "nonce", in.nonce, true);
        sb.append('}');
        return sb.toString();
    }

    /**
     * Builds and signs the complete Android Companion attestation envelope JSON.
     */
    public static String buildSignedAttestationJson(AttestationInput in) {
        return buildSignedAttestationJson(in, SHARED_HMAC_SECRET);
    }

    public static String buildSignedAttestationJson(AttestationInput in, String secret) {
        String canonical = buildCanonicalJson(in);
        String signature = hmacSha256Hex(canonical, secret);

        // Append algorithm & signature cleanly inside the top-level JSON object
        StringBuilder out = new StringBuilder(canonical.length() + 112);
        out.append(canonical, 0, canonical.length() - 1);
        appendStringField(out, "algorithm", ALGORITHM, true);
        appendStringField(out, "signature", signature, true);
        out.append('}');
        return out.toString();
    }

    public static String formatOneDecimalJsonNumber(double value) {
        if (!Double.isFinite(value)) {
            return "0";
        }
        long tenths = Math.round(value * 10.0);
        if (tenths == 0L) {
            return "0";
        }
        if (tenths % 10L == 0L) {
            return Long.toString(tenths / 10L);
        }
        long abs = Math.abs(tenths);
        return (tenths < 0L ? "-" : "") + (abs / 10L) + "." + (abs % 10L);
    }

    public static void appendStringField(StringBuilder sb, String key, String value, boolean comma) {
        if (comma) sb.append(',');
        appendJsonString(sb, key);
        sb.append(':');
        appendJsonString(sb, value != null ? value : "");
    }

    public static void appendNullableStringField(StringBuilder sb, String key, String value, boolean comma) {
        if (comma) sb.append(',');
        appendJsonString(sb, key);
        sb.append(':');
        if (value == null) {
            sb.append("null");
        } else {
            appendJsonString(sb, value);
        }
    }

    public static void appendIntField(StringBuilder sb, String key, int value, boolean comma) {
        if (comma) sb.append(',');
        appendJsonString(sb, key);
        sb.append(':').append(value);
    }

    public static void appendBoolField(StringBuilder sb, String key, boolean value, boolean comma) {
        if (comma) sb.append(',');
        appendJsonString(sb, key);
        sb.append(':').append(value ? "true" : "false");
    }

    public static void appendOneDecimalField(StringBuilder sb, String key, double value, boolean comma) {
        if (comma) sb.append(',');
        appendJsonString(sb, key);
        sb.append(':').append(formatOneDecimalJsonNumber(value));
    }

    /**
     * Escapes a JSON string identically to ECMA-262 JSON.stringify (does NOT escape '/').
     */
    public static void appendJsonString(StringBuilder sb, String s) {
        sb.append('"');
        if (s != null) {
            for (int i = 0; i < s.length(); i++) {
                char c = s.charAt(i);
                switch (c) {
                    case '"':
                        sb.append("\\\"");
                        break;
                    case '\\':
                        sb.append("\\\\");
                        break;
                    case '\b':
                        sb.append("\\b");
                        break;
                    case '\f':
                        sb.append("\\f");
                        break;
                    case '\n':
                        sb.append("\\n");
                        break;
                    case '\r':
                        sb.append("\\r");
                        break;
                    case '\t':
                        sb.append("\\t");
                        break;
                    default:
                        if (c < 0x20) {
                            sb.append(String.format("\\u%04x", (int) c));
                        } else {
                            sb.append(c);
                        }
                        break;
                }
            }
        }
        sb.append('"');
    }

    private static String normalizeNullable(String raw) {
        if (raw == null) return null;
        String trimmed = raw.trim();
        return trimmed.isEmpty() ? null : trimmed;
    }

    private static String normalizePairingCode(String raw) {
        String normalized = normalizeNullable(raw);
        return normalized != null ? normalized.toUpperCase(java.util.Locale.US) : null;
    }

    private static String toHexLower(byte[] bytes) {
        char[] out = new char[bytes.length * 2];
        for (int i = 0; i < bytes.length; i++) {
            int v = bytes[i] & 0xFF;
            out[i * 2] = HEX_LOWER[v >>> 4];
            out[i * 2 + 1] = HEX_LOWER[v & 0x0F];
        }
        return new String(out);
    }
}
