package edu.southerncollege.veritasproctor;

import android.webkit.JavascriptInterface;

/**
 * Hardened WebView JavaScript bridge injected into the VeritasProctor Companion WebView
 * as `window.__VERITAS_ANDROID_COMPANION__`.
 *
 * Exposes native Android hardware telemetry, gyroscope calibration, LockTask screen pinning,
 * and HMAC-SHA256 signed hardware attestation envelopes directly to CompanionPage.jsx.
 */
public final class CompanionJsBridge {

    public interface HostActions {
        boolean requestScreenPinning();
        boolean stopScreenPinning();
        void onBaselineCalibrated();
    }

    private final HardwareSentinel sentinel;
    private final HostActions hostActions;

    public CompanionJsBridge(HardwareSentinel sentinel, HostActions hostActions) {
        this.sentinel = sentinel;
        this.hostActions = hostActions;
    }

    @JavascriptInterface
    public String getVersion() {
        return AttestationSigner.AGENT_VERSION;
    }

    @JavascriptInterface
    public String getNativeTelemetryJson() {
        return sentinel.toTelemetryJson();
    }

    @JavascriptInterface
    public String calibrateBaseline() {
        sentinel.calibrateBaseline();
        if (hostActions != null) {
            hostActions.onBaselineCalibrated();
        }
        StringBuilder sb = new StringBuilder(96);
        sb.append('{');
        AttestationSigner.appendBoolField(sb, "ok", true, false);
        AttestationSigner.appendBoolField(sb, "calibrated", sentinel.isCalibrated(), true);
        AttestationSigner.appendOneDecimalField(sb, "tiltDeltaDeg", sentinel.getTiltDeltaDeg(), true);
        sb.append('}');
        return sb.toString();
    }

    @JavascriptInterface
    public boolean requestScreenPinning() {
        if (hostActions == null) return false;
        return hostActions.requestScreenPinning();
    }

    @JavascriptInterface
    public boolean stopScreenPinning() {
        if (hostActions == null) return false;
        return hostActions.stopScreenPinning();
    }

    @JavascriptInterface
    public String getSignedAttestationJson(String sessionId, String pairingCode) {
        AttestationSigner.AttestationInput input = sentinel.toAttestationInput(sessionId, pairingCode);
        return AttestationSigner.buildSignedAttestationJson(input);
    }
}
