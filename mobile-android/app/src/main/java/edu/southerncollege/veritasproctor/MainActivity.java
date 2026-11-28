package edu.southerncollege.veritasproctor;

import android.Manifest;
import android.annotation.SuppressLint;
import android.app.Activity;
import android.content.Context;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.pm.PackageManager;
import android.content.res.Configuration;
import android.net.Uri;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.os.PowerManager;
import android.util.Log;
import android.view.KeyEvent;
import android.view.WindowManager;
import android.view.inputmethod.EditorInfo;
import android.view.inputmethod.InputMethodManager;
import android.webkit.ConsoleMessage;
import android.webkit.PermissionRequest;
import android.webkit.WebChromeClient;
import android.webkit.WebResourceError;
import android.webkit.WebResourceRequest;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.Button;
import android.widget.EditText;
import android.widget.TextView;
import android.widget.Toast;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/**
 * Main Activity for VeritasProctor Android Companion (Southern College MBA Edition).
 *
 * Security & Integrity Guarantees:
 * - Applies FLAG_SECURE (blocks screenshots & screen recording) and FLAG_KEEP_SCREEN_ON
 *   prior to inflating the view hierarchy.
 * - Holds a safely bounded partial PowerManager.WakeLock released deterministically in onDestroy.
 * - Requests CAMERA and RECORD_AUDIO permissions at runtime and auto-grants WebRTC capture
 *   strictly to the active exam server origin.
 * - Injects `window.__VERITAS_ANDROID_COMPANION__` for live native hardware telemetry,
 *   LockTask screen pinning, and HMAC-SHA256 signed hardware attestations.
 * - Emits `veritas-android-tamper` CustomEvents into the WebView on app backgrounding,
 *   multi-window transitions, gyroscope displacement, external display attach, or URL escape.
 */
public class MainActivity extends Activity
        implements HardwareSentinel.TelemetryListener, CompanionJsBridge.HostActions {

    private static final String TAG = "VeritasCompanion";
    private static final String PREFS_NAME = "veritas_proctor_companion_prefs";
    private static final String KEY_SERVER_URL = "server_url";
    private static final String DEFAULT_EMULATOR_URL = "http://10.0.2.2:3001";
    private static final String DEFAULT_CAMPUS_URL = "https://proctor.southerncollege.edu";
    private static final int REQ_MEDIA_PERMISSIONS = 8041;
    private static final long WAKE_LOCK_TIMEOUT_MS = 4L * 60L * 60L * 1000L; // 4 hours max
    private static final long TELEMETRY_UI_TICK_MS = 1000L;

    private HardwareSentinel sentinel;
    private CompanionJsBridge jsBridge;
    private PowerManager.WakeLock wakeLock;
    private final Handler uiHandler = new Handler(Looper.getMainLooper());

    private EditText inputServerUrl;
    private EditText inputPairingCode;
    private Button btnConnect;
    private Button btnCalibrateGyro;
    private Button btnPinScreen;
    private TextView statusBadge;
    private TextView telemetryPillText;
    private WebView webView;

    private volatile String activeOrigin = null;
    private volatile boolean sessionConnected = false;
    private long lastBackgroundCountMs = 0L;
    private PermissionRequest pendingWebPermissionRequest = null;

    private final Runnable telemetryUiTicker = new Runnable() {
        @Override
        public void run() {
            updateTelemetryPill();
            uiHandler.postDelayed(this, TELEMETRY_UI_TICK_MS);
        }
    };

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        // Enforce screenshot/screen-recording block & keep-screen-on BEFORE inflating views
        getWindow().addFlags(
                WindowManager.LayoutParams.FLAG_SECURE
                        | WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);

        setContentView(R.layout.activity_main);

        acquirePartialWakeLock();

        sentinel = new HardwareSentinel(this);
        sentinel.setFlagSecureActive(true);
        sentinel.setMultiWindowDetected(isInMultiWindowMode());
        sentinel.setListener(this);

        jsBridge = new CompanionJsBridge(sentinel, this);

        bindViews();
        configureWebView();
        restoreDefaultInputs();
        requestRequiredRuntimePermissions();

        if (!handleDeepLinkIntent(getIntent())) {
            loadStandbyScreen();
        }

        updateTelemetryPill();
    }

    @Override
    protected void onNewIntent(Intent intent) {
        super.onNewIntent(intent);
        setIntent(intent);
        handleDeepLinkIntent(intent);
    }

    @Override
    protected void onResume() {
        super.onResume();
        if (sentinel != null) {
            sentinel.setMultiWindowDetected(isInMultiWindowMode());
            sentinel.start();
        }
        if (webView != null) {
            webView.onResume();
        }
        uiHandler.removeCallbacks(telemetryUiTicker);
        uiHandler.post(telemetryUiTicker);
        updateTelemetryPill();
    }

    @Override
    protected void onUserLeaveHint() {
        super.onUserLeaveHint();
        recordBackgroundTamper("user_leave_hint", "Candidate left VeritasProctor Companion via Home/Recents.");
    }

    @Override
    protected void onPause() {
        super.onPause();
        uiHandler.removeCallbacks(telemetryUiTicker);
        if (!isFinishing()) {
            recordBackgroundTamper("activity_paused", "VeritasProctor Companion activity moved to background.");
        }
        if (sentinel != null) {
            sentinel.stop();
        }
        if (webView != null) {
            webView.onPause();
        }
    }

    @Override
    public void onMultiWindowModeChanged(boolean isInMultiWindowMode, Configuration newConfig) {
        super.onMultiWindowModeChanged(isInMultiWindowMode, newConfig);
        handleMultiWindowTransition(isInMultiWindowMode);
    }

    @SuppressWarnings("deprecation")
    @Override
    public void onMultiWindowModeChanged(boolean isInMultiWindowMode) {
        super.onMultiWindowModeChanged(isInMultiWindowMode);
        handleMultiWindowTransition(isInMultiWindowMode);
    }

    @Override
    protected void onDestroy() {
        uiHandler.removeCallbacks(telemetryUiTicker);
        if (pendingWebPermissionRequest != null) {
            try {
                pendingWebPermissionRequest.deny();
            } catch (Exception ignored) {
                // Ignore
            }
            pendingWebPermissionRequest = null;
        }
        if (sentinel != null) {
            sentinel.setListener(null);
            sentinel.stop();
        }
        if (webView != null) {
            try {
                webView.removeJavascriptInterface("__VERITAS_ANDROID_COMPANION__");
                webView.loadUrl("about:blank");
                webView.clearHistory();
                webView.destroy();
            } catch (Exception ignored) {
                // Ignore WebView teardown error
            }
            webView = null;
        }
        releasePartialWakeLock();
        super.onDestroy();
    }

    @Override
    public void onRequestPermissionsResult(int requestCode, String[] permissions, int[] grantResults) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults);
        if (requestCode == REQ_MEDIA_PERMISSIONS && pendingWebPermissionRequest != null) {
            PermissionRequest req = pendingWebPermissionRequest;
            pendingWebPermissionRequest = null;
            grantWebPermissionIfAllowed(req);
        }
    }

    // --- HardwareSentinel.TelemetryListener ---

    @Override
    public void onTelemetryUpdated() {
        updateTelemetryPill();
    }

    @Override
    public void onTamperDetected(String eventType, String severity, String description) {
        updateTelemetryPill();
        dispatchTamperEventToWebView(eventType, severity, description, "hardware_sentinel");
    }

    // --- CompanionJsBridge.HostActions ---

    @Override
    public boolean requestScreenPinning() {
        runOnUiThread(() -> {
            try {
                startLockTask();
                sentinel.setScreenPinnedHint(true);
                updateTelemetryPill();
            } catch (Exception e) {
                Log.w(TAG, "startLockTask unavailable: " + e.getMessage());
                Toast.makeText(
                        MainActivity.this,
                        "Screen pinning requires OS LockTask approval in Android Settings.",
                        Toast.LENGTH_SHORT).show();
            }
        });
        return true;
    }

    @Override
    public boolean stopScreenPinning() {
        runOnUiThread(() -> {
            try {
                stopLockTask();
                sentinel.setScreenPinnedHint(false);
                updateTelemetryPill();
            } catch (Exception e) {
                Log.w(TAG, "stopLockTask warning: " + e.getMessage());
            }
        });
        return true;
    }

    @Override
    public void onBaselineCalibrated() {
        runOnUiThread(() -> {
            updateTelemetryPill();
            Toast.makeText(MainActivity.this, "Gyroscope resting baseline calibrated (0.0°).", Toast.LENGTH_SHORT).show();
        });
    }

    // --- UI Binding & WebView Setup ---

    private void bindViews() {
        inputServerUrl = findViewById(R.id.inputServerUrl);
        inputPairingCode = findViewById(R.id.inputPairingCode);
        btnConnect = findViewById(R.id.btnConnect);
        btnCalibrateGyro = findViewById(R.id.btnCalibrateGyro);
        btnPinScreen = findViewById(R.id.btnPinScreen);
        statusBadge = findViewById(R.id.statusBadge);
        telemetryPillText = findViewById(R.id.telemetryPillText);
        webView = findViewById(R.id.companionWebView);

        btnConnect.setOnClickListener(v -> connectFromInputs());
        inputPairingCode.setOnEditorActionListener((v, actionId, event) -> {
            if (actionId == EditorInfo.IME_ACTION_GO
                    || (event != null && event.getKeyCode() == KeyEvent.KEYCODE_ENTER)) {
                connectFromInputs();
                return true;
            }
            return false;
        });

        btnCalibrateGyro.setOnClickListener(v -> {
            sentinel.calibrateBaseline();
            updateTelemetryPill();
            Toast.makeText(this, "Gyroscope resting baseline calibrated (0.0°).", Toast.LENGTH_SHORT).show();
            dispatchSimpleEventToWebView("veritas-android-calibrated", sentinel.toTelemetryJson());
        });

        btnPinScreen.setOnClickListener(v -> {
            if (sentinel.isScreenPinned()) {
                stopScreenPinning();
            } else {
                requestScreenPinning();
            }
        });
    }

    @SuppressLint("SetJavaScriptEnabled")
    private void configureWebView() {
        WebSettings settings = webView.getSettings();
        settings.setJavaScriptEnabled(true);
        settings.setDomStorageEnabled(true);
        settings.setMediaPlaybackRequiresUserGesture(false);
        settings.setAllowFileAccess(false);
        settings.setAllowContentAccess(false);
        settings.setSupportMultipleWindows(false);
        settings.setJavaScriptCanOpenWindowsAutomatically(false);
        settings.setMixedContentMode(WebSettings.MIXED_CONTENT_COMPATIBILITY_MODE);
        settings.setCacheMode(WebSettings.LOAD_DEFAULT);

        String baseUa = settings.getUserAgentString();
        if (baseUa == null) baseUa = "";
        settings.setUserAgentString(
                baseUa + " VeritasProctorAndroidCompanion/" + AttestationSigner.AGENT_VERSION);

        // Expose native Android sentinel & cryptographic HMAC-SHA256 attestation bridge
        webView.addJavascriptInterface(jsBridge, "__VERITAS_ANDROID_COMPANION__");

        webView.setWebChromeClient(new WebChromeClient() {
            @Override
            public void onPermissionRequest(final PermissionRequest request) {
                runOnUiThread(() -> handleWebPermissionRequest(request));
            }

            @Override
            public boolean onConsoleMessage(ConsoleMessage consoleMessage) {
                if (consoleMessage != null) {
                    Log.d(TAG, "WebView: " + consoleMessage.message());
                }
                return true;
            }
        });

        webView.setWebViewClient(new WebViewClient() {
            @Override
            public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest request) {
                if (request == null || request.getUrl() == null) return false;
                Uri target = request.getUrl();
                String scheme = target.getScheme() != null ? target.getScheme().toLowerCase(Locale.US) : "";

                if ("veritasproctor".equals(scheme)) {
                    handleDeepLinkUri(target);
                    return true;
                }

                if ("about".equals(scheme) || "data".equals(scheme)) {
                    return false;
                }

                String targetOrigin = extractOrigin(target);
                if (activeOrigin != null && targetOrigin != null && !activeOrigin.equalsIgnoreCase(targetOrigin)) {
                    dispatchTamperEventToWebView(
                            "companion_navigation_blocked",
                            "high",
                            "Blocked external navigation attempt to " + targetOrigin + ".",
                            "webview_origin_guard");
                    Toast.makeText(
                            MainActivity.this,
                            "Navigation locked to active Southern College exam server.",
                            Toast.LENGTH_SHORT).show();
                    return true;
                }
                return false;
            }

            @Override
            public void onPageFinished(WebView view, String url) {
                super.onPageFinished(view, url);
                if (url != null && (url.startsWith("http://") || url.startsWith("https://"))) {
                    sessionConnected = true;
                    statusBadge.setText(R.string.status_live);
                    dispatchSimpleEventToWebView("veritas-android-ready", sentinel.toTelemetryJson());
                }
            }

            @Override
            public void onReceivedError(WebView view, WebResourceRequest request, WebResourceError error) {
                super.onReceivedError(view, request, error);
                if (request != null && request.isForMainFrame()) {
                    sessionConnected = false;
                    statusBadge.setText(R.string.status_standby);
                }
            }
        });
    }

    private void handleWebPermissionRequest(PermissionRequest request) {
        if (request == null) return;
        Uri originUri = request.getOrigin();
        String originStr = extractOrigin(originUri);

        // Strictly authorize only the active exam server origin (or localhost/10.0.2.2)
        boolean originAllowed = (activeOrigin == null)
                || (originStr != null && activeOrigin.equalsIgnoreCase(originStr))
                || (originUri != null && ("localhost".equalsIgnoreCase(originUri.getHost())
                || "127.0.0.1".equals(originUri.getHost())
                || "10.0.2.2".equals(originUri.getHost())));

        if (!originAllowed) {
            request.deny();
            return;
        }

        if (hasCameraAndAudioPermissions()) {
            grantWebPermissionIfAllowed(request);
        } else {
            if (pendingWebPermissionRequest != null) {
                try {
                    pendingWebPermissionRequest.deny();
                } catch (Exception ignored) {
                    // Ignore
                }
            }
            pendingWebPermissionRequest = request;
            requestRequiredRuntimePermissions();
        }
    }

    private void grantWebPermissionIfAllowed(PermissionRequest request) {
        List<String> grantedResources = new ArrayList<>();
        String[] requested = request.getResources();
        if (requested != null) {
            for (String res : requested) {
                if (PermissionRequest.RESOURCE_VIDEO_CAPTURE.equals(res)
                        && checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
                    grantedResources.add(res);
                } else if (PermissionRequest.RESOURCE_AUDIO_CAPTURE.equals(res)
                        && checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) {
                    grantedResources.add(res);
                }
            }
        }
        if (!grantedResources.isEmpty()) {
            request.grant(grantedResources.toArray(new String[0]));
        } else {
            request.deny();
        }
    }

    // --- Connection & Deep-Link Handling ---

    private void restoreDefaultInputs() {
        SharedPreferences prefs = getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE);
        String savedUrl = prefs.getString(KEY_SERVER_URL, "");
        if (savedUrl == null || savedUrl.trim().isEmpty()) {
            savedUrl = sentinel.isEmulatorDetected() ? DEFAULT_EMULATOR_URL : DEFAULT_CAMPUS_URL;
        }
        inputServerUrl.setText(savedUrl);
    }

    private boolean handleDeepLinkIntent(Intent intent) {
        if (intent == null) return false;
        Uri data = intent.getData();
        if (data == null) return false;
        return handleDeepLinkUri(data);
    }

    private boolean handleDeepLinkUri(Uri uri) {
        if (uri == null) return false;
        String scheme = uri.getScheme();
        String host = uri.getHost();
        if (!"veritasproctor".equalsIgnoreCase(scheme) || !"companion".equalsIgnoreCase(host)) {
            return false;
        }

        String serverParam = uri.getQueryParameter("server");
        if (serverParam == null || serverParam.trim().isEmpty()) {
            serverParam = uri.getQueryParameter("url");
        }
        String codeParam = uri.getQueryParameter("code");
        if ((codeParam == null || codeParam.trim().isEmpty()) && uri.getPath() != null) {
            String pathTrim = uri.getPath().replaceAll("^/+|/+$", "");
            if (!pathTrim.isEmpty()) {
                codeParam = pathTrim;
            }
        }

        if (serverParam != null && !serverParam.trim().isEmpty()) {
            inputServerUrl.setText(serverParam.trim());
        }
        if (codeParam != null && !codeParam.trim().isEmpty()) {
            inputPairingCode.setText(codeParam.trim().toUpperCase(Locale.US));
        }

        connectToCompanion(
                inputServerUrl.getText().toString(),
                inputPairingCode.getText().toString());
        return true;
    }

    private void connectFromInputs() {
        hideSoftKeyboard();
        connectToCompanion(
                inputServerUrl.getText().toString(),
                inputPairingCode.getText().toString());
    }

    private void connectToCompanion(String rawServerUrl, String rawPairingCode) {
        String server = normalizeServerUrl(rawServerUrl);
        if (server == null) {
            Toast.makeText(this, "Enter a valid VeritasProctor server URL.", Toast.LENGTH_SHORT).show();
            return;
        }

        String code = rawPairingCode == null
                ? ""
                : rawPairingCode.trim().toUpperCase(Locale.US).replaceAll("[^A-Z0-9]", "");

        inputServerUrl.setText(server);
        inputPairingCode.setText(code);

        getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
                .edit()
                .putString(KEY_SERVER_URL, server)
                .apply();

        Uri parsed = Uri.parse(server);
        activeOrigin = extractOrigin(parsed);

        String targetUrl = code.isEmpty()
                ? server + "/companion"
                : server + "/companion/" + Uri.encode(code);

        statusBadge.setText(R.string.status_live);
        sessionConnected = true;
        sentinel.calibrateBaseline();
        webView.loadUrl(targetUrl);
    }

    private void loadStandbyScreen() {
        String html = "<!doctype html><html><head><meta charset='utf-8'/>"
                + "<meta name='viewport' content='width=device-width,initial-scale=1'/>"
                + "<style>"
                + "body{margin:0;padding:24px 18px;font-family:sans-serif;background:#F7F5F0;color:#0F2342;}"
                + ".card{background:#FFFFFF;border:1px solid #D9D2C5;border-radius:12px;padding:18px;box-shadow:0 2px 8px rgba(15,35,66,0.06);}"
                + ".eyebrow{font-size:11px;font-weight:700;letter-spacing:0.08em;text-transform:uppercase;color:#A97C28;}"
                + "h1{margin:6px 0 8px;font-size:20px;color:#0F2342;}"
                + "p{margin:0 0 12px;font-size:13.5px;line-height:1.5;color:#334766;}"
                + ".list{margin:12px 0 0;padding:0;list-style:none;}"
                + ".list li{padding:8px 10px;margin-bottom:6px;background:#F7F5F0;border-left:3px solid #16794B;border-radius:6px;font-size:12.5px;}"
                + ".hint{margin-top:14px;padding:10px 12px;background:#0F2342;color:#F7F5F0;border-radius:8px;font-family:monospace;font-size:11.5px;}"
                + "</style></head><body>"
                + "<div class='card'>"
                + "<div class='eyebrow'>Southern College School of Business · MBA Proctoring</div>"
                + "<h1>Peripheral Sentinel Ready</h1>"
                + "<p>Enter your campus VeritasProctor server URL and 6-character exam pairing code above, or scan the ExamRoom QR deep-link to begin 360° side-angle monitoring.</p>"
                + "<ul class='list'>"
                + "<li><strong>FLAG_SECURE Active:</strong> Screenshots and screen capture blocked at OS window level.</li>"
                + "<li><strong>Hardware Gyroscope Guard:</strong> Continuous pitch/roll/azimuth tilt & shake detection armed.</li>"
                + "<li><strong>Cryptographic Attestation:</strong> Native HMAC-SHA256 bridge injected at <code>window.__VERITAS_ANDROID_COMPANION__</code>.</li>"
                + "</ul>"
                + "<div class='hint'>Deep-link format:<br/>veritasproctor://companion?server=https://exam.southerncollege.edu&amp;code=ABCDEF</div>"
                + "</div></body></html>";
        webView.loadDataWithBaseURL("https://companion.local/", html, "text/html", "utf-8", null);
    }

    // --- Tamper & Lifecycle Helpers ---

    private void recordBackgroundTamper(String reason, String description) {
        long now = System.currentTimeMillis();
        if (now - lastBackgroundCountMs > 1200L) {
            lastBackgroundCountMs = now;
            sentinel.incrementBackgroundSwitchCount();
        }
        dispatchTamperEventToWebView("companion_app_backgrounded", "critical", description, reason);
    }

    private void handleMultiWindowTransition(boolean isInMultiWindowMode) {
        if (sentinel != null) {
            sentinel.setMultiWindowDetected(isInMultiWindowMode);
        }
        if (isInMultiWindowMode) {
            dispatchTamperEventToWebView(
                    "companion_multi_window",
                    "high",
                    "Android split-screen / multi-window mode detected during companion monitoring.",
                    "multi_window_mode");
        }
        updateTelemetryPill();
    }

    private void dispatchTamperEventToWebView(
            String eventType, String severity, String description, String reason) {
        StringBuilder detail = new StringBuilder(384);
        detail.append('{');
        AttestationSigner.appendStringField(detail, "type", eventType, false);
        AttestationSigner.appendStringField(detail, "eventType", eventType, true);
        AttestationSigner.appendStringField(detail, "severity", severity, true);
        AttestationSigner.appendStringField(detail, "reason", reason, true);
        AttestationSigner.appendStringField(detail, "description", description, true);
        AttestationSigner.appendIntField(detail, "backgroundSwitchCount", sentinel.getBackgroundSwitchCount(), true);
        AttestationSigner.appendBoolField(detail, "multiWindowDetected", sentinel.isMultiWindowDetected(), true);
        AttestationSigner.appendOneDecimalField(detail, "tiltDeltaDeg", sentinel.getTiltDeltaDeg(), true);
        AttestationSigner.appendIntField(detail, "displayCount", sentinel.getDisplayCount(), true);
        AttestationSigner.appendStringField(detail, "timestamp", AttestationSigner.nowIsoUtc(), true);
        detail.append('}');

        dispatchSimpleEventToWebView("veritas-android-tamper", detail.toString());
    }

    private void dispatchSimpleEventToWebView(final String eventName, final String jsonPayload) {
        if (webView == null) return;
        final String js = "try{window.dispatchEvent(new CustomEvent('"
                + eventName
                + "',{detail:"
                + jsonPayload
                + "}));}catch(e){}";
        runOnUiThread(() -> {
            if (webView != null) {
                try {
                    webView.evaluateJavascript(js, null);
                } catch (Exception ignored) {
                    // WebView may be detached during lifecycle teardown
                }
            }
        });
    }

    private void updateTelemetryPill() {
        if (sentinel == null || telemetryPillText == null) return;
        boolean pinned = sentinel.isScreenPinned();
        String chargeGlyph = sentinel.isCharging() ? "⚡" : "";
        String pill = String.format(
                Locale.US,
                "FLAG_SECURE · Tilt %.1f° · Bat %d%%%s · LockTask %s · Disp %d",
                sentinel.getTiltDeltaDeg(),
                sentinel.getBatteryPct(),
                chargeGlyph,
                pinned ? "ON" : "OFF",
                sentinel.getDisplayCount());

        telemetryPillText.setText(pill);
        telemetryPillText.setBackgroundResource(
                sentinel.hasActiveAlert()
                        ? R.drawable.bg_telemetry_pill_alert
                        : R.drawable.bg_telemetry_pill_ok);

        if (btnPinScreen != null) {
            btnPinScreen.setText(pinned ? R.string.btn_unpin_screen : R.string.btn_pin_screen);
        }
        if (statusBadge != null && !sessionConnected) {
            statusBadge.setText(R.string.status_standby);
        }
    }

    // --- WakeLock & Runtime Permissions ---

    private void acquirePartialWakeLock() {
        try {
            PowerManager pm = (PowerManager) getSystemService(Context.POWER_SERVICE);
            if (pm != null) {
                wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "VeritasProctor:CompanionWakeLock");
                wakeLock.setReferenceCounted(false);
                if (!wakeLock.isHeld()) {
                    wakeLock.acquire(WAKE_LOCK_TIMEOUT_MS);
                }
            }
        } catch (Exception e) {
            Log.w(TAG, "Unable to acquire partial WakeLock: " + e.getMessage());
        }
    }

    private void releasePartialWakeLock() {
        if (wakeLock != null) {
            try {
                if (wakeLock.isHeld()) {
                    wakeLock.release();
                }
            } catch (Exception ignored) {
                // Ignore double-release
            }
            wakeLock = null;
        }
    }

    private boolean hasCameraAndAudioPermissions() {
        return checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED
                && checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED;
    }

    private void requestRequiredRuntimePermissions() {
        List<String> missing = new ArrayList<>();
        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            missing.add(Manifest.permission.CAMERA);
        }
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            missing.add(Manifest.permission.RECORD_AUDIO);
        }
        if (!missing.isEmpty()) {
            requestPermissions(missing.toArray(new String[0]), REQ_MEDIA_PERMISSIONS);
        }
    }

    private void hideSoftKeyboard() {
        try {
            InputMethodManager imm = (InputMethodManager) getSystemService(Context.INPUT_METHOD_SERVICE);
            if (imm != null && getCurrentFocus() != null) {
                imm.hideSoftInputFromWindow(getCurrentFocus().getWindowToken(), 0);
            }
        } catch (Exception ignored) {
            // Ignore
        }
    }

    private static String normalizeServerUrl(String raw) {
        if (raw == null) return null;
        String trimmed = raw.trim();
        if (trimmed.isEmpty()) return null;
        if (!trimmed.startsWith("http://") && !trimmed.startsWith("https://")) {
            trimmed = "https://" + trimmed;
        }
        while (trimmed.endsWith("/")) {
            trimmed = trimmed.substring(0, trimmed.length() - 1);
        }
        Uri uri = Uri.parse(trimmed);
        if (uri.getHost() == null || uri.getHost().trim().isEmpty()) {
            return null;
        }
        return trimmed;
    }

    private static String extractOrigin(Uri uri) {
        if (uri == null || uri.getScheme() == null || uri.getHost() == null) return null;
        int port = uri.getPort();
        if (port > 0) {
            return uri.getScheme().toLowerCase(Locale.US) + "://" + uri.getHost().toLowerCase(Locale.US) + ":" + port;
        }
        return uri.getScheme().toLowerCase(Locale.US) + "://" + uri.getHost().toLowerCase(Locale.US);
    }
}
