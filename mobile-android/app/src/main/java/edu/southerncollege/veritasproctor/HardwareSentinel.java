package edu.southerncollege.veritasproctor;

import android.app.ActivityManager;
import android.content.BroadcastReceiver;
import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.hardware.Sensor;
import android.hardware.SensorEvent;
import android.hardware.SensorEventListener;
import android.hardware.SensorManager;
import android.hardware.display.DisplayManager;
import android.os.BatteryManager;
import android.os.Build;
import android.os.Handler;
import android.os.Looper;
import android.provider.Settings;
import android.view.Display;
import java.util.Locale;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Native Android Hardware Sentinel for VeritasProctor Companion.
 *
 * Continuously monitors:
 * - Orientation & angular tilt deviation (TYPE_ROTATION_VECTOR with TYPE_ACCELEROMETER +
 *   TYPE_MAGNETIC_FIELD fallback) relative to a calibrated resting baseline
 * - Linear acceleration shake magnitude (TYPE_LINEAR_ACCELERATION or high-pass accelerometer)
 * - Battery level, charging state, and low-battery (<20% unplugged) warning
 * - Connected display enumeration via DisplayManager (detecting Miracast / external monitors)
 * - Developer/ADB debugging state (Settings.Global.ADB_ENABLED)
 * - Emulator fingerprint/model heuristics
 * - Runtime tamper counters (backgroundSwitchCount, multiWindowDetected, flagSecureActive, screenPinned)
 */
public final class HardwareSentinel implements SensorEventListener {

    public static final double TILT_TAMPER_THRESHOLD_DEG = 18.0;
    public static final double SHAKE_TAMPER_THRESHOLD_MS2 = 3.5;

    public interface TelemetryListener {
        void onTelemetryUpdated();
        void onTamperDetected(String eventType, String severity, String description);
    }

    private final Context appContext;
    private final SensorManager sensorManager;
    private final DisplayManager displayManager;
    private final BatteryManager batteryManager;
    private final ActivityManager activityManager;
    private final Handler mainHandler = new Handler(Looper.getMainLooper());
    private final String deviceHash;

    private TelemetryListener listener;
    private boolean started = false;

    // Sensor fusion buffers (synchronized on sensorLock)
    private final Object sensorLock = new Object();
    private final float[] rotationMatrix = new float[9];
    private final float[] orientationAngles = new float[3];
    private final float[] lastAccel = new float[3];
    private final float[] lastMagnet = new float[3];
    private final float[] gravityFilter = new float[3];
    private boolean hasAccel = false;
    private boolean hasMagnet = false;
    private boolean hasGravityInit = false;
    private boolean usingRotationVector = false;
    private boolean hasLinearAccelSensor = false;

    private volatile String sensorSource = "none";
    private volatile boolean hasOrientationReading = false;
    private volatile boolean calibrated = false;
    private volatile double baselineAzimuthDeg = 0.0;
    private volatile double baselinePitchDeg = 0.0;
    private volatile double baselineRollDeg = 0.0;

    private volatile double azimuthDeg = 0.0;
    private volatile double pitchDeg = 0.0;
    private volatile double rollDeg = 0.0;
    private volatile double tiltDeltaDeg = 0.0;
    private volatile double shakeMagnitude = 0.0;
    private volatile boolean phoneMoved = false;

    // Battery & display state
    private volatile int batteryPct = 100;
    private volatile boolean charging = false;
    private volatile boolean lowBatteryWarning = false;
    private volatile int displayCount = 1;
    private volatile boolean adbEnabled = false;
    private volatile boolean emulatorDetected = false;

    // Tamper & OS lockdown telemetry
    private final AtomicInteger backgroundSwitchCount = new AtomicInteger(0);
    private volatile boolean multiWindowDetected = false;
    private volatile boolean flagSecureActive = true;
    private volatile boolean screenPinned = false;

    // Cooldown timestamps for sensor-driven tamper alerts
    private volatile long lastTiltAlertMs = 0L;
    private volatile long lastDisplayAlertMs = 0L;
    private volatile boolean lowBatteryAlertSent = false;

    private final BroadcastReceiver batteryReceiver = new BroadcastReceiver() {
        @Override
        public void onReceive(Context context, Intent intent) {
            if (intent != null) {
                parseBatteryIntent(intent);
                notifyTelemetryUpdated();
            }
        }
    };

    private final DisplayManager.DisplayListener displayListener = new DisplayManager.DisplayListener() {
        @Override
        public void onDisplayAdded(int displayId) {
            refreshDisplays(true);
        }

        @Override
        public void onDisplayRemoved(int displayId) {
            refreshDisplays(false);
        }

        @Override
        public void onDisplayChanged(int displayId) {
            refreshDisplays(false);
        }
    };

    public HardwareSentinel(Context context) {
        this.appContext = context.getApplicationContext();
        this.sensorManager = (SensorManager) appContext.getSystemService(Context.SENSOR_SERVICE);
        this.displayManager = (DisplayManager) appContext.getSystemService(Context.DISPLAY_SERVICE);
        this.batteryManager = (BatteryManager) appContext.getSystemService(Context.BATTERY_SERVICE);
        this.activityManager = (ActivityManager) appContext.getSystemService(Context.ACTIVITY_SERVICE);

        this.emulatorDetected = detectEmulator();
        this.adbEnabled = readAdbEnabled();
        this.deviceHash = computeDeviceHash();

        refreshBatterySnapshot();
        refreshDisplays(false);
        refreshLockTaskState();
    }

    public void setListener(TelemetryListener listener) {
        this.listener = listener;
    }

    public void start() {
        if (started) {
            refreshSnapshot();
            return;
        }
        started = true;

        registerSensors();
        registerBatteryReceiver();
        if (displayManager != null) {
            try {
                displayManager.registerDisplayListener(displayListener, mainHandler);
            } catch (Exception ignored) {
                // Ignore display listener errors on restricted builds
            }
        }
        refreshSnapshot();
    }

    public void stop() {
        if (!started) return;
        started = false;

        if (sensorManager != null) {
            try {
                sensorManager.unregisterListener(this);
            } catch (Exception ignored) {
                // Ignore
            }
        }
        try {
            appContext.unregisterReceiver(batteryReceiver);
        } catch (Exception ignored) {
            // Receiver may not have been registered
        }
        if (displayManager != null) {
            try {
                displayManager.unregisterDisplayListener(displayListener);
            } catch (Exception ignored) {
                // Ignore
            }
        }
    }

    public void refreshSnapshot() {
        this.adbEnabled = readAdbEnabled();
        refreshBatterySnapshot();
        refreshDisplays(false);
        refreshLockTaskState();
        notifyTelemetryUpdated();
    }

    /**
     * Captures the device's current orientation as the resting desk baseline (0.0 deg).
     */
    public void calibrateBaseline() {
        synchronized (sensorLock) {
            if (hasOrientationReading) {
                baselineAzimuthDeg = azimuthDeg;
                baselinePitchDeg = pitchDeg;
                baselineRollDeg = rollDeg;
                calibrated = true;
            } else {
                // Will auto-lock on the first incoming sensor frame
                calibrated = false;
            }
            tiltDeltaDeg = 0.0;
            shakeMagnitude = 0.0;
            phoneMoved = false;
        }
        notifyTelemetryUpdated();
    }

    public int incrementBackgroundSwitchCount() {
        int next = backgroundSwitchCount.incrementAndGet();
        notifyTelemetryUpdated();
        return next;
    }

    public void setMultiWindowDetected(boolean detected) {
        this.multiWindowDetected = detected;
        notifyTelemetryUpdated();
    }

    public void setFlagSecureActive(boolean active) {
        this.flagSecureActive = active;
        notifyTelemetryUpdated();
    }

    public void setScreenPinnedHint(boolean pinned) {
        this.screenPinned = pinned;
        notifyTelemetryUpdated();
    }

    public boolean refreshLockTaskState() {
        boolean pinned = this.screenPinned;
        if (activityManager != null) {
            try {
                int state = activityManager.getLockTaskModeState();
                pinned = (state != ActivityManager.LOCK_TASK_MODE_NONE);
            } catch (Exception ignored) {
                // Keep previous hint if OEM restricts query
            }
        }
        this.screenPinned = pinned;
        return pinned;
    }

    // --- SensorEventListener ---

    @Override
    public void onSensorChanged(SensorEvent event) {
        if (event == null || event.sensor == null || event.values == null) return;

        int type = event.sensor.getType();
        if (type == Sensor.TYPE_ROTATION_VECTOR) {
            synchronized (sensorLock) {
                SensorManager.getRotationMatrixFromVector(rotationMatrix, event.values);
                SensorManager.getOrientation(rotationMatrix, orientationAngles);
                applyOrientationAnglesLocked(orientationAngles);
            }
        } else if (type == Sensor.TYPE_ACCELEROMETER) {
            synchronized (sensorLock) {
                System.arraycopy(event.values, 0, lastAccel, 0, Math.min(3, event.values.length));
                hasAccel = true;

                // High-pass gravity isolation for shake magnitude when no linear accel sensor exists
                if (!hasLinearAccelSensor) {
                    final float alpha = 0.8f;
                    if (!hasGravityInit) {
                        gravityFilter[0] = lastAccel[0];
                        gravityFilter[1] = lastAccel[1];
                        gravityFilter[2] = lastAccel[2];
                        hasGravityInit = true;
                    } else {
                        gravityFilter[0] = alpha * gravityFilter[0] + (1f - alpha) * lastAccel[0];
                        gravityFilter[1] = alpha * gravityFilter[1] + (1f - alpha) * lastAccel[1];
                        gravityFilter[2] = alpha * gravityFilter[2] + (1f - alpha) * lastAccel[2];
                    }
                    double lx = lastAccel[0] - gravityFilter[0];
                    double ly = lastAccel[1] - gravityFilter[1];
                    double lz = lastAccel[2] - gravityFilter[2];
                    updateShakeLocked(Math.sqrt(lx * lx + ly * ly + lz * lz));
                }

                if (!usingRotationVector && hasMagnet) {
                    if (SensorManager.getRotationMatrix(rotationMatrix, null, lastAccel, lastMagnet)) {
                        SensorManager.getOrientation(rotationMatrix, orientationAngles);
                        applyOrientationAnglesLocked(orientationAngles);
                    }
                } else if (!usingRotationVector && !hasMagnet) {
                    // Tilt fallback from accelerometer gravity vector alone (emulators without magnetometer)
                    double ax = lastAccel[0];
                    double ay = lastAccel[1];
                    double az = lastAccel[2];
                    double pitch = Math.toDegrees(Math.atan2(-ax, Math.sqrt(ay * ay + az * az)));
                    double roll = Math.toDegrees(Math.atan2(ay, az));
                    applyDegOrientationLocked(0.0, pitch, roll);
                }
            }
        } else if (type == Sensor.TYPE_MAGNETIC_FIELD) {
            synchronized (sensorLock) {
                System.arraycopy(event.values, 0, lastMagnet, 0, Math.min(3, event.values.length));
                hasMagnet = true;
                if (!usingRotationVector && hasAccel) {
                    if (SensorManager.getRotationMatrix(rotationMatrix, null, lastAccel, lastMagnet)) {
                        SensorManager.getOrientation(rotationMatrix, orientationAngles);
                        applyOrientationAnglesLocked(orientationAngles);
                    }
                }
            }
        } else if (type == Sensor.TYPE_LINEAR_ACCELERATION) {
            synchronized (sensorLock) {
                double lx = event.values.length > 0 ? event.values[0] : 0.0;
                double ly = event.values.length > 1 ? event.values[1] : 0.0;
                double lz = event.values.length > 2 ? event.values[2] : 0.0;
                updateShakeLocked(Math.sqrt(lx * lx + ly * ly + lz * lz));
            }
        }
    }

    @Override
    public void onAccuracyChanged(Sensor sensor, int accuracy) {
        // No action required
    }

    private void applyOrientationAnglesLocked(float[] rad) {
        double az = Math.toDegrees(rad[0]);
        double pi = Math.toDegrees(rad[1]);
        double ro = Math.toDegrees(rad[2]);
        applyDegOrientationLocked(az, pi, ro);
    }

    private void applyDegOrientationLocked(double az, double pi, double ro) {
        azimuthDeg = az;
        pitchDeg = pi;
        rollDeg = ro;
        hasOrientationReading = true;

        if (!calibrated) {
            baselineAzimuthDeg = az;
            baselinePitchDeg = pi;
            baselineRollDeg = ro;
            calibrated = true;
            tiltDeltaDeg = 0.0;
            phoneMoved = false;
            return;
        }

        double dPitch = angularDeltaDeg(pi, baselinePitchDeg);
        double dRoll = angularDeltaDeg(ro, baselineRollDeg);
        double dAzimuth = angularDeltaDeg(az, baselineAzimuthDeg);

        double planarTilt = Math.sqrt(dPitch * dPitch + dRoll * dRoll);
        double combined = Math.max(planarTilt, dAzimuth * 0.65);
        tiltDeltaDeg = Math.round(combined * 10.0) / 10.0;

        boolean movedNow = (tiltDeltaDeg > TILT_TAMPER_THRESHOLD_DEG)
                || (shakeMagnitude > SHAKE_TAMPER_THRESHOLD_MS2);
        phoneMoved = movedNow;

        if (movedNow) {
            long now = System.currentTimeMillis();
            if (now - lastTiltAlertMs > 5000L) {
                lastTiltAlertMs = now;
                final double deltaCopy = tiltDeltaDeg;
                final double shakeCopy = shakeMagnitude;
                notifyTamper(
                        "companion_phone_moved",
                        "high",
                        String.format(
                                Locale.US,
                                "Android hardware gyroscope detected phone movement (tilt %.1f deg, shake %.1f m/s^2).",
                                deltaCopy,
                                shakeCopy));
            }
        }
    }

    private void updateShakeLocked(double rawMag) {
        // Smooth exponential decay so brief jolts stay visible for telemetry sampling
        double decayed = Math.max(rawMag, shakeMagnitude * 0.82);
        shakeMagnitude = Math.round(decayed * 10.0) / 10.0;
    }

    private static double angularDeltaDeg(double a, double b) {
        double diff = Math.abs(a - b) % 360.0;
        return diff > 180.0 ? 360.0 - diff : diff;
    }

    // --- Sensor, Battery & Display registration ---

    private void registerSensors() {
        if (sensorManager == null) {
            sensorSource = "unavailable";
            return;
        }

        Sensor rotVec = sensorManager.getDefaultSensor(Sensor.TYPE_ROTATION_VECTOR);
        Sensor accel = sensorManager.getDefaultSensor(Sensor.TYPE_ACCELEROMETER);
        Sensor magnet = sensorManager.getDefaultSensor(Sensor.TYPE_MAGNETIC_FIELD);
        Sensor linearAccel = sensorManager.getDefaultSensor(Sensor.TYPE_LINEAR_ACCELERATION);

        if (rotVec != null) {
            usingRotationVector = true;
            sensorSource = "rotation_vector";
            sensorManager.registerListener(this, rotVec, SensorManager.SENSOR_DELAY_UI);
        } else {
            usingRotationVector = false;
            if (accel != null && magnet != null) {
                sensorSource = "accelerometer+magnetometer";
                sensorManager.registerListener(this, accel, SensorManager.SENSOR_DELAY_UI);
                sensorManager.registerListener(this, magnet, SensorManager.SENSOR_DELAY_UI);
            } else if (accel != null) {
                sensorSource = "accelerometer";
                sensorManager.registerListener(this, accel, SensorManager.SENSOR_DELAY_UI);
            } else {
                sensorSource = "unavailable";
            }
        }

        if (linearAccel != null) {
            hasLinearAccelSensor = true;
            sensorManager.registerListener(this, linearAccel, SensorManager.SENSOR_DELAY_UI);
        } else if (usingRotationVector && accel != null) {
            hasLinearAccelSensor = false;
            sensorManager.registerListener(this, accel, SensorManager.SENSOR_DELAY_UI);
        }
    }

    private void registerBatteryReceiver() {
        try {
            IntentFilter filter = new IntentFilter(Intent.ACTION_BATTERY_CHANGED);
            Intent sticky = appContext.registerReceiver(batteryReceiver, filter);
            if (sticky != null) {
                parseBatteryIntent(sticky);
            }
        } catch (Exception ignored) {
            refreshBatterySnapshot();
        }
    }

    private void refreshBatterySnapshot() {
        try {
            Intent sticky = appContext.registerReceiver(null, new IntentFilter(Intent.ACTION_BATTERY_CHANGED));
            if (sticky != null) {
                parseBatteryIntent(sticky);
                return;
            }
        } catch (Exception ignored) {
            // Fall through to BatteryManager property
        }

        if (batteryManager != null) {
            try {
                int cap = batteryManager.getIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY);
                if (cap >= 0 && cap <= 100) {
                    batteryPct = cap;
                }
                charging = batteryManager.isCharging();
                lowBatteryWarning = (batteryPct >= 0 && batteryPct < 20 && !charging);
            } catch (Exception ignored) {
                // Keep defaults
            }
        }
    }

    private void parseBatteryIntent(Intent intent) {
        int level = intent.getIntExtra(BatteryManager.EXTRA_LEVEL, -1);
        int scale = intent.getIntExtra(BatteryManager.EXTRA_SCALE, -1);
        if (level >= 0 && scale > 0) {
            batteryPct = Math.max(0, Math.min(100, Math.round((level * 100f) / scale)));
        }
        int status = intent.getIntExtra(BatteryManager.EXTRA_STATUS, -1);
        int plugged = intent.getIntExtra(BatteryManager.EXTRA_PLUGGED, 0);
        charging = (status == BatteryManager.BATTERY_STATUS_CHARGING)
                || (status == BatteryManager.BATTERY_STATUS_FULL)
                || (plugged != 0);
        lowBatteryWarning = (batteryPct >= 0 && batteryPct < 20 && !charging);

        if (lowBatteryWarning && !lowBatteryAlertSent) {
            lowBatteryAlertSent = true;
            notifyTamper(
                    "companion_low_battery",
                    "medium",
                    "Android companion battery is low (" + batteryPct + "%, unplugged). Connect charger.");
        } else if (!lowBatteryWarning) {
            lowBatteryAlertSent = false;
        }
    }

    private void refreshDisplays(boolean emitIfMulti) {
        int count = 1;
        if (displayManager != null) {
            try {
                Display[] displays = displayManager.getDisplays();
                if (displays != null && displays.length > 0) {
                    count = displays.length;
                }
            } catch (Exception ignored) {
                count = 1;
            }
        }
        this.displayCount = Math.max(1, count);

        if (emitIfMulti && this.displayCount > 1) {
            long now = System.currentTimeMillis();
            if (now - lastDisplayAlertMs > 4000L) {
                lastDisplayAlertMs = now;
                notifyTamper(
                        "companion_external_display",
                        "critical",
                        "External or wireless presentation display detected (" + this.displayCount + " active displays).");
            }
        }
        notifyTelemetryUpdated();
    }

    private boolean readAdbEnabled() {
        try {
            return Settings.Global.getInt(appContext.getContentResolver(), Settings.Global.ADB_ENABLED, 0) == 1;
        } catch (Exception ignored) {
            return false;
        }
    }

    private boolean detectEmulator() {
        String fingerprint = safeLower(Build.FINGERPRINT);
        String model = safeLower(Build.MODEL);
        String manufacturer = safeLower(Build.MANUFACTURER);
        String brand = safeLower(Build.BRAND);
        String device = safeLower(Build.DEVICE);
        String product = safeLower(Build.PRODUCT);
        String hardware = safeLower(Build.HARDWARE);

        return fingerprint.startsWith("generic")
                || fingerprint.startsWith("unknown")
                || fingerprint.contains("vbox")
                || fingerprint.contains("test-keys") && product.contains("sdk")
                || model.contains("google_sdk")
                || model.contains("emulator")
                || model.contains("android sdk built for")
                || manufacturer.contains("genymotion")
                || hardware.contains("goldfish")
                || hardware.contains("ranchu")
                || product.contains("sdk_gphone")
                || product.contains("emulator")
                || (brand.startsWith("generic") && device.startsWith("generic"));
    }

    private String computeDeviceHash() {
        String androidId = "";
        try {
            String raw = Settings.Secure.getString(appContext.getContentResolver(), Settings.Secure.ANDROID_ID);
            if (raw != null) androidId = raw;
        } catch (Exception ignored) {
            // Ignore restricted ID access
        }
        String material = Build.MANUFACTURER + "|"
                + Build.MODEL + "|"
                + Build.BRAND + "|"
                + Build.DEVICE + "|"
                + Build.FINGERPRINT + "|"
                + androidId;
        return AttestationSigner.computeDeviceHash(material);
    }

    private static String safeLower(String s) {
        return s == null ? "" : s.toLowerCase(Locale.US);
    }

    private void notifyTelemetryUpdated() {
        final TelemetryListener cb = this.listener;
        if (cb != null) {
            mainHandler.post(cb::onTelemetryUpdated);
        }
    }

    private void notifyTamper(final String type, final String severity, final String description) {
        final TelemetryListener cb = this.listener;
        if (cb != null) {
            mainHandler.post(() -> cb.onTamperDetected(type, severity, description));
        }
    }

    // --- Accessors & JSON Serialization ---

    public int getAndroidSdk() {
        return Build.VERSION.SDK_INT;
    }

    public String getDeviceHash() {
        return deviceHash;
    }

    public boolean isFlagSecureActive() {
        return flagSecureActive;
    }

    public boolean isScreenPinned() {
        return refreshLockTaskState();
    }

    public boolean isCalibrated() {
        return calibrated;
    }

    public double getTiltDeltaDeg() {
        return tiltDeltaDeg;
    }

    public double getShakeMagnitude() {
        return shakeMagnitude;
    }

    public boolean isPhoneMoved() {
        return phoneMoved;
    }

    public int getBatteryPct() {
        return batteryPct;
    }

    public boolean isCharging() {
        return charging;
    }

    public boolean isLowBatteryWarning() {
        return lowBatteryWarning;
    }

    public int getDisplayCount() {
        return displayCount;
    }

    public int getBackgroundSwitchCount() {
        return backgroundSwitchCount.get();
    }

    public boolean isMultiWindowDetected() {
        return multiWindowDetected;
    }

    public boolean isAdbEnabled() {
        return adbEnabled;
    }

    public boolean isEmulatorDetected() {
        return emulatorDetected;
    }

    public boolean hasActiveAlert() {
        return phoneMoved || lowBatteryWarning || displayCount > 1 || multiWindowDetected;
    }

    public AttestationSigner.AttestationInput toAttestationInput(String sessionId, String pairingCode) {
        refreshLockTaskState();
        this.adbEnabled = readAdbEnabled();
        return new AttestationSigner.AttestationInput(
                sessionId,
                pairingCode,
                Build.VERSION.SDK_INT,
                deviceHash,
                flagSecureActive,
                screenPinned,
                tiltDeltaDeg,
                batteryPct,
                charging,
                displayCount,
                backgroundSwitchCount.get(),
                multiWindowDetected,
                adbEnabled,
                emulatorDetected,
                AttestationSigner.nowIsoUtc(),
                AttestationSigner.generateNonceHex(12));
    }

    /**
     * Serializes the live hardware sentinel telemetry snapshot to JSON.
     */
    public String toTelemetryJson() {
        refreshLockTaskState();
        this.adbEnabled = readAdbEnabled();
        StringBuilder sb = new StringBuilder(640);
        sb.append('{');
        AttestationSigner.appendStringField(sb, "agentName", AttestationSigner.AGENT_NAME, false);
        AttestationSigner.appendStringField(sb, "agentVersion", AttestationSigner.AGENT_VERSION, true);
        AttestationSigner.appendStringField(sb, "institution", AttestationSigner.INSTITUTION, true);
        AttestationSigner.appendStringField(sb, "packageName", AttestationSigner.PACKAGE_NAME, true);
        AttestationSigner.appendIntField(sb, "androidSdk", Build.VERSION.SDK_INT, true);
        AttestationSigner.appendStringField(sb, "deviceHash", deviceHash, true);
        AttestationSigner.appendBoolField(sb, "flagSecureActive", flagSecureActive, true);
        AttestationSigner.appendBoolField(sb, "screenPinned", screenPinned, true);
        AttestationSigner.appendBoolField(sb, "calibrated", calibrated, true);
        AttestationSigner.appendOneDecimalField(sb, "pitchDeg", pitchDeg, true);
        AttestationSigner.appendOneDecimalField(sb, "rollDeg", rollDeg, true);
        AttestationSigner.appendOneDecimalField(sb, "azimuthDeg", azimuthDeg, true);
        AttestationSigner.appendOneDecimalField(sb, "tiltDeltaDeg", tiltDeltaDeg, true);
        AttestationSigner.appendOneDecimalField(sb, "shakeMagnitude", shakeMagnitude, true);
        AttestationSigner.appendBoolField(sb, "phoneMoved", phoneMoved, true);
        AttestationSigner.appendIntField(sb, "batteryPct", batteryPct, true);
        AttestationSigner.appendBoolField(sb, "charging", charging, true);
        AttestationSigner.appendBoolField(sb, "lowBatteryWarning", lowBatteryWarning, true);
        AttestationSigner.appendIntField(sb, "displayCount", displayCount, true);
        AttestationSigner.appendBoolField(sb, "externalDisplayDetected", displayCount > 1, true);
        AttestationSigner.appendIntField(sb, "backgroundSwitchCount", backgroundSwitchCount.get(), true);
        AttestationSigner.appendBoolField(sb, "multiWindowDetected", multiWindowDetected, true);
        AttestationSigner.appendBoolField(sb, "adbEnabled", adbEnabled, true);
        AttestationSigner.appendBoolField(sb, "emulatorDetected", emulatorDetected, true);
        AttestationSigner.appendStringField(sb, "sensorSource", sensorSource, true);
        AttestationSigner.appendStringField(sb, "timestamp", AttestationSigner.nowIsoUtc(), true);
        sb.append('}');
        return sb.toString();
    }
}
