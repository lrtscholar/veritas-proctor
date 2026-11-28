/**
 * VeritasProctor v5.0 — Real Headless Chrome End-to-End Browser Verification Suite
 * ================================================================================
 * Launches REAL `/usr/bin/google-chrome` via `playwright-core` against our live
 * production Express + WebSocket server serving the built Vite SPA (`client/dist`)
 * backed by an isolated temporary SQLite database.
 *
 * Covers:
 *   1. Zero uncaught `pageerror`s across `/`, `/exam/:id`, `/companion/:code`, `/proctor`, `/admin`
 *   2. Real browser ONNX Runtime Web Worker + WASM loading & inference of `/models/integrity_temporal_tcn.onnx`
 *   3. Full Student Onboarding (Marcus Chen, ADA neurodivergent_gaze) + Real Dual-Tab Companion Pairing
 *   4. Active Exam Room: shuffled MCQ answers, ForensicWatermarkOverlay canvas, LiveTelemetryHud v4.0
 *      deterministic telemetry (`Window Active`, `On-Screen`, `Cursor Exits`, agent chip), REAL F5
 *      `page.reload()` crash recovery preserving answers & server clock, ADA Supervised Break + Re-Verify
 *      Identity, Red-Team HUD triggers (`phone_detected`, `behavioral_flip`, `banned_agent_process`) syncing
 *      `POST /api/sessions/:id/telemetry-summary`, Final Submission + Tier 3 Adjudication, and Student Appeal
 *   5. Proctor Command Center (`/proctor`): Forensic Inspector for Marcus + `elena-640-demo`,
 *      24-Cell Spatial Eye-Focus Heatmap + 4 off-screen perimeter indicators, Cohort Z-Score strip,
 *      Per-Question Micro-Timeline table (Impossible WPM & Post-Leave Flip badges), Deterministic Findings,
 *      SHA-256 Hash Chain Verified badge, Student Due-Process Appeal display, and MBA 640 Psychometrics
 *   6. Admin Console (`/admin`): 9-model Edge AI Registry + Zero AGPL-3.0 Verified, Live SEB Crypto
 *      Verifier (valid & tampered rejection), LTI 1.3 RS256 OIDC->JWT Launch + AGS 2.0, Dual-Layer
 *      Visual Micro-Dot + Text Watermark Forensics Decoders, AND v4.0 Downloadable Add-Ons tab
 *      (Browser Guard MV3 Extension + Sentinel Desktop Kiosk Agent cards, live `.zip` links, and
 *      interactive Cryptographic Agent Attestation valid + HTTP 401 tampered rejection)
 *   7. v5.0 MBA 690 Executive Capstone Multi-Format Flow in Chrome: 3-Year DCF Excel formulas
 *      (`=B1*0.25`, `=B2-B3`, `=SUM(B4:D4)` -> live `$59.25M`), Executive Board Memo paste-blocking
 *      & authorship telemetry, and mixed auto-graded + pending Faculty Rubric receipt
 *   8. v5.0 Proctor Faculty Rubric Grader (`/proctor`) on `priya-690-demo`: 7/7 DCF target checks
 *      (`PASS`), Essay Authorship Forensics, interactive rubric sliders/inputs & Save Rubric Grade
 *   9. v5.0 Admin Multi-Provider VLM/LLM Console (`/admin`): AI Adjudicator (VLM/LLM) tab, dry-run
 *      connection test, switching across all 5 providers, saving & restoring `local_expert_engine`
 */

import { describe, it, before, after } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';

import { createServer } from '../server/index.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const PROJECT_ROOT = path.resolve(__dirname, '..');

const CHROME_EXECUTABLE = '/usr/bin/google-chrome';
const EXPECTED_LOCAL_MODELS = [
  'efficientdet_lite0.tflite',
  'face_landmarker.task',
  'facex_nano.onnx',
  'hand_landmarker.task',
  'integrity_decision.onnx',
  'integrity_temporal_tcn.onnx',
  'minifasnet_v2.onnx',
  'silero_vad.onnx',
  'yolox_nano.onnx',
];

describe('Suite 11 — Real Headless Chrome 158 Full-Stack Browser E2E Verification (v5.0)', { timeout: 240_000 }, () => {
  let instance;
  let baseUrl;
  let tempDir;
  let tempDbPath;
  let browser;
  let context;

  // Shared state across ordered E2E flows
  let marcusSessionId = null;
  const appealStatementText =
    'Headless Chrome E2E Due-Process Statement: Approved ADA sensory reset break taken cleanly; lighting & desk verified.';
  const allPageErrors = [];
  const allConsoleErrors = [];

  function attachErrorCollectors(page, label) {
    page.on('pageerror', (err) => {
      allPageErrors.push(`[${label}] pageerror: ${err?.stack || err?.message || String(err)}`);
    });
    page.on('console', (msg) => {
      if (msg.type() === 'error') {
        const text = msg.text();
        allConsoleErrors.push(`[${label}] console.error: ${text}`);
      }
    });
  }

  before(async () => {
    assert.ok(
      fs.existsSync(CHROME_EXECUTABLE),
      `Google Chrome executable missing at ${CHROME_EXECUTABLE}`
    );
    const distIndex = path.join(PROJECT_ROOT, 'client', 'dist', 'index.html');
    assert.ok(
      fs.existsSync(distIndex),
      `Production Vite build missing at ${distIndex}; run npm run build first.`
    );

    tempDir = fs.mkdtempSync(path.join(os.tmpdir(), 'veritas-chrome-e2e-'));
    tempDbPath = path.join(tempDir, 'veritas-e2e.db');

    instance = createServer({
      dbPath: tempDbPath,
      seed: true,
      companionGraceMs: 5000,
    });
    await new Promise((resolve) => instance.server.listen(0, '127.0.0.1', resolve));
    const { port } = instance.server.address();
    baseUrl = `http://127.0.0.1:${port}`;

    browser = await chromium.launch({
      executablePath: CHROME_EXECUTABLE,
      headless: true,
      args: [
        '--no-sandbox',
        '--disable-setuid-sandbox',
        '--disable-dev-shm-usage',
        '--use-fake-ui-for-media-stream',
        '--use-fake-device-for-media-stream',
        '--autoplay-policy=no-user-gesture-required',
      ],
    });

    context = await browser.newContext({
      viewport: { width: 1440, height: 920 },
      permissions: ['camera', 'microphone'],
    });
  });

  after(async () => {
    if (context) {
      await context.close().catch(() => {});
    }
    if (browser) {
      await browser.close().catch(() => {});
    }
    if (instance) {
      await instance.close({ closeDatabase: true });
    }
    if (tempDir && fs.existsSync(tempDir)) {
      fs.rmSync(tempDir, { recursive: true, force: true });
    }
  });

  it('1. Full Student Flow in Chrome: Marcus Chen -> 6-Step Onboarding -> Real Dual-Tab Companion Pairing -> Real ONNX Worker/WASM -> Active Exam -> F5 Reload Recovery -> Supervised Break -> Red-Team -> Submit -> Appeal', { timeout: 120_000 }, async () => {
    const page = await context.newPage();
    attachErrorCollectors(page, 'student');

    // Track real browser network fetches for ONNX models & worker assets
    const modelResponses = new Map();
    const workerResponses = [];
    page.on('response', (res) => {
      const url = res.url();
      if (url.includes('/models/')) {
        modelResponses.set(new URL(url).pathname, res.status());
      }
      if (url.includes('onnxWorker') || url.includes('/ort/')) {
        workerResponses.push({ pathname: new URL(url).pathname, status: res.status() });
      }
    });

    let companionPage = null;

    try {
      // -----------------------------------------------------------------------
      // Step A: Home Portal (`/`) -> Select Marcus Chen -> Begin MBA 640
      // -----------------------------------------------------------------------
      await page.goto(`${baseUrl}/`, { waitUntil: 'networkidle' });
      await page.getByRole('heading', { name: /MBA Proctored Assessment Portal/i }).waitFor({ timeout: 10_000 });

      const marcusCard = page.locator('button.persona-card', { hasText: 'Marcus Chen' });
      await marcusCard.waitFor({ timeout: 10_000 });
      await marcusCard.click();

      // Confirm Marcus Chen is now the active persona
      await page.locator('.badge', { hasText: /Active:\s*Marcus Chen/i }).waitFor({ timeout: 10_000 });

      // Click Begin Proctored Exam specifically on the MBA-640 card
      const mba640Card = page.locator('article.exam-card', { hasText: 'MBA-640' });
      await mba640Card.waitFor({ timeout: 10_000 });
      await mba640Card.getByRole('button', { name: /Begin Proctored Exam/i }).click();

      // Wait for navigation to /exam/:sessionId
      await page.waitForURL(/\/exam\/[^/]+/, { timeout: 15_000 });
      const examUrl = new URL(page.url());
      marcusSessionId = decodeURIComponent(examUrl.pathname.replace(/^\/exam\//, ''));
      assert.ok(marcusSessionId && marcusSessionId.length >= 8, `Invalid session ID in URL: ${examUrl.pathname}`);

      // Wait for Onboarding Step 1
      await page.getByRole('heading', { name: /Step 1 · Examination Policy/i }).waitFor({ timeout: 15_000 });
      // Verify Marcus's neurodivergent accommodation is preselected (1.5x extra time)
      const accValue = await page.locator('#accommodation-select').inputValue();
      assert.equal(accValue, 'neurodivergent_gaze', 'Expected Marcus Chen neurodivergent_gaze accommodation');
      await page.getByRole('button', { name: /Continue/i }).click();

      // -----------------------------------------------------------------------
      // Step B: Onboarding Step 2 — System Check, Real ONNX Init & MFCC Voiceprint
      // -----------------------------------------------------------------------
      await page.getByRole('heading', { name: /Step 2 · System/i }).waitFor({ timeout: 10_000 });

      // Wait for fake webcam stream & ONNX Decision Engine to reach Ready state
      await page.locator('.camera-hud-tag', { hasText: /LIVE WEBCAM FEED/i }).waitFor({ timeout: 15_000 });
      const onnxDiagBadge = page.locator('.diag-row', { hasText: /Tier 2 Edge-ONNX Decision Engine/i }).locator('.badge');
      await onnxDiagBadge.filter({ hasText: /READY/i }).waitFor({ timeout: 20_000 });
      const onnxDiagText = (await onnxDiagBadge.textContent())?.trim() || '';
      assert.ok(
        /WORKER|WASM|WEBGPU|READY/i.test(onnxDiagText),
        `Unexpected ONNX readiness badge in Step 2: "${onnxDiagText}"`
      );
      assert.ok(
        !onnxDiagText.toLowerCase().includes('js-fallback'),
        `Expected real ONNX Web Worker or WASM in Chrome, not js-fallback! Got: "${onnxDiagText}"`
      );

      // Verify `/models/integrity_temporal_tcn.onnx` was genuinely fetched with HTTP 200 by Chrome!
      assert.equal(
        modelResponses.get('/models/integrity_temporal_tcn.onnx'),
        200,
        `Expected Chrome to fetch /models/integrity_temporal_tcn.onnx with HTTP 200, got: ${JSON.stringify([...modelResponses.entries()])}`
      );

      // Enroll 3-Second 26-D MFCC Voiceprint
      await page.getByRole('button', { name: /Enroll 3-Second Voiceprint/i }).click();
      await page.getByText(/26-D MFCC Voiceprint Enrolled/i).waitFor({ timeout: 10_000 });

      await page.getByRole('button', { name: /Continue/i }).click();

      // -----------------------------------------------------------------------
      // Step C: Onboarding Step 3 — Selfie + Photo ID + Screen-Center Gaze Calibration
      // -----------------------------------------------------------------------
      await page.getByRole('heading', { name: /Step 3 · Candidate Identity/i }).waitFor({ timeout: 10_000 });

      await page.getByRole('button', { name: /Capture Candidate Selfie/i }).click();
      await page.getByText(/FaceX-Nano 256-D Enrolled/i).waitFor({ timeout: 15_000 });

      await page.getByRole('button', { name: /Capture Photo ID/i }).click();
      await page.locator('.badge', { hasText: /ID Captured/i }).waitFor({ timeout: 10_000 });

      await page.getByRole('button', { name: /Calibrate Screen-Center Gaze/i }).click();
      await page.getByText('Monitor-Angle Gaze Offset Calibrated', { exact: true }).waitFor({ timeout: 10_000 });

      await page.getByRole('button', { name: /Continue/i }).click();

      // -----------------------------------------------------------------------
      // Step D: Onboarding Step 4 — 5-Second 360° Workspace & Room Scan
      // -----------------------------------------------------------------------
      await page.getByRole('heading', { name: /Step 4 · 360° Workspace/i }).waitFor({ timeout: 10_000 });
      await page.getByRole('button', { name: /Start 5-Second 360° Workspace Scan/i }).click();
      await page.locator('.camera-hud-tag', { hasText: /SCAN VERIFIED/i }).waitFor({ timeout: 15_000 });
      await page.getByText(/calibrated for false-positive suppression/i).waitFor({ timeout: 10_000 });

      await page.getByRole('button', { name: /Continue/i }).click();

      // -----------------------------------------------------------------------
      // Step E: Onboarding Step 5 — REAL Dual-Tab Mobile Companion Pairing!
      // -----------------------------------------------------------------------
      await page.getByRole('heading', { name: /Step 5 · Mobile Peripheral Camera/i }).waitFor({ timeout: 10_000 });
      const pairingCode = (await page.locator('.pairing-code-display').textContent())?.trim();
      assert.match(pairingCode || '', /^[A-Z2-9]{6}$/, `Invalid pairing code: "${pairingCode}"`);

      // Open /companion/:code in a SECOND real Chrome tab!
      companionPage = await context.newPage();
      attachErrorCollectors(companionPage, 'companion');
      await companionPage.goto(`${baseUrl}/companion/${encodeURIComponent(pairingCode)}`, {
        waitUntil: 'networkidle',
      });

      // Verify companion auto-pairs & connects over WebSocket
      await companionPage.locator('.badge', { hasText: /LIVE SYNC/i }).waitFor({ timeout: 15_000 });
      await companionPage.getByRole('main').getByText(/Marcus Chen/i).waitFor({ timeout: 10_000 });

      // Click Calibrate & Lock Orientation on the companion tab
      await companionPage.getByRole('button', { name: /Calibrate & Lock Orientation/i }).click();
      await companionPage.getByRole('button', { name: /Orientation Locked/i }).waitFor({ timeout: 10_000 });

      // Switch back to primary exam tab and assert live companion pairing detected WITHOUT demo bypass!
      await page.bringToFront();
      await page.locator('.badge', { hasText: /Connected & Gyroscope Locked/i }).waitFor({ timeout: 15_000 });
      const step5Continue = page.getByRole('button', { name: /Continue/i });
      assert.equal(await step5Continue.isDisabled(), false, 'Continue must be enabled once companion pairs live');
      await step5Continue.click();

      // -----------------------------------------------------------------------
      // Step F: Onboarding Step 6 — Honor Pledge & Launch Exam
      // -----------------------------------------------------------------------
      await page.getByRole('heading', { name: /Step 6 · Screen Integrity/i }).waitFor({ timeout: 10_000 });
      await page.locator('input[type="checkbox"]').first().check();
      const sigInput = page.locator('#pledge-signature');
      if (((await sigInput.inputValue()) || '').trim().length < 2) {
        await sigInput.fill('Marcus Chen');
      }
      await page.getByRole('button', { name: /Launch Proctored Examination/i }).click();

      // -----------------------------------------------------------------------
      // Step G: Active Exam Room — HUD, ONNX Worker/WASM, Watermark Canvas, Shuffled Options
      // -----------------------------------------------------------------------
      await page.locator('.exam-topbar').waitFor({ timeout: 15_000 });
      await page.locator('.question-card').waitFor({ timeout: 10_000 });

      // Verify HUD shows real ONNX Worker / ONNX WASM & TCN-30x24 cleanly (never broken/error)
      const hudText = await page.locator('.telemetry-hud').innerText();
      const resilienceText = await page.locator('.v3-resilience-strip').innerText();
      assert.ok(
        resilienceText.includes('ONNX Worker') ||
          resilienceText.includes('ONNX WASM') ||
          resilienceText.includes('ONNX WebGPU'),
        `Expected .v3-resilience-strip to show ONNX Worker / ONNX WASM, got: ${resilienceText}`
      );
      assert.ok(
        workerResponses.some((r) => r.pathname.includes('onnxWorker') && r.status === 200),
        `Expected Chrome to load onnxWorker bundle with HTTP 200, got: ${JSON.stringify(workerResponses)}`
      );
      assert.ok(hudText.includes('TCN-30×24'), 'Expected TCN-30×24 badge in HUD');
      assert.ok(hudText.includes('Gaze Calibrated'), 'Expected Gaze Calibrated chip in HUD');
      assert.ok(hudText.includes('Paired'), 'Expected Paired companion status in HUD');

      // v4.0 LiveTelemetryHud deterministic telemetry pills & companion agent status chip
      assert.ok(resilienceText.includes('Window Active'), `Expected "Window Active" pill in HUD, got: ${resilienceText}`);
      assert.ok(resilienceText.includes('On-Screen'), `Expected "On-Screen" pill in HUD, got: ${resilienceText}`);
      assert.ok(resilienceText.includes('Cursor Exits'), `Expected "Cursor Exits" pill in HUD, got: ${resilienceText}`);
      assert.ok(
        /Web-Only Mode|Browser Guard MV3|Desktop Sentinel/i.test(resilienceText),
        `Expected companion agent status chip in HUD, got: ${resilienceText}`
      );

      // Verify ForensicWatermarkOverlay canvas is mounted with non-zero dimensions and valid VP token
      const wmLayer = page.locator('.forensic-wm-layer');
      await wmLayer.waitFor({ state: 'attached', timeout: 10_000 });
      const wmCode = await wmLayer.getAttribute('data-watermark-code');
      assert.match(wmCode || '', /^VP-[A-Z0-9]{4}-[A-Z0-9]{4}-[A-Z0-9]{2}$/, `Unexpected watermark code: ${wmCode}`);
      const wmCanvasDims = await page.locator('canvas.forensic-wm-canvas').evaluate((c) => ({
        width: c.width,
        height: c.height,
      }));
      assert.ok(wmCanvasDims.width > 0 && wmCanvasDims.height > 0, `Watermark canvas had zero size: ${JSON.stringify(wmCanvasDims)}`);

      // Answer Question 1 (select first displayed shuffled option) and wait for persistence API 200
      const q1Options = page.locator('.option-list button[role="radio"]');
      assert.equal(await q1Options.count(), 4, 'Expected 4 shuffled MCQ options on Q1');
      const q1ChoiceText = (await q1Options.nth(0).innerText()).trim();
      const q1SavePromise = page.waitForResponse(
        (res) => res.url().includes(`/api/sessions/${marcusSessionId}/answers`) && res.status() === 200,
        { timeout: 10_000 }
      );
      await q1Options.nth(0).click();
      await q1SavePromise;
      assert.equal(await q1Options.nth(0).getAttribute('aria-checked'), 'true');
      await page.getByText(/Saved Option A/i).waitFor({ timeout: 5_000 });

      // Navigate to Question 2 & answer Option B (index 1)
      await page.getByRole('button', { name: /Next Case/i }).click();
      await page.getByText(/QUESTION 2 OF 8/i).waitFor({ timeout: 5_000 });
      const q2Options = page.locator('.option-list button[role="radio"]');
      assert.equal(await q2Options.count(), 4, 'Expected 4 shuffled MCQ options on Q2');
      const q2ChoiceText = (await q2Options.nth(1).innerText()).trim();
      const q2SavePromise = page.waitForResponse(
        (res) => res.url().includes(`/api/sessions/${marcusSessionId}/answers`) && res.status() === 200,
        { timeout: 10_000 }
      );
      await q2Options.nth(1).click();
      await q2SavePromise;
      assert.equal(await q2Options.nth(1).getAttribute('aria-checked'), 'true');
      await page.getByText(/Saved Option B/i).waitFor({ timeout: 5_000 });

      // -----------------------------------------------------------------------
      // Step H: REAL Browser Crash Simulation — `page.reload()` Mid-Exam!
      // -----------------------------------------------------------------------
      await page.reload({ waitUntil: 'domcontentloaded' });

      // MUST resume directly into Active Exam Room (NOT onboarding wizard!)
      await page.locator('.exam-topbar').waitFor({ timeout: 15_000 });
      assert.equal(
        await page.getByText(/Pre-Examination Verification Protocol/i).count(),
        0,
        'Reloading mid-exam must NOT send candidate back to Onboarding!'
      );
      assert.equal(
        await page.locator('#lease-conflict-title').count(),
        0,
        'Same-tab F5 reload must preserve sessionStorage fingerprint and recover lease seamlessly!'
      );

      // Verify Q1 answer persisted identically across reload (deterministic shuffle + saved canonical answer)
      await page.getByText(/QUESTION 1 OF 8/i).waitFor({ timeout: 5_000 });
      const reloadedQ1Selected = page.locator('.option-list button[role="radio"][aria-checked="true"]');
      assert.equal(await reloadedQ1Selected.count(), 1, 'Q1 answer must remain selected after reload');
      assert.equal(
        (await reloadedQ1Selected.first().innerText()).trim(),
        q1ChoiceText,
        'Deterministic shuffled Q1 option text must match identically after reload'
      );

      // Navigate to Q2 and verify Q2 answer also remained selected!
      await page.getByRole('button', { name: /Next Case/i }).click();
      await page.getByText(/QUESTION 2 OF 8/i).waitFor({ timeout: 5_000 });
      const reloadedQ2Selected = page.locator('.option-list button[role="radio"][aria-checked="true"]');
      assert.equal(await reloadedQ2Selected.count(), 1, 'Q2 answer must remain selected after reload');
      assert.equal(
        (await reloadedQ2Selected.first().innerText()).trim(),
        q2ChoiceText,
        'Deterministic shuffled Q2 option text must match identically after reload'
      );

      // Verify server countdown clock is running (ticks down over ~1.4s)
      const timerLocator = page.locator('.exam-timer-box span').first();
      const timeStr1 = (await timerLocator.textContent())?.trim() || '';
      assert.match(timeStr1, /^\d{2}:\d{2}(:\d{2})?$/, `Unexpected timer format: "${timeStr1}"`);
      await page.waitForTimeout(1500);
      const timeStr2 = (await timerLocator.textContent())?.trim() || '';
      assert.notEqual(timeStr2, timeStr1, `Expected server exam countdown timer to tick down (stayed at ${timeStr1})`);

      // -----------------------------------------------------------------------
      // Step I: ADA Supervised Break -> Overlay -> Return & Re-Verify Identity
      // -----------------------------------------------------------------------
      await page.getByRole('button', { name: /Supervised Break/i }).click();
      await page.locator('#supervised-break-title', { hasText: /Supervised Accommodation Break Active/i }).waitFor({ timeout: 10_000 });
      await page.getByText(/BREAK #1/i).waitFor({ timeout: 5_000 });
      await page.waitForTimeout(600);

      await page.getByRole('button', { name: /Return & Re-Verify Identity/i }).click();
      await page.locator('#supervised-break-title').waitFor({ state: 'detached', timeout: 15_000 });

      // -----------------------------------------------------------------------
      // Step J: Red-Team Evaluation Triggers (v2.0 + v4.0 Behavioral & Agent) -> Submit -> Appeal
      // -----------------------------------------------------------------------
      await page.getByRole('button', { name: /Red-Team Eval/i }).click();
      await page.getByRole('button', { name: /Simulate Cell Phone in Periphery/i }).click();
      await page.getByText(/Injected: Cell Phone in Periphery/i).waitFor({ timeout: 10_000 });

      // v4.0 Red-Team Trigger 1: behavioral_flip -> syncs POST /api/sessions/:id/telemetry-summary
      const flipSyncPromise = page.waitForResponse(
        (res) =>
          res.url().includes(`/api/sessions/${marcusSessionId}/telemetry-summary`) &&
          res.request().method() === 'POST' &&
          res.status() === 200,
        { timeout: 10_000 }
      );
      await page.getByRole('button', { name: /Simulate Behavioral Flip & Right-Edge Exits/i }).click();
      await page.getByText(/Injected: Right-Edge Cursor Exits \+ Window Blur \+ Post-Blur Answer Flip/i).waitFor({ timeout: 10_000 });
      const flipSyncJson = await (await flipSyncPromise).json();
      assert.equal(flipSyncJson.saved, true, 'behavioral_flip must persist telemetry-summary');
      assert.ok(
        flipSyncJson.behavioralAnalysis.cursorTelemetrySummary.cursorExitCount >= 6,
        `Expected >= 6 cursor exits synced from behavioral_flip, got ${flipSyncJson.behavioralAnalysis.cursorTelemetrySummary.cursorExitCount}`
      );

      // v4.0 Red-Team Trigger 2: banned_agent_process -> syncs POST /api/sessions/:id/telemetry-summary
      const agentSyncPromise = page.waitForResponse(
        (res) =>
          res.url().includes(`/api/sessions/${marcusSessionId}/telemetry-summary`) &&
          res.request().method() === 'POST' &&
          res.status() === 200,
        { timeout: 10_000 }
      );
      await page.getByRole('button', { name: /Simulate Banned Extension & Cluely Process/i }).click();
      await page.getByText(/Injected: Banned AI Extension \(ChatGPT Sidebar\) \+ Cluely Overlay/i).waitFor({ timeout: 10_000 });
      const agentSyncJson = await (await agentSyncPromise).json();
      assert.equal(agentSyncJson.saved, true, 'banned_agent_process must persist telemetry-summary');
      assert.ok(
        agentSyncJson.behavioralAnalysis.environmentAttestation.bannedExtensions.includes('ChatGPT Sidebar'),
        'Expected ChatGPT Sidebar persisted via telemetry-summary'
      );
      assert.ok(
        agentSyncJson.behavioralAnalysis.environmentAttestation.suspiciousProcesses.includes('Cluely'),
        'Expected Cluely persisted via telemetry-summary'
      );

      // Verify HUD live-reflected the injected v4.0 deterministic anomalies & agent chip
      const postRedTeamHud = await page.locator('.v3-resilience-strip').innerText();
      assert.ok(postRedTeamHud.includes('Flip'), `Expected post-leave Flip indicator in HUD, got: ${postRedTeamHud}`);
      assert.ok(
        postRedTeamHud.includes('Desktop Sentinel + Browser Guard') && postRedTeamHud.includes('VIOLATION'),
        `Expected Desktop Sentinel + Browser Guard VIOLATION chip in HUD, got: ${postRedTeamHud}`
      );
      await page.waitForTimeout(300);

      await page.getByRole('button', { name: /^Submit Exam$/i }).click();
      await page.locator('#submit-confirm-title').waitFor({ timeout: 5_000 });
      await page.getByRole('button', { name: /Confirm Final Submission/i }).click();

      // Assert Official Examination Receipt & Tier 3 Adjudication render
      await page.getByText(/Official Examination Receipt/i).waitFor({ timeout: 15_000 });
      await page.getByText(/MBA Assessment Score/i).waitFor({ timeout: 5_000 });
      await page.getByText(/Tier 3 AI Adjudication/i).waitFor({ timeout: 5_000 });

      // Submit Student Due-Process Appeal statement
      await page.locator('#student-appeal-statement').fill(appealStatementText);
      await page.getByRole('button', { name: /Submit Due-Process Statement/i }).click();
      await page.getByText(/APPEAL ATTACHED · PENDING FACULTY REVIEW/i).waitFor({ timeout: 10_000 });
      await page.getByText(appealStatementText).waitFor({ timeout: 5_000 });
    } finally {
      if (companionPage) await companionPage.close().catch(() => {});
      await page.close().catch(() => {});
    }
  });

  it('2. Proctor Command Center (/proctor) in Chrome: Forensic Inspector (Marcus + elena-640-demo), SHA-256 Hash Chain Verified, Student Appeal & MBA 640 Psychometrics', { timeout: 60_000 }, async () => {
    assert.ok(marcusSessionId, 'Expected Marcus session ID from Test 1');
    const page = await context.newPage();
    attachErrorCollectors(page, 'proctor');

    try {
      await page.goto(`${baseUrl}/proctor`, { waitUntil: 'networkidle' });
      await page.getByRole('heading', { name: /Live Proctor & Forensic Review Command Center/i }).waitFor({ timeout: 10_000 });

      // Open Forensic Inspector & LLM Dossier tab
      await page.getByRole('tab', { name: /Forensic Inspector/i }).click();
      const sessionSelect = page.locator('#forensic-session-select');
      await sessionSelect.waitFor({ timeout: 10_000 });

      // 1. Inspect Marcus Chen's newly submitted session (including v4.0 synced violations)
      await sessionSelect.selectOption(marcusSessionId);
      await page.getByRole('heading', { name: /Marcus Chen/i }).waitFor({ timeout: 10_000 });
      await page.locator('.audit-chain-card--valid', { hasText: /SHA-256 Hash Chain Verified/i }).waitFor({ timeout: 10_000 });
      await page.getByText(/Student Due-Process Context \/ Appeal/i).waitFor({ timeout: 10_000 });
      await page.getByText(appealStatementText).waitFor({ timeout: 10_000 });
      await page.getByText(/BANNED EXT: ChatGPT Sidebar/i).waitFor({ timeout: 10_000 });
      await page.getByText(/PROHIBITED OS PROCESS: Cluely/i).waitFor({ timeout: 10_000 });

      // 2. Inspect seeded `elena-640-demo` session & verify full v4.0 Behavioral Forensics Panel
      await sessionSelect.selectOption('elena-640-demo');
      await page.getByRole('heading', { name: /Elena Vance/i }).waitFor({ timeout: 10_000 });
      await page.locator('.audit-chain-card--valid', { hasText: /SHA-256 Hash Chain Verified/i }).waitFor({ timeout: 10_000 });

      // 2a. Verify 24-Cell Spatial Eye-Focus Heatmap + 4 Off-Screen Perimeter Indicators
      await page.locator('.eyefocus-panel').waitFor({ timeout: 10_000 });
      const heatmapCells = page.locator('.eyefocus-grid .eyefocus-cell');
      assert.equal(await heatmapCells.count(), 24, 'Expected exactly 24 cells in 6x4 EyeFocusHeatmap');
      const perimeterBars = page.locator('.eyefocus-perimeter');
      assert.equal(await perimeterBars.count(), 4, 'Expected 4 off-screen perimeter indicators (TOP, LEFT, RIGHT, BOTTOM)');
      await page.locator('.eyefocus-perimeter--right', { hasText: /2ND-MON BIAS/i }).waitFor({ timeout: 10_000 });

      // 2b. Verify Cohort-Relative Z-Score strip
      const cohortStrip = page.locator('.cohort-z-strip');
      await cohortStrip.waitFor({ timeout: 10_000 });
      const cohortText = await cohortStrip.innerText();
      assert.ok(cohortText.includes('Cohort-Relative Z-Scores'), 'Expected Cohort-Relative Z-Scores heading');
      assert.ok(cohortText.includes('Dwell Z:'), 'Expected Dwell Z in Cohort strip');
      assert.ok(cohortText.includes('Blur Z:'), 'Expected Blur Z in Cohort strip');
      assert.ok(cohortText.includes('Off-Screen Z:'), 'Expected Off-Screen Z in Cohort strip');

      // 2c. Verify Per-Question Micro-Timeline table (Impossible WPM & Post-Leave Flip badges)
      const pacingTable = page.locator('table.pacing-table');
      await pacingTable.waitFor({ timeout: 10_000 });
      assert.equal(await pacingTable.locator('tbody tr').count(), 8, 'Expected 8 question rows in Elena Per-Question Micro-Timeline');
      await pacingTable.getByText(/IMPOSSIBLE >850/i).first().waitFor({ timeout: 5_000 });
      await pacingTable.getByText(/FLIP \(/i).first().waitFor({ timeout: 5_000 });

      // 2d. Verify Deterministic Rule Findings list renders Elena's triggered findings
      const findingsHeading = page.getByRole('heading', { name: /Deterministic Rule Findings/i });
      await findingsHeading.waitFor({ timeout: 10_000 });
      const findingsHeadingText = (await findingsHeading.textContent()) || '';
      assert.match(
        findingsHeadingText,
        /Deterministic Rule Findings \(([4-9]|\d{2,})\)/,
        `Expected >= 4 deterministic findings for Elena, got: "${findingsHeadingText}"`
      );

      // 3. Switch to Psychometric Item Analytics tab for MBA 640
      await page.getByRole('tab', { name: /Psychometric Item Analytics/i }).click();
      const psychoSelect = page.locator('#psycho-exam-select');
      await psychoSelect.waitFor({ timeout: 10_000 });
      await psychoSelect.selectOption('mba-640-midterm');
      await page.getByText(/Graded Submissions/i).waitFor({ timeout: 10_000 });
      await page.getByText(/KR-20 Reliability/i).waitFor({ timeout: 10_000 });
      const itemRows = page.locator('table.data-table tbody tr');
      assert.equal(await itemRows.count(), 8, 'Expected 8 MBA 640 psychometric item rows');
    } finally {
      await page.close().catch(() => {});
    }
  });

  it('3. Admin Console (/admin) in Chrome: 9-Model Edge AI Registry (Zero AGPL-3.0), Live SEB Crypto Verifier, LTI 1.3 RS256 OIDC->JWT Launch, and Visual Micro-Dot Watermark Decoder', { timeout: 60_000 }, async () => {
    const page = await context.newPage();
    attachErrorCollectors(page, 'admin');

    try {
      await page.goto(`${baseUrl}/admin`, { waitUntil: 'networkidle' });
      await page.getByRole('heading', { name: /Admin Console, SEB Lockdown/i }).waitFor({ timeout: 10_000 });

      // 1. Edge AI Model Registry tab: all 9 local models & "Zero AGPL-3.0 Verified"
      await page.getByRole('tab', { name: /Edge AI Model Registry/i }).click();
      await page.getByText(/Zero AGPL-3\.0 Verified/i).waitFor({ timeout: 10_000 });
      const modelTableText = await page.locator('table.data-table').innerText();
      for (const modelFile of EXPECTED_LOCAL_MODELS) {
        assert.ok(
          modelTableText.includes(modelFile),
          `Expected local model "${modelFile}" in Edge AI Model Registry table`
        );
      }

      // 2. Safe Exam Browser (.seb) tab: Live Cryptographic Header Verifier (valid + tampered rejection)
      await page.getByRole('tab', { name: /Safe Exam Browser/i }).click();
      await page.getByRole('button', { name: /Generate & Verify Valid SEB Hash/i }).click();
      await page.getByText(/SEB Cryptographic Header Verified/i).waitFor({ timeout: 10_000 });
      await page.getByText(/VALID · ALLOW EXAM/i).waitFor({ timeout: 5_000 });

      await page.getByRole('button', { name: /Test Tampered Hash Rejection/i }).click();
      await page.getByText(/Tampered \/ Invalid SEB Cryptographic Header Rejected/i).waitFor({ timeout: 10_000 });
      await page.getByText(/REJECTED · HTTP 403 GUARD/i).waitFor({ timeout: 5_000 });

      // 3. LTI 1.3 RS256 & AGS 2.0 tab: Live JWKS + RS256 OIDC -> JWT Launch + AGS 2.0 Preview
      await page.getByRole('tab', { name: /LTI 1\.3 RS256/i }).click();
      await page.getByText(/alg: RS256/i).waitFor({ timeout: 10_000 });
      await page.getByRole('button', { name: /Test Full RS256 OIDC → JWT Launch/i }).click();
      await page.getByText(/LTI 1\.3 RS256 Signature & OIDC Nonce Verified/i).waitFor({ timeout: 15_000 });

      await page.getByRole('button', { name: /Preview AGS 2\.0 Grade Passback/i }).click();
      await page.getByText(/AGS 2\.0/i).first().waitFor({ timeout: 10_000 });
      await page.getByText(/activityProgress/i).waitFor({ timeout: 10_000 });

      // 4. Dual-Layer Leak Forensics tab: Layer 2 Visual Micro-Dot Watermark Decoder + Layer 1 Text
      await page.getByRole('tab', { name: /Dual-Layer Leak Forensics/i }).click();
      await page.getByRole('button', { name: /Layer 2: Visual Micro-Dot/i }).click();
      await page.getByRole('button', { name: /Load Sample VP-XXXX-XXXX-XX/i }).click();
      await page.getByText(/Visual Micro-Dot Token & CRC-8 Verified!/i).waitFor({ timeout: 10_000 });

      await page.getByRole('button', { name: /Layer 1: Invisible Text Steganography/i }).click();
      await page.getByRole('button', { name: /Load Sample Watermarked Question/i }).click();
      await page.getByText(/Cryptographic Watermark Verified!/i).waitFor({ timeout: 10_000 });
    } finally {
      await page.close().catch(() => {});
    }
  });

  it('4. Single-Active-Session Concurrency Lease Conflict Modal & Audited Crash Recovery in Chrome', { timeout: 30_000 }, async () => {
    // Create & start an active session owned by another workstation fingerprint
    const created = await fetch(`${baseUrl}/api/sessions`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ examId: 'mba-640-midterm', userId: 'usr-priya-patel' }),
    }).then((r) => r.json());
    await fetch(`${baseUrl}/api/sessions/${created.id}/start`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ clientFingerprint: 'fp-original-workstation' }),
    });

    const page = await context.newPage();
    attachErrorCollectors(page, 'lease-conflict');
    try {
      // Open in a distinct browser tab (different sessionStorage fingerprint) -> Lease Conflict Modal MUST block!
      await page.goto(`${baseUrl}/exam/${encodeURIComponent(created.id)}`, {
        waitUntil: 'domcontentloaded',
      });
      await page.locator('#lease-conflict-title', { hasText: /Active Session Lease Conflict/i }).waitFor({ timeout: 15_000 });

      // Click Recover Session on This Device -> logs session_lease_recovered & opens active exam room
      await page.getByRole('button', { name: /Recover Session on This Device/i }).click();
      await page.locator('#lease-conflict-title').waitFor({ state: 'detached', timeout: 10_000 });
      await page.locator('.exam-topbar').waitFor({ timeout: 10_000 });

      // Confirm hash chain stayed 100% valid with both hijack + recovery events recorded
      const chain = await fetch(`${baseUrl}/api/sessions/${created.id}/verify-chain`).then((r) => r.json());
      assert.equal(chain.valid, true);
      assert.ok(chain.totalEvents >= 3);
    } finally {
      await page.close().catch(() => {});
    }
  });

  it('5. Admin Console (/admin) v4.0 Downloadable Add-Ons & Live Cryptographic Agent Attestation (Valid + HTTP 401 Tampered Rejection) in Chrome', { timeout: 60_000 }, async () => {
    const page = await context.newPage();
    attachErrorCollectors(page, 'admin-addons');

    try {
      await page.goto(`${baseUrl}/admin`, { waitUntil: 'networkidle' });
      await page.getByRole('heading', { name: /Admin Console, SEB Lockdown/i }).waitFor({ timeout: 10_000 });

      // Click Downloadable Add-Ons tab
      await page.getByRole('tab', { name: /Downloadable Add-Ons/i }).click();
      await page.getByRole('heading', { name: /VeritasProctor Downloadable Add-Ons & Attestation Center/i }).waitFor({ timeout: 10_000 });

      // Verify both Browser Guard MV3 Extension & Sentinel Desktop Kiosk Agent cards + live .zip links render
      await page.getByText(/VeritasProctor Browser Guard/i).first().waitFor({ timeout: 10_000 });
      await page.getByText(/VeritasProctor Sentinel Desktop/i).first().waitFor({ timeout: 10_000 });

      const extLink = page.locator('a[href="/api/downloads/extension.zip"]');
      const deskLink = page.locator('a[href="/api/downloads/desktop-agent.zip"]');
      assert.ok((await extLink.count()) >= 1, 'Expected /api/downloads/extension.zip download link in Add-Ons tab');
      assert.ok((await deskLink.count()) >= 1, 'Expected /api/downloads/desktop-agent.zip download link in Add-Ons tab');

      // Confirm both .zip endpoints return HTTP 200 application/zip directly via Chrome request context
      const extZipResp = await page.request.get(`${baseUrl}/api/downloads/extension.zip`);
      assert.equal(extZipResp.status(), 200);
      assert.ok((extZipResp.headers()['content-type'] || '').includes('application/zip'));
      const deskZipResp = await page.request.get(`${baseUrl}/api/downloads/desktop-agent.zip`);
      assert.equal(deskZipResp.status(), 200);
      assert.ok((deskZipResp.headers()['content-type'] || '').includes('application/zip'));

      // Interactive Test Cryptographic Agent Attestation: Browser Guard MV3 Extension (Valid 200 + Tampered 401)
      await page.getByRole('heading', { name: /Test Cryptographic Agent Attestation/i }).waitFor({ timeout: 10_000 });
      await page.locator('#att-agent-type').selectOption('extension');

      await page.getByRole('button', { name: /Validate Signed Extension Attestation/i }).click();
      await page.getByText(/VeritasProctor Browser Guard \(MV3\) Cryptographic Attestation Verified/i).waitFor({ timeout: 10_000 });
      await page.getByText(/HTTP 200 · VERIFIED/i).waitFor({ timeout: 5_000 });

      await page.getByRole('button', { name: /Test Tampered Signature Rejection \(401\)/i }).click();
      await page.getByText(/Tampered Signature Correctly Rejected by Server \(HTTP 401\)/i).waitFor({ timeout: 10_000 });
      await page.getByText(/HTTP 401 · REJECTED/i).waitFor({ timeout: 5_000 });

      // Switch to Sentinel Desktop Kiosk & OS Agent (HMAC-SHA256): Valid 200 + Tampered 401
      await page.locator('#att-agent-type').selectOption('desktop');
      await page.getByRole('button', { name: /Validate Signed Desktop Sentinel Attestation/i }).click();
      await page.getByText(/VeritasProctor Sentinel Desktop Cryptographic Attestation Verified/i).waitFor({ timeout: 10_000 });
      await page.getByText(/HTTP 200 · VERIFIED/i).waitFor({ timeout: 5_000 });

      await page.getByRole('button', { name: /Test Tampered Signature Rejection \(401\)/i }).click();
      await page.getByText(/Tampered Signature Correctly Rejected by Server \(HTTP 401\)/i).waitFor({ timeout: 10_000 });
      await page.getByText(/HTTP 401 · REJECTED/i).waitFor({ timeout: 5_000 });
    } finally {
      await page.close().catch(() => {});
    }
  });

  it('6. v5.0 MBA 690 Capstone Multi-Format Exam Flow in Chrome: 3-Year DCF Excel Formulas ($59.25M), Paste-Blocked Executive Board Memo & Mixed Auto-Graded + Pending Faculty Rubric Receipt', { timeout: 120_000 }, async () => {
    const page = await context.newPage();
    attachErrorCollectors(page, 'mba690-student');
    let companionPage = null;

    try {
      // 1. Launch mba-690-capstone from Home Portal as Priya Patel
      await page.goto(`${baseUrl}/`, { waitUntil: 'networkidle' });
      await page.getByRole('heading', { name: /MBA Proctored Assessment Portal/i }).waitFor({ timeout: 10_000 });

      const priyaCard = page.locator('button.persona-card', { hasText: 'Priya Patel' });
      await priyaCard.waitFor({ timeout: 10_000 });
      await priyaCard.click();
      await page.locator('.badge', { hasText: /Active:\s*Priya Patel/i }).waitFor({ timeout: 10_000 });

      const mba690Card = page.locator('article.exam-card', { hasText: 'MBA-690' });
      await mba690Card.waitFor({ timeout: 10_000 });
      await mba690Card.getByRole('button', { name: /Begin Proctored Exam/i }).click();

      await page.waitForURL(/\/exam\/[^/]+/, { timeout: 15_000 });
      const capstoneSessionId = decodeURIComponent(new URL(page.url()).pathname.replace(/^\/exam\//, ''));
      assert.ok(capstoneSessionId && capstoneSessionId.length >= 8);

      // Step 1: Examination Policy
      await page.getByRole('heading', { name: /Step 1 · Examination Policy/i }).waitFor({ timeout: 15_000 });
      await page.getByRole('button', { name: /Continue/i }).click();

      // Step 2: System Diagnostics + Voiceprint
      await page.getByRole('heading', { name: /Step 2 · System/i }).waitFor({ timeout: 10_000 });
      await page.locator('.camera-hud-tag', { hasText: /LIVE WEBCAM FEED/i }).waitFor({ timeout: 15_000 });
      await page
        .locator('.diag-row', { hasText: /Tier 2 Edge-ONNX Decision Engine/i })
        .locator('.badge')
        .filter({ hasText: /READY/i })
        .waitFor({ timeout: 20_000 });
      await page.getByRole('button', { name: /Enroll 3-Second Voiceprint/i }).click();
      await page.getByText(/26-D MFCC Voiceprint Enrolled/i).waitFor({ timeout: 10_000 });
      await page.getByRole('button', { name: /Continue/i }).click();

      // Step 3: Candidate Identity + Gaze Calibration
      await page.getByRole('heading', { name: /Step 3 · Candidate Identity/i }).waitFor({ timeout: 10_000 });
      await page.getByRole('button', { name: /Capture Candidate Selfie/i }).click();
      await page.getByText(/FaceX-Nano 256-D Enrolled/i).waitFor({ timeout: 15_000 });
      await page.getByRole('button', { name: /Capture Photo ID/i }).click();
      await page.locator('.badge', { hasText: /ID Captured/i }).waitFor({ timeout: 10_000 });
      await page.getByRole('button', { name: /Calibrate Screen-Center Gaze/i }).click();
      await page.getByText('Monitor-Angle Gaze Offset Calibrated', { exact: true }).waitFor({ timeout: 10_000 });
      await page.getByRole('button', { name: /Continue/i }).click();

      // Step 4: 5-Second 360° Workspace Scan
      await page.getByRole('heading', { name: /Step 4 · 360° Workspace/i }).waitFor({ timeout: 10_000 });
      await page.getByRole('button', { name: /Start 5-Second 360° Workspace Scan/i }).click();
      await page.locator('.camera-hud-tag', { hasText: /SCAN VERIFIED/i }).waitFor({ timeout: 15_000 });
      await page.getByRole('button', { name: /Continue/i }).click();

      // Step 5: Real Dual-Tab Companion Pairing
      await page.getByRole('heading', { name: /Step 5 · Mobile Peripheral Camera/i }).waitFor({ timeout: 10_000 });
      const pairingCode = (await page.locator('.pairing-code-display').textContent())?.trim();
      assert.match(pairingCode || '', /^[A-Z2-9]{6}$/);

      companionPage = await context.newPage();
      attachErrorCollectors(companionPage, 'mba690-companion');
      await companionPage.goto(`${baseUrl}/companion/${encodeURIComponent(pairingCode)}`, {
        waitUntil: 'networkidle',
      });
      await companionPage.locator('.badge', { hasText: /LIVE SYNC/i }).waitFor({ timeout: 15_000 });
      await companionPage.getByRole('button', { name: /Calibrate & Lock Orientation/i }).click();
      await companionPage.getByRole('button', { name: /Orientation Locked/i }).waitFor({ timeout: 10_000 });

      await page.bringToFront();
      await page.locator('.badge', { hasText: /Connected & Gyroscope Locked/i }).waitFor({ timeout: 15_000 });
      await page.getByRole('button', { name: /Continue/i }).click();

      // Step 6: Honor Pledge & Launch Capstone Exam Room
      await page.getByRole('heading', { name: /Step 6 · Screen Integrity/i }).waitFor({ timeout: 10_000 });
      await page.locator('input[type="checkbox"]').first().check();
      const sigInput = page.locator('#pledge-signature');
      if (((await sigInput.inputValue()) || '').trim().length < 2) {
        await sigInput.fill('Priya Patel');
      }
      await page.getByRole('button', { name: /Launch Proctored Examination/i }).click();
      await page.locator('.exam-topbar').waitFor({ timeout: 15_000 });
      await page.locator('.question-card').waitFor({ timeout: 10_000 });

      // 2. Answer the 3 Multiple Choice questions cleanly via Question Navigator (shuffle-proof!)
      const mcqButtons = page.locator('.palette-btn[aria-label*="Multiple Choice"]');
      const mcqCount = await mcqButtons.count();
      assert.equal(mcqCount, 3, `Expected 3 MCQ items in MBA 690 navigator, found ${mcqCount}`);
      for (let i = 0; i < mcqCount; i += 1) {
        await mcqButtons.nth(i).click();
        const firstOpt = page.locator('.option-list button[role="radio"]').first();
        await firstOpt.waitFor({ timeout: 5_000 });
        const saveResp = page.waitForResponse(
          (res) => res.url().includes(`/api/sessions/${capstoneSessionId}/answers`) && res.status() === 200,
          { timeout: 10_000 }
        );
        await firstOpt.click();
        await saveResp;
      }

      // 3. Navigate to the 3-Year DCF Financial Model Spreadsheet question & enter all 7 Excel formulas
      const sheetNavBtn = page.locator('.palette-btn[aria-label*="Financial Model"]');
      await sheetNavBtn.waitFor({ timeout: 5_000 });
      await sheetNavBtn.click();
      await page.locator('.spreadsheet-box').waitFor({ timeout: 10_000 });

      const formulasToEnter = [
        ['B2', '=B1*0.25'],
        ['C2', '=C1*0.25'],
        ['D2', '=D1*0.25'],
        ['B4', '=B2-B3'],
        ['C4', '=C2-C3'],
        ['D4', '=D2-D3'],
        ['B5', '=SUM(B4:D4)'],
      ];

      for (let i = 0; i < formulasToEnter.length; i += 1) {
        const [cellRef, formula] = formulasToEnter[i];
        const cellBtn = page.locator(`button.spreadsheet-cell-display[aria-label*="(${cellRef})"]`);
        await cellBtn.click();
        const cellInput = page.locator(`input.spreadsheet-cell-input[aria-label*="(${cellRef})"]`);
        await cellInput.waitFor({ timeout: 5_000 });
        await cellInput.fill(formula);
        if (i === formulasToEnter.length - 1) {
          const sheetSavePromise = page.waitForResponse(
            (res) => res.url().includes(`/api/sessions/${capstoneSessionId}/answers`) && res.status() === 200,
            { timeout: 10_000 }
          );
          await cellInput.press('Enter');
          await sheetSavePromise;
        } else {
          await cellInput.press('Enter');
        }
      }

      // Verify live computed $59.25M & 7/7 cells filled render directly inside the DCF grid!
      await page.locator('.spreadsheet-header', { hasText: /7\/7 cells filled/i }).waitFor({ timeout: 5_000 });
      const gridText = await page.locator('table.spreadsheet-table').innerText();
      assert.ok(gridText.includes('$25.00M'), `Expected $25.00M EBITDA Y1 in grid, got: ${gridText}`);
      assert.ok(gridText.includes('$28.75M'), `Expected $28.75M EBITDA Y2 in grid, got: ${gridText}`);
      assert.ok(gridText.includes('$32.50M'), `Expected $32.50M EBITDA Y3 in grid, got: ${gridText}`);
      assert.ok(gridText.includes('$59.25M'), `Expected live computed $59.25M cumulative 3-yr FCF in grid, got: ${gridText}`);

      // 4. Navigate to the Executive Board Memo Essay question
      const essayNavBtn = page.locator('.palette-btn[aria-label*="Executive Memo"]');
      await essayNavBtn.waitFor({ timeout: 5_000 });
      await essayNavBtn.click();
      const essayTextarea = page.locator('textarea.essay-textarea');
      await essayTextarea.waitFor({ timeout: 10_000 });

      // Dispatch a REAL paste event on the textarea -> MUST be blocked & notice MUST display!
      const pasteDefaultPrevented = await essayTextarea.evaluate((el) => {
        el.focus();
        const ev = new Event('paste', { bubbles: true, cancelable: true });
        el.dispatchEvent(ev);
        return ev.defaultPrevented;
      });
      assert.equal(pasteDefaultPrevented, true, 'Paste event on Executive Board Memo textarea must be prevented');
      await page
        .locator('.essay-paste-notice', { hasText: /External paste disabled for authorship integrity/i })
        .waitFor({ timeout: 5_000 });
      await page.locator('.essay-telemetry-bar', { hasText: /Paste Blocked:\s*1/i }).waitFor({ timeout: 5_000 });

      // Type a genuine executive board memo response into the editor & verify persistence
      const executiveMemoText =
        'TO: Meridian Logistics Board. Allocate $34M of our $59.25M cumulative three-year Unlevered FCF to automated cold-chain hubs clearing our 9.40% WACC hurdle, maintain $15M in balance-sheet liquidity reserves, and deploy $10.25M in flexible share repurchases while reinforcing proprietary VRIO route-density switching costs against low-cost digital entrants.';
      await essayTextarea.click();
      const essaySavePromise = page.waitForResponse(
        (res) => res.url().includes(`/api/sessions/${capstoneSessionId}/answers`) && res.status() === 200,
        { timeout: 10_000 }
      );
      await essayTextarea.pressSequentially(executiveMemoText, { delay: 4 });
      await essayTextarea.blur();
      await essaySavePromise;

      // 5. Submit the MBA 690 Capstone exam & verify mixed auto-graded + pending Faculty Rubric receipt
      await page.getByRole('button', { name: /Finish & Submit Exam/i }).click();
      await page.locator('#submit-confirm-title').waitFor({ timeout: 5_000 });
      await page.getByRole('button', { name: /Confirm Final Submission/i }).click();

      await page.getByText(/Official Examination Receipt/i).waitFor({ timeout: 15_000 });
      await page.locator('.badge', { hasText: /FACULTY RUBRIC PENDING \(1\)/i }).waitFor({ timeout: 10_000 });
      await page.getByText(/Provisional Auto-Graded Score/i).waitFor({ timeout: 5_000 });
      await page.getByText(/1 essay pending faculty rubric/i).waitFor({ timeout: 5_000 });
      await page.getByText(/7\/7 target cells matched/i).waitFor({ timeout: 5_000 });
      await page.getByText(/Verified \(20\/20 pts\)/i).waitFor({ timeout: 5_000 });
      await page.getByText(/Pending Faculty Rubric \(20 pts\)/i).waitFor({ timeout: 5_000 });
    } finally {
      if (companionPage) await companionPage.close().catch(() => {});
      await page.close().catch(() => {});
    }
  });

  it('7. v5.0 Proctor Faculty Rubric Grader E2E in Chrome (/proctor): Inspect priya-690-demo, Verify 7/7 DCF PASS & Essay Authorship Forensics, Score All 3 Criteria & Save Rubric Grade', { timeout: 60_000 }, async () => {
    const page = await context.newPage();
    attachErrorCollectors(page, 'proctor-rubric');

    try {
      await page.goto(`${baseUrl}/proctor`, { waitUntil: 'networkidle' });
      await page.getByRole('heading', { name: /Live Proctor & Forensic Review Command Center/i }).waitFor({ timeout: 10_000 });

      await page.getByRole('tab', { name: /Forensic Inspector/i }).click();
      const sessionSelect = page.locator('#forensic-session-select');
      await sessionSelect.waitFor({ timeout: 10_000 });

      // Inspect seeded priya-690-demo session
      await sessionSelect.selectOption('priya-690-demo');
      await page.getByRole('heading', { name: /Priya Patel/i }).waitFor({ timeout: 10_000 });
      await page.locator('.audit-chain-card--valid', { hasText: /SHA-256 Hash Chain Verified/i }).waitFor({ timeout: 10_000 });

      // Assert 7/7 DCF Spreadsheet target checks & PASS badges render
      await page.locator('.badge', { hasText: /7\/7 TARGETS PASSED/i }).waitFor({ timeout: 10_000 });
      const passBadges = page.locator('.rubric-card table.data-table .badge', { hasText: /PASS/i });
      assert.equal(await passBadges.count(), 7, 'Expected 7 PASS target check badges for priya-690-demo DCF model');
      await page.locator('.rubric-card table.data-table', { hasText: /\$59\.25M/ }).waitFor({ timeout: 5_000 });

      // Assert Essay Authorship Forensics strip renders (CSS .kpi-label renders uppercase via text-transform)
      const forensicsStrip = page.locator('[aria-label="Keystroke Authorship Forensics"]');
      await forensicsStrip.waitFor({ timeout: 10_000 });
      const forensicsText = await forensicsStrip.innerText();
      assert.match(forensicsText, /Typing WPM/i, `Expected Typing WPM KPI in Essay Authorship Forensics, got: ${forensicsText}`);
      assert.match(forensicsText, /Revision Ratio/i, `Expected Revision Ratio KPI in Essay Authorship Forensics, got: ${forensicsText}`);
      assert.match(forensicsText, /Paste Blocks/i, `Expected Paste Blocks KPI in Essay Authorship Forensics, got: ${forensicsText}`);
      assert.match(forensicsText, /Authorship Score/i, `Expected Authorship Score KPI in Essay Authorship Forensics, got: ${forensicsText}`);

      // Update rubric scores across all 3 criteria (7.5 + 6.5 + 4.5 = 18.5 / 20 pts) + feedback
      await page.locator('input.rubric-num-input[aria-label="Quantitative Financial Justification awarded points"]').fill('7.5');
      await page.locator('input.rubric-num-input[aria-label="Competitive Advantage & Risk Mitigation awarded points"]').fill('6.5');
      await page.locator('input.rubric-num-input[aria-label="Executive Structure & Clarity awarded points"]').fill('4.5');
      await page
        .locator('#rubric-feedback-mba690-q4')
        .fill('Headless Chrome E2E Rubric Evaluation: Disciplined 9.40% WACC hurdle analysis, $59.25M FCF sizing, and crisp VRIO moat defense.');

      const gradePromise = page.waitForResponse(
        (res) =>
          res.url().includes('/api/sessions/priya-690-demo/grade-rubric') &&
          res.request().method() === 'POST' &&
          res.status() === 200,
        { timeout: 10_000 }
      );
      await page.getByRole('button', { name: /Save Rubric Grade/i }).click();
      const gradeJson = await (await gradePromise).json();
      assert.equal(gradeJson.rubricGrades['mba690-q4'].awardedPoints, 18.5);
      assert.equal(gradeJson.scorePercent, 98.5, `Expected combined scorePercent=98.5 (98.5/100), got ${gradeJson.scorePercent}`);

      // Confirm UI reflects saved rubric grade & status callout
      await page.getByText(/Rubric grade saved \(18\.5\/20 pts\)/i).waitFor({ timeout: 10_000 });
      await page.locator('.badge', { hasText: /RUBRIC GRADED:\s*18\.5\/20 PTS/i }).waitFor({ timeout: 5_000 });
    } finally {
      await page.close().catch(() => {});
    }
  });

  it('8. v5.0 Admin Multi-Provider VLM/LLM Console E2E in Chrome (/admin): AI Adjudicator Dry-Run, 5-Provider Switching, Save & Clean Restore of local_expert_engine', { timeout: 60_000 }, async () => {
    const page = await context.newPage();
    attachErrorCollectors(page, 'admin-llm');

    try {
      await page.goto(`${baseUrl}/admin`, { waitUntil: 'networkidle' });
      await page.getByRole('heading', { name: /Admin Console, SEB Lockdown/i }).waitFor({ timeout: 10_000 });

      // Open AI Adjudicator (VLM/LLM) tab
      await page.getByRole('tab', { name: /AI Adjudicator \(VLM\/LLM\)/i }).click();
      await page.getByRole('heading', { name: /AI Adjudicator \(VLM\/LLM\) Provider Configuration/i }).waitFor({ timeout: 10_000 });

      // 1. Run "Test Connection & Dry-Run Adjudication" on built-in Local Expert Engine
      await page.getByRole('button', { name: /Test Connection & Dry-Run Adjudication/i }).click();
      await page.getByText(/Provider Connection & Dry-Run Adjudication Verified/i).waitFor({ timeout: 10_000 });
      await page.locator('.badge', { hasText: /VERDICT:\s*CLEAR/i }).waitFor({ timeout: 5_000 });
      await page.locator('.badge', { hasText: /\d+\s*ms/i }).waitFor({ timeout: 5_000 });

      // 2. Switch across cloud & local provider cards and verify default endpoints & models populate cleanly
      const providerGrid = page.locator('[role="radiogroup"][aria-label="VLM and LLM Providers"]');

      await providerGrid.getByRole('radio', { name: /OpenAI \/ OpenRouter/i }).click();
      assert.equal(await page.locator('#llm-model-input').inputValue(), 'gpt-4o-mini');
      assert.equal(await page.locator('#llm-endpoint-input').inputValue(), 'https://api.openai.com/v1');

      await providerGrid.getByRole('radio', { name: /Anthropic Claude/i }).click();
      assert.equal(await page.locator('#llm-model-input').inputValue(), 'claude-sonnet-4-20250514');
      assert.equal(await page.locator('#llm-endpoint-input').inputValue(), 'https://api.anthropic.com/v1');

      await providerGrid.getByRole('radio', { name: /Google Gemini/i }).click();
      assert.equal(await page.locator('#llm-model-input').inputValue(), 'gemini-2.5-flash');
      assert.equal(await page.locator('#llm-endpoint-input').inputValue(), 'https://generativelanguage.googleapis.com/v1beta');

      await providerGrid.getByRole('radio', { name: /Self-Hosted Ollama \/ vLLM/i }).click();
      assert.equal(await page.locator('#llm-model-input').inputValue(), 'qwen3-vl:8b');
      assert.equal(await page.locator('#llm-endpoint-input').inputValue(), 'http://127.0.0.1:11434/v1');

      // 3. Save Ollama provider settings & verify persisted confirmation
      await page.getByRole('button', { name: /Save Adjudicator Settings/i }).click();
      await page.getByText(/Saved Tier 3 AI Adjudicator settings \(ollama · qwen3-vl:8b\)/i).waitFor({ timeout: 10_000 });

      // 4. Cleanly switch back to Local Expert Engine, save, and confirm restoration via REST API
      await providerGrid.getByRole('radio', { name: /Local Expert Engine/i }).click();
      await page.getByRole('button', { name: /Save Adjudicator Settings/i }).click();
      await page
        .getByText(/Saved Tier 3 AI Adjudicator settings \(local_expert_engine · local-multimodal-expert-v4\)/i)
        .waitFor({ timeout: 10_000 });

      const finalCfg = await fetch(`${baseUrl}/api/admin/llm-config`).then((r) => r.json());
      assert.equal(finalCfg.provider, 'local_expert_engine');
      assert.equal(finalCfg.enabled, false);
    } finally {
      await page.close().catch(() => {});
    }
  });

  it('9. Zero uncaught browser pageerrors & zero actionable console errors across every route (/, /exam/:id, /companion/:code, /proctor, /admin)', () => {
    const expectedAdmin401Errors = allConsoleErrors.filter(
      (msg) => msg.includes('[admin-addons]') && msg.includes('401 (Unauthorized)')
    );
    assert.ok(
      expectedAdmin401Errors.length <= 2,
      `Expected at most 2 intentional tampered-signature 401 browser network logs in Test 5, got ${expectedAdmin401Errors.length}`
    );

    const actionableConsoleErrors = allConsoleErrors.filter(
      (msg) =>
        !msg.includes('INFO: Created TensorFlow Lite XNNPACK delegate for CPU') &&
        !(msg.includes('[lease-conflict]') && msg.includes('409 (Conflict)')) &&
        !(msg.includes('[admin-addons]') && msg.includes('401 (Unauthorized)'))
    );
    assert.equal(
      allPageErrors.length,
      0,
      `Uncaught browser pageerror(s) detected:\n${allPageErrors.join('\n')}`
    );
    assert.equal(
      actionableConsoleErrors.length,
      0,
      `Unexpected browser console.error(s) detected:\n${actionableConsoleErrors.join('\n')}`
    );
  });
});

