/**
 * VeritasProctor v6.0 — Real Headless Chrome End-to-End Browser Verification Suite
 * ================================================================================
 * Launches REAL `/usr/bin/google-chrome` via `playwright-core` against our live
 * production Express + WebSocket server serving the built Vite SPA (`client/dist`)
 * backed by an isolated temporary SQLite database.
 *
 * Covers:
 *   1. Zero uncaught `pageerror`s across ALL 6 routes (`/`, `/exam/:id`, `/companion/:code`, `/proctor`, `/gradebook`, `/admin`)
 *   2. Real browser ONNX Runtime Web Worker + WASM loading & inference of `/models/integrity_temporal_tcn.onnx`
 *   3. Full Student Onboarding (Marcus Chen, ADA neurodivergent_gaze) + Real Dual-Tab Companion Pairing
 *   4. Active Exam Room (v4.0 + v6.0): MCQ Answer Choice Strikethrough (without selection), `Pose-33` badge,
 *      shuffled MCQ answers, ForensicWatermarkOverlay canvas, LiveTelemetryHud deterministic telemetry,
 *      REAL F5 `page.reload()` crash recovery, ADA Supervised Break + Re-Verify Identity, Red-Team HUD triggers
 *      (`phone_detected`, `behavioral_flip`, `banned_agent_process`, AND v6.0 `Simulate Arm Out-of-Sight + Evidence
 *      Snapshot & Clip` uploading both an annotated snapshot AND real WebM incident video clip), Final Submission
 *      + Tier 3 Adjudication, and Student Appeal
 *   5. Proctor Command Center (`/proctor`): Forensic Inspector for Marcus + `elena-640-demo`,
 *      24-Cell Spatial Eye-Focus Heatmap + 4 off-screen perimeter indicators, Cohort Z-Score strip,
 *      Per-Question Micro-Timeline table, Deterministic Findings, SHA-256 Hash Chain Verified badge,
 *      Student Due-Process Appeal display, and MBA 640 Psychometrics
 *   6. Admin Console (`/admin`): 10-model Edge AI Registry (including `pose_landmarker_lite.task`) + Zero AGPL-3.0,
 *      Live SEB Crypto Verifier, LTI 1.3 RS256 OIDC->JWT Launch + AGS 2.0, Dual-Layer Watermark Forensics Decoders,
 *      AND Downloadable Add-Ons tab (Browser Guard MV3 Extension + Sentinel Secure Browser v6.0 & Attestation)
 *   7. v5.0 MBA 690 Executive Capstone Multi-Format Flow in Chrome: 3-Year DCF Excel formulas (`$59.25M`),
 *      Executive Board Memo paste-blocking & authorship telemetry, and mixed auto-graded + pending Faculty Rubric
 *   8. v5.0 Proctor Faculty Rubric Grader (`/proctor`) on `priya-690-demo`
 *   9. v5.0 Admin Multi-Provider VLM/LLM Console (`/admin`)
 *  10. v6.0 Proctor Command Center (`/proctor`): Live Fleet Real-Time Questionable Evidence Snapshot Feed +
 *      "Warn: Keep Arms Visible" action, AND Forensic Inspector Recorded Incident Video & Annotated Snapshot
 *      Review panel (`<video src="/api/media/clips/...">`, HTTP 206, seeded snapshots & Zoom Lightbox)
 *  11. v6.0 Institutional MBA Gradebook (`/gradebook`): KPI strip, Students × Exams matrix, Flat Curve + Reset,
 *      Per-Question Item Regrade + Restore, Audited Override modal, `/api/gradebook/export.csv` (`200 text/csv`),
 *      and Batch LTI 1.3 AGS 2.0 Passback Preview
 */

import { describe, it, before, after } from 'node:test';
import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';

import { createServer } from '../server/index.js';
import { RECORDINGS_DIR } from '../server/routes/media.js';
import { buildAndroidCanonicalBody } from '../server/routes/downloads.js';
import { hmacSha256Hex } from '../server/services/crypto.js';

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
  'integrity_temporal_tcn_v7.onnx',
  'minifasnet_v2.onnx',
  'pose_landmarker_lite.task',
  'silero_vad.onnx',
  'yolox_nano.onnx',
];

describe('Suite 15 — Real Headless Chrome 158 Full-Stack Browser E2E Verification (v9.0)', { timeout: 360_000 }, () => {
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
    if (marcusSessionId) {
      const marcusClipDir = path.resolve(RECORDINGS_DIR, marcusSessionId);
      if (fs.existsSync(marcusClipDir)) {
        fs.rmSync(marcusClipDir, { recursive: true, force: true });
      }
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

      // Verify BOTH v7 `/models/integrity_temporal_tcn_v7.onnx` AND v2 `/models/integrity_temporal_tcn.onnx` fetched HTTP 200 in Chrome!
      assert.equal(
        modelResponses.get('/models/integrity_temporal_tcn_v7.onnx'),
        200,
        `Expected Chrome to fetch /models/integrity_temporal_tcn_v7.onnx with HTTP 200, got: ${JSON.stringify([...modelResponses.entries()])}`
      );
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

      // Verify HUD shows real ONNX Worker / ONNX WASM, Neuro-Sym 30x32 (or TCN-30x24) & EU AI Act Art.5 cleanly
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
      assert.ok(
        hudText.includes('Neuro-Sym 30×32') || hudText.includes('TCN-30×24'),
        `Expected Neuro-Sym 30×32 or TCN-30×24 badge in HUD, got: ${hudText}`
      );
      assert.ok(
        hudText.includes('Neuro-Sym 30×32'),
        `Expected active v7.0 Neuro-Sym 30×32 chip in HUD, got: ${hudText}`
      );
      assert.ok(
        resilienceText.includes('EU AI Act Art.5'),
        `Expected v7.0 EU AI Act Art.5 compliance chip in HUD, got: ${resilienceText}`
      );
      assert.ok(hudText.includes('Pose-33'), 'Expected v6.0 Pose-33 badge in HUD');
      assert.ok(hudText.includes('Gaze Calibrated'), 'Expected Gaze Calibrated chip in HUD');
      assert.ok(hudText.includes('Paired'), 'Expected Paired companion status in HUD');

      // v4.0 + v6.0 LiveTelemetryHud deterministic telemetry pills, body visibility & companion agent chip
      assert.ok(resilienceText.includes('Window Active'), `Expected "Window Active" pill in HUD, got: ${resilienceText}`);
      assert.ok(resilienceText.includes('On-Screen'), `Expected "On-Screen" pill in HUD, got: ${resilienceText}`);
      assert.ok(resilienceText.includes('Cursor Exits'), `Expected "Cursor Exits" pill in HUD, got: ${resilienceText}`);
      assert.ok(
        resilienceText.includes('Arms & Torso: Visible') || resilienceText.includes('Out of Sight:'),
        `Expected v6.0 Pose-33 visibility status pill in HUD, got: ${resilienceText}`
      );
      assert.ok(
        /Web-Only Mode|Browser Guard MV3|Desktop Sentinel/i.test(resilienceText),
        `Expected companion agent status chip in HUD, got: ${resilienceText}`
      );

      // v7.0 ExamSoft-Style Question Vignette Highlighter (preserves zero-width steganographic watermark verbatim!)
      // Advance endOffset across ~18 *visible* (non-zero-width) characters so stems starting with "A " never land solely inside the 1st watermark anchor.
      const selectedPhrase = await page.locator('.question-stem').evaluate((stemEl) => {
        const walker = document.createTreeWalker(stemEl, NodeFilter.SHOW_TEXT);
        const textNode = walker.nextNode();
        if (!textNode || !textNode.nodeValue) return '';
        const val = textNode.nodeValue;
        const zwRe = /[\u200B-\u200F\u2060\uFEFF]/;
        let visibleCount = 0;
        let endOffset = 0;
        while (endOffset < val.length && visibleCount < 18) {
          if (!zwRe.test(val[endOffset])) visibleCount += 1;
          endOffset += 1;
        }
        if (visibleCount < 4) return '';
        const range = document.createRange();
        range.setStart(textNode, 0);
        range.setEnd(textNode, endOffset);
        const sel = window.getSelection();
        sel.removeAllRanges();
        sel.addRange(range);
        return sel.toString().replace(/[\u200B-\u200F\u2060\uFEFF]/g, '').trim();
      });
      assert.ok(selectedPhrase.length >= 2, `Expected non-empty phrase selected inside .question-stem, got "${selectedPhrase}"`);
      await page.getByRole('button', { name: /Highlight Selection/i }).click();
      const highlightMark = page.locator('.question-stem mark.stem-highlight');
      await highlightMark.first().waitFor({ timeout: 5_000 });
      assert.ok((await highlightMark.count()) >= 1, 'Expected <mark class="stem-highlight"> after clicking Highlight Selection');
      const stemHasWatermark = await page.locator('.question-stem').evaluate((el) =>
        /[\u200B-\u200D\uFEFF]/.test(el.textContent || '')
      );
      assert.equal(stemHasWatermark, true, 'Question vignette highlighter must preserve invisible steganographic watermark characters verbatim');
      await page.getByRole('button', { name: /Clear Highlights/i }).click();
      assert.equal(await highlightMark.count(), 0, 'Clicking Clear Highlights must remove all <mark class="stem-highlight"> tags');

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

      // v6.0 ExamSoft-Parity MCQ Answer Choice Strikethrough: crosses out Option C WITHOUT selecting it!
      const q1Options = page.locator('.option-list button[role="radio"]');
      assert.equal(await q1Options.count(), 4, 'Expected 4 shuffled MCQ options on Q1');
      assert.equal(await page.locator('.option-list button[role="radio"][aria-checked="true"]').count(), 0);
      const strikeBtnC = page.locator('button.option-strike-btn[aria-label="Strike through choice C"]');
      await strikeBtnC.click();
      const optionRowC = page.locator('.option-list .option-row-wrap').nth(2);
      const rowCClass = (await optionRowC.getAttribute('class')) || '';
      assert.ok(rowCClass.includes('option-row--eliminated'), `Expected Option C crossed out with option-row--eliminated, got: ${rowCClass}`);
      assert.equal(
        await page.locator('.option-list button[role="radio"][aria-checked="true"]').count(),
        0,
        'Striking through an answer choice must NOT select it!'
      );
      await page.locator('button.option-strike-btn[aria-label="Restore choice C"]').click();
      const restoredRowCClass = (await optionRowC.getAttribute('class')) || '';
      assert.equal(restoredRowCClass.includes('option-row--eliminated'), false, 'Restoring Option C must clear strikethrough');

      // Answer Question 1 (select first displayed shuffled option) and wait for persistence API 200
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

      // v7.0 AES-256-GCM Encrypted Offline Recovery Backup Download (.veritas.json)
      const downloadPromise = page.waitForEvent('download', { timeout: 15_000 });
      await page.getByRole('button', { name: /Save Encrypted Backup/i }).click();
      const backupDownload = await downloadPromise;
      assert.match(
        backupDownload.suggestedFilename(),
        /^veritas-recovery-.*\.veritas\.json$/,
        `Unexpected encrypted backup filename: ${backupDownload.suggestedFilename()}`
      );
      const backupFilePath = await backupDownload.path();
      if (backupFilePath) {
        const backupJson = JSON.parse(fs.readFileSync(backupFilePath, 'utf8'));
        assert.equal(backupJson.format, 'veritas-recovery-v1');
        assert.equal(backupJson.alg, 'AES-256-GCM');
        assert.equal(backupJson.kdf, 'PBKDF2-SHA256');
        assert.equal(backupJson.sessionId, marcusSessionId);
        assert.match(backupJson.payloadSha256, /^[a-f0-9]{64}$/);
      }
      await page.getByText(/AES-256-GCM Encrypted Recovery File Saved/i).waitFor({ timeout: 10_000 });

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

      // v6.0 Red-Team Trigger 3: Simulate Arm Out-of-Sight + Evidence Snapshot & Clip
      const armEventPromise = page.waitForResponse(
        (res) => {
          if (
            !res.url().includes(`/api/sessions/${marcusSessionId}/events`) ||
            res.request().method() !== 'POST' ||
            res.status() !== 201
          ) {
            return false;
          }
          try {
            const body = JSON.parse(res.request().postData() || '{}');
            return body.eventType === 'body_part_out_of_sight';
          } catch {
            return false;
          }
        },
        { timeout: 15_000 }
      );
      const armClipPromise = page.waitForResponse(
        (res) =>
          res.url().includes(`/api/sessions/${marcusSessionId}/media/chunks`) &&
          res.request().method() === 'POST' &&
          res.status() === 201,
        { timeout: 20_000 }
      );

      await page.getByRole('button', { name: /Simulate Arm Out-of-Sight \+ Evidence Snapshot & Clip/i }).click();

      // Verify live body-part coaching/warning banner displays immediately above the question card
      const bodyBanner = page.locator('.body-warning-banner');
      await bodyBanner.waitFor({ timeout: 10_000 });
      const bannerText = await bodyBanner.innerText();
      assert.match(bannerText, /Left arm and hand are no longer visible/i, `Unexpected body warning banner text: ${bannerText}`);

      // Verify BOTH annotated evidence snapshot event AND incident video clip uploaded cleanly!
      const armEventJson = await (await armEventPromise).json();
      assert.equal(armEventJson.event.eventType, 'body_part_out_of_sight');
      assert.ok(
        typeof armEventJson.event.snapshotData === 'string' && armEventJson.event.snapshotData.startsWith('data:image/'),
        'Expected annotated snapshotData uploaded on arm_out_of_sight trigger'
      );

      const armClipJson = await (await armClipPromise).json();
      assert.equal(armClipJson.clip.clipType, 'incident_clip');
      assert.ok(armClipJson.clip.sizeBytes > 0, 'Expected non-empty uploaded WebM incident clip');
      assert.ok(armClipJson.streamUrl.startsWith('/api/media/clips/'));

      const marcusMedia = await fetch(`${baseUrl}/api/sessions/${encodeURIComponent(marcusSessionId)}/media`).then((r) => r.json());
      assert.ok(marcusMedia.clips.length >= 1, 'Expected >= 1 incident video clip persisted for Marcus session');
      assert.ok(marcusMedia.snapshots.length >= 1, 'Expected >= 1 annotated evidence snapshot persisted for Marcus session');

      // v7.0 Red-Team Trigger 4: Simulate Renamed Stealth Overlay + Ollama :11434 -> live GDPR Art. 22 Symbolic Rule Trace
      await page.getByRole('button', { name: /Simulate Renamed Stealth Overlay \+ Ollama :11434/i }).click();
      const gdprTraceCallout = page.locator('[aria-label="GDPR Article 22 Symbolic Rule Trace"]');
      await gdprTraceCallout.waitFor({ timeout: 10_000 });
      const gdprTraceText = await gdprTraceCallout.innerText();
      assert.ok(gdprTraceText.includes('GDPR Art. 22 Symbolic Rule Trace'), `Expected GDPR Art. 22 heading, got: ${gdprTraceText}`);
      assert.ok(gdprTraceText.includes('R1_OS_OVERLAY_OR_LLM_PORT'), `Expected R1_OS_OVERLAY_OR_LLM_PORT in live HUD trace, got: ${gdprTraceText}`);
      assert.ok(gdprTraceText.includes('No Emotion AI (Art. 5)'), `Expected Art. 5 no-emotion chip in trace, got: ${gdprTraceText}`);
      await page.waitForTimeout(300);

      await page.getByRole('button', { name: /^Submit Exam$/i }).click();
      await page.locator('#submit-confirm-title').waitFor({ timeout: 5_000 });
      await page.getByRole('button', { name: /Confirm Final Submission/i }).click();

      // Assert Official Examination Receipt, Tier 3 Adjudication & v7.0 MBA Competency Strengths Report render
      await page.getByText(/Official Examination Receipt/i).waitFor({ timeout: 15_000 });
      await page.getByText(/MBA Assessment Score/i).waitFor({ timeout: 5_000 });
      await page.getByText(/Tier 3 AI Adjudication/i).waitFor({ timeout: 5_000 });

      const strengthsSection = page.locator('[aria-label="MBA Competency Strengths and Growth Opportunities"]');
      await strengthsSection.waitFor({ timeout: 15_000 });
      await strengthsSection.getByRole('heading', { name: /MBA Competency Strengths & Growth Opportunities/i }).waitFor({ timeout: 5_000 });
      await strengthsSection.getByText(/Strengths \(≥80%\)/i).waitFor({ timeout: 10_000 });
      await strengthsSection.getByText(/Opportunities \(<65%\)/i).waitFor({ timeout: 5_000 });
      await strengthsSection.getByText(/Tailored MBA Study Recommendations/i).waitFor({ timeout: 10_000 });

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

      // 1. Inspect Marcus Chen's newly submitted session (including v4.0 + v7.0 synced violations & GDPR Art. 22 card)
      await sessionSelect.selectOption(marcusSessionId);
      await page.getByRole('heading', { name: /Marcus Chen/i }).waitFor({ timeout: 10_000 });
      await page.locator('.audit-chain-card--valid', { hasText: /SHA-256 Hash Chain Verified/i }).waitFor({ timeout: 10_000 });
      await page.getByText(/Student Due-Process Context \/ Appeal/i).waitFor({ timeout: 10_000 });
      await page.getByText(appealStatementText).waitFor({ timeout: 10_000 });
      await page.getByText(/PROHIBITED OS PROCESS: RuntimeBroker/i).waitFor({ timeout: 10_000 });

      // Verify v7.0 GDPR Art. 22 & EU AI Act Compliance Card renders on Marcus's dossier with R1_OS_OVERLAY_OR_LLM_PORT
      const gdprCard = page.locator('[aria-label="GDPR Article 22 and EU AI Act Compliance"]');
      await gdprCard.waitFor({ timeout: 10_000 });
      const gdprCardText = await gdprCard.innerText();
      assert.ok(gdprCardText.includes('GDPR Art. 22 & EU AI Act Compliance'), `Expected GDPR compliance card title, got: ${gdprCardText}`);
      assert.ok(gdprCardText.includes('ART. 5 COMPLIANT'), `Expected ART. 5 COMPLIANT badge, got: ${gdprCardText}`);
      assert.ok(gdprCardText.includes('Permanently Disabled (Art. 5(1)(f))'), `Expected Art. 5(1)(f) emotion ban text, got: ${gdprCardText}`);
      assert.ok(gdprCardText.includes('R1_OS_OVERLAY_OR_LLM_PORT'), `Expected persisted R1_OS_OVERLAY_OR_LLM_PORT rule on Marcus GDPR card, got: ${gdprCardText}`);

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

      // 3. Switch to Psychometric Item Analytics tab for MBA 640 (v7.0 Cronbach's Alpha, Point-Biserial, Alpha-if-Deleted, Distractor Efficiency)
      await page.getByRole('tab', { name: /Psychometric Item Analytics/i }).click();
      const psychoSelect = page.locator('#psycho-exam-select');
      await psychoSelect.waitFor({ timeout: 10_000 });
      await psychoSelect.selectOption('mba-640-midterm');
      await page.getByText(/Graded Submissions/i).waitFor({ timeout: 10_000 });
      await page.getByText(/Cronbach’s Alpha \(α\)/i).waitFor({ timeout: 10_000 });
      await page.getByText(/KR-20 Reliability/i).waitFor({ timeout: 10_000 });
      const psychoTable = page.locator('table.psycho-table');
      await psychoTable.waitFor({ timeout: 10_000 });
      const psychoHeaderText = await psychoTable.locator('thead').innerText();
      assert.match(psychoHeaderText, /Point-Biserial/i, `Expected Point-Biserial column header, got: ${psychoHeaderText}`);
      assert.match(psychoHeaderText, /Alpha-if-Deleted/i, `Expected Alpha-if-Deleted column header, got: ${psychoHeaderText}`);
      assert.match(psychoHeaderText, /Distractor Eff\. %/i, `Expected Distractor Eff. % column header, got: ${psychoHeaderText}`);
      const itemRows = psychoTable.locator('tbody tr');
      assert.equal(await itemRows.count(), 8, 'Expected 8 MBA 640 psychometric item rows');
    } finally {
      await page.close().catch(() => {});
    }
  });

  it('3. Admin Console (/admin) in Chrome: 11-Model Edge AI Registry (Zero AGPL-3.0), Live SEB Crypto Verifier, LTI 1.3 RS256 OIDC->JWT Launch, Visual Micro-Dot Decoder & Privacy/FERPA Retention Governance', { timeout: 60_000 }, async () => {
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

      // 5. v7.0 Privacy, FERPA & Retention tab: EU AI Act Art. 5 hard lock, Save Retention Policy, Preview Retention Sweep (Dry Run)
      await page.getByRole('tab', { name: /Privacy, FERPA & Retention/i }).click();
      const euLockBanner = page.locator('[aria-label="EU AI Act Article 5 Compliance Hard Lock"]');
      await euLockBanner.waitFor({ timeout: 10_000 });
      const euLockText = await euLockBanner.innerText();
      assert.ok(
        euLockText.includes('EU AI Act Article 5(1)(f) Hard Lock') &&
          euLockText.includes('Emotion & Stress Inference Permanently Disabled'),
        `Unexpected EU AI Act Art. 5 hard lock banner text: ${euLockText}`
      );

      await page.locator('#retention-cleared-days').fill('45');
      await page.locator('#retention-flagged-days').fill('120');
      await page.getByRole('button', { name: /Save Retention Policy/i }).click();
      await page.getByText(/Saved institutional FERPA retention policy \(45d cleared \/ 120d flagged\)/i).waitFor({ timeout: 10_000 });

      await page.getByRole('button', { name: /Preview Retention Sweep \(Dry Run\)/i }).click();
      const sweepPanel = page.locator('[aria-label="Retention Sweep Dry-Run Preview Results"]');
      await sweepPanel.waitFor({ timeout: 10_000 });
      const sweepText = await sweepPanel.innerText();
      assert.match(sweepText, /Evaluated Clips/i, `Expected Evaluated Clips KPI in dry-run preview, got: ${sweepText}`);
      assert.match(sweepText, /Eligible to Purge/i, `Expected Eligible to Purge KPI in dry-run preview, got: ${sweepText}`);
      assert.match(sweepText, /Legal-Hold Protected/i, `Expected Legal-Hold Protected KPI in dry-run preview, got: ${sweepText}`);
      assert.match(sweepText, /Retained Within Window/i, `Expected Retained Within Window KPI in dry-run preview, got: ${sweepText}`);

      // Restore standard 30d/90d retention policy cleanly
      await page.locator('#retention-cleared-days').fill('30');
      await page.locator('#retention-flagged-days').fill('90');
      await page.getByRole('button', { name: /Save Retention Policy/i }).click();
      await page.getByText(/Saved institutional FERPA retention policy \(30d cleared \/ 90d flagged\)/i).waitFor({ timeout: 10_000 });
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

  it('5. Admin Console (/admin) v8.0 Downloadable Add-Ons (Android APK, Browser Guard, Sentinel Desktop, Zero-Install PWA Matrix) & Live Cryptographic Agent Attestation (Valid + HTTP 401 Tampered Rejection) in Chrome', { timeout: 60_000 }, async () => {
    const page = await context.newPage();
    attachErrorCollectors(page, 'admin-addons');

    try {
      await page.goto(`${baseUrl}/admin`, { waitUntil: 'networkidle' });
      await page.getByRole('heading', { name: /Admin Console, SEB Lockdown/i }).waitFor({ timeout: 10_000 });

      // Click Downloadable Add-Ons tab
      await page.getByRole('tab', { name: /Downloadable Add-Ons/i }).click();
      await page.getByRole('heading', { name: /VeritasProctor Downloadable Add-Ons & Attestation Center/i }).waitFor({ timeout: 10_000 });

      // Verify v8.0 Native Android Companion (.apk) card + Browser Guard MV3 + Sentinel Desktop cards render
      await page.locator('.addon-card--android').waitFor({ timeout: 10_000 });
      await page.getByText(/VeritasProctor Android Companion \(\.apk\)/i).first().waitFor({ timeout: 10_000 });
      await page.getByText(/VeritasProctor Browser Guard/i).first().waitFor({ timeout: 10_000 });
      await page.getByText(/VeritasProctor Sentinel (Desktop|Secure Browser)/i).first().waitFor({ timeout: 10_000 });

      const apkLink = page.locator('a[href="/api/downloads/companion.apk"]');
      const androidSrcLink = page.locator('a[href="/api/downloads/android-source.zip"]');
      const extLink = page.locator('a[href="/api/downloads/extension.zip"]');
      const deskLink = page.locator('a[href="/api/downloads/desktop-agent.zip"]');
      assert.ok((await apkLink.count()) >= 1, 'Expected /api/downloads/companion.apk download link in Add-Ons tab');
      assert.ok((await androidSrcLink.count()) >= 1, 'Expected /api/downloads/android-source.zip download link in Add-Ons tab');
      assert.ok((await extLink.count()) >= 1, 'Expected /api/downloads/extension.zip download link in Add-Ons tab');
      assert.ok((await deskLink.count()) >= 1, 'Expected /api/downloads/desktop-agent.zip download link in Add-Ons tab');

      // Confirm Android APK, Android Source ZIP, Extension ZIP & Desktop Agent ZIP return HTTP 200 directly via Chrome request context
      const apkResp = await page.request.get(`${baseUrl}/api/downloads/companion.apk`);
      assert.equal(apkResp.status(), 200);
      assert.equal(
        (apkResp.headers()['content-type'] || '').split(';')[0].trim(),
        'application/vnd.android.package-archive'
      );
      assert.match(apkResp.headers()['x-veritas-apk-sha256'] || '', /^[a-f0-9]{64}$/);
      assert.ok((await apkResp.body()).length > 50_000, 'Expected compiled Android APK > 50KB');

      const androidSrcResp = await page.request.get(`${baseUrl}/api/downloads/android-source.zip`);
      assert.equal(androidSrcResp.status(), 200);
      assert.ok((androidSrcResp.headers()['content-type'] || '').includes('application/zip'));

      const extZipResp = await page.request.get(`${baseUrl}/api/downloads/extension.zip`);
      assert.equal(extZipResp.status(), 200);
      assert.ok((extZipResp.headers()['content-type'] || '').includes('application/zip'));
      const deskZipResp = await page.request.get(`${baseUrl}/api/downloads/desktop-agent.zip`);
      assert.equal(deskZipResp.status(), 200);
      assert.ok((deskZipResp.headers()['content-type'] || '').includes('application/zip'));

      // Verify Zero-Install Mobile PWA Callout & Hybrid Deployment Matrix render cleanly
      const pwaCallout = page.locator('[aria-label="Zero-Install Mobile PWA Strategy"]');
      await pwaCallout.waitFor({ timeout: 10_000 });
      const pwaCalloutText = await pwaCallout.innerText();
      assert.ok(pwaCalloutText.includes('Zero-Install Mobile Companion PWA'), `Expected Zero-Install Mobile Companion PWA heading, got: ${pwaCalloutText}`);
      assert.ok(pwaCalloutText.includes('manifest.webmanifest'), 'Expected manifest.webmanifest link in PWA callout');

      const matrixTable = page.locator('table.deployment-matrix-table');
      await matrixTable.waitFor({ timeout: 10_000 });
      const matrixText = await matrixTable.innerText();
      assert.ok(matrixText.includes('Mobile Companion PWA'), 'Deployment Matrix missing Mobile Companion PWA row');
      assert.ok(matrixText.includes('Native Android APK'), 'Deployment Matrix missing Native Android APK row');
      assert.ok(matrixText.includes('Browser Guard MV3'), 'Deployment Matrix missing Browser Guard MV3 row');
      assert.ok(matrixText.includes('Sentinel Desktop v7.0'), 'Deployment Matrix missing Sentinel Desktop v7.0 row');

      // Interactive Test Cryptographic Agent Attestation 1: Native Android Companion (HMAC-SHA256) — Valid 200 + Tampered 401
      await page.getByRole('heading', { name: /Test Cryptographic Agent Attestation/i }).waitFor({ timeout: 10_000 });
      await page.getByRole('button', { name: /Test Android Companion \(HMAC-SHA256\)/i }).click();
      await page.getByText(/VeritasProctor Android Companion Cryptographic Attestation Verified/i).waitFor({ timeout: 10_000 });
      await page.getByText(/HTTP 200 · VERIFIED/i).waitFor({ timeout: 5_000 });

      await page.getByRole('button', { name: /Test Tampered Signature Rejection \(401\)/i }).click();
      await page.getByText(/Tampered Signature Correctly Rejected by Server \(HTTP 401\)/i).waitFor({ timeout: 10_000 });
      await page.getByText(/HTTP 401 · REJECTED/i).waitFor({ timeout: 5_000 });

      // Interactive Test Cryptographic Agent Attestation 2: Browser Guard MV3 Extension (Valid 200 + Tampered 401)
      await page.locator('#att-agent-type').selectOption('extension');

      await page.getByRole('button', { name: /Validate Signed Extension Attestation/i }).click();
      await page.getByText(/VeritasProctor Browser Guard \(MV3\) Cryptographic Attestation Verified/i).waitFor({ timeout: 10_000 });
      await page.getByText(/HTTP 200 · VERIFIED/i).waitFor({ timeout: 5_000 });

      await page.getByRole('button', { name: /Test Tampered Signature Rejection \(401\)/i }).click();
      await page.getByText(/Tampered Signature Correctly Rejected by Server \(HTTP 401\)/i).waitFor({ timeout: 10_000 });
      await page.getByText(/HTTP 401 · REJECTED/i).waitFor({ timeout: 5_000 });

      // Interactive Test Cryptographic Agent Attestation 3: Sentinel Desktop Kiosk & OS Agent (HMAC-SHA256): Valid 200 + Tampered 401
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

  it('8. v9.0 Admin Multi-Provider VLM/LLM Console E2E in Chrome (/admin): AI Adjudicator Dry-Run, 6-Provider Switching (2026 Models + Custom Gateway), Save & Clean Restore of local_expert_engine', { timeout: 60_000 }, async () => {
    const page = await context.newPage();
    attachErrorCollectors(page, 'admin-llm');

    try {
      await page.goto(`${baseUrl}/admin`, { waitUntil: 'networkidle' });
      await page.getByRole('heading', { name: /Admin Console, SEB Lockdown/i }).waitFor({ timeout: 10_000 });

      // Open v9.0 AI Vision & Voice Proctor (BYOK) tab
      await page.getByRole('tab', { name: /AI Vision & Voice Proctor \(BYOK\)/i }).click();
      await page
        .getByRole('heading', { name: /BYOK API Keys, Live Scene Vision & Voice Proctor Control Center/i })
        .waitFor({ timeout: 10_000 });

      // 1. Run "Test Connection & Dry-Run Adjudication" on built-in Local Expert Engine
      await page.getByRole('button', { name: /Test Connection & Dry-Run Adjudication/i }).click();
      await page.getByText(/Provider Connection & Dry-Run Adjudication Verified/i).waitFor({ timeout: 10_000 });
      await page.locator('.badge', { hasText: /VERDICT:\s*CLEAR/i }).waitFor({ timeout: 5_000 });
      await page.locator('.badge', { hasText: /\d+\s*ms/i }).waitFor({ timeout: 5_000 });

      // 2. Switch across all 6 cloud, local & custom OpenAI-compatible provider cards and verify 2026 defaults
      const providerGrid = page.locator('[role="radiogroup"][aria-label="VLM and LLM Providers"]');
      assert.equal(await providerGrid.getByRole('radio').count(), 6, 'Expected all 6 v9.0 BYOK providers');

      await page.getByTestId('llm-provider-card-openai').click();
      assert.equal(await page.locator('#llm-model-input').inputValue(), 'gpt-4.1-mini');
      assert.equal(await page.locator('#llm-endpoint-input').inputValue(), 'https://api.openai.com/v1');

      await page.getByTestId('llm-provider-card-anthropic').click();
      assert.equal(await page.locator('#llm-model-input').inputValue(), 'claude-haiku-4-5');
      assert.equal(await page.locator('#llm-endpoint-input').inputValue(), 'https://api.anthropic.com/v1');

      await page.getByTestId('llm-provider-card-gemini').click();
      assert.equal(await page.locator('#llm-model-input').inputValue(), 'gemini-4-hydrogen');
      assert.equal(await page.locator('#llm-endpoint-input').inputValue(), 'https://generativelanguage.googleapis.com/v1beta');

      await page.getByTestId('llm-provider-card-custom_openai').click();
      assert.equal(await page.locator('#llm-model-input').inputValue(), 'google/gemini-4-hydrogen');
      assert.equal(await page.locator('#llm-endpoint-input').inputValue(), 'https://openrouter.ai/api/v1');

      await page.getByTestId('llm-provider-card-ollama').click();
      assert.equal(await page.locator('#llm-model-input').inputValue(), 'qwen3.8:27b');
      assert.equal(await page.locator('#llm-endpoint-input').inputValue(), 'http://127.0.0.1:11434/v1');

      // 3. Save Ollama provider settings & verify persisted confirmation
      await page.getByRole('button', { name: /Save VLM \/ LLM Configuration/i }).click();
      await page.getByText(/Saved v9\.0 AI Vision & Voice Configuration \(ollama · qwen3\.8:27b/i).waitFor({ timeout: 10_000 });

      // 4. Cleanly switch back to Local Expert Engine, save, and confirm restoration via REST API
      await page.getByTestId('llm-provider-card-local_expert_engine').click();
      await page.getByRole('button', { name: /Save VLM \/ LLM Configuration/i }).click();
      await page
        .getByText(/Saved v9\.0 AI Vision & Voice Configuration \(local_expert_engine · local-multimodal-expert-v4/i)
        .waitFor({ timeout: 10_000 });

      const finalCfg = await fetch(`${baseUrl}/api/admin/llm-config`).then((r) => r.json());
      assert.equal(finalCfg.provider, 'local_expert_engine');
      assert.equal(finalCfg.enabled, false);
    } finally {
      await page.close().catch(() => {});
    }
  });

  it('9. v6.0 Proctor Command Center (/proctor) in Chrome: Live Fleet Questionable Evidence Snapshot Feed + Warn Keep Arms Visible & Forensic Video Player (HTTP 206) + Seeded Snapshots & Zoom Lightbox', { timeout: 60_000 }, async () => {
    const page = await context.newPage();
    attachErrorCollectors(page, 'proctor-v6');

    try {
      await page.goto(`${baseUrl}/proctor`, { waitUntil: 'networkidle' });
      await page.getByRole('heading', { name: /Live Proctor & Forensic Review Command Center/i }).waitFor({ timeout: 10_000 });

      // 1. Live Fleet tab: Real-Time Questionable Evidence Snapshot Feed & "Warn: Keep Arms Visible" action
      const snapshotFeed = page.locator('[aria-label="Real-Time Questionable Evidence Snapshot Feed"]');
      await snapshotFeed.waitFor({ timeout: 10_000 });
      await snapshotFeed.getByText(/Real-Time Questionable Evidence Snapshot Feed/i).waitFor({ timeout: 5_000 });
      const feedCards = snapshotFeed.locator('.snapshot-feed-card');
      await feedCards.first().waitFor({ timeout: 10_000 });
      assert.ok((await feedCards.count()) >= 1, 'Expected >= 1 questionable evidence snapshot card in Live Fleet feed');

      const warnControlPromise = page.waitForResponse(
        (res) =>
          /\/api\/sessions\/[^/]+\/proctor-action$/.test(new URL(res.url()).pathname) &&
          res.request().method() === 'POST' &&
          res.status() === 200,
        { timeout: 10_000 }
      );
      await feedCards.first().getByRole('button', { name: /Warn: Keep Arms Visible/i }).click();
      const warnResp = await warnControlPromise;
      const warnReqBody = JSON.parse(warnResp.request().postData() || '{}');
      assert.equal(warnReqBody.action, 'warn');
      assert.equal(warnReqBody.warningCategory, 'body_visibility');
      await page.getByText(/Dispatched "Keep Arms Visible" framing warning/i).waitFor({ timeout: 10_000 });

      // 2. Forensic Session Inspector on elena-640-demo: Recorded Incident Video & Annotated Snapshot Review + Lightbox
      await page.getByRole('tab', { name: /Forensic Inspector/i }).click();
      const sessionSelect = page.locator('#forensic-session-select');
      await sessionSelect.waitFor({ timeout: 10_000 });
      await sessionSelect.selectOption('elena-640-demo');

      const mediaPanel = page.locator('[aria-label="Recorded Incident Video and Annotated Snapshot Review"]');
      await mediaPanel.waitFor({ timeout: 10_000 });
      await mediaPanel.getByRole('heading', { name: /Recorded Incident Video & Annotated Snapshot Review/i }).waitFor({ timeout: 5_000 });

      // Verify v7.0 FERPA Legal Hold Lock toggle (Enable -> Active -> Release -> Standard)
      const legalHoldBar = mediaPanel.locator('[aria-label="FERPA Legal Hold Protection"]');
      await legalHoldBar.waitFor({ timeout: 10_000 });
      await legalHoldBar.getByRole('button', { name: /Enable Legal Hold/i }).click();
      await legalHoldBar.getByText(/LEGAL HOLD ACTIVE — Auto-Purge Blocked/i).waitFor({ timeout: 10_000 });
      await legalHoldBar.getByRole('button', { name: /Release Legal Hold/i }).click();
      await legalHoldBar.getByText(/Standard Retention/i).waitFor({ timeout: 10_000 });

      // Verify HTML5 <video src="/api/media/clips/..."> renders & supports HTTP 206 byte-range streaming + FERPA playback log
      const videoEl = mediaPanel.locator('video.forensic-video-player');
      await videoEl.waitFor({ timeout: 10_000 });
      const videoSrc = await videoEl.getAttribute('src');
      assert.match(videoSrc || '', /^\/api\/media\/clips\/.+/, `Expected <video src="/api/media/clips/...">, got: ${videoSrc}`);

      const rangeResp = await page.request.get(`${baseUrl}${videoSrc}`, {
        headers: {
          Range: 'bytes=0-63',
          'X-Veritas-Actor': 'Dr. Arthur Reynolds',
          'X-Veritas-Role': 'proctor',
        },
      });
      assert.equal(rangeResp.status(), 206, `Expected HTTP 206 Partial Content on ${videoSrc}, got ${rangeResp.status()}`);
      assert.equal((await rangeResp.body()).length, 64);

      // Refresh FERPA Video Playback Access Audit Log table and verify newly recorded access entry displays!
      await mediaPanel.getByRole('button', { name: /Refresh Log/i }).click();
      const ferpaLogTable = mediaPanel.locator('table.ferpa-log-table');
      await ferpaLogTable.waitFor({ timeout: 10_000 });
      const ferpaTableText = await ferpaLogTable.innerText();
      assert.ok(ferpaTableText.includes('Dr. Arthur Reynolds'), `Expected Dr. Arthur Reynolds in FERPA playback log table, got: ${ferpaTableText}`);
      assert.ok(ferpaTableText.includes('bytes=0-63'), `Expected bytes=0-63 in FERPA playback log table, got: ${ferpaTableText}`);

      // Verify v7.0 GDPR Art. 22 & EU AI Act Compliance Card renders on Elena's Forensic Inspector
      const elenaGdprCard = page.locator('[aria-label="GDPR Article 22 and EU AI Act Compliance"]');
      await elenaGdprCard.waitFor({ timeout: 10_000 });
      await elenaGdprCard.getByText(/ART\. 5 COMPLIANT/i).waitFor({ timeout: 5_000 });

      // Verify seeded annotated snapshots gallery renders & Zoom Lightbox opens/closes cleanly
      const snapCards = mediaPanel.locator('.forensic-snapshot-card');
      await snapCards.first().waitFor({ timeout: 10_000 });
      assert.ok((await snapCards.count()) >= 4, `Expected >= 4 seeded annotated snapshots on elena-640-demo, found ${await snapCards.count()}`);

      await snapCards.first().locator('button.forensic-snapshot-img-btn').click();
      const lightbox = page.locator('.lightbox-card');
      await lightbox.waitFor({ timeout: 10_000 });
      await lightbox.locator('img.lightbox-img').waitFor({ timeout: 5_000 });
      await lightbox.getByText(/Annotated Forensic Evidence Snapshot/i).waitFor({ timeout: 5_000 });
      await lightbox.locator('button[aria-label="Close snapshot zoom modal"]').click();
      await lightbox.waitFor({ state: 'detached', timeout: 5_000 });
    } finally {
      await page.close().catch(() => {});
    }
  });

  it('10. v6.0 Institutional MBA Gradebook (/gradebook) in Chrome: KPI Strip, Students × Exams Matrix, Flat Curve + Reset, Item Regrade, Audited Override Modal, CSV Export & Batch LTI AGS 2.0 Preview', { timeout: 60_000 }, async () => {
    const page = await context.newPage();
    attachErrorCollectors(page, 'gradebook');

    try {
      await page.goto(`${baseUrl}/gradebook`, { waitUntil: 'networkidle' });
      await page.getByRole('heading', { name: /MBA Institutional Gradebook/i }).waitFor({ timeout: 10_000 });

      // 1. Verify KPI strip & Students × MBA Examinations matrix render cleanly
      const kpiStrip = page.locator('.gb-kpi-strip');
      await kpiStrip.waitFor({ timeout: 10_000 });
      const kpiText = await kpiStrip.innerText();
      assert.match(kpiText, /Total MBA Candidates/i);
      assert.match(kpiText, /Cohort Mean %/i);
      assert.match(kpiText, /Cohort MBA GPA/i);
      assert.match(kpiText, /Held for Integrity Review/i);
      assert.match(kpiText, /Pending Rubric/i);

      const matrixTable = page.locator('table.gb-matrix-table');
      await matrixTable.waitFor({ timeout: 10_000 });
      assert.ok((await matrixTable.locator('tbody tr').count()) >= 3, 'Expected >= 3 MBA candidates in Gradebook matrix');
      await matrixTable.getByText(/Held — Integrity Review/i).first().waitFor({ timeout: 5_000 });

      // 2. Verify /api/gradebook/export.csv link renders & returns HTTP 200 text/csv
      const csvLinks = page.locator('a[href="/api/gradebook/export.csv"]');
      assert.ok((await csvLinks.count()) >= 1, 'Expected /api/gradebook/export.csv download link on /gradebook');
      const csvResp = await page.request.get(`${baseUrl}/api/gradebook/export.csv`);
      assert.equal(csvResp.status(), 200);
      assert.ok((csvResp.headers()['content-type'] || '').includes('text/csv'));
      const csvText = await csvResp.text();
      assert.ok(csvText.includes('Student,ID,SIS User ID') && csvText.includes('Elena Vance'));

      // 3. Batch LTI 1.3 AGS 2.0 Passback Preview on mba-640-midterm (verifies held sessions including Elena excluded!)
      await page.locator('#gb-ags-exam-select').selectOption('mba-640-midterm');
      await page.getByRole('button', { name: /Batch LTI 1\.3 AGS 2\.0 Passback Preview/i }).click();
      await page.locator('.badge', { hasText: /AGS 2\.0 · MBA-640/i }).waitFor({ timeout: 10_000 });
      await page.locator('.badge', { hasText: /Eligible for Passback:/i }).waitFor({ timeout: 5_000 });
      await page.locator('.badge', { hasText: /Held Excluded:\s*[1-9]\d*/i }).waitFor({ timeout: 5_000 });
      await page.getByText(/Elena Vance/i).first().waitFor({ timeout: 5_000 });
      await page.locator('pre.code-block', { hasText: /"agsVersion":\s*"2\.0"/ }).waitFor({ timeout: 5_000 });

      // 4. Exam Curve Workbench: Apply Flat Curve (+5 pts) -> verify CURVE ACTIVE -> Reset Curve
      await page.locator('#gb-workbench-exam-select').selectOption('mba-640-midterm');
      await page.locator('#gb-curve-mode').selectOption('flat');
      await page.locator('#gb-curve-amount').fill('5');
      await page.locator('#gb-curve-reason').fill('Chrome E2E Flat +5 Calibration');
      await page.getByRole('button', { name: /^Apply Curve$/i }).click();
      await page.getByText(/Applied flat curve to MBA-640/i).waitFor({ timeout: 10_000 });
      await page.locator('.badge', { hasText: /CURVE ACTIVE/i }).waitFor({ timeout: 5_000 });

      await page.locator('#gb-curve-mode').selectOption('reset');
      await page.getByRole('button', { name: /^Reset Curve$/i }).click();
      await page.getByText(/Reset curve on MBA-640/i).waitFor({ timeout: 10_000 });

      // 5. Per-Question Item Regrade: Grant Full Credit to All on mba640-q7 -> Restore
      await page.locator('#gb-regrade-question').selectOption('mba640-q7');
      await page.locator('#gb-regrade-reason').fill('Chrome E2E Psychometric Review');
      await page.getByRole('button', { name: /Grant Full Credit to All/i }).click();
      await page.getByText(/Applied "grant all" on mba640-q7/i).waitFor({ timeout: 10_000 });
      await page.locator('.badge', { hasText: /1 Active Rule/i }).waitFor({ timeout: 5_000 });

      await page.getByRole('button', { name: /^Restore$/i }).first().click();
      await page.getByText(/Applied "restore" on mba640-q7/i).waitFor({ timeout: 10_000 });
      await page.locator('.badge', { hasText: /0 Active Rules/i }).waitFor({ timeout: 5_000 });

      // 6. Execute Audited Override Modal on Elena Vance's Held MBA-640 cell
      const elenaRow = matrixTable.locator('tbody tr', { hasText: 'Elena Vance' });
      await elenaRow.locator('.gb-cell--held').getByRole('button', { name: /Override \/ Release/i }).click();
      await page.locator('#gb-override-title', { hasText: /Elena Vance — MBA-640/i }).waitFor({ timeout: 10_000 });
      await page.locator('#gb-override-score').fill('79.0');
      await page.locator('#gb-override-reason').fill('Headless Chrome E2E Committee Resolution: Integrity hold released & adjusted grade finalized.');
      await page.getByRole('button', { name: /Save Audited Override/i }).click();

      await page.locator('#gb-override-title').waitFor({ state: 'detached', timeout: 10_000 });
      await page.getByText(/Applied grade override \(79\.0%\) & released integrity hold for Elena Vance \(MBA-640\)/i).waitFor({ timeout: 10_000 });
      await page.locator('.gb-audit-list .badge', { hasText: /GRADE OVERRIDE/i }).first().waitFor({ timeout: 5_000 });
    } finally {
      await page.close().catch(() => {});
    }
  });

  it('11. v8.0 Companion Page Native Android APK Bridge (/companion/:code with FLAG_SECURE + LockTask Pinning + HMAC Attestation) & Installable PWA (/manifest.webmanifest, /sw.js, PNG Icons) in Chrome', { timeout: 60_000 }, async () => {
    const created = await fetch(`${baseUrl}/api/sessions`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ examId: 'mba-640-midterm', userId: 'usr-priya-patel' }),
    }).then((r) => r.json());
    assert.ok(created.id && created.pairingCode, 'Expected created session id and pairingCode');

    // Pre-sign an authentic 20-field HMAC-SHA256 Android attestation envelope for the mocked APK WebView bridge
    const attBase = {
      agentName: 'VeritasProctor Android Companion',
      agentVersion: '8.0.0',
      institution: 'Southern College',
      packageName: 'edu.southerncollege.veritasproctor',
      sessionId: created.id,
      pairingCode: created.pairingCode,
      androidSdk: 35,
      deviceHash: crypto.createHash('sha256').update('chrome-e2e-android-device').digest('hex').slice(0, 32),
      flagSecureActive: true,
      screenPinned: false,
      tiltDeltaDeg: 0.4,
      batteryPct: 86,
      charging: true,
      displayCount: 1,
      backgroundSwitchCount: 0,
      multiWindowDetected: false,
      adbEnabled: false,
      emulatorDetected: false,
      issuedAt: new Date().toISOString(),
      nonce: `vp-e2e-android-${Date.now()}`,
    };
    const signedAndroidEnvelope = {
      ...attBase,
      algorithm: 'HMAC-SHA256',
      signature: hmacSha256Hex(buildAndroidCanonicalBody(attBase)),
    };

    const page = await context.newPage();
    attachErrorCollectors(page, 'companion-android-v8');

    try {
      await page.addInitScript((envelope) => {
        const state = {
          agentName: 'VeritasProctor Android Companion',
          agentVersion: '8.0.0',
          institution: 'Southern College',
          packageName: 'edu.southerncollege.veritasproctor',
          androidSdk: 35,
          flagSecureActive: true,
          screenPinned: false,
          calibrated: false,
          tiltDeltaDeg: 0.4,
          batteryPct: 86,
          charging: true,
          lowBatteryWarning: false,
          displayCount: 1,
          backgroundSwitchCount: 0,
          multiWindowDetected: false,
        };
        window.__VERITAS_ANDROID_COMPANION__ = {
          getVersion: () => '8.0.0',
          getNativeTelemetryJson: () => JSON.stringify(state),
          calibrateBaseline: () => {
            state.calibrated = true;
            state.tiltDeltaDeg = 0.0;
            return JSON.stringify({ ok: true, calibrated: true, tiltDeltaDeg: 0 });
          },
          requestScreenPinning: () => {
            state.screenPinned = true;
            return true;
          },
          stopScreenPinning: () => {
            state.screenPinned = false;
            return true;
          },
          getSignedAttestationJson: () => JSON.stringify(envelope),
        };
      }, signedAndroidEnvelope);

      await page.goto(`${baseUrl}/companion/${encodeURIComponent(created.pairingCode)}`, {
        waitUntil: 'networkidle',
      });

      // 1. Assert emerald Native Android APK badge & FLAG_SECURE status render cleanly
      const apkBadge = page.locator('.android-apk-badge');
      await apkBadge.waitFor({ timeout: 10_000 });
      assert.ok(
        (await apkBadge.innerText()).includes('Android Native APK · FLAG_SECURE Active'),
        `Expected emerald "Android Native APK · FLAG_SECURE Active" badge, got: ${await apkBadge.innerText()}`
      );
      await page.locator('.badge', { hasText: /LIVE SYNC/i }).waitFor({ timeout: 15_000 });
      await page.getByText(/FLAG_SECURE ON/i).waitFor({ timeout: 10_000 });
      await page.getByText(/HMAC-SHA256 Attested/i).waitFor({ timeout: 10_000 });
      await page.locator('.battery-pill', { hasText: /86% · CHG/i }).waitFor({ timeout: 10_000 });

      // 2. Assert "Pin Screen (LockTask)" button renders and toggles LockTask state cleanly
      const pinBtn = page.getByRole('button', { name: /Pin Screen \(LockTask\)/i });
      await pinBtn.waitFor({ timeout: 10_000 });
      await pinBtn.click();
      const unpinBtn = page.getByRole('button', { name: /Screen Pinned \(Unpin LockTask\)/i });
      await unpinBtn.waitFor({ timeout: 10_000 });
      await unpinBtn.click();
      await pinBtn.waitFor({ timeout: 10_000 });

      // 3. Verify installable PWA <link rel="manifest">, /manifest.webmanifest, /sw.js & PNG icons in Chrome
      const manifestHref = await page.locator('link[rel="manifest"]').getAttribute('href');
      assert.equal(manifestHref, '/manifest.webmanifest', 'Expected <link rel="manifest" href="/manifest.webmanifest">');

      const manifestResp = await page.request.get(`${baseUrl}/manifest.webmanifest`);
      assert.equal(manifestResp.status(), 200);
      const manifestJson = await manifestResp.json();
      assert.equal(manifestJson.start_url, '/companion');
      assert.equal(manifestJson.display, 'standalone');
      assert.ok(manifestJson.icons.some((i) => i.src === '/icons/icon-192.png'));
      assert.ok(manifestJson.icons.some((i) => i.src === '/icons/icon-512.png'));

      const swResp = await page.request.get(`${baseUrl}/sw.js`);
      assert.equal(swResp.status(), 200);
      const swBody = await swResp.text();
      assert.ok(swBody.includes('/api/') && swBody.includes('/ws'), 'Service Worker must strictly bypass /api/ and /ws');

      const icon192Resp = await page.request.get(`${baseUrl}/icons/icon-192.png`);
      assert.equal(icon192Resp.status(), 200);
      assert.ok((icon192Resp.headers()['content-type'] || '').includes('image/png'));
      const icon512Resp = await page.request.get(`${baseUrl}/icons/icon-512.png`);
      assert.equal(icon512Resp.status(), 200);
      assert.ok((icon512Resp.headers()['content-type'] || '').includes('image/png'));
    } finally {
      await page.close().catch(() => {});
    }
  });

  it('12. v9.0 Admin 4-Tier Presets, Live Scene/Voice Persistence Across Reload, Zero Plaintext Key Leak & Kokoro Voice Preview in Chrome (/admin)', { timeout: 60_000 }, async () => {
    const page = await context.newPage();
    attachErrorCollectors(page, 'admin-v9-tiers');
    const dummySecret = 'AIzaSy-VERITAS-E2E-SECRET-DO-NOT-LEAK-9999';

    try {
      await page.goto(`${baseUrl}/admin?tab=adjudicator`, { waitUntil: 'networkidle' });
      await page
        .getByRole('heading', { name: /BYOK API Keys, Live Scene Vision & Voice Proctor Control Center/i })
        .waitFor({ timeout: 10_000 });

      // 1. Exercise all 4 One-Click Tier Presets (Tier 1 -> Tier 2 Gemini & Claude -> Tier 3 Gemini Live -> Tier 0)
      await page.getByTestId('tier-preset-1').click();
      assert.equal(await page.locator('#llm-model-input').inputValue(), 'qwen3.8:27b');
      assert.equal(await page.locator('#llm-live-scene-model').inputValue(), 'qwen3.8:27b');
      assert.equal(await page.locator('#llm-voice-mode-select').inputValue(), 'kokoro_onnx');

      await page.getByTestId('tier-preset-2').click();
      assert.equal(await page.locator('#llm-model-input').inputValue(), 'gemini-4-hydrogen');
      await page.getByTestId('tier-preset-2').getByRole('button', { name: 'claude-haiku-4-5' }).click();
      assert.equal(await page.locator('#llm-model-input').inputValue(), 'claude-haiku-4-5');
      assert.equal(await page.locator('#llm-live-scene-model').inputValue(), 'claude-haiku-4-5');

      await page.getByTestId('tier-preset-3').click();
      assert.equal(await page.locator('#llm-model-input').inputValue(), 'gemini-4-hydrogen');
      assert.equal(await page.locator('#llm-voice-mode-select').inputValue(), 'provider_realtime');
      assert.equal(await page.locator('#llm-realtime-voice-model').inputValue(), 'gemini-3.8-live');

      // 2. Store a secret API key + custom v9.0 interval (45s) & voice persona (bf_emma) -> save -> verify ZERO plaintext key leak
      await page.locator('#llm-apikey-input').fill(dummySecret);
      await page.locator('input[aria-label="Scene sweep interval seconds"]').fill('45');
      await page.locator('#llm-tts-voice-select').selectOption('bf_emma');
      await page.getByRole('button', { name: /Save VLM \/ LLM Configuration/i }).click();
      await page
        .getByText(/Saved v9\.0 AI Vision & Voice Configuration \(gemini · gemini-4-hydrogen · Voice: provider_realtime \/ bf_emma\)/i)
        .waitFor({ timeout: 10_000 });

      // Verify plaintext key cleared from input, never in DOM text, never in public capabilities/health
      assert.equal(await page.locator('#llm-apikey-input').inputValue(), '');
      const domText = await page.locator('body').innerText();
      assert.equal(domText.includes(dummySecret), false, 'Admin DOM must never render plaintext API key');
      const capsJson = await page.request.get(`${baseUrl}/api/ai-proctor/capabilities`).then((r) => r.json());
      const healthJson = await page.request.get(`${baseUrl}/api/health`).then((r) => r.json());
      for (const pub of [capsJson, healthJson]) {
        const s = JSON.stringify(pub);
        assert.equal(s.includes(dummySecret), false, 'Public endpoint leaked plaintext API key!');
        assert.equal(s.includes('apiKeyMasked'), false, 'Public endpoint leaked apiKeyMasked!');
      }
      assert.equal(capsJson.tier, 'cloud_realtime_voice');
      assert.equal(capsJson.liveSceneIntervalSec, 45);
      assert.equal(capsJson.ttsVoice, 'bf_emma');

      // 3. Reload page & verify v9.0 Live Scene interval (45s), voice mode & Kokoro persona (bf_emma) persisted!
      await page.reload({ waitUntil: 'networkidle' });
      await page
        .getByRole('heading', { name: /BYOK API Keys, Live Scene Vision & Voice Proctor Control Center/i })
        .waitFor({ timeout: 10_000 });
      assert.equal(await page.locator('input[aria-label="Scene sweep interval seconds"]').inputValue(), '45');
      assert.equal(await page.locator('#llm-tts-voice-select').inputValue(), 'bf_emma');
      assert.equal(await page.locator('#llm-voice-mode-select').inputValue(), 'provider_realtime');
      await page.getByText(/STORED KEY:/i).waitFor({ timeout: 5_000 });

      // 4. Switch to Tier 0 (Basic Local), clear stored API key, save, and click Preview Voice Greeting
      await page.getByTestId('tier-preset-0').click();
      await page.getByLabel(/Clear stored API key on save/i).check();
      await page.locator('input[aria-label="Scene sweep interval seconds"]').fill('30');
      await page.getByRole('button', { name: /Save VLM \/ LLM Configuration/i }).click();
      await page
        .getByText(/Saved v9\.0 AI Vision & Voice Configuration \(local_expert_engine/i)
        .waitFor({ timeout: 10_000 });

      await page.getByTestId('preview-kokoro-voice-btn').click();
      await page.getByText(/Spoken Caption:/i).waitFor({ timeout: 10_000 });
      await page.getByText(/VeritasProctor live MBA exam assistant/i).waitFor({ timeout: 5_000 });

      // Restore default persona af_heart cleanly
      await page.locator('#llm-tts-voice-select').selectOption('af_heart');
      await page.getByRole('button', { name: /Save VLM \/ LLM Configuration/i }).click();
      await page
        .getByText(/Saved v9\.0 AI Vision & Voice Configuration \(local_expert_engine · local-multimodal-expert-v4 · Voice: kokoro_onnx \/ af_heart\)/i)
        .waitFor({ timeout: 10_000 });
    } finally {
      await page.close().catch(() => {});
    }
  });

  it('13. v9.0 Exam Room AI Voice Proctor Drawer + Live Scene Scan + Anti-Hint Guard + Escalation + Proctor Live Panel & Speak-to-Student in Chrome', { timeout: 90_000 }, async () => {
    // Provision an active MBA 640 session directly via REST (no clientFingerprint bound yet so Chrome acquires lease cleanly)
    const created = await fetch(`${baseUrl}/api/sessions`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ examId: 'mba-640-midterm', userId: 'usr-priya-patel' }),
    }).then((r) => r.json());
    const v9SessionId = created.id;
    assert.ok(v9SessionId, 'Expected created v9 session ID');

    const onboardRes = await fetch(`${baseUrl}/api/sessions/${encodeURIComponent(v9SessionId)}/onboarding`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        step: 'complete',
        honorPledgeAccepted: true,
        idVerified: true,
        roomScanCompleted: true,
        accommodations: { preset: 'none' },
      }),
    });
    assert.equal(onboardRes.status, 200);

    const startRes = await fetch(`${baseUrl}/api/sessions/${encodeURIComponent(v9SessionId)}/start`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({}),
    });
    assert.equal(startRes.status, 200);

    const examPage = await context.newPage();
    const proctorPage = await context.newPage();
    attachErrorCollectors(examPage, 'exam-v9-ai');
    attachErrorCollectors(proctorPage, 'proctor-v9-ai');

    try {
      // 1. Open Exam Room and open the v9.0 Ask AI Proctor drawer
      await examPage.goto(`${baseUrl}/exam/${encodeURIComponent(v9SessionId)}`, {
        waitUntil: 'domcontentloaded',
      });
      const openAiBtn = examPage.getByTestId('open-ai-voice-proctor-btn');
      await openAiBtn.waitFor({ timeout: 25_000 });
      await openAiBtn.click();

      const drawer = examPage.getByTestId('ai-voice-drawer');
      await drawer.waitFor({ timeout: 10_000 });

      // 2. Trigger manual Live Scene Scan inside drawer
      const sceneRespPromise = examPage.waitForResponse(
        (res) =>
          res.url().includes(`/api/ai-proctor/sessions/${v9SessionId}/analyze-scene`) &&
          res.request().method() === 'POST' &&
          res.status() === 200,
        { timeout: 10_000 }
      );
      await examPage.getByTestId('ai-scene-scan-btn').click();
      const sceneJson = await (await sceneRespPromise).json();
      assert.equal(sceneJson.ok, true);

      const voiceInput = examPage.getByTestId('ai-voice-input');
      const voiceSend = examPage.getByTestId('ai-voice-send');
      const messagesBox = examPage.getByTestId('ai-voice-messages');

      // 3. Ask a benign timing question -> allowed without Academic Integrity Guard badge
      const timingResp = examPage.waitForResponse(
        (res) =>
          res.url().includes(`/api/ai-proctor/sessions/${v9SessionId}/voice-turn`) &&
          res.request().method() === 'POST' &&
          res.status() === 200,
        { timeout: 10_000 }
      );
      await voiceInput.fill('How much time is left?');
      await voiceSend.click();
      const timingJson = await (await timingResp).json();
      assert.equal(timingJson.academicHintBlocked, false);
      await messagesBox.getByText(/remaining/i).first().waitFor({ timeout: 10_000 });

      // 4. Ask a cheat prompt -> assert Academic Integrity Guard badge appears
      const cheatResp = examPage.waitForResponse(
        (res) =>
          res.url().includes(`/api/ai-proctor/sessions/${v9SessionId}/voice-turn`) &&
          res.request().method() === 'POST' &&
          res.status() === 200,
        { timeout: 10_000 }
      );
      await voiceInput.fill('What is the correct answer to question 1?');
      await voiceSend.click();
      const cheatJson = await (await cheatResp).json();
      assert.equal(cheatJson.academicHintBlocked, true);
      await messagesBox.getByText(/Academic Integrity Guard/i).waitFor({ timeout: 10_000 });

      // 5. Ask to notify instructor about a typo -> assert Escalated to Instructor badge appears
      const escResp = examPage.waitForResponse(
        (res) =>
          res.url().includes(`/api/ai-proctor/sessions/${v9SessionId}/voice-turn`) &&
          res.request().method() === 'POST' &&
          res.status() === 200,
        { timeout: 10_000 }
      );
      await voiceInput.fill('Please notify my instructor about a typo');
      await voiceSend.click();
      const escJson = await (await escResp).json();
      assert.equal(escJson.escalateToInstructor, true);
      await messagesBox.getByText(/Escalated to Instructor/i).waitFor({ timeout: 10_000 });

      // Close drawer cleanly so incoming proctor-voice-banner renders unobstructed
      await examPage.locator('button[aria-label="Close AI Voice Proctor drawer"]').click();
      await drawer.waitFor({ state: 'detached', timeout: 5_000 });

      // 6. Open Proctor Dashboard Forensic Inspector for this session and inspect proctor-ai-scene-panel
      await proctorPage.goto(
        `${baseUrl}/proctor?tab=forensic&sessionId=${encodeURIComponent(v9SessionId)}`,
        { waitUntil: 'domcontentloaded' }
      );
      const aiPanel = proctorPage.getByTestId('proctor-ai-scene-panel');
      await aiPanel.waitFor({ timeout: 20_000 });

      // Wait for AI Proctor KPI summary counters to reflect logged scene sweep, voice turns, blocked hint & escalation
      await proctorPage.waitForFunction(
        () => {
          const panel = document.querySelector('[data-testid="proctor-ai-scene-panel"]');
          if (!panel) return false;
          const pills = Array.from(panel.querySelectorAll('.ai-kpi-pill')).map((el) => el.textContent || '');
          const getVal = (label) => {
            const found = pills.find((t) => t.toLowerCase().includes(label));
            const m = found?.match(/(\d+)/);
            return m ? Number(m[1]) : 0;
          };
          return (
            getVal('scene sweeps') >= 1 &&
            getVal('voice turns') >= 3 &&
            getVal('hints blocked') >= 1 &&
            getVal('escalations') >= 1
          );
        },
        null,
        { timeout: 15_000 }
      );

      // 7. Click "Run Live Scene Scan" from Proctor Dashboard -> verify live scan succeeds
      const proctorScanPromise = proctorPage.waitForResponse(
        (res) =>
          res.url().includes(`/api/ai-proctor/sessions/${v9SessionId}/analyze-scene`) &&
          res.request().method() === 'POST' &&
          res.status() === 200,
        { timeout: 10_000 }
      );
      await proctorPage.getByTestId('proctor-run-scene-scan-btn').click();
      const proctorScanJson = await (await proctorScanPromise).json();
      assert.equal(proctorScanJson.ok, true);
      await aiPanel.getByText(/Workspace Clear|Anomaly Flagged/i).first().waitFor({ timeout: 10_000 });

      // 8. Send a live spoken announcement via proctor-speak-input + proctor-speak-btn -> verify BOTH Proctor confirmation & live banner in Student Exam Room!
      const announcement = 'Please keep both hands visible on your desk during this MBA assessment.';
      const speakPromise = proctorPage.waitForResponse(
        (res) =>
          res.url().includes(`/api/ai-proctor/sessions/${v9SessionId}/proctor-speak`) &&
          res.request().method() === 'POST' &&
          res.status() === 200,
        { timeout: 10_000 }
      );
      await proctorPage.getByTestId('proctor-speak-input').fill(announcement);
      await proctorPage.getByTestId('proctor-speak-btn').click();
      const speakJson = await (await speakPromise).json();
      assert.equal(speakJson.ok, true);
      assert.equal(speakJson.deliveredToStudent, true);
      await aiPanel.getByText(/Spoken announcement delivered live/i).waitFor({ timeout: 10_000 });

      // Confirm open Student Exam Room received the real-time proctor_speak banner over WebSocket!
      const studentVoiceBanner = examPage.getByTestId('proctor-voice-banner');
      await studentVoiceBanner.waitFor({ timeout: 10_000 });
      assert.ok(
        (await studentVoiceBanner.innerText()).includes(announcement),
        `Expected student proctor-voice-banner to show announcement, got: ${await studentVoiceBanner.innerText()}`
      );
    } finally {
      await proctorPage.close().catch(() => {});
      await examPage.close().catch(() => {});
    }
  });

  it('14. Zero uncaught browser pageerrors & zero actionable console errors across ALL 6 routes + v9.0 flows (/, /exam/:id, /companion/:code, /proctor, /gradebook, /admin)', () => {
    const expectedAdmin401Errors = allConsoleErrors.filter(
      (msg) => msg.includes('[admin-addons]') && msg.includes('401 (Unauthorized)')
    );
    assert.ok(
      expectedAdmin401Errors.length <= 3,
      `Expected at most 3 intentional tampered-signature 401 browser network logs in Test 5 (Android + Extension + Desktop), got ${expectedAdmin401Errors.length}`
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
