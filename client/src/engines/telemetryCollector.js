/**
 * VeritasProctor v4.0 — Deterministic Behavioral Data Collection & Inference Engine
 * ==================================================================================
 * Privacy-first, 100% deterministic in-browser behavioral telemetry collector and
 * pure inference evaluator covering all 10 high-stakes examination signal streams:
 *
 *   1. 24-Zone Screen Eye-Focus Heatmap (6 cols × 4 rows) + 4 Off-Screen Perimeter
 *      Zones (left, right, top, bottom), Shannon Gaze Entropy (bits), saccade rate
 *   2. Main Window Active vs. Blurred / Hidden Millisecond Duty Cycle (1s tick +
 *      immediate focus/blur/visibilitychange accounting, blurEvents capped at 40)
 *   3. Cursor / Pointer Leave-Screen, Boundary Exit Edge Bias (multi-monitor side
 *      bias), Idle Cursor (>15s), Pointer Distance, & Teleportation (>420px in <20ms)
 *   4. Per-Question Micro-Timeline & Cognitive Pacing (visits, dwell, first-read to
 *      answer latency, answer changes, per-question off-screen/blur/cursor/audio/calc,
 *      scrolls, and implied reading WPM)
 *   5. Deterministic Post-Leave Answer Causality Correlator ("Post-Blur / Post-Cursor-
 *      Exit / Post-Off-Screen-Gaze Answer Flip" within 6s of returning from a leave)
 *   6. Downloadable Chrome MV3 Extension & Electron Desktop Sentinel Attestation Bridge
 *      (`window.postMessage` + `window.__VERITAS_DESKTOP_AGENT__` + simulation hook)
 *   7. Pure Deterministic Real-Time Inference (`computeDeterministicInference(snapshot)`)
 *      returning calibrated `behavioralAnomalyScore (0..100)`, `riskTier`, summary
 *      metrics, and structured forensic `findings[]`
 */

export const HEATMAP_COLS = 6;
export const HEATMAP_ROWS = 4;
export const HEATMAP_CELLS = HEATMAP_COLS * HEATMAP_ROWS; // 24
export const MAX_GAZE_ENTROPY_BITS = Number(Math.log2(HEATMAP_CELLS).toFixed(3)); // 4.585

export const EXTENSION_MESSAGE_SOURCE = 'veritas-browser-guard-ext';
export const PAGE_MESSAGE_SOURCE = 'veritas-proctor-page';
export const EXTENSION_PING_TYPE = 'VERITAS_EXT_PING';
export const EXTENSION_TELEMETRY_TYPE = 'ATTESTATION_TELEMETRY';

const MAX_BLUR_EVENTS = 40;
const MAX_TELEPORT_EVENTS = 20;
const MAX_POST_LEAVE_EVIDENCE = 50;

const TELEPORT_DISTANCE_PX = 420;
const TELEPORT_MAX_DT_MS = 20;
const CURSOR_IDLE_THRESHOLD_MS = 15_000;

const POST_LEAVE_WINDOW_MS = 6_000;
const QUALIFYING_BLUR_MS = 2_000;
const QUALIFYING_CURSOR_EXIT_MS = 2_500;
const QUALIFYING_OFF_SCREEN_GAZE_MS = 3_000;

const DEFAULT_EXAM_CONTENT_RECT = Object.freeze({
  left: 0.14,
  top: 0.16,
  right: 0.80,
  bottom: 0.84,
});

const SEVERITY_ORDER = {
  critical: 4,
  high: 3,
  medium: 2,
  low: 1,
  info: 0,
};

function clamp(v, lo, hi) {
  if (!Number.isFinite(v)) return lo;
  return v < lo ? lo : v > hi ? hi : v;
}

function clamp01(v) {
  return clamp(v, 0, 1);
}

function round1(v) {
  return Number((Number.isFinite(v) ? v : 0).toFixed(1));
}

function round2(v) {
  return Number((Number.isFinite(v) ? v : 0).toFixed(2));
}

function round3(v) {
  return Number((Number.isFinite(v) ? v : 0).toFixed(3));
}

function roundInt(v) {
  return Math.round(Number.isFinite(v) ? v : 0);
}

/**
 * Computes Shannon entropy in bits across a non-negative count/duration array.
 * For 24 heatmap cells, range is [0, log2(24) ≈ 4.585] bits.
 */
export function computeShannonEntropyBits(values) {
  if (!Array.isArray(values) || values.length === 0) return 0;
  let total = 0;
  for (let i = 0; i < values.length; i += 1) {
    const v = Number(values[i]) || 0;
    if (v > 0) total += v;
  }
  if (total <= 0) return 0;

  let entropy = 0;
  for (let i = 0; i < values.length; i += 1) {
    const v = Number(values[i]) || 0;
    if (v > 0) {
      const p = v / total;
      entropy -= p * Math.log2(p);
    }
  }
  return round3(Math.max(0, entropy));
}

function normalizeRect(rect, viewport = null) {
  if (!rect || typeof rect !== 'object') {
    return { ...DEFAULT_EXAM_CONTENT_RECT };
  }
  const rawLeft = Number(rect.left ?? rect.x ?? 0);
  const rawTop = Number(rect.top ?? rect.y ?? 0);
  const rawRight =
    rect.right !== undefined
      ? Number(rect.right)
      : rawLeft + Number(rect.width ?? 0);
  const rawBottom =
    rect.bottom !== undefined
      ? Number(rect.bottom)
      : rawTop + Number(rect.height ?? 0);

  const looksLikePixels =
    rawRight > 1.05 || rawBottom > 1.05 || Number(rect.width ?? 0) > 1.05;

  let left = rawLeft;
  let top = rawTop;
  let right = rawRight;
  let bottom = rawBottom;

  if (looksLikePixels) {
    const vw = Math.max(
      1,
      Number(viewport?.width) || (typeof window !== 'undefined' ? window.innerWidth : 1280)
    );
    const vh = Math.max(
      1,
      Number(viewport?.height) || (typeof window !== 'undefined' ? window.innerHeight : 800)
    );
    left = rawLeft / vw;
    top = rawTop / vh;
    right = rawRight / vw;
    bottom = rawBottom / vh;
  }

  left = clamp01(left);
  top = clamp01(top);
  right = clamp01(right);
  bottom = clamp01(bottom);

  if (right <= left + 0.02 || bottom <= top + 0.02) {
    return { ...DEFAULT_EXAM_CONTENT_RECT };
  }
  return {
    left: Number(left.toFixed(4)),
    top: Number(top.toFixed(4)),
    right: Number(right.toFixed(4)),
    bottom: Number(bottom.toFixed(4)),
  };
}

function getViewportSize(overrideWidth = undefined, overrideHeight = undefined) {
  const w =
    Number.isFinite(Number(overrideWidth)) && Number(overrideWidth) > 0
      ? Number(overrideWidth)
      : typeof window !== 'undefined' && window.innerWidth > 0
      ? window.innerWidth
      : 1280;
  const h =
    Number.isFinite(Number(overrideHeight)) && Number(overrideHeight) > 0
      ? Number(overrideHeight)
      : typeof window !== 'undefined' && window.innerHeight > 0
      ? window.innerHeight
      : 800;
  return { width: w, height: h };
}

function inferExitEdge(x, y, viewportWidth, viewportHeight) {
  const vw = Math.max(1, viewportWidth);
  const vh = Math.max(1, viewportHeight);
  const px = Number.isFinite(x) ? x : vw * 0.5;
  const py = Number.isFinite(y) ? y : vh * 0.5;

  const dLeft = px;
  const dRight = vw - px;
  const dTop = py;
  const dBottom = vh - py;

  let bestEdge = 'right';
  let minDist = dRight;

  if (dLeft < minDist) {
    minDist = dLeft;
    bestEdge = 'left';
  }
  if (dTop < minDist) {
    minDist = dTop;
    bestEdge = 'top';
  }
  if (dBottom < minDist) {
    minDist = dBottom;
    bestEdge = 'bottom';
  }
  return bestEdge;
}

function extractNormalizedGaze(frame) {
  const g = frame?.gaze && typeof frame.gaze === 'object' ? frame.gaze : {};
  const hp = frame?.headPose && typeof frame.headPose === 'object' ? frame.headPose : null;

  // 1. Direct normalized screen coordinates [0, 1] (or outside [0, 1] when off-screen)
  if (frame?.sx !== undefined || frame?.sy !== undefined) {
    return {
      sx: Number(frame.sx ?? 0.5),
      sy: Number(frame.sy ?? 0.5),
    };
  }
  if (g.sx !== undefined || g.sy !== undefined) {
    return {
      sx: Number(g.sx ?? 0.5),
      sy: Number(g.sy ?? 0.5),
    };
  }
  if (
    g.gazeNormX !== undefined ||
    g.gazeNormY !== undefined ||
    g.normX !== undefined ||
    g.normY !== undefined ||
    g.screenX !== undefined ||
    g.screenY !== undefined
  ) {
    return {
      sx: Number(g.gazeNormX ?? g.normX ?? g.screenX ?? 0.5),
      sy: Number(g.gazeNormY ?? g.normY ?? g.screenY ?? 0.5),
    };
  }

  // 2. VisionEngine centered gaze vector x, y in [-1, 1] (can exceed [-1, 1] if extrapolated)
  if (g.x !== undefined || g.y !== undefined) {
    const rawX = Number(g.x ?? 0);
    const rawY = Number(g.y ?? 0);
    return {
      sx: 0.5 + rawX * 0.5,
      sy: 0.5 + rawY * 0.5,
    };
  }

  // 3. Fallback estimate from headPose (yaw: +right/-left, pitch: +up/-down)
  if (hp && (hp.yaw !== undefined || hp.pitch !== undefined)) {
    const yaw = Number(hp.yaw ?? 0);
    const pitch = Number(hp.pitch ?? 0);
    return {
      sx: 0.5 + yaw / 56,
      sy: 0.5 - pitch / 50,
    };
  }

  return { sx: 0.5, sy: 0.5 };
}

function classifyOffScreenZone(sx, sy, gaze = null, headPose = null) {
  // 1. Explicit coordinate overshoot outside [0, 1] x [0, 1]
  const overLeft = sx < 0 ? -sx : 0;
  const overRight = sx > 1 ? sx - 1 : 0;
  const overTop = sy < 0 ? -sy : 0;
  const overBottom = sy > 1 ? sy - 1 : 0;
  const maxOver = Math.max(overLeft, overRight, overTop, overBottom);

  if (maxOver > 0) {
    if (overLeft >= overRight && overLeft >= overTop && overLeft >= overBottom) return 'left';
    if (overRight >= overLeft && overRight >= overTop && overRight >= overBottom) return 'right';
    if (overTop >= overBottom) return 'top';
    return 'bottom';
  }

  // 2. Explicit direction hint from VisionEngine (`left`, `right`, `up`, `down`, `top`, `bottom`)
  const dir = typeof gaze?.direction === 'string' ? gaze.direction.toLowerCase() : '';
  if (dir === 'left') return 'left';
  if (dir === 'right') return 'right';
  if (dir === 'up' || dir === 'top') return 'top';
  if (dir === 'down' || dir === 'bottom') return 'bottom';

  // 3. Signed deviation from screen center (0.5, 0.5)
  const dx = sx - 0.5;
  const dy = sy - 0.5;
  if (Math.abs(dx) >= 0.05 || Math.abs(dy) >= 0.05) {
    if (Math.abs(dx) >= Math.abs(dy)) {
      return dx < 0 ? 'left' : 'right';
    }
    return dy < 0 ? 'top' : 'bottom';
  }

  // 4. Head pose fallback (yaw: +right/-left; pitch: +up/-down in VisionEngine)
  if (headPose && typeof headPose === 'object') {
    const yaw = Number(headPose.yaw ?? 0);
    const pitch = Number(headPose.pitch ?? 0);
    if (Math.abs(yaw) >= Math.abs(pitch)) {
      return yaw < 0 ? 'left' : 'right';
    }
    return pitch > 0 ? 'top' : 'bottom';
  }

  return 'right';
}

function dedupeStringList(existing, incoming, maxItems = 32) {
  const set = new Set();
  const addItems = (list) => {
    if (!Array.isArray(list)) return;
    for (const item of list) {
      if (item === null || item === undefined) continue;
      const label =
        typeof item === 'string'
          ? item.trim()
          : typeof item === 'object'
          ? String(item.name || item.id || item.process || item.label || '').trim()
          : String(item).trim();
      if (label) set.add(label);
      if (set.size >= maxItems) break;
    }
  };
  addItems(existing);
  addItems(incoming);
  return Array.from(set);
}

/* ============================================================================
 * PURE DETERMINISTIC REAL-TIME INFERENCE EVALUATOR
 * ============================================================================ */

/**
 * Pure, side-effect-free behavioral inference engine that consumes a serialized
 * telemetry snapshot from `DeterministicTelemetryCollector.getSnapshot()` and
 * computes calibrated anomaly scores, risk tier, summary metrics, and structured
 * forensic findings.
 *
 * @param {object} snapshot
 * @returns {{
 *   behavioralAnomalyScore: number,
 *   riskTier: 'LOW'|'ELEVATED'|'HIGH'|'CRITICAL',
 *   activeDutyCyclePct: number,
 *   onScreenFocusPct: number,
 *   cursorOutsidePct: number,
 *   suspiciousPostLeaveSelections: number,
 *   postLeaveAnswerFlips: number,
 *   impossibleWpmQuestions: number,
 *   teleportJumpCount: number,
 *   findings: Array<{ code: string, severity: string, title: string, detail: string, metric: any }>
 * }}
 */
export function computeDeterministicInference(snapshot = {}) {
  const snap = snapshot && typeof snapshot === 'object' ? snapshot : {};
  const gaze = snap.gaze || {};
  const win = snap.windowFocus || {};
  const cursor = snap.cursor || {};
  const causality = snap.causality || {};
  const att = snap.environmentAttestation || {};
  const totals = snap.totals || {};

  const questionEntries = Array.isArray(snap.questions)
    ? snap.questions
    : snap.questions && typeof snap.questions === 'object'
    ? Object.values(snap.questions)
    : [];

  // Recompute key percentages cleanly if omitted on a synthetic snapshot
  const activeMs = Math.max(0, Number(win.mainWindowActiveMs ?? 0));
  const blurredMs = Math.max(0, Number(win.mainWindowBlurredMs ?? 0));
  const tabHiddenMs = Math.max(0, Number(win.tabHiddenMs ?? 0));
  const totalWindowMs = activeMs + blurredMs;
  const activeDutyCyclePct =
    win.activeDutyCyclePct !== undefined && Number.isFinite(Number(win.activeDutyCyclePct))
      ? round1(clamp(Number(win.activeDutyCyclePct), 0, 100))
      : totalWindowMs > 0
      ? round1(clamp((activeMs / totalWindowMs) * 100, 0, 100))
      : 100;

  const onScreenFocusMs = Math.max(0, Number(gaze.onScreenFocusMs ?? 0));
  const offScreenFocusMs = Math.max(0, Number(gaze.offScreenFocusMs ?? 0));
  const examZoneFocusMs = Math.max(0, Number(gaze.examZoneFocusMs ?? 0));
  const totalGazeMs = onScreenFocusMs + offScreenFocusMs;
  const onScreenFocusPct =
    gaze.onScreenFocusPct !== undefined && Number.isFinite(Number(gaze.onScreenFocusPct))
      ? round1(clamp(Number(gaze.onScreenFocusPct), 0, 100))
      : totalGazeMs > 0
      ? round1(clamp((onScreenFocusMs / totalGazeMs) * 100, 0, 100))
      : 100;

  const examZoneFocusPct =
    gaze.examZoneFocusPct !== undefined && Number.isFinite(Number(gaze.examZoneFocusPct))
      ? round1(clamp(Number(gaze.examZoneFocusPct), 0, 100))
      : totalGazeMs > 0
      ? round1(clamp((examZoneFocusMs / totalGazeMs) * 100, 0, 100))
      : 100;

  const heatmapMs = Array.isArray(gaze.heatmapMs) ? gaze.heatmapMs : [];
  const gazeEntropyBits =
    gaze.gazeEntropyBits !== undefined && Number.isFinite(Number(gaze.gazeEntropyBits))
      ? round3(Math.max(0, Number(gaze.gazeEntropyBits)))
      : computeShannonEntropyBits(heatmapMs);

  let dominantCellPct = Number(gaze.dominantCellPct);
  if (!Number.isFinite(dominantCellPct)) {
    const maxCellMs = heatmapMs.reduce((m, v) => Math.max(m, Number(v) || 0), 0);
    dominantCellPct = onScreenFocusMs > 0 ? round1((maxCellMs / onScreenFocusMs) * 100) : 0;
  }

  const cursorInsideMs = Math.max(0, Number(cursor.cursorInsideMs ?? 0));
  const cursorOutsideMs = Math.max(0, Number(cursor.cursorOutsideMs ?? 0));
  const totalCursorMs = cursorInsideMs + cursorOutsideMs;
  const cursorOutsidePct =
    cursor.cursorOutsidePct !== undefined && Number.isFinite(Number(cursor.cursorOutsidePct))
      ? round1(clamp(Number(cursor.cursorOutsidePct), 0, 100))
      : totalCursorMs > 0
      ? round1(clamp((cursorOutsideMs / totalCursorMs) * 100, 0, 100))
      : 0;

  const blurCount = Math.max(0, Number(win.blurCount ?? 0));
  const longestBlurMs = Math.max(0, Number(win.longestBlurMs ?? 0));
  const cursorExitCount = Math.max(0, Number(cursor.cursorExitCount ?? 0));
  const edgeBiasRatio = clamp01(Number(cursor.edgeBiasRatio ?? 0));
  const dominantExitEdge = cursor.dominantExitEdge || null;
  const idleCursorMs = Math.max(0, Number(cursor.idleCursorMs ?? 0));
  const teleportJumpCount = Math.max(0, Number(cursor.teleportJumpCount ?? 0));
  const saccadeOutCount = Math.max(0, Number(gaze.saccadeOutCount ?? 0));
  const saccadesPerMinute = Math.max(0, Number(gaze.saccadesPerMinute ?? 0));

  const suspiciousPostLeaveSelections = Math.max(
    0,
    Number(causality.suspiciousPostLeaveSelections ?? snap.suspiciousPostLeaveSelections ?? 0)
  );
  const postLeaveAnswerFlips = Math.max(
    0,
    Number(causality.postLeaveAnswerFlips ?? snap.postLeaveAnswerFlips ?? 0)
  );

  // Evaluate per-question cognitive pacing (impossible WPM) and audio correlation
  let impossibleWpmQuestions = 0;
  let maxObservedWpm = 0;
  let maxQuestionAudioMs = 0;
  const impossibleQuestionIds = [];

  for (const q of questionEntries) {
    if (!q || typeof q !== 'object') continue;
    const dwellMs = Math.max(0, Number(q.totalDwellMs ?? 0));
    const wordCount = Math.max(0, Number(q.wordCount ?? 0));
    const hasAnswer =
      (Array.isArray(q.answerChanges) && q.answerChanges.length > 0) ||
      (q.currentAnswer !== null && q.currentAnswer !== undefined);
    const impliedWpm =
      Number.isFinite(Number(q.impliedWpm)) && Number(q.impliedWpm) > 0
        ? Number(q.impliedWpm)
        : dwellMs > 500 && wordCount > 0
        ? round1(wordCount / (dwellMs / 60_000))
        : 0;

    if (impliedWpm > maxObservedWpm) maxObservedWpm = impliedWpm;

    const qAudioMs = Math.max(0, Number(q.audioSpeechMs ?? 0));
    if (qAudioMs > maxQuestionAudioMs) maxQuestionAudioMs = qAudioMs;

    // Graduate MBA comprehension ceiling: > 650 WPM (or sub-3s answer on >=25 words) is implausible
    const isImpossiblePacing =
      hasAnswer &&
      wordCount >= 18 &&
      ((dwellMs > 500 && impliedWpm > 650) ||
        (dwellMs > 0 && dwellMs < 3000 && wordCount >= 25) ||
        (dwellMs > 0 && dwellMs <= 500 && wordCount >= 18));

    if (isImpossiblePacing) {
      impossibleWpmQuestions += 1;
      if (q.questionId) impossibleQuestionIds.push(q.questionId);
    }
  }

  const totalAudioSpeechMs = Math.max(
    Math.max(0, Number(totals.audioSpeechMs ?? 0)),
    maxQuestionAudioMs
  );

  const findings = [];
  let score = 0;

  const addFinding = (code, severity, title, detail, metric, points) => {
    findings.push({ code, severity, title, detail, metric });
    score += points;
  };

  // --- Rule 1: Main Window Duty Cycle & Focus Loss ---
  if (totalWindowMs >= 4000 && activeDutyCyclePct < 95) {
    if (activeDutyCyclePct < 75) {
      const pts = Math.min(34, Math.round(24 + (75 - activeDutyCyclePct) * 0.25));
      addFinding(
        'WINDOW_DUTY_CYCLE_CRITICAL',
        'critical',
        'Severe Exam Window Focus Loss',
        `Exam window active duty cycle fell to ${activeDutyCyclePct}% (${round1(blurredMs / 1000)}s blurred / ${round1(tabHiddenMs / 1000)}s hidden across ${blurCount} focus losses).`,
        { activeDutyCyclePct, blurredMs: roundInt(blurredMs), tabHiddenMs: roundInt(tabHiddenMs), blurCount },
        pts
      );
    } else if (activeDutyCyclePct < 88) {
      const pts = Math.round(14 + ((88 - activeDutyCyclePct) / 13) * 10);
      addFinding(
        'WINDOW_DUTY_CYCLE_DEGRADED',
        'high',
        'Elevated Window Blur / Tab-Switch Duty Cycle',
        `Exam window was active only ${activeDutyCyclePct}% of elapsed time (${round1(blurredMs / 1000)}s unfocused; longest excursion ${round1(longestBlurMs / 1000)}s).`,
        { activeDutyCyclePct, blurredMs: roundInt(blurredMs), longestBlurMs: roundInt(longestBlurMs), blurCount },
        pts
      );
    } else {
      addFinding(
        'WINDOW_FOCUS_INTERRUPTION',
        'medium',
        'Window Focus Interruptions Recorded',
        `Exam window active duty cycle dropped to ${activeDutyCyclePct}% (${blurCount} blur event(s), longest ${round1(longestBlurMs / 1000)}s).`,
        { activeDutyCyclePct, blurCount, longestBlurMs: roundInt(longestBlurMs) },
        8
      );
    }
  } else if (blurCount >= 3 || longestBlurMs >= 8000 || tabHiddenMs >= 4000) {
    addFinding(
      'FREQUENT_WINDOW_BLUR',
      longestBlurMs >= 10_000 || blurCount >= 5 ? 'high' : 'medium',
      'Repeated or Prolonged Window Blur',
      `Detected ${blurCount} window blur/hidden event(s) (longest ${round1(longestBlurMs / 1000)}s, hidden ${round1(tabHiddenMs / 1000)}s).`,
      { blurCount, longestBlurMs: roundInt(longestBlurMs), tabHiddenMs: roundInt(tabHiddenMs) },
      longestBlurMs >= 10_000 || blurCount >= 5 ? 16 : 10
    );
  }

  // --- Rule 2: 24-Zone Screen Eye-Focus & Off-Screen Saccades ---
  if (totalGazeMs >= 3000 && onScreenFocusPct < 80) {
    const offMap = gaze.offScreenMs || { left: 0, right: 0, top: 0, bottom: 0 };
    const topOffDir = Object.entries(offMap).sort((a, b) => (b[1] || 0) - (a[1] || 0))[0]?.[0] || 'perimeter';
    if (onScreenFocusPct < 65) {
      const pts = Math.min(28, Math.round(18 + (65 - onScreenFocusPct) * 0.25));
      addFinding(
        'LOW_ON_SCREEN_GAZE_FOCUS',
        'high',
        'Sustained Off-Screen Eye Gaze',
        `Candidate maintained on-screen gaze only ${onScreenFocusPct}% of tracked gaze time (${round1(offScreenFocusMs / 1000)}s off-screen, predominantly ${topOffDir}).`,
        { onScreenFocusPct, offScreenFocusMs: roundInt(offScreenFocusMs), dominantOffScreenZone: topOffDir },
        pts
      );
    } else {
      addFinding(
        'MODERATE_OFF_SCREEN_GAZE',
        'medium',
        'Elevated Off-Screen Gaze Time',
        `On-screen eye focus dropped to ${onScreenFocusPct}% (${round1(offScreenFocusMs / 1000)}s off-screen, predominantly ${topOffDir}).`,
        { onScreenFocusPct, offScreenFocusMs: roundInt(offScreenFocusMs), dominantOffScreenZone: topOffDir },
        11
      );
    }
  }

  if (saccadeOutCount >= 6 && saccadesPerMinute >= 8) {
    addFinding(
      'HIGH_OFF_SCREEN_SACCADE_RATE',
      saccadesPerMinute >= 14 ? 'high' : 'medium',
      'Frequent Off-Screen Glance Transitions',
      `Recorded ${saccadeOutCount} on-screen → off-screen gaze transitions (${saccadesPerMinute}/min), consistent with repeated reference/device checking.`,
      { saccadeOutCount, saccadesPerMinute },
      saccadesPerMinute >= 14 ? 14 : 9
    );
  }

  // --- Rule 3: Shannon Gaze Entropy / Abnormal Fixation Concentration ---
  if (onScreenFocusMs >= 8000) {
    if (gazeEntropyBits < 1.15 && dominantCellPct >= 75 && examZoneFocusPct < 65) {
      addFinding(
        'ABNORMAL_GAZE_TUNNEL_FIXATION',
        'high',
        'Tunnel-Fixated Off-Content Gaze Pattern',
        `24-zone Shannon gaze entropy collapsed to ${gazeEntropyBits} bits (${dominantCellPct}% dwell in one cell while exam-zone focus was ${examZoneFocusPct}%) — consistent with reading a docked floating overlay.`,
        { gazeEntropyBits, dominantCellPct, examZoneFocusPct },
        16
      );
    } else if (onScreenFocusMs >= 15_000 && gazeEntropyBits < 0.85 && dominantCellPct >= 85) {
      addFinding(
        'LOW_GAZE_ENTROPY_FIXATION',
        'medium',
        'Abnormally Concentrated Screen Fixation',
        `24-zone Shannon gaze entropy was ${gazeEntropyBits} bits (${dominantCellPct}% concentrated in cell #${gaze.dominantCell ?? 0}) versus normal multi-cell reading scanpaths.`,
        { gazeEntropyBits, dominantCellPct, dominantCell: gaze.dominantCell ?? null },
        9
      );
    }
  }

  // --- Rule 4: Cursor Outside Duty Cycle, Boundary Exit Edge Bias & Idleness ---
  if (totalCursorMs >= 5000 && cursorOutsidePct >= 12) {
    const highCursor = cursorOutsidePct >= 25;
    addFinding(
      'CURSOR_OUTSIDE_EXCESSIVE',
      highCursor ? 'high' : 'medium',
      'Excessive Cursor Time Outside Exam Viewport',
      `Pointer spent ${cursorOutsidePct}% (${round1(cursorOutsideMs / 1000)}s) outside the exam viewport across ${cursorExitCount} exit(s).`,
      { cursorOutsidePct, cursorOutsideMs: roundInt(cursorOutsideMs), cursorExitCount },
      highCursor ? Math.min(22, Math.round(14 + (cursorOutsidePct - 25) * 0.25)) : 9
    );
  }

  if (cursorExitCount >= 4 && edgeBiasRatio >= 0.75 && dominantExitEdge) {
    const edgePct = round1(edgeBiasRatio * 100);
    const isSideEdge = dominantExitEdge === 'left' || dominantExitEdge === 'right';
    const sev = cursorExitCount >= 6 && isSideEdge ? 'high' : 'medium';
    addFinding(
      'CURSOR_EDGE_EXIT_BIAS',
      sev,
      'Directional Cursor Boundary Exit Bias',
      `${edgePct}% of cursor exits (${cursor.exitsByEdge?.[dominantExitEdge] ?? 0}/${cursorExitCount}) crossed the ${dominantExitEdge} viewport edge${isSideEdge ? ' — strong side-by-side second monitor or external workspace indicator' : ''}.`,
      { edgeBiasRatio, dominantExitEdge, cursorExitCount, exitsByEdge: cursor.exitsByEdge || null },
      sev === 'high' ? 16 : 11
    );
  }

  if (totalCursorMs >= 60_000 && idleCursorMs >= 45_000 && idleCursorMs / totalCursorMs >= 0.65) {
    addFinding(
      'PROLONGED_CURSOR_IDLENESS',
      'low',
      'Extended Pointer Inactivity During Active Exam',
      `Pointer remained completely stationary for ${round1(idleCursorMs / 1000)}s (>15s idle threshold) while exam window stayed active.`,
      { idleCursorMs: roundInt(idleCursorMs) },
      5
    );
  }

  // --- Rule 5: Cursor Teleportation / KVM / Macro Detector ---
  if (teleportJumpCount >= 1) {
    const sev = teleportJumpCount >= 3 ? 'critical' : teleportJumpCount === 2 ? 'high' : 'medium';
    const pts = teleportJumpCount >= 3 ? Math.min(34, 24 + (teleportJumpCount - 3) * 3) : teleportJumpCount === 2 ? 18 : 11;
    addFinding(
      'CURSOR_TELEPORTATION_DETECTED',
      sev,
      'Cursor Teleportation / Remote Input Signature',
      `Detected ${teleportJumpCount} instantaneous cursor jump(s) exceeding ${TELEPORT_DISTANCE_PX}px in <${TELEPORT_MAX_DT_MS}ms with zero intermediate motion — characteristic of remote desktop, KVM switch, or scripted automation.`,
      { teleportJumpCount, thresholdPx: TELEPORT_DISTANCE_PX, thresholdMs: TELEPORT_MAX_DT_MS },
      pts
    );
  }

  // --- Rule 6: Post-Leave Answer Causality ("Post-Blur / Post-Cursor-Exit / Post-Off-Screen-Gaze Flip") ---
  if (postLeaveAnswerFlips >= 1) {
    const sev = postLeaveAnswerFlips >= 2 ? 'critical' : 'high';
    const pts = Math.min(38, 22 + (postLeaveAnswerFlips - 1) * 9 + Math.max(0, suspiciousPostLeaveSelections - postLeaveAnswerFlips) * 4);
    addFinding(
      'POST_LEAVE_ANSWER_FLIP',
      sev,
      'Causal Post-Leave Answer Flip Detected',
      `Candidate changed an existing answer ${postLeaveAnswerFlips} time(s) (${suspiciousPostLeaveSelections} total post-leave selection(s)) within 6.0s of returning from a window blur, cursor excursion, or sustained off-screen gaze.`,
      { postLeaveAnswerFlips, suspiciousPostLeaveSelections },
      pts
    );
  } else if (suspiciousPostLeaveSelections >= 1) {
    const sev = suspiciousPostLeaveSelections >= 2 ? 'high' : 'medium';
    const pts = Math.min(28, 14 + (suspiciousPostLeaveSelections - 1) * 7);
    addFinding(
      'POST_LEAVE_ANSWER_SELECTION',
      sev,
      'Suspicious Post-Leave Answer Selection',
      `Candidate submitted ${suspiciousPostLeaveSelections} answer selection(s) within 6.0s of returning from a prolonged window blur, cursor exit, or sustained off-screen gaze.`,
      { suspiciousPostLeaveSelections, postLeaveAnswerFlips },
      pts
    );
  }

  // --- Rule 7: Per-Question Cognitive Pacing / Impossible WPM ---
  if (impossibleWpmQuestions >= 1) {
    const sev =
      impossibleWpmQuestions >= 3 ? 'critical' : impossibleWpmQuestions === 2 ? 'high' : 'medium';
    const pts = Math.min(28, 11 + (impossibleWpmQuestions - 1) * 7);
    addFinding(
      'IMPOSSIBLE_READING_WPM',
      sev,
      'Implausibly Fast Question Reading / Answer Pacing',
      `${impossibleWpmQuestions} MBA question(s) answered at an impossible reading pace (peak ${round1(maxObservedWpm)} WPM; items: ${impossibleQuestionIds.slice(0, 5).join(', ') || 'n/a'}).`,
      { impossibleWpmQuestions, maxObservedWpm: round1(maxObservedWpm), questionIds: impossibleQuestionIds },
      pts
    );
  }

  // --- Rule 8: Per-Question Audio Speech Correlation ---
  if (totalAudioSpeechMs >= 5000 || maxQuestionAudioMs >= 4000) {
    const sev = totalAudioSpeechMs >= 12_000 ? 'high' : 'medium';
    addFinding(
      'QUESTION_AUDIO_SPEECH_ACTIVITY',
      sev,
      'Sustained Speech Activity During Exam Questions',
      `Recorded ${round1(totalAudioSpeechMs / 1000)}s of cumulative speech activity across exam items (max ${round1(maxQuestionAudioMs / 1000)}s on a single question).`,
      { totalAudioSpeechMs: roundInt(totalAudioSpeechMs), maxQuestionAudioMs: roundInt(maxQuestionAudioMs) },
      sev === 'high' ? 16 : 9
    );
  }

  // --- Rule 9: Browser Extension Attestation Findings ---
  const bannedExtensions = Array.isArray(att.bannedExtensions) ? att.bannedExtensions : [];
  if (bannedExtensions.length > 0) {
    addFinding(
      'BANNED_EXTENSION_DETECTED',
      'critical',
      'Prohibited Browser Extension Attested',
      `Veritas Browser Guard extension detected ${bannedExtensions.length} prohibited extension(s): ${bannedExtensions.slice(0, 5).join(', ')}.`,
      { bannedExtensions },
      Math.min(38, 28 + (bannedExtensions.length - 1) * 5)
    );
  }

  const openTabCount = Math.max(0, Number(att.openTabCount ?? 0));
  const openWindowCount = Math.max(0, Number(att.openWindowCount ?? 0));
  if (openTabCount > 1 || openWindowCount > 1) {
    const sev = openTabCount >= 3 || openWindowCount > 1 ? 'high' : 'medium';
    addFinding(
      'EXTENSION_MULTI_TAB_VIOLATION',
      sev,
      'Unauthorized Concurrent Browser Tabs / Windows',
      `Extension attestation reported ${openTabCount || 1} open tab(s) across ${openWindowCount || 1} browser window(s) during locked exam.`,
      { openTabCount, openWindowCount },
      sev === 'high' ? 18 : 11
    );
  }

  // --- Rule 10: Desktop Sentinel OS Attestation Findings ---
  const suspiciousProcesses = Array.isArray(att.suspiciousProcesses) ? att.suspiciousProcesses : [];
  if (suspiciousProcesses.length > 0) {
    addFinding(
      'DESKTOP_SUSPICIOUS_PROCESSES',
      'critical',
      'Prohibited OS Process / Overlay Detected by Desktop Sentinel',
      `Veritas Desktop Sentinel detected ${suspiciousProcesses.length} prohibited OS process(es): ${suspiciousProcesses.slice(0, 5).join(', ')}.`,
      { suspiciousProcesses },
      Math.min(42, 30 + (suspiciousProcesses.length - 1) * 6)
    );
  }

  const displayCount = Math.max(0, Number(att.displayCount ?? 0));
  if (displayCount > 1) {
    addFinding(
      'DESKTOP_MULTI_DISPLAY_ATTESTED',
      'high',
      'Multiple Active Displays Reported by Companion Agent',
      `Companion attestation verified ${displayCount} active display monitors attached to the exam workstation.`,
      { displayCount },
      18
    );
  }

  const behavioralAnomalyScore = Math.round(clamp(score, 0, 100));

  let riskTier = 'LOW';
  if (behavioralAnomalyScore >= 65) riskTier = 'CRITICAL';
  else if (behavioralAnomalyScore >= 40) riskTier = 'HIGH';
  else if (behavioralAnomalyScore >= 18) riskTier = 'ELEVATED';

  findings.sort((a, b) => (SEVERITY_ORDER[b.severity] || 0) - (SEVERITY_ORDER[a.severity] || 0));

  return {
    behavioralAnomalyScore,
    riskTier,
    activeDutyCyclePct,
    onScreenFocusPct,
    cursorOutsidePct,
    suspiciousPostLeaveSelections,
    postLeaveAnswerFlips,
    impossibleWpmQuestions,
    teleportJumpCount,
    findings,
  };
}

/* ============================================================================
 * DETERMINISTIC TELEMETRY COLLECTOR
 * ============================================================================ */

export class DeterministicTelemetryCollector {
  constructor(options = {}) {
    this.sessionId = options.sessionId || null;
    this.onEvent = typeof options.onEvent === 'function' ? options.onEvent : null;
    this.tickIntervalMs = Math.max(250, Number(options.tickIntervalMs ?? 1000));
    this.attestationPingIntervalMs = Math.max(1000, Number(options.attestationPingIntervalMs ?? 5000));
    this.defaultGazeFrameMs = Math.max(10, Number(options.defaultGazeFrameMs ?? 250));
    this.maxGazeFrameDeltaMs = Math.max(500, Number(options.maxGazeFrameDeltaMs ?? 5000));
    this.enableNodeTimers = Boolean(options.enableNodeTimers);
    this.examContentRect = normalizeRect(options.examContentRect);

    this._tickTimer = null;
    this._pingTimer = null;
    this._boundHandlers = null;
    this._desktopAgentUnsubscribe = null;
    this.active = false;

    this.reset();
  }

  reset() {
    // Timing & clock tracking
    this._startedAt = null;
    this._lastAccountingTs = null;
    this._lastEventTs = null;
    this._usingSyntheticClock = false;

    // 1. 24-Zone Screen Eye-Focus Heatmap + 4 Off-Screen Perimeter Zones
    this.heatmapMs = new Array(HEATMAP_CELLS).fill(0);
    this.offScreenMs = { left: 0, right: 0, top: 0, bottom: 0 };
    this.onScreenFocusMs = 0;
    this.offScreenFocusMs = 0;
    this.examZoneFocusMs = 0;
    this.saccadeOutCount = 0;
    this.gazeSampleCount = 0;
    this._firstGazeTs = null;
    this._lastGazeTs = null;
    this._lastGazeState = null; // 'on_screen' | 'off_screen'
    this._offScreenStreakStartTs = null;
    this._offScreenStreakMs = 0;
    this._offScreenStreakDir = null;
    this._lastOffScreenGazeEndTs = null;
    this._lastQualifyingOffScreenGazeEndTs = null;
    this._lastQualifyingOffScreenGazeDurationMs = 0;
    this._lastQualifyingOffScreenGazeDir = null;

    // 2. Main Window Active vs. Blurred / Hidden Millisecond Duty Cycle
    this.mainWindowActiveMs = 0;
    this.mainWindowBlurredMs = 0;
    this.tabHiddenMs = 0;
    this.blurCount = 0;
    this.longestBlurMs = 0;
    this.blurEvents = [];
    this._windowFocused = true;
    this._tabHidden = false;
    this._currentBlurStartTs = null;
    this._currentBlurQuestionId = null;
    this._lastBlurEndTs = null;
    this._lastQualifyingBlurEndTs = null;
    this._lastQualifyingBlurDurationMs = 0;

    // 3. Cursor / Pointer Leave-Screen, Boundary Exit Bias & Teleportation
    this.cursorInsideMs = 0;
    this.cursorOutsideMs = 0;
    this.cursorExitCount = 0;
    this.exitsByEdge = { left: 0, right: 0, top: 0, bottom: 0 };
    this.idleCursorMs = 0;
    this.totalPointerDistancePx = 0;
    this.teleportJumpCount = 0;
    this.teleportEvents = [];
    this._cursorInside = true;
    this._justEnteredViewport = false;
    this._lastPointerX = null;
    this._lastPointerY = null;
    this._lastPointerMoveTs = null;
    this._lastMoveInsideTs = null;
    this._currentCursorExitStartTs = null;
    this._lastExitEdge = null;
    this._lastCursorExitEndTs = null;
    this._lastQualifyingCursorExitEndTs = null;
    this._lastQualifyingCursorExitDurationMs = 0;
    this._lastQualifyingCursorExitEdge = null;

    // 4. Per-Question Micro-Timeline & Cognitive Pacing
    this._questions = new Map();
    this._currentQuestionId = null;
    this.totalCalculatorMs = 0;
    this.totalAudioSpeechMs = 0;

    // 5. Post-Leave Answer Causality Correlator
    this.suspiciousPostLeaveSelections = 0;
    this.postLeaveAnswerFlips = 0;
    this.postLeaveEvidence = [];

    // 6. Extension & Desktop Sentinel Attestation Bridge
    this.environmentAttestation = {
      extensionConnected: false,
      extensionVersion: null,
      desktopAgentConnected: false,
      desktopAgentVersion: null,
      openTabCount: 1,
      openWindowCount: 1,
      displayCount: 1,
      bannedExtensions: [],
      suspiciousProcesses: [],
      lastAttestationTs: null,
      attestationSignature: null,
    };
  }

  _noteTimestamp(ts) {
    const t = Number(ts);
    if (!Number.isFinite(t)) return Date.now();
    if (Math.abs(Date.now() - t) > 3_600_000) {
      this._usingSyntheticClock = true;
    }
    if (this._lastEventTs === null || t > this._lastEventTs) {
      this._lastEventTs = t;
    }
    return t;
  }

  _resolveNow(explicitTs = undefined) {
    if (explicitTs !== undefined && explicitTs !== null && Number.isFinite(Number(explicitTs))) {
      return this._noteTimestamp(Number(explicitTs));
    }
    if (this._usingSyntheticClock && this._lastEventTs !== null) {
      return this._lastEventTs;
    }
    return this._noteTimestamp(Date.now());
  }

  /**
   * Advances millisecond-accurate duty-cycle, cursor inside/outside, idle-cursor,
   * and active-question dwell accumulators up to `now`.
   */
  _advanceTime(now) {
    const ts = this._noteTimestamp(now);
    if (this._startedAt === null) {
      this._startedAt = ts;
    }
    if (this._lastAccountingTs === null) {
      this._lastAccountingTs = ts;
      if (this._lastPointerMoveTs === null) this._lastPointerMoveTs = ts;
      return 0;
    }

    const prevTs = this._lastAccountingTs;
    const dt = ts - prevTs;
    if (dt <= 0) return 0;

    this._lastAccountingTs = ts;

    const examWindowActive = this._windowFocused && !this._tabHidden;
    const currentQ = this._currentQuestionId ? this._questions.get(this._currentQuestionId) : null;

    // Stream 2: Main window active vs blurred / hidden ms
    if (examWindowActive) {
      this.mainWindowActiveMs += dt;
    } else {
      this.mainWindowBlurredMs += dt;
      if (this._tabHidden) {
        this.tabHiddenMs += dt;
      }
      if (currentQ) {
        currentQ.windowBlurMs += dt;
      }
    }

    // Stream 3: Cursor inside vs outside & >15s idle ms while exam active
    if (this._cursorInside) {
      this.cursorInsideMs += dt;
      if (examWindowActive) {
        const idleOrigin = (this._lastPointerMoveTs ?? this._startedAt) + CURSOR_IDLE_THRESHOLD_MS;
        if (ts > idleOrigin) {
          this.idleCursorMs += Math.max(0, ts - Math.max(prevTs, idleOrigin));
        }
      }
    } else {
      this.cursorOutsideMs += dt;
      if (currentQ) {
        currentQ.cursorOutMs += dt;
      }
    }

    // Stream 4: Per-question total dwell ms
    if (currentQ) {
      currentQ.totalDwellMs += dt;
    }

    return dt;
  }

  /**
   * Public deterministic accounting tick (called automatically every 1s in browser,
   * or callable directly with synthetic timestamps in unit tests).
   */
  tick(timestamp = undefined) {
    const ts = this._resolveNow(timestamp);
    return this._advanceTime(ts);
  }

  setExamContentRect(rect, viewport = null) {
    this.examContentRect = normalizeRect(rect, viewport);
    return { ...this.examContentRect };
  }

  /* --------------------------------------------------------------------------
   * STREAM 1: 24-ZONE EYE-FOCUS HEATMAP + 4 OFF-SCREEN PERIMETER ZONES
   * -------------------------------------------------------------------------- */

  /**
   * Records a single eye-gaze / head-pose frame.
   * Accepts normalized screen coords `gaze.sx/sy` (or `gazeNormX/Y`), VisionEngine
   * centered `gaze.x/y` in `[-1, 1]`, or `headPose` fallback.
   */
  recordGazeFrame({ gaze, headPose, lookingAway, timestamp, examContentRect, dtMs } = {}) {
    const explicitTs = timestamp !== undefined && timestamp !== null && Number.isFinite(Number(timestamp));
    const ts = explicitTs ? this._noteTimestamp(Number(timestamp)) : this._resolveNow();

    if (this._startedAt === null) {
      this._startedAt = ts;
      this._lastAccountingTs = ts;
      this._lastPointerMoveTs = ts;
    } else if (ts > (this._lastAccountingTs ?? ts)) {
      this._advanceTime(ts);
    }

    let deltaMs;
    if (dtMs !== undefined && Number.isFinite(Number(dtMs))) {
      deltaMs = clamp(Number(dtMs), 0, this.maxGazeFrameDeltaMs);
    } else if (this._lastGazeTs === null) {
      deltaMs = this.defaultGazeFrameMs;
    } else if (explicitTs) {
      deltaMs = clamp(Math.max(0, ts - this._lastGazeTs), 0, this.maxGazeFrameDeltaMs);
    } else {
      const rawDelta = ts - this._lastGazeTs;
      deltaMs =
        rawDelta <= 0
          ? this.defaultGazeFrameMs
          : clamp(rawDelta, 0, this.maxGazeFrameDeltaMs);
    }

    if (this._firstGazeTs === null) {
      this._firstGazeTs = ts;
    }
    this._lastGazeTs = ts;
    this.gazeSampleCount += 1;

    const { sx, sy } = extractNormalizedGaze({ gaze, headPose });
    const outOfBounds = sx < 0 || sx > 1 || sy < 0 || sy > 1;
    const isOffScreen = Boolean(lookingAway) || Boolean(gaze?.lookingAway) || outOfBounds;

    const rect = examContentRect ? normalizeRect(examContentRect) : this.examContentRect;
    let zone = null;
    let cellIndex = null;

    if (isOffScreen) {
      zone = classifyOffScreenZone(sx, sy, gaze, headPose);
      this.offScreenMs[zone] += deltaMs;
      this.offScreenFocusMs += deltaMs;

      if (this._currentQuestionId) {
        const q = this._questions.get(this._currentQuestionId);
        if (q) q.gazeOffScreenMs += deltaMs;
      }

      if (this._lastGazeState === 'on_screen') {
        this.saccadeOutCount += 1;
      }
      if (this._lastGazeState !== 'off_screen') {
        this._offScreenStreakStartTs = ts;
        this._offScreenStreakMs = deltaMs;
      } else {
        this._offScreenStreakMs += deltaMs;
      }
      this._offScreenStreakDir = zone;
      this._lastGazeState = 'off_screen';
    } else {
      // Close any active off-screen gaze streak on return to screen
      if (this._lastGazeState === 'off_screen') {
        const wallDur =
          this._offScreenStreakStartTs !== null ? Math.max(0, ts - this._offScreenStreakStartTs) : 0;
        const streakDur = Math.max(wallDur, this._offScreenStreakMs);
        this._lastOffScreenGazeEndTs = ts;
        if (streakDur >= QUALIFYING_OFF_SCREEN_GAZE_MS) {
          this._lastQualifyingOffScreenGazeEndTs = ts;
          this._lastQualifyingOffScreenGazeDurationMs = streakDur;
          this._lastQualifyingOffScreenGazeDir = this._offScreenStreakDir || 'perimeter';
        }
        this._offScreenStreakStartTs = null;
        this._offScreenStreakMs = 0;
        this._offScreenStreakDir = null;
      }

      const col = Math.min(HEATMAP_COLS - 1, Math.max(0, Math.floor(sx * HEATMAP_COLS)));
      const row = Math.min(HEATMAP_ROWS - 1, Math.max(0, Math.floor(sy * HEATMAP_ROWS)));
      cellIndex = row * HEATMAP_COLS + col;

      this.heatmapMs[cellIndex] += deltaMs;
      this.onScreenFocusMs += deltaMs;

      if (sx >= rect.left && sx <= rect.right && sy >= rect.top && sy <= rect.bottom) {
        this.examZoneFocusMs += deltaMs;
      }

      this._lastGazeState = 'on_screen';
    }

    return {
      ts,
      dtMs: deltaMs,
      sx: round3(sx),
      sy: round3(sy),
      isOffScreen,
      cellIndex,
      offScreenZone: zone,
    };
  }

  /* --------------------------------------------------------------------------
   * STREAM 2: MAIN WINDOW ACTIVE VS BLURRED / HIDDEN DUTY CYCLE
   * -------------------------------------------------------------------------- */

  _applyWindowState(nextFocused, nextHidden, ts) {
    this._advanceTime(ts);

    const wasInactive = !this._windowFocused || this._tabHidden;
    const isInactive = !nextFocused || nextHidden;

    this._windowFocused = Boolean(nextFocused);
    this._tabHidden = Boolean(nextHidden);

    if (!wasInactive && isInactive) {
      this.blurCount += 1;
      this._currentBlurStartTs = ts;
      this._currentBlurQuestionId = this._currentQuestionId;
    } else if (wasInactive && !isInactive) {
      const startTs = this._currentBlurStartTs ?? ts;
      const durationMs = Math.max(0, ts - startTs);
      if (durationMs > this.longestBlurMs) {
        this.longestBlurMs = durationMs;
      }
      this.blurEvents.push({
        startTs,
        endTs: ts,
        durationMs: roundInt(durationMs),
        questionId: this._currentBlurQuestionId,
      });
      if (this.blurEvents.length > MAX_BLUR_EVENTS) {
        this.blurEvents.shift();
      }
      this._lastBlurEndTs = ts;
      if (durationMs >= QUALIFYING_BLUR_MS) {
        this._lastQualifyingBlurEndTs = ts;
        this._lastQualifyingBlurDurationMs = durationMs;
      }
      this._currentBlurStartTs = null;
      this._currentBlurQuestionId = null;
    }
  }

  recordWindowBlur(timestamp = undefined) {
    const ts = this._resolveNow(timestamp);
    this._applyWindowState(false, this._tabHidden, ts);
  }

  recordWindowFocus(timestamp = undefined) {
    const ts = this._resolveNow(timestamp);
    this._applyWindowState(true, false, ts);
  }

  recordVisibilityChange(hidden, timestamp = undefined) {
    const ts = this._resolveNow(timestamp);
    const isHidden = Boolean(hidden);
    const nextFocused = isHidden ? false : this._windowFocused;
    this._applyWindowState(nextFocused, isHidden, ts);
  }

  /* --------------------------------------------------------------------------
   * STREAM 3: CURSOR LEAVE-SCREEN, BOUNDARY EXIT BIAS & TELEPORTATION
   * -------------------------------------------------------------------------- */

  recordPointerMove({ x, y, timestamp, viewportWidth, viewportHeight } = {}) {
    const ts = this._resolveNow(timestamp);
    this._advanceTime(ts);

    const px = Number(x);
    const py = Number(y);
    if (!Number.isFinite(px) || !Number.isFinite(py)) {
      this._lastPointerMoveTs = ts;
      return { teleported: false };
    }

    // If pointer moved inside while previously flagged outside, close the exit excursion
    if (!this._cursorInside) {
      this._closeCursorExit(ts);
      this._justEnteredViewport = true;
    }

    let teleported = false;
    let distancePx = 0;
    let dtMoveMs = null;

    if (
      !this._justEnteredViewport &&
      this._lastPointerX !== null &&
      this._lastPointerY !== null &&
      this._lastMoveInsideTs !== null
    ) {
      distancePx = Math.hypot(px - this._lastPointerX, py - this._lastPointerY);
      dtMoveMs = ts - this._lastMoveInsideTs;
      this.totalPointerDistancePx += distancePx;

      if (distancePx > TELEPORT_DISTANCE_PX && dtMoveMs >= 0 && dtMoveMs < TELEPORT_MAX_DT_MS) {
        teleported = true;
        this.teleportJumpCount += 1;
        const jumpRecord = {
          ts,
          fromX: round1(this._lastPointerX),
          fromY: round1(this._lastPointerY),
          toX: round1(px),
          toY: round1(py),
          distancePx: round1(distancePx),
          dtMs: round1(dtMoveMs),
          questionId: this._currentQuestionId,
        };
        this.teleportEvents.push(jumpRecord);
        if (this.teleportEvents.length > MAX_TELEPORT_EVENTS) {
          this.teleportEvents.shift();
        }
        this._emit(
          'behavioral_cursor_teleport',
          this.teleportJumpCount >= 3 ? 'critical' : 'high',
          0.92,
          `Instantaneous cursor jump of ${jumpRecord.distancePx}px in ${jumpRecord.dtMs}ms detected.`,
          jumpRecord
        );
      }
    }

    this._justEnteredViewport = false;
    this._lastPointerX = px;
    this._lastPointerY = py;
    this._lastPointerMoveTs = ts;
    this._lastMoveInsideTs = ts;

    // Cache viewport dimensions if explicitly supplied (helpful for headless tests)
    if (viewportWidth && viewportHeight) {
      this._lastViewport = { width: Number(viewportWidth), height: Number(viewportHeight) };
    }

    return { teleported, distancePx: round1(distancePx), dtMs: dtMoveMs };
  }

  recordPointerLeave({ x, y, timestamp, viewportWidth, viewportHeight } = {}) {
    const ts = this._resolveNow(timestamp);
    this._advanceTime(ts);

    // Deduplicate mouseout + mouseleave firing back-to-back
    if (!this._cursorInside) return { edge: this._lastExitEdge, duplicate: true };

    const { width, height } = getViewportSize(
      viewportWidth ?? this._lastViewport?.width,
      viewportHeight ?? this._lastViewport?.height
    );
    const coordX = Number.isFinite(Number(x)) ? Number(x) : this._lastPointerX;
    const coordY = Number.isFinite(Number(y)) ? Number(y) : this._lastPointerY;
    const edge = inferExitEdge(coordX, coordY, width, height);

    this._cursorInside = false;
    this._currentCursorExitStartTs = ts;
    this._lastExitEdge = edge;
    this.cursorExitCount += 1;
    this.exitsByEdge[edge] += 1;

    return { edge, duplicate: false };
  }

  _closeCursorExit(ts) {
    if (this._cursorInside) return 0;
    const startTs = this._currentCursorExitStartTs ?? ts;
    const durationMs = Math.max(0, ts - startTs);
    this._cursorInside = true;
    this._currentCursorExitStartTs = null;
    this._lastCursorExitEndTs = ts;
    if (durationMs >= QUALIFYING_CURSOR_EXIT_MS) {
      this._lastQualifyingCursorExitEndTs = ts;
      this._lastQualifyingCursorExitDurationMs = durationMs;
      this._lastQualifyingCursorExitEdge = this._lastExitEdge;
    }
    return durationMs;
  }

  recordPointerEnter({ x, y, timestamp } = {}) {
    const ts = this._resolveNow(timestamp);
    this._advanceTime(ts);
    const awayDurationMs = this._closeCursorExit(ts);
    this._justEnteredViewport = true;
    this._lastPointerMoveTs = ts;
    if (Number.isFinite(Number(x)) && Number.isFinite(Number(y))) {
      this._lastPointerX = Number(x);
      this._lastPointerY = Number(y);
      this._lastMoveInsideTs = ts;
    }
    return { awayDurationMs };
  }

  recordWheel({ timestamp } = {}) {
    const ts = this._resolveNow(timestamp);
    this._advanceTime(ts);
    this._lastPointerMoveTs = ts;
    if (this._currentQuestionId) {
      const q = this._questions.get(this._currentQuestionId);
      if (q) q.scrollEvents += 1;
    }
  }

  recordMouseDown({ x, y, timestamp } = {}) {
    const ts = this._resolveNow(timestamp);
    this._advanceTime(ts);
    this._lastPointerMoveTs = ts;
    if (Number.isFinite(Number(x)) && Number.isFinite(Number(y))) {
      return this.recordPointerMove({ x, y, timestamp: ts });
    }
    return { teleported: false };
  }

  /* --------------------------------------------------------------------------
   * STREAM 4 & 5: PER-QUESTION TIMELINE & POST-LEAVE ANSWER CAUSALITY
   * -------------------------------------------------------------------------- */

  _ensureQuestion(questionId, meta = {}, ts = Date.now()) {
    const key = String(questionId);
    let q = this._questions.get(key);
    if (!q) {
      q = {
        questionId: key,
        visitCount: 0,
        firstEnteredTs: ts,
        lastEnteredTs: ts,
        totalDwellMs: 0,
        firstReadToAnswerMs: null,
        answerChanges: [],
        currentAnswer: null,
        gazeOffScreenMs: 0,
        cursorOutMs: 0,
        windowBlurMs: 0,
        audioSpeechMs: 0,
        calculatorMs: 0,
        scrollEvents: 0,
        wordCount: Math.max(0, Number(meta.wordCount ?? 0)),
        difficulty: meta.difficulty ?? null,
        topic: meta.topic ?? null,
      };
      this._questions.set(key, q);
    } else {
      if (meta.wordCount !== undefined && Number(meta.wordCount) > 0) {
        q.wordCount = Number(meta.wordCount);
      }
      if (meta.difficulty !== undefined) q.difficulty = meta.difficulty;
      if (meta.topic !== undefined) q.topic = meta.topic;
    }
    return q;
  }

  enterQuestion(questionId, { wordCount, difficulty, topic, timestamp } = {}) {
    if (questionId === null || questionId === undefined) return null;
    const ts = this._resolveNow(timestamp);
    this._advanceTime(ts);

    const key = String(questionId);
    const q = this._ensureQuestion(key, { wordCount, difficulty, topic }, ts);

    if (this._currentQuestionId !== key) {
      q.visitCount += 1;
      q.lastEnteredTs = ts;
      this._currentQuestionId = key;
    }

    return this._serializeQuestion(q);
  }

  recordCalculatorUsage(ms, questionId = undefined) {
    const delta = Math.max(0, Number(ms) || 0);
    if (delta <= 0) return;
    this.totalCalculatorMs += delta;
    const targetId = questionId !== undefined ? String(questionId) : this._currentQuestionId;
    if (targetId && this._questions.has(targetId)) {
      this._questions.get(targetId).calculatorMs += delta;
    }
  }

  recordAudioSpeechOnQuestion(ms, questionId = undefined) {
    const delta = Math.max(0, Number(ms) || 0);
    if (delta <= 0) return;
    this.totalAudioSpeechMs += delta;
    const targetId = questionId !== undefined ? String(questionId) : this._currentQuestionId;
    if (targetId && this._questions.has(targetId)) {
      this._questions.get(targetId).audioSpeechMs += delta;
    }
  }

  /**
   * Records an answer selection or flip on `questionId` and runs Stream 5
   * Post-Leave Answer Causality Correlation (within 6s of returning from a
   * >=2s window blur, >=2.5s cursor exit, or >=3s sustained off-screen gaze).
   */
  recordAnswerChange(questionId, canonicalIndex, displayIndex = canonicalIndex, tsOrOptions = undefined) {
    if (questionId === null || questionId === undefined) return null;
    const explicitTs =
      tsOrOptions && typeof tsOrOptions === 'object' ? tsOrOptions.timestamp : tsOrOptions;
    const ts = this._resolveNow(explicitTs);
    this._advanceTime(ts);

    const key = String(questionId);
    const q = this._ensureQuestion(key, {}, ts);
    if (q.visitCount === 0) {
      q.visitCount = 1;
      this._currentQuestionId = key;
    }

    const from = q.currentAnswer;
    const to = canonicalIndex;
    if (from === to) {
      return {
        questionId: key,
        unchanged: true,
        suspiciousPostLeave: false,
        isAnswerFlip: false,
      };
    }

    q.currentAnswer = to;
    if (q.firstReadToAnswerMs === null) {
      const readMs = q.totalDwellMs > 0 ? q.totalDwellMs : Math.max(0, ts - q.firstEnteredTs);
      q.firstReadToAnswerMs = roundInt(readMs);
    }

    // Measure elapsed time since last blur, cursor exit, and off-screen gaze
    const ongoingBlurMs =
      this._currentBlurStartTs !== null ? Math.max(0, ts - this._currentBlurStartTs) : 0;
    const msSinceLastBlur =
      this._currentBlurStartTs !== null
        ? 0
        : this._lastBlurEndTs !== null
        ? roundInt(Math.max(0, ts - this._lastBlurEndTs))
        : null;

    const ongoingCursorOutMs =
      !this._cursorInside && this._currentCursorExitStartTs !== null
        ? Math.max(0, ts - this._currentCursorExitStartTs)
        : 0;
    const msSinceLastCursorExit = !this._cursorInside
      ? 0
      : this._lastCursorExitEndTs !== null
      ? roundInt(Math.max(0, ts - this._lastCursorExitEndTs))
      : null;

    const ongoingOffGazeMs =
      this._lastGazeState === 'off_screen'
        ? Math.max(
            this._offScreenStreakStartTs !== null ? Math.max(0, ts - this._offScreenStreakStartTs) : 0,
            this._offScreenStreakMs
          )
        : 0;
    const msSinceLastOffScreenGaze =
      this._lastGazeState === 'off_screen'
        ? 0
        : this._lastOffScreenGazeEndTs !== null
        ? roundInt(Math.max(0, ts - this._lastOffScreenGazeEndTs))
        : null;

    // Stream 5: Deterministic Post-Leave Causality Evaluation (<= 6000ms after qualifying leave)
    const triggers = [];

    if (ongoingBlurMs >= QUALIFYING_BLUR_MS) {
      triggers.push({
        type: 'window_blur',
        awayDurationMs: roundInt(ongoingBlurMs),
        msSinceReturn: 0,
      });
    } else if (
      this._lastQualifyingBlurEndTs !== null &&
      ts - this._lastQualifyingBlurEndTs >= 0 &&
      ts - this._lastQualifyingBlurEndTs <= POST_LEAVE_WINDOW_MS
    ) {
      triggers.push({
        type: 'window_blur',
        awayDurationMs: roundInt(this._lastQualifyingBlurDurationMs),
        msSinceReturn: roundInt(ts - this._lastQualifyingBlurEndTs),
      });
    }

    if (ongoingCursorOutMs >= QUALIFYING_CURSOR_EXIT_MS) {
      triggers.push({
        type: 'cursor_exit',
        awayDurationMs: roundInt(ongoingCursorOutMs),
        msSinceReturn: 0,
        edge: this._lastExitEdge,
      });
    } else if (
      this._lastQualifyingCursorExitEndTs !== null &&
      ts - this._lastQualifyingCursorExitEndTs >= 0 &&
      ts - this._lastQualifyingCursorExitEndTs <= POST_LEAVE_WINDOW_MS
    ) {
      triggers.push({
        type: 'cursor_exit',
        awayDurationMs: roundInt(this._lastQualifyingCursorExitDurationMs),
        msSinceReturn: roundInt(ts - this._lastQualifyingCursorExitEndTs),
        edge: this._lastQualifyingCursorExitEdge,
      });
    }

    if (ongoingOffGazeMs >= QUALIFYING_OFF_SCREEN_GAZE_MS) {
      triggers.push({
        type: 'off_screen_gaze',
        awayDurationMs: roundInt(ongoingOffGazeMs),
        msSinceReturn: 0,
        direction: this._offScreenStreakDir,
      });
    } else if (
      this._lastQualifyingOffScreenGazeEndTs !== null &&
      ts - this._lastQualifyingOffScreenGazeEndTs >= 0 &&
      ts - this._lastQualifyingOffScreenGazeEndTs <= POST_LEAVE_WINDOW_MS
    ) {
      triggers.push({
        type: 'off_screen_gaze',
        awayDurationMs: roundInt(this._lastQualifyingOffScreenGazeDurationMs),
        msSinceReturn: roundInt(ts - this._lastQualifyingOffScreenGazeEndTs),
        direction: this._lastQualifyingOffScreenGazeDir,
      });
    }

    const suspiciousPostLeave = triggers.length > 0;
    const isAnswerFlip = from !== null && from !== undefined && from !== to;

    const changeRecord = {
      from,
      to,
      displayIndex,
      ts,
      msSinceLastBlur,
      msSinceLastCursorExit,
      msSinceLastOffScreenGaze,
      suspiciousPostLeave,
      isAnswerFlip,
    };
    q.answerChanges.push(changeRecord);

    if (suspiciousPostLeave) {
      this.suspiciousPostLeaveSelections += 1;
      if (isAnswerFlip) {
        this.postLeaveAnswerFlips += 1;
      }

      const evidenceRecord = {
        ts,
        questionId: key,
        from,
        to,
        displayIndex,
        isAnswerFlip,
        triggers,
        msSinceLastBlur,
        msSinceLastCursorExit,
        msSinceLastOffScreenGaze,
      };
      this.postLeaveEvidence.push(evidenceRecord);
      if (this.postLeaveEvidence.length > MAX_POST_LEAVE_EVIDENCE) {
        this.postLeaveEvidence.shift();
      }

      this._emit(
        isAnswerFlip ? 'behavioral_post_leave_answer_flip' : 'behavioral_post_leave_selection',
        isAnswerFlip ? 'high' : 'medium',
        isAnswerFlip ? 0.94 : 0.84,
        isAnswerFlip
          ? `Answer flipped (${from} → ${to}) on ${key} within 6s of ${triggers.map((t) => t.type).join(' + ')}.`
          : `Answer selected (${to}) on ${key} within 6s of ${triggers.map((t) => t.type).join(' + ')}.`,
        evidenceRecord
      );
    }

    return {
      ...changeRecord,
      questionId: key,
      triggers,
    };
  }

  /* --------------------------------------------------------------------------
   * STREAM 6: EXTENSION & DESKTOP SENTINEL ATTESTATION BRIDGE
   * -------------------------------------------------------------------------- */

  _ingestAttestationPayload(rawPayload, origin = 'extension') {
    if (!rawPayload || typeof rawPayload !== 'object') return this.environmentAttestation;
    const nested =
      rawPayload.payload && typeof rawPayload.payload === 'object'
        ? rawPayload.payload
        : rawPayload.attestation && typeof rawPayload.attestation === 'object'
        ? rawPayload.attestation
        : null;
    const payload = nested ? { ...rawPayload, ...nested } : { ...rawPayload };
    if (
      !Array.isArray(payload.suspiciousProcesses) &&
      Array.isArray(rawPayload.processScan?.findings)
    ) {
      payload.suspiciousProcesses = rawPayload.processScan.findings;
    }

    const att = this.environmentAttestation;

    if (origin === 'extension' || payload.extensionConnected === true || payload.extensionVersion) {
      att.extensionConnected = payload.extensionConnected ?? true;
      if (payload.extensionVersion || payload.version) {
        att.extensionVersion = String(payload.extensionVersion || payload.version);
      }
    }

    if (origin === 'desktop_agent' || payload.desktopAgentConnected === true || payload.desktopAgentVersion) {
      att.desktopAgentConnected = payload.desktopAgentConnected ?? true;
      if (payload.desktopAgentVersion || (origin === 'desktop_agent' && payload.version)) {
        att.desktopAgentVersion = String(payload.desktopAgentVersion || payload.version);
      }
    }

    if (payload.openTabCount !== undefined && Number.isFinite(Number(payload.openTabCount))) {
      att.openTabCount = Math.max(0, roundInt(Number(payload.openTabCount)));
    }
    if (payload.openWindowCount !== undefined && Number.isFinite(Number(payload.openWindowCount))) {
      att.openWindowCount = Math.max(0, roundInt(Number(payload.openWindowCount)));
    }
    if (payload.displayCount !== undefined && Number.isFinite(Number(payload.displayCount))) {
      att.displayCount = Math.max(1, roundInt(Number(payload.displayCount)));
    }
    if (Array.isArray(payload.bannedExtensions)) {
      att.bannedExtensions =
        payload.replaceLists === true
          ? dedupeStringList([], payload.bannedExtensions)
          : dedupeStringList(att.bannedExtensions, payload.bannedExtensions);
    }
    if (Array.isArray(payload.suspiciousProcesses)) {
      att.suspiciousProcesses =
        payload.replaceLists === true
          ? dedupeStringList([], payload.suspiciousProcesses)
          : dedupeStringList(att.suspiciousProcesses, payload.suspiciousProcesses);
    }

    const ts = Number(payload.lastAttestationTs ?? payload.timestamp);
    att.lastAttestationTs = Number.isFinite(ts) ? ts : Date.now();

    if (payload.attestationSignature !== undefined || payload.signature !== undefined) {
      att.attestationSignature = payload.attestationSignature ?? payload.signature;
    }

    return { ...att };
  }

  pingExtension() {
    if (typeof window === 'undefined' || typeof window.postMessage !== 'function') return false;
    try {
      window.postMessage(
        {
          source: PAGE_MESSAGE_SOURCE,
          type: EXTENSION_PING_TYPE,
          sessionId: this.sessionId,
          ts: Date.now(),
        },
        '*'
      );
      return true;
    } catch {
      return false;
    }
  }

  probeDesktopAgent() {
    if (typeof window === 'undefined') return false;
    const agent = window.__VERITAS_DESKTOP_AGENT__;
    if (!agent || typeof agent !== 'object') return false;

    this._ingestAttestationPayload(
      {
        desktopAgentConnected: true,
        desktopAgentVersion: agent.version || agent.agentVersion || '1.0.0',
        displayCount: agent.displayCount,
        openWindowCount: agent.openWindowCount,
        suspiciousProcesses: agent.suspiciousProcesses,
        bannedExtensions: agent.bannedExtensions,
        attestationSignature: agent.attestationSignature || agent.signature,
      },
      'desktop_agent'
    );

    const fetcher =
      typeof agent.getAttestation === 'function'
        ? () => agent.getAttestation()
        : typeof agent.getTelemetry === 'function'
        ? () => agent.getTelemetry()
        : typeof agent.getStatus === 'function'
        ? () => agent.getStatus()
        : null;

    if (fetcher) {
      try {
        Promise.resolve(fetcher())
          .then((res) => {
            if (res && typeof res === 'object') {
              this._ingestAttestationPayload(res, 'desktop_agent');
            }
          })
          .catch(() => {});
      } catch {
        // Ignore bridge error
      }
    }

    const subscribeFn =
      typeof agent.onSentinelUpdate === 'function'
        ? agent.onSentinelUpdate.bind(agent)
        : typeof agent.onTelemetry === 'function'
        ? agent.onTelemetry.bind(agent)
        : null;
    if (!this._desktopAgentUnsubscribe && subscribeFn) {
      try {
        const unsub = subscribeFn((payload) => {
          this._ingestAttestationPayload(payload, 'desktop_agent');
        });
        if (typeof unsub === 'function') {
          this._desktopAgentUnsubscribe = unsub;
        }
      } catch {
        // Ignore bridge subscription error
      }
    }

    return true;
  }

  /**
   * Injects simulated Chrome Extension or Electron Desktop Sentinel telemetry
   * for IT evaluation, Red-Team demos, and deterministic test suites.
   */
  injectSimulatedAgentTelemetry(payload = {}) {
    if (!payload || typeof payload !== 'object') return { ...this.environmentAttestation };

    const inferredOrigin =
      payload.desktopAgentConnected ||
      payload.desktopAgentVersion ||
      (Array.isArray(payload.suspiciousProcesses) && payload.suspiciousProcesses.length > 0 && !payload.extensionConnected)
        ? 'desktop_agent'
        : 'extension';

    const merged = { ...payload };
    if (
      merged.extensionConnected === undefined &&
      (merged.extensionVersion ||
        (Array.isArray(merged.bannedExtensions) && merged.bannedExtensions.length > 0) ||
        merged.openTabCount !== undefined)
    ) {
      merged.extensionConnected = true;
    }
    if (
      merged.desktopAgentConnected === undefined &&
      (merged.desktopAgentVersion ||
        (Array.isArray(merged.suspiciousProcesses) && merged.suspiciousProcesses.length > 0))
    ) {
      merged.desktopAgentConnected = true;
    }

    const res = this._ingestAttestationPayload(merged, inferredOrigin);
    if (!this.environmentAttestation.attestationSignature && merged.attestationSignature !== null) {
      this.environmentAttestation.attestationSignature = `sim-${this.environmentAttestation.lastAttestationTs}`;
    }
    return {
      ...res,
      bannedExtensions: [...this.environmentAttestation.bannedExtensions],
      suspiciousProcesses: [...this.environmentAttestation.suspiciousProcesses],
      attestationSignature: this.environmentAttestation.attestationSignature,
    };
  }

  /* --------------------------------------------------------------------------
   * LIFECYCLE: START / STOP (ZERO MEMORY LEAKS)
   * -------------------------------------------------------------------------- */

  start(startTimestamp = undefined) {
    if (this.active) return this;
    this.active = true;

    const ts =
      startTimestamp !== undefined && Number.isFinite(Number(startTimestamp))
        ? this._noteTimestamp(Number(startTimestamp))
        : this._noteTimestamp(Date.now());

    if (this._startedAt === null) this._startedAt = ts;
    this._lastAccountingTs = ts;
    if (this._lastPointerMoveTs === null) this._lastPointerMoveTs = ts;

    if (typeof window !== 'undefined' && typeof document !== 'undefined') {
      this._windowFocused =
        typeof document.hasFocus === 'function' ? Boolean(document.hasFocus()) : true;
      this._tabHidden = Boolean(document.hidden);
      if (!this._windowFocused || this._tabHidden) {
        this._currentBlurStartTs = ts;
        this._currentBlurQuestionId = this._currentQuestionId;
      }

      const onFocus = () => {
        if (!this.active) return;
        this.recordWindowFocus(Date.now());
      };

      const onBlur = () => {
        if (!this.active) return;
        this.recordWindowBlur(Date.now());
      };

      const onVisibilityChange = () => {
        if (!this.active) return;
        this.recordVisibilityChange(Boolean(document.hidden), Date.now());
      };

      const onMouseLeave = (ev) => {
        if (!this.active) return;
        this.recordPointerLeave({
          x: ev?.clientX,
          y: ev?.clientY,
          timestamp: Date.now(),
        });
      };

      const onMouseOut = (ev) => {
        if (!this.active) return;
        if (ev && !ev.relatedTarget && !ev.toElement) {
          this.recordPointerLeave({
            x: ev.clientX,
            y: ev.clientY,
            timestamp: Date.now(),
          });
        }
      };

      const onMouseEnter = (ev) => {
        if (!this.active) return;
        this.recordPointerEnter({
          x: ev?.clientX,
          y: ev?.clientY,
          timestamp: Date.now(),
        });
      };

      const onMouseMove = (ev) => {
        if (!this.active) return;
        this.recordPointerMove({
          x: ev?.clientX,
          y: ev?.clientY,
          timestamp: Date.now(),
        });
      };

      const onWheel = () => {
        if (!this.active) return;
        this.recordWheel({ timestamp: Date.now() });
      };

      const onMouseDown = (ev) => {
        if (!this.active) return;
        this.recordMouseDown({
          x: ev?.clientX,
          y: ev?.clientY,
          timestamp: Date.now(),
        });
      };

      const onMessage = (ev) => {
        if (!this.active) return;
        const data = ev?.data;
        if (!data || typeof data !== 'object') return;
        if (data.source !== EXTENSION_MESSAGE_SOURCE) return;
        if (
          data.type === EXTENSION_TELEMETRY_TYPE ||
          data.type === 'VERITAS_EXT_PONG' ||
          data.type === 'ATTESTATION_PONG' ||
          data.type === 'HELLO'
        ) {
          this._ingestAttestationPayload(data, 'extension');
        }
      };

      this._boundHandlers = {
        onFocus,
        onBlur,
        onVisibilityChange,
        onMouseLeave,
        onMouseOut,
        onMouseEnter,
        onMouseMove,
        onWheel,
        onMouseDown,
        onMessage,
      };

      window.addEventListener('focus', onFocus);
      window.addEventListener('blur', onBlur);
      window.addEventListener('message', onMessage);
      window.addEventListener('wheel', onWheel, { passive: true });
      window.addEventListener('mousedown', onMouseDown, { passive: true });
      document.addEventListener('visibilitychange', onVisibilityChange);
      document.addEventListener('mouseleave', onMouseLeave);
      document.addEventListener('mouseout', onMouseOut);
      document.addEventListener('mouseenter', onMouseEnter);
      document.addEventListener('mousemove', onMouseMove, { passive: true });

      // Deterministic 1s accounting tick
      this._tickTimer = setInterval(() => {
        if (this.active) this.tick(Date.now());
      }, this.tickIntervalMs);
      this._tickTimer?.unref?.();

      // Immediate + periodic extension ping & desktop sentinel probe
      this.probeDesktopAgent();
      this.pingExtension();
      this._pingTimer = setInterval(() => {
        if (!this.active) return;
        this.probeDesktopAgent();
        this.pingExtension();
      }, this.attestationPingIntervalMs);
      this._pingTimer?.unref?.();
    } else if (this.enableNodeTimers) {
      this._tickTimer = setInterval(() => {
        if (this.active) this.tick(Date.now());
      }, this.tickIntervalMs);
      this._tickTimer?.unref?.();
    }

    return this;
  }

  stop(stopTimestamp = undefined) {
    if (this.active) {
      const ts =
        stopTimestamp !== undefined
          ? this._noteTimestamp(Number(stopTimestamp))
          : this._usingSyntheticClock && this._lastEventTs !== null
          ? this._lastEventTs
          : Date.now();
      this._advanceTime(ts);
    }

    this.active = false;

    if (this._tickTimer) {
      clearInterval(this._tickTimer);
      this._tickTimer = null;
    }
    if (this._pingTimer) {
      clearInterval(this._pingTimer);
      this._pingTimer = null;
    }

    if (this._boundHandlers && typeof window !== 'undefined' && typeof document !== 'undefined') {
      const h = this._boundHandlers;
      window.removeEventListener('focus', h.onFocus);
      window.removeEventListener('blur', h.onBlur);
      window.removeEventListener('message', h.onMessage);
      window.removeEventListener('wheel', h.onWheel);
      window.removeEventListener('mousedown', h.onMouseDown);
      document.removeEventListener('visibilitychange', h.onVisibilityChange);
      document.removeEventListener('mouseleave', h.onMouseLeave);
      document.removeEventListener('mouseout', h.onMouseOut);
      document.removeEventListener('mouseenter', h.onMouseEnter);
      document.removeEventListener('mousemove', h.onMouseMove);
      this._boundHandlers = null;
    }

    if (this._desktopAgentUnsubscribe) {
      try {
        this._desktopAgentUnsubscribe();
      } catch {
        // Ignore unsubscribe error
      }
      this._desktopAgentUnsubscribe = null;
    }

    return this;
  }

  /* --------------------------------------------------------------------------
   * SNAPSHOT SERIALIZATION (POST /api/sessions/:id/telemetry-summary & HUD)
   * -------------------------------------------------------------------------- */

  _serializeQuestion(q) {
    const totalDwellMs = roundInt(q.totalDwellMs);
    const impliedWpm =
      q.wordCount > 0 && totalDwellMs > 500
        ? round1(q.wordCount / (totalDwellMs / 60_000))
        : 0;
    return {
      questionId: q.questionId,
      visitCount: q.visitCount,
      totalDwellMs,
      firstReadToAnswerMs: q.firstReadToAnswerMs,
      answerChanges: q.answerChanges.map((c) => ({ ...c })),
      currentAnswer: q.currentAnswer,
      gazeOffScreenMs: roundInt(q.gazeOffScreenMs),
      cursorOutMs: roundInt(q.cursorOutMs),
      windowBlurMs: roundInt(q.windowBlurMs),
      audioSpeechMs: roundInt(q.audioSpeechMs),
      calculatorMs: roundInt(q.calculatorMs),
      scrollEvents: q.scrollEvents,
      wordCount: q.wordCount,
      difficulty: q.difficulty,
      topic: q.topic,
      impliedWpm,
    };
  }

  getSnapshot(now = undefined) {
    let ts;
    if (now !== undefined && now !== null && Number.isFinite(Number(now))) {
      ts = this._noteTimestamp(Number(now));
      this._advanceTime(ts);
    } else if (this._usingSyntheticClock) {
      ts = this._lastEventTs ?? this._lastAccountingTs ?? Date.now();
    } else if (this.active) {
      ts = Date.now();
      this._advanceTime(ts);
    } else {
      ts = this._lastAccountingTs ?? Date.now();
    }

    // 1. Gaze summary
    const heatmapMs = this.heatmapMs.map((v) => roundInt(v));
    const onScreenFocusMs = roundInt(this.onScreenFocusMs);
    const offScreenFocusMs = roundInt(this.offScreenFocusMs);
    const examZoneFocusMs = roundInt(this.examZoneFocusMs);
    const totalGazeMs = onScreenFocusMs + offScreenFocusMs;
    const onScreenFocusPct =
      totalGazeMs > 0 ? round1(clamp((onScreenFocusMs / totalGazeMs) * 100, 0, 100)) : 100;
    const examZoneFocusPct =
      totalGazeMs > 0 ? round1(clamp((examZoneFocusMs / totalGazeMs) * 100, 0, 100)) : 100;
    const gazeEntropyBits = computeShannonEntropyBits(heatmapMs);
    const normalizedGazeEntropy =
      MAX_GAZE_ENTROPY_BITS > 0 ? round3(clamp01(gazeEntropyBits / MAX_GAZE_ENTROPY_BITS)) : 0;

    let dominantCell = null;
    let dominantCellMs = 0;
    for (let i = 0; i < heatmapMs.length; i += 1) {
      if (heatmapMs[i] > dominantCellMs) {
        dominantCellMs = heatmapMs[i];
        dominantCell = i;
      }
    }
    const dominantCellPct =
      onScreenFocusMs > 0 ? round1((dominantCellMs / onScreenFocusMs) * 100) : 0;

    const elapsedMs = this._startedAt !== null ? Math.max(0, roundInt(ts - this._startedAt)) : 0;
    const gazeSpanMs =
      this._firstGazeTs !== null && this._lastGazeTs !== null
        ? Math.max(totalGazeMs, this._lastGazeTs - this._firstGazeTs)
        : totalGazeMs;
    const saccadeWindowMs = Math.max(gazeSpanMs, elapsedMs);
    const saccadesPerMinute =
      this.saccadeOutCount > 0 && saccadeWindowMs > 0
        ? round2(this.saccadeOutCount / (Math.max(saccadeWindowMs, 1000) / 60_000))
        : 0;

    // 2. Window focus duty cycle
    const mainWindowActiveMs = roundInt(this.mainWindowActiveMs);
    const mainWindowBlurredMs = roundInt(this.mainWindowBlurredMs);
    const tabHiddenMs = roundInt(this.tabHiddenMs);
    const totalWindowMs = mainWindowActiveMs + mainWindowBlurredMs;
    const activeDutyCyclePct =
      totalWindowMs > 0
        ? round1(clamp((mainWindowActiveMs / totalWindowMs) * 100, 0, 100))
        : 100;
    const ongoingBlurMs =
      this._currentBlurStartTs !== null ? Math.max(0, roundInt(ts - this._currentBlurStartTs)) : 0;
    const longestBlurMs = Math.max(roundInt(this.longestBlurMs), ongoingBlurMs);

    // 3. Cursor metrics
    const cursorInsideMs = roundInt(this.cursorInsideMs);
    const cursorOutsideMs = roundInt(this.cursorOutsideMs);
    const totalCursorMs = cursorInsideMs + cursorOutsideMs;
    const cursorOutsidePct =
      totalCursorMs > 0 ? round1(clamp((cursorOutsideMs / totalCursorMs) * 100, 0, 100)) : 0;

    const exitsByEdge = { ...this.exitsByEdge };
    let dominantExitEdge = null;
    let maxEdgeExits = 0;
    for (const edge of ['left', 'right', 'top', 'bottom']) {
      if (exitsByEdge[edge] > maxEdgeExits) {
        maxEdgeExits = exitsByEdge[edge];
        dominantExitEdge = edge;
      }
    }
    const edgeBiasRatio =
      this.cursorExitCount > 0 ? round3(clamp01(maxEdgeExits / this.cursorExitCount)) : 0;

    // 4. Per-question serialized map
    const questions = {};
    for (const [id, q] of this._questions.entries()) {
      questions[id] = this._serializeQuestion(q);
    }

    const baseSnapshot = {
      version: '4.0.0',
      sessionId: this.sessionId,
      capturedAt: new Date(ts).toISOString(),
      startedAt: this._startedAt,
      elapsedMs,
      active: this.active,
      gaze: {
        cols: HEATMAP_COLS,
        rows: HEATMAP_ROWS,
        heatmapMs,
        offScreenMs: {
          left: roundInt(this.offScreenMs.left),
          right: roundInt(this.offScreenMs.right),
          top: roundInt(this.offScreenMs.top),
          bottom: roundInt(this.offScreenMs.bottom),
        },
        onScreenFocusMs,
        offScreenFocusMs,
        examZoneFocusMs,
        onScreenFocusPct,
        examZoneFocusPct,
        gazeEntropyBits,
        maxGazeEntropyBits: MAX_GAZE_ENTROPY_BITS,
        normalizedGazeEntropy,
        dominantCell,
        dominantCellPct,
        saccadeOutCount: this.saccadeOutCount,
        saccadesPerMinute,
        totalSamples: this.gazeSampleCount,
        examContentRect: { ...this.examContentRect },
      },
      windowFocus: {
        mainWindowActiveMs,
        mainWindowBlurredMs,
        tabHiddenMs,
        activeDutyCyclePct,
        blurCount: this.blurCount,
        longestBlurMs,
        currentlyFocused: this._windowFocused,
        currentlyHidden: this._tabHidden,
        blurEvents: this.blurEvents.map((e) => ({ ...e })),
      },
      cursor: {
        cursorInsideMs,
        cursorOutsideMs,
        cursorOutsidePct,
        cursorExitCount: this.cursorExitCount,
        exitsByEdge,
        edgeBiasRatio,
        dominantExitEdge,
        idleCursorMs: roundInt(this.idleCursorMs),
        totalPointerDistancePx: round1(this.totalPointerDistancePx),
        teleportJumpCount: this.teleportJumpCount,
        teleportEvents: this.teleportEvents.map((e) => ({ ...e })),
        currentlyInside: this._cursorInside,
      },
      questions,
      currentQuestionId: this._currentQuestionId,
      totals: {
        calculatorMs: roundInt(this.totalCalculatorMs),
        audioSpeechMs: roundInt(this.totalAudioSpeechMs),
        questionsVisited: this._questions.size,
      },
      causality: {
        suspiciousPostLeaveSelections: this.suspiciousPostLeaveSelections,
        postLeaveAnswerFlips: this.postLeaveAnswerFlips,
        evidence: this.postLeaveEvidence.map((ev) => ({
          ...ev,
          triggers: ev.triggers.map((t) => ({ ...t })),
        })),
      },
      environmentAttestation: {
        ...this.environmentAttestation,
        bannedExtensions: [...this.environmentAttestation.bannedExtensions],
        suspiciousProcesses: [...this.environmentAttestation.suspiciousProcesses],
      },
    };

    const inference = computeDeterministicInference(baseSnapshot);

    return {
      ...baseSnapshot,
      inference,
    };
  }

  _emit(eventType, severity, confidence, description, metadata = {}) {
    if (!this.onEvent) return;
    try {
      this.onEvent({
        source: 'browser',
        eventType,
        severity,
        confidence,
        description,
        metadata,
        timestamp: new Date().toISOString(),
      });
    } catch {
      // Non-fatal callback error
    }
  }
}

export default DeterministicTelemetryCollector;
