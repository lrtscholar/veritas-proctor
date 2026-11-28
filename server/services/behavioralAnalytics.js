import { ACCOMMODATION_PRESETS } from '../../shared/constants.js';

const HEATMAP_COLS = 6;
const HEATMAP_ROWS = 4;
const HEATMAP_CELLS = HEATMAP_COLS * HEATMAP_ROWS; // 24 cells (6x4)

const IMPOSSIBLE_WPM_THRESHOLD = 850;
const POST_LEAVE_FLIP_WINDOW_MS = 6000;

// Minimum standard-deviation floors for cohort Z-scores so tight small cohorts
// do not produce artificial infinite/extreme Z-scores on minor normal variation.
const COHORT_MIN_STD = {
  dwellMs: 25_000,
  awayPct: 3.0,
  offScreenPct: 4.0,
  cursorExits: 1.5,
};

const REGION_LABELS = [
  ['upper-left', 'upper-left-center', 'upper-center', 'upper-center', 'upper-right-center', 'upper-right'],
  ['mid-left', 'center-left', 'center', 'center', 'center-right', 'mid-right'],
  ['mid-left', 'center-left', 'center', 'center', 'center-right', 'mid-right'],
  ['lower-left', 'lower-left-center', 'lower-center', 'lower-center', 'lower-right-center', 'lower-right'],
];

// Default neutral reading distribution across the 6x4 viewport grid (sums to 1.0)
const BASELINE_HEATMAP_WEIGHTS = [
  0.015, 0.035, 0.055, 0.055, 0.035, 0.015,
  0.025, 0.075, 0.135, 0.135, 0.075, 0.025,
  0.020, 0.055, 0.080, 0.080, 0.055, 0.020,
  0.005, 0.005, 0.005, 0.005, 0.005, 0.005,
];

function num(value, fallback = 0) {
  const n = Number(value);
  return Number.isFinite(n) ? n : fallback;
}

function nonNeg(value, fallback = 0) {
  return Math.max(0, num(value, fallback));
}

function round1(value) {
  return Number(num(value, 0).toFixed(1));
}

function round2(value) {
  return Number(num(value, 0).toFixed(2));
}

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, num(value, min)));
}

function median(values) {
  const clean = values.filter((v) => Number.isFinite(v)).sort((a, b) => a - b);
  if (clean.length === 0) return 0;
  const mid = Math.floor(clean.length / 2);
  if (clean.length % 2 === 0) {
    return (clean[mid - 1] + clean[mid]) / 2;
  }
  return clean[mid];
}

function meanAndStd(values, minStd = 1) {
  const clean = values.filter((v) => Number.isFinite(v));
  if (clean.length === 0) return { mean: 0, std: minStd, rawStd: 0 };
  const avg = clean.reduce((sum, v) => sum + v, 0) / clean.length;
  const variance =
    clean.length > 1
      ? clean.reduce((sum, v) => sum + (v - avg) ** 2, 0) / clean.length
      : 0;
  const rawStd = Math.sqrt(variance);
  return {
    mean: avg,
    rawStd,
    std: Math.max(rawStd, minStd),
  };
}

export function computeQuestionWordCount(question) {
  if (!question) return 55;
  const stem = String(question.stem || question.text || '').trim();
  const optionsText = Array.isArray(question.options)
    ? question.options.map((o) => String(o || '')).join(' ')
    : '';
  const combined = `${stem} ${optionsText}`.trim();
  if (!combined) return 55;
  return combined.split(/\s+/).filter(Boolean).length;
}

export function resolveBehavioralAccommodations(session, user) {
  const userAcc = user?.accommodations && typeof user.accommodations === 'object'
    ? user.accommodations
    : {};
  const sessionAcc = session?.onboarding?.accommodations && typeof session.onboarding.accommodations === 'object'
    ? session.onboarding.accommodations
    : {};
  const merged = { ...userAcc, ...sessionAcc };

  const presetId = merged.preset || merged.id || 'none';
  const preset = ACCOMMODATION_PRESETS[presetId] || ACCOMMODATION_PRESETS.none;

  const extraTimeMultiplier = clamp(
    num(merged.extraTimeMultiplier ?? preset.extraTimeMultiplier, 1.0),
    1.0,
    4.0
  );
  const gazeToleranceMultiplier = clamp(
    num(merged.gazeToleranceMultiplier ?? preset.gazeToleranceMultiplier, 1.0),
    1.0,
    4.0
  );
  const audioToleranceMultiplier = clamp(
    num(merged.audioToleranceMultiplier ?? preset.audioToleranceMultiplier, 1.0),
    1.0,
    4.0
  );
  const allowExternalCalculator = Boolean(
    presetId === 'quantitative_financial_calc' ||
      merged.allowExternalCalculator ||
      preset.allowExternalCalculator
  );
  const screenReader = Boolean(
    presetId === 'screen_reader_assistive' ||
      merged.allowScreenReader ||
      preset.allowScreenReader
  );
  const neurodivergentGaze = Boolean(
    presetId === 'neurodivergent_gaze' ||
      merged.neurodivergentGaze ||
      merged.neurodivergent_gaze ||
      (gazeToleranceMultiplier >= 2.0 && !allowExternalCalculator)
  );

  return {
    presetId,
    label: merged.label || preset.label,
    extraTimeMultiplier,
    gazeToleranceMultiplier,
    audioToleranceMultiplier,
    allowBreaks: Boolean(merged.allowBreaks ?? preset.allowBreaks),
    allowExternalCalculator,
    neurodivergentGaze,
    screenReader,
  };
}

function normalizeHeatmapArray(raw) {
  const out = new Array(HEATMAP_CELLS).fill(0);
  if (!Array.isArray(raw)) return out;
  for (let i = 0; i < Math.min(raw.length, HEATMAP_CELLS); i += 1) {
    out[i] = Math.round(nonNeg(raw[i], 0));
  }
  return out;
}

function computeGazeEntropyBits(heatmapMs) {
  const total = heatmapMs.reduce((sum, v) => sum + nonNeg(v), 0);
  if (total <= 0) return 0;
  let entropy = 0;
  for (const v of heatmapMs) {
    if (v > 0) {
      const p = v / total;
      entropy -= p * Math.log2(p);
    }
  }
  return round2(entropy);
}

function estimateBaselineDurationMs(session) {
  const timings = session?.questionTimings || {};
  const timingSum = Object.values(timings).reduce((sum, v) => sum + nonNeg(v), 0);
  if (timingSum > 0) return timingSum;
  if (session?.startedAt) {
    const startMs = new Date(session.startedAt).getTime();
    const endMs = session?.submittedAt
      ? new Date(session.submittedAt).getTime()
      : Date.now();
    const pauseMs = nonNeg(session?.accumulatedPauseMs, 0);
    if (Number.isFinite(startMs) && Number.isFinite(endMs) && endMs > startMs) {
      return Math.max(0, endMs - startMs - pauseMs);
    }
  }
  return 0;
}

function normalizeStringArray(val) {
  if (!Array.isArray(val)) return [];
  const seen = new Set();
  const out = [];
  for (const item of val) {
    const str =
      typeof item === 'string'
        ? item.trim()
        : item && typeof item === 'object'
        ? String(item.name || item.id || item.processName || item.title || '').trim()
        : '';
    if (str && !seen.has(str.toLowerCase())) {
      seen.add(str.toLowerCase());
      out.push(str);
    }
  }
  return out;
}

function extractRawTelemetry(session) {
  const raw = session?.behavioralTelemetry || session?.behavioral_telemetry || null;
  if (!raw || typeof raw !== 'object' || Object.keys(raw).length === 0) {
    return null;
  }
  return raw;
}

function analyzeEyeFocus(raw, baselineDurationMs) {
  const eyeSrc = raw?.eyeFocus || raw?.eyeFocusSummary || raw?.gaze || raw || {};
  const hasExplicitHeatmap =
    Array.isArray(eyeSrc.heatmapMs) &&
    eyeSrc.heatmapMs.some((v) => nonNeg(v) > 0);
  const hasExplicitOffScreen =
    eyeSrc.offScreenMs &&
    typeof eyeSrc.offScreenMs === 'object' &&
    Object.values(eyeSrc.offScreenMs).some((v) => nonNeg(v) > 0);

  let synthesized =
    !raw ||
    (!hasExplicitHeatmap &&
      !hasExplicitOffScreen &&
      eyeSrc.onScreenMs === undefined &&
      eyeSrc.onScreenFocusMs === undefined &&
      eyeSrc.onScreenFocusPct === undefined);

  let heatmapMs;
  let offScreenMs;

  if (synthesized) {
    const baseMs = Math.max(0, Math.round(baselineDurationMs));
    heatmapMs = BASELINE_HEATMAP_WEIGHTS.map((w) => Math.round(baseMs * w));
    offScreenMs = { left: 0, right: 0, top: 0, bottom: 0 };
  } else {
    heatmapMs = hasExplicitHeatmap
      ? normalizeHeatmapArray(eyeSrc.heatmapMs)
      : (() => {
          const onMs = nonNeg(eyeSrc.onScreenMs ?? eyeSrc.onScreenFocusMs, baselineDurationMs);
          return BASELINE_HEATMAP_WEIGHTS.map((w) => Math.round(onMs * w));
        })();

    const rawOff = eyeSrc.offScreenMs || eyeSrc.offscreenMs || {};
    offScreenMs = {
      left: Math.round(nonNeg(rawOff.left, 0)),
      right: Math.round(nonNeg(rawOff.right, 0)),
      top: Math.round(nonNeg(rawOff.top, 0)),
      bottom: Math.round(nonNeg(rawOff.bottom, 0)),
    };
  }

  const heatmapSum = heatmapMs.reduce((sum, v) => sum + v, 0);
  const onScreenMs = hasExplicitHeatmap
    ? heatmapSum
    : Math.round(nonNeg(eyeSrc.onScreenMs ?? eyeSrc.onScreenFocusMs, heatmapSum));
  const totalOffScreenMs =
    offScreenMs.left + offScreenMs.right + offScreenMs.top + offScreenMs.bottom;
  const totalTrackedMs = onScreenMs + totalOffScreenMs;

  const heatmapPct = heatmapMs.map((v) =>
    heatmapSum > 0 ? round1((v / heatmapSum) * 100) : 0
  );

  const onScreenFocusPct =
    totalTrackedMs > 0
      ? round1((onScreenMs / totalTrackedMs) * 100)
      : eyeSrc.onScreenFocusPct !== undefined
      ? round1(clamp(eyeSrc.onScreenFocusPct, 0, 100))
      : 100;

  let dominantOffScreenDirection = 'none';
  let maxOffMs = 0;
  for (const dir of ['left', 'right', 'top', 'bottom']) {
    if (offScreenMs[dir] > maxOffMs) {
      maxOffMs = offScreenMs[dir];
      dominantOffScreenDirection = dir;
    }
  }
  const dominantOffScreenPct =
    totalOffScreenMs > 0 ? round1((maxOffMs / totalOffScreenMs) * 100) : 0;

  // Center reading cells: rows 1..2, cols 1..4
  let centerMs = 0;
  let hotspotIdx = 0;
  let hotspotVal = -1;
  for (let idx = 0; idx < HEATMAP_CELLS; idx += 1) {
    const r = Math.floor(idx / HEATMAP_COLS);
    const c = idx % HEATMAP_COLS;
    if ((r === 1 || r === 2) && c >= 1 && c <= 4) {
      centerMs += heatmapMs[idx];
    }
    if (heatmapMs[idx] > hotspotVal) {
      hotspotVal = heatmapMs[idx];
      hotspotIdx = idx;
    }
  }
  const centerFocusPct = heatmapSum > 0 ? round1((centerMs / heatmapSum) * 100) : 0;
  const hotspotRow = Math.floor(hotspotIdx / HEATMAP_COLS);
  const hotspotCol = hotspotIdx % HEATMAP_COLS;
  const hotspotCell = {
    index: hotspotIdx,
    row: hotspotRow,
    col: hotspotCol,
    pct: heatmapPct[hotspotIdx] || 0,
    region: REGION_LABELS[hotspotRow]?.[hotspotCol] || 'center',
  };

  // Lower-right / extreme corner concentration check (row 3 col 4..5 or row 2 col 5)
  const lowerRightCornerMs =
    heatmapMs[17] + heatmapMs[22] + heatmapMs[23];
  const lowerRightCornerPct =
    heatmapSum > 0 ? round1((lowerRightCornerMs / heatmapSum) * 100) : 0;

  const gazeEntropyBits = computeGazeEntropyBits(heatmapMs);

  let saccadesPerMinute = 0;
  if (eyeSrc.saccadesPerMinute !== undefined && Number.isFinite(Number(eyeSrc.saccadesPerMinute))) {
    saccadesPerMinute = round1(nonNeg(eyeSrc.saccadesPerMinute, 0));
  } else if (eyeSrc.saccadeCount !== undefined && totalTrackedMs > 0) {
    saccadesPerMinute = round1(nonNeg(eyeSrc.saccadeCount, 0) / (totalTrackedMs / 60_000));
  } else if (totalTrackedMs > 0 && synthesized) {
    saccadesPerMinute = 14.0;
  }

  return {
    synthesized,
    summary: {
      gridCols: HEATMAP_COLS,
      gridRows: HEATMAP_ROWS,
      heatmapMs,
      heatmapPct,
      onScreenMs,
      totalTrackedMs,
      onScreenFocusPct,
      centerFocusPct,
      lowerRightCornerPct,
      offScreenMs,
      totalOffScreenMs,
      dominantOffScreenDirection,
      dominantOffScreenPct,
      gazeEntropyBits,
      saccadesPerMinute,
      hotspotCell,
    },
  };
}

function analyzeWindowActivity(raw, baselineDurationMs) {
  const winSrc =
    raw?.windowActivity ||
    raw?.windowActivitySummary ||
    raw?.windowFocus ||
    raw?.window ||
    raw ||
    {};
  const hasExplicit =
    winSrc.mainWindowActiveMs !== undefined ||
    winSrc.mainWindowBlurredMs !== undefined ||
    winSrc.tabHiddenMs !== undefined ||
    winSrc.activeDutyCyclePct !== undefined ||
    winSrc.blurCount !== undefined;

  if (!raw || !hasExplicit) {
    const activeMs = Math.round(nonNeg(baselineDurationMs, 0));
    return {
      synthesized: true,
      summary: {
        mainWindowActiveMs: activeMs,
        mainWindowBlurredMs: 0,
        tabHiddenMs: 0,
        totalTrackedMs: activeMs,
        activeDutyCyclePct: 100,
        awayPct: 0,
        blurCount: 0,
        tabHiddenCount: 0,
        longestBlurMs: 0,
      },
    };
  }

  const mainWindowBlurredMs = Math.round(nonNeg(winSrc.mainWindowBlurredMs, 0));
  const tabHiddenMs = Math.round(nonNeg(winSrc.tabHiddenMs, 0));
  const mainWindowActiveMs = Math.round(
    nonNeg(
      winSrc.mainWindowActiveMs,
      Math.max(0, baselineDurationMs - mainWindowBlurredMs - tabHiddenMs)
    )
  );
  const totalTrackedMs = mainWindowActiveMs + mainWindowBlurredMs + tabHiddenMs;

  const activeDutyCyclePct =
    totalTrackedMs > 0
      ? round1((mainWindowActiveMs / totalTrackedMs) * 100)
      : winSrc.activeDutyCyclePct !== undefined
      ? round1(clamp(winSrc.activeDutyCyclePct, 0, 100))
      : 100;

  const awayPct = round1(Math.max(0, 100 - activeDutyCyclePct));
  const blurCount = Math.round(nonNeg(winSrc.blurCount, mainWindowBlurredMs > 0 ? 1 : 0));
  const tabHiddenCount = Math.round(nonNeg(winSrc.tabHiddenCount, tabHiddenMs > 0 ? 1 : 0));
  const longestBlurMs = Math.round(
    nonNeg(winSrc.longestBlurMs, Math.max(mainWindowBlurredMs > 0 ? Math.min(mainWindowBlurredMs, 5000) : 0, 0))
  );

  return {
    synthesized: false,
    summary: {
      mainWindowActiveMs,
      mainWindowBlurredMs,
      tabHiddenMs,
      totalTrackedMs,
      activeDutyCyclePct,
      awayPct,
      blurCount,
      tabHiddenCount,
      longestBlurMs,
    },
  };
}

function analyzeCursorTelemetry(raw, baselineDurationMs) {
  const curSrc = raw?.cursor || raw?.cursorTelemetry || raw?.cursorTelemetrySummary || raw || {};
  const hasExplicit =
    curSrc.cursorInsideMs !== undefined ||
    curSrc.cursorOutsideMs !== undefined ||
    curSrc.cursorExitCount !== undefined ||
    curSrc.exitsByEdge !== undefined ||
    curSrc.teleportJumpCount !== undefined;

  if (!raw || !hasExplicit) {
    const insideMs = Math.round(nonNeg(baselineDurationMs, 0));
    return {
      synthesized: true,
      summary: {
        cursorInsideMs: insideMs,
        cursorOutsideMs: 0,
        cursorOutsidePct: 0,
        cursorExitCount: 0,
        exitsByEdge: { left: 0, right: 0, top: 0, bottom: 0 },
        edgeBiasRatio: 0,
        dominantExitEdge: 'none',
        teleportJumpCount: 0,
        idleCursorMs: 0,
        suspiciousPostLeaveSelections: 0,
      },
    };
  }

  const rawEdges = curSrc.exitsByEdge || {};
  const exitsByEdge = {
    left: Math.round(nonNeg(rawEdges.left, 0)),
    right: Math.round(nonNeg(rawEdges.right, 0)),
    top: Math.round(nonNeg(rawEdges.top, 0)),
    bottom: Math.round(nonNeg(rawEdges.bottom, 0)),
  };
  const edgeSum = exitsByEdge.left + exitsByEdge.right + exitsByEdge.top + exitsByEdge.bottom;
  const cursorExitCount = Math.max(
    edgeSum,
    Math.round(nonNeg(curSrc.cursorExitCount, edgeSum))
  );

  let dominantExitEdge = 'none';
  let maxEdgeCount = 0;
  for (const edge of ['left', 'right', 'top', 'bottom']) {
    if (exitsByEdge[edge] > maxEdgeCount) {
      maxEdgeCount = exitsByEdge[edge];
      dominantExitEdge = edge;
    }
  }
  const edgeBiasRatio =
    cursorExitCount > 0 && maxEdgeCount > 0
      ? round2(maxEdgeCount / cursorExitCount)
      : 0;

  const cursorOutsideMs = Math.round(nonNeg(curSrc.cursorOutsideMs, 0));
  const cursorInsideMs = Math.round(
    nonNeg(curSrc.cursorInsideMs, Math.max(0, baselineDurationMs - cursorOutsideMs))
  );
  const totalCursorMs = cursorInsideMs + cursorOutsideMs;
  const cursorOutsidePct =
    totalCursorMs > 0 ? round1((cursorOutsideMs / totalCursorMs) * 100) : 0;

  const teleportJumpCount = Math.round(nonNeg(curSrc.teleportJumpCount, 0));
  const idleCursorMs = Math.round(nonNeg(curSrc.idleCursorMs, 0));
  const explicitPostLeave = Math.round(
    nonNeg(
      curSrc.suspiciousPostLeaveSelections ??
        raw?.suspiciousPostLeaveSelections ??
        raw?.causality?.suspiciousPostLeaveSelections ??
        raw?.causality?.postLeaveAnswerFlips,
      0
    )
  );

  return {
    synthesized: false,
    summary: {
      cursorInsideMs,
      cursorOutsideMs,
      cursorOutsidePct,
      cursorExitCount,
      exitsByEdge,
      edgeBiasRatio,
      dominantExitEdge,
      teleportJumpCount,
      idleCursorMs,
      suspiciousPostLeaveSelections: explicitPostLeave,
    },
  };
}

function buildQuestionTelemetryMap(raw) {
  const map = new Map();
  if (!raw) return map;

  const rawList =
    raw.questionTimeline ||
    raw.questionMetrics ||
    raw.questions ||
    raw.perQuestion ||
    null;

  if (Array.isArray(rawList)) {
    for (const item of rawList) {
      if (item && (item.questionId || item.id)) {
        map.set(String(item.questionId || item.id), item);
      }
    }
  } else if (rawList && typeof rawList === 'object') {
    for (const [qid, item] of Object.entries(rawList)) {
      if (item && typeof item === 'object') {
        map.set(String(qid), item);
      }
    }
  }
  return map;
}

function analyzeQuestionTimeline(session, exam, raw) {
  const qMap = buildQuestionTelemetryMap(raw);
  const answers = session?.answers || {};
  const timings = session?.questionTimings || {};

  let baseQuestions = [];
  if (Array.isArray(exam?.questions) && exam.questions.length > 0) {
    baseQuestions = exam.questions;
  } else {
    const ids = new Set([
      ...Object.keys(timings),
      ...Object.keys(answers),
      ...qMap.keys(),
    ]);
    baseQuestions = [...ids].map((qid, idx) => ({
      id: qid,
      topic: `Question ${idx + 1}`,
      difficulty: 'medium',
      stem: '',
      options: [],
      correctIndex: null,
    }));
  }

  const timeline = baseQuestions.map((q, idx) => {
    const qid = q.id;
    const tItem = qMap.get(qid) || {};
    const wordCount = Math.max(
      1,
      Math.round(nonNeg(tItem.wordCount, computeQuestionWordCount(q)))
    );
    const totalDwellMs = Math.round(
      nonNeg(tItem.totalDwellMs ?? tItem.dwellMs ?? timings[qid], 0)
    );
    const firstReadToAnswerMs = Math.round(
      nonNeg(
        tItem.firstReadToAnswerMs ?? tItem.timeToFirstAnswerMs ?? totalDwellMs,
        totalDwellMs
      )
    );
    const changeArray = Array.isArray(tItem.answerChanges) ? tItem.answerChanges : null;
    const answerChangesCount = Math.round(
      nonNeg(
        tItem.answerChangesCount ?? (changeArray ? changeArray.length : tItem.answerChanges ?? 0),
        0
      )
    );
    const gazeOffScreenMs = Math.round(nonNeg(tItem.gazeOffScreenMs, 0));
    const cursorOutMs = Math.round(nonNeg(tItem.cursorOutMs, 0));
    const windowBlurMs = Math.round(nonNeg(tItem.windowBlurMs, 0));

    const rawSel =
      answers[qid] !== undefined
        ? answers[qid]
        : tItem.selectedOption !== undefined
        ? tItem.selectedOption
        : tItem.currentAnswer;
    const selectedOption =
      rawSel !== undefined && rawSel !== null ? Number(rawSel) : null;
    const hasKey =
      q.correctIndex !== undefined &&
      q.correctIndex !== null &&
      Number.isFinite(Number(q.correctIndex));
    const correct =
      hasKey && selectedOption !== null
        ? Number(selectedOption) === Number(q.correctIndex)
        : typeof tItem.correct === 'boolean'
        ? tItem.correct
        : null;

    const effectiveReadMs = firstReadToAnswerMs > 0 ? firstReadToAnswerMs : totalDwellMs;
    let impliedWpm = 0;
    if (effectiveReadMs > 0 && selectedOption !== null) {
      impliedWpm = Math.round(wordCount / (Math.max(effectiveReadMs, 400) / 60_000));
    } else if (tItem.impliedWpm !== undefined && Number.isFinite(Number(tItem.impliedWpm))) {
      impliedWpm = Math.round(nonNeg(tItem.impliedWpm, 0));
    }

    let derivedPostLeaveDelay = null;
    let derivedArrayFlips = 0;
    if (changeArray) {
      for (const ch of changeArray) {
        if (ch?.suspiciousPostLeave) {
          if (ch.isAnswerFlip) derivedArrayFlips += 1;
          const delays = [
            ch.msSinceLastBlur,
            ch.msSinceLastCursorExit,
            ch.msSinceLastOffScreenGaze,
          ]
            .filter((v) => v !== null && v !== undefined && Number.isFinite(Number(v)))
            .map((v) => Number(v));
          if (delays.length > 0) {
            const best = Math.min(...delays);
            if (derivedPostLeaveDelay === null || best < derivedPostLeaveDelay) {
              derivedPostLeaveDelay = best;
            }
          }
        }
      }
    }

    const rawPostLeaveDelay =
      tItem.selectedAfterLeaveMs ??
      tItem.postBlurReturnMs ??
      tItem.timeSinceReturnMs ??
      derivedPostLeaveDelay ??
      null;
    const selectedAfterLeaveMs =
      rawPostLeaveDelay !== null && Number.isFinite(Number(rawPostLeaveDelay))
        ? Math.max(0, Math.round(Number(rawPostLeaveDelay)))
        : null;

    let postLeaveAnswerFlips = Math.round(
      nonNeg(
        tItem.postLeaveAnswerFlips ?? tItem.postBlurAnswerFlips ?? derivedArrayFlips,
        0
      )
    );
    if (
      postLeaveAnswerFlips === 0 &&
      (Boolean(tItem.postLeaveAnswerFlip) ||
        Boolean(tItem.flippedAfterReturn) ||
        (selectedAfterLeaveMs !== null &&
          selectedAfterLeaveMs <= POST_LEAVE_FLIP_WINDOW_MS &&
          selectedOption !== null))
    ) {
      postLeaveAnswerFlips = 1;
    }
    const postLeaveAnswerFlip = postLeaveAnswerFlips > 0;

    const difficulty = String(q.difficulty || tItem.difficulty || 'medium').toLowerCase();
    const isComplexItem = difficulty === 'hard' || difficulty === 'medium' || wordCount >= 35;
    const impossibleWpm = Boolean(
      impliedWpm > IMPOSSIBLE_WPM_THRESHOLD &&
        isComplexItem &&
        (correct === true || (correct === null && selectedOption !== null && effectiveReadMs < 4500))
    );

    const flags = [];
    if (impossibleWpm) flags.push('impossible_wpm');
    if (postLeaveAnswerFlip) flags.push('post_leave_answer_flip');
    if (windowBlurMs >= 10_000) flags.push('window_blur_during_item');
    if (cursorOutMs >= 10_000) flags.push('cursor_out_during_item');
    if (gazeOffScreenMs >= 15_000) flags.push('offscreen_gaze_during_item');

    return {
      questionId: qid,
      index: idx + 1,
      topic: q.topic || tItem.topic || `Item ${idx + 1}`,
      difficulty,
      wordCount,
      totalDwellMs,
      firstReadToAnswerMs,
      answerChangesCount,
      impliedWpm,
      gazeOffScreenMs,
      cursorOutMs,
      windowBlurMs,
      selectedOption,
      correct,
      impossibleWpm,
      postLeaveAnswerFlips,
      postLeaveAnswerFlip,
      selectedAfterLeaveMs,
      flags,
    };
  });

  const activeDwells = timeline
    .map((q) => q.totalDwellMs)
    .filter((d) => d > 0);
  const medianQuestionDwellMs = Math.round(median(activeDwells));
  const impossibleWpmItems = timeline.filter((q) => q.impossibleWpm);
  const postLeaveItems = timeline.filter((q) => q.postLeaveAnswerFlips > 0);
  const postLeaveAnswerFlipsTotal = timeline.reduce(
    (sum, q) => sum + q.postLeaveAnswerFlips,
    0
  );
  const totalAnswerChanges = timeline.reduce(
    (sum, q) => sum + q.answerChangesCount,
    0
  );

  return {
    timeline,
    summary: {
      totalQuestions: timeline.length,
      answeredQuestions: timeline.filter((q) => q.selectedOption !== null).length,
      medianQuestionDwellMs,
      impossibleWpmCount: impossibleWpmItems.length,
      impossibleWpmQuestions: impossibleWpmItems.map((q) => q.questionId),
      postLeaveAnswerFlipsTotal,
      postLeaveAnswerFlipQuestions: postLeaveItems.map((q) => q.questionId),
      totalAnswerChanges,
    },
  };
}

function analyzeEnvironmentAttestation(session, raw) {
  const envSrc =
    raw?.environmentAttestation ||
    raw?.environment ||
    raw?.attestation ||
    raw ||
    {};
  const diag = session?.deviceDiagnostics || {};

  const extensionConnected = Boolean(
    envSrc.extensionConnected ?? envSrc.extension?.connected ?? false
  );
  const extensionVersion =
    envSrc.extensionVersion ?? envSrc.extension?.version ?? (extensionConnected ? '4.0.0' : null);

  const desktopAgentConnected = Boolean(
    envSrc.desktopAgentConnected ??
      envSrc.desktopSentinelConnected ??
      envSrc.desktopAgent?.connected ??
      false
  );
  const desktopAgentVersion =
    envSrc.desktopAgentVersion ??
    envSrc.desktopAgent?.version ??
    (desktopAgentConnected ? '4.0.0' : null);

  const attestationVerified = Boolean(
    envSrc.attestationVerified ??
      envSrc.verified ??
      (extensionConnected || desktopAgentConnected)
  );

  const openTabCount = Math.max(
    1,
    Math.round(nonNeg(envSrc.openTabCount ?? envSrc.extension?.openTabCount, 1))
  );
  const openWindowCount = Math.max(
    1,
    Math.round(nonNeg(envSrc.openWindowCount ?? envSrc.extension?.openWindowCount, 1))
  );
  const displayCount = Math.max(
    1,
    Math.round(
      nonNeg(
        envSrc.displayCount ?? envSrc.desktopAgent?.displayCount,
        diag.multiMonitorDetected ? 2 : 1
      )
    )
  );

  const bannedExtensions = normalizeStringArray(
    envSrc.bannedExtensions ?? envSrc.extension?.bannedExtensions ?? []
  );
  const suspiciousProcesses = normalizeStringArray(
    envSrc.suspiciousProcesses ?? envSrc.desktopAgent?.suspiciousProcesses ?? []
  );

  const contentProtectionEnabled = Boolean(
    envSrc.contentProtectionEnabled ??
      envSrc.desktopAgent?.contentProtectionEnabled ??
      desktopAgentConnected
  );
  const clipboardLocked = Boolean(
    envSrc.clipboardLocked ??
      envSrc.desktopAgent?.clipboardLocked ??
      desktopAgentConnected
  );

  const vmDetected = Boolean(envSrc.vmDetected ?? diag.vmDetected ?? false);
  const virtualCameraDetected = Boolean(
    envSrc.virtualCameraDetected ?? diag.virtualCameraDetected ?? false
  );

  let attestationLevel = 'WEB_STANDARD';
  if (desktopAgentConnected) {
    attestationLevel = 'DESKTOP_SENTINEL';
  } else if (extensionConnected) {
    attestationLevel = 'BROWSER_EXTENSION';
  }

  return {
    extensionConnected,
    extensionVersion,
    desktopAgentConnected,
    desktopAgentVersion,
    attestationVerified,
    attestationLevel,
    openTabCount,
    openWindowCount,
    displayCount,
    contentProtectionEnabled,
    clipboardLocked,
    bannedExtensions,
    suspiciousProcesses,
    vmDetected,
    virtualCameraDetected,
    lastAttestedAt: envSrc.lastAttestedAt || envSrc.attestedAt || null,
  };
}

function extractCompactCohortMetrics(sess, exam) {
  const raw = extractRawTelemetry(sess);
  const baseDur = estimateBaselineDurationMs(sess);
  const eye = analyzeEyeFocus(raw, baseDur).summary;
  const win = analyzeWindowActivity(raw, baseDur).summary;
  const cur = analyzeCursorTelemetry(raw, baseDur).summary;
  const acc = resolveBehavioralAccommodations(sess, null);

  const timings = Object.values(sess?.questionTimings || {})
    .map((v) => nonNeg(v))
    .filter((v) => v > 0);
  const rawMedianDwell = timings.length > 0 ? median(timings) : 0;
  // Normalize peer median dwell by their extraTimeMultiplier so peer averages remain fair
  const normalizedMedianDwell =
    acc.extraTimeMultiplier > 1 ? rawMedianDwell / acc.extraTimeMultiplier : rawMedianDwell;

  return {
    sessionId: sess.id,
    medianQuestionDwellMs: Math.round(normalizedMedianDwell),
    rawMedianQuestionDwellMs: Math.round(rawMedianDwell),
    activeDutyCyclePct: win.activeDutyCyclePct,
    awayPct: win.awayPct,
    onScreenFocusPct: eye.onScreenFocusPct,
    offScreenPct: round1(Math.max(0, 100 - eye.onScreenFocusPct)),
    cursorExitCount: cur.cursorExitCount,
    hasTimings: timings.length > 0,
    hasTelemetry: Boolean(raw),
    examId: sess.examId || exam?.id || null,
  };
}

function analyzeCohortComparison({
  session,
  exam,
  acc,
  cohortSessions,
  candidateMedianDwellMs,
  eyeFocusSummary,
  windowActivitySummary,
  cursorTelemetrySummary,
}) {
  const targetExamId = session?.examId || exam?.id || null;
  const peers = (Array.isArray(cohortSessions) ? cohortSessions : []).filter((s) => {
    if (!s || s.id === session?.id) return false;
    if (targetExamId && s.examId && s.examId !== targetExamId) return false;
    // Include submitted or active sessions that have timing or behavioral data
    const hasData =
      Boolean(extractRawTelemetry(s)) ||
      Object.keys(s.questionTimings || {}).length > 0 ||
      s.status === 'submitted';
    return hasData;
  });

  const candidateMetrics = {
    medianQuestionDwellMs: candidateMedianDwellMs,
    activeDutyCyclePct: windowActivitySummary.activeDutyCyclePct,
    onScreenFocusPct: eyeFocusSummary.onScreenFocusPct,
    cursorExitCount: cursorTelemetrySummary.cursorExitCount,
  };

  if (peers.length === 0) {
    return {
      examId: targetExamId,
      cohortSize: 0,
      sufficientCohort: false,
      dwellZScore: null,
      blurZScore: null,
      offScreenZScore: null,
      cursorExitZScore: null,
      rawOffScreenZScore: null,
      rawDwellZScore: null,
      accommodationAdjusted: acc.presetId !== 'none',
      accommodationPreset: acc.presetId,
      candidateMetrics,
      peerAverages: null,
      notes: 'Insufficient peer sessions on this exam for cohort-relative Z-score inference.',
    };
  }

  const peerMetrics = peers.map((p) => extractCompactCohortMetrics(p, exam));

  const dwellStats = meanAndStd(
    peerMetrics.filter((p) => p.hasTimings).map((p) => p.medianQuestionDwellMs),
    COHORT_MIN_STD.dwellMs
  );
  const awayStats = meanAndStd(
    peerMetrics.map((p) => p.awayPct),
    COHORT_MIN_STD.awayPct
  );
  const offScreenStats = meanAndStd(
    peerMetrics.map((p) => p.offScreenPct),
    COHORT_MIN_STD.offScreenPct
  );
  const cursorExitStats = meanAndStd(
    peerMetrics.map((p) => p.cursorExitCount),
    COHORT_MIN_STD.cursorExits
  );

  // Dwell Z-score (respects extraTimeMultiplier accommodation so extended time never inflates risk)
  const rawDwellZScore =
    candidateMedianDwellMs > 0 && dwellStats.mean > 0
      ? round2(clamp((candidateMedianDwellMs - dwellStats.mean) / dwellStats.std, -6, 6))
      : 0;
  const adjustedCandidateDwell =
    acc.extraTimeMultiplier > 1
      ? candidateMedianDwellMs / acc.extraTimeMultiplier
      : candidateMedianDwellMs;
  const dwellZScore =
    adjustedCandidateDwell > 0 && dwellStats.mean > 0
      ? round2(clamp((adjustedCandidateDwell - dwellStats.mean) / dwellStats.std, -6, 6))
      : 0;

  // Blur / Away duty cycle Z-score (positive = more blur/away than cohort)
  const blurZScore = round2(
    clamp((windowActivitySummary.awayPct - awayStats.mean) / awayStats.std, -6, 6)
  );

  // Off-screen gaze Z-score (positive = more off-screen than cohort; respects gaze accommodation)
  const candidateOffScreenPct = round1(Math.max(0, 100 - eyeFocusSummary.onScreenFocusPct));
  const rawOffScreenZScore = round2(
    clamp((candidateOffScreenPct - offScreenStats.mean) / offScreenStats.std, -6, 6)
  );
  let offScreenZScore = rawOffScreenZScore;
  let accommodationAdjusted = false;
  if (acc.extraTimeMultiplier > 1) {
    accommodationAdjusted = true;
  }
  if (acc.gazeToleranceMultiplier > 1 && rawOffScreenZScore > 0) {
    accommodationAdjusted = true;
    // Scale positive off-screen deviation inversely by accommodation gaze tolerance
    // and treat natural upward/downward accommodated glances conservatively
    const allowedByDirection =
      (acc.neurodivergentGaze && eyeFocusSummary.dominantOffScreenDirection === 'top') ||
      (acc.allowExternalCalculator && eyeFocusSummary.dominantOffScreenDirection === 'bottom');
    const divisor = allowedByDirection
      ? acc.gazeToleranceMultiplier * 1.5
      : acc.gazeToleranceMultiplier;
    offScreenZScore = round2(clamp(rawOffScreenZScore / divisor, -6, 6));
  }

  // Cursor exit Z-score
  const cursorExitZScore = round2(
    clamp(
      (cursorTelemetrySummary.cursorExitCount - cursorExitStats.mean) / cursorExitStats.std,
      -6,
      6
    )
  );

  const peerAverages = {
    medianQuestionDwellMs: Math.round(dwellStats.mean),
    activeDutyCyclePct: round1(100 - awayStats.mean),
    onScreenFocusPct: round1(100 - offScreenStats.mean),
    cursorExitCount: round1(cursorExitStats.mean),
  };

  const noteParts = [`Compared against ${peers.length} peer session(s) on ${targetExamId || 'this exam'}.`];
  if (accommodationAdjusted) {
    noteParts.push(
      `Accommodation profile "${acc.label}" applied (${acc.extraTimeMultiplier}x time, ${acc.gazeToleranceMultiplier}x gaze tolerance) to prevent false-positive Z-score inflation.`
    );
  }

  return {
    examId: targetExamId,
    cohortSize: peers.length,
    sufficientCohort: peers.length >= 2,
    dwellZScore,
    blurZScore,
    offScreenZScore,
    cursorExitZScore,
    rawOffScreenZScore,
    rawDwellZScore,
    accommodationAdjusted,
    accommodationPreset: acc.presetId,
    candidateMetrics,
    peerAverages,
    notes: noteParts.join(' '),
  };
}

function scoreToRiskTier(score) {
  if (score >= 75) return 'CRITICAL';
  if (score >= 50) return 'HIGH';
  if (score >= 25) return 'ELEVATED';
  return 'LOW';
}

/**
 * Deterministic Behavioral Analytics & Cohort Z-Score Inference Engine (v4.0).
 * 100% explainable, zero black-box randomness, accommodation-fair.
 */
export function analyzeBehavioralTelemetry({
  session,
  exam = null,
  user = null,
  cohortSessions = [],
} = {}) {
  const acc = resolveBehavioralAccommodations(session, user);
  const raw = extractRawTelemetry(session);
  const baselineDurationMs = estimateBaselineDurationMs(session);

  const eyeResult = analyzeEyeFocus(raw, baselineDurationMs);
  const winResult = analyzeWindowActivity(raw, baselineDurationMs);
  const curResult = analyzeCursorTelemetry(raw, baselineDurationMs);
  const qResult = analyzeQuestionTimeline(session, exam, raw);
  const environmentAttestation = analyzeEnvironmentAttestation(session, raw);

  const eyeFocusSummary = eyeResult.summary;
  const windowActivitySummary = winResult.summary;
  const cursorTelemetrySummary = {
    ...curResult.summary,
    suspiciousPostLeaveSelections: Math.max(
      curResult.summary.suspiciousPostLeaveSelections,
      qResult.summary.postLeaveAnswerFlipsTotal
    ),
  };

  const cohortComparison = analyzeCohortComparison({
    session,
    exam,
    acc,
    cohortSessions,
    candidateMedianDwellMs: qResult.summary.medianQuestionDwellMs,
    eyeFocusSummary,
    windowActivitySummary,
    cursorTelemetrySummary,
  });

  const deterministicFindings = [];
  let riskPoints = 0;

  const hasMeaningfulWindowDuration =
    windowActivitySummary.totalTrackedMs >= 15_000 ||
    windowActivitySummary.mainWindowBlurredMs > 0 ||
    windowActivitySummary.tabHiddenMs > 0;

  // 1. Window Active Duty Cycle evaluation
  if (hasMeaningfulWindowDuration && windowActivitySummary.activeDutyCyclePct < 82) {
    const severity = windowActivitySummary.activeDutyCyclePct < 75 ? 'critical' : 'high';
    const pts = windowActivitySummary.activeDutyCyclePct < 75 ? 26 : 22;
    riskPoints += pts;
    deterministicFindings.push({
      code: 'LOW_WINDOW_DUTY_CYCLE',
      severity,
      title: 'Sub-Threshold Exam Window Active Duty Cycle',
      detail: `Main exam window remained active only ${windowActivitySummary.activeDutyCyclePct}% of tracked exam time (${windowActivitySummary.blurCount} focus losses, longest away interval ${(windowActivitySummary.longestBlurMs / 1000).toFixed(1)}s, tab hidden ${(windowActivitySummary.tabHiddenMs / 1000).toFixed(1)}s).`,
      metric: `${windowActivitySummary.activeDutyCyclePct}% active`,
      evidence: {
        activeDutyCyclePct: windowActivitySummary.activeDutyCyclePct,
        mainWindowBlurredMs: windowActivitySummary.mainWindowBlurredMs,
        tabHiddenMs: windowActivitySummary.tabHiddenMs,
        blurCount: windowActivitySummary.blurCount,
        longestBlurMs: windowActivitySummary.longestBlurMs,
      },
    });
  } else if (
    hasMeaningfulWindowDuration &&
    windowActivitySummary.activeDutyCyclePct < 92 &&
    windowActivitySummary.blurCount >= 3
  ) {
    riskPoints += 10;
    deterministicFindings.push({
      code: 'ELEVATED_WINDOW_BLUR_RATE',
      severity: 'medium',
      title: 'Repeated Exam Window Focus Losses',
      detail: `Exam window active duty cycle dropped to ${windowActivitySummary.activeDutyCyclePct}% across ${windowActivitySummary.blurCount} blur/tab-switch events.`,
      metric: `${windowActivitySummary.activeDutyCyclePct}% active`,
      evidence: {
        activeDutyCyclePct: windowActivitySummary.activeDutyCyclePct,
        blurCount: windowActivitySummary.blurCount,
        longestBlurMs: windowActivitySummary.longestBlurMs,
      },
    });
  }

  // 2. Post-Leave / Post-Blur Answer Flips (answer selected or changed within 6s of return)
  const postLeaveCount = cursorTelemetrySummary.suspiciousPostLeaveSelections;
  if (postLeaveCount >= 2) {
    riskPoints += 24;
    deterministicFindings.push({
      code: 'POST_LEAVE_ANSWER_FLIPS',
      severity: 'critical',
      title: 'Repeated Post-Blur / Post-Cursor-Exit Answer Flips',
      detail: `${postLeaveCount} item(s) had answers selected or flipped within 6.0 seconds of returning from a window blur or off-screen cursor exit (${qResult.summary.postLeaveAnswerFlipQuestions.join(', ') || 'multiple items'}).`,
      metric: `${postLeaveCount} flips`,
      evidence: {
        suspiciousPostLeaveSelections: postLeaveCount,
        questionIds: qResult.summary.postLeaveAnswerFlipQuestions,
      },
    });
  } else if (postLeaveCount === 1) {
    riskPoints += 12;
    deterministicFindings.push({
      code: 'POST_LEAVE_ANSWER_FLIP_SINGLE',
      severity: 'medium',
      title: 'Post-Leave Rapid Answer Selection',
      detail: `1 exam item (${qResult.summary.postLeaveAnswerFlipQuestions[0] || 'question'}) was answered or flipped within 6.0 seconds of returning to the exam window.`,
      metric: '1 flip',
      evidence: {
        suspiciousPostLeaveSelections: 1,
        questionIds: qResult.summary.postLeaveAnswerFlipQuestions,
      },
    });
  }

  // 3. Cursor Leave-Screen & Second-Monitor Edge Bias
  if (
    cursorTelemetrySummary.cursorExitCount >= 5 &&
    cursorTelemetrySummary.edgeBiasRatio >= 0.72
  ) {
    const severity = cursorTelemetrySummary.cursorExitCount >= 8 ? 'high' : 'medium';
    riskPoints += severity === 'high' ? 18 : 12;
    deterministicFindings.push({
      code: 'SECOND_MONITOR_CURSOR_EDGE_BIAS',
      severity,
      title: `Directional Cursor Edge-Exit Bias (${cursorTelemetrySummary.dominantExitEdge.toUpperCase()} Edge)`,
      detail: `${cursorTelemetrySummary.exitsByEdge[cursorTelemetrySummary.dominantExitEdge]} of ${cursorTelemetrySummary.cursorExitCount} viewport cursor exits (${Math.round(cursorTelemetrySummary.edgeBiasRatio * 100)}%) crossed the ${cursorTelemetrySummary.dominantExitEdge} screen boundary, strongly consistent with a second monitor or side-by-side reference window.`,
      metric: `${cursorTelemetrySummary.cursorExitCount} exits (${Math.round(cursorTelemetrySummary.edgeBiasRatio * 100)}% ${cursorTelemetrySummary.dominantExitEdge})`,
      evidence: {
        cursorExitCount: cursorTelemetrySummary.cursorExitCount,
        exitsByEdge: cursorTelemetrySummary.exitsByEdge,
        dominantExitEdge: cursorTelemetrySummary.dominantExitEdge,
        edgeBiasRatio: cursorTelemetrySummary.edgeBiasRatio,
        cursorOutsidePct: cursorTelemetrySummary.cursorOutsidePct,
      },
    });
  }

  // 4. Cursor Teleportation Jumps (Remote Desktop / Synthetic Macro indicator)
  if (cursorTelemetrySummary.teleportJumpCount >= 2) {
    riskPoints += 20;
    deterministicFindings.push({
      code: 'CURSOR_TELEPORT_JUMPS',
      severity: 'high',
      title: 'Non-Continuous Cursor Teleportation Jumps Detected',
      detail: `${cursorTelemetrySummary.teleportJumpCount} instantaneous pointer coordinate jumps detected across the exam canvas — a signature of remote-desktop control (TeamViewer/AnyDesk) or automated macro injection.`,
      metric: `${cursorTelemetrySummary.teleportJumpCount} jumps`,
      evidence: {
        teleportJumpCount: cursorTelemetrySummary.teleportJumpCount,
      },
    });
  }

  // 5. Impossible Reading Speed (> 850 WPM on correct complex items)
  if (qResult.summary.impossibleWpmCount > 0) {
    const maxWpmItem = qResult.timeline
      .filter((q) => q.impossibleWpm)
      .sort((a, b) => b.impliedWpm - a.impliedWpm)[0];
    const severity = qResult.summary.impossibleWpmCount >= 2 || (maxWpmItem?.impliedWpm || 0) >= 1100 ? 'high' : 'medium';
    riskPoints += severity === 'high' ? 18 : 12;
    deterministicFindings.push({
      code: 'IMPOSSIBLE_READING_SPEED_BURST',
      severity,
      title: 'Impossible Reading-Speed Burst on Correct Complex Item(s)',
      detail: `${qResult.summary.impossibleWpmCount} complex item(s) answered correctly above the 850 WPM human comprehension ceiling — peaking at ${maxWpmItem.impliedWpm.toLocaleString()} WPM on ${maxWpmItem.questionId} (${maxWpmItem.topic}, ${maxWpmItem.firstReadToAnswerMs}ms).`,
      metric: `${maxWpmItem.impliedWpm} WPM peak`,
      evidence: {
        impossibleWpmCount: qResult.summary.impossibleWpmCount,
        items: qResult.timeline
          .filter((q) => q.impossibleWpm)
          .map((q) => ({
            questionId: q.questionId,
            topic: q.topic,
            impliedWpm: q.impliedWpm,
            firstReadToAnswerMs: q.firstReadToAnswerMs,
            correct: q.correct,
          })),
      },
    });
  }

  // 6. Screen Eye-Focus & Spatial Off-Screen Gaze Hotspot (strictly accommodation-aware!)
  const hasRealGaze = !eyeResult.synthesized && eyeFocusSummary.totalTrackedMs >= 15_000;
  if (hasRealGaze) {
    const isAccommodatedUpward =
      acc.neurodivergentGaze &&
      eyeFocusSummary.dominantOffScreenDirection === 'top' &&
      eyeFocusSummary.onScreenFocusPct >= 70;
    const isAccommodatedCalculatorDown =
      acc.allowExternalCalculator &&
      eyeFocusSummary.dominantOffScreenDirection === 'bottom' &&
      eyeFocusSummary.onScreenFocusPct >= 80;
    const isAccommodatedScreenReader =
      acc.screenReader && eyeFocusSummary.onScreenFocusPct >= 65;

    const focusThreshold = acc.gazeToleranceMultiplier >= 2.0 ? 68 : acc.gazeToleranceMultiplier > 1.2 ? 78 : 84;

    if (
      eyeFocusSummary.onScreenFocusPct < focusThreshold &&
      !isAccommodatedUpward &&
      !isAccommodatedCalculatorDown &&
      !isAccommodatedScreenReader
    ) {
      const severity = eyeFocusSummary.onScreenFocusPct < 72 ? 'high' : 'medium';
      riskPoints += severity === 'high' ? 14 : 9;
      deterministicFindings.push({
        code: 'DIRECTIONAL_OFFSCREEN_GAZE_HOTSPOT',
        severity,
        title: `Sustained Off-Screen Gaze & ${eyeFocusSummary.hotspotCell.region} Spatial Hotspot`,
        detail: `On-screen gaze focus dropped to ${eyeFocusSummary.onScreenFocusPct}% with ${eyeFocusSummary.dominantOffScreenPct}% of off-screen time directed ${eyeFocusSummary.dominantOffScreenDirection} (24-cell peak at ${eyeFocusSummary.hotspotCell.region}, entropy ${eyeFocusSummary.gazeEntropyBits} bits).`,
        metric: `${eyeFocusSummary.onScreenFocusPct}% on-screen`,
        evidence: {
          onScreenFocusPct: eyeFocusSummary.onScreenFocusPct,
          dominantOffScreenDirection: eyeFocusSummary.dominantOffScreenDirection,
          dominantOffScreenPct: eyeFocusSummary.dominantOffScreenPct,
          hotspotCell: eyeFocusSummary.hotspotCell,
          lowerRightCornerPct: eyeFocusSummary.lowerRightCornerPct,
          gazeEntropyBits: eyeFocusSummary.gazeEntropyBits,
        },
      });
    } else if (
      eyeFocusSummary.lowerRightCornerPct >= 28 &&
      eyeFocusSummary.gazeEntropyBits < 3.4 &&
      !isAccommodatedCalculatorDown
    ) {
      // Corner fixation consistent with off-DOM invisible AI overlay
      riskPoints += 12;
      deterministicFindings.push({
        code: 'CORNER_OVERLAY_GAZE_CONCENTRATION',
        severity: 'high',
        title: 'Concentrated Lower-Right Corner Gaze Fixation',
        detail: `${eyeFocusSummary.lowerRightCornerPct}% of on-screen gaze concentrated in the lower-right screen cells (entropy ${eyeFocusSummary.gazeEntropyBits} bits), consistent with an off-DOM overlay or hidden chat pane.`,
        metric: `${eyeFocusSummary.lowerRightCornerPct}% corner dwell`,
        evidence: {
          lowerRightCornerPct: eyeFocusSummary.lowerRightCornerPct,
          gazeEntropyBits: eyeFocusSummary.gazeEntropyBits,
          hotspotCell: eyeFocusSummary.hotspotCell,
        },
      });
    }
  }

  // 7. Extension & Desktop Sentinel OS Attestation escalations
  if (environmentAttestation.bannedExtensions.length > 0) {
    riskPoints += 35;
    deterministicFindings.push({
      code: 'BANNED_BROWSER_EXTENSION',
      severity: 'critical',
      title: 'Prohibited AI / Cheating Browser Extension Detected',
      detail: `VeritasProctor Browser Guard detected ${environmentAttestation.bannedExtensions.length} prohibited extension(s) active during the assessment: ${environmentAttestation.bannedExtensions.join(', ')}.`,
      metric: `${environmentAttestation.bannedExtensions.length} banned extension(s)`,
      evidence: {
        bannedExtensions: environmentAttestation.bannedExtensions,
        extensionVersion: environmentAttestation.extensionVersion,
      },
    });
  }

  if (environmentAttestation.suspiciousProcesses.length > 0) {
    riskPoints += 40;
    deterministicFindings.push({
      code: 'SUSPICIOUS_OS_PROCESS',
      severity: 'critical',
      title: 'Prohibited OS Overlay / Remote-Access Process Detected',
      detail: `VeritasProctor Desktop Sentinel identified ${environmentAttestation.suspiciousProcesses.length} prohibited OS process(es) running during the exam: ${environmentAttestation.suspiciousProcesses.join(', ')}.`,
      metric: `${environmentAttestation.suspiciousProcesses.length} prohibited process(es)`,
      evidence: {
        suspiciousProcesses: environmentAttestation.suspiciousProcesses,
        desktopAgentVersion: environmentAttestation.desktopAgentVersion,
      },
    });
  }

  if (
    environmentAttestation.openWindowCount > 1 ||
    environmentAttestation.openTabCount > 2 ||
    environmentAttestation.displayCount > 1
  ) {
    const severity =
      environmentAttestation.displayCount > 1 || environmentAttestation.openWindowCount > 1
        ? 'high'
        : 'medium';
    riskPoints += severity === 'high' ? 12 : 8;
    deterministicFindings.push({
      code: 'MULTI_WINDOW_OR_DISPLAY_ENVIRONMENT',
      severity,
      title: 'Split-Screen, Multi-Window, or External Display Environment',
      detail: `Environment telemetry reported ${environmentAttestation.openWindowCount} browser window(s), ${environmentAttestation.openTabCount} open tab(s), and ${environmentAttestation.displayCount} active display(s).`,
      metric: `${environmentAttestation.openWindowCount} win / ${environmentAttestation.openTabCount} tabs / ${environmentAttestation.displayCount} disp`,
      evidence: {
        openWindowCount: environmentAttestation.openWindowCount,
        openTabCount: environmentAttestation.openTabCount,
        displayCount: environmentAttestation.displayCount,
      },
    });
  }

  // 8. Cohort-Relative Statistical Outlier escalation (accommodation-adjusted Z-scores)
  if (cohortComparison.cohortSize >= 1) {
    const extremeBlur =
      cohortComparison.blurZScore !== null && cohortComparison.blurZScore >= 2.2;
    const extremeOffScreen =
      cohortComparison.offScreenZScore !== null && cohortComparison.offScreenZScore >= 2.4;
    const extremeCursor =
      cohortComparison.cursorExitZScore !== null && cohortComparison.cursorExitZScore >= 2.4;

    if (extremeBlur || extremeOffScreen || extremeCursor) {
      const triggeredAxes = [];
      if (extremeBlur) triggeredAxes.push(`blur Z=${cohortComparison.blurZScore}`);
      if (extremeOffScreen) triggeredAxes.push(`off-screen gaze Z=${cohortComparison.offScreenZScore}`);
      if (extremeCursor) triggeredAxes.push(`cursor exit Z=${cohortComparison.cursorExitZScore}`);

      const severity = triggeredAxes.length >= 2 ? 'high' : 'medium';
      riskPoints += triggeredAxes.length >= 2 ? 10 : 6;
      deterministicFindings.push({
        code: 'COHORT_BEHAVIORAL_OUTLIER',
        severity,
        title: 'Statistically Significant Cohort Behavioral Divergence',
        detail: `Candidate diverged >2.2 standard deviations from ${cohortComparison.cohortSize} peer session(s) on the same exam (${triggeredAxes.join(', ')}).`,
        metric: triggeredAxes[0],
        evidence: {
          cohortSize: cohortComparison.cohortSize,
          dwellZScore: cohortComparison.dwellZScore,
          blurZScore: cohortComparison.blurZScore,
          offScreenZScore: cohortComparison.offScreenZScore,
          cursorExitZScore: cohortComparison.cursorExitZScore,
          accommodationAdjusted: cohortComparison.accommodationAdjusted,
        },
      });
    }
  }

  const behavioralRiskScore = Math.round(clamp(riskPoints, 0, 100));
  const riskTier = scoreToRiskTier(behavioralRiskScore);

  const hasRealEnvironment =
    environmentAttestation.extensionConnected ||
    environmentAttestation.desktopAgentConnected ||
    environmentAttestation.bannedExtensions.length > 0 ||
    environmentAttestation.suspiciousProcesses.length > 0;

  return {
    behavioralRiskScore,
    riskTier,
    synthesized:
      eyeResult.synthesized &&
      winResult.synthesized &&
      curResult.synthesized &&
      !hasRealEnvironment,
    eyeFocusSummary,
    windowActivitySummary,
    cursorTelemetrySummary,
    questionTimeline: qResult.timeline,
    questionSummary: qResult.summary,
    cohortComparison,
    environmentAttestation,
    deterministicFindings,
    accommodationContext: acc,
    analyzedAt: new Date().toISOString(),
  };
}
