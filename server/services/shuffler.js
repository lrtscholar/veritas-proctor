import crypto from 'node:crypto';

/**
 * Deterministic Per-Session Question & Option Shuffler (v3.0)
 *
 * Uses a cryptographic deterministic PRNG seeded from SHA-256(seed + ':' + sessionId)
 * to randomize both question presentation order and MCQ option display order per session,
 * defeating shoulder-surfing and side-by-side answer-key collusion ("A, B, C, D" sharing)
 * while maintaining 100% canonical grading and ExamSoft psychometric compatibility.
 *
 * SECURITY INVARIANT: Never expose `correctIndex` or `explanation` on returned student questions.
 */

/**
 * Derives a deterministic Mulberry32 PRNG seeded from SHA-256(seedMaterial).
 * Produces uniform floats in [0, 1).
 */
function createDeterministicPrng(seedMaterial) {
  const digest = crypto.createHash('sha256').update(String(seedMaterial), 'utf8').digest();
  let state = (digest.readUInt32BE(0) ^ digest.readUInt32BE(4) ^ digest.readUInt32BE(8)) >>> 0;
  if (state === 0) state = 0x6d2b79f5;

  return function nextFloat() {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Deterministic unbiased Fisher-Yates shuffle.
 */
function fisherYatesShuffle(items, rng) {
  const copy = [...items];
  for (let i = copy.length - 1; i > 0; i -= 1) {
    const j = Math.floor(rng() * (i + 1));
    [copy[i], copy[j]] = [copy[j], copy[i]];
  }
  return copy;
}

/**
 * Computes deterministic shuffled option metadata for a single exam question.
 * Returns { options, optionCanonicalMap, displayOptions, shuffledOptions }.
 */
export function shuffleOptionsForQuestion(examQuestion, shuffleSeed, sessionId) {
  const rawOptions = Array.isArray(examQuestion?.options) ? examQuestion.options : [];
  const effectiveSeed = String(shuffleSeed || 'veritas-default-seed');
  const sid = String(sessionId || '');
  const qId = String(examQuestion?.id || 'q');

  const indexed = rawOptions.map((text, canonicalIndex) => ({
    canonicalIndex,
    text,
  }));

  const rng = createDeterministicPrng(`${effectiveSeed}:${sid}:options:${qId}`);
  const permuted = fisherYatesShuffle(indexed, rng);

  const displayOptions = permuted.map((item, displayIndex) => ({
    displayIndex,
    canonicalIndex: item.canonicalIndex,
    text: item.text,
  }));

  const optionCanonicalMap = displayOptions.map((o) => o.canonicalIndex);
  const options = displayOptions.map((o) => o.text);

  return {
    options,
    optionCanonicalMap,
    displayOptions,
    shuffledOptions: displayOptions,
  };
}

/**
 * Deterministically shuffles both question order and each question's option order
 * for a given (shuffleSeed, sessionId).
 *
 * Strictly strips `correctIndex` and `explanation` from every returned student question
 * and attaches `options` (display order strings), `optionCanonicalMap` (display -> canonical),
 * and `displayOptions` / `shuffledOptions` ([{ displayIndex, canonicalIndex, text }]).
 */
export function shuffleQuestionsForSession(questions, shuffleSeed, sessionId) {
  const list = Array.isArray(questions) ? questions : [];
  const effectiveSeed = String(shuffleSeed || 'veritas-default-seed');
  const sid = String(sessionId || '');

  // Deterministic question order seeded strictly from SHA256(seed + ':' + sessionId)
  const questionRng = createDeterministicPrng(`${effectiveSeed}:${sid}`);
  const permutedQuestions = fisherYatesShuffle(list, questionRng);

  const shuffledQuestions = permutedQuestions.map((q, displayPos) => {
    const { correctIndex, explanation, ...safeQuestion } = q;
    if (safeQuestion.spreadsheetSpec && typeof safeQuestion.spreadsheetSpec === 'object') {
      const { expectedTargets, ...safeSpec } = safeQuestion.spreadsheetSpec;
      safeQuestion.spreadsheetSpec = safeSpec;
    }
    const optShuffle = shuffleOptionsForQuestion(q, effectiveSeed, sid);
    return {
      ...safeQuestion,
      displayPosition: displayPos + 1,
      options: optShuffle.options,
      optionCanonicalMap: optShuffle.optionCanonicalMap,
      displayOptions: optShuffle.displayOptions,
      shuffledOptions: optShuffle.shuffledOptions,
    };
  });

  const questionOrder = shuffledQuestions.map((q) => q.id);
  const byQuestionId = Object.fromEntries(shuffledQuestions.map((q) => [q.id, q]));

  return {
    shuffleSeed: effectiveSeed,
    sessionId: sid,
    questionOrder,
    questions: shuffledQuestions,
    byQuestionId,
  };
}

/**
 * Resolves a submitted answer payload to its canonical option index for grading & psychometrics.
 *
 * Supports:
 * 1. Direct canonical `selectedOption` / `selected_option` (100% backward compatible).
 * 2. Shuffled `displayOption` / `display_option` / `displayIndex` translated deterministically
 *    back to canonical index via `(shuffleSeed, sessionId, examQuestion.id)`.
 */
export function resolveCanonicalOption(examQuestion, shuffleSeed, sessionId, payload) {
  if (!payload || typeof payload !== 'object') return null;

  const rawSelected = payload.selectedOption ?? payload.selected_option;
  if (rawSelected !== undefined && rawSelected !== null && rawSelected !== '') {
    const num = Number(rawSelected);
    if (Number.isFinite(num)) return num;
  }

  const rawDisplay =
    payload.displayOption ?? payload.display_option ?? payload.displayIndex ?? payload.display_index;
  if (rawDisplay !== undefined && rawDisplay !== null && rawDisplay !== '') {
    const dispIdx = Number(rawDisplay);
    if (Number.isInteger(dispIdx) && dispIdx >= 0 && examQuestion) {
      const { optionCanonicalMap } = shuffleOptionsForQuestion(
        examQuestion,
        shuffleSeed,
        sessionId
      );
      if (dispIdx < optionCanonicalMap.length) {
        return optionCanonicalMap[dispIdx];
      }
    }
  }

  return null;
}
