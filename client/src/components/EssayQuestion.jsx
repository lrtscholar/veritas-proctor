import React, { useState, useEffect, useRef, useCallback, useMemo } from 'react';
import {
  FileEdit,
  ChevronDown,
  ChevronUp,
  ShieldAlert,
  ShieldCheck,
  Award,
  CheckCircle2,
} from 'lucide-react';

function countWords(text) {
  const trimmed = String(text || '').trim();
  if (!trimmed) return 0;
  return trimmed.split(/\s+/).filter(Boolean).length;
}

function computeStdDevMs(samples) {
  if (!Array.isArray(samples) || samples.length < 2) return 0;
  const n = samples.length;
  let sum = 0;
  for (let i = 0; i < n; i += 1) sum += samples[i];
  const mean = sum / n;
  let sqSum = 0;
  for (let i = 0; i < n; i += 1) {
    const diff = samples[i] - mean;
    sqSum += diff * diff;
  }
  return Math.round(Math.sqrt(sqSum / n));
}

function computeAuthorshipScore({
  typedChars,
  pastedBlockedCount,
  largeInsertionCount,
  revisionRatio,
  typingWpm,
  cadenceVarianceMs,
  ikiSampleCount,
}) {
  let score = 100;

  // Deterministic deductions for blocked paste attempts & bulk text insertions
  score -= Math.min(36, pastedBlockedCount * 12);
  score -= Math.min(55, largeInsertionCount * 22);

  // Robotic constant-interval cadence anomaly (synthetic macro / script)
  if (typedChars >= 120 && ikiSampleCount >= 25 && cadenceVarianceMs > 0 && cadenceVarianceMs < 12) {
    score -= 20;
  }

  // Superhuman sustained burst speed (>165 WPM over meaningful text)
  if (typedChars >= 80 && typingWpm > 165) {
    score -= 18;
  }

  // Near-zero editing/revision across a substantial executive memo (possible mechanical transcription)
  if (typedChars >= 200 && revisionRatio < 0.005) {
    score -= 10;
  }

  return Math.max(0, Math.min(100, Math.round(score)));
}

function extractInitialText(value) {
  if (typeof value === 'string') return value;
  if (value && typeof value === 'object') {
    return String(value.essayText ?? value.text ?? '');
  }
  return '';
}

function extractInitialForensics(value) {
  const f = value && typeof value === 'object' ? (value.essayForensics || value.forensics || null) : null;
  return {
    typedChars: Number(f?.typedChars ?? 0),
    pastedBlockedCount: Number(f?.pastedBlockedCount ?? 0),
    largeInsertionCount: Number(f?.largeInsertionCount ?? 0),
    backspaceCount: Number(f?.backspaceCount ?? 0),
    revisionRatio: Number(f?.revisionRatio ?? 0),
    typingWpm: Number(f?.typingWpm ?? 0),
    cadenceVarianceMs: Number(f?.cadenceVarianceMs ?? 0),
    authorshipIntegrityScore: Number(f?.authorshipIntegrityScore ?? 100),
  };
}

export default function EssayQuestion({
  question,
  value,
  onChange,
  disabled = false,
}) {
  const minWords = Number(question?.minWords ?? 60);
  const maxWords = Number(question?.maxWords ?? 350);
  const rubricCriteria = Array.isArray(question?.rubricCriteria) ? question.rubricCriteria : [];
  const totalRubricPoints = useMemo(() => {
    if (question?.maxPoints != null && Number.isFinite(Number(question.maxPoints))) {
      return Number(question.maxPoints);
    }
    return rubricCriteria.reduce((acc, c) => acc + Number(c.maxPoints || 0), 0);
  }, [question?.maxPoints, rubricCriteria]);

  const [essayText, setEssayText] = useState(() => extractInitialText(value));
  const [forensics, setForensics] = useState(() => extractInitialForensics(value));
  const [rubricOpen, setRubricOpen] = useState(false);
  const [pasteNotice, setPasteNotice] = useState('');

  // Mutable high-frequency keystroke tracker (avoids re-render overhead on every keystroke)
  const trackerRef = useRef({
    lastKeyTs: null,
    ikiSamples: [],
    activeTypingMs: 0,
    prevTextLen: extractInitialText(value).length,
    typedChars: extractInitialForensics(value).typedChars,
    pastedBlockedCount: extractInitialForensics(value).pastedBlockedCount,
    largeInsertionCount: extractInitialForensics(value).largeInsertionCount,
    backspaceCount: extractInitialForensics(value).backspaceCount,
    baseWpm: extractInitialForensics(value).typingWpm,
    baseCadenceMs: extractInitialForensics(value).cadenceVarianceMs,
  });

  const latestTextRef = useRef(essayText);
  latestTextRef.current = essayText;
  const latestForensicsRef = useRef(forensics);
  latestForensicsRef.current = forensics;
  const debounceTimerRef = useRef(null);
  const dirtyRef = useRef(false);
  const onChangeRef = useRef(onChange);
  onChangeRef.current = onChange;
  const lastQuestionIdRef = useRef(question?.id);

  const buildForensicsSnapshot = useCallback(() => {
    const tr = trackerRef.current;
    const revisionRatio = Number((tr.backspaceCount / Math.max(1, tr.typedChars)).toFixed(3));
    const computedWpm =
      tr.activeTypingMs >= 1800 && tr.typedChars > 0
        ? Math.min(260, Math.round((tr.typedChars / 5) / (tr.activeTypingMs / 60000)))
        : tr.baseWpm || 0;
    const cadenceVarianceMs =
      tr.ikiSamples.length >= 2 ? computeStdDevMs(tr.ikiSamples) : tr.baseCadenceMs || 0;
    const authorshipIntegrityScore = computeAuthorshipScore({
      typedChars: tr.typedChars,
      pastedBlockedCount: tr.pastedBlockedCount,
      largeInsertionCount: tr.largeInsertionCount,
      revisionRatio,
      typingWpm: computedWpm,
      cadenceVarianceMs,
      ikiSampleCount: tr.ikiSamples.length,
    });

    return {
      typedChars: tr.typedChars,
      pastedBlockedCount: tr.pastedBlockedCount,
      largeInsertionCount: tr.largeInsertionCount,
      backspaceCount: tr.backspaceCount,
      revisionRatio,
      typingWpm: computedWpm,
      cadenceVarianceMs,
      authorshipIntegrityScore,
    };
  }, []);

  const flushEmitNow = useCallback((overrideText = null, overrideForensics = null) => {
    if (debounceTimerRef.current) {
      clearTimeout(debounceTimerRef.current);
      debounceTimerRef.current = null;
    }
    dirtyRef.current = false;
    const textToSend = overrideText !== null ? overrideText : latestTextRef.current;
    const forensicsToSend = overrideForensics !== null ? overrideForensics : latestForensicsRef.current;
    if (typeof onChangeRef.current === 'function') {
      onChangeRef.current({
        essayText: textToSend,
        essayForensics: forensicsToSend,
      });
    }
  }, []);

  const scheduleDebouncedEmit = useCallback(
    (nextText, nextForensics) => {
      dirtyRef.current = true;
      if (debounceTimerRef.current) {
        clearTimeout(debounceTimerRef.current);
      }
      debounceTimerRef.current = setTimeout(() => {
        debounceTimerRef.current = null;
        dirtyRef.current = false;
        if (typeof onChangeRef.current === 'function') {
          onChangeRef.current({
            essayText: nextText,
            essayForensics: nextForensics,
          });
        }
      }, 450);
    },
    []
  );

  // Reset cleanly when navigating to a different question (flushing pending debounce first)
  useEffect(() => {
    if (lastQuestionIdRef.current !== question?.id) {
      if (dirtyRef.current) {
        flushEmitNow();
      }
      lastQuestionIdRef.current = question?.id;
      const initText = extractInitialText(value);
      const initForensics = extractInitialForensics(value);
      setEssayText(initText);
      setForensics(initForensics);
      setPasteNotice('');
      trackerRef.current = {
        lastKeyTs: null,
        ikiSamples: [],
        activeTypingMs: 0,
        prevTextLen: initText.length,
        typedChars: initForensics.typedChars,
        pastedBlockedCount: initForensics.pastedBlockedCount,
        largeInsertionCount: initForensics.largeInsertionCount,
        backspaceCount: initForensics.backspaceCount,
        baseWpm: initForensics.typingWpm,
        baseCadenceMs: initForensics.cadenceVarianceMs,
      };
    }
  }, [question?.id, value, flushEmitNow]);

  // Hydrate asynchronously if saved essay arrives before user starts typing
  useEffect(() => {
    const incomingText = extractInitialText(value);
    if (!latestTextRef.current && incomingText) {
      const incomingForensics = extractInitialForensics(value);
      setEssayText(incomingText);
      setForensics(incomingForensics);
      trackerRef.current.prevTextLen = incomingText.length;
      trackerRef.current.typedChars = incomingForensics.typedChars;
      trackerRef.current.pastedBlockedCount = incomingForensics.pastedBlockedCount;
      trackerRef.current.largeInsertionCount = incomingForensics.largeInsertionCount;
      trackerRef.current.backspaceCount = incomingForensics.backspaceCount;
      trackerRef.current.baseWpm = incomingForensics.typingWpm;
      trackerRef.current.baseCadenceMs = incomingForensics.cadenceVarianceMs;
    }
  }, [value]);

  // Flush on unmount so navigating away or immediate submit never drops edits
  useEffect(() => {
    return () => {
      if (debounceTimerRef.current) {
        clearTimeout(debounceTimerRef.current);
        debounceTimerRef.current = null;
      }
      if (dirtyRef.current && typeof onChangeRef.current === 'function') {
        onChangeRef.current({
          essayText: latestTextRef.current,
          essayForensics: latestForensicsRef.current,
        });
      }
    };
  }, []);

  const handleBlockedExternalInsert = useCallback(
    (e, sourceKind) => {
      e.preventDefault();
      if (disabled) return;
      trackerRef.current.pastedBlockedCount += 1;
      const nextForensics = buildForensicsSnapshot();
      setForensics(nextForensics);
      setPasteNotice(
        sourceKind === 'drop'
          ? 'External drag-and-drop disabled for authorship integrity'
          : 'External paste disabled for authorship integrity'
      );
      flushEmitNow(latestTextRef.current, nextForensics);
    },
    [disabled, buildForensicsSnapshot, flushEmitNow]
  );

  const handleKeyDown = useCallback(
    (e) => {
      if (disabled) return;
      const key = e.key;
      const now = performance.now();
      const tr = trackerRef.current;

      // Ignore pure modifier presses & held-key auto-repeats for cadence variance
      if (
        ['Shift', 'Control', 'Alt', 'Meta', 'CapsLock', 'Tab', 'Escape'].includes(key) ||
        e.repeat
      ) {
        return;
      }

      if (key === 'Backspace' || key === 'Delete') {
        tr.backspaceCount += 1;
      }

      if (tr.lastKeyTs !== null) {
        const iki = now - tr.lastKeyTs;
        if (iki >= 15 && iki <= 2500) {
          tr.ikiSamples.push(iki);
          if (tr.ikiSamples.length > 120) {
            tr.ikiSamples.shift();
          }
        }
        if (iki > 0 && iki <= 5000) {
          tr.activeTypingMs += Math.min(iki, 3000);
        }
      }
      tr.lastKeyTs = now;
    },
    [disabled]
  );

  const handleChange = useCallback(
    (e) => {
      if (disabled) return;
      const nextText = e.target.value;
      const tr = trackerRef.current;
      const deltaLen = nextText.length - tr.prevTextLen;
      tr.prevTextLen = nextText.length;

      if (deltaLen > 25) {
        // Sudden large insertion (>25 chars in a single input event)
        tr.largeInsertionCount += 1;
      } else if (deltaLen > 0) {
        tr.typedChars += deltaLen;
      }

      const nextForensics = buildForensicsSnapshot();
      setEssayText(nextText);
      setForensics(nextForensics);
      latestTextRef.current = nextText;
      latestForensicsRef.current = nextForensics;

      if (deltaLen > 25) {
        flushEmitNow(nextText, nextForensics);
      } else {
        scheduleDebouncedEmit(nextText, nextForensics);
      }
    },
    [disabled, buildForensicsSnapshot, flushEmitNow, scheduleDebouncedEmit]
  );

  const handleBlur = useCallback(() => {
    if (disabled) return;
    const nextForensics = buildForensicsSnapshot();
    setForensics(nextForensics);
    flushEmitNow(latestTextRef.current, nextForensics);
  }, [disabled, buildForensicsSnapshot, flushEmitNow]);

  const wordCount = useMemo(() => countWords(essayText), [essayText]);
  const wordProgressPct = useMemo(() => {
    const target = Math.max(1, minWords);
    return Math.min(100, Math.round((wordCount / target) * 100));
  }, [wordCount, minWords]);

  const wordStatus =
    wordCount === 0
      ? 'empty'
      : wordCount < minWords
      ? 'below'
      : wordCount > maxWords
      ? 'over'
      : 'target';

  const authorshipClass =
    forensics.authorshipIntegrityScore >= 85
      ? 'essay-telemetry-val--clear'
      : forensics.authorshipIntegrityScore >= 65
      ? 'essay-telemetry-val--elevated'
      : 'essay-telemetry-val--high';

  return (
    <div className="essay-editor-box" role="region" aria-label="Executive MBA Case Memo Editor">
      {/* Header: Word Target Progress & Collapsible Rubric Toggle */}
      <div className="essay-editor-header">
        <div className="row-wrap" style={{ gap: '10px' }}>
          <span className="row" style={{ gap: '6px' }}>
            <FileEdit size={16} color="var(--accent-navy)" />
            <strong className="text-sm" style={{ color: 'var(--ink-primary)' }}>
              Executive Memo Response
            </strong>
          </span>

          <span
            className={`badge mono ${
              wordStatus === 'target'
                ? 'badge--clear'
                : wordStatus === 'over'
                ? 'badge--elevated'
                : 'badge--navy'
            }`}
          >
            {wordStatus === 'target' && <CheckCircle2 size={11} />}
            {wordCount} / {minWords}–{maxWords} words
          </span>

          {totalRubricPoints > 0 && (
            <span className="badge badge--gold mono">
              <Award size={11} /> {totalRubricPoints} pts
            </span>
          )}
        </div>

        {rubricCriteria.length > 0 && (
          <button
            type="button"
            className="btn btn--secondary btn--sm"
            onClick={() => setRubricOpen((v) => !v)}
            aria-expanded={rubricOpen}
            aria-controls={`rubric-panel-${question?.id || 'essay'}`}
          >
            <span>Grading Rubric ({rubricCriteria.length} Criteria)</span>
            {rubricOpen ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
          </button>
        )}
      </div>

      {/* Word Target Progress Track */}
      <div className="essay-progress-wrap" aria-hidden="true">
        <div className="essay-progress-track">
          <div
            className={`essay-progress-fill essay-progress-fill--${wordStatus}`}
            style={{ width: `${wordProgressPct}%` }}
          />
        </div>
        <span className="text-xs text-muted mono">
          {wordStatus === 'target'
            ? 'Within target word range'
            : wordStatus === 'over'
            ? `${wordCount - maxWords} words above recommended ceiling`
            : wordCount > 0
            ? `${Math.max(0, minWords - wordCount)} more words to minimum target`
            : `Minimum target: ${minWords} words`}
        </span>
      </div>

      {/* Collapsible Grading Rubric Criteria Breakdown */}
      {rubricOpen && rubricCriteria.length > 0 && (
        <div
          id={`rubric-panel-${question?.id || 'essay'}`}
          className="essay-rubric-collapse"
          role="region"
          aria-label="Faculty Grading Rubric Criteria"
        >
          <div className="row-between" style={{ marginBottom: '8px' }}>
            <span className="form-label">Southern College Faculty Evaluation Rubric</span>
            <span className="mono text-xs" style={{ color: 'var(--accent-navy)', fontWeight: 600 }}>
              Total: {totalRubricPoints} Points
            </span>
          </div>
          <div className="essay-rubric-list">
            {rubricCriteria.map((crit, idx) => (
              <div key={crit.id || idx} className="essay-rubric-row">
                <div>
                  <span className="mono text-xs text-muted" style={{ marginRight: '8px' }}>
                    {idx + 1}.
                  </span>
                  <strong className="text-xs" style={{ color: 'var(--ink-primary)' }}>
                    {crit.label}
                  </strong>
                  {crit.description && (
                    <div className="text-xs text-muted" style={{ marginTop: '2px', paddingLeft: '18px' }}>
                      {crit.description}
                    </div>
                  )}
                </div>
                <span className="badge badge--navy mono">{crit.maxPoints} pts</span>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Calm Institutional Paste / Drop Integrity Notice */}
      {pasteNotice && (
        <div className="callout callout--warn essay-paste-notice" role="status" aria-live="polite">
          <ShieldAlert size={15} style={{ flexShrink: 0, marginTop: '1px' }} />
          <div className="row-between" style={{ flex: 1 }}>
            <span className="text-xs">
              <strong>{pasteNotice}</strong> — Please compose your executive analysis directly in the editor.
              {forensics.pastedBlockedCount > 1 && (
                <span className="mono"> ({forensics.pastedBlockedCount} blocked attempts logged)</span>
              )}
            </span>
            <button
              type="button"
              className="btn btn--ghost btn--sm"
              style={{ padding: '2px 8px', fontSize: '0.72rem' }}
              onClick={() => setPasteNotice('')}
            >
              Dismiss
            </button>
          </div>
        </div>
      )}

      {/* Executive Memo Writing Surface */}
      <textarea
        id={`essay-textarea-${question?.id || 'active'}`}
        className="essay-textarea"
        aria-label={`Executive memo response for ${question?.topic || 'case question'}`}
        aria-describedby={`essay-telemetry-${question?.id || 'active'}`}
        value={essayText}
        disabled={disabled}
        onKeyDown={handleKeyDown}
        onChange={handleChange}
        onBlur={handleBlur}
        onPaste={(e) => handleBlockedExternalInsert(e, 'paste')}
        onDrop={(e) => handleBlockedExternalInsert(e, 'drop')}
        placeholder="Draft your executive recommendation, quantitative valuation rationale, key risk mitigants, and board-ready implementation plan..."
        spellCheck
      />

      {/* Subtle Deterministic Keystroke Authorship Telemetry Footer */}
      <div
        id={`essay-telemetry-${question?.id || 'active'}`}
        className="essay-telemetry-bar mono"
        role="status"
      >
        <div className="row-wrap" style={{ gap: '8px 14px' }}>
          <span>
            Words: <strong>{wordCount}</strong>
          </span>
          <span className="essay-telemetry-sep">·</span>
          <span>
            Typing: <strong>{forensics.typingWpm} WPM</strong>
          </span>
          <span className="essay-telemetry-sep">·</span>
          <span>
            Revision Ratio: <strong>{(forensics.revisionRatio * 100).toFixed(1)}%</strong>
          </span>
          {forensics.pastedBlockedCount > 0 && (
            <>
              <span className="essay-telemetry-sep">·</span>
              <span className="essay-telemetry-val--elevated">
                Paste Blocked: <strong>{forensics.pastedBlockedCount}</strong>
              </span>
            </>
          )}
          {forensics.largeInsertionCount > 0 && (
            <>
              <span className="essay-telemetry-sep">·</span>
              <span className="essay-telemetry-val--high">
                Bulk Inserts: <strong>{forensics.largeInsertionCount}</strong>
              </span>
            </>
          )}
        </div>

        <span className={`row ${authorshipClass}`} style={{ gap: '5px', fontWeight: 600 }}>
          <ShieldCheck size={13} />
          <span>Authorship Integrity: {forensics.authorshipIntegrityScore}/100</span>
        </span>
      </div>
    </div>
  );
}
