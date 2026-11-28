import React from 'react';

function cheatBenchBadgeClass(state) {
  const s = String(state || 'benign').toLowerCase();
  if (s === 'confirmed') return 'badge badge--critical';
  if (s === 'attempt') return 'badge badge--elevated';
  return 'badge badge--clear';
}

function cheatBenchLabel(state) {
  const s = String(state || 'benign').toLowerCase();
  if (s === 'confirmed') return 'CONFIRMED';
  if (s === 'attempt') return 'ATTEMPT';
  return 'BENIGN';
}

/**
 * 30-Second TCN Temporal Attention Sparkline & CheatBench State Indicator
 * -----------------------------------------------------------------------
 * Renders `attentionWeights[0..29]` from `integrity_temporal_tcn.onnx` as
 * crisp Swiss hairline SVG bars with peak-second localization highlight.
 */
export default function TcnAttentionSparkline({
  attentionWeights = null,
  peakSecondOffset = null,
  cheatBenchState = 'benign',
  modelArch = 'TCN-30×24',
  compact = false,
  subtitle = null,
}) {
  const weights =
    Array.isArray(attentionWeights) && attentionWeights.length === 30
      ? attentionWeights.map((w) => (Number.isFinite(Number(w)) ? Math.max(0, Number(w)) : 0))
      : new Array(30).fill(1 / 30);

  let peakIdx =
    peakSecondOffset != null && peakSecondOffset >= 0 && peakSecondOffset < 30
      ? Number(peakSecondOffset)
      : 0;
  if (peakSecondOffset == null) {
    for (let i = 1; i < weights.length; i += 1) {
      if (weights[i] > weights[peakIdx]) peakIdx = i;
    }
  }

  const maxW = Math.max(0.06, ...weights);
  const peakSecondsAgo = 29 - peakIdx;
  const peakPct = Math.round((weights[peakIdx] || 0) * 100);
  const normalizedState = String(cheatBenchState || 'benign').toLowerCase();

  const peakBarColor =
    normalizedState === 'confirmed'
      ? '#B92B2B'
      : normalizedState === 'attempt'
      ? '#A97C28'
      : '#0F2342';

  const svgWidth = compact ? 150 : 300;
  const svgHeight = compact ? 28 : 48;
  const slotW = svgWidth / 30;
  const barW = Math.max(2, slotW - (compact ? 1.5 : 2.5));
  const baselineY = svgHeight - (1 / 30 / maxW) * (svgHeight - 4) - 2;

  return (
    <div
      className={`tcn-sparkline-box ${compact ? 'tcn-sparkline-box--compact' : ''}`}
      aria-label={`30-second TCN temporal attention localization, CheatBench state ${cheatBenchLabel(normalizedState)}, peak at minus ${peakSecondsAgo} seconds`}
    >
      <div className="tcn-sparkline-header">
        <span className="telemetry-stat-label">
          {compact ? '30s TCN Attention' : '30-Second TCN Temporal Attention Localization'}
        </span>
        <span className={`${cheatBenchBadgeClass(normalizedState)} mono`} style={{ fontSize: '0.64rem', padding: '1px 6px' }}>
          {cheatBenchLabel(normalizedState)}
        </span>
      </div>

      <svg
        className="tcn-sparkline-svg"
        viewBox={`0 0 ${svgWidth} ${svgHeight}`}
        width="100%"
        height={svgHeight}
        preserveAspectRatio="none"
        role="img"
        aria-hidden="true"
      >
        {/* Uniform 1/30 attention reference rule */}
        <line
          x1="0"
          y1={Math.max(2, Math.min(svgHeight - 2, baselineY))}
          x2={svgWidth}
          y2={Math.max(2, Math.min(svgHeight - 2, baselineY))}
          stroke="#C7C0B0"
          strokeWidth="0.7"
          strokeDasharray="2 2"
        />

        {weights.map((w, idx) => {
          const ratio = Math.min(1, w / maxW);
          const barH = Math.max(2, ratio * (svgHeight - 4));
          const x = idx * slotW + (slotW - barW) / 2;
          const y = svgHeight - barH - 1;
          const isPeak = idx === peakIdx;
          const isElevated = w >= 0.055;
          const fill = isPeak
            ? peakBarColor
            : isElevated
            ? normalizedState === 'confirmed'
              ? 'rgba(185, 43, 43, 0.55)'
              : 'rgba(169, 124, 40, 0.62)'
            : 'rgba(15, 35, 66, 0.28)';

          return (
            <rect
              key={idx}
              x={x}
              y={y}
              width={barW}
              height={barH}
              rx="1"
              fill={fill}
            >
              <title>{`t-${29 - idx}s: ${(w * 100).toFixed(1)}% attention`}</title>
            </rect>
          );
        })}
      </svg>

      <div className="tcn-sparkline-meta mono">
        <span>-29s</span>
        <span style={{ color: peakBarColor, fontWeight: 600 }}>
          Peak: {peakSecondsAgo === 0 ? 'now' : `-${peakSecondsAgo}s`} ({peakPct}%)
        </span>
        <span>{subtitle || '0s'}</span>
      </div>
    </div>
  );
}
