import React from 'react';
import { Eye, Compass, MousePointer, Activity } from 'lucide-react';

const GRID_COLS = 6;
const GRID_ROWS = 4;
const TOTAL_CELLS = GRID_COLS * GRID_ROWS;

const REGION_LABELS = [
  ['Upper-Left', 'Upper-Left Center', 'Upper-Center', 'Upper-Center', 'Upper-Right Center', 'Upper-Right'],
  ['Mid-Left', 'Center-Left', 'Exam Center', 'Exam Center', 'Center-Right', 'Mid-Right'],
  ['Mid-Left', 'Center-Left', 'Exam Center', 'Exam Center', 'Center-Right', 'Mid-Right'],
  ['Lower-Left', 'Lower-Left Center', 'Lower-Center', 'Lower-Center', 'Lower-Right Center', 'Lower-Right'],
];

function clamp(v, lo, hi) {
  const n = Number(v);
  if (!Number.isFinite(n)) return lo;
  return n < lo ? lo : n > hi ? hi : n;
}

function formatSeconds(ms) {
  const sec = Math.max(0, Number(ms) || 0) / 1000;
  if (sec === 0) return '0.0s';
  if (sec >= 60) {
    const mins = Math.floor(sec / 60);
    const rem = Math.round(sec % 60);
    return rem > 0 ? `${mins}m ${rem}s` : `${mins}m`;
  }
  return `${sec.toFixed(1)}s`;
}

/**
 * Maps cell gaze share (%) onto a crisp institutional heat ramp:
 * Warm Alabaster (#F7F5F0) -> Parchment Gold (#F4E2B8) -> Burnished Amber (#D69634) -> Crimson (#B92B2B)
 */
function getHeatCellStyle(pct, maxPct) {
  const safePct = Math.max(0, Number(pct) || 0);
  if (safePct < 0.25) {
    return {
      backgroundColor: '#F7F5F0',
      color: '#768293',
      borderColor: '#E4DFD4',
    };
  }

  const rel = maxPct > 0 ? clamp(safePct / Math.max(maxPct, 14), 0, 1) : 0;
  const abs = clamp(safePct / 24, 0, 1);
  const intensity = clamp(rel * 0.55 + abs * 0.45, 0, 1);

  if (intensity < 0.22) {
    return {
      backgroundColor: '#F7EED7',
      color: '#4E3B16',
      borderColor: '#E5D3A7',
    };
  }
  if (intensity < 0.44) {
    return {
      backgroundColor: '#F0D59A',
      color: '#3F2D0D',
      borderColor: '#D9B66B',
    };
  }
  if (intensity < 0.66) {
    return {
      backgroundColor: '#DFA548',
      color: '#1F1606',
      borderColor: '#C18629',
    };
  }
  if (intensity < 0.84) {
    return {
      backgroundColor: '#C9662A',
      color: '#FFFFFF',
      borderColor: '#A94F19',
    };
  }
  return {
    backgroundColor: '#B92B2B',
    color: '#FFFFFF',
    borderColor: '#8E1B1B',
  };
}

export default function EyeFocusHeatmap({
  eyeFocusSummary = null,
  cursorTelemetrySummary = null,
}) {
  const eye = eyeFocusSummary || {};
  const cursor = cursorTelemetrySummary || {};

  const heatmapMs = Array.from({ length: TOTAL_CELLS }, (_, idx) =>
    Math.max(0, Number(eye.heatmapMs?.[idx] ?? 0))
  );
  const totalHeatmapMs = heatmapMs.reduce((sum, v) => sum + v, 0);

  const heatmapPct = Array.from({ length: TOTAL_CELLS }, (_, idx) => {
    if (Array.isArray(eye.heatmapPct) && Number.isFinite(Number(eye.heatmapPct[idx]))) {
      return Math.max(0, Number(eye.heatmapPct[idx]));
    }
    return totalHeatmapMs > 0 ? Number(((heatmapMs[idx] / totalHeatmapMs) * 100).toFixed(1)) : 0;
  });

  const maxCellPct = heatmapPct.reduce((m, v) => Math.max(m, v), 0);
  const maxCellMs = heatmapMs.reduce((m, v) => Math.max(m, v), 0);

  let hotspotIndex = -1;
  if (
    eye.hotspotCell &&
    Number.isInteger(Number(eye.hotspotCell.index)) &&
    maxCellMs > 0
  ) {
    hotspotIndex = Number(eye.hotspotCell.index);
  } else if (maxCellMs > 0) {
    hotspotIndex = heatmapMs.findIndex((v) => v === maxCellMs);
  }

  const offScreenMs = {
    left: Math.max(0, Number(eye.offScreenMs?.left ?? 0)),
    right: Math.max(0, Number(eye.offScreenMs?.right ?? 0)),
    top: Math.max(0, Number(eye.offScreenMs?.top ?? 0)),
    bottom: Math.max(0, Number(eye.offScreenMs?.bottom ?? 0)),
  };
  const totalOffScreenMs =
    offScreenMs.left + offScreenMs.right + offScreenMs.top + offScreenMs.bottom;
  const maxOffEdgeMs = Math.max(
    offScreenMs.left,
    offScreenMs.right,
    offScreenMs.top,
    offScreenMs.bottom,
    1
  );

  const exitsByEdge = {
    left: Math.max(0, Number(cursor.exitsByEdge?.left ?? 0)),
    right: Math.max(0, Number(cursor.exitsByEdge?.right ?? 0)),
    top: Math.max(0, Number(cursor.exitsByEdge?.top ?? 0)),
    bottom: Math.max(0, Number(cursor.exitsByEdge?.bottom ?? 0)),
  };
  const totalExits = Math.max(
    Number(cursor.cursorExitCount ?? 0),
    exitsByEdge.left + exitsByEdge.right + exitsByEdge.top + exitsByEdge.bottom
  );
  const maxEdgeExits = Math.max(
    exitsByEdge.left,
    exitsByEdge.right,
    exitsByEdge.top,
    exitsByEdge.bottom,
    1
  );

  const onScreenFocusPct = Number.isFinite(Number(eye.onScreenFocusPct))
    ? Number(eye.onScreenFocusPct)
    : 100;
  const gazeEntropyBits = Number.isFinite(Number(eye.gazeEntropyBits))
    ? Number(eye.gazeEntropyBits)
    : 0;
  const saccadesPerMinute = Number.isFinite(Number(eye.saccadesPerMinute))
    ? Number(eye.saccadesPerMinute)
    : 0;
  const dominantOffDir = String(eye.dominantOffScreenDirection || 'none').toLowerCase();
  const dominantOffPct = Number(eye.dominantOffScreenPct ?? 0);
  const edgeBiasRatio = clamp(cursor.edgeBiasRatio ?? 0, 0, 1);
  const edgeBiasPct = Math.round(edgeBiasRatio * 100);
  const dominantExitEdge = String(cursor.dominantExitEdge || 'none').toLowerCase();

  const renderPerimeterBar = (edgeKey, label, orientation) => {
    const gazeMs = offScreenMs[edgeKey] || 0;
    const exits = exitsByEdge[edgeKey] || 0;
    const gazeFill = totalOffScreenMs > 0 ? clamp((gazeMs / maxOffEdgeMs) * 100, 0, 100) : 0;
    const exitFill = totalExits > 0 ? clamp((exits / maxEdgeExits) * 100, 0, 100) : 0;
    const combinedFill = Math.max(gazeFill, exitFill);

    const isDomGaze = dominantOffDir === edgeKey && gazeMs > 0;
    const isDomExit = dominantExitEdge === edgeKey && exits > 0;
    const isSideMonitorAlert =
      (edgeKey === 'right' || edgeKey === 'left') &&
      ((isDomExit && exits >= 3 && edgeBiasPct >= 65) || (isDomGaze && gazeMs >= 5000));
    const isElevated = isDomGaze || isDomExit || gazeMs >= 3000 || exits >= 2;

    const stateClass = isSideMonitorAlert
      ? 'eyefocus-perimeter--alert'
      : isElevated
      ? 'eyefocus-perimeter--elevated'
      : '';

    const tooltip = `${label} Perimeter · Off-Screen Gaze: ${formatSeconds(gazeMs)} · Cursor Exits: ${exits}`;

    return (
      <div
        className={`eyefocus-perimeter eyefocus-perimeter--${edgeKey} eyefocus-perimeter--${orientation} ${stateClass}`}
        title={tooltip}
        aria-label={tooltip}
      >
        <div className="eyefocus-perimeter-head">
          <span className="eyefocus-perimeter-label mono">{label}</span>
          {isSideMonitorAlert && (
            <span className="eyefocus-perimeter-flag mono">2ND-MON BIAS</span>
          )}
        </div>

        <div className="eyefocus-perimeter-track" aria-hidden="true">
          <div
            className="eyefocus-perimeter-fill"
            style={{
              width: `${combinedFill}%`,
            }}
          />
        </div>

        <div className="eyefocus-perimeter-stats mono">
          <span title={`Off-screen gaze toward ${label.toLowerCase()} edge`}>
            Gaze {formatSeconds(gazeMs)}
          </span>
          <span className="eyefocus-stat-sep">·</span>
          <span title={`Pointer viewport exits crossing ${label.toLowerCase()} edge`}>
            {exits} exit{exits === 1 ? '' : 's'}
          </span>
        </div>
      </div>
    );
  };

  const focusToneClass =
    onScreenFocusPct < 72
      ? 'eyefocus-metric-val--high'
      : onScreenFocusPct < 85
      ? 'eyefocus-metric-val--elevated'
      : 'eyefocus-metric-val--clear';

  const edgeBiasToneClass =
    edgeBiasPct >= 72 && totalExits >= 4
      ? 'eyefocus-metric-val--high'
      : edgeBiasPct >= 55 && totalExits >= 3
      ? 'eyefocus-metric-val--elevated'
      : '';

  return (
    <div className="eyefocus-panel" role="region" aria-label="24-Zone Screen Eye-Focus Heatmap and Off-Screen Perimeter Telemetry">
      {/* Header & Heat Legend */}
      <div className="eyefocus-header">
        <div>
          <div className="row" style={{ gap: '7px' }}>
            <Eye size={15} color="var(--accent-navy)" />
            <strong className="text-sm" style={{ color: 'var(--ink-primary)' }}>
              24-Zone Spatial Screen Eye-Focus Heatmap &amp; Perimeter Exit Matrix
            </strong>
          </div>
          <span className="text-xs text-muted">
            6×4 viewport fixation distribution surrounded by directional off-screen gaze dwell and viewport cursor exits.
          </span>
        </div>

        <div className="eyefocus-legend" aria-label="Fixation intensity legend">
          <span className="text-xs text-muted">Dwell Intensity:</span>
          <span className="eyefocus-swatch" style={{ background: '#F7F5F0' }} title="0% dwell" />
          <span className="eyefocus-swatch" style={{ background: '#F0D59A' }} title="Low–moderate reading dwell" />
          <span className="eyefocus-swatch" style={{ background: '#DFA548' }} title="Concentrated amber dwell" />
          <span className="eyefocus-swatch" style={{ background: '#C9662A' }} title="High fixation density" />
          <span className="eyefocus-swatch" style={{ background: '#B92B2B' }} title="Crimson fixation hotspot" />
          <span className="text-xs mono text-muted">0% → Hotspot</span>
        </div>
      </div>

      {/* 3x3 Spatial Monitor Stage: 4 Perimeter Bars Surrounding the 6x4 Bezel */}
      <div className="eyefocus-stage">
        {renderPerimeterBar('top', 'TOP', 'horizontal')}
        {renderPerimeterBar('left', 'LEFT', 'vertical')}

        <div className="eyefocus-bezel" aria-label="Primary exam monitor 6 by 4 spatial eye-focus grid">
          <div className="eyefocus-bezel-bar">
            <span className="eyefocus-webcam-dot" aria-hidden="true" />
            <span className="eyefocus-bezel-title mono">
              PRIMARY EXAM DISPLAY · 6×4 SPATIAL GAZE GRID
            </span>
            <span className="eyefocus-bezel-meta mono">
              {hotspotIndex >= 0
                ? `Hotspot R${Math.floor(hotspotIndex / GRID_COLS) + 1}C${(hotspotIndex % GRID_COLS) + 1} (${heatmapPct[hotspotIndex].toFixed(1)}%)`
                : 'Baseline Uniform'}
            </span>
          </div>

          <div className="eyefocus-grid" role="grid" aria-label="24-cell spatial gaze focus distribution">
            {heatmapPct.map((pct, idx) => {
              const row = Math.floor(idx / GRID_COLS);
              const col = idx % GRID_COLS;
              const ms = heatmapMs[idx];
              const isHotspot = idx === hotspotIndex && ms > 0;
              const isCenterZone = (row === 1 || row === 2) && col >= 1 && col <= 4;
              const regionName = REGION_LABELS[row]?.[col] || 'Screen';
              const style = getHeatCellStyle(pct, maxCellPct);
              const cellTitle = `Cell R${row + 1}C${col + 1} (${regionName}) — ${formatSeconds(ms)} (${pct.toFixed(1)}% of on-screen gaze)${isHotspot ? ' · Primary Hotspot' : ''}`;

              return (
                <div
                  key={idx}
                  role="gridcell"
                  className={`eyefocus-cell ${isHotspot ? 'eyefocus-cell--hotspot' : ''} ${
                    isCenterZone ? 'eyefocus-cell--center' : ''
                  }`}
                  style={style}
                  title={cellTitle}
                  aria-label={cellTitle}
                >
                  <span className="eyefocus-cell-coord mono">
                    R{row + 1}C{col + 1}
                  </span>
                  <span className="eyefocus-cell-pct mono">
                    {pct >= 1 ? `${pct >= 10 ? Math.round(pct) : pct.toFixed(1)}%` : ''}
                  </span>
                  {isHotspot && (
                    <span className="eyefocus-hotspot-tag mono" aria-hidden="true">
                      PEAK
                    </span>
                  )}
                </div>
              );
            })}
          </div>
        </div>

        {renderPerimeterBar('right', 'RIGHT', 'vertical')}
        {renderPerimeterBar('bottom', 'BOTTOM', 'horizontal')}
      </div>

      {/* Footer Precision Telemetry Metrics Strip */}
      <div className="eyefocus-footer-strip">
        <div className="eyefocus-metric">
          <span className="eyefocus-metric-label">
            <Eye size={11} /> On-Screen Focus
          </span>
          <strong className={`eyefocus-metric-val mono ${focusToneClass}`}>
            {onScreenFocusPct.toFixed(1)}%
          </strong>
        </div>

        <div className="eyefocus-metric">
          <span className="eyefocus-metric-label">
            <Activity size={11} /> Gaze Entropy
          </span>
          <strong className="eyefocus-metric-val mono">
            {gazeEntropyBits.toFixed(2)} <span className="eyefocus-metric-unit">bits</span>
          </strong>
        </div>

        <div className="eyefocus-metric">
          <span className="eyefocus-metric-label">
            <Compass size={11} /> Saccades / Min
          </span>
          <strong className="eyefocus-metric-val mono">
            {saccadesPerMinute.toFixed(1)}
            <span className="eyefocus-metric-unit">/min</span>
          </strong>
        </div>

        <div className="eyefocus-metric">
          <span className="eyefocus-metric-label">Dominant Off-Screen</span>
          <strong
            className={`eyefocus-metric-val mono ${
              (dominantOffDir === 'left' || dominantOffDir === 'right') && totalOffScreenMs >= 5000
                ? 'eyefocus-metric-val--high'
                : ''
            }`}
          >
            {dominantOffDir && dominantOffDir !== 'none'
              ? `${dominantOffDir.toUpperCase()}${dominantOffPct > 0 ? ` (${Math.round(dominantOffPct)}%)` : ''}`
              : 'NONE'}
          </strong>
        </div>

        <div className="eyefocus-metric">
          <span className="eyefocus-metric-label">
            <MousePointer size={11} /> Cursor Exit Edge Bias
          </span>
          <strong className={`eyefocus-metric-val mono ${edgeBiasToneClass}`}>
            {totalExits > 0 && dominantExitEdge !== 'none'
              ? `${edgeBiasPct}% ${dominantExitEdge.toUpperCase()}`
              : '0% (None)'}
          </strong>
        </div>
      </div>
    </div>
  );
}
