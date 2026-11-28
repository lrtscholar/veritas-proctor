import React, { useEffect, useRef } from 'react';

/**
 * Dual-Layer Visual Forensic Watermark Overlay (Layer 2)
 * ------------------------------------------------------
 * Renders a non-intrusive, pointer-events:none HTML5 Canvas overlay across the
 * locked-down MBA examination viewport carrying:
 *   1. Repeating 8x8 64-bit micro-dot constellation derived from `visualWatermark.normalizedGrid`
 *   2. Angled ultra-low-opacity Base32-Crockford + CRC-8 forensic code (`VP-XXXX-XXXX-XX`)
 *
 * Defeats external smartphone photography of the exam screen while remaining
 * imperceptible during normal reading. Evaluators can toggle `inspectMode` via
 * the Red-Team simulator to raise contrast and inspect the encoded micro-dots.
 */
export default function ForensicWatermarkOverlay({
  visualWatermark = null,
  sessionId = '',
  studentCode = '',
  inspectMode = false,
}) {
  const canvasRef = useRef(null);

  const code =
    visualWatermark?.code ||
    `VP-${String(sessionId || 'DEMO0000').replace(/[^A-Z0-9]/gi, '').toUpperCase().slice(0, 8).padEnd(8, '0').replace(/(.{4})(.{4})/, '$1-$2')}-01`;

  const normalizedGrid = Array.isArray(visualWatermark?.normalizedGrid)
    ? visualWatermark.normalizedGrid
    : [];
  const dotCount = visualWatermark?.dotCount ?? normalizedGrid.length;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || typeof window === 'undefined') return undefined;

    const draw = () => {
      const vw = Math.max(window.innerWidth || 1280, 320);
      const vh = Math.max(window.innerHeight || 800, 320);
      const dpr = Math.min(window.devicePixelRatio || 1, 2);

      canvas.width = Math.floor(vw * dpr);
      canvas.height = Math.floor(vh * dpr);
      canvas.style.width = `${vw}px`;
      canvas.style.height = `${vh}px`;

      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, vw, vh);

      // Tile geometry: repeating 300x220 forensic cells so even a cropped smartphone photo
      // of a single MBA case question contains a complete recoverable 8x8 constellation.
      const tileW = 300;
      const tileH = 220;
      const padX = 24;
      const padY = 22;
      const innerW = tileW - padX * 2;
      const innerH = tileH - padY * 2;

      const dotAlpha = inspectMode ? 0.62 : 0.045;
      const ringAlpha = inspectMode ? 0.24 : 0;
      const gridAlpha = inspectMode ? 0.14 : 0;
      const textAlpha = inspectMode ? 0.28 : 0.032;
      const dotRadius = inspectMode ? 2.4 : 1.15;

      const colsCount = Math.ceil(vw / tileW) + 1;
      const rowsCount = Math.ceil(vh / tileH) + 1;

      for (let ty = 0; ty < rowsCount; ty += 1) {
        for (let tx = 0; tx < colsCount; tx += 1) {
          const originX = tx * tileW;
          const originY = ty * tileH;

          // Optional inspection cell border & 8x8 matrix guide lines
          if (inspectMode) {
            ctx.strokeStyle = `rgba(15, 35, 66, ${gridAlpha})`;
            ctx.lineWidth = 0.75;
            ctx.strokeRect(originX + padX, originY + padY, innerW, innerH);
          }

          // Corner micro-fiducial registration marks
          ctx.fillStyle = inspectMode
            ? 'rgba(169, 124, 40, 0.55)'
            : 'rgba(15, 35, 66, 0.035)';
          const fidSize = inspectMode ? 3.5 : 1.2;
          ctx.fillRect(originX + padX - 4, originY + padY - 4, fidSize, fidSize);
          ctx.fillRect(originX + padX + innerW + 1, originY + padY - 4, fidSize, fidSize);
          ctx.fillRect(originX + padX - 4, originY + padY + innerH + 1, fidSize, fidSize);
          ctx.fillRect(originX + padX + innerW + 1, originY + padY + innerH + 1, fidSize, fidSize);

          // Render 64-bit dot-matrix constellation from normalizedGrid ([xPct, yPct] in 0..100)
          ctx.fillStyle = inspectMode
            ? `rgba(169, 124, 40, ${dotAlpha})`
            : `rgba(15, 35, 66, ${dotAlpha})`;

          for (let i = 0; i < normalizedGrid.length; i += 1) {
            const pt = normalizedGrid[i];
            if (!Array.isArray(pt) || pt.length < 2) continue;
            const px = originX + padX + (Number(pt[0]) / 100) * innerW;
            const py = originY + padY + (Number(pt[1]) / 100) * innerH;

            ctx.beginPath();
            ctx.arc(px, py, dotRadius, 0, Math.PI * 2);
            ctx.fill();

            if (inspectMode) {
              ctx.strokeStyle = `rgba(15, 35, 66, ${ringAlpha})`;
              ctx.lineWidth = 0.8;
              ctx.beginPath();
              ctx.arc(px, py, dotRadius + 2.2, 0, Math.PI * 2);
              ctx.stroke();
            }
          }

          // Diagonal Base32-Crockford forensic token stamp
          ctx.save();
          ctx.translate(originX + tileW * 0.5, originY + tileH * 0.52);
          ctx.rotate((-22 * Math.PI) / 180);
          ctx.textAlign = 'center';
          ctx.textBaseline = 'middle';
          ctx.font = inspectMode
            ? '600 13px "JetBrains Mono", monospace'
            : '500 11px "JetBrains Mono", monospace';
          ctx.fillStyle = `rgba(15, 35, 66, ${textAlpha})`;
          ctx.fillText(code, 0, 0);
          if (inspectMode && (visualWatermark?.studentCode || studentCode)) {
            ctx.font = '500 9.5px "JetBrains Mono", monospace';
            ctx.fillStyle = 'rgba(169, 124, 40, 0.36)';
            ctx.fillText(
              `${visualWatermark?.studentCode || studentCode} · CRC8:${visualWatermark?.crc8 || 'OK'}`,
              0,
              15
            );
          }
          ctx.restore();
        }
      }
    };

    draw();
    window.addEventListener('resize', draw, { passive: true });
    return () => {
      window.removeEventListener('resize', draw);
    };
  }, [code, normalizedGrid, inspectMode, studentCode, visualWatermark?.crc8, visualWatermark?.studentCode]);

  return (
    <div
      className={`forensic-wm-layer ${inspectMode ? 'forensic-wm-layer--inspect' : ''}`}
      aria-hidden="true"
      data-watermark-code={code}
    >
      <canvas ref={canvasRef} className="forensic-wm-canvas" />
      {inspectMode && (
        <div className="forensic-wm-inspect-badge mono">
          <span className="forensic-wm-dot" />
          <span>
            FORENSIC MICRO-DOT INSPECTOR · {code} · 8×8 GRID ({dotCount} BITS · CRC-8{' '}
            {String(visualWatermark?.crc8 || 'OK').toUpperCase()})
          </span>
        </div>
      )}
    </div>
  );
}
