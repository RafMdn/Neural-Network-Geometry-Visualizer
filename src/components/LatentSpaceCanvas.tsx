import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Eye, EyeOff, Play } from 'lucide-react';
import type { DataPoint } from '../nn/datasets';
import type { NetworkModel } from '../nn/network';
import {
  computeLatentSpace,
  getLatentLayers,
  type LatentPoint,
  type ProjectionMode,
} from '../nn/latent';
import {
  formatSelectedPointShortLabel,
  selectDatasetPoint,
  type SelectedPoint,
} from '../nn/pointSelection';

interface LatentSpaceCanvasProps {
  network: NetworkModel;
  data: DataPoint[];
  renderTick: number;
  selectedLayerIndex: number;
  selectedPoint: SelectedPoint;
  onSelectPoint: (pt: SelectedPoint) => void;
  onSelectLayer: (layerIndex: number) => void;
}

const CANVAS_SIZE = 460;
const VIEW_BOUND = 1.08;

export const LatentSpaceCanvas: React.FC<LatentSpaceCanvasProps> = ({
  network,
  data,
  renderTick,
  selectedLayerIndex,
  selectedPoint,
  onSelectPoint,
  onSelectLayer,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [projectionMode, setProjectionMode] = useState<ProjectionMode>('pca');
  const [axisX, setAxisX] = useState<number>(0);
  const [axisY, setAxisY] = useState<number>(1);
  const [showGrid, setShowGrid] = useState<boolean>(true);
  const [morph, setMorph] = useState<number>(1);
  const [isAnimatingMorph, setIsAnimatingMorph] = useState<boolean>(false);
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);

  const layersMeta = useMemo(
    () => getLatentLayers(network),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [network, renderTick]
  );

  const safeLayerIndex = Math.max(
    0,
    Math.min(layersMeta.length - 1, selectedLayerIndex)
  );
  const activeLayerMeta = layersMeta[safeLayerIndex];

  // Clamp neuron axis selectors when switching layers or changing neuron counts
  const clampedAxisX = Math.min(axisX, Math.max(0, activeLayerMeta.dim - 1));
  const clampedAxisY =
    activeLayerMeta.dim >= 2
      ? Math.min(axisY, activeLayerMeta.dim - 1) === clampedAxisX
        ? (clampedAxisX + 1) % activeLayerMeta.dim
        : Math.min(axisY, activeLayerMeta.dim - 1)
      : 0;

  // Auto-prefer output-aligned when user explicitly clicks the last hidden layer if mode is default?
  // Keep user's explicit mode choice, falling back cleanly if output-aligned isn't valid on this layer.
  const effectiveRequestMode: ProjectionMode =
    projectionMode === 'output-aligned' && !activeLayerMeta.isLastHidden
      ? 'pca'
      : projectionMode;

  const projection = useMemo(
    () =>
      computeLatentSpace(network, data, {
        layerIndex: safeLayerIndex,
        mode: effectiveRequestMode,
        axisX: clampedAxisX,
        axisY: clampedAxisY,
        gridLinesCount: 9,
        gridSamplesPerLine: 25,
      }),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [
      network,
      data,
      renderTick,
      safeLayerIndex,
      effectiveRequestMode,
      clampedAxisX,
      clampedAxisY,
    ]
  );

  // Animate morph smoothly from 0 -> 1
  const handleAnimateFold = () => {
    const prefersReduced =
      typeof window !== 'undefined' &&
      window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
    if (prefersReduced) {
      setMorph(1);
      return;
    }

    setIsAnimatingMorph(true);
    setMorph(0);
    const startTime = performance.now();
    const duration = 850;

    let rafId = 0;
    const step = (now: number) => {
      const elapsed = now - startTime;
      const t = Math.min(1, elapsed / duration);
      // Cubic ease-out
      const eased = 1 - Math.pow(1 - t, 3);
      setMorph(eased);
      if (t < 1) {
        rafId = requestAnimationFrame(step);
      } else {
        setIsAnimatingMorph(false);
      }
    };
    rafId = requestAnimationFrame(step);
    return () => cancelAnimationFrame(rafId);
  };

  // Draw the 2D latent space transformation on canvas
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (
      canvas.width !== CANVAS_SIZE * dpr ||
      canvas.height !== CANVAS_SIZE * dpr
    ) {
      canvas.width = CANVAS_SIZE * dpr;
      canvas.height = CANVAS_SIZE * dpr;
    }

    const toPxX = (x: number) => ((x + VIEW_BOUND) / (2 * VIEW_BOUND)) * CANVAS_SIZE;
    const toPxY = (y: number) => ((VIEW_BOUND - y) / (2 * VIEW_BOUND)) * CANVAS_SIZE;
    const lerp = (a: number, b: number, t: number) => a + (b - a) * t;

    ctx.save();
    ctx.scale(dpr, dpr);

    // Clean light scientific canvas background
    ctx.fillStyle = '#fafcff';
    ctx.fillRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);

    // Subtle decision half-plane tint when a linear decision line is defined & morph > 0.5
    if (projection.decisionLine && morph > 0.45) {
      const lineAlpha = Math.min(1, (morph - 0.45) / 0.55);
      const { x1, y1, x2, y2 } = projection.decisionLine;

      // For vertical separator (Output-aligned or Output layer), tint left/right gently
      if (Math.abs(x1 - x2) < 1e-4) {
        const px = toPxX(x1);
        ctx.fillStyle = `rgba(2, 132, 199, ${0.065 * lineAlpha})`;
        ctx.fillRect(0, 0, px, CANVAS_SIZE);
        ctx.fillStyle = `rgba(217, 119, 6, ${0.065 * lineAlpha})`;
        ctx.fillRect(px, 0, CANVAS_SIZE - px, CANVAS_SIZE);
      }
    }

    // Subtle reference axes (0, 0)
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.35)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(toPxX(0), 0);
    ctx.lineTo(toPxX(0), CANVAS_SIZE);
    ctx.moveTo(0, toPxY(0));
    ctx.lineTo(CANVAS_SIZE, toPxY(0));
    ctx.stroke();

    // Draw warped coordinate grid (shows exact rubber-sheet folding of input space)
    if (showGrid) {
      const midIdx = Math.floor(projection.gridHorizontal.length / 2);

      const drawGridFamily = (
        lines: typeof projection.gridHorizontal,
        baseStroke: string,
        centerStroke: string
      ) => {
        for (let i = 0; i < lines.length; i++) {
          const line = lines[i];
          const isCenter = i === midIdx;
          ctx.beginPath();
          for (let s = 0; s < line.length; s++) {
            const v = line[s];
            const mx = lerp(v.origX * 0.9, v.x, morph);
            const my = lerp(v.origY * 0.9, v.y, morph);
            const px = toPxX(mx);
            const py = toPxY(my);
            if (s === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
          }
          ctx.strokeStyle = isCenter ? centerStroke : baseStroke;
          ctx.lineWidth = isCenter ? 1.4 : 0.95;
          ctx.stroke();
        }
      };

      drawGridFamily(
        projection.gridHorizontal,
        'rgba(100, 116, 139, 0.22)',
        'rgba(51, 65, 85, 0.42)'
      );
      drawGridFamily(
        projection.gridVertical,
        'rgba(2, 132, 199, 0.17)',
        'rgba(2, 132, 199, 0.38)'
      );
    }

    // Draw exact linear decision hyperplane if available
    if (projection.decisionLine && morph > 0.35) {
      const lineAlpha = Math.min(1, (morph - 0.35) / 0.65);
      const { x1, y1, x2, y2 } = projection.decisionLine;
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(toPxX(x1), toPxY(y1));
      ctx.lineTo(toPxX(x2), toPxY(y2));
      ctx.strokeStyle = `rgba(15, 23, 42, ${0.78 * lineAlpha})`;
      ctx.lineWidth = 2;
      ctx.setLineDash([6, 4]);
      ctx.stroke();
      ctx.restore();
    }

    // Draw transformed data points (Class 0 = Azure Circle, Class 1 = Amber Diamond)
    for (let i = 0; i < projection.points.length; i++) {
      if (selectedPoint.dataIndex === i) continue; // Drawn prominently on top
      const pt = projection.points[i];
      const mx = lerp(pt.origX * 0.9, pt.x, morph);
      const my = lerp(pt.origY * 0.9, pt.y, morph);
      const px = toPxX(mx);
      const py = toPxY(my);
      const isHovered = hoveredIdx === i;

      ctx.save();
      if (pt.label === 0) {
        ctx.beginPath();
        ctx.arc(px, py, isHovered ? 6.2 : 4.5, 0, Math.PI * 2);
        ctx.fillStyle = '#0284c7';
        ctx.fill();
        ctx.lineWidth = isHovered ? 2.2 : 1.5;
        ctx.strokeStyle = isHovered ? '#0f172a' : '#ffffff';
        ctx.stroke();
      } else {
        const r = isHovered ? 7.0 : 5.3;
        ctx.beginPath();
        ctx.moveTo(px, py - r);
        ctx.lineTo(px + r, py);
        ctx.lineTo(px, py + r);
        ctx.lineTo(px - r, py);
        ctx.closePath();
        ctx.fillStyle = '#d97706';
        ctx.fill();
        ctx.lineWidth = isHovered ? 2.2 : 1.5;
        ctx.strokeStyle = isHovered ? '#0f172a' : '#ffffff';
        ctx.stroke();
      }
      ctx.restore();
    }

    // Highlight the globally selected dataset point in latent space
    if (
      selectedPoint.dataIndex !== null &&
      projection.points[selectedPoint.dataIndex]
    ) {
      const pt = projection.points[selectedPoint.dataIndex];
      const mx = lerp(pt.origX * 0.9, pt.x, morph);
      const my = lerp(pt.origY * 0.9, pt.y, morph);
      const px = toPxX(mx);
      const py = toPxY(my);

      ctx.save();
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.96)';
      ctx.lineWidth = 4;
      ctx.beginPath();
      ctx.arc(px, py, 10, 0, Math.PI * 2);
      ctx.stroke();

      ctx.strokeStyle = '#0f172a';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(px, py, 10, 0, Math.PI * 2);
      ctx.stroke();

      if (pt.label === 0) {
        ctx.beginPath();
        ctx.arc(px, py, 5.8, 0, Math.PI * 2);
        ctx.fillStyle = '#0284c7';
        ctx.fill();
        ctx.lineWidth = 2;
        ctx.strokeStyle = '#ffffff';
        ctx.stroke();
      } else {
        const r = 6.8;
        ctx.beginPath();
        ctx.moveTo(px, py - r);
        ctx.lineTo(px + r, py);
        ctx.lineTo(px, py + r);
        ctx.lineTo(px - r, py);
        ctx.closePath();
        ctx.fillStyle = '#d97706';
        ctx.fill();
        ctx.lineWidth = 2;
        ctx.strokeStyle = '#ffffff';
        ctx.stroke();
      }

      const tag = formatSelectedPointShortLabel(selectedPoint);
      ctx.font = '600 10.5px ui-monospace, SFMono-Regular, Menlo, monospace';
      const boxW = ctx.measureText(tag).width + 10;
      const boxH = 18;
      const boxX = Math.max(8, Math.min(CANVAS_SIZE - boxW - 8, px + 12));
      const boxY = Math.max(24, Math.min(CANVAS_SIZE - boxH - 24, py - 20));
      ctx.fillStyle = 'rgba(15, 23, 42, 0.92)';
      ctx.beginPath();
      ctx.roundRect(boxX, boxY, boxW, boxH, 4);
      ctx.fill();
      ctx.fillStyle = '#ffffff';
      ctx.textBaseline = 'middle';
      ctx.fillText(tag, boxX + 5, boxY + boxH / 2 + 0.5);
      ctx.restore();
    }

    ctx.restore();
  }, [projection, showGrid, morph, hoveredIdx, selectedPoint.dataIndex]);

  const findPointIndexAtMouse = (e: React.MouseEvent<HTMLCanvasElement>): number | null => {
    const canvas = canvasRef.current;
    if (!canvas) return null;
    const rect = canvas.getBoundingClientRect();
    const nx = ((e.clientX - rect.left) / rect.width) * 2 * VIEW_BOUND - VIEW_BOUND;
    const ny = VIEW_BOUND - ((e.clientY - rect.top) / rect.height) * 2 * VIEW_BOUND;

    let bestIdx: number | null = null;
    let bestDistSq = 0.08 * 0.08;
    for (let i = 0; i < projection.points.length; i++) {
      const pt = projection.points[i];
      const mx = pt.origX * 0.9 + (pt.x - pt.origX * 0.9) * morph;
      const my = pt.origY * 0.9 + (pt.y - pt.origY * 0.9) * morph;
      const dSq = (mx - nx) * (mx - nx) + (my - ny) * (my - ny);
      if (dSq < bestDistSq) {
        bestDistSq = dSq;
        bestIdx = i;
      }
    }
    return bestIdx;
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    setHoveredIdx(findPointIndexAtMouse(e));
  };

  const handleClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const idx = findPointIndexAtMouse(e);
    if (idx === null) return;
    const next = selectDatasetPoint(data, idx);
    if (next) onSelectPoint(next);
  };

  const hoveredPoint: LatentPoint | null =
    hoveredIdx !== null ? projection.points[hoveredIdx] ?? null : null;

  const sepPct = (projection.linearSeparability * 100).toFixed(1);
  const varPct = Math.round(projection.explainedVariance * 100);
  const showProjectionModes = !activeLayerMeta.isInput && !activeLayerMeta.isOutput && activeLayerMeta.dim >= 2;

  return (
    <div
      className="flex flex-col gap-3"
      data-testid="latent-space-subview"
      data-latent-layer={safeLayerIndex}
      data-linear-sep={sepPct}
    >
      {/* Layer title & unboxed live geometry summary */}
      <div className="flex flex-col gap-1">
        <div className="flex items-center justify-between gap-2">
          <span className="text-sm font-semibold text-slate-900 truncate">
            {activeLayerMeta.fullLabel}
          </span>
          <span className="text-xs font-mono tabular-nums text-slate-600 shrink-0">
            2D Linear Sep{' '}
            <strong
              className={
                projection.linearSeparability >= 0.92
                  ? 'text-emerald-700'
                  : 'text-slate-900'
              }
            >
              {sepPct}%
            </strong>
          </span>
        </div>
        <p className="text-xs text-slate-500">
          {activeLayerMeta.isInput
            ? 'Original flat input coordinates before any neural transformation.'
            : activeLayerMeta.isOutput
              ? 'Final 1D logit z mapped through σ(z); classes split cleanly across z = 0.'
              : activeLayerMeta.isLastHidden
                ? 'Last hidden representation — watch how the spiral unwinds to become linearly separable.'
                : 'Intermediate folded coordinates showing how this layer bends the plane.'}
        </p>
      </div>

      {/* Synchronized Layer Selector Bar */}
      <div
        role="group"
        aria-label="Select layer for latent space"
        className="flex flex-wrap items-center gap-1 p-1 bg-slate-100 rounded-lg"
      >
        {layersMeta.map((layer) => {
          const active = layer.index === safeLayerIndex;
          return (
            <button
              key={layer.index}
              type="button"
              onClick={() => onSelectLayer(layer.index)}
              aria-pressed={active}
              className={`px-2.5 py-1 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                active
                  ? 'bg-white text-sky-700 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              {layer.shortLabel}
            </button>
          );
        })}
      </div>

      {/* Interactive 2D Latent Space Canvas */}
      <div className="relative w-full max-w-[500px] mx-auto aspect-square rounded-xl border border-slate-200 bg-white overflow-hidden shadow-xs">
        <canvas
          ref={canvasRef}
          data-testid="latent-space-canvas"
          onMouseMove={handleMouseMove}
          onMouseLeave={() => setHoveredIdx(null)}
          onClick={handleClick}
          className={`w-full h-full block ${
            hoveredIdx !== null ? 'cursor-pointer' : 'cursor-crosshair'
          }`}
        />

        {/* Axis labels */}
        <span className="pointer-events-none absolute bottom-1.5 right-2.5 text-[11px] font-mono text-slate-600/90 bg-white/85 px-1.5 py-0.5 rounded">
          {projection.axisLabels[0]}
        </span>
        <span className="pointer-events-none absolute top-1.5 left-2.5 text-[11px] font-mono text-slate-600/90 bg-white/85 px-1.5 py-0.5 rounded">
          {projection.axisLabels[1]}
        </span>

        {/* Hyperplane caption when exact linear boundary is visible */}
        {projection.decisionLine && morph > 0.5 && (
          <span className="pointer-events-none absolute top-1.5 right-2.5 text-[11px] font-mono text-slate-700 bg-white/85 px-1.5 py-0.5 rounded">
            {activeLayerMeta.isOutput ? 'z = 0 threshold' : 'w·h + b = 0'}
          </span>
        )}

        {/* Point hover coordinates readout */}
        {hoveredPoint && (
          <div className="pointer-events-none absolute bottom-2 left-2.5 px-2 py-1 rounded bg-white/95 border border-slate-200 text-[11px] font-mono tabular-nums text-slate-700">
            In ({hoveredPoint.origX.toFixed(2)}, {hoveredPoint.origY.toFixed(2)}) →
            Latent ({hoveredPoint.rawX.toFixed(2)}, {hoveredPoint.rawY.toFixed(2)}) · ŷ{' '}
            {hoveredPoint.prob.toFixed(2)}
          </div>
        )}
      </div>

      {/* Unboxed Metadata & Morph Control */}
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-600">
        <div className="flex items-center gap-2 font-mono text-[11px] tabular-nums">
          <span>
            {activeLayerMeta.dim}D
            {activeLayerMeta.dim > 2 ? ' → 2D' : ''}
          </span>
          {activeLayerMeta.dim > 2 && (
            <>
              <span className="text-slate-300" aria-hidden="true">·</span>
              <span>{varPct}% variance</span>
            </>
          )}
        </div>
        <div className="flex items-center gap-3">
          <span className="inline-flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-full bg-sky-600 inline-block" aria-hidden="true" />
            <span>Class A</span>
          </span>
          <span className="text-slate-300" aria-hidden="true">·</span>
          <span className="inline-flex items-center gap-1.5">
            <span
              className="w-2.5 h-2.5 bg-amber-600 inline-block rotate-45"
              aria-hidden="true"
            />
            <span>Class B</span>
          </span>
        </div>
      </div>

      {/* Space Morph Slider + Animate Fold */}
      {!activeLayerMeta.isInput && (
        <div className="pt-2.5 border-t border-slate-200 flex items-center gap-3">
          <label className="flex-1 flex flex-col gap-1">
            <div className="flex items-center justify-between text-xs">
              <span className="font-medium text-slate-700">
                Morph: Input → {activeLayerMeta.shortLabel}
              </span>
              <span className="font-mono tabular-nums text-slate-900">
                {Math.round(morph * 100)}%
              </span>
            </div>
            <input
              type="range"
              min={0}
              max={1}
              step={0.01}
              value={morph}
              onChange={(e) => setMorph(parseFloat(e.target.value))}
              className="lab-slider w-full"
            />
          </label>
          <button
            type="button"
            onClick={handleAnimateFold}
            disabled={isAnimatingMorph}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg border border-slate-200 bg-white text-slate-700 hover:bg-slate-50 disabled:opacity-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Play className="w-3 h-3" />
            <span>{isAnimatingMorph ? 'Folding…' : 'Animate Fold'}</span>
          </button>
        </div>
      )}

      {/* Projection Mode + Grid Toggle Strip */}
      <div className="pt-2.5 border-t border-slate-200 flex flex-wrap items-center justify-between gap-2">
        <button
          type="button"
          onClick={() => setShowGrid((v) => !v)}
          aria-pressed={showGrid}
          className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium rounded-lg border transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
            showGrid
              ? 'bg-slate-900 text-white border-slate-900'
              : 'bg-white text-slate-700 border-slate-200 hover:bg-slate-50'
          }`}
        >
          {showGrid ? (
            <Eye className="w-3.5 h-3.5" />
          ) : (
            <EyeOff className="w-3.5 h-3.5" />
          )}
          <span>Warped Grid</span>
        </button>

        {showProjectionModes && (
          <div className="flex flex-wrap items-center gap-1.5">
            <div
              role="group"
              aria-label="Latent projection method"
              className="inline-flex items-center gap-0.5 p-0.5 bg-slate-100 rounded-lg"
            >
              <button
                type="button"
                onClick={() => setProjectionMode('pca')}
                aria-pressed={projection.modeUsed === 'pca'}
                className={`px-2 py-1 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  projection.modeUsed === 'pca'
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                PCA
              </button>
              {activeLayerMeta.isLastHidden && (
                <button
                  type="button"
                  onClick={() => setProjectionMode('output-aligned')}
                  aria-pressed={projection.modeUsed === 'output-aligned'}
                  className={`px-2 py-1 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    projection.modeUsed === 'output-aligned'
                      ? 'bg-white text-sky-700 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  Output Axis
                </button>
              )}
              <button
                type="button"
                onClick={() => setProjectionMode('axes')}
                aria-pressed={projection.modeUsed === 'axes'}
                className={`px-2 py-1 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  projection.modeUsed === 'axes'
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                Neuron Pair
              </button>
            </div>

            {projection.modeUsed === 'axes' && (
              <div className="inline-flex items-center gap-1 text-xs font-mono">
                <select
                  aria-label="X-axis neuron"
                  value={clampedAxisX}
                  onChange={(e) => setAxisX(Number(e.target.value))}
                  className="px-1.5 py-1 rounded border border-slate-200 bg-white text-slate-700 text-xs cursor-pointer"
                >
                  {Array.from({ length: activeLayerMeta.dim }, (_, idx) => (
                    <option key={idx} value={idx}>
                      X: h{idx + 1}
                    </option>
                  ))}
                </select>
                <select
                  aria-label="Y-axis neuron"
                  value={clampedAxisY}
                  onChange={(e) => setAxisY(Number(e.target.value))}
                  className="px-1.5 py-1 rounded border border-slate-200 bg-white text-slate-700 text-xs cursor-pointer"
                >
                  {Array.from({ length: activeLayerMeta.dim }, (_, idx) => (
                    <option key={idx} value={idx}>
                      Y: h{idx + 1}
                    </option>
                  ))}
                </select>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
};
