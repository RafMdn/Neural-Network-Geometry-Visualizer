import React, { useEffect, useRef, useState } from 'react';
import type { DataPoint } from '../nn/datasets';
import {
  computeHalfPlaneLine,
  evaluateFieldGrid,
  forwardSample,
  type NetworkModel,
} from '../nn/network';
import {
  findNearestDataPoint,
  formatSelectedPointShortLabel,
  selectPointFromPlaneClick,
  type SelectedPoint,
} from '../nn/pointSelection';

export interface InspectedNeuron {
  layerIndex: number;
  neuronIndex: number;
}

interface DecisionPlaneCanvasProps {
  network: NetworkModel;
  data: DataPoint[];
  renderTick: number;
  inspectedNeuron: InspectedNeuron | null;
  showHalfPlanes: boolean;
  addPointMode: 'none' | 0 | 1;
  selectedPoint: SelectedPoint;
  onSelectPoint: (pt: SelectedPoint) => void;
  onAddPoint: (x: number, y: number, label: 0 | 1) => void;
  onResetInspection: () => void;
}

const BOUND = 1.05;
const FIELD_RES = 112; // Crisp smooth resolution, ~12.5k evals (<2ms)

// Diverging scientific color ramp:
// 0.0 -> Azure (#0284C7), 0.5 -> Clean Off-White (#F8FAFC), 1.0 -> Amber (#D97706)
function sampleColorRamp(t: number): [number, number, number] {
  const clamped = Math.max(0, Math.min(1, t));
  if (clamped < 0.5) {
    const u = clamped * 2; // 0..1 from Azure to Off-White
    const r = Math.round(14 + (248 - 14) * u);
    const g = Math.round(135 + (250 - 135) * u);
    const b = Math.round(201 + (252 - 201) * u);
    return [r, g, b];
  } else {
    const u = (clamped - 0.5) * 2; // 0..1 from Off-White to Amber
    const r = Math.round(248 + (217 - 248) * u);
    const g = Math.round(250 + (119 - 250) * u);
    const b = Math.round(252 + (6 - 252) * u);
    return [r, g, b];
  }
}

export const DecisionPlaneCanvas: React.FC<DecisionPlaneCanvasProps> = ({
  network,
  data,
  renderTick,
  inspectedNeuron,
  showHalfPlanes,
  addPointMode,
  selectedPoint,
  onSelectPoint,
  onAddPoint,
  onResetInspection,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const offscreenRef = useRef<HTMLCanvasElement | null>(null);
  const [hoverProbe, setHoverProbe] = useState<{
    x: number;
    y: number;
    prob: number;
    dataIndex: number | null;
  } | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const displaySize = 460;
    if (canvas.width !== displaySize * dpr || canvas.height !== displaySize * dpr) {
      canvas.width = displaySize * dpr;
      canvas.height = displaySize * dpr;
    }

    if (!offscreenRef.current) {
      offscreenRef.current = document.createElement('canvas');
      offscreenRef.current.width = FIELD_RES;
      offscreenRef.current.height = FIELD_RES;
    }
    const offscreen = offscreenRef.current;
    const offCtx = offscreen.getContext('2d');
    if (!offCtx) return;

    const grid = evaluateFieldGrid(network, FIELD_RES, BOUND, inspectedNeuron);
    const imgData = offCtx.createImageData(FIELD_RES, FIELD_RES);
    const buf = imgData.data;

    for (let i = 0; i < grid.length; i++) {
      const [r, g, b] = sampleColorRamp(grid[i]);
      const p = i * 4;
      buf[p] = r;
      buf[p + 1] = g;
      buf[p + 2] = b;
      buf[p + 3] = 255;
    }
    offCtx.putImageData(imgData, 0, 0);

    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, displaySize, displaySize);

    // Draw smooth interpolated heatmap
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(offscreen, 0, 0, displaySize, displaySize);

    const toPxX = (x: number) => ((x + BOUND) / (2 * BOUND)) * displaySize;
    const toPxY = (y: number) => ((BOUND - y) / (2 * BOUND)) * displaySize;

    // Subtle 0.5 boundary contour highlight by checking adjacent grid cells
    ctx.fillStyle = 'rgba(15, 23, 42, 0.36)';
    const cellW = displaySize / (FIELD_RES - 1);
    const dotSize = Math.max(2, cellW * 0.52);
    for (let r = 0; r < FIELD_RES - 1; r++) {
      for (let c = 0; c < FIELD_RES - 1; c++) {
        const v0 = grid[r * FIELD_RES + c];
        const vRight = grid[r * FIELD_RES + (c + 1)];
        const vDown = grid[(r + 1) * FIELD_RES + c];
        if ((v0 - 0.5) * (vRight - 0.5) <= 0 || (v0 - 0.5) * (vDown - 0.5) <= 0) {
          ctx.fillRect(c * cellW, r * cellW, dotSize, dotSize);
        }
      }
    }

    // Subtle coordinate grid lines (x = 0, y = 0)
    ctx.strokeStyle = 'rgba(15, 23, 42, 0.14)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(toPxX(0), 0);
    ctx.lineTo(toPxX(0), displaySize);
    ctx.moveTo(0, toPxY(0));
    ctx.lineTo(displaySize, toPxY(0));
    ctx.stroke();

    // Draw Layer 1 half-plane split lines if enabled or if inspecting Layer 1
    const isInspectingL1 = inspectedNeuron && inspectedNeuron.layerIndex === 0;
    if ((showHalfPlanes || isInspectingL1) && network.layers.length > 0) {
      const l1 = network.layers[0];
      for (let n = 0; n < l1.outSize; n++) {
        const w1 = l1.weights[n * 2 + 0];
        const w2 = l1.weights[n * 2 + 1];
        const b = l1.biases[n];
        const seg = computeHalfPlaneLine(w1, w2, b, BOUND);
        if (!seg) continue;

        const isFocused = isInspectingL1 && inspectedNeuron?.neuronIndex === n;
        ctx.save();
        ctx.beginPath();
        ctx.moveTo(toPxX(seg.x1), toPxY(seg.y1));
        ctx.lineTo(toPxX(seg.x2), toPxY(seg.y2));
        if (isFocused) {
          ctx.strokeStyle = '#0f172a';
          ctx.lineWidth = 2.4;
          ctx.setLineDash([]);
        } else {
          ctx.strokeStyle = 'rgba(15, 23, 42, 0.45)';
          ctx.lineWidth = 1.25;
          ctx.setLineDash([5, 4]);
        }
        ctx.stroke();
        ctx.restore();
      }
    }

    // Draw data points with dual encoding: Class 0 = Azure Circle, Class 1 = Amber Diamond
    const dimPoints = inspectedNeuron !== null;
    for (let i = 0; i < data.length; i++) {
      if (selectedPoint.dataIndex === i) continue; // Drawn prominently on top below
      const pt = data[i];
      const px = toPxX(pt.x);
      const py = toPxY(pt.y);
      const isHovered = hoverProbe?.dataIndex === i;

      ctx.save();
      ctx.globalAlpha = isHovered ? 1 : dimPoints ? 0.62 : 0.96;

      if (pt.label === 0) {
        ctx.beginPath();
        ctx.arc(px, py, isHovered ? 5.6 : 4.4, 0, Math.PI * 2);
        ctx.fillStyle = '#0284c7';
        ctx.fill();
        ctx.lineWidth = isHovered ? 2 : 1.5;
        ctx.strokeStyle = isHovered ? '#0f172a' : '#ffffff';
        ctx.stroke();
      } else {
        const r = isHovered ? 6.4 : 5.2;
        ctx.beginPath();
        ctx.moveTo(px, py - r);
        ctx.lineTo(px + r, py);
        ctx.lineTo(px, py + r);
        ctx.lineTo(px - r, py);
        ctx.closePath();
        ctx.fillStyle = '#d97706';
        ctx.fill();
        ctx.lineWidth = isHovered ? 2 : 1.5;
        ctx.strokeStyle = isHovered ? '#0f172a' : '#ffffff';
        ctx.stroke();
      }
      ctx.restore();
    }

    // Draw unmistakable Selected Point marker synced with Neuron Inspector, 3D Surface & Latent Space
    {
      const px = toPxX(selectedPoint.x);
      const py = toPxY(selectedPoint.y);

      ctx.save();

      // Subtle dashed axis guide lines connecting the selected point to the x1 and x2 edges
      ctx.strokeStyle = 'rgba(15, 23, 42, 0.28)';
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(px, py + 11);
      ctx.lineTo(px, displaySize);
      ctx.moveTo(0, py);
      ctx.lineTo(px - 11, py);
      ctx.stroke();
      ctx.setLineDash([]);

      // White outer halo for strong legibility on both dark and light regions
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.96)';
      ctx.lineWidth = 4.2;
      ctx.beginPath();
      ctx.arc(px, py, 10.5, 0, Math.PI * 2);
      ctx.stroke();

      // High-contrast slate target ring & crosshair ticks
      ctx.strokeStyle = '#0f172a';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(px, py, 10.5, 0, Math.PI * 2);
      ctx.moveTo(px - 15.5, py);
      ctx.lineTo(px - 8, py);
      ctx.moveTo(px + 8, py);
      ctx.lineTo(px + 15.5, py);
      ctx.moveTo(px, py - 15.5);
      ctx.lineTo(px, py - 8);
      ctx.moveTo(px, py + 8);
      ctx.lineTo(px, py + 15.5);
      ctx.stroke();

      // Render enlarged selected dot inside target ring
      if (selectedPoint.dataIndex !== null && selectedPoint.trueLabel !== null) {
        if (selectedPoint.trueLabel === 0) {
          ctx.beginPath();
          ctx.arc(px, py, 6, 0, Math.PI * 2);
          ctx.fillStyle = '#0284c7';
          ctx.fill();
          ctx.lineWidth = 2;
          ctx.strokeStyle = '#ffffff';
          ctx.stroke();
        } else {
          const r = 7;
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
      } else {
        ctx.beginPath();
        ctx.arc(px, py, 4.2, 0, Math.PI * 2);
        ctx.fillStyle = '#0f172a';
        ctx.fill();
        ctx.lineWidth = 1.8;
        ctx.strokeStyle = '#ffffff';
        ctx.stroke();
      }

      // Floating callout pill showing selected point label & coordinates
      const shortLabel = formatSelectedPointShortLabel(selectedPoint);
      const tagText = `${shortLabel} (${selectedPoint.x.toFixed(2)}, ${selectedPoint.y.toFixed(2)})`;
      ctx.font = '600 10.5px ui-monospace, SFMono-Regular, Menlo, monospace';
      const padX = 6;
      const boxW = ctx.measureText(tagText).width + padX * 2;
      const boxH = 19;

      // Auto-place callout so it never clips outside canvas bounds
      const preferRight = px + 16 + boxW < displaySize - 8;
      const boxX = preferRight
        ? Math.min(displaySize - boxW - 8, px + 14)
        : Math.max(8, px - 14 - boxW);
      const boxY =
        py - boxH - 10 > 24
          ? py - boxH - 8
          : Math.min(displaySize - boxH - 26, py + 12);

      ctx.fillStyle = 'rgba(15, 23, 42, 0.92)';
      ctx.beginPath();
      ctx.roundRect(boxX, boxY, boxW, boxH, 5);
      ctx.fill();

      ctx.fillStyle = '#ffffff';
      ctx.textBaseline = 'middle';
      ctx.fillText(tagText, boxX + padX, boxY + boxH / 2 + 0.5);
      ctx.restore();
    }

    ctx.restore();
  }, [
    network,
    data,
    renderTick,
    inspectedNeuron,
    showHalfPlanes,
    selectedPoint.x,
    selectedPoint.y,
    selectedPoint.dataIndex,
    selectedPoint.trueLabel,
    hoverProbe?.dataIndex,
  ]);

  const clientToDomain = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return null;
    const rect = canvas.getBoundingClientRect();
    const nx = (e.clientX - rect.left) / rect.width;
    const ny = (e.clientY - rect.top) / rect.height;
    const x = -BOUND + nx * (2 * BOUND);
    const y = BOUND - ny * (2 * BOUND);
    return { x, y };
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const pt = clientToDomain(e);
    if (!pt) return;
    const nearest =
      addPointMode === 'none' ? findNearestDataPoint(data, pt.x, pt.y) : null;
    const evalX = nearest ? nearest.point.x : pt.x;
    const evalY = nearest ? nearest.point.y : pt.y;
    const cache = forwardSample(network, evalX, evalY);
    const targetLayer = inspectedNeuron
      ? inspectedNeuron.layerIndex
      : network.layers.length - 1;
    const targetNeuron = inspectedNeuron ? inspectedNeuron.neuronIndex : 0;
    const val = cache.activations[targetLayer + 1]?.[targetNeuron] ?? cache.outputProb;
    setHoverProbe({
      x: evalX,
      y: evalY,
      prob: val,
      dataIndex: nearest ? nearest.index : null,
    });
  };

  const handleClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const pt = clientToDomain(e);
    if (!pt) return;
    if (addPointMode === 'none') {
      onSelectPoint(selectPointFromPlaneClick(data, pt.x, pt.y));
      return;
    }
    onAddPoint(pt.x, pt.y, addPointMode);
  };

  const isOutputView = inspectedNeuron === null;
  const layerLabel = inspectedNeuron
    ? inspectedNeuron.layerIndex === network.layers.length - 1
      ? 'Output Neuron'
      : `Hidden Layer ${inspectedNeuron.layerIndex + 1} · Neuron ${inspectedNeuron.neuronIndex + 1}`
    : 'Final Output Boundary';

  const layerRoleHint = inspectedNeuron
    ? inspectedNeuron.layerIndex === 0
      ? 'Splits the plane along one straight half-plane line'
      : inspectedNeuron.layerIndex === network.layers.length - 1
        ? 'Combines earlier regions into the final classification'
        : 'Combines previous layer cuts into a bounded region'
    : 'Combined output of all layers across the 2D input plane';

  return (
    <div
      className="flex flex-col gap-3"
      data-selected-point-index={selectedPoint.dataIndex ?? 'custom'}
      data-selected-point-coords={`${selectedPoint.x.toFixed(2)},${selectedPoint.y.toFixed(2)}`}
    >
      <div className="flex items-center justify-between gap-2 min-h-[32px]">
        <div className="min-w-0">
          <div className="flex items-center gap-2 text-sm font-semibold text-slate-900">
            <span className="truncate">{layerLabel}</span>
          </div>
          <p className="text-xs text-slate-500 truncate">{layerRoleHint}</p>
        </div>
        {!isOutputView && (
          <button
            type="button"
            onClick={onResetInspection}
            className="px-2.5 py-1 text-xs font-medium text-sky-700 bg-sky-50 border border-sky-200 rounded-md hover:bg-sky-100 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            Back to Output
          </button>
        )}
      </div>

      <div className="relative w-full max-w-[500px] mx-auto aspect-square rounded-xl border border-slate-200 bg-white overflow-hidden shadow-xs">
        <canvas
          ref={canvasRef}
          data-testid="decision-plane-canvas"
          onMouseMove={handleMouseMove}
          onMouseLeave={() => setHoverProbe(null)}
          onClick={handleClick}
          className={`w-full h-full block ${
            hoverProbe?.dataIndex !== null && hoverProbe !== null
              ? 'cursor-pointer'
              : 'cursor-crosshair'
          }`}
        />

        {/* Subtle axis edge markers */}
        <span className="pointer-events-none absolute bottom-1.5 right-2.5 text-[11px] font-mono text-slate-600/80 bg-white/75 px-1 rounded">
          x₁
        </span>
        <span className="pointer-events-none absolute top-1.5 left-2.5 text-[11px] font-mono text-slate-600/80 bg-white/75 px-1 rounded">
          x₂
        </span>

        {/* Live hover readout (does not overwrite the selected point) */}
        {hoverProbe && (
          <div className="pointer-events-none absolute bottom-2 left-2.5 px-2 py-1 rounded bg-white/95 border border-slate-200 text-[11px] font-mono tabular-nums text-slate-700">
            {hoverProbe.dataIndex !== null ? `#${hoverProbe.dataIndex + 1} · ` : ''}
            ({hoverProbe.x.toFixed(2)}, {hoverProbe.y.toFixed(2)}) · val{' '}
            {hoverProbe.prob.toFixed(2)}
          </div>
        )}
      </div>

      {/* Clean unboxed legend & coordinate note */}
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-600">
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
        <span className="font-mono text-[11px] text-slate-500">
          Domain [-1, +1]² ·{' '}
          {addPointMode === 'none' ? 'Click any point to select' : 'Click to add point'}
        </span>
      </div>
    </div>
  );
};
