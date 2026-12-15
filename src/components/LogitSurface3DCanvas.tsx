import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Layers, RotateCw, ZoomIn, ZoomOut } from 'lucide-react';
import type { DataPoint } from '../nn/datasets';
import { forwardSample, type NetworkModel } from '../nn/network';
import {
  CAMERA_PRESETS_3D,
  DEFAULT_CAMERA_3D,
  buildSortedSurfaceQuads,
  evaluateDataPointLogits,
  evaluateLogitSurface,
  projectPoint3D,
  type Camera3D,
} from '../nn/surface3d';
import {
  findNearestProjectedIndex,
  formatSelectedPointShortLabel,
  selectDatasetPoint,
  type SelectedPoint,
} from '../nn/pointSelection';
import type { InspectedNeuron } from './DecisionPlaneCanvas';

interface LogitSurface3DCanvasProps {
  network: NetworkModel;
  data: DataPoint[];
  renderTick: number;
  inspectedNeuron: InspectedNeuron | null;
  selectedPoint: SelectedPoint;
  onSelectPoint: (pt: SelectedPoint) => void;
  onResetInspection: () => void;
}

const CANVAS_SIZE = 460;
const SURFACE_RES = 32;
const BOUND = 1.05;

// Diverging Azure (#0284C7) <-> Off-White (#F8FAFC) <-> Amber (#D97706) modulated by 3D shading
function sampleShadedSurfaceColor(
  t: number,
  shade: number
): string {
  const clamped = Math.max(0, Math.min(1, t));
  let r: number;
  let g: number;
  let b: number;

  if (clamped < 0.5) {
    const u = clamped * 2;
    r = 14 + (246 - 14) * u;
    g = 135 + (248 - 135) * u;
    b = 201 + (252 - 201) * u;
  } else {
    const u = (clamped - 0.5) * 2;
    r = 246 + (217 - 246) * u;
    g = 248 + (119 - 248) * u;
    b = 252 + (6 - 252) * u;
  }

  const cr = Math.max(0, Math.min(255, Math.round(r * shade)));
  const cg = Math.max(0, Math.min(255, Math.round(g * shade)));
  const cb = Math.max(0, Math.min(255, Math.round(b * shade)));
  return `rgb(${cr}, ${cg}, ${cb})`;
}

export const LogitSurface3DCanvas: React.FC<LogitSurface3DCanvasProps> = ({
  network,
  data,
  renderTick,
  inspectedNeuron,
  selectedPoint,
  onSelectPoint,
  onResetInspection,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [camera, setCamera] = useState<Camera3D>(DEFAULT_CAMERA_3D);
  const [heightMode, setHeightMode] = useState<'logit' | 'activation'>('logit');
  const [showZeroPlane, setShowZeroPlane] = useState<boolean>(true);
  const [showPoints, setShowPoints] = useState<boolean>(true);
  const [showMesh, setShowMesh] = useState<boolean>(true);
  const [autoSpin, setAutoSpin] = useState<boolean>(false);

  const projectedDataRef = useRef<Array<{ x: number; y: number }>>([]);

  const dragRef = useRef<{
    active: boolean;
    pointerId: number;
    startX: number;
    startY: number;
    lastX: number;
    lastY: number;
    moved: number;
  }>({ active: false, pointerId: -1, startX: 0, startY: 0, lastX: 0, lastY: 0, moved: 0 });

  // Gentle auto-orbit animation (respects reduced motion)
  useEffect(() => {
    if (!autoSpin) return;
    const prefersReduced =
      typeof window !== 'undefined' &&
      window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
    if (prefersReduced) {
      setAutoSpin(false);
      return;
    }

    let rafId = 0;
    let lastTime = performance.now();
    const tick = (now: number) => {
      const dt = Math.min(0.05, (now - lastTime) / 1000);
      lastTime = now;
      if (!dragRef.current.active) {
        setCamera((prev) => ({
          ...prev,
          yaw: prev.yaw + dt * 0.42,
        }));
      }
      rafId = requestAnimationFrame(tick);
    };
    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [autoSpin]);

  const surface = useMemo(
    () => evaluateLogitSurface(network, SURFACE_RES, BOUND, inspectedNeuron),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [network, renderTick, inspectedNeuron]
  );

  const data3D = useMemo(
    () => evaluateDataPointLogits(network, data, inspectedNeuron),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [network, data, renderTick, inspectedNeuron]
  );

  // Render 3D perspective surface canvas
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (canvas.width !== CANVAS_SIZE * dpr || canvas.height !== CANVAS_SIZE * dpr) {
      canvas.width = CANVAS_SIZE * dpr;
      canvas.height = CANVAS_SIZE * dpr;
    }

    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.fillStyle = '#f8fafc';
    ctx.fillRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);

    const proj = (x: number, y: number, zNorm: number) =>
      projectPoint3D(x, y, zNorm, camera, CANVAS_SIZE, CANVAS_SIZE);

    // 1. Draw 3D Bounding Box back floor & subtle corner pillars
    const cornersBottom = [
      proj(-1, -1, -1),
      proj(1, -1, -1),
      proj(1, 1, -1),
      proj(-1, 1, -1),
    ];
    const cornersTop = [
      proj(-1, -1, 1),
      proj(1, -1, 1),
      proj(1, 1, 1),
      proj(-1, 1, 1),
    ];

    // Subtle floor grid at z = -1
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.28)';
    ctx.lineWidth = 1;
    for (let i = -1; i <= 1; i += 0.5) {
      const a1 = proj(i, -1, -1);
      const a2 = proj(i, 1, -1);
      const b1 = proj(-1, i, -1);
      const b2 = proj(1, i, -1);
      ctx.beginPath();
      ctx.moveTo(a1.sx, a1.sy);
      ctx.lineTo(a2.sx, a2.sy);
      ctx.moveTo(b1.sx, b1.sy);
      ctx.lineTo(b2.sx, b2.sy);
      ctx.stroke();
    }

    // Bounding box vertical corner pillars
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.35)';
    ctx.lineWidth = 1;
    for (let i = 0; i < 4; i++) {
      ctx.beginPath();
      ctx.moveTo(cornersBottom[i].sx, cornersBottom[i].sy);
      ctx.lineTo(cornersTop[i].sx, cornersTop[i].sy);
      ctx.stroke();
    }

    // Top ceiling faint outline
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.22)';
    ctx.beginPath();
    ctx.moveTo(cornersTop[0].sx, cornersTop[0].sy);
    for (let i = 1; i < 4; i++) {
      ctx.lineTo(cornersTop[i].sx, cornersTop[i].sy);
    }
    ctx.closePath();
    ctx.stroke();

    // 2. Translucent z = 0 (or σ(z) = 0.5) horizontal decision threshold plane
    const zeroPlaneCorners = [
      proj(-1, -1, 0),
      proj(1, -1, 0),
      proj(1, 1, 0),
      proj(-1, 1, 0),
    ];
    if (showZeroPlane) {
      ctx.save();
      ctx.fillStyle = 'rgba(15, 23, 42, 0.045)';
      ctx.beginPath();
      ctx.moveTo(zeroPlaneCorners[0].sx, zeroPlaneCorners[0].sy);
      for (let i = 1; i < 4; i++) {
        ctx.lineTo(zeroPlaneCorners[i].sx, zeroPlaneCorners[i].sy);
      }
      ctx.closePath();
      ctx.fill();

      // Subtle axes x1=0, x2=0 on z=0 plane
      ctx.strokeStyle = 'rgba(15, 23, 42, 0.16)';
      ctx.lineWidth = 1;
      const zx1 = proj(-1, 0, 0);
      const zx2 = proj(1, 0, 0);
      const zy1 = proj(0, -1, 0);
      const zy2 = proj(0, 1, 0);
      ctx.beginPath();
      ctx.moveTo(zx1.sx, zx1.sy);
      ctx.lineTo(zx2.sx, zx2.sy);
      ctx.moveTo(zy1.sx, zy1.sy);
      ctx.lineTo(zy2.sx, zy2.sy);
      ctx.stroke();

      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = 'rgba(15, 23, 42, 0.34)';
      ctx.lineWidth = 1.1;
      ctx.beginPath();
      ctx.moveTo(zeroPlaneCorners[0].sx, zeroPlaneCorners[0].sy);
      for (let i = 1; i < 4; i++) {
        ctx.lineTo(zeroPlaneCorners[i].sx, zeroPlaneCorners[i].sy);
      }
      ctx.closePath();
      ctx.stroke();
      ctx.restore();
    }

    // 3. Render back-to-front depth-sorted 3D surface quads
    const quads = buildSortedSurfaceQuads(
      surface,
      camera,
      CANVAS_SIZE,
      CANVAS_SIZE,
      heightMode
    );

    const invZ = 1 / surface.zLimit;
    for (let i = 0; i < quads.length; i++) {
      const q = quads[i];
      // Color ramp centered at z = 0 (t = 0.5)
      const colorT =
        heightMode === 'logit'
          ? 0.5 + 0.5 * Math.tanh(q.avgLogit / Math.max(1.5, surface.zLimit * 0.42))
          : surface.isOutputLayer
            ? q.avgActivation
            : 0.5 + 0.5 * Math.max(-1, Math.min(1, q.avgActivation));

      ctx.beginPath();
      ctx.moveTo(q.p00.sx, q.p00.sy);
      ctx.lineTo(q.p10.sx, q.p10.sy);
      ctx.lineTo(q.p11.sx, q.p11.sy);
      ctx.lineTo(q.p01.sx, q.p01.sy);
      ctx.closePath();

      ctx.fillStyle = sampleShadedSurfaceColor(colorT, q.shade);
      ctx.fill();

      if (showMesh) {
        ctx.strokeStyle = 'rgba(15, 23, 42, 0.11)';
        ctx.lineWidth = 0.65;
        ctx.stroke();
      } else {
        // Tiny stroke prevents hairline anti-alias seams between adjacent quads
        ctx.strokeStyle = ctx.fillStyle;
        ctx.lineWidth = 0.5;
        ctx.stroke();
      }

      // Crisp z = 0 decision boundary contour directly on the 3D surface
      if (q.zeroCrossingSegment) {
        const [c0, c1] = q.zeroCrossingSegment;
        ctx.beginPath();
        ctx.moveTo(c0.sx, c0.sy);
        ctx.lineTo(c1.sx, c1.sy);
        ctx.strokeStyle = '#0f172a';
        ctx.lineWidth = 2.0;
        ctx.stroke();
      }
    }

    // 4. Elevated Data Points + vertical stems to z = 0 plane
    const screenLookup: Array<{ x: number; y: number }> = [];
    if (showPoints && data3D.length > 0) {
      const invBound = 1 / BOUND;
      const projectedPts = data3D.map((pt, idx) => {
        const nx = Math.max(-1, Math.min(1, pt.x * invBound));
        const ny = Math.max(-1, Math.min(1, pt.y * invBound));
        const zNorm =
          heightMode === 'logit'
            ? Math.max(-1.05, Math.min(1.05, pt.logit * invZ))
            : surface.isOutputLayer
              ? (pt.activation - 0.5) * 1.7
              : Math.max(-1, Math.min(1, pt.activation)) * 0.85;
        const base = proj(nx, ny, 0);
        const top = proj(nx, ny, zNorm);
        screenLookup[idx] = { x: top.sx, y: top.sy };
        return { pt, base, top };
      });
      projectedDataRef.current = screenLookup;

      projectedPts.sort((a, b) => a.top.depth - b.top.depth);

      for (let i = 0; i < projectedPts.length; i++) {
        const { pt, base, top } = projectedPts[i];
        // Subtle vertical stem showing elevation from z = 0
        ctx.strokeStyle =
          pt.label === 0
            ? 'rgba(2, 132, 199, 0.34)'
            : 'rgba(217, 119, 6, 0.34)';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(base.sx, base.sy);
        ctx.lineTo(top.sx, top.sy);
        ctx.stroke();

        // Point marker at exact 3D elevation
        if (pt.label === 0) {
          ctx.beginPath();
          ctx.arc(top.sx, top.sy, 3.3, 0, Math.PI * 2);
          ctx.fillStyle = '#0284c7';
          ctx.fill();
          ctx.lineWidth = 1.2;
          ctx.strokeStyle = '#ffffff';
          ctx.stroke();
        } else {
          const r = 4.0;
          ctx.beginPath();
          ctx.moveTo(top.sx, top.sy - r);
          ctx.lineTo(top.sx + r, top.sy);
          ctx.lineTo(top.sx, top.sy + r);
          ctx.lineTo(top.sx - r, top.sy);
          ctx.closePath();
          ctx.fillStyle = '#d97706';
          ctx.fill();
          ctx.lineWidth = 1.2;
          ctx.strokeStyle = '#ffffff';
          ctx.stroke();
        }
      }
    }

    // 5. Live Selected Point Needle synced with Decision Plane, Latent Space & Neuron Inspector
    {
      const lastLayerIdx = Math.max(0, network.layers.length - 1);
      const targetLayer = inspectedNeuron
        ? Math.min(inspectedNeuron.layerIndex, lastLayerIdx)
        : lastLayerIdx;
      const targetNeuron = inspectedNeuron ? inspectedNeuron.neuronIndex : 0;
      const cache = forwardSample(network, selectedPoint.x, selectedPoint.y);
      const probeLogit = cache.preActivations[targetLayer]?.[targetNeuron] ?? 0;
      const probeAct =
        cache.activations[targetLayer + 1]?.[targetNeuron] ?? cache.outputProb;

      const nx = Math.max(-1, Math.min(1, selectedPoint.x / BOUND));
      const ny = Math.max(-1, Math.min(1, selectedPoint.y / BOUND));
      const zNorm =
        heightMode === 'logit'
          ? Math.max(-1.05, Math.min(1.05, probeLogit * invZ))
          : surface.isOutputLayer
            ? (probeAct - 0.5) * 1.7
            : Math.max(-1, Math.min(1, probeAct)) * 0.85;

      const base = proj(nx, ny, 0);
      const top = proj(nx, ny, zNorm);

      ctx.save();
      // Vertical needle from z=0 to surface height
      ctx.strokeStyle = '#0f172a';
      ctx.lineWidth = 1.8;
      ctx.setLineDash([3, 2]);
      ctx.beginPath();
      ctx.moveTo(base.sx, base.sy);
      ctx.lineTo(top.sx, top.sy);
      ctx.stroke();
      ctx.setLineDash([]);

      // Base ring on z=0
      ctx.beginPath();
      ctx.arc(base.sx, base.sy, 3.5, 0, Math.PI * 2);
      ctx.strokeStyle = '#0f172a';
      ctx.lineWidth = 1.4;
      ctx.stroke();

      // Elevated surface marker
      ctx.beginPath();
      ctx.arc(top.sx, top.sy, 6.2, 0, Math.PI * 2);
      ctx.fillStyle =
        selectedPoint.trueLabel === 0
          ? '#0284c7'
          : selectedPoint.trueLabel === 1
            ? '#d97706'
            : '#0f172a';
      ctx.fill();
      ctx.lineWidth = 2.2;
      ctx.strokeStyle = '#ffffff';
      ctx.stroke();

      ctx.beginPath();
      ctx.arc(top.sx, top.sy, 8.2, 0, Math.PI * 2);
      ctx.strokeStyle = '#0f172a';
      ctx.lineWidth = 1.6;
      ctx.stroke();

      // Clean floating logit tag with selected point index
      const valTag =
        heightMode === 'logit'
          ? `z = ${probeLogit >= 0 ? '+' : ''}${probeLogit.toFixed(2)}`
          : surface.isOutputLayer
            ? `ŷ = ${probeAct.toFixed(2)}`
            : `a = ${probeAct.toFixed(2)}`;
      const prefix =
        selectedPoint.dataIndex !== null
          ? `${formatSelectedPointShortLabel(selectedPoint)} · `
          : '';
      const tag = `${prefix}${valTag}`;
      ctx.font = '600 11px ui-monospace, SFMono-Regular, Menlo, monospace';
      const tw = ctx.measureText(tag).width + 10;
      const tx = Math.max(8, Math.min(CANVAS_SIZE - tw - 8, top.sx + 10));
      const ty = Math.max(18, Math.min(CANVAS_SIZE - 10, top.sy - 9));
      ctx.fillStyle = 'rgba(15, 23, 42, 0.92)';
      ctx.beginPath();
      ctx.roundRect(tx, ty - 13, tw, 18, 4);
      ctx.fill();
      ctx.fillStyle = '#ffffff';
      ctx.fillText(tag, tx + 5, ty);
      ctx.restore();
    }

    // 6. Crisp 3D Axis Labels (pick leftmost vertical pillar for Z ticks)
    let leftCornerIdx = 0;
    for (let i = 1; i < 4; i++) {
      if (cornersBottom[i].sx < cornersBottom[leftCornerIdx].sx) {
        leftCornerIdx = i;
      }
    }
    const zBot = cornersBottom[leftCornerIdx];
    const zMid = zeroPlaneCorners[leftCornerIdx];
    const zTop = cornersTop[leftCornerIdx];

    ctx.font = '500 10.5px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.fillStyle = '#475569';
    ctx.textAlign = 'right';
    const topTickLabel =
      heightMode === 'logit'
        ? `+${surface.zLimit.toFixed(1)}`
        : surface.isOutputLayer
          ? '1.0'
          : '+1.0';
    const midTickLabel =
      heightMode === 'logit' ? '0' : surface.isOutputLayer ? '0.5' : '0';
    const botTickLabel =
      heightMode === 'logit'
        ? `-${surface.zLimit.toFixed(1)}`
        : surface.isOutputLayer
          ? '0.0'
          : '-1.0';

    ctx.fillText(topTickLabel, Math.max(30, zTop.sx - 6), zTop.sy + 3);
    ctx.fillText(midTickLabel, Math.max(30, zMid.sx - 6), zMid.sy + 3);
    ctx.fillText(botTickLabel, Math.max(30, zBot.sx - 6), zBot.sy + 3);

    // Z-axis title above the leftmost pillar
    ctx.font = '600 11px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.fillStyle = '#0f172a';
    ctx.textAlign = 'left';
    ctx.fillText(
      heightMode === 'logit'
        ? 'Z: logit z'
        : surface.isOutputLayer
          ? 'Z: prob σ(z)'
          : 'Z: act f(z)',
      Math.max(10, zTop.sx - 12),
      Math.max(16, zTop.sy - 12)
    );

    // X1 and X2 floor edge labels
    const x1Mid = proj(0, -1.16, -1);
    const x2Mid = proj(1.16, 0, -1);
    ctx.font = '600 11px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.fillStyle = '#475569';
    ctx.textAlign = 'center';
    ctx.fillText('x₁', x1Mid.sx, x1Mid.sy + 4);
    ctx.fillText('x₂', x2Mid.sx, x2Mid.sy + 4);

    ctx.restore();
  }, [
    surface,
    data3D,
    camera,
    heightMode,
    showZeroPlane,
    showPoints,
    showMesh,
    network,
    inspectedNeuron,
    selectedPoint.x,
    selectedPoint.y,
    selectedPoint.dataIndex,
    selectedPoint.trueLabel,
  ]);

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    e.currentTarget.setPointerCapture(e.pointerId);
    setAutoSpin(false);
    dragRef.current = {
      active: true,
      pointerId: e.pointerId,
      startX: e.clientX,
      startY: e.clientY,
      lastX: e.clientX,
      lastY: e.clientY,
      moved: 0,
    };
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!dragRef.current.active || dragRef.current.pointerId !== e.pointerId) {
      return;
    }
    const dx = e.clientX - dragRef.current.lastX;
    const dy = e.clientY - dragRef.current.lastY;
    dragRef.current.moved += Math.hypot(dx, dy);
    dragRef.current.lastX = e.clientX;
    dragRef.current.lastY = e.clientY;

    setCamera((prev) => ({
      ...prev,
      yaw: prev.yaw + dx * 0.011,
      pitch: Math.max(0.08, Math.min(1.52, prev.pitch + dy * 0.009)),
    }));
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (dragRef.current.pointerId === e.pointerId) {
      const wasClick = dragRef.current.moved < 5;
      dragRef.current.active = false;
      try {
        e.currentTarget.releasePointerCapture(e.pointerId);
      } catch {
        // Ignore if already released
      }

      if (wasClick && showPoints && canvasRef.current) {
        const rect = canvasRef.current.getBoundingClientRect();
        const cx = ((e.clientX - rect.left) / rect.width) * CANVAS_SIZE;
        const cy = ((e.clientY - rect.top) / rect.height) * CANVAS_SIZE;
        const hitIdx = findNearestProjectedIndex(
          projectedDataRef.current,
          cx,
          cy,
          16
        );
        if (hitIdx !== null) {
          const next = selectDatasetPoint(data, hitIdx);
          if (next) onSelectPoint(next);
        }
      }
    }
  };

  const isOutputView = inspectedNeuron === null;
  const titleLabel = inspectedNeuron
    ? inspectedNeuron.layerIndex === network.layers.length - 1
      ? 'Output Logit Surface z(x₁, x₂)'
      : `Hidden Layer ${inspectedNeuron.layerIndex + 1} · Neuron ${inspectedNeuron.neuronIndex + 1}`
    : 'Output Logit Surface z(x₁, x₂)';

  const isFlatPlane = surface.planarityR2 > 0.985;
  const subtitleText =
    heightMode === 'logit'
      ? isFlatPlane
        ? 'Strictly flat tilted logit plane — intersects z = 0 along one straight line'
        : 'Elevated ridges (Class B) & valleys (Class A) piercing the z = 0 decision plane'
      : 'Post-activation surface squashed by the activation function along Z';

  return (
    <div className="flex flex-col gap-3" data-testid="surface-3d-view">
      {/* Header Row */}
      <div className="flex items-center justify-between gap-2 min-h-[32px]">
        <div className="min-w-0">
          <div className="flex items-center gap-2 text-sm font-semibold text-slate-900">
            <span className="truncate">{titleLabel}</span>
          </div>
          <p className="text-xs text-slate-500 truncate">{subtitleText}</p>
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

      {/* Interactive 3D Canvas */}
      <div className="relative w-full max-w-[500px] mx-auto aspect-square rounded-xl border border-slate-200 bg-slate-50 overflow-hidden shadow-xs select-none">
        <canvas
          ref={canvasRef}
          data-testid="surface-3d-canvas"
          data-yaw={camera.yaw.toFixed(2)}
          data-pitch={camera.pitch.toFixed(2)}
          data-height-mode={heightMode}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerCancel={handlePointerUp}
          className="w-full h-full block cursor-grab active:cursor-grabbing touch-none"
        />

        {/* Subtle interactive orbit hint & zoom controls */}
        <div className="pointer-events-none absolute top-2 left-2.5 text-[11px] font-mono text-slate-500 bg-white/85 px-1.5 py-0.5 rounded border border-slate-200/70">
          Drag to orbit
        </div>

        <div className="absolute top-2 right-2.5 flex items-center gap-1">
          <button
            type="button"
            onClick={() =>
              setCamera((c) => ({ ...c, zoom: Math.max(0.7, c.zoom - 0.14) }))
            }
            aria-label="Zoom out 3D surface"
            className="w-6 h-6 inline-flex items-center justify-center rounded bg-white/90 border border-slate-200 text-slate-600 hover:text-slate-900 hover:bg-white transition-colors cursor-pointer"
          >
            <ZoomOut className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={() =>
              setCamera((c) => ({ ...c, zoom: Math.min(1.65, c.zoom + 0.14) }))
            }
            aria-label="Zoom in 3D surface"
            className="w-6 h-6 inline-flex items-center justify-center rounded bg-white/90 border border-slate-200 text-slate-600 hover:text-slate-900 hover:bg-white transition-colors cursor-pointer"
          >
            <ZoomIn className="w-3.5 h-3.5" />
          </button>
        </div>

        {/* Bottom-left live surface geometry readout */}
        <div className="pointer-events-none absolute bottom-2 left-2.5 px-2 py-0.5 rounded bg-white/90 border border-slate-200/80 text-[11px] font-mono tabular-nums text-slate-700">
          z ∈ [{surface.minLogit.toFixed(1)}, {surface.maxLogit.toFixed(1)}] ·{' '}
          {isFlatPlane ? 'Flat plane' : 'Curved surface'}
        </div>
      </div>

      {/* Unboxed Legend & Z-Axis Range */}
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-600">
        <div className="flex items-center gap-3">
          <span className="inline-flex items-center gap-1.5">
            <span
              className="w-2.5 h-2.5 rounded-full bg-sky-600 inline-block"
              aria-hidden="true"
            />
            <span>Class A (z &lt; 0)</span>
          </span>
          <span className="text-slate-300" aria-hidden="true">·</span>
          <span className="inline-flex items-center gap-1.5">
            <span
              className="w-2.5 h-2.5 bg-amber-600 inline-block rotate-45"
              aria-hidden="true"
            />
            <span>Class B (z &gt; 0)</span>
          </span>
        </div>
        <span className="font-mono text-[11px] text-slate-500">
          Black ridge = z = 0 cut
        </span>
      </div>

      {/* Camera Presets & Height Mode Strip */}
      <div className="pt-2.5 border-t border-slate-200 flex flex-wrap items-center justify-between gap-2">
        <div
          role="group"
          aria-label="3D camera presets"
          className="inline-flex items-center gap-1 p-0.5 bg-slate-100 rounded-lg"
        >
          {CAMERA_PRESETS_3D.map((preset) => (
            <button
              key={preset.id}
              type="button"
              onClick={() => {
                setAutoSpin(false);
                setCamera({ ...preset.camera });
              }}
              className="px-2 py-1 text-xs font-medium text-slate-600 hover:text-slate-900 hover:bg-white rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              {preset.label}
            </button>
          ))}
        </div>

        <div className="flex items-center gap-1.5">
          <div
            role="group"
            aria-label="Z-axis elevation mode"
            className="inline-flex items-center gap-0.5 p-0.5 bg-slate-100 rounded-lg"
          >
            <button
              type="button"
              onClick={() => setHeightMode('logit')}
              aria-pressed={heightMode === 'logit'}
              className={`px-2 py-1 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                heightMode === 'logit'
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Logit z
            </button>
            <button
              type="button"
              onClick={() => setHeightMode('activation')}
              aria-pressed={heightMode === 'activation'}
              className={`px-2 py-1 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                heightMode === 'activation'
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              {surface.isOutputLayer ? 'Prob σ(z)' : 'Act f(z)'}
            </button>
          </div>
        </div>
      </div>

      {/* Overlay Toggles */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 flex-wrap">
          <button
            type="button"
            onClick={() => setShowZeroPlane((v) => !v)}
            aria-pressed={showZeroPlane}
            className={`inline-flex items-center gap-1 px-2.5 py-1 text-xs font-medium rounded-md border transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
              showZeroPlane
                ? 'bg-slate-900 text-white border-slate-900'
                : 'bg-white text-slate-700 border-slate-200 hover:bg-slate-50'
            }`}
          >
            <Layers className="w-3 h-3" />
            <span>z = 0 Plane</span>
          </button>

          <button
            type="button"
            onClick={() => setShowPoints((v) => !v)}
            aria-pressed={showPoints}
            className={`px-2.5 py-1 text-xs font-medium rounded-md border transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
              showPoints
                ? 'bg-white text-slate-900 border-slate-300'
                : 'bg-white text-slate-500 border-slate-200 hover:bg-slate-50'
            }`}
          >
            Points
          </button>

          <button
            type="button"
            onClick={() => setShowMesh((v) => !v)}
            aria-pressed={showMesh}
            className={`px-2.5 py-1 text-xs font-medium rounded-md border transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
              showMesh
                ? 'bg-white text-slate-900 border-slate-300'
                : 'bg-white text-slate-500 border-slate-200 hover:bg-slate-50'
            }`}
          >
            Mesh
          </button>
        </div>

        <button
          type="button"
          onClick={() => setAutoSpin((v) => !v)}
          aria-pressed={autoSpin}
          className={`inline-flex items-center gap-1 px-2.5 py-1 text-xs font-medium rounded-md border transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
            autoSpin
              ? 'bg-sky-600 text-white border-sky-600'
              : 'bg-white text-slate-700 border-slate-200 hover:bg-slate-50'
          }`}
        >
          <RotateCw className={`w-3 h-3 ${autoSpin ? 'animate-spin' : ''}`} />
          <span>Auto-Spin</span>
        </button>
      </div>
    </div>
  );
};
