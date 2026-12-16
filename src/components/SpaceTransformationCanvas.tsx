import React, { useEffect, useRef, useState } from 'react';
import type { DataPoint } from '../nn/datasets';
import type { ActivationId } from '../nn/network';
import type { Camera3D } from '../nn/surface3d';
import {
  applyAffine2D,
  determinant2D,
  evaluateBowlPoint,
  evaluateLinearCut,
  evaluateSingleNeuronFold,
  getBowlNeurons,
  interpolateWarpedGrid,
  projectSpacePoint3D,
  type BowlModelParams,
  type Matrix2x2,
  type SpaceChapterId,
  type Vec2,
  type WarpedCartesianGridSnapshot,
} from '../nn/spaceLesson';
import {
  sampleManifoldFlow,
  type InterpolatedManifoldFrame,
  type ManifoldEasingMode,
  type ManifoldFlowSequence,
} from '../nn/manifoldFlow';
import { renderManifoldFlow2D, renderManifoldFlow3D } from './manifoldFlowRenderer';

export interface SpaceTransformationCanvasProps {
  chapterId: SpaceChapterId;
  ringsData: DataPoint[];
  // Chapter 1: Impossible Cut
  cutAngle: number;
  cutBias: number;
  peek3D: number; // 0 = 2D cut, 1 = 3D gravity well
  onChangeCut: (angle: number, bias: number) => void;
  // Chapter 2: Matrix Transform
  matrix: Matrix2x2;
  biasVec: Vec2;
  matrixBlend: number;
  showMatrixPoints: boolean;
  onChangeMatrix: (next: Matrix2x2) => void;
  // Chapter 3: Single Neuron Fold
  foldAngle: number;
  foldBias: number;
  foldActivation: ActivationId;
  foldStrength: number;
  // Chapters 4, 5, 6: Bowl & Hidden Space
  bowlParams: BowlModelParams;
  chapter4View: 'surface' | 'hidden3d';
  showZeroSlice: boolean;
  // Live Training Animated Cartesian Grid overlay
  animatedGridEnabled: boolean;
  liveGridFrom: WarpedCartesianGridSnapshot;
  liveGridTo: WarpedCartesianGridSnapshot;
  liveGridTransitionStart: number;
  liveGridTransitionMs: number;
  liveGridMorph: number;
  // Smooth Hidden-Layer Manifold Flow Interpolation mode
  manifoldFlowEnabled: boolean;
  manifoldSequence: ManifoldFlowSequence;
  manifoldProgress: number;
  manifoldPlaying: boolean;
  manifoldSpeed: number;
  manifoldLoopMode: 'ping-pong' | 'loop';
  manifoldEasing: ManifoldEasingMode;
  manifoldShowTrails: boolean;
  onManifoldProgressSync: (progress: number, frame: InterpolatedManifoldFrame) => void;
  // Shared 3D camera
  camera: Camera3D;
  onChangeCamera: (next: Camera3D) => void;
}

const GRID_BOUND = 1.05;

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function drawClassMarker(
  ctx: CanvasRenderingContext2D,
  sx: number,
  sy: number,
  label: 0 | 1,
  radius: number,
  misclassified = false
) {
  ctx.save();
  if (label === 0) {
    // Class A: Azure circle (inner core)
    ctx.beginPath();
    ctx.arc(sx, sy, radius, 0, Math.PI * 2);
    ctx.fillStyle = '#0284c7';
    ctx.fill();
    ctx.lineWidth = misclassified ? 2 : 1.3;
    ctx.strokeStyle = misclassified ? '#dc2626' : '#ffffff';
    ctx.stroke();
  } else {
    // Class B: Amber diamond (outer ring)
    ctx.beginPath();
    ctx.moveTo(sx, sy - radius * 1.18);
    ctx.lineTo(sx + radius * 1.18, sy);
    ctx.lineTo(sx, sy + radius * 1.18);
    ctx.lineTo(sx - radius * 1.18, sy);
    ctx.closePath();
    ctx.fillStyle = '#d97706';
    ctx.fill();
    ctx.lineWidth = misclassified ? 2 : 1.3;
    ctx.strokeStyle = misclassified ? '#dc2626' : '#ffffff';
    ctx.stroke();
  }
  ctx.restore();
}

function surfaceFillColor(value: number, shade: number, isNegativeFloor = false): string {
  // Smooth colorblind-safe ramp: negative -> azure, zero -> crisp slate-white, positive -> amber
  const t = Math.tanh(value * 0.72); // [-1, 1]
  let r: number;
  let g: number;
  let b: number;
  if (isNegativeFloor && Math.abs(value) < 0.04) {
    r = 226;
    g = 236;
    b = 247;
  } else if (t < 0) {
    const a = -t;
    r = Math.round(241 * (1 - a) + 28 * a);
    g = Math.round(245 * (1 - a) + 132 * a);
    b = Math.round(249 * (1 - a) + 214 * a);
  } else {
    const a = t;
    r = Math.round(241 * (1 - a) + 234 * a);
    g = Math.round(245 * (1 - a) + 140 * a);
    b = Math.round(249 * (1 - a) + 36 * a);
  }
  const s = clamp(shade, 0.74, 1.12);
  return `rgb(${clamp(Math.round(r * s), 0, 255)}, ${clamp(Math.round(g * s), 0, 255)}, ${clamp(Math.round(b * s), 0, 255)})`;
}

interface SurfaceMeshOptions {
  res: number;
  bound: number;
  zScale: number;
  evalZ: (x: number, y: number) => number;
  evalColorValue?: (x: number, y: number, z: number) => number;
  showZeroPlane: boolean;
  showFloorShadow: boolean;
  highlightZeroCrease: boolean;
  points?: DataPoint[];
  pointZ?: (p: DataPoint) => number;
  pointHighlightFlat?: boolean;
  baseLines?: Array<{ w1: number; w2: number; bias: number; color: string; label: string }>;
}

function render3DSurfaceScene(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  camera: Camera3D,
  opts: SurfaceMeshOptions
) {
  const { res, bound, zScale } = opts;
  const xs = new Float32Array(res);
  const ys = new Float32Array(res);
  const zs = new Float32Array(res * res);
  const colorVals = new Float32Array(res * res);

  for (let i = 0; i < res; i++) {
    const u = i / (res - 1);
    xs[i] = -bound + u * 2 * bound;
    ys[i] = -bound + u * 2 * bound;
  }

  for (let j = 0; j < res; j++) {
    for (let i = 0; i < res; i++) {
      const idx = j * res + i;
      const zRaw = opts.evalZ(xs[i], ys[j]);
      zs[idx] = zRaw;
      colorVals[idx] = opts.evalColorValue ? opts.evalColorValue(xs[i], ys[j], zRaw) : zRaw;
    }
  }

  // Subtle floor shadow plane at z = -0.92 (shows 2D projection under the 3D bowl)
  const floorZ = -0.92;
  if (opts.showFloorShadow) {
    const c0 = projectSpacePoint3D(-bound, -bound, floorZ, camera, width, height);
    const c1 = projectSpacePoint3D(bound, -bound, floorZ, camera, width, height);
    const c2 = projectSpacePoint3D(bound, bound, floorZ, camera, width, height);
    const c3 = projectSpacePoint3D(-bound, bound, floorZ, camera, width, height);

    ctx.save();
    ctx.beginPath();
    ctx.moveTo(c0.sx, c0.sy);
    ctx.lineTo(c1.sx, c1.sy);
    ctx.lineTo(c2.sx, c2.sy);
    ctx.lineTo(c3.sx, c3.sy);
    ctx.closePath();
    ctx.fillStyle = 'rgba(241, 245, 249, 0.85)';
    ctx.fill();
    ctx.strokeStyle = '#cbd5e1';
    ctx.lineWidth = 1;
    ctx.stroke();

    // Subtle floor grid
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.28)';
    ctx.lineWidth = 0.8;
    for (let g = -2; g <= 2; g++) {
      const coord = (g / 2) * bound;
      const a1 = projectSpacePoint3D(coord, -bound, floorZ, camera, width, height);
      const a2 = projectSpacePoint3D(coord, bound, floorZ, camera, width, height);
      ctx.beginPath();
      ctx.moveTo(a1.sx, a1.sy);
      ctx.lineTo(a2.sx, a2.sy);
      ctx.stroke();

      const b1 = projectSpacePoint3D(-bound, coord, floorZ, camera, width, height);
      const b2 = projectSpacePoint3D(bound, coord, floorZ, camera, width, height);
      ctx.beginPath();
      ctx.moveTo(b1.sx, b1.sy);
      ctx.lineTo(b2.sx, b2.sy);
      ctx.stroke();
    }

    // Optional base crease lines (Chapter 4 active hidden neurons)
    if (opts.baseLines) {
      for (const ln of opts.baseLines) {
        const eps = 1e-6;
        const pts: Vec2[] = [];
        const addPt = (px: number, py: number) => {
          if (px < -bound - 1e-3 || px > bound + 1e-3 || py < -bound - 1e-3 || py > bound + 1e-3) return;
          const cx = clamp(px, -bound, bound);
          const cy = clamp(py, -bound, bound);
          for (const e of pts) if (Math.hypot(e.x - cx, e.y - cy) < 1e-3) return;
          pts.push({ x: cx, y: cy });
        };
        if (Math.abs(ln.w2) > eps) {
          addPt(-bound, -(ln.w1 * -bound + ln.bias) / ln.w2);
          addPt(bound, -(ln.w1 * bound + ln.bias) / ln.w2);
        }
        if (Math.abs(ln.w1) > eps) {
          addPt(-(ln.w2 * -bound + ln.bias) / ln.w1, -bound);
          addPt(-(ln.w2 * bound + ln.bias) / ln.w1, bound);
        }
        if (pts.length >= 2) {
          const pA = projectSpacePoint3D(pts[0].x, pts[0].y, floorZ + 0.01, camera, width, height);
          const pB = projectSpacePoint3D(pts[1].x, pts[1].y, floorZ + 0.01, camera, width, height);
          ctx.beginPath();
          ctx.moveTo(pA.sx, pA.sy);
          ctx.lineTo(pB.sx, pB.sy);
          ctx.strokeStyle = ln.color;
          ctx.lineWidth = 2.1;
          ctx.setLineDash([5, 3]);
          ctx.stroke();
          ctx.setLineDash([]);
        }
      }
    }

    // Project z = 0 contour onto floor shadow so user sees the 2D circle underneath the bowl
    ctx.strokeStyle = 'rgba(15, 23, 42, 0.55)';
    ctx.lineWidth = 1.6;
    for (let j = 0; j < res - 1; j++) {
      for (let i = 0; i < res - 1; i++) {
        const z00 = zs[j * res + i];
        const z10 = zs[j * res + i + 1];
        const z11 = zs[(j + 1) * res + i + 1];
        const z01 = zs[(j + 1) * res + i];
        const minZ = Math.min(z00, z10, z11, z01);
        const maxZ = Math.max(z00, z10, z11, z01);
        if (minZ <= 0 && maxZ >= 0 && maxZ - minZ > 1e-5) {
          const edges: Vec2[] = [];
          const interpEdge = (xa: number, ya: number, za: number, xb: number, yb: number, zb: number) => {
            if ((za <= 0 && zb >= 0) || (za >= 0 && zb <= 0)) {
              const denom = zb - za;
              if (Math.abs(denom) < 1e-6) return;
              const t = -za / denom;
              if (t >= 0 && t <= 1) {
                edges.push({ x: xa + (xb - xa) * t, y: ya + (yb - ya) * t });
              }
            }
          };
          interpEdge(xs[i], ys[j], z00, xs[i + 1], ys[j], z10);
          interpEdge(xs[i + 1], ys[j], z10, xs[i + 1], ys[j + 1], z11);
          interpEdge(xs[i + 1], ys[j + 1], z11, xs[i], ys[j + 1], z01);
          interpEdge(xs[i], ys[j + 1], z01, xs[i], ys[j], z00);
          if (edges.length >= 2) {
            const f1 = projectSpacePoint3D(edges[0].x, edges[0].y, floorZ + 0.015, camera, width, height);
            const f2 = projectSpacePoint3D(edges[1].x, edges[1].y, floorZ + 0.015, camera, width, height);
            ctx.beginPath();
            ctx.moveTo(f1.sx, f1.sy);
            ctx.lineTo(f2.sx, f2.sy);
            ctx.stroke();
          }
        }
      }
    }

    ctx.restore();
  }

  // Project mesh nodes
  const projected = new Array<ReturnType<typeof projectSpacePoint3D>>(res * res);
  for (let j = 0; j < res; j++) {
    for (let i = 0; i < res; i++) {
      const idx = j * res + i;
      const zClamped = clamp(zs[idx] * zScale, -0.88, 1.24);
      projected[idx] = projectSpacePoint3D(xs[i], ys[j], zClamped, camera, width, height);
    }
  }

  // Build quads with simple directional lighting + painter's depth sort
  const step = (2 * bound) / (res - 1);
  interface Quad {
    i: number;
    j: number;
    avgDepth: number;
    avgColorVal: number;
    shade: number;
    zeroSeg: [ReturnType<typeof projectSpacePoint3D>, ReturnType<typeof projectSpacePoint3D>] | null;
  }
  const quads: Quad[] = [];

  for (let j = 0; j < res - 1; j++) {
    for (let i = 0; i < res - 1; i++) {
      const i00 = j * res + i;
      const i10 = j * res + i + 1;
      const i11 = (j + 1) * res + i + 1;
      const i01 = (j + 1) * res + i;

      const p00 = projected[i00];
      const p10 = projected[i10];
      const p11 = projected[i11];
      const p01 = projected[i01];

      const z00 = zs[i00];
      const z10 = zs[i10];
      const z11 = zs[i11];
      const z01 = zs[i01];

      const dzdx = ((z10 - z00 + z11 - z01) * 0.5 * zScale) / step;
      const dzdy = ((z01 - z00 + z11 - z10) * 0.5 * zScale) / step;
      const nx = -dzdx;
      const ny = -dzdy;
      const nz = 1;
      const invLen = 1 / Math.hypot(nx, ny, nz);
      // Light from upper-front-left
      const dot = (nx * -0.45 + ny * -0.35 + nz * 0.82) * invLen;
      const shade = 0.78 + Math.max(-0.2, dot) * 0.34;

      let zeroSeg: Quad['zeroSeg'] = null;
      if (opts.highlightZeroCrease) {
        const minZ = Math.min(z00, z10, z11, z01);
        const maxZ = Math.max(z00, z10, z11, z01);
        if (minZ <= 0 && maxZ >= 0 && maxZ - minZ > 1e-5) {
          const pts: ReturnType<typeof projectSpacePoint3D>[] = [];
          const interpP = (
            pa: typeof p00,
            za: number,
            pb: typeof p00,
            zb: number
          ) => {
            if ((za <= 0 && zb >= 0) || (za >= 0 && zb <= 0)) {
              const d = zb - za;
              if (Math.abs(d) < 1e-6) return;
              const t = -za / d;
              if (t >= 0 && t <= 1) {
                pts.push({
                  sx: pa.sx + (pb.sx - pa.sx) * t,
                  sy: pa.sy + (pb.sy - pa.sy) * t,
                  depth: pa.depth + (pb.depth - pa.depth) * t,
                  scale: pa.scale + (pb.scale - pa.scale) * t,
                });
              }
            }
          };
          interpP(p00, z00, p10, z10);
          interpP(p10, z10, p11, z11);
          interpP(p11, z11, p01, z01);
          interpP(p01, z01, p00, z00);
          if (pts.length >= 2) {
            zeroSeg = [pts[0], pts[1]];
          }
        }
      }

      quads.push({
        i,
        j,
        avgDepth: (p00.depth + p10.depth + p11.depth + p01.depth) * 0.25,
        avgColorVal: (colorVals[i00] + colorVals[i10] + colorVals[i11] + colorVals[i01]) * 0.25,
        shade,
        zeroSeg,
      });
    }
  }

  // Sort back-to-front
  quads.sort((a, b) => a.avgDepth - b.avgDepth);

  // Draw back-half of zero plane first? Easier & cleaner: draw quads with subtle gridline, then translucent z=0 slice outline + crisp contour
  for (let q = 0; q < quads.length; q++) {
    const quad = quads[q];
    const i00 = quad.j * res + quad.i;
    const i10 = i00 + 1;
    const i11 = i00 + res + 1;
    const i01 = i00 + res;
    const p00 = projected[i00];
    const p10 = projected[i10];
    const p11 = projected[i11];
    const p01 = projected[i01];

    ctx.beginPath();
    ctx.moveTo(p00.sx, p00.sy);
    ctx.lineTo(p10.sx, p10.sy);
    ctx.lineTo(p11.sx, p11.sy);
    ctx.lineTo(p01.sx, p01.sy);
    ctx.closePath();

    ctx.fillStyle = surfaceFillColor(quad.avgColorVal, quad.shade, opts.pointHighlightFlat);
    ctx.globalAlpha = 0.88;
    ctx.fill();
    ctx.globalAlpha = 1;
    ctx.strokeStyle = 'rgba(15, 23, 42, 0.14)';
    ctx.lineWidth = 0.7;
    ctx.stroke();

    if (quad.zeroSeg) {
      ctx.beginPath();
      ctx.moveTo(quad.zeroSeg[0].sx, quad.zeroSeg[0].sy);
      ctx.lineTo(quad.zeroSeg[1].sx, quad.zeroSeg[1].sy);
      ctx.strokeStyle = '#0f172a';
      ctx.lineWidth = 2.4;
      ctx.stroke();
    }
  }

  // Translucent z = 0 glass decision plane
  if (opts.showZeroPlane) {
    const z0 = projectSpacePoint3D(-bound, -bound, 0, camera, width, height);
    const z1 = projectSpacePoint3D(bound, -bound, 0, camera, width, height);
    const z2 = projectSpacePoint3D(bound, bound, 0, camera, width, height);
    const z3 = projectSpacePoint3D(-bound, bound, 0, camera, width, height);

    ctx.save();
    ctx.beginPath();
    ctx.moveTo(z0.sx, z0.sy);
    ctx.lineTo(z1.sx, z1.sy);
    ctx.lineTo(z2.sx, z2.sy);
    ctx.lineTo(z3.sx, z3.sy);
    ctx.closePath();
    ctx.fillStyle = 'rgba(15, 23, 42, 0.06)';
    ctx.fill();
    ctx.strokeStyle = 'rgba(15, 23, 42, 0.45)';
    ctx.lineWidth = 1.25;
    ctx.setLineDash([5, 4]);
    ctx.stroke();
    ctx.setLineDash([]);

    // Place z = 0 slice label cleanly on the outermost right corner with crisp white halo
    const corners = [z0, z1, z2, z3];
    let rightMost = corners[0];
    for (const c of corners) {
      if (c.sx > rightMost.sx) rightMost = c;
    }
    const labelText = 'z = 0 slice';
    ctx.font = '600 11px "IBM Plex Mono", monospace';
    const tw = ctx.measureText(labelText).width;
    const lx = clamp(rightMost.sx + 8, 12, width - tw - 12);
    const ly = clamp(rightMost.sy + 4, 18, height - 12);
    ctx.fillStyle = 'rgba(255, 255, 255, 0.9)';
    ctx.fillRect(lx - 4, ly - 11, tw + 8, 15);
    ctx.fillStyle = '#0f172a';
    ctx.fillText(labelText, lx, ly);
    ctx.restore();
  }

  // Elevated dataset points with stems connecting to z = 0
  if (opts.points && opts.pointZ) {
    const projectedPts = opts.points.map((p) => {
      const zRaw = opts.pointZ!(p);
      const zClamped = clamp(zRaw * zScale, -0.88, 1.24);
      const pt3 = projectSpacePoint3D(p.x, p.y, zClamped, camera, width, height);
      const base3 = projectSpacePoint3D(p.x, p.y, 0, camera, width, height);
      return { p, pt3, base3, zRaw };
    });
    projectedPts.sort((a, b) => a.pt3.depth - b.pt3.depth);

    for (let k = 0; k < projectedPts.length; k++) {
      const { p, pt3, base3 } = projectedPts[k];
      if (opts.showZeroPlane) {
        ctx.beginPath();
        ctx.moveTo(base3.sx, base3.sy);
        ctx.lineTo(pt3.sx, pt3.sy);
        ctx.strokeStyle = p.label === 0 ? 'rgba(2, 132, 199, 0.28)' : 'rgba(217, 119, 6, 0.28)';
        ctx.lineWidth = 1;
        ctx.stroke();
      }
      drawClassMarker(ctx, pt3.sx, pt3.sy, p.label, clamp(3.3 * (pt3.scale / 170), 2.5, 4.6));
    }
  }

  // Compact vertical axis hint
  const axisBase = projectSpacePoint3D(-bound, -bound, -0.65, camera, width, height);
  const axisTop = projectSpacePoint3D(-bound, -bound, 0.85, camera, width, height);
  ctx.save();
  ctx.beginPath();
  ctx.moveTo(axisBase.sx, axisBase.sy);
  ctx.lineTo(axisTop.sx, axisTop.sy);
  ctx.strokeStyle = 'rgba(71, 85, 105, 0.5)';
  ctx.lineWidth = 1.2;
  ctx.stroke();
  ctx.font = '600 11px "IBM Plex Mono", monospace';
  ctx.fillStyle = '#475569';
  ctx.fillText('+z', axisTop.sx - 18, axisTop.sy + 4);
  ctx.fillText('−z', axisBase.sx - 18, axisBase.sy + 4);
  ctx.restore();
}

function renderHiddenSpace3D(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  camera: Camera3D,
  ringsData: DataPoint[],
  bowlParams: BowlModelParams
) {
  // Normalize hidden activations h1, h2, h3 into [-0.75, +0.95] cube centered around (-0.45, -0.45, -0.45)
  const originOffset = -0.58;
  const scaleH = 0.44;
  const toScene = (h1: number, h2: number, h3: number): [number, number, number] => [
    originOffset + clamp(h1 * scaleH, 0, 1.55),
    originOffset + clamp(h2 * scaleH, 0, 1.55),
    originOffset + clamp(h3 * scaleH, 0, 1.55),
  ];

  // Draw coordinate axes h1, h2, h3
  const o = projectSpacePoint3D(originOffset, originOffset, originOffset, camera, width, height);
  const ax1 = projectSpacePoint3D(originOffset + 1.45, originOffset, originOffset, camera, width, height);
  const ax2 = projectSpacePoint3D(originOffset, originOffset + 1.45, originOffset, camera, width, height);
  const ax3 = projectSpacePoint3D(originOffset, originOffset, originOffset + 1.45, camera, width, height);

  const axes = [
    { end: ax1, label: 'h₁', color: '#0284c7' },
    { end: ax2, label: 'h₂', color: '#d97706' },
    { end: ax3, label: 'h₃', color: '#7c3aed' },
  ];

  ctx.save();
  for (const ax of axes) {
    ctx.beginPath();
    ctx.moveTo(o.sx, o.sy);
    ctx.lineTo(ax.end.sx, ax.end.sy);
    ctx.strokeStyle = ax.color;
    ctx.lineWidth = 2;
    ctx.stroke();

    ctx.font = '700 12px "IBM Plex Mono", monospace';
    ctx.fillStyle = ax.color;
    ctx.fillText(ax.label, ax.end.sx + 6, ax.end.sy + 4);
  }

  // Separating flat triangle plane h1 + h2 + h3 = threshold in 3D hidden space!
  const threshold = Math.max(0.25, -bowlParams.outBias / Math.max(0.1, bowlParams.outWeight));
  const tCoord = clamp(threshold * scaleH, 0.15, 1.35);
  const s1 = projectSpacePoint3D(originOffset + tCoord, originOffset, originOffset, camera, width, height);
  const s2 = projectSpacePoint3D(originOffset, originOffset + tCoord, originOffset, camera, width, height);
  const s3 = projectSpacePoint3D(originOffset, originOffset, originOffset + tCoord, camera, width, height);

  ctx.beginPath();
  ctx.moveTo(s1.sx, s1.sy);
  ctx.lineTo(s2.sx, s2.sy);
  ctx.lineTo(s3.sx, s3.sy);
  ctx.closePath();
  ctx.fillStyle = 'rgba(15, 23, 42, 0.10)';
  ctx.fill();
  ctx.strokeStyle = '#0f172a';
  ctx.lineWidth = 1.6;
  ctx.setLineDash([5, 3]);
  ctx.stroke();
  ctx.setLineDash([]);

  // Label the flat separating sheet cleanly to the right with white halo
  const sliceLabel = 'Flat linear slice in 3D';
  ctx.font = '600 11px "Plus Jakarta Sans", sans-serif';
  const sliceW = ctx.measureText(sliceLabel).width;
  const sliceX = clamp(s1.sx + 16, 12, width - sliceW - 14);
  const sliceY = clamp(s1.sy - 14, 18, height - 12);
  ctx.beginPath();
  ctx.moveTo(s1.sx, s1.sy);
  ctx.lineTo(sliceX - 4, sliceY - 3);
  ctx.strokeStyle = 'rgba(15, 23, 42, 0.35)';
  ctx.lineWidth = 1;
  ctx.stroke();
  ctx.fillStyle = 'rgba(255, 255, 255, 0.92)';
  ctx.fillRect(sliceX - 4, sliceY - 11, sliceW + 8, 15);
  ctx.fillStyle = '#0f172a';
  ctx.fillText(sliceLabel, sliceX, sliceY);

  // Label origin cluster cleanly below-left with white halo
  const originLabel = '(0, 0, 0) core cluster';
  ctx.font = '600 11px "IBM Plex Mono", monospace';
  const originW = ctx.measureText(originLabel).width;
  const ox = clamp(o.sx - originW - 16, 12, width - originW - 14);
  const oy = clamp(o.sy + 22, 18, height - 12);
  ctx.beginPath();
  ctx.moveTo(o.sx, o.sy);
  ctx.lineTo(ox + originW + 4, oy - 4);
  ctx.strokeStyle = 'rgba(3, 105, 161, 0.45)';
  ctx.lineWidth = 1;
  ctx.stroke();
  ctx.fillStyle = 'rgba(255, 255, 255, 0.92)';
  ctx.fillRect(ox - 4, oy - 11, originW + 8, 15);
  ctx.fillStyle = '#0369a1';
  ctx.fillText(originLabel, ox, oy);
  ctx.restore();

  // Plot transformed data points in (h1, h2, h3) space
  const items = ringsData.map((p) => {
    const ev = evaluateBowlPoint(p.x, p.y, bowlParams);
    const h1 = ev.hidden[0] ?? 0;
    const h2 = ev.hidden[1] ?? 0;
    const h3 = ev.hidden[2] ?? 0;
    const [sx, sy, sz] = toScene(h1, h2, h3);
    const proj = projectSpacePoint3D(sx, sy, sz, camera, width, height);
    return { p, proj };
  });

  items.sort((a, b) => a.proj.depth - b.proj.depth);
  for (let i = 0; i < items.length; i++) {
    const { p, proj } = items[i];
    drawClassMarker(ctx, proj.sx, proj.sy, p.label, clamp(3.6 * (proj.scale / 170), 2.8, 5));
  }
}

function renderAnimatedGrid2D(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  snap: WarpedCartesianGridSnapshot,
  morph: number,
  toCanvas2D: (x: number, y: number, w: number, h: number, range?: number) => Vec2
) {
  const range = 1.24;
  const tl = toCanvas2D(-range, range, width, height, range);
  const br = toCanvas2D(range, -range, width, height, range);
  const side = br.x - tl.x;
  const m = clamp(morph, 0, 1);

  ctx.save();
  ctx.beginPath();
  ctx.rect(tl.x, tl.y, side, side);
  ctx.clip();

  // 1. Faint unwarped orthogonal reference grid so curvature stands out clearly
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.24)';
  ctx.lineWidth = 1;
  ctx.setLineDash([3, 3]);
  for (let i = 0; i < snap.verticalLines.length; i++) {
    const col = snap.verticalLines[i];
    const p0 = toCanvas2D(col[0].x, col[0].y, width, height, range);
    const p1 = toCanvas2D(col[col.length - 1].x, col[col.length - 1].y, width, height, range);
    ctx.beginPath();
    ctx.moveTo(p0.x, p0.y);
    ctx.lineTo(p1.x, p1.y);
    ctx.stroke();
  }
  for (let i = 0; i < snap.horizontalLines.length; i++) {
    const row = snap.horizontalLines[i];
    const p0 = toCanvas2D(row[0].x, row[0].y, width, height, range);
    const p1 = toCanvas2D(row[row.length - 1].x, row[row.length - 1].y, width, height, range);
    ctx.beginPath();
    ctx.moveTo(p0.x, p0.y);
    ctx.lineTo(p1.x, p1.y);
    ctx.stroke();
  }
  ctx.setLineDash([]);

  // 2. Subtle half-plane shading & learned straight cut in warped coordinates
  if (m > 0.2 && Number.isFinite(snap.splitX)) {
    const cutTop = toCanvas2D(snap.splitX, range, width, height, range);
    const cutBot = toCanvas2D(snap.splitX, -range, width, height, range);
    const alpha = Math.min(1, (m - 0.2) / 0.5);

    ctx.fillStyle = `rgba(2, 132, 199, ${0.065 * alpha})`;
    ctx.fillRect(tl.x, tl.y, Math.max(0, cutTop.x - tl.x), side);
    ctx.fillStyle = `rgba(217, 119, 6, ${0.065 * alpha})`;
    ctx.fillRect(cutTop.x, tl.y, Math.max(0, br.x - cutTop.x), side);

    ctx.beginPath();
    ctx.moveTo(cutTop.x, cutTop.y);
    ctx.lineTo(cutBot.x, cutBot.y);
    ctx.strokeStyle = `rgba(15, 23, 42, ${0.72 * alpha})`;
    ctx.lineWidth = 2;
    ctx.setLineDash([6, 4]);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.font = '600 11px "IBM Plex Mono", monospace';
    ctx.fillStyle = `rgba(15, 23, 42, ${0.8 * alpha})`;
    ctx.fillText('z = 0 linear cut', clamp(cutTop.x + 8, tl.x + 8, br.x - 115), tl.y + 18);
  }

  // 3. Warped vertical x1 = const curves (Azure)
  const midV = Math.floor(snap.verticalLines.length / 2);
  for (let i = 0; i < snap.verticalLines.length; i++) {
    const col = snap.verticalLines[i];
    const isCenter = i === midV;
    ctx.beginPath();
    for (let s = 0; s < col.length; s++) {
      const v = col[s];
      const gx = v.x + (v.wx - v.x) * m;
      const gy = v.y + (v.wy - v.y) * m;
      const pt = toCanvas2D(gx, gy, width, height, range);
      if (s === 0) ctx.moveTo(pt.x, pt.y);
      else ctx.lineTo(pt.x, pt.y);
    }
    ctx.strokeStyle = isCenter ? 'rgba(2, 132, 199, 0.92)' : 'rgba(2, 132, 199, 0.56)';
    ctx.lineWidth = isCenter ? 2.4 : 1.5;
    ctx.stroke();
  }

  // 4. Warped horizontal x2 = const curves (Amber)
  const midH = Math.floor(snap.horizontalLines.length / 2);
  for (let i = 0; i < snap.horizontalLines.length; i++) {
    const row = snap.horizontalLines[i];
    const isCenter = i === midH;
    ctx.beginPath();
    for (let s = 0; s < row.length; s++) {
      const v = row[s];
      const gx = v.x + (v.wx - v.x) * m;
      const gy = v.y + (v.wy - v.y) * m;
      const pt = toCanvas2D(gx, gy, width, height, range);
      if (s === 0) ctx.moveTo(pt.x, pt.y);
      else ctx.lineTo(pt.x, pt.y);
    }
    ctx.strokeStyle = isCenter ? 'rgba(217, 119, 6, 0.92)' : 'rgba(217, 119, 6, 0.54)';
    ctx.lineWidth = isCenter ? 2.4 : 1.5;
    ctx.stroke();
  }

  // 5. Crisp intersection knots along the warped grid
  const stride = Math.max(1, Math.round((snap.verticalLines[0].length - 1) / (snap.horizontalLines.length - 1)));
  ctx.fillStyle = 'rgba(15, 23, 42, 0.35)';
  for (let i = 0; i < snap.verticalLines.length; i++) {
    const col = snap.verticalLines[i];
    for (let s = 0; s < col.length; s += stride) {
      const v = col[s];
      const gx = v.x + (v.wx - v.x) * m;
      const gy = v.y + (v.wy - v.y) * m;
      const pt = toCanvas2D(gx, gy, width, height, range);
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, 2, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  // 6. Concentric Rings points riding smoothly on the warping Cartesian grid
  for (let i = 0; i < snap.warpedPoints.length; i++) {
    const p = snap.warpedPoints[i];
    const px = p.x + (p.wx - p.x) * m;
    const py = p.y + (p.wy - p.y) * m;
    const pt = toCanvas2D(px, py, width, height, range);
    drawClassMarker(ctx, pt.x, pt.y, p.label, 4.1);
  }

  ctx.restore();
  ctx.strokeStyle = '#cbd5e1';
  ctx.lineWidth = 1;
  ctx.strokeRect(tl.x, tl.y, side, side);
}

function renderAnimatedGrid3DSurface(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  camera: Camera3D,
  snap: WarpedCartesianGridSnapshot,
  morph: number,
  showZeroSlice: boolean
) {
  const bound = 1.0;
  const floorZ = -0.9;
  const m = clamp(morph, 0, 1);
  const zScale = 0.22 * m;

  // 1. Flat orthogonal Cartesian reference grid on the floor plane
  const f0 = projectSpacePoint3D(-bound, -bound, floorZ, camera, width, height);
  const f1 = projectSpacePoint3D(bound, -bound, floorZ, camera, width, height);
  const f2 = projectSpacePoint3D(bound, bound, floorZ, camera, width, height);
  const f3 = projectSpacePoint3D(-bound, bound, floorZ, camera, width, height);

  ctx.save();
  ctx.beginPath();
  ctx.moveTo(f0.sx, f0.sy);
  ctx.lineTo(f1.sx, f1.sy);
  ctx.lineTo(f2.sx, f2.sy);
  ctx.lineTo(f3.sx, f3.sy);
  ctx.closePath();
  ctx.fillStyle = 'rgba(241, 245, 249, 0.85)';
  ctx.fill();
  ctx.strokeStyle = '#cbd5e1';
  ctx.lineWidth = 1;
  ctx.stroke();

  ctx.strokeStyle = 'rgba(148, 163, 184, 0.34)';
  ctx.lineWidth = 0.9;
  for (let i = 0; i < snap.verticalLines.length; i++) {
    const xVal = snap.verticalLines[i][0].x;
    const a = projectSpacePoint3D(xVal, -bound, floorZ, camera, width, height);
    const b = projectSpacePoint3D(xVal, bound, floorZ, camera, width, height);
    ctx.beginPath();
    ctx.moveTo(a.sx, a.sy);
    ctx.lineTo(b.sx, b.sy);
    ctx.stroke();

    const c = projectSpacePoint3D(-bound, xVal, floorZ, camera, width, height);
    const d = projectSpacePoint3D(bound, xVal, floorZ, camera, width, height);
    ctx.beginPath();
    ctx.moveTo(c.sx, c.sy);
    ctx.lineTo(d.sx, d.sy);
    ctx.stroke();
  }
  ctx.restore();

  // 2. Subtle depth-sorted translucent surface fill between grid intersections
  const lineCount = snap.verticalLines.length;
  const samples = snap.verticalLines[0].length;
  const stride = Math.max(1, Math.round((samples - 1) / (lineCount - 1)));
  const gridProj: ReturnType<typeof projectSpacePoint3D>[][] = [];
  const gridZ: number[][] = [];
  for (let i = 0; i < lineCount; i++) {
    const colProj: ReturnType<typeof projectSpacePoint3D>[] = [];
    const colZ: number[] = [];
    for (let j = 0; j < lineCount; j++) {
      const sIdx = Math.min(samples - 1, j * stride);
      const v = snap.verticalLines[i][sIdx];
      const zClamped = clamp(v.z * zScale, -0.84, 1.15);
      colProj.push(projectSpacePoint3D(v.x, v.y, zClamped, camera, width, height));
      colZ.push(v.z);
    }
    gridProj.push(colProj);
    gridZ.push(colZ);
  }

  interface FillQuad {
    p00: ReturnType<typeof projectSpacePoint3D>;
    p10: ReturnType<typeof projectSpacePoint3D>;
    p11: ReturnType<typeof projectSpacePoint3D>;
    p01: ReturnType<typeof projectSpacePoint3D>;
    avgDepth: number;
    avgZ: number;
  }
  const quads: FillQuad[] = [];
  for (let i = 0; i < lineCount - 1; i++) {
    for (let j = 0; j < lineCount - 1; j++) {
      const p00 = gridProj[i][j];
      const p10 = gridProj[i + 1][j];
      const p11 = gridProj[i + 1][j + 1];
      const p01 = gridProj[i][j + 1];
      quads.push({
        p00,
        p10,
        p11,
        p01,
        avgDepth: (p00.depth + p10.depth + p11.depth + p01.depth) * 0.25,
        avgZ: (gridZ[i][j] + gridZ[i + 1][j] + gridZ[i + 1][j + 1] + gridZ[i][j + 1]) * 0.25,
      });
    }
  }
  quads.sort((a, b) => a.avgDepth - b.avgDepth);

  for (let q = 0; q < quads.length; q++) {
    const quad = quads[q];
    ctx.beginPath();
    ctx.moveTo(quad.p00.sx, quad.p00.sy);
    ctx.lineTo(quad.p10.sx, quad.p10.sy);
    ctx.lineTo(quad.p11.sx, quad.p11.sy);
    ctx.lineTo(quad.p01.sx, quad.p01.sy);
    ctx.closePath();
    ctx.fillStyle = surfaceFillColor(quad.avgZ * m, 0.98, false);
    ctx.globalAlpha = 0.42;
    ctx.fill();
  }
  ctx.globalAlpha = 1;

  // 3. Crisp high-resolution orthogonal Cartesian grid curves draped directly over the warping 3D surface!
  const midIdx = Math.floor(lineCount / 2);
  for (let i = 0; i < lineCount; i++) {
    const col = snap.verticalLines[i];
    ctx.beginPath();
    for (let s = 0; s < col.length; s++) {
      const v = col[s];
      const pt = projectSpacePoint3D(v.x, v.y, clamp(v.z * zScale, -0.84, 1.15), camera, width, height);
      if (s === 0) ctx.moveTo(pt.sx, pt.sy);
      else ctx.lineTo(pt.sx, pt.sy);
    }
    ctx.strokeStyle = i === midIdx ? '#0284c7' : 'rgba(2, 132, 199, 0.72)';
    ctx.lineWidth = i === midIdx ? 2.5 : 1.5;
    ctx.stroke();
  }

  for (let i = 0; i < snap.horizontalLines.length; i++) {
    const row = snap.horizontalLines[i];
    ctx.beginPath();
    for (let s = 0; s < row.length; s++) {
      const v = row[s];
      const pt = projectSpacePoint3D(v.x, v.y, clamp(v.z * zScale, -0.84, 1.15), camera, width, height);
      if (s === 0) ctx.moveTo(pt.sx, pt.sy);
      else ctx.lineTo(pt.sx, pt.sy);
    }
    ctx.strokeStyle = i === midIdx ? '#d97706' : 'rgba(217, 119, 6, 0.72)';
    ctx.lineWidth = i === midIdx ? 2.5 : 1.5;
    ctx.stroke();
  }

  // 4. Optional translucent z = 0 decision slice
  if (showZeroSlice) {
    const z0 = projectSpacePoint3D(-bound, -bound, 0, camera, width, height);
    const z1 = projectSpacePoint3D(bound, -bound, 0, camera, width, height);
    const z2 = projectSpacePoint3D(bound, bound, 0, camera, width, height);
    const z3 = projectSpacePoint3D(-bound, bound, 0, camera, width, height);
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(z0.sx, z0.sy);
    ctx.lineTo(z1.sx, z1.sy);
    ctx.lineTo(z2.sx, z2.sy);
    ctx.lineTo(z3.sx, z3.sy);
    ctx.closePath();
    ctx.fillStyle = 'rgba(15, 23, 42, 0.05)';
    ctx.fill();
    ctx.strokeStyle = 'rgba(15, 23, 42, 0.45)';
    ctx.lineWidth = 1.25;
    ctx.setLineDash([5, 4]);
    ctx.stroke();
    ctx.setLineDash([]);

    const corners = [z0, z1, z2, z3];
    let rightMost = corners[0];
    for (const c of corners) if (c.sx > rightMost.sx) rightMost = c;
    const labelText = 'z = 0 slice';
    ctx.font = '600 11px "IBM Plex Mono", monospace';
    const tw = ctx.measureText(labelText).width;
    const lx = clamp(rightMost.sx + 8, 12, width - tw - 12);
    const ly = clamp(rightMost.sy + 4, 18, height - 12);
    ctx.fillStyle = 'rgba(255, 255, 255, 0.9)';
    ctx.fillRect(lx - 4, ly - 11, tw + 8, 15);
    ctx.fillStyle = '#0f172a';
    ctx.fillText(labelText, lx, ly);
    ctx.restore();
  }

  // 5. Dataset points riding on the warping grid with stems to z = 0
  const pts3D = snap.warpedPoints.map((p) => {
    const zClamped = clamp(p.z * zScale, -0.84, 1.15);
    const pt = projectSpacePoint3D(p.x, p.y, zClamped, camera, width, height);
    const base = projectSpacePoint3D(p.x, p.y, 0, camera, width, height);
    return { p, pt, base };
  });
  pts3D.sort((a, b) => a.pt.depth - b.pt.depth);
  for (let i = 0; i < pts3D.length; i++) {
    const { p, pt, base } = pts3D[i];
    if (showZeroSlice) {
      ctx.beginPath();
      ctx.moveTo(base.sx, base.sy);
      ctx.lineTo(pt.sx, pt.sy);
      ctx.strokeStyle = p.label === 0 ? 'rgba(2, 132, 199, 0.25)' : 'rgba(217, 119, 6, 0.25)';
      ctx.lineWidth = 1;
      ctx.stroke();
    }
    drawClassMarker(ctx, pt.sx, pt.sy, p.label, clamp(3.3 * (pt.scale / 170), 2.5, 4.5));
  }
}

function renderAnimatedGridHidden3D(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  camera: Camera3D,
  snap: WarpedCartesianGridSnapshot,
  morph: number
) {
  const m = clamp(morph, 0, 1);
  // Find dynamic max hidden magnitude so both Tanh [-1,1] and ReLU [0,3+] frame nicely
  let maxH = 0.8;
  for (let i = 0; i < snap.verticalLines.length; i++) {
    for (const v of snap.verticalLines[i]) {
      maxH = Math.max(maxH, Math.abs(v.h1), Math.abs(v.h2), Math.abs(v.h3));
    }
  }
  const hScale = 0.95 / maxH;

  const mapPt = (x: number, y: number, h1: number, h2: number, h3: number) => {
    const tx = x + (h1 * hScale - x) * m;
    const ty = y + (h2 * hScale - y) * m;
    const tz = h3 * hScale * m;
    return projectSpacePoint3D(tx, ty, tz, camera, width, height);
  };

  // Axes
  const o = projectSpacePoint3D(0, 0, 0, camera, width, height);
  const a1 = projectSpacePoint3D(1.1, 0, 0, camera, width, height);
  const a2 = projectSpacePoint3D(0, 1.1, 0, camera, width, height);
  const a3 = projectSpacePoint3D(0, 0, 1.1, camera, width, height);
  ctx.save();
  for (const ax of [
    { end: a1, label: 'h₁', color: '#0284c7' },
    { end: a2, label: 'h₂', color: '#d97706' },
    { end: a3, label: 'h₃', color: '#7c3aed' },
  ]) {
    ctx.beginPath();
    ctx.moveTo(o.sx, o.sy);
    ctx.lineTo(ax.end.sx, ax.end.sy);
    ctx.strokeStyle = ax.color;
    ctx.lineWidth = 1.6;
    ctx.stroke();
    ctx.font = '700 12px "IBM Plex Mono", monospace';
    ctx.fillStyle = ax.color;
    ctx.fillText(ax.label, ax.end.sx + 5, ax.end.sy + 4);
  }
  ctx.restore();

  // Origami-folded orthogonal grid in 3D hidden space
  for (let i = 0; i < snap.verticalLines.length; i++) {
    const col = snap.verticalLines[i];
    ctx.beginPath();
    for (let s = 0; s < col.length; s++) {
      const v = col[s];
      const pt = mapPt(v.x, v.y, v.h1, v.h2, v.h3);
      if (s === 0) ctx.moveTo(pt.sx, pt.sy);
      else ctx.lineTo(pt.sx, pt.sy);
    }
    ctx.strokeStyle = 'rgba(2, 132, 199, 0.7)';
    ctx.lineWidth = 1.5;
    ctx.stroke();
  }
  for (let i = 0; i < snap.horizontalLines.length; i++) {
    const row = snap.horizontalLines[i];
    ctx.beginPath();
    for (let s = 0; s < row.length; s++) {
      const v = row[s];
      const pt = mapPt(v.x, v.y, v.h1, v.h2, v.h3);
      if (s === 0) ctx.moveTo(pt.sx, pt.sy);
      else ctx.lineTo(pt.sx, pt.sy);
    }
    ctx.strokeStyle = 'rgba(217, 119, 6, 0.7)';
    ctx.lineWidth = 1.5;
    ctx.stroke();
  }

  const pts = snap.warpedPoints.map((p) => ({
    p,
    proj: mapPt(p.x, p.y, p.h1, p.h2, p.h3),
  }));
  pts.sort((a, b) => a.proj.depth - b.proj.depth);
  for (const item of pts) {
    drawClassMarker(ctx, item.proj.sx, item.proj.sy, item.p.label, 3.6);
  }
}

export const SpaceTransformationCanvas: React.FC<SpaceTransformationCanvasProps> = ({
  chapterId,
  ringsData,
  cutAngle,
  cutBias,
  peek3D,
  onChangeCut,
  matrix,
  biasVec,
  matrixBlend,
  showMatrixPoints,
  onChangeMatrix,
  foldAngle,
  foldBias,
  foldActivation,
  foldStrength,
  bowlParams,
  chapter4View,
  showZeroSlice,
  animatedGridEnabled,
  liveGridFrom,
  liveGridTo,
  liveGridTransitionStart,
  liveGridTransitionMs,
  liveGridMorph,
  manifoldFlowEnabled,
  manifoldSequence,
  manifoldProgress,
  manifoldPlaying,
  manifoldSpeed,
  manifoldLoopMode,
  manifoldEasing,
  manifoldShowTrails,
  onManifoldProgressSync,
  camera,
  onChangeCamera,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [size, setSize] = useState<{ w: number; h: number }>({ w: 720, h: 520 });
  const manifoldProgressRef = useRef<number>(manifoldProgress);
  const manifoldDirRef = useRef<1 | -1>(1);
  const onManifoldSyncRef = useRef(onManifoldProgressSync);
  onManifoldSyncRef.current = onManifoldProgressSync;

  // Keep internal animation cursor in sync whenever user scrubs or switches layer stops while paused
  useEffect(() => {
    if (!manifoldPlaying) {
      manifoldProgressRef.current = manifoldProgress;
    }
  }, [manifoldProgress, manifoldPlaying]);

  const dragRef = useRef<{
    mode: 'none' | 'orbit' | 'cut' | 'i-hat' | 'j-hat';
    startX: number;
    startY: number;
    startCam: Camera3D;
  }>({
    mode: 'none',
    startX: 0,
    startY: 0,
    startCam: camera,
  });

  // Track responsive canvas size cleanly
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const update = () => {
      const rect = el.getBoundingClientRect();
      const w = Math.max(300, Math.round(rect.width));
      const h = Math.max(340, Math.min(495, Math.round(rect.width * 0.62)));
      setSize((prev) => (prev.w === w && prev.h === h ? prev : { w, h }));
    };
    update();
    const ro = new ResizeObserver(update);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const is3DMode =
    (chapterId === 'impossible-cut' && peek3D >= 0.05) ||
    chapterId === 'activation-fold' ||
    chapterId === 'hidden-bowl' ||
    chapterId === 'output-slice' ||
    chapterId === 'deep-bridge';

  // Coordinate helpers for 2D modes (Chapter 1 & Chapter 2)
  const toCanvas2D = (x: number, y: number, w: number, h: number, range = 1.35): Vec2 => {
    const pad = 28;
    const side = Math.min(w, h) - pad * 2;
    const cx = w * 0.5;
    const cy = h * 0.5;
    return {
      x: cx + (x / range) * (side * 0.5),
      y: cy - (y / range) * (side * 0.5),
    };
  };

  const fromCanvas2D = (px: number, py: number, w: number, h: number, range = 1.35): Vec2 => {
    const pad = 28;
    const side = Math.min(w, h) - pad * 2;
    const cx = w * 0.5;
    const cy = h * 0.5;
    return {
      x: ((px - cx) / (side * 0.5)) * range,
      y: -((py - cy) / (side * 0.5)) * range,
    };
  };

  // Dedicated uninterrupted 60fps playback loop for Manifold Flow so throttled HUD state updates never tear down the RAF loop
  useEffect(() => {
    if (!manifoldFlowEnabled || !manifoldPlaying) return;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(size.w * dpr);
    canvas.height = Math.round(size.h * dpr);
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const maxStage = Math.max(1, manifoldSequence.keyframes.length - 1);
    let rafId = 0;
    let lastTime = performance.now();
    let lastSyncTime = 0;
    let pauseUntil = 0;
    let wrapAfterPause = false;

    const stepManifold = (now: number) => {
      const dtSec = Math.min(0.25, Math.max(0, (now - lastTime) / 1000));
      lastTime = now;

      if (now >= pauseUntil) {
        if (manifoldLoopMode === 'loop' && wrapAfterPause) {
          wrapAfterPause = false;
          manifoldProgressRef.current = 0;
        } else {
          const delta = dtSec * 0.78 * manifoldSpeed * manifoldDirRef.current;
          let nextProg = manifoldProgressRef.current + delta;

          if (manifoldLoopMode === 'ping-pong') {
            if (nextProg >= maxStage) {
              nextProg = maxStage;
              manifoldDirRef.current = -1;
              pauseUntil = now + 720;
            } else if (nextProg <= 0) {
              nextProg = 0;
              manifoldDirRef.current = 1;
              pauseUntil = now + 520;
            }
          } else {
            if (nextProg >= maxStage) {
              nextProg = maxStage;
              wrapAfterPause = true;
              pauseUntil = now + 850;
            }
          }
          manifoldProgressRef.current = nextProg;
        }
      }

      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.fillStyle = '#ffffff';
      ctx.fillRect(0, 0, size.w, size.h);

      const frame = sampleManifoldFlow(
        manifoldSequence,
        manifoldProgressRef.current,
        manifoldEasing
      );
      if (!is3DMode) {
        renderManifoldFlow2D(
          ctx,
          size.w,
          size.h,
          manifoldSequence,
          frame,
          manifoldEasing,
          manifoldShowTrails,
          toCanvas2D
        );
      } else {
        renderManifoldFlow3D(
          ctx,
          size.w,
          size.h,
          camera,
          manifoldSequence,
          frame,
          showZeroSlice
        );
      }

      if (now - lastSyncTime >= 85) {
        lastSyncTime = now;
        onManifoldSyncRef.current(manifoldProgressRef.current, frame);
      }
      rafId = requestAnimationFrame(stepManifold);
    };

    rafId = requestAnimationFrame(stepManifold);
    return () => {
      if (rafId) cancelAnimationFrame(rafId);
    };
  }, [
    manifoldFlowEnabled,
    manifoldPlaying,
    manifoldSequence,
    manifoldSpeed,
    manifoldLoopMode,
    manifoldEasing,
    manifoldShowTrails,
    is3DMode,
    camera,
    showZeroSlice,
    size,
  ]);

  // Main render effect (static chapters, manual Manifold Flow scrub, and Epoch Grid interpolation)
  useEffect(() => {
    if (manifoldFlowEnabled && manifoldPlaying) {
      return;
    }
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(size.w * dpr);
    canvas.height = Math.round(size.h * dpr);

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let rafId = 0;

    const drawAnimatedGridFrame = (now: number) => {
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.fillStyle = '#ffffff';
      ctx.fillRect(0, 0, size.w, size.h);

      const elapsed = Math.max(0, now - liveGridTransitionStart);
      const rawT = liveGridTransitionMs > 0 ? Math.min(1, elapsed / liveGridTransitionMs) : 1;
      // Smooth cubic ease-out between epoch keyframes
      const easedT = 1 - Math.pow(1 - rawT, 3);
      const blended = interpolateWarpedGrid(liveGridFrom, liveGridTo, easedT);

      if (!is3DMode) {
        renderAnimatedGrid2D(ctx, size.w, size.h, blended, liveGridMorph, toCanvas2D);
      } else if (chapterId === 'hidden-bowl' && chapter4View === 'hidden3d') {
        renderAnimatedGridHidden3D(ctx, size.w, size.h, camera, blended, liveGridMorph);
      } else {
        renderAnimatedGrid3DSurface(
          ctx,
          size.w,
          size.h,
          camera,
          blended,
          liveGridMorph,
          showZeroSlice
        );
      }

      if (rawT < 1) {
        rafId = requestAnimationFrame(drawAnimatedGridFrame);
      }
    };

    if (manifoldFlowEnabled) {
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.fillStyle = '#ffffff';
      ctx.fillRect(0, 0, size.w, size.h);

      const frame = sampleManifoldFlow(manifoldSequence, manifoldProgress, manifoldEasing);
      if (!is3DMode) {
        renderManifoldFlow2D(
          ctx,
          size.w,
          size.h,
          manifoldSequence,
          frame,
          manifoldEasing,
          manifoldShowTrails,
          toCanvas2D
        );
      } else {
        renderManifoldFlow3D(
          ctx,
          size.w,
          size.h,
          camera,
          manifoldSequence,
          frame,
          showZeroSlice
        );
      }
      return;
    }

    if (animatedGridEnabled) {
      drawAnimatedGridFrame(performance.now());
      return () => {
        if (rafId) cancelAnimationFrame(rafId);
      };
    }

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Clean light scientific canvas background
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, size.w, size.h);

    // === CHAPTER 1: 2D IMPOSSIBLE CUT OR 3D GRAVITY WELL PEEK ===
    if (chapterId === 'impossible-cut') {
      if (peek3D < 0.05) {
        const range = 1.12;
        const cut = evaluateLinearCut(ringsData, cutAngle, cutBias, range);

        // Shade the two half-planes cleanly
        const tl = toCanvas2D(-range, range, size.w, size.h, range);
        const br = toCanvas2D(range, -range, size.w, size.h, range);
        const side = br.x - tl.x;

        ctx.save();
        ctx.beginPath();
        ctx.rect(tl.x, tl.y, side, side);
        ctx.clip();

        // Fill subtle half-plane tint via coarse cells (crisp & instant)
        const cells = 32;
        const cellW = side / cells;
        for (let r = 0; r < cells; r++) {
          for (let c = 0; c < cells; c++) {
            const x = -range + ((c + 0.5) / cells) * (range * 2);
            const y = range - ((r + 0.5) / cells) * (range * 2);
            const z = cut.w1 * x + cut.w2 * y + cut.bias;
            ctx.fillStyle = z >= 0 ? 'rgba(217, 119, 6, 0.11)' : 'rgba(2, 132, 199, 0.11)';
            ctx.fillRect(tl.x + c * cellW, tl.y + r * cellW, cellW + 0.6, cellW + 0.6);
          }
        }

        // Coordinate grid
        ctx.strokeStyle = 'rgba(148, 163, 184, 0.25)';
        ctx.lineWidth = 1;
        for (const v of [-1, -0.5, 0, 0.5, 1]) {
          const a = toCanvas2D(v, -range, size.w, size.h, range);
          const b = toCanvas2D(v, range, size.w, size.h, range);
          ctx.beginPath();
          ctx.moveTo(a.x, a.y);
          ctx.lineTo(b.x, b.y);
          ctx.stroke();

          const c = toCanvas2D(-range, v, size.w, size.h, range);
          const d = toCanvas2D(range, v, size.w, size.h, range);
          ctx.beginPath();
          ctx.moveTo(c.x, c.y);
          ctx.lineTo(d.x, d.y);
          ctx.stroke();
        }

        // Straight boundary line
        if (cut.segment) {
          const s0 = toCanvas2D(cut.segment[0].x, cut.segment[0].y, size.w, size.h, range);
          const s1 = toCanvas2D(cut.segment[1].x, cut.segment[1].y, size.w, size.h, range);
          ctx.beginPath();
          ctx.moveTo(s0.x, s0.y);
          ctx.lineTo(s1.x, s1.y);
          ctx.strokeStyle = '#0f172a';
          ctx.lineWidth = 2.6;
          ctx.stroke();

          // Interactive handle at closest point on line to origin
          const hx = -cut.bias * cut.w1;
          const hy = -cut.bias * cut.w2;
          const hPt = toCanvas2D(clamp(hx, -0.9, 0.9), clamp(hy, -0.9, 0.9), size.w, size.h, range);
          ctx.beginPath();
          ctx.arc(hPt.x, hPt.y, 7, 0, Math.PI * 2);
          ctx.fillStyle = '#0f172a';
          ctx.fill();
          ctx.strokeStyle = '#ffffff';
          ctx.lineWidth = 2;
          ctx.stroke();
        }

        // Data points (mark misclassified points with subtle red ring)
        let directCorrect = 0;
        for (const p of ringsData) {
          const pred = cut.w1 * p.x + cut.w2 * p.y + cut.bias >= 0 ? 1 : 0;
          if (pred === p.label) directCorrect++;
        }
        const flip = directCorrect < ringsData.length / 2;

        for (const p of ringsData) {
          const pt = toCanvas2D(p.x, p.y, size.w, size.h, range);
          const rawPred = cut.w1 * p.x + cut.w2 * p.y + cut.bias >= 0 ? 1 : 0;
          const pred = flip ? (1 - rawPred) : rawPred;
          drawClassMarker(ctx, pt.x, pt.y, p.label, 4.3, pred !== p.label);
        }

        ctx.restore();

        // Clean border frame
        ctx.strokeStyle = '#cbd5e1';
        ctx.lineWidth = 1;
        ctx.strokeRect(tl.x, tl.y, side, side);
      } else {
        // 3D Gravity Well peek (interpolated by peek3D from flat to deep bowl)
        const depthScale = peek3D;
        render3DSurfaceScene(ctx, size.w, size.h, camera, {
          res: 30,
          bound: GRID_BOUND,
          zScale: 0.19 * depthScale,
          evalZ: (x, y) => evaluateBowlPoint(x, y, bowlParams).logit,
          showZeroPlane: true,
          showFloorShadow: true,
          highlightZeroCrease: true,
          points: ringsData,
          pointZ: (p) => evaluateBowlPoint(p.x, p.y, bowlParams).logit,
        });
      }
      return;
    }

    // === CHAPTER 2: 2x2 MATRIX TRANSFORMATION ===
    if (chapterId === 'matrix-transform') {
      const range = 2.25;
      const tl = toCanvas2D(-range, range, size.w, size.h, range);
      const br = toCanvas2D(range, -range, size.w, size.h, range);
      const side = br.x - tl.x;

      ctx.save();
      ctx.beginPath();
      ctx.rect(tl.x, tl.y, side, side);
      ctx.clip();

      // 1. Ghost original reference grid
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.22)';
      ctx.lineWidth = 1;
      for (let k = -4; k <= 4; k++) {
        const v = k * 0.5;
        const a = toCanvas2D(v, -range, size.w, size.h, range);
        const b = toCanvas2D(v, range, size.w, size.h, range);
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
        ctx.stroke();

        const c = toCanvas2D(-range, v, size.w, size.h, range);
        const d = toCanvas2D(range, v, size.w, size.h, range);
        ctx.beginPath();
        ctx.moveTo(c.x, c.y);
        ctx.lineTo(d.x, d.y);
        ctx.stroke();
      }

      // 2. Transformed linear grid (parallel lines stay parallel!)
      const det = determinant2D(matrix);
      for (let k = -4; k <= 4; k++) {
        const v = k * 0.5;
        const isAxis = k === 0;
        ctx.strokeStyle = isAxis ? 'rgba(15, 23, 42, 0.42)' : 'rgba(2, 132, 199, 0.26)';
        ctx.lineWidth = isAxis ? 1.5 : 1;

        const vA = applyAffine2D(v, -2.4, matrix, biasVec, matrixBlend);
        const vB = applyAffine2D(v, 2.4, matrix, biasVec, matrixBlend);
        const cA = toCanvas2D(vA.x, vA.y, size.w, size.h, range);
        const cB = toCanvas2D(vB.x, vB.y, size.w, size.h, range);
        ctx.beginPath();
        ctx.moveTo(cA.x, cA.y);
        ctx.lineTo(cB.x, cB.y);
        ctx.stroke();

        const hA = applyAffine2D(-2.4, v, matrix, biasVec, matrixBlend);
        const hB = applyAffine2D(2.4, v, matrix, biasVec, matrixBlend);
        const rA = toCanvas2D(hA.x, hA.y, size.w, size.h, range);
        const rB = toCanvas2D(hB.x, hB.y, size.w, size.h, range);
        ctx.beginPath();
        ctx.moveTo(rA.x, rA.y);
        ctx.lineTo(rB.x, rB.y);
        ctx.stroke();
      }

      // 3. Unit square transformed into parallelogram (visualizes det(W))
      const u0 = applyAffine2D(0, 0, matrix, biasVec, matrixBlend);
      const u1 = applyAffine2D(1, 0, matrix, biasVec, matrixBlend);
      const u2 = applyAffine2D(1, 1, matrix, biasVec, matrixBlend);
      const u3 = applyAffine2D(0, 1, matrix, biasVec, matrixBlend);
      const q0 = toCanvas2D(u0.x, u0.y, size.w, size.h, range);
      const q1 = toCanvas2D(u1.x, u1.y, size.w, size.h, range);
      const q2 = toCanvas2D(u2.x, u2.y, size.w, size.h, range);
      const q3 = toCanvas2D(u3.x, u3.y, size.w, size.h, range);

      ctx.beginPath();
      ctx.moveTo(q0.x, q0.y);
      ctx.lineTo(q1.x, q1.y);
      ctx.lineTo(q2.x, q2.y);
      ctx.lineTo(q3.x, q3.y);
      ctx.closePath();
      ctx.fillStyle =
        Math.abs(det) < 0.08
          ? 'rgba(220, 38, 38, 0.16)'
          : det < 0
            ? 'rgba(217, 119, 6, 0.16)'
            : 'rgba(2, 132, 199, 0.14)';
      ctx.fill();
      ctx.strokeStyle =
        Math.abs(det) < 0.08
          ? 'rgba(220, 38, 38, 0.55)'
          : det < 0
            ? 'rgba(217, 119, 6, 0.55)'
            : 'rgba(2, 132, 199, 0.55)';
      ctx.lineWidth = 1.4;
      ctx.stroke();

      // 4. Optional Concentric Rings data transforming linearly along with space
      if (showMatrixPoints) {
        for (const p of ringsData) {
          const tp = applyAffine2D(p.x, p.y, matrix, biasVec, matrixBlend);
          const cp = toCanvas2D(tp.x, tp.y, size.w, size.h, range);
          drawClassMarker(ctx, cp.x, cp.y, p.label, 3.6);
        }
      }

      // 5. Basis vectors î (Column 1) and ĵ (Column 2) with draggable handles
      const drawArrow = (
        from: Vec2,
        to: Vec2,
        color: string,
        label: string
      ) => {
        ctx.beginPath();
        ctx.moveTo(from.x, from.y);
        ctx.lineTo(to.x, to.y);
        ctx.strokeStyle = color;
        ctx.lineWidth = 3;
        ctx.stroke();

        // Arrowhead + draggable knob
        ctx.beginPath();
        ctx.arc(to.x, to.y, 7.5, 0, Math.PI * 2);
        ctx.fillStyle = color;
        ctx.fill();
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 2;
        ctx.stroke();

        ctx.font = '700 12px "IBM Plex Mono", monospace';
        ctx.fillStyle = color;
        ctx.fillText(label, to.x + 10, to.y - 8);
      };

      drawArrow(q0, q1, '#0284c7', 'î');
      drawArrow(q0, q3, '#d97706', 'ĵ');

      // Origin dot
      ctx.beginPath();
      ctx.arc(q0.x, q0.y, 4.5, 0, Math.PI * 2);
      ctx.fillStyle = '#0f172a';
      ctx.fill();

      ctx.restore();
      ctx.strokeStyle = '#cbd5e1';
      ctx.lineWidth = 1;
      ctx.strokeRect(tl.x, tl.y, side, side);
      return;
    }

    // === CHAPTER 3: SINGLE NEURON ACTIVATION FOLD ===
    if (chapterId === 'activation-fold') {
      render3DSurfaceScene(ctx, size.w, size.h, camera, {
        res: 30,
        bound: GRID_BOUND,
        zScale: foldActivation === 'relu' || foldActivation === 'linear' ? 0.28 : 0.62,
        evalZ: (x, y) =>
          evaluateSingleNeuronFold(x, y, foldAngle, foldBias, foldActivation, foldStrength)
            .blendedHeight,
        evalColorValue: (x, y) =>
          evaluateSingleNeuronFold(x, y, foldAngle, foldBias, foldActivation, foldStrength)
            .preActivation,
        showZeroPlane: true,
        showFloorShadow: true,
        highlightZeroCrease: true,
        pointHighlightFlat: foldActivation === 'relu',
      });
      return;
    }

    // === CHAPTER 4: BUILDING THE BOWL (3D SURFACE OR 3D HIDDEN SPACE) ===
    if (chapterId === 'hidden-bowl') {
      if (chapter4View === 'hidden3d') {
        renderHiddenSpace3D(ctx, size.w, size.h, camera, ringsData, bowlParams);
        return;
      }

      const neurons = getBowlNeurons(bowlParams);
      const activeLines = neurons
        .filter((_, idx) => bowlParams.activeMask[idx] ?? true)
        .map((n) => ({
          w1: n.w1,
          w2: n.w2,
          bias: n.bias,
          color: n.color,
          label: n.label,
        }));

      render3DSurfaceScene(ctx, size.w, size.h, camera, {
        res: 30,
        bound: GRID_BOUND,
        zScale: 0.22,
        // Shift slightly down (-0.85) so the flat center rests visibly like a pocket and ramps rise upward
        evalZ: (x, y) => evaluateBowlPoint(x, y, bowlParams).summedRamp - 0.85,
        evalColorValue: (x, y) => evaluateBowlPoint(x, y, bowlParams).summedRamp - 0.85,
        showZeroPlane: false,
        showFloorShadow: true,
        highlightZeroCrease: false,
        points: ringsData,
        pointZ: (p) => evaluateBowlPoint(p.x, p.y, bowlParams).summedRamp - 0.85,
        pointHighlightFlat: true,
        baseLines: activeLines,
      });
      return;
    }

    // === CHAPTER 5 & CHAPTER 6: FULL GRAVITY WELL + z = 0 SLICE + SIGMOID SQUASH ===
    render3DSurfaceScene(ctx, size.w, size.h, camera, {
      res: 30,
      bound: GRID_BOUND,
      zScale: 0.19,
      evalZ: (x, y) => evaluateBowlPoint(x, y, bowlParams).displayHeight,
      evalColorValue: (x, y) => evaluateBowlPoint(x, y, bowlParams).logit,
      showZeroPlane: showZeroSlice,
      showFloorShadow: true,
      highlightZeroCrease: showZeroSlice,
      points: ringsData,
      pointZ: (p) => evaluateBowlPoint(p.x, p.y, bowlParams).displayHeight,
    });
  }, [
    chapterId,
    ringsData,
    cutAngle,
    cutBias,
    peek3D,
    matrix,
    biasVec,
    matrixBlend,
    showMatrixPoints,
    foldAngle,
    foldBias,
    foldActivation,
    foldStrength,
    bowlParams,
    chapter4View,
    showZeroSlice,
    animatedGridEnabled,
    liveGridFrom,
    liveGridTo,
    liveGridTransitionStart,
    liveGridTransitionMs,
    liveGridMorph,
    manifoldFlowEnabled,
    manifoldSequence,
    manifoldProgress,
    manifoldPlaying,
    manifoldSpeed,
    manifoldLoopMode,
    manifoldEasing,
    manifoldShowTrails,
    is3DMode,
    camera,
    size,
  ]);

  // Pointer interaction: orbit 3D camera, drag Chapter 1 cut line, or drag Chapter 2 basis vectors î / ĵ
  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const py = e.clientY - rect.top;

    if (is3DMode) {
      canvas.setPointerCapture(e.pointerId);
      dragRef.current = {
        mode: 'orbit',
        startX: e.clientX,
        startY: e.clientY,
        startCam: camera,
      };
      return;
    }

    if (animatedGridEnabled || manifoldFlowEnabled) {
      return;
    }

    if (chapterId === 'impossible-cut') {
      canvas.setPointerCapture(e.pointerId);
      dragRef.current = {
        mode: 'cut',
        startX: e.clientX,
        startY: e.clientY,
        startCam: camera,
      };
      const coord = fromCanvas2D(px, py, size.w, size.h, 1.12);
      const nextAngle = Math.atan2(coord.y, coord.x);
      const nextBias = clamp(-Math.hypot(coord.x, coord.y), -0.95, 0.95);
      onChangeCut(nextAngle, Number(nextBias.toFixed(2)));
      return;
    }

    if (chapterId === 'matrix-transform') {
      const range = 2.25;
      const iTip = toCanvas2D(
        matrix.a + biasVec.x,
        matrix.c + biasVec.y,
        size.w,
        size.h,
        range
      );
      const jTip = toCanvas2D(
        matrix.b + biasVec.x,
        matrix.d + biasVec.y,
        size.w,
        size.h,
        range
      );
      const distI = Math.hypot(px - iTip.x, py - iTip.y);
      const distJ = Math.hypot(px - jTip.x, py - jTip.y);
      if (distI < 24 || distJ < 24) {
        canvas.setPointerCapture(e.pointerId);
        dragRef.current = {
          mode: distI <= distJ ? 'i-hat' : 'j-hat',
          startX: e.clientX,
          startY: e.clientY,
          startCam: camera,
        };
      }
    }
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const d = dragRef.current;
    if (d.mode === 'none') return;
    const canvas = canvasRef.current;
    if (!canvas) return;

    if (d.mode === 'orbit') {
      const dx = e.clientX - d.startX;
      const dy = e.clientY - d.startY;
      onChangeCamera({
        yaw: d.startCam.yaw + dx * 0.008,
        pitch: clamp(d.startCam.pitch + dy * 0.006, 0.14, 1.45),
        zoom: d.startCam.zoom,
      });
      return;
    }

    const rect = canvas.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const py = e.clientY - rect.top;

    if (d.mode === 'cut') {
      const coord = fromCanvas2D(px, py, size.w, size.h, 1.12);
      const nextAngle = Math.atan2(coord.y, coord.x);
      const dist = Math.hypot(coord.x, coord.y);
      const nextBias = clamp(-dist, -0.95, 0.95);
      onChangeCut(nextAngle, Number(nextBias.toFixed(2)));
      return;
    }

    if (d.mode === 'i-hat' || d.mode === 'j-hat') {
      const coord = fromCanvas2D(px, py, size.w, size.h, 2.25);
      const rx = clamp(Number((coord.x - biasVec.x).toFixed(2)), -1.8, 1.8);
      const ry = clamp(Number((coord.y - biasVec.y).toFixed(2)), -1.8, 1.8);
      if (d.mode === 'i-hat') {
        onChangeMatrix({ ...matrix, a: rx, c: ry });
      } else {
        onChangeMatrix({ ...matrix, b: rx, d: ry });
      }
    }
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (dragRef.current.mode !== 'none') {
      try {
        canvasRef.current?.releasePointerCapture(e.pointerId);
      } catch {
        // Ignore if capture already released
      }
      dragRef.current.mode = 'none';
    }
  };

  const stageMode = manifoldFlowEnabled
    ? 'manifold-flow'
    : animatedGridEnabled
      ? 'epoch-grid'
      : 'lesson';

  const interactionHint = manifoldFlowEnabled
    ? is3DMode
      ? 'Manifold flow · Drag to orbit 3D view as orthogonal grid lines curve and fold across hidden layers'
      : 'Manifold flow · Smoothly interpolates how blue (x₁) & amber (x₂) lines curve and fold through hidden layers'
    : animatedGridEnabled
      ? is3DMode
        ? 'Epoch grid · Drag to orbit 3D view while orthogonal lines warp across training epochs'
        : 'Epoch grid · Blue (x₁) & amber (x₂) orthogonal lines bend in real time during training'
      : is3DMode
        ? 'Drag canvas to orbit 3D view'
        : chapterId === 'matrix-transform'
          ? 'Drag the î (blue) or ĵ (amber) arrow tips to edit matrix W'
          : 'Click or drag anywhere on the plane to move the straight cut';

  return (
    <div
      ref={containerRef}
      className="relative w-full rounded-xl border border-slate-200 bg-white overflow-hidden"
    >
      <canvas
        ref={canvasRef}
        data-testid="space-transformation-canvas"
        data-chapter={chapterId}
        data-mode={is3DMode ? '3d' : '2d'}
        data-stage-mode={stageMode}
        data-animated-grid={animatedGridEnabled ? 'on' : 'off'}
        data-manifold-flow={manifoldFlowEnabled ? 'on' : 'off'}
        style={{ width: size.w, height: size.h }}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerUp}
        className={`block w-full touch-none select-none ${
          is3DMode
            ? 'cursor-grab active:cursor-grabbing'
            : animatedGridEnabled || manifoldFlowEnabled
              ? 'cursor-default'
              : 'cursor-crosshair'
        }`}
      />
      <div className="px-4 py-2.5 border-t border-slate-100 bg-slate-50/70 flex flex-wrap items-center justify-between gap-3 text-xs text-slate-500">
        <span>{interactionHint}</span>
        <div className="flex items-center gap-3 text-slate-600">
          {(animatedGridEnabled || manifoldFlowEnabled) && (
            <>
              <span className="inline-flex items-center gap-1.5">
                <span className="w-3 h-0.5 bg-sky-600 inline-block" aria-hidden="true" />
                <span>x₁ lines</span>
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="w-3 h-0.5 bg-amber-600 inline-block" aria-hidden="true" />
                <span>x₂ lines</span>
              </span>
              <span className="text-slate-300" aria-hidden="true">·</span>
            </>
          )}
          <span className="inline-flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-full bg-sky-600 inline-block" aria-hidden="true" />
            <span>Core (−1)</span>
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span
              className="w-2.5 h-2.5 bg-amber-600 inline-block rotate-45"
              aria-hidden="true"
            />
            <span>Outer Ring (+1)</span>
          </span>
        </div>
      </div>
    </div>
  );
};
