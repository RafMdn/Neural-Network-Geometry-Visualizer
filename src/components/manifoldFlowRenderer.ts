import type { Camera3D } from '../nn/surface3d';
import { projectSpacePoint3D, type Vec2 } from '../nn/spaceLesson';
import {
  evalCardinalSpline,
  type InterpolatedManifoldFrame,
  type ManifoldEasingMode,
  type ManifoldFlowSequence,
} from '../nn/manifoldFlow';

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function drawManifoldMarker(
  ctx: CanvasRenderingContext2D,
  sx: number,
  sy: number,
  label: 0 | 1,
  radius: number
) {
  ctx.save();
  if (label === 0) {
    ctx.beginPath();
    ctx.arc(sx, sy, radius, 0, Math.PI * 2);
    ctx.fillStyle = '#0284c7';
    ctx.fill();
    ctx.lineWidth = 1.25;
    ctx.strokeStyle = '#ffffff';
    ctx.stroke();
  } else {
    ctx.beginPath();
    ctx.moveTo(sx, sy - radius * 1.18);
    ctx.lineTo(sx + radius * 1.18, sy);
    ctx.lineTo(sx, sy + radius * 1.18);
    ctx.lineTo(sx - radius * 1.18, sy);
    ctx.closePath();
    ctx.fillStyle = '#d97706';
    ctx.fill();
    ctx.lineWidth = 1.25;
    ctx.strokeStyle = '#ffffff';
    ctx.stroke();
  }
  ctx.restore();
}

function manifoldFillColor(mz: number, opacity: number): string {
  const t = Math.tanh(mz * 1.15);
  let r: number;
  let g: number;
  let b: number;
  if (t < 0) {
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
  return `rgba(${r}, ${g}, ${b}, ${opacity.toFixed(3)})`;
}

/**
 * Computes segment endpoints of a straight line nx*x + ny*y + offset = 0 clipped to [-range, +range]^2.
 */
function clipLineToBox(
  nx: number,
  ny: number,
  offset: number,
  range: number
): [Vec2, Vec2] | null {
  const hits: Vec2[] = [];
  const pushUnique = (x: number, y: number) => {
    if (x < -range - 1e-5 || x > range + 1e-5 || y < -range - 1e-5 || y > range + 1e-5) {
      return;
    }
    for (const h of hits) {
      if (Math.hypot(h.x - x, h.y - y) < 1e-4) return;
    }
    hits.push({ x: clamp(x, -range, range), y: clamp(y, -range, range) });
  };

  if (Math.abs(ny) > 1e-6) {
    pushUnique(-range, -(nx * -range + offset) / ny);
    pushUnique(range, -(nx * range + offset) / ny);
  }
  if (Math.abs(nx) > 1e-6) {
    pushUnique(-(ny * -range + offset) / nx, -range);
    pushUnique(-(ny * range + offset) / nx, range);
  }
  if (hits.length < 2) return null;
  return [hits[0], hits[1]];
}

export function renderManifoldFlow2D(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  sequence: ManifoldFlowSequence,
  frame: InterpolatedManifoldFrame,
  easing: ManifoldEasingMode,
  showTrails: boolean,
  toCanvas2D: (x: number, y: number, w: number, h: number, range: number) => Vec2
) {
  const range = 1.15;
  const tl = toCanvas2D(-range, range, width, height, range);
  const br = toCanvas2D(range, -range, width, height, range);
  const side = br.x - tl.x;

  ctx.save();
  ctx.beginPath();
  ctx.rect(tl.x, tl.y, side, side);
  ctx.clip();

  // Clean subtle canvas tint
  ctx.fillStyle = '#fafcff';
  ctx.fillRect(tl.x, tl.y, side, side);

  // Fade in the exact final separating half-planes as we approach the final hidden layer
  if (frame.cutLine && frame.cutLineOpacity > 0.01) {
    const { nx, ny, offset } = frame.cutLine;
    const alpha = 0.085 * frame.cutLineOpacity;
    const cells = 28;
    const cellW = side / cells;
    for (let r = 0; r < cells; r++) {
      for (let c = 0; c < cells; c++) {
        const x = -range + ((c + 0.5) / cells) * (range * 2);
        const y = range - ((r + 0.5) / cells) * (range * 2);
        const val = nx * x + ny * y + offset;
        ctx.fillStyle =
          val >= 0
            ? `rgba(217, 119, 6, ${alpha.toFixed(3)})`
            : `rgba(2, 132, 199, ${alpha.toFixed(3)})`;
        ctx.fillRect(tl.x + c * cellW, tl.y + r * cellW, cellW + 0.6, cellW + 0.6);
      }
    }
  }

  // 1. Faint dashed reference of the original flat orthogonal Input Cartesian grid
  const inputKf = sequence.keyframes[0];
  ctx.save();
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.22)';
  ctx.lineWidth = 1;
  ctx.setLineDash([3, 4]);
  for (let i = 0; i < inputKf.verticalLines.length; i++) {
    const col = inputKf.verticalLines[i];
    const p0 = toCanvas2D(col[0].mx, col[0].my, width, height, range);
    const p1 = toCanvas2D(col[col.length - 1].mx, col[col.length - 1].my, width, height, range);
    ctx.beginPath();
    ctx.moveTo(p0.x, p0.y);
    ctx.lineTo(p1.x, p1.y);
    ctx.stroke();
  }
  for (let i = 0; i < inputKf.horizontalLines.length; i++) {
    const row = inputKf.horizontalLines[i];
    const p0 = toCanvas2D(row[0].mx, row[0].my, width, height, range);
    const p1 = toCanvas2D(row[row.length - 1].mx, row[row.length - 1].my, width, height, range);
    ctx.beginPath();
    ctx.moveTo(p0.x, p0.y);
    ctx.lineTo(p1.x, p1.y);
    ctx.stroke();
  }
  ctx.restore();

  // 2. Optional lightweight curved trajectory trails for landmark grid intersections from Input -> current progress
  if (showTrails && frame.progress > 0.04) {
    const kfs = sequence.keyframes;
    const maxStage = Math.max(1, kfs.length - 1);
    const lineCount = frame.verticalLines.length;
    const samples = frame.verticalLines[0].length;
    const lineStep = Math.max(1, Math.floor((lineCount - 1) / 2));
    const sampleStep = Math.max(1, Math.floor((samples - 1) / 2));
    const trailSteps = Math.max(8, Math.min(20, Math.ceil(frame.progress * 7)));

    const evalPointAt = (lineIdx: number, sampleIdx: number, prog: number): Vec2 => {
      const c = clamp(prog, 0, maxStage);
      const seg = Math.min(Math.floor(c), Math.max(0, maxStage - 1));
      const u = c - seg;
      const v0 = kfs[Math.max(0, seg - 1)].verticalLines[lineIdx][sampleIdx];
      const v1 = kfs[seg].verticalLines[lineIdx][sampleIdx];
      const v2 = kfs[Math.min(maxStage, seg + 1)].verticalLines[lineIdx][sampleIdx];
      const v3 = kfs[Math.min(maxStage, seg + 2)].verticalLines[lineIdx][sampleIdx];
      if (easing === 'smoothstep') {
        const su = u * u * (3 - 2 * u);
        return {
          x: v1.mx + (v2.mx - v1.mx) * su,
          y: v1.my + (v2.my - v1.my) * su,
        };
      }
      if (easing === 'linear') {
        return {
          x: v1.mx + (v2.mx - v1.mx) * u,
          y: v1.my + (v2.my - v1.my) * u,
        };
      }
      return {
        x: evalCardinalSpline(v0.mx, v1.mx, v2.mx, v3.mx, u, 0.38),
        y: evalCardinalSpline(v0.my, v1.my, v2.my, v3.my, u, 0.38),
      };
    };

    ctx.save();
    ctx.strokeStyle = 'rgba(71, 85, 105, 0.24)';
    ctx.lineWidth = 1.25;
    for (let i = 0; i < lineCount; i += lineStep) {
      for (let s = 0; s < samples; s += sampleStep) {
        ctx.beginPath();
        for (let tIdx = 0; tIdx <= trailSteps; tIdx++) {
          const tVal = (tIdx / trailSteps) * frame.progress;
          const mp = evalPointAt(i, s, tVal);
          const pt = toCanvas2D(mp.x, mp.y, width, height, range);
          if (tIdx === 0) ctx.moveTo(pt.x, pt.y);
          else ctx.lineTo(pt.x, pt.y);
        }
        ctx.stroke();
      }
    }
    ctx.restore();
  }

  // 3. Interpolated vertical coordinate curves (constant x1, azure blue)
  const midLine = Math.floor(frame.verticalLines.length / 2);
  for (let i = 0; i < frame.verticalLines.length; i++) {
    const col = frame.verticalLines[i];
    ctx.beginPath();
    for (let s = 0; s < col.length; s++) {
      const pt = toCanvas2D(col[s].mx, col[s].my, width, height, range);
      if (s === 0) ctx.moveTo(pt.x, pt.y);
      else ctx.lineTo(pt.x, pt.y);
    }
    ctx.strokeStyle = i === midLine ? '#0284c7' : 'rgba(2, 132, 199, 0.68)';
    ctx.lineWidth = i === midLine ? 2.4 : 1.4;
    ctx.stroke();
  }

  // 4. Interpolated horizontal coordinate curves (constant x2, warm amber)
  for (let i = 0; i < frame.horizontalLines.length; i++) {
    const row = frame.horizontalLines[i];
    ctx.beginPath();
    for (let s = 0; s < row.length; s++) {
      const pt = toCanvas2D(row[s].mx, row[s].my, width, height, range);
      if (s === 0) ctx.moveTo(pt.x, pt.y);
      else ctx.lineTo(pt.x, pt.y);
    }
    ctx.strokeStyle = i === midLine ? '#d97706' : 'rgba(217, 119, 6, 0.68)';
    ctx.lineWidth = i === midLine ? 2.4 : 1.4;
    ctx.stroke();
  }

  // 5. Crisp intersection knots so curvature and folding are unmistakable
  const lineCount = frame.verticalLines.length;
  const samples = frame.verticalLines[0].length;
  const stride = Math.max(1, Math.round((samples - 1) / (lineCount - 1)));
  ctx.fillStyle = 'rgba(15, 23, 42, 0.42)';
  for (let i = 0; i < lineCount; i++) {
    for (let j = 0; j < lineCount; j++) {
      const sIdx = Math.min(samples - 1, j * stride);
      const v = frame.verticalLines[i][sIdx];
      const pt = toCanvas2D(v.mx, v.my, width, height, range);
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, 1.8, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  // 6. Exact linear separating cut fading in cleanly at the final hidden layer
  if (frame.cutLine && frame.cutLineOpacity > 0.02) {
    const seg = clipLineToBox(frame.cutLine.nx, frame.cutLine.ny, frame.cutLine.offset, range);
    if (seg) {
      const a = toCanvas2D(seg[0].x, seg[0].y, width, height, range);
      const b = toCanvas2D(seg[1].x, seg[1].y, width, height, range);
      ctx.save();
      ctx.globalAlpha = frame.cutLineOpacity;
      ctx.strokeStyle = '#0f172a';
      ctx.lineWidth = 2;
      ctx.setLineDash([6, 5]);
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
      ctx.stroke();
      ctx.setLineDash([]);

      // Place clean haloed label near the top endpoint inside the square
      const topPt = a.y <= b.y ? a : b;
      const label = 'z = 0 linear cut';
      ctx.font = '600 11px "IBM Plex Mono", monospace';
      const tw = ctx.measureText(label).width;
      const lx = clamp(topPt.x + 8, tl.x + 8, br.x - tw - 10);
      const ly = clamp(topPt.y + 18, tl.y + 20, br.y - 10);
      ctx.fillStyle = 'rgba(255, 255, 255, 0.88)';
      ctx.fillRect(lx - 4, ly - 11, tw + 8, 15);
      ctx.fillStyle = '#0f172a';
      ctx.fillText(label, lx, ly);
      ctx.restore();
    }
  }

  // 7. Concentric Rings points riding smoothly on the folding manifold
  for (let i = 0; i < frame.points.length; i++) {
    const p = frame.points[i];
    const pt = toCanvas2D(p.mx, p.my, width, height, range);
    drawManifoldMarker(ctx, pt.x, pt.y, p.label, 3.8);
  }

  // 8. Subtle inline stage tag inside top-left of square frame
  ctx.save();
  ctx.font = '600 11px "IBM Plex Mono", monospace';
  const stageText = frame.stageLabel;
  const sw = ctx.measureText(stageText).width;
  ctx.fillStyle = 'rgba(255, 255, 255, 0.9)';
  ctx.fillRect(tl.x + 8, tl.y + 8, sw + 12, 20);
  ctx.strokeStyle = '#e2e8f0';
  ctx.lineWidth = 1;
  ctx.strokeRect(tl.x + 8, tl.y + 8, sw + 12, 20);
  ctx.fillStyle = '#0f172a';
  ctx.fillText(stageText, tl.x + 14, tl.y + 21);
  ctx.restore();

  ctx.restore();

  // Crisp outer square frame
  ctx.strokeStyle = '#e2e8f0';
  ctx.lineWidth = 1;
  ctx.strokeRect(tl.x, tl.y, side, side);
}

export function renderManifoldFlow3D(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  camera: Camera3D,
  sequence: ManifoldFlowSequence,
  frame: InterpolatedManifoldFrame,
  showZeroSlice: boolean
) {
  const bound = 0.88;
  const floorZ = -0.78;
  const zHeightScale = 0.72;
  const mapZ3D = (mz: number) => clamp(mz * zHeightScale, -0.68, 0.82);

  // 1. Flat orthogonal reference floor grid (shows the flat Input plane beneath the folding sheet)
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
  ctx.fillStyle = 'rgba(241, 245, 249, 0.84)';
  ctx.fill();
  ctx.strokeStyle = '#cbd5e1';
  ctx.lineWidth = 1;
  ctx.stroke();

  const inputKf = sequence.keyframes[0];
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.34)';
  ctx.lineWidth = 0.9;
  for (let i = 0; i < inputKf.verticalLines.length; i++) {
    const xVal = clamp(inputKf.verticalLines[i][0].mx, -bound, bound);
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

  // 2. Depth-sorted translucent manifold surface fill between grid intersections
  const lineCount = frame.verticalLines.length;
  const samples = frame.verticalLines[0].length;
  const stride = Math.max(1, Math.round((samples - 1) / (lineCount - 1)));
  const gridProj: ReturnType<typeof projectSpacePoint3D>[][] = [];
  const gridMz: number[][] = [];
  for (let i = 0; i < lineCount; i++) {
    const colProj: ReturnType<typeof projectSpacePoint3D>[] = [];
    const colMz: number[] = [];
    for (let j = 0; j < lineCount; j++) {
      const sIdx = Math.min(samples - 1, j * stride);
      const v = frame.verticalLines[i][sIdx];
      colProj.push(projectSpacePoint3D(v.mx, v.my, mapZ3D(v.mz), camera, width, height));
      colMz.push(v.mz);
    }
    gridProj.push(colProj);
    gridMz.push(colMz);
  }

  interface ManifoldQuad {
    p00: ReturnType<typeof projectSpacePoint3D>;
    p10: ReturnType<typeof projectSpacePoint3D>;
    p11: ReturnType<typeof projectSpacePoint3D>;
    p01: ReturnType<typeof projectSpacePoint3D>;
    avgDepth: number;
    avgZ: number;
  }
  const quads: ManifoldQuad[] = [];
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
        avgZ: (gridMz[i][j] + gridMz[i + 1][j] + gridMz[i + 1][j + 1] + gridMz[i][j + 1]) * 0.25,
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
    ctx.fillStyle = manifoldFillColor(quad.avgZ, 0.38);
    ctx.fill();
  }

  // 3. Crisp blue (x1) & amber (x2) coordinate curves folding in 3D hidden manifold space
  const midIdx = Math.floor(lineCount / 2);
  for (let i = 0; i < lineCount; i++) {
    const col = frame.verticalLines[i];
    ctx.beginPath();
    for (let s = 0; s < col.length; s++) {
      const v = col[s];
      const pt = projectSpacePoint3D(v.mx, v.my, mapZ3D(v.mz), camera, width, height);
      if (s === 0) ctx.moveTo(pt.sx, pt.sy);
      else ctx.lineTo(pt.sx, pt.sy);
    }
    ctx.strokeStyle = i === midIdx ? '#0284c7' : 'rgba(2, 132, 199, 0.76)';
    ctx.lineWidth = i === midIdx ? 2.5 : 1.5;
    ctx.stroke();
  }

  for (let i = 0; i < frame.horizontalLines.length; i++) {
    const row = frame.horizontalLines[i];
    ctx.beginPath();
    for (let s = 0; s < row.length; s++) {
      const v = row[s];
      const pt = projectSpacePoint3D(v.mx, v.my, mapZ3D(v.mz), camera, width, height);
      if (s === 0) ctx.moveTo(pt.sx, pt.sy);
      else ctx.lineTo(pt.sx, pt.sy);
    }
    ctx.strokeStyle = i === midIdx ? '#d97706' : 'rgba(217, 119, 6, 0.76)';
    ctx.lineWidth = i === midIdx ? 2.5 : 1.5;
    ctx.stroke();
  }

  // 4. Optional translucent z = 0 slicing plane
  if (showZeroSlice && frame.progress > 0.12) {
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
    ctx.fillStyle = 'rgba(15, 23, 42, 0.045)';
    ctx.fill();
    ctx.strokeStyle = 'rgba(15, 23, 42, 0.42)';
    ctx.lineWidth = 1.2;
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

  // 5. Dataset points riding smoothly on the 3D manifold
  const pts3D = frame.points.map((p) => {
    const zClamped = mapZ3D(p.mz);
    const pt = projectSpacePoint3D(p.mx, p.my, zClamped, camera, width, height);
    const base = projectSpacePoint3D(p.mx, p.my, 0, camera, width, height);
    return { p, pt, base };
  });
  pts3D.sort((a, b) => a.pt.depth - b.pt.depth);
  for (let i = 0; i < pts3D.length; i++) {
    const { p, pt, base } = pts3D[i];
    if (showZeroSlice && Math.abs(p.mz) > 0.04) {
      ctx.beginPath();
      ctx.moveTo(base.sx, base.sy);
      ctx.lineTo(pt.sx, pt.sy);
      ctx.strokeStyle = p.label === 0 ? 'rgba(2, 132, 199, 0.24)' : 'rgba(217, 119, 6, 0.24)';
      ctx.lineWidth = 1;
      ctx.stroke();
    }
    drawManifoldMarker(ctx, pt.sx, pt.sy, p.label, clamp(3.3 * (pt.scale / 170), 2.5, 4.5));
  }

  // 6. Clean top-left stage label
  ctx.save();
  ctx.font = '600 11px "IBM Plex Mono", monospace';
  const stageText = frame.stageLabel;
  const sw = ctx.measureText(stageText).width;
  ctx.fillStyle = 'rgba(255, 255, 255, 0.92)';
  ctx.fillRect(14, 14, sw + 12, 20);
  ctx.strokeStyle = '#e2e8f0';
  ctx.lineWidth = 1;
  ctx.strokeRect(14, 14, sw + 12, 20);
  ctx.fillStyle = '#0f172a';
  ctx.fillText(stageText, 20, 27);
  ctx.restore();
}
