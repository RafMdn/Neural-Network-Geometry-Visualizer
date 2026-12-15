import type { DataPoint } from './datasets';
import { forwardSample, type NetworkModel } from './network';
import type { InspectedNeuron } from '../components/DecisionPlaneCanvas';

export interface Camera3D {
  /** Horizontal orbit angle in radians */
  yaw: number;
  /** Vertical elevation angle in radians (0 = side profile, PI/2 = top-down) */
  pitch: number;
  /** Zoom multiplier (1.0 = default) */
  zoom: number;
}

export interface ProjectedPoint3D {
  sx: number;
  sy: number;
  /** Camera-space depth (larger = closer to camera for painter's sort) */
  depth: number;
  scale: number;
}

export interface LogitSurfaceData {
  resolution: number;
  bound: number;
  xs: Float32Array;
  ys: Float32Array;
  /** Raw pre-activation logit z(x1, x2) at each grid node */
  logits: Float32Array;
  /** Post-activation value at each grid node (probability in [0,1] for output) */
  activations: Float32Array;
  minLogit: number;
  maxLogit: number;
  /** Symmetric vertical axis range [-zLimit, +zLimit] */
  zLimit: number;
  /** R^2 of best-fit flat plane to logits (1.0 = perfectly flat plane, <0.85 = strongly bent) */
  planarityR2: number;
  isOutputLayer: boolean;
}

export interface SurfaceQuad3D {
  p00: ProjectedPoint3D;
  p10: ProjectedPoint3D;
  p11: ProjectedPoint3D;
  p01: ProjectedPoint3D;
  avgDepth: number;
  avgLogit: number;
  avgActivation: number;
  /** Directional lighting factor in [0.68, 1.12] */
  shade: number;
  /** True when the quad straddles the z = 0 decision plane */
  crossesZero: boolean;
  /** Optional 2D screen segment where z = 0 crosses this quad */
  zeroCrossingSegment: [ProjectedPoint3D, ProjectedPoint3D] | null;
}

export interface DataPoint3D {
  x: number;
  y: number;
  label: 0 | 1;
  logit: number;
  activation: number;
}

export const DEFAULT_CAMERA_3D: Camera3D = {
  yaw: -0.68,
  pitch: 0.54,
  zoom: 1.0,
};

export const CAMERA_PRESETS_3D: { id: string; label: string; camera: Camera3D }[] = [
  {
    id: 'iso',
    label: 'Isometric',
    camera: { yaw: -0.68, pitch: 0.54, zoom: 1.0 },
  },
  {
    id: 'side',
    label: 'Low Profile',
    camera: { yaw: -0.42, pitch: 0.22, zoom: 1.04 },
  },
  {
    id: 'top',
    label: 'Top-Down',
    camera: { yaw: 0, pitch: 1.48, zoom: 1.08 },
  },
];

/**
 * Evaluate the network's raw pre-activation logits z(x1, x2) across a 2D grid.
 * When `inspectedNeuron` is null, evaluates the final output neuron's logit z
 * (before the final sigmoid).
 */
export function evaluateLogitSurface(
  network: NetworkModel,
  resolution = 34,
  bound = 1.05,
  inspectedNeuron: InspectedNeuron | null = null
): LogitSurfaceData {
  const res = Math.max(4, resolution);
  const total = res * res;
  const xs = new Float32Array(res);
  const ys = new Float32Array(res);
  const logits = new Float32Array(total);
  const activations = new Float32Array(total);

  const lastLayerIdx = Math.max(0, network.layers.length - 1);
  const targetLayer = inspectedNeuron
    ? Math.min(inspectedNeuron.layerIndex, lastLayerIdx)
    : lastLayerIdx;
  const targetNeuron = inspectedNeuron ? inspectedNeuron.neuronIndex : 0;
  const isOutputLayer = targetLayer === lastLayerIdx;

  for (let i = 0; i < res; i++) {
    const t = i / (res - 1);
    xs[i] = -bound + t * 2 * bound;
    ys[i] = -bound + t * 2 * bound;
  }

  let minLogit = Infinity;
  let maxLogit = -Infinity;

  // Accumulators for ordinary least squares flat-plane fit z ≈ a*x + b*y + c
  // Since grid is symmetric around (0, 0), sum(x) = sum(y) = sum(x*y) = 0
  let sumZ = 0;
  let sumXZ = 0;
  let sumYZ = 0;
  let sumXX = 0;
  let sumYY = 0;

  for (let row = 0; row < res; row++) {
    const y = ys[row];
    for (let col = 0; col < res; col++) {
      const x = xs[col];
      const idx = row * res + col;
      const cache = forwardSample(network, x, y);
      const z = cache.preActivations[targetLayer]?.[targetNeuron] ?? 0;
      const a = cache.activations[targetLayer + 1]?.[targetNeuron] ?? cache.outputProb;

      logits[idx] = z;
      activations[idx] = a;

      if (z < minLogit) minLogit = z;
      if (z > maxLogit) maxLogit = z;

      sumZ += z;
      sumXZ += x * z;
      sumYZ += y * z;
      sumXX += x * x;
      sumYY += y * y;
    }
  }

  const meanZ = sumZ / total;
  const coeffA = sumXX > 1e-9 ? sumXZ / sumXX : 0;
  const coeffB = sumYY > 1e-9 ? sumYZ / sumYY : 0;

  let ssTot = 0;
  let ssRes = 0;
  for (let row = 0; row < res; row++) {
    const y = ys[row];
    for (let col = 0; col < res; col++) {
      const x = xs[col];
      const z = logits[row * res + col];
      const pred = coeffA * x + coeffB * y + meanZ;
      const dTot = z - meanZ;
      const dRes = z - pred;
      ssTot += dTot * dTot;
      ssRes += dRes * dRes;
    }
  }

  const planarityR2 = ssTot < 1e-8 ? 1 : Math.max(0, Math.min(1, 1 - ssRes / ssTot));

  // Choose clean symmetric Z-limit so surface fills the 3D box nicely without jitter
  const peak = Math.max(Math.abs(minLogit), Math.abs(maxLogit), 1.5);
  const zLimit = Math.max(2, Math.ceil(peak * 1.12 * 2) / 2);

  return {
    resolution: res,
    bound,
    xs,
    ys,
    logits,
    activations,
    minLogit,
    maxLogit,
    zLimit,
    planarityR2,
    isOutputLayer,
  };
}

/**
 * Evaluate exact 3D logit elevation for each training data point.
 */
export function evaluateDataPointLogits(
  network: NetworkModel,
  data: DataPoint[],
  inspectedNeuron: InspectedNeuron | null = null
): DataPoint3D[] {
  const lastLayerIdx = Math.max(0, network.layers.length - 1);
  const targetLayer = inspectedNeuron
    ? Math.min(inspectedNeuron.layerIndex, lastLayerIdx)
    : lastLayerIdx;
  const targetNeuron = inspectedNeuron ? inspectedNeuron.neuronIndex : 0;

  return data.map((pt) => {
    const cache = forwardSample(network, pt.x, pt.y);
    const logit = cache.preActivations[targetLayer]?.[targetNeuron] ?? 0;
    const activation =
      cache.activations[targetLayer + 1]?.[targetNeuron] ?? cache.outputProb;
    return {
      x: pt.x,
      y: pt.y,
      label: pt.label,
      logit,
      activation,
    };
  });
}

/**
 * Project a 3D world point (x, y in [-1, 1], zNorm in [-1, 1] vertical up)
 * into 2D canvas coordinates using a perspective orbit camera.
 */
export function projectPoint3D(
  x: number,
  y: number,
  zNorm: number,
  camera: Camera3D,
  width: number,
  height: number
): ProjectedPoint3D {
  const cosYaw = Math.cos(camera.yaw);
  const sinYaw = Math.sin(camera.yaw);
  const cosPitch = Math.cos(camera.pitch);
  const sinPitch = Math.sin(camera.pitch);

  // Rotate around vertical Z-axis by yaw
  const rx = x * cosYaw - y * sinYaw;
  const ry = x * sinYaw + y * cosYaw;

  // Vertical elevation height scaled slightly so mountains have crisp presence
  const zScaled = zNorm * 0.78;

  // Tilt around camera X-axis by pitch:
  // camX = right, camY = screen up, camZ = towards viewer
  const camX = rx;
  const camY = zScaled * cosPitch - ry * sinPitch;
  const camZ = zScaled * sinPitch + ry * cosPitch;

  const camDist = 4.35 / Math.max(0.55, Math.min(2.2, camera.zoom));
  const focal = Math.min(width, height) * 1.18;
  const denom = Math.max(0.4, camDist - camZ);
  const scale = focal / denom;

  const sx = width * 0.5 + camX * scale;
  const sy = height * 0.52 - camY * scale;

  return {
    sx,
    sy,
    depth: camZ,
    scale,
  };
}

/**
 * Interpolate projected points along quad edges where the scalar value crosses 0.
 */
function computeZeroCrossingSegment(
  p00: ProjectedPoint3D,
  p10: ProjectedPoint3D,
  p11: ProjectedPoint3D,
  p01: ProjectedPoint3D,
  v00: number,
  v10: number,
  v11: number,
  v01: number
): [ProjectedPoint3D, ProjectedPoint3D] | null {
  const edges: [ProjectedPoint3D, ProjectedPoint3D, number, number][] = [
    [p00, p10, v00, v10],
    [p10, p11, v10, v11],
    [p11, p01, v11, v01],
    [p01, p00, v01, v00],
  ];

  const crossings: ProjectedPoint3D[] = [];
  for (const [pa, pb, va, vb] of edges) {
    if ((va <= 0 && vb > 0) || (va > 0 && vb <= 0)) {
      const denom = vb - va;
      const t = Math.abs(denom) > 1e-9 ? -va / denom : 0.5;
      crossings.push({
        sx: pa.sx + (pb.sx - pa.sx) * t,
        sy: pa.sy + (pb.sy - pa.sy) * t,
        depth: pa.depth + (pb.depth - pa.depth) * t,
        scale: pa.scale + (pb.scale - pa.scale) * t,
      });
    }
  }

  if (crossings.length >= 2) {
    return [crossings[0], crossings[1]];
  }
  return null;
}

/**
 * Build back-to-front depth-sorted lit quads for rendering the 3D surface mesh.
 */
export function buildSortedSurfaceQuads(
  surface: LogitSurfaceData,
  camera: Camera3D,
  width: number,
  height: number,
  heightMode: 'logit' | 'activation' = 'logit'
): SurfaceQuad3D[] {
  const res = surface.resolution;
  const invBound = 1 / surface.bound;
  const invZ = 1 / surface.zLimit;

  // Pre-project all grid vertices once
  const projected: ProjectedPoint3D[] = new Array(res * res);
  const zNorms = new Float32Array(res * res);

  for (let row = 0; row < res; row++) {
    const ny = surface.ys[row] * invBound;
    for (let col = 0; col < res; col++) {
      const nx = surface.xs[col] * invBound;
      const idx = row * res + col;
      let zNorm: number;
      if (heightMode === 'logit') {
        zNorm = Math.max(-1.08, Math.min(1.08, surface.logits[idx] * invZ));
      } else {
        // Map activation cleanly to [-0.85, +0.85]
        zNorm = surface.isOutputLayer
          ? (surface.activations[idx] - 0.5) * 1.7
          : Math.max(-1, Math.min(1, surface.activations[idx])) * 0.85;
      }
      zNorms[idx] = zNorm;
      projected[idx] = projectPoint3D(nx, ny, zNorm, camera, width, height);
    }
  }

  // Normalized key light direction (upper-front-left)
  const lx = -0.38;
  const ly = -0.42;
  const lz = 0.82;

  const quads: SurfaceQuad3D[] = [];
  const stepX = (2 / (res - 1));
  const stepY = (2 / (res - 1));

  for (let row = 0; row < res - 1; row++) {
    for (let col = 0; col < res - 1; col++) {
      const i00 = row * res + col;
      const i10 = row * res + (col + 1);
      const i11 = (row + 1) * res + (col + 1);
      const i01 = (row + 1) * res + col;

      const p00 = projected[i00];
      const p10 = projected[i10];
      const p11 = projected[i11];
      const p01 = projected[i01];

      const z00 = zNorms[i00];
      const z10 = zNorms[i10];
      const z11 = zNorms[i11];
      const z01 = zNorms[i01];

      // Surface normal via cross product of tangent vectors
      const dzdx = ((z10 - z00) + (z11 - z01)) * 0.5;
      const dzdy = ((z01 - z00) + (z11 - z10)) * 0.5;
      // Tangent u = (stepX, 0, dzdx), v = (0, stepY, dzdy) => u x v = (-dzdx*stepY, -dzdy*stepX, stepX*stepY)
      const nx = -dzdx * stepY;
      const ny = -dzdy * stepX;
      const nz = stepX * stepY;
      const nLen = Math.hypot(nx, ny, nz) || 1;
      const dot = (nx * lx + ny * ly + nz * lz) / nLen;
      const shade = 0.76 + 0.32 * Math.max(0, dot);

      const l00 = surface.logits[i00];
      const l10 = surface.logits[i10];
      const l11 = surface.logits[i11];
      const l01 = surface.logits[i01];
      const avgLogit = (l00 + l10 + l11 + l01) * 0.25;
      const avgActivation =
        (surface.activations[i00] +
          surface.activations[i10] +
          surface.activations[i11] +
          surface.activations[i01]) *
        0.25;

      const minL = Math.min(l00, l10, l11, l01);
      const maxL = Math.max(l00, l10, l11, l01);
      const crossesZero = minL <= 0 && maxL >= 0;
      const zeroCrossingSegment = crossesZero
        ? computeZeroCrossingSegment(p00, p10, p11, p01, l00, l10, l11, l01)
        : null;

      quads.push({
        p00,
        p10,
        p11,
        p01,
        avgDepth: (p00.depth + p10.depth + p11.depth + p01.depth) * 0.25,
        avgLogit,
        avgActivation,
        shade,
        crossesZero,
        zeroCrossingSegment,
      });
    }
  }

  // Painter's algorithm: draw farthest quads first (smaller depth = farther from viewer)
  quads.sort((a, b) => a.avgDepth - b.avgDepth);
  return quads;
}
