import type { NetworkModel } from './network';

export interface ContourSegment {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export interface BoundaryKeyframe {
  epoch: number;
  loss: number;
  accuracy: number;
  /** Flattened resolution x resolution normalized field values in [0, 1] */
  grid: Float32Array;
  /** Flattened Layer 1 params [w1_0, w2_0, b_0, w1_1, w2_1, b_1, ...] or null */
  layer1Params: Float64Array | null;
}

export interface SampledBoundaryState {
  epoch: number;
  loss: number;
  accuracy: number;
  grid: Float32Array;
  layer1Params: Float64Array | null;
  /** Lower keyframe index used for interpolation */
  fromIndex: number;
  /** Upper keyframe index used for interpolation */
  toIndex: number;
  /** Local interpolation factor between fromIndex and toIndex in [0, 1] */
  localT: number;
}

export type TrainingPace = 'slow' | 'normal' | 'fast';

export interface PaceConfig {
  id: TrainingPace;
  label: string;
  /** Epochs computed per training step */
  epochsPerBatch: number;
  /** Minimum ms between batches during Play (controls visual pacing) */
  batchIntervalMs: number;
  /** Duration in ms to smoothly interpolate from previous grid to new target */
  transitionMs: number;
}

export const TRAINING_PACE_CONFIGS: Record<TrainingPace, PaceConfig> = {
  slow: {
    id: 'slow',
    label: 'Slow',
    epochsPerBatch: 1,
    batchIntervalMs: 170,
    transitionMs: 170,
  },
  normal: {
    id: 'normal',
    label: 'Normal',
    epochsPerBatch: 2,
    batchIntervalMs: 55,
    transitionMs: 110,
  },
  fast: {
    id: 'fast',
    label: 'Fast',
    epochsPerBatch: 4,
    batchIntervalMs: 16,
    transitionMs: 55,
  },
};

export function clamp01(t: number): number {
  if (Number.isNaN(t)) return 0;
  return t < 0 ? 0 : t > 1 ? 1 : t;
}

export function easeOutCubic(t: number): number {
  const c = clamp01(t);
  const inv = 1 - c;
  return 1 - inv * inv * inv;
}

export function easeInOutCubic(t: number): number {
  const c = clamp01(t);
  return c < 0.5 ? 4 * c * c * c : 1 - Math.pow(-2 * c + 2, 3) / 2;
}

/**
 * Extracts Layer 1 parameters [w1, w2, b, ...] into a compact Float64Array
 * so half-plane lines can be smoothly interpolated alongside the 2D field.
 */
export function extractLayer1Params(network: NetworkModel): Float64Array | null {
  if (network.layers.length === 0) return null;
  const l1 = network.layers[0];
  if (l1.inSize < 2) return null;
  const out = new Float64Array(l1.outSize * 3);
  for (let n = 0; n < l1.outSize; n++) {
    out[n * 3] = l1.weights[n * l1.inSize];
    out[n * 3 + 1] = l1.weights[n * l1.inSize + 1];
    out[n * 3 + 2] = l1.biases[n];
  }
  return out;
}

/**
 * Linearly interpolates two field grids into a destination Float32Array (allocation-free when `out` is reused).
 */
export function interpolateFieldGrids(
  from: Float32Array,
  to: Float32Array,
  t: number,
  out?: Float32Array
): Float32Array {
  const len = to.length;
  const dest = out && out.length === len ? out : new Float32Array(len);

  if (from.length !== len) {
    dest.set(to);
    return dest;
  }

  const alpha = clamp01(t);
  if (alpha <= 0) {
    dest.set(from);
    return dest;
  }
  if (alpha >= 1) {
    dest.set(to);
    return dest;
  }

  const inv = 1 - alpha;
  for (let i = 0; i < len; i++) {
    dest[i] = from[i] * inv + to[i] * alpha;
  }
  return dest;
}

/**
 * Smoothly interpolates Layer 1 half-plane parameters (w1, w2, b per neuron).
 */
export function interpolateLayer1Params(
  from: Float64Array | null,
  to: Float64Array | null,
  t: number,
  out?: Float64Array | null
): Float64Array | null {
  if (!to) return null;
  if (!from || from.length !== to.length) {
    const copy =
      out && out.length === to.length ? out : new Float64Array(to.length);
    copy.set(to);
    return copy;
  }

  const dest =
    out && out.length === to.length ? out : new Float64Array(to.length);
  const alpha = clamp01(t);
  if (alpha <= 0) {
    dest.set(from);
    return dest;
  }
  if (alpha >= 1) {
    dest.set(to);
    return dest;
  }

  const inv = 1 - alpha;
  for (let i = 0; i < to.length; i++) {
    dest[i] = from[i] * inv + to[i] * alpha;
  }
  return dest;
}

/**
 * Sub-pixel Marching Squares iso-contour extractor for a square scalar grid.
 * Returns line segments in grid-index coordinates [0, resolution - 1].
 * Eliminates pixel-popping artifacts so decision boundaries glide smoothly during animation.
 */
export function extractIsoContourSegments(
  grid: Float32Array,
  resolution: number,
  level = 0.5
): ContourSegment[] {
  if (resolution < 2 || grid.length < resolution * resolution) {
    return [];
  }

  const segments: ContourSegment[] = [];

  const interp = (a: number, b: number): number => {
    const denom = b - a;
    if (Math.abs(denom) < 1e-8) return 0.5;
    return clamp01((level - a) / denom);
  };

  for (let r = 0; r < resolution - 1; r++) {
    const row0 = r * resolution;
    const row1 = (r + 1) * resolution;

    for (let c = 0; c < resolution - 1; c++) {
      // Corner values: tl (top-left), tr (top-right), br (bottom-right), bl (bottom-left)
      const tl = grid[row0 + c];
      const tr = grid[row0 + c + 1];
      const br = grid[row1 + c + 1];
      const bl = grid[row1 + c];

      const mask =
        (tl >= level ? 8 : 0) |
        (tr >= level ? 4 : 0) |
        (br >= level ? 2 : 0) |
        (bl >= level ? 1 : 0);

      if (mask === 0 || mask === 15) continue;

      // Edge crossing points (0: top, 1: right, 2: bottom, 3: left)
      const topX = c + interp(tl, tr);
      const topY = r;

      const rightX = c + 1;
      const rightY = r + interp(tr, br);

      const bottomX = c + interp(bl, br);
      const bottomY = r + 1;

      const leftX = c;
      const leftY = r + interp(tl, bl);

      const pushEdgePair = (eA: number, eB: number) => {
        const x1 =
          eA === 0 ? topX : eA === 1 ? rightX : eA === 2 ? bottomX : leftX;
        const y1 =
          eA === 0 ? topY : eA === 1 ? rightY : eA === 2 ? bottomY : leftY;
        const x2 =
          eB === 0 ? topX : eB === 1 ? rightX : eB === 2 ? bottomX : leftX;
        const y2 =
          eB === 0 ? topY : eB === 1 ? rightY : eB === 2 ? bottomY : leftY;
        segments.push({ x1, y1, x2, y2 });
      };

      switch (mask) {
        case 1:
        case 14:
          pushEdgePair(3, 2);
          break;
        case 2:
        case 13:
          pushEdgePair(2, 1);
          break;
        case 3:
        case 12:
          pushEdgePair(3, 1);
          break;
        case 4:
        case 11:
          pushEdgePair(0, 1);
          break;
        case 5: {
          // Saddle point: disambiguate using cell center average
          const center = 0.25 * (tl + tr + br + bl);
          if (center >= level) {
            pushEdgePair(3, 0);
            pushEdgePair(2, 1);
          } else {
            pushEdgePair(3, 2);
            pushEdgePair(0, 1);
          }
          break;
        }
        case 6:
        case 9:
          pushEdgePair(0, 2);
          break;
        case 7:
        case 8:
          pushEdgePair(3, 0);
          break;
        case 10: {
          // Saddle point: disambiguate using cell center average
          const center = 0.25 * (tl + tr + br + bl);
          if (center >= level) {
            pushEdgePair(3, 2);
            pushEdgePair(0, 1);
          } else {
            pushEdgePair(3, 0);
            pushEdgePair(2, 1);
          }
          break;
        }
      }
    }
  }

  return segments;
}

/**
 * Appends a boundary keyframe to the history array while enforcing a bounded capacity.
 * Always preserves index 0 (initial untrained boundary) and the newest keyframe,
 * thinning interior keyframes evenly when capacity is exceeded so the full evolution arc stays intact.
 */
export function appendBoundaryKeyframe(
  history: BoundaryKeyframe[],
  next: BoundaryKeyframe,
  maxKeyframes = 64
): BoundaryKeyframe[] {
  if (history.length > 0 && history[history.length - 1].epoch === next.epoch) {
    const replaced = history.slice();
    replaced[replaced.length - 1] = next;
    return replaced;
  }

  const combined = [...history, next];
  if (combined.length <= maxKeyframes) {
    return combined;
  }

  // Thin interior entries while keeping epoch 0 and the latest frames
  const result: BoundaryKeyframe[] = [combined[0]];
  const keepTail = Math.min(8, Math.floor(maxKeyframes / 4));
  const interiorTarget = maxKeyframes - 1 - keepTail;
  const interiorEnd = combined.length - keepTail;
  const interiorCount = interiorEnd - 1;

  for (let i = 0; i < interiorTarget; i++) {
    const srcIdx =
      1 + Math.round((i * (interiorCount - 1)) / Math.max(1, interiorTarget - 1));
    result.push(combined[srcIdx]);
  }

  for (let i = interiorEnd; i < combined.length; i++) {
    result.push(combined[i]);
  }

  return result;
}

/**
 * Samples a continuous interpolated boundary state at normalized progress `u in [0, 1]`
 * across recorded epoch keyframes.
 */
export function sampleBoundaryHistory(
  history: BoundaryKeyframe[],
  normalizedProgress: number,
  outGrid?: Float32Array,
  outLayer1?: Float64Array | null
): SampledBoundaryState | null {
  if (history.length === 0) return null;

  if (history.length === 1) {
    const only = history[0];
    const grid =
      outGrid && outGrid.length === only.grid.length
        ? (outGrid.set(only.grid), outGrid)
        : new Float32Array(only.grid);
    const layer1Params = only.layer1Params
      ? outLayer1 && outLayer1.length === only.layer1Params.length
        ? (outLayer1.set(only.layer1Params), outLayer1)
        : new Float64Array(only.layer1Params)
      : null;

    return {
      epoch: only.epoch,
      loss: only.loss,
      accuracy: only.accuracy,
      grid,
      layer1Params,
      fromIndex: 0,
      toIndex: 0,
      localT: 0,
    };
  }

  const u = clamp01(normalizedProgress);
  const scaled = u * (history.length - 1);
  const fromIndex = Math.min(history.length - 2, Math.floor(scaled));
  const toIndex = fromIndex + 1;
  const localT = clamp01(scaled - fromIndex);

  const a = history[fromIndex];
  const b = history[toIndex];

  const grid = interpolateFieldGrids(a.grid, b.grid, localT, outGrid);
  const layer1Params = interpolateLayer1Params(
    a.layer1Params,
    b.layer1Params,
    localT,
    outLayer1
  );

  return {
    epoch: a.epoch + (b.epoch - a.epoch) * localT,
    loss: a.loss + (b.loss - a.loss) * localT,
    accuracy: a.accuracy + (b.accuracy - a.accuracy) * localT,
    grid,
    layer1Params,
    fromIndex,
    toIndex,
    localT,
  };
}

/**
 * Selects up to `maxTrails` earlier keyframes strictly before `currentIndex`
 * to render subtle fading evolution trails showing where the boundary moved from.
 */
export function selectGhostTrailKeyframes(
  history: BoundaryKeyframe[],
  currentIndex: number,
  maxTrails = 4
): Array<{ keyframe: BoundaryKeyframe; opacity: number }> {
  if (history.length < 2 || currentIndex <= 0 || maxTrails <= 0) {
    return [];
  }

  const clampedCurrent = Math.min(currentIndex, history.length - 1);
  const available = clampedCurrent;
  const count = Math.min(maxTrails, available);
  const trails: Array<{ keyframe: BoundaryKeyframe; opacity: number }> = [];

  // Look back over a recent window (up to ~12 keyframes back) so motion trails feel immediate
  const windowSpan = Math.min(available, Math.max(count, 10));
  const startIdx = clampedCurrent - windowSpan;

  for (let i = 0; i < count; i++) {
    const frac = count === 1 ? 0.5 : i / count; // oldest to most recent
    const idx = Math.min(
      clampedCurrent - 1,
      Math.max(0, Math.round(startIdx + frac * windowSpan))
    );
    // Avoid duplicates
    if (trails.length > 0 && trails[trails.length - 1].keyframe.epoch === history[idx].epoch) {
      continue;
    }
    const recency = (i + 1) / (count + 1); // 0.2 .. 0.8
    const opacity = 0.12 + recency * 0.24; // 0.15 .. 0.34
    trails.push({ keyframe: history[idx], opacity });
  }

  return trails;
}
