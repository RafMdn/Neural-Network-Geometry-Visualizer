import type { DataPoint } from './datasets';

export interface SelectedPoint {
  x: number;
  y: number;
  /** Index into the active dataset array when a dataset point is selected; null for a custom coordinate. */
  dataIndex: number | null;
  /** Ground-truth class label when a dataset point is selected; null for a custom coordinate. */
  trueLabel: 0 | 1 | null;
}

export interface NearestPointHit {
  index: number;
  point: DataPoint;
  distance: number;
}

/**
 * Finds the closest dataset point to (x, y) in input domain coordinates within maxRadius.
 */
export function findNearestDataPoint(
  data: DataPoint[],
  x: number,
  y: number,
  maxRadius = 0.085
): NearestPointHit | null {
  let bestIdx = -1;
  let bestDistSq = maxRadius * maxRadius;

  for (let i = 0; i < data.length; i++) {
    const dx = data[i].x - x;
    const dy = data[i].y - y;
    const dSq = dx * dx + dy * dy;
    if (dSq <= bestDistSq) {
      bestDistSq = dSq;
      bestIdx = i;
    }
  }

  if (bestIdx === -1) return null;
  return {
    index: bestIdx,
    point: data[bestIdx],
    distance: Math.sqrt(bestDistSq),
  };
}

/**
 * Finds the closest 2D projected point (in screen or normalized canvas coordinates) within maxRadius.
 */
export function findNearestProjectedIndex(
  coords: Array<{ x: number; y: number }>,
  targetX: number,
  targetY: number,
  maxRadius: number
): number | null {
  let bestIdx: number | null = null;
  let bestDistSq = maxRadius * maxRadius;

  for (let i = 0; i < coords.length; i++) {
    const dx = coords[i].x - targetX;
    const dy = coords[i].y - targetY;
    const dSq = dx * dx + dy * dy;
    if (dSq <= bestDistSq) {
      bestDistSq = dSq;
      bestIdx = i;
    }
  }
  return bestIdx;
}

/**
 * Creates a SelectedPoint bound to a specific dataset index.
 */
export function selectDatasetPoint(
  data: DataPoint[],
  index: number
): SelectedPoint | null {
  if (index < 0 || index >= data.length) return null;
  const pt = data[index];
  return {
    x: Math.max(-1, Math.min(1, pt.x)),
    y: Math.max(-1, Math.min(1, pt.y)),
    dataIndex: index,
    trueLabel: pt.label,
  };
}

/**
 * Creates a SelectedPoint from clicking the Decision Plane:
 * snaps cleanly to a dataset point if clicked within snapRadius, otherwise selects the custom coordinate.
 */
export function selectPointFromPlaneClick(
  data: DataPoint[],
  x: number,
  y: number,
  snapRadius = 0.085
): SelectedPoint {
  const hit = findNearestDataPoint(data, x, y, snapRadius);
  if (hit) {
    return {
      x: Math.max(-1, Math.min(1, hit.point.x)),
      y: Math.max(-1, Math.min(1, hit.point.y)),
      dataIndex: hit.index,
      trueLabel: hit.point.label,
    };
  }
  return {
    x: Math.max(-1, Math.min(1, x)),
    y: Math.max(-1, Math.min(1, y)),
    dataIndex: null,
    trueLabel: null,
  };
}

/**
 * Creates an arbitrary custom coordinate SelectedPoint (e.g. from moving inspector sliders).
 */
export function selectCustomCoordinate(x: number, y: number): SelectedPoint {
  return {
    x: Math.max(-1, Math.min(1, x)),
    y: Math.max(-1, Math.min(1, y)),
    dataIndex: null,
    trueLabel: null,
  };
}

/**
 * Keeps the selected point synchronized when the dataset regenerates or noise changes.
 */
export function reconcileSelectedPoint(
  current: SelectedPoint,
  nextData: DataPoint[]
): SelectedPoint {
  if (current.dataIndex !== null) {
    const rebound = selectDatasetPoint(nextData, current.dataIndex);
    if (rebound) return rebound;
  }
  return {
    x: Math.max(-1, Math.min(1, current.x)),
    y: Math.max(-1, Math.min(1, current.y)),
    dataIndex: null,
    trueLabel: null,
  };
}

/**
 * Returns a concise human-readable label for badges and canvas tags.
 */
export function formatSelectedPointShortLabel(selected: SelectedPoint): string {
  if (selected.dataIndex !== null) {
    return `#${selected.dataIndex + 1}`;
  }
  return 'Selected';
}

export function formatSelectedPointFullLabel(selected: SelectedPoint): string {
  if (selected.dataIndex !== null && selected.trueLabel !== null) {
    const cls = selected.trueLabel === 0 ? 'Class A' : 'Class B';
    return `Point #${selected.dataIndex + 1} · ${cls}`;
  }
  return 'Custom Point';
}
