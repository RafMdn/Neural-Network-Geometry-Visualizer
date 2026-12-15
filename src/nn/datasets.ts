export type DatasetId = 'spiral' | 'xor' | 'rings' | 'moons' | 'linear';

export interface DataPoint {
  x: number;
  y: number;
  label: 0 | 1; // 0 = Class A (Azure), 1 = Class B (Amber)
}

export interface DatasetInfo {
  id: DatasetId;
  name: string;
  subtitle: string;
  linearlySeparable: boolean;
}

export const DATASET_CATALOG: DatasetInfo[] = [
  {
    id: 'spiral',
    name: 'Two Spirals',
    subtitle: 'Intertwined arms — impossible for any single straight line',
    linearlySeparable: false,
  },
  {
    id: 'xor',
    name: 'XOR Quadrants',
    subtitle: 'Opposite corners match — requires at least two bent cuts',
    linearlySeparable: false,
  },
  {
    id: 'rings',
    name: 'Concentric Rings',
    subtitle: 'Inner core inside outer ring — encloses a closed region',
    linearlySeparable: false,
  },
  {
    id: 'moons',
    name: 'Two Moons',
    subtitle: 'Curved interleaving crescents — needs a smooth S-bend',
    linearlySeparable: false,
  },
  {
    id: 'linear',
    name: 'Linear Split',
    subtitle: 'Cleanly separated — even zero bends solve this',
    linearlySeparable: true,
  },
];

// Deterministic Mulberry32 PRNG so datasets are reproducible and testable
export function createPrng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state += 0x6d2b79f5;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussianNoise(rand: () => number, std: number): number {
  const u1 = Math.max(1e-7, rand());
  const u2 = rand();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2) * std;
}

export function generateDataset(
  id: DatasetId,
  count = 200,
  noise = 0.04,
  seed = 42
): DataPoint[] {
  const rand = createPrng(seed);
  const points: DataPoint[] = [];
  const half = Math.floor(count / 2);

  if (id === 'spiral') {
    const turns = 1.45; // ~2.9*pi radians: visually rich intertwined spiral
    for (let c = 0 as 0 | 1; c <= 1; c = (c + 1) as 0 | 1) {
      const n = c === 0 ? half : count - half;
      for (let i = 0; i < n; i++) {
        const t = (i + 0.5) / n;
        const r = 0.12 + 0.78 * t;
        const angle = t * turns * Math.PI * 2 + (c === 1 ? Math.PI : 0);
        const x = r * Math.cos(angle) + gaussianNoise(rand, noise * 0.7);
        const y = r * Math.sin(angle) + gaussianNoise(rand, noise * 0.7);
        points.push({ x, y, label: c });
      }
    }
    return points;
  }

  if (id === 'xor') {
    const perQuad = Math.floor(count / 4);
    const quads: Array<{ sx: number; sy: number; label: 0 | 1 }> = [
      { sx: 1, sy: 1, label: 0 },
      { sx: -1, sy: -1, label: 0 },
      { sx: -1, sy: 1, label: 1 },
      { sx: 1, sy: -1, label: 1 },
    ];
    for (let q = 0; q < quads.length; q++) {
      const n = q === 3 ? count - perQuad * 3 : perQuad;
      const { sx, sy, label } = quads[q];
      for (let i = 0; i < n; i++) {
        const x = sx * (0.14 + rand() * 0.74) + gaussianNoise(rand, noise * 0.6);
        const y = sy * (0.14 + rand() * 0.74) + gaussianNoise(rand, noise * 0.6);
        points.push({ x, y, label });
      }
    }
    return points;
  }

  if (id === 'rings') {
    for (let i = 0; i < half; i++) {
      const r = Math.sqrt(rand()) * 0.36;
      const a = rand() * Math.PI * 2;
      points.push({
        x: r * Math.cos(a) + gaussianNoise(rand, noise * 0.5),
        y: r * Math.sin(a) + gaussianNoise(rand, noise * 0.5),
        label: 0,
      });
    }
    for (let i = 0; i < count - half; i++) {
      const r = 0.62 + rand() * 0.28;
      const a = rand() * Math.PI * 2;
      points.push({
        x: r * Math.cos(a) + gaussianNoise(rand, noise * 0.5),
        y: r * Math.sin(a) + gaussianNoise(rand, noise * 0.5),
        label: 1,
      });
    }
    return points;
  }

  if (id === 'moons') {
    for (let i = 0; i < half; i++) {
      const a = (i / Math.max(1, half - 1)) * Math.PI;
      const x = -0.25 + 0.56 * Math.cos(a) + gaussianNoise(rand, noise);
      const y = -0.14 + 0.56 * Math.sin(a) + gaussianNoise(rand, noise);
      points.push({ x, y, label: 0 });
    }
    for (let i = 0; i < count - half; i++) {
      const a = (i / Math.max(1, count - half - 1)) * Math.PI;
      const x = 0.25 - 0.56 * Math.cos(a) + gaussianNoise(rand, noise);
      const y = 0.14 - 0.56 * Math.sin(a) + gaussianNoise(rand, noise);
      points.push({ x, y, label: 1 });
    }
    return points;
  }

  // linear
  for (let i = 0; i < count; i++) {
    const x = (rand() * 2 - 1) * 0.88;
    const y = (rand() * 2 - 1) * 0.88;
    const margin = 0.72 * x - 0.58 * y;
    const adjustedX = Math.abs(margin) < 0.12 ? x + (margin >= 0 ? 0.18 : -0.18) : x;
    const label: 0 | 1 = 0.72 * adjustedX - 0.58 * y >= 0 ? 0 : 1;
    points.push({
      x: adjustedX + gaussianNoise(rand, noise * 0.4),
      y: y + gaussianNoise(rand, noise * 0.4),
      label,
    });
  }
  return points;
}
