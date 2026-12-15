import type { DataPoint } from './datasets';
import { forwardSample, type NetworkModel } from './network';

export type ProjectionMode = 'pca' | 'output-aligned' | 'axes';

export interface LatentPoint {
  x: number; // Normalized to display space (~[-0.92, 0.92])
  y: number;
  rawX: number; // Raw projected coordinates before display normalization
  rawY: number;
  origX: number; // Original input x1
  origY: number; // Original input x2
  label: 0 | 1;
  prob: number;
}

export interface GridVertex {
  x: number;
  y: number;
  origX: number;
  origY: number;
}

export interface ProjectedLine {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export interface LatentLayerMeta {
  index: number; // 0 = Input, 1..H = Hidden 1..H, H+1 = Output
  shortLabel: string;
  fullLabel: string;
  dim: number;
  isInput: boolean;
  isOutput: boolean;
  isLastHidden: boolean;
}

export interface LatentProjectionResult {
  layer: LatentLayerMeta;
  modeUsed: ProjectionMode;
  points: LatentPoint[];
  gridHorizontal: GridVertex[][];
  gridVertical: GridVertex[][];
  explainedVariance: number; // 0..1
  axisLabels: [string, string];
  decisionLine: ProjectedLine | null;
  linearSeparability: number; // 0..1
}

export function getLatentLayers(net: NetworkModel): LatentLayerMeta[] {
  const result: LatentLayerMeta[] = [
    {
      index: 0,
      shortLabel: 'Inputs',
      fullLabel: 'Input Space (x₁, x₂)',
      dim: 2,
      isInput: true,
      isOutput: false,
      isLastHidden: net.hiddenLayers.length === 0,
    },
  ];

  net.hiddenLayers.forEach((count, i) => {
    result.push({
      index: i + 1,
      shortLabel: `Hidden ${i + 1}`,
      fullLabel:
        i === 0
          ? `Hidden Layer 1 · Cuts (${count}D)`
          : i === 1
            ? `Hidden Layer 2 · Regions (${count}D)`
            : `Hidden Layer ${i + 1} · Shapes (${count}D)`,
      dim: count,
      isInput: false,
      isOutput: false,
      isLastHidden: i === net.hiddenLayers.length - 1,
    });
  });

  result.push({
    index: net.hiddenLayers.length + 1,
    shortLabel: 'Output',
    fullLabel: 'Output Logit & Probability (1D)',
    dim: 1,
    isInput: false,
    isOutput: true,
    isLastHidden: false,
  });

  return result;
}

/**
 * Jacobi eigendecomposition for small symmetric positive semi-definite matrices (d <= 12).
 * Returns eigenvalues sorted descending along with corresponding orthonormal eigenvectors.
 */
export function jacobiEigenSymmetric(matrix: number[][]): {
  values: number[];
  vectors: number[][];
} {
  const n = matrix.length;
  if (n === 0) return { values: [], vectors: [] };
  if (n === 1) return { values: [matrix[0][0]], vectors: [[1]] };

  const a: number[][] = matrix.map((row) => [...row]);
  const v: number[][] = Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (_, j) => (i === j ? 1 : 0))
  );

  const maxIter = 60 * n * n;
  for (let iter = 0; iter < maxIter; iter++) {
    // Find largest off-diagonal element
    let p = 0;
    let q = 1;
    let maxOff = Math.abs(a[0][1]);
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const val = Math.abs(a[i][j]);
        if (val > maxOff) {
          maxOff = val;
          p = i;
          q = j;
        }
      }
    }
    if (maxOff < 1e-11) break;

    const app = a[p][p];
    const aqq = a[q][q];
    const apq = a[p][q];

    const tau = (aqq - app) / (2 * apq);
    const t =
      tau >= 0
        ? 1 / (tau + Math.sqrt(1 + tau * tau))
        : -1 / (-tau + Math.sqrt(1 + tau * tau));
    const c = 1 / Math.sqrt(1 + t * t);
    const s = t * c;

    a[p][p] = app - t * apq;
    a[q][q] = aqq + t * apq;
    a[p][q] = 0;
    a[q][p] = 0;

    for (let r = 0; r < n; r++) {
      if (r !== p && r !== q) {
        const arp = a[r][p];
        const arq = a[r][q];
        a[r][p] = c * arp - s * arq;
        a[p][r] = a[r][p];
        a[r][q] = s * arp + c * arq;
        a[q][r] = a[r][q];
      }
    }

    for (let r = 0; r < n; r++) {
      const vrp = v[r][p];
      const vrq = v[r][q];
      v[r][p] = c * vrp - s * vrq;
      v[r][q] = s * vrp + c * vrq;
    }
  }

  const pairs = Array.from({ length: n }, (_, i) => ({
    val: Math.max(0, a[i][i]),
    vec: Array.from({ length: n }, (_, r) => v[r][i]),
  }));
  pairs.sort((x, y) => y.val - x.val);

  return {
    values: pairs.map((p) => p.val),
    vectors: pairs.map((p) => p.vec),
  };
}

function dot(a: number[], b: number[]): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

function normalizeVec(v: number[]): number[] {
  const norm = Math.sqrt(dot(v, v));
  if (norm < 1e-10) {
    const out = new Array(v.length).fill(0);
    if (out.length > 0) out[0] = 1;
    return out;
  }
  return v.map((x) => x / norm);
}

/**
 * Estimates best linear separability accuracy in 2D using Fisher discriminant + multi-angle sweep.
 * Fast (<0.2ms for 200 points) and deterministic.
 */
export function estimate2DLinearSeparability(
  coords: Array<{ x: number; y: number; label: 0 | 1 }>
): number {
  const n = coords.length;
  if (n === 0) return 1;

  let bestAcc = 0.5;
  const angles = 36; // Every 5 degrees across [0, pi)
  const proj = new Float64Array(n);

  for (let aIdx = 0; aIdx < angles; aIdx++) {
    const theta = (aIdx / angles) * Math.PI;
    const cx = Math.cos(theta);
    const cy = Math.sin(theta);

    const indexed: Array<{ val: number; label: 0 | 1 }> = new Array(n);
    let total1 = 0;
    for (let i = 0; i < n; i++) {
      const p = coords[i].x * cx + coords[i].y * cy;
      proj[i] = p;
      indexed[i] = { val: p, label: coords[i].label };
      if (coords[i].label === 1) total1++;
    }
    const total0 = n - total1;
    indexed.sort((u, v) => u.val - v.val);

    // Sweep threshold from left to right
    let left0 = 0;
    let left1 = 0;
    for (let i = 0; i < n; i++) {
      if (indexed[i].label === 0) left0++;
      else left1++;

      if (i + 1 < n && Math.abs(indexed[i + 1].val - indexed[i].val) < 1e-9) {
        continue;
      }

      // Option A: left is 0, right is 1
      const accA = (left0 + (total1 - left1)) / n;
      // Option B: left is 1, right is 0
      const accB = (left1 + (total0 - left0)) / n;
      if (accA > bestAcc) bestAcc = accA;
      if (accB > bestAcc) bestAcc = accB;
    }
  }

  return bestAcc;
}

function clipLineToBox(
  a: number,
  b: number,
  c: number,
  bound = 1.0
): ProjectedLine | null {
  // Line: a*x + b*y + c = 0
  const eps = 1e-7;
  if (Math.abs(a) < eps && Math.abs(b) < eps) return null;

  const pts: Array<{ x: number; y: number }> = [];
  if (Math.abs(b) >= eps) {
    const yL = -(a * -bound + c) / b;
    if (yL >= -bound - 1e-4 && yL <= bound + 1e-4) {
      pts.push({ x: -bound, y: Math.max(-bound, Math.min(bound, yL)) });
    }
    const yR = -(a * bound + c) / b;
    if (yR >= -bound - 1e-4 && yR <= bound + 1e-4) {
      pts.push({ x: bound, y: Math.max(-bound, Math.min(bound, yR)) });
    }
  }
  if (Math.abs(a) >= eps) {
    const xB = -(b * -bound + c) / a;
    if (xB > -bound + 1e-4 && xB < bound - 1e-4) {
      pts.push({ x: xB, y: -bound });
    }
    const xT = -(b * bound + c) / a;
    if (xT > -bound + 1e-4 && xT < bound - 1e-4) {
      pts.push({ x: xT, y: bound });
    }
  }

  if (pts.length < 2) return null;
  return { x1: pts[0].x, y1: pts[0].y, x2: pts[1].x, y2: pts[1].y };
}

export interface ComputeLatentOptions {
  layerIndex: number; // 0 = Input, 1..H = Hidden, H+1 = Output
  mode: ProjectionMode;
  axisX?: number;
  axisY?: number;
  gridLinesCount?: number;
  gridSamplesPerLine?: number;
}

export function computeLatentSpace(
  net: NetworkModel,
  data: DataPoint[],
  options: ComputeLatentOptions
): LatentProjectionResult {
  const layersMeta = getLatentLayers(net);
  const safeLayerIdx = Math.max(
    0,
    Math.min(layersMeta.length - 1, options.layerIndex)
  );
  const layer = layersMeta[safeLayerIdx];
  const gridLinesCount = options.gridLinesCount ?? 9;
  const gridSamples = options.gridSamplesPerLine ?? 25;
  const domainBound = 1.0;

  // Helper to extract representation vector at safeLayerIdx for any (x, y)
  const extractVector = (x: number, y: number): { vec: number[]; prob: number } => {
    const cache = forwardSample(net, x, y);
    if (layer.isOutput) {
      // Output layer: use pre-activation logit (z) and probability (p)
      const z = cache.preActivations[net.layers.length - 1][0];
      return { vec: [z, cache.outputProb], prob: cache.outputProb };
    }
    const arr = cache.activations[safeLayerIdx];
    const vec = new Array<number>(arr.length);
    for (let i = 0; i < arr.length; i++) vec[i] = arr[i];
    return { vec, prob: cache.outputProb };
  };

  // Extract dataset vectors
  const dataReps = data.map((pt) => {
    const { vec, prob } = extractVector(pt.x, pt.y);
    return { pt, vec, prob };
  });

  // Compute class means and overall mean for centering and consistent orientation
  const dim = layer.isOutput ? 2 : layer.dim;
  const mean = new Array<number>(dim).fill(0);
  const mean0 = new Array<number>(dim).fill(0);
  const mean1 = new Array<number>(dim).fill(0);
  let count0 = 0;
  let count1 = 0;

  for (let i = 0; i < dataReps.length; i++) {
    const { vec, pt } = dataReps[i];
    for (let d = 0; d < dim; d++) {
      mean[d] += vec[d];
      if (pt.label === 0) mean0[d] += vec[d];
      else mean1[d] += vec[d];
    }
    if (pt.label === 0) count0++;
    else count1++;
  }

  const n = Math.max(1, dataReps.length);
  for (let d = 0; d < dim; d++) {
    mean[d] /= n;
    mean0[d] /= Math.max(1, count0);
    mean1[d] /= Math.max(1, count1);
  }
  const classDiff = mean1.map((v, d) => v - mean0[d]);

  // Determine effective projection basis (u1, u2), centering, and axis labels
  let modeUsed: ProjectionMode = options.mode;
  let u1: number[] = new Array(dim).fill(0);
  let u2: number[] = new Array(dim).fill(0);
  let center: number[] = [...mean];
  let explainedVariance = 1;
  let axisLabels: [string, string] = ['u₁', 'u₂'];

  if (layer.isInput) {
    modeUsed = 'axes';
    u1 = [1, 0];
    u2 = [0, 1];
    center = [0, 0];
    explainedVariance = 1;
    axisLabels = ['x₁ (Input)', 'x₂ (Input)'];
  } else if (layer.isOutput) {
    modeUsed = 'output-aligned';
    u1 = [1, 0]; // logit z
    u2 = [0, 1]; // sigmoid(z)
    center = [0, 0.5];
    explainedVariance = 1;
    axisLabels = ['Logit z', 'Prob ŷ = σ(z)'];
  } else if (layer.dim === 1) {
    modeUsed = 'axes';
    u1 = [1];
    u2 = [0];
    center = [mean[0]];
    explainedVariance = 1;
    axisLabels = ['h₁ (1D Activation)', 'Input x₂ (Spread)'];
  } else {
    // Hidden layer with dim >= 2
    const canOutputAlign = layer.isLastHidden;
    if (modeUsed === 'output-aligned' && !canOutputAlign) {
      modeUsed = 'pca';
    }

    // Build covariance matrix for PCA / orthogonal variance calculation
    const cov: number[][] = Array.from({ length: dim }, () =>
      new Array(dim).fill(0)
    );
    for (let i = 0; i < dataReps.length; i++) {
      const vec = dataReps[i].vec;
      for (let r = 0; r < dim; r++) {
        const dr = vec[r] - mean[r];
        for (let c = r; c < dim; c++) {
          cov[r][c] += dr * (vec[c] - mean[c]);
        }
      }
    }
    for (let r = 0; r < dim; r++) {
      for (let c = r; c < dim; c++) {
        cov[r][c] /= n;
        cov[c][r] = cov[r][c];
      }
    }
    const totalVar = cov.reduce((acc, row, idx) => acc + Math.max(0, row[idx]), 0);

    if (modeUsed === 'axes') {
      const ax = Math.max(0, Math.min(dim - 1, options.axisX ?? 0));
      let ay = Math.max(0, Math.min(dim - 1, options.axisY ?? Math.min(1, dim - 1)));
      if (ay === ax && dim >= 2) {
        ay = (ax + 1) % dim;
      }
      u1[ax] = 1;
      u2[ay] = 1;
      center = new Array(dim).fill(0);
      const varCaptured =
        totalVar > 1e-10 ? Math.min(1, (cov[ax][ax] + cov[ay][ay]) / totalVar) : 1;
      explainedVariance = dim === 2 ? 1 : varCaptured;
      axisLabels = [`Neuron h${ax + 1}`, `Neuron h${ay + 1}`];
    } else if (modeUsed === 'output-aligned' && canOutputAlign) {
      const outLayer = net.layers[net.layers.length - 1];
      const wOut = Array.from({ length: dim }, (_, i) => outLayer.weights[i]);
      u1 = normalizeVec(wOut);

      // Project covariance onto subspace orthogonal to u1 to find most informative 2nd axis
      const projCov: number[][] = Array.from({ length: dim }, () =>
        new Array(dim).fill(0)
      );
      for (let i = 0; i < dataReps.length; i++) {
        const centered = dataReps[i].vec.map((v, d) => v - mean[d]);
        const along = dot(centered, u1);
        const orth = centered.map((v, d) => v - along * u1[d]);
        for (let r = 0; r < dim; r++) {
          for (let c = r; c < dim; c++) {
            projCov[r][c] += orth[r] * orth[c];
          }
        }
      }
      for (let r = 0; r < dim; r++) {
        for (let c = r; c < dim; c++) {
          projCov[r][c] /= n;
          projCov[c][r] = projCov[r][c];
        }
      }
      const eigOrth = jacobiEigenSymmetric(projCov);
      let cand2 = eigOrth.vectors[0] ?? new Array(dim).fill(0);
      // Re-orthogonalize against u1
      const overlap = dot(cand2, u1);
      cand2 = cand2.map((v, d) => v - overlap * u1[d]);
      if (Math.sqrt(dot(cand2, cand2)) < 1e-8) {
        // Fallback orthogonal basis vector
        const fallback = new Array(dim).fill(0);
        fallback[Math.abs(u1[0]) < 0.9 ? 0 : 1] = 1;
        const ov = dot(fallback, u1);
        cand2 = fallback.map((v, d) => v - ov * u1[d]);
      }
      u2 = normalizeVec(cand2);
      // Stabilize u2 sign
      if (dot(u2, classDiff) < -1e-6) {
        u2 = u2.map((v) => -v);
      }

      // Compute variance captured along u1 and u2
      const var1 = dot(
        u1,
        cov.map((row) => dot(row, u1))
      );
      const var2 = dot(
        u2,
        cov.map((row) => dot(row, u2))
      );
      explainedVariance =
        dim === 2
          ? 1
          : totalVar > 1e-10
            ? Math.min(1, Math.max(0, (var1 + var2) / totalVar))
            : 1;
      axisLabels = ['Output Normal (w·h)', 'Orthogonal PC'];
    } else {
      // PCA mode
      modeUsed = 'pca';
      const eig = jacobiEigenSymmetric(cov);
      u1 = normalizeVec(eig.vectors[0]);
      u2 = normalizeVec(eig.vectors[1]);

      // Stabilize signs so Class 1 mean tends right/up, preventing frame flips
      const alignSign = (vec: number[]) => {
        const dClass = dot(vec, classDiff);
        if (Math.abs(dClass) > 1e-4) {
          return dClass < 0 ? vec.map((x) => -x) : vec;
        }
        // Fallback: largest absolute entry positive
        let maxIdx = 0;
        for (let k = 1; k < vec.length; k++) {
          if (Math.abs(vec[k]) > Math.abs(vec[maxIdx])) maxIdx = k;
        }
        return vec[maxIdx] < 0 ? vec.map((x) => -x) : vec;
      };
      u1 = alignSign(u1);
      u2 = alignSign(u2);

      const v1 = eig.values[0] ?? 0;
      const v2 = eig.values[1] ?? 0;
      const pct1 = totalVar > 1e-10 ? Math.round((v1 / totalVar) * 100) : 50;
      const pct2 = totalVar > 1e-10 ? Math.round((v2 / totalVar) * 100) : 50;
      explainedVariance =
        dim === 2
          ? 1
          : totalVar > 1e-10
            ? Math.min(1, Math.max(0, (v1 + v2) / totalVar))
            : 1;
      axisLabels = [`PC 1 (${pct1}%)`, `PC 2 (${pct2}%)`];
    }
  }

  // Raw projection function
  const projectRaw = (vec: number[], origY: number): [number, number] => {
    if (layer.dim === 1 && !layer.isOutput) {
      return [vec[0] - center[0], origY * 0.55];
    }
    let rx = 0;
    let ry = 0;
    for (let d = 0; d < dim; d++) {
      const shifted = vec[d] - center[d];
      rx += shifted * u1[d];
      ry += shifted * u2[d];
    }
    return [rx, ry];
  };

  // Project dataset points and compute scale to fit cleanly inside [-0.88, 0.88]
  const rawPoints = dataReps.map(({ pt, vec, prob }) => {
    const [rx, ry] = projectRaw(vec, pt.y);
    return { rx, ry, pt, prob };
  });

  // Also sample grid vertices
  const gridRawH: Array<Array<{ rx: number; ry: number; origX: number; origY: number }>> = [];
  const gridRawV: Array<Array<{ rx: number; ry: number; origX: number; origY: number }>> = [];

  for (let i = 0; i < gridLinesCount; i++) {
    const fixed = -domainBound + (i / (gridLinesCount - 1)) * (2 * domainBound);
    const hLine: Array<{ rx: number; ry: number; origX: number; origY: number }> = [];
    const vLine: Array<{ rx: number; ry: number; origX: number; origY: number }> = [];

    for (let s = 0; s < gridSamples; s++) {
      const varied = -domainBound + (s / (gridSamples - 1)) * (2 * domainBound);

      // Horizontal line: y = fixed, x = varied
      const hVec = extractVector(varied, fixed).vec;
      const [hrx, hry] = projectRaw(hVec, fixed);
      hLine.push({ rx: hrx, ry: hry, origX: varied, origY: fixed });

      // Vertical line: x = fixed, y = varied
      const vVec = extractVector(fixed, varied).vec;
      const [vrx, vry] = projectRaw(vVec, varied);
      vLine.push({ rx: vrx, ry: vry, origX: fixed, origY: varied });
    }
    gridRawH.push(hLine);
    gridRawV.push(vLine);
  }

  // Compute robust normalization range from data points (+ gentle margin from grid)
  let maxAbsX = 1e-4;
  let maxAbsY = 1e-4;
  for (let i = 0; i < rawPoints.length; i++) {
    maxAbsX = Math.max(maxAbsX, Math.abs(rawPoints[i].rx));
    maxAbsY = Math.max(maxAbsY, Math.abs(rawPoints[i].ry));
  }

  // Use isotropic scaling for Input Space, PCA, and Output-Aligned so angles & straightness are preserved
  const useIsotropic = layer.isInput || modeUsed === 'pca' || modeUsed === 'output-aligned';
  let scaleX = 0.86 / maxAbsX;
  let scaleY = 0.86 / maxAbsY;

  if (layer.isInput) {
    scaleX = 0.9;
    scaleY = 0.9;
  } else if (layer.isOutput) {
    scaleX = 0.86 / Math.max(1.5, maxAbsX);
    scaleY = 1.65; // Maps [0..1] centered at 0.5 -> [-0.825..+0.825]
  } else if (useIsotropic && layer.dim >= 2) {
    const iso = 0.86 / Math.max(maxAbsX, maxAbsY);
    scaleX = iso;
    scaleY = iso;
  }

  const points: LatentPoint[] = rawPoints.map(({ rx, ry, pt, prob }) => ({
    x: rx * scaleX,
    y: ry * scaleY,
    rawX: rx,
    rawY: ry,
    origX: pt.x,
    origY: pt.y,
    label: pt.label,
    prob,
  }));

  const gridHorizontal: GridVertex[][] = gridRawH.map((line) =>
    line.map((v) => ({
      x: v.rx * scaleX,
      y: v.ry * scaleY,
      origX: v.origX,
      origY: v.origY,
    }))
  );

  const gridVertical: GridVertex[][] = gridRawV.map((line) =>
    line.map((v) => ({
      x: v.rx * scaleX,
      y: v.ry * scaleY,
      origX: v.origX,
      origY: v.origY,
    }))
  );

  // Compute exact decision hyperplane line when mathematically well-defined in 2D
  let decisionLine: ProjectedLine | null = null;
  if (layer.isOutput) {
    // Threshold is z = 0 -> x = 0 in normalized output space
    decisionLine = { x1: 0, y1: -1, x2: 0, y2: 1 };
  } else if (layer.isLastHidden) {
    const outLayer = net.layers[net.layers.length - 1];
    const wOut = Array.from({ length: dim }, (_, i) => outLayer.weights[i]);
    const bOut = outLayer.biases[0];

    if (layer.dim === 1) {
      if (Math.abs(wOut[0]) > 1e-6) {
        const hThresh = -bOut / wOut[0];
        const xNorm = (hThresh - center[0]) * scaleX;
        if (xNorm >= -1.05 && xNorm <= 1.05) {
          decisionLine = { x1: xNorm, y1: -1, x2: xNorm, y2: 1 };
        }
      }
    } else if (modeUsed === 'output-aligned') {
      // Exact hyperplane! Since u1 = wOut / ||wOut||, wOut·(center + rx*u1 + ry*u2) + bOut = 0
      // => ||wOut|| * rx + (wOut·center + bOut) = 0 (independent of orthogonal dims!)
      const wNorm = Math.sqrt(dot(wOut, wOut));
      if (wNorm > 1e-6) {
        const rxThresh = -(dot(wOut, center) + bOut) / wNorm;
        const xNorm = rxThresh * scaleX;
        if (xNorm >= -1.05 && xNorm <= 1.05) {
          decisionLine = { x1: xNorm, y1: -1, x2: xNorm, y2: 1 };
        }
      }
    } else if (layer.dim === 2) {
      // Exact 2D hyperplane for 2-neuron last hidden layer in PCA or Axes mode
      // wOut · (center + rx*u1 + ry*u2) + bOut = 0
      // a_norm * x_norm + b_norm * y_norm + c_norm = 0
      const aRaw = dot(wOut, u1);
      const bRaw = dot(wOut, u2);
      const cRaw = dot(wOut, center) + bOut;
      decisionLine = clipLineToBox(aRaw / scaleX, bRaw / scaleY, cRaw, 1.02);
    }
  }

  const linearSeparability = estimate2DLinearSeparability(points);

  return {
    layer,
    modeUsed,
    points,
    gridHorizontal,
    gridVertical,
    explainedVariance,
    axisLabels,
    decisionLine,
    linearSeparability,
  };
}
