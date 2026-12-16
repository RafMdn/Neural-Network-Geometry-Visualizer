import type { DataPoint } from './datasets';
import {
  createNetwork,
  forwardSample,
  sigmoidScalar,
  trainEpoch,
  type ActivationId,
  type NetworkModel,
} from './network';

export interface ManifoldVertex {
  /** Original orthogonal input coordinate x1 */
  x: number;
  /** Original orthogonal input coordinate x2 */
  y: number;
  /** Procrustes-aligned 2D manifold coordinate */
  mx: number;
  /** Procrustes-aligned 2D manifold coordinate */
  my: number;
  /** 3D manifold fold height (0 in flat input space; rises as layers fold space) */
  mz: number;
}

export interface ManifoldDataPoint {
  x: number;
  y: number;
  mx: number;
  my: number;
  mz: number;
  label: 0 | 1;
}

export interface ManifoldCutLine {
  /** Unit normal x of straight separating line nx*mx + ny*my + offset = 0 */
  nx: number;
  /** Unit normal y of straight separating line nx*mx + ny*my + offset = 0 */
  ny: number;
  /** Signed offset */
  offset: number;
}

export interface ManifoldLayerKeyframe {
  layerIndex: number; // 0 = input, 1..L = hidden layers
  id: string;
  label: string;
  shortLabel: string;
  subtitle: string;
  width: number;
  bendIndex: number;
  /** Estimated linear separability / accuracy on this layer's 2D manifold */
  separability: number;
  verticalLines: ManifoldVertex[][];
  horizontalLines: ManifoldVertex[][];
  points: ManifoldDataPoint[];
  /** Exact straight output decision line (defined on the final hidden layer) */
  cutLine: ManifoldCutLine | null;
}

export interface ManifoldFlowSequence {
  activation: ActivationId;
  hiddenLayers: number[];
  trainedEpochs: number;
  finalAccuracy: number;
  keyframes: ManifoldLayerKeyframe[];
}

export interface InterpolatedManifoldFrame {
  /** Continuous layer progress in [0, keyframes.length - 1] */
  progress: number;
  /** Active integer segment [fromLayer, toLayer] */
  fromLayer: number;
  toLayer: number;
  /** Local segment fraction in [0, 1] */
  localT: number;
  stageLabel: string;
  bendIndex: number;
  separability: number;
  verticalLines: ManifoldVertex[][];
  horizontalLines: ManifoldVertex[][];
  points: ManifoldDataPoint[];
  /** Exact straight decision cut fading in cleanly as progress approaches the final hidden layer */
  cutLine: ManifoldCutLine | null;
  cutLineOpacity: number;
}

export type ManifoldEasingMode = 'catmull-rom' | 'smoothstep' | 'linear';

/**
 * Symmetric Jacobi eigendecomposition for small covariance matrices (d <= 8).
 * Returns eigenvalues and corresponding unit eigenvectors sorted descending.
 */
function jacobiEigenDescending(
  mat: number[][],
  dim: number
): { values: number[]; vectors: number[][] } {
  const A = mat.map((row) => row.slice());
  const V: number[][] = Array.from({ length: dim }, (_, i) =>
    Array.from({ length: dim }, (__, j) => (i === j ? 1 : 0))
  );

  for (let iter = 0; iter < 48; iter++) {
    let p = 0;
    let q = 1;
    let maxOff = 0;
    for (let i = 0; i < dim; i++) {
      for (let j = i + 1; j < dim; j++) {
        const val = Math.abs(A[i][j]);
        if (val > maxOff) {
          maxOff = val;
          p = i;
          q = j;
        }
      }
    }
    if (maxOff < 1e-10) break;

    const app = A[p][p];
    const aqq = A[q][q];
    const apq = A[p][q];
    const tau = (aqq - app) / (2 * apq);
    const t =
      tau >= 0
        ? 1 / (tau + Math.sqrt(1 + tau * tau))
        : -1 / (-tau + Math.sqrt(1 + tau * tau));
    const c = 1 / Math.sqrt(1 + t * t);
    const s = t * c;

    A[p][p] = app - t * apq;
    A[q][q] = aqq + t * apq;
    A[p][q] = 0;
    A[q][p] = 0;

    for (let k = 0; k < dim; k++) {
      if (k === p || k === q) continue;
      const akp = A[k][p];
      const akq = A[k][q];
      A[k][p] = c * akp - s * akq;
      A[p][k] = A[k][p];
      A[k][q] = s * akp + c * akq;
      A[q][k] = A[k][q];
    }

    for (let k = 0; k < dim; k++) {
      const vkp = V[k][p];
      const vkq = V[k][q];
      V[k][p] = c * vkp - s * vkq;
      V[k][q] = s * vkp + c * vkq;
    }
  }

  const order = Array.from({ length: dim }, (_, i) => i).sort(
    (a, b) => A[b][b] - A[a][a]
  );

  return {
    values: order.map((idx) => A[idx][idx]),
    vectors: order.map((idx) => V.map((row) => row[idx])),
  };
}

/**
 * Measures average dimensionless curvature of originally straight orthogonal grid lines.
 * Strictly 0 for straight/affine lines; climbs as hidden layers bend and fold space.
 */
export function computeManifoldBendIndex(
  verticalLines: ManifoldVertex[][],
  horizontalLines: ManifoldVertex[][]
): number {
  const allLines = [...verticalLines, ...horizontalLines];
  let totalRatio = 0;
  let counted = 0;

  for (let l = 0; l < allLines.length; l++) {
    const pts = allLines[l];
    if (pts.length < 3) continue;
    const first = pts[0];
    const last = pts[pts.length - 1];
    const dx = last.mx - first.mx;
    const dy = last.my - first.my;
    const chord = Math.hypot(dx, dy);

    let pathLen = 0;
    for (let i = 1; i < pts.length; i++) {
      pathLen += Math.hypot(pts[i].mx - pts[i - 1].mx, pts[i].my - pts[i - 1].my);
    }
    if (pathLen < 1e-4) continue;

    if (chord < 1e-4) {
      totalRatio += 0.5;
      counted++;
      continue;
    }

    let maxPerp = 0;
    for (let i = 1; i < pts.length - 1; i++) {
      const px = pts[i].mx - first.mx;
      const py = pts[i].my - first.my;
      const perp = Math.abs(px * dy - py * dx) / chord;
      if (perp > maxPerp) maxPerp = perp;
    }
    totalRatio += maxPerp / Math.max(chord, pathLen * 0.5);
    counted++;
  }

  return counted > 0 ? totalRatio / counted : 0;
}

/**
 * Estimates best 2D linear separability of two classes in a 2D manifold snapshot
 * by scanning 24 cut angles and optimal threshold offsets.
 */
function estimateLinearSeparability2D(points: ManifoldDataPoint[]): number {
  if (points.length === 0) return 0;
  let best = 0.5;
  const angles = 24;
  for (let a = 0; a < angles; a++) {
    const theta = (a / angles) * Math.PI;
    const nx = Math.cos(theta);
    const ny = Math.sin(theta);

    const proj = points
      .map((p) => ({ s: p.mx * nx + p.my * ny, label: p.label }))
      .sort((u, v) => u.s - v.s);

    let totalPos = 0;
    for (let i = 0; i < proj.length; i++) {
      if (proj[i].label === 1) totalPos++;
    }
    const totalNeg = proj.length - totalPos;

    let leftPos = 0;
    let leftNeg = 0;
    for (let i = 0; i < proj.length; i++) {
      if (proj[i].label === 1) leftPos++;
      else leftNeg++;
      // Cut between i and i+1: left = 0, right = 1
      const acc1 = (leftNeg + (totalPos - leftPos)) / proj.length;
      const acc2 = (leftPos + (totalNeg - leftNeg)) / proj.length;
      if (acc1 > best) best = acc1;
      if (acc2 > best) best = acc2;
    }
  }
  return best;
}

/**
 * Computes optimal 2x2 orthogonal Procrustes alignment Q in O(2) minimizing
 * sum_i || Q * cur_i - ref_i ||^2 so successive hidden layers never spin or flip erratically.
 */
function computeOrthogonalProcrustes2D(
  refCoords: Array<{ x: number; y: number }>,
  curCoords: Array<{ x: number; y: number }>
): { q00: number; q01: number; q10: number; q11: number } {
  let a = 0;
  let b = 0;
  let c = 0;
  let d = 0;
  const n = Math.min(refCoords.length, curCoords.length);
  for (let i = 0; i < n; i++) {
    const rx = refCoords[i].x;
    const ry = refCoords[i].y;
    const cx = curCoords[i].x;
    const cy = curCoords[i].y;
    a += rx * cx;
    b += rx * cy;
    c += ry * cx;
    d += ry * cy;
  }

  // Optimal pure rotation (det = +1)
  const rotScore = Math.hypot(a + d, c - b);
  // Optimal reflection (det = -1)
  const refScore = Math.hypot(a - d, c + b);

  if (rotScore >= refScore) {
    const theta = Math.atan2(c - b, a + d);
    const cos = Math.cos(theta);
    const sin = Math.sin(theta);
    return { q00: cos, q01: -sin, q10: sin, q11: cos };
  } else {
    const phi = Math.atan2(c + b, a - d);
    const cos = Math.cos(phi);
    const sin = Math.sin(phi);
    return { q00: cos, q01: sin, q10: sin, q11: -cos };
  }
}

/**
 * Projects hidden layer activations using either PCA (intermediate hidden layers) or
 * decorrelated output-aligned basis (final hidden layer), then Procrustes-aligns to
 * the previous layer's grid for silky continuous motion.
 */
function projectHiddenLayerKeyframe(
  layerIndex: number,
  totalHiddenLayers: number,
  network: NetworkModel,
  rawGridActs: Float64Array[][],
  rawGridCoords: Array<Array<{ x: number; y: number }>>,
  rawHorizActs: Float64Array[][],
  rawHorizCoords: Array<Array<{ x: number; y: number }>>,
  rawPointActs: Float64Array[],
  points: DataPoint[],
  pointLogits: number[],
  gridLogits: number[][],
  horizLogits: number[][],
  prevRefGrid: Array<{ x: number; y: number }>
): ManifoldLayerKeyframe {
  const dim = rawGridActs[0][0].length;
  const lines = rawGridActs.length;
  const samples = rawGridActs[0].length;
  const totalGrid = lines * samples;
  const isFinalHidden = layerIndex === totalHiddenLayers;

  // Mean hidden activation over grid
  const mean = new Float64Array(dim);
  for (let i = 0; i < lines; i++) {
    for (let s = 0; s < samples; s++) {
      const h = rawGridActs[i][s];
      for (let d = 0; d < dim; d++) mean[d] += h[d];
    }
  }
  for (let d = 0; d < dim; d++) mean[d] /= totalGrid;

  const u1 = new Float64Array(dim);
  const u2 = new Float64Array(dim);
  const u3 = new Float64Array(dim);
  let has3rdDim = false;
  let splitRaw = 0;
  let hasCutLine = false;

  if (isFinalHidden) {
    // Align u1 with exact output weight normal w_out, decorrelate u2 against active covU1
    const lastLayer = network.layers[network.layers.length - 1];
    let wNormSq = 0;
    for (let d = 0; d < dim; d++) {
      u1[d] = lastLayer.weights[d];
      wNormSq += u1[d] * u1[d];
    }
    const wOutNorm = Math.sqrt(wNormSq);
    if (wOutNorm > 1e-6) {
      for (let d = 0; d < dim; d++) u1[d] /= wOutNorm;
      let wDotMean = 0;
      for (let d = 0; d < dim; d++) wDotMean += lastLayer.weights[d] * mean[d];
      splitRaw = -(wDotMean + lastLayer.biases[0]) / wOutNorm;
      hasCutLine = true;
    } else {
      u1[0] = 1;
    }

    const corrY = new Float64Array(dim);
    const corrX = new Float64Array(dim);
    const covU1 = new Float64Array(dim);
    let sumP1Sq = 0;

    for (let i = 0; i < lines; i++) {
      for (let s = 0; s < samples; s++) {
        const h = rawGridActs[i][s];
        const coord = rawGridCoords[i][s];
        let p1 = 0;
        for (let d = 0; d < dim; d++) p1 += (h[d] - mean[d]) * u1[d];
        sumP1Sq += p1 * p1;
        for (let d = 0; d < dim; d++) {
          const dh = h[d] - mean[d];
          corrY[d] += dh * coord.y;
          corrX[d] += dh * coord.x;
          covU1[d] += dh * p1;
        }
      }
    }

    const decorrelate = (vec: Float64Array): { dir: Float64Array; spread: number } => {
      const dir = new Float64Array(dim);
      if (sumP1Sq > 1e-8) {
        let vDot = 0;
        for (let d = 0; d < dim; d++) vDot += vec[d] * covU1[d];
        const alpha = vDot / sumP1Sq;
        for (let d = 0; d < dim; d++) dir[d] = vec[d] - alpha * u1[d];
      } else {
        let dot = 0;
        for (let d = 0; d < dim; d++) dot += vec[d] * u1[d];
        for (let d = 0; d < dim; d++) dir[d] = vec[d] - dot * u1[d];
      }
      let nSq = 0;
      for (let d = 0; d < dim; d++) nSq += dir[d] * dir[d];
      const norm = Math.sqrt(nSq);
      if (norm < 1e-6) return { dir, spread: 0 };
      for (let d = 0; d < dim; d++) dir[d] /= norm;

      let spreadSq = 0;
      for (let i = 0; i < lines; i++) {
        for (let s = 0; s < samples; s++) {
          const h = rawGridActs[i][s];
          let p2 = 0;
          for (let d = 0; d < dim; d++) p2 += (h[d] - mean[d]) * dir[d];
          spreadSq += p2 * p2;
        }
      }
      return { dir, spread: Math.sqrt(spreadSq / totalGrid) };
    };

    let sec = decorrelate(corrY);
    const secX = decorrelate(corrX);
    if (secX.spread > sec.spread * 1.35 && sec.spread < 0.08) sec = secX;
    else if (sec.spread < 1e-4) sec = secX;
    if (sec.spread < 1e-5) {
      for (let k = 0; k < dim; k++) {
        const fb = new Float64Array(dim);
        fb[k] = 1;
        const cand = decorrelate(fb);
        if (cand.spread > sec.spread) sec = cand;
      }
    }
    for (let d = 0; d < dim; d++) u2[d] = sec.dir[d];
  } else {
    // Intermediate hidden layer: PCA top 3 axes via Jacobi eigendecomposition
    const cov: number[][] = Array.from({ length: dim }, () =>
      Array.from({ length: dim }, () => 0)
    );
    for (let i = 0; i < lines; i++) {
      for (let s = 0; s < samples; s++) {
        const h = rawGridActs[i][s];
        for (let a = 0; a < dim; a++) {
          const dha = h[a] - mean[a];
          for (let b = a; b < dim; b++) {
            cov[a][b] += dha * (h[b] - mean[b]);
          }
        }
      }
    }
    for (let a = 0; a < dim; a++) {
      for (let b = a; b < dim; b++) {
        cov[a][b] /= totalGrid;
        cov[b][a] = cov[a][b];
      }
    }

    const eig = jacobiEigenDescending(cov, dim);
    for (let d = 0; d < dim; d++) {
      u1[d] = eig.vectors[0]?.[d] ?? (d === 0 ? 1 : 0);
      u2[d] = eig.vectors[1]?.[d] ?? (d === 1 ? 1 : 0);
      if (dim >= 3 && eig.values[2] > 1e-5) {
        u3[d] = eig.vectors[2][d];
        has3rdDim = true;
      }
    }
  }

  const projectRaw = (h: Float64Array): { p1: number; p2: number; p3: number } => {
    let p1 = 0;
    let p2 = 0;
    let p3 = 0;
    for (let d = 0; d < dim; d++) {
      const dh = h[d] - mean[d];
      p1 += dh * u1[d];
      p2 += dh * u2[d];
      if (has3rdDim) p3 += dh * u3[d];
    }
    return { p1, p2, p3 };
  };

  let maxAbsX = 0;
  let maxAbsY = 0;
  let maxAbsZ = 0;
  for (let i = 0; i < lines; i++) {
    for (let s = 0; s < samples; s++) {
      const pr = projectRaw(rawGridActs[i][s]);
      if (Math.abs(pr.p1) > maxAbsX) maxAbsX = Math.abs(pr.p1);
      if (Math.abs(pr.p2) > maxAbsY) maxAbsY = Math.abs(pr.p2);
      if (Math.abs(pr.p3) > maxAbsZ) maxAbsZ = Math.abs(pr.p3);
    }
  }

  const scaleX = maxAbsX > 1e-4 ? 0.84 / maxAbsX : 1;
  const scaleY = maxAbsY > 1e-4 ? 0.84 / maxAbsY : 1;
  const depthWeight = 0.55 + 0.35 * (layerIndex / Math.max(1, totalHiddenLayers));
  const scaleZ = has3rdDim && maxAbsZ > 1e-4 ? depthWeight / maxAbsZ : 0;

  // Build unaligned 2D coordinates on grid for Procrustes matching against previous layer
  const curFlat: Array<{ x: number; y: number }> = [];
  for (let i = 0; i < lines; i++) {
    for (let s = 0; s < samples; s++) {
      const pr = projectRaw(rawGridActs[i][s]);
      curFlat.push({ x: pr.p1 * scaleX, y: pr.p2 * scaleY });
    }
  }

  const Q = computeOrthogonalProcrustes2D(prevRefGrid, curFlat);

  const map2D = (p1: number, p2: number): { mx: number; my: number } => {
    const ux = p1 * scaleX;
    const uy = p2 * scaleY;
    return {
      mx: Q.q00 * ux + Q.q01 * uy,
      my: Q.q10 * ux + Q.q11 * uy,
    };
  };

  const mapZ = (p3: number, logit: number): number => {
    if (isFinalHidden) {
      // On the final hidden layer, show the exact output gravity well height (0 if linear flat)
      return network.activation === 'linear'
        ? Math.tanh(logit * 0.28) * 0.42
        : Math.tanh(logit * 0.42) * 0.88;
    }
    return p3 * scaleZ;
  };

  const verticalLines: ManifoldVertex[][] = [];
  for (let i = 0; i < lines; i++) {
    const col: ManifoldVertex[] = [];
    for (let s = 0; s < samples; s++) {
      const pr = projectRaw(rawGridActs[i][s]);
      const pos = map2D(pr.p1, pr.p2);
      const coord = rawGridCoords[i][s];
      col.push({
        x: coord.x,
        y: coord.y,
        mx: pos.mx,
        my: pos.my,
        mz: mapZ(pr.p3, gridLogits[i][s]),
      });
    }
    verticalLines.push(col);
  }

  const horizontalLines: ManifoldVertex[][] = [];
  for (let i = 0; i < lines; i++) {
    const row: ManifoldVertex[] = [];
    for (let s = 0; s < samples; s++) {
      const pr = projectRaw(rawHorizActs[i][s]);
      const pos = map2D(pr.p1, pr.p2);
      const coord = rawHorizCoords[i][s];
      row.push({
        x: coord.x,
        y: coord.y,
        mx: pos.mx,
        my: pos.my,
        mz: mapZ(pr.p3, horizLogits[i][s]),
      });
    }
    horizontalLines.push(row);
  }

  const manifoldPoints: ManifoldDataPoint[] = points.map((pt, idx) => {
    const pr = projectRaw(rawPointActs[idx]);
    const pos = map2D(pr.p1, pr.p2);
    return {
      x: pt.x,
      y: pt.y,
      mx: pos.mx,
      my: pos.my,
      mz: mapZ(pr.p3, pointLogits[idx]),
      label: pt.label,
    };
  });

  // Rotate exact output decision line (ux = splitX) by the exact same orthogonal matrix Q
  let cutLine: ManifoldCutLine | null = null;
  if (isFinalHidden && hasCutLine) {
    const splitX = splitRaw * scaleX;
    // Before rotation: 1*ux + 0*uy - splitX = 0
    // After rotation m = Q u => u = Q^T m => (Q e1)·m - splitX = 0
    cutLine = {
      nx: Q.q00,
      ny: Q.q10,
      offset: -splitX,
    };
  }

  const bendIndex = computeManifoldBendIndex(verticalLines, horizontalLines);
  let separability = estimateLinearSeparability2D(manifoldPoints);
  if (isFinalHidden) {
    let correct = 0;
    for (let i = 0; i < points.length; i++) {
      const pred: 0 | 1 = sigmoidScalar(pointLogits[i]) >= 0.5 ? 1 : 0;
      if (pred === points[i].label) correct++;
    }
    const modelAcc = points.length > 0 ? correct / points.length : 0;
    separability = Math.max(separability, modelAcc);
  }

  return {
    layerIndex,
    id: `hidden-${layerIndex}`,
    label: `Layer ${layerIndex}`,
    shortLabel: `L${layerIndex}`,
    subtitle: isFinalHidden
      ? `Final Hidden (${dim}u) · Ready for Linear Cut`
      : `Hidden Layer ${layerIndex} (${dim}u)`,
    width: dim,
    bendIndex,
    separability,
    verticalLines,
    horizontalLines,
    points: manifoldPoints,
    cutLine,
  };
}

/**
 * Trains a multi-layer network on Concentric Rings and extracts a Procrustes-aligned
 * sequence of layer manifolds (Input -> Hidden 1 -> ... -> Hidden L) for smooth
 * continuous animation interpolation.
 */
export function buildManifoldFlowSequence(
  points: DataPoint[],
  activation: ActivationId = 'tanh',
  hiddenLayers: number[] = [6, 6, 4],
  trainEpochs = 140,
  seed = 2026,
  lineCount = 9,
  samplesPerLine = 25,
  bound = 1.0
): ManifoldFlowSequence {
  const net = createNetwork(hiddenLayers, activation, seed);
  const lr = activation === 'relu' ? 0.032 : activation === 'linear' ? 0.03 : 0.05;
  for (let e = 0; e < trainEpochs; e++) {
    trainEpoch(net, points, lr);
  }

  const lines = Math.max(3, lineCount);
  const samples = Math.max(5, samplesPerLine);
  const numHidden = hiddenLayers.length;

  // Evaluate full forward pass for every vertical/horizontal grid sample and dataset point
  const gridCoords: Array<Array<{ x: number; y: number }>> = [];
  const horizCoords: Array<Array<{ x: number; y: number }>> = [];
  const gridActsByLayer: Float64Array[][][] = Array.from({ length: numHidden }, () => []);
  const horizActsByLayer: Float64Array[][][] = Array.from({ length: numHidden }, () => []);
  const gridLogits: number[][] = [];
  const horizLogits: number[][] = [];

  for (let i = 0; i < lines; i++) {
    const fixed = -bound + (i / (lines - 1)) * (2 * bound);
    const vCoords: Array<{ x: number; y: number }> = [];
    const hCoords: Array<{ x: number; y: number }> = [];
    const vLogits: number[] = [];
    const hLogits: number[] = [];
    for (let l = 0; l < numHidden; l++) {
      gridActsByLayer[l].push([]);
      horizActsByLayer[l].push([]);
    }

    for (let s = 0; s < samples; s++) {
      const sweep = -bound + (s / (samples - 1)) * (2 * bound);

      const cacheV = forwardSample(net, fixed, sweep);
      vCoords.push({ x: fixed, y: sweep });
      vLogits.push(cacheV.preActivations[net.layers.length - 1][0]);
      for (let l = 0; l < numHidden; l++) {
        gridActsByLayer[l][i].push(cacheV.activations[l + 1]);
      }

      const cacheH = forwardSample(net, sweep, fixed);
      hCoords.push({ x: sweep, y: fixed });
      hLogits.push(cacheH.preActivations[net.layers.length - 1][0]);
      for (let l = 0; l < numHidden; l++) {
        horizActsByLayer[l][i].push(cacheH.activations[l + 1]);
      }
    }

    gridCoords.push(vCoords);
    horizCoords.push(hCoords);
    gridLogits.push(vLogits);
    horizLogits.push(hLogits);
  }

  const pointActsByLayer: Float64Array[][] = Array.from({ length: numHidden }, () => []);
  const pointLogits: number[] = [];
  let correct = 0;
  for (let i = 0; i < points.length; i++) {
    const p = points[i];
    const cache = forwardSample(net, p.x, p.y);
    const z = cache.preActivations[net.layers.length - 1][0];
    pointLogits.push(z);
    const pred: 0 | 1 = sigmoidScalar(z) >= 0.5 ? 1 : 0;
    if (pred === p.label) correct++;
    for (let l = 0; l < numHidden; l++) {
      pointActsByLayer[l].push(cache.activations[l + 1]);
    }
  }

  // Keyframe 0: Flat orthogonal Input Space
  const inputScale = 0.84 / bound;
  const inputVertical: ManifoldVertex[][] = gridCoords.map((col) =>
    col.map((c) => ({ x: c.x, y: c.y, mx: c.x * inputScale, my: c.y * inputScale, mz: 0 }))
  );
  const inputHorizontal: ManifoldVertex[][] = horizCoords.map((row) =>
    row.map((c) => ({ x: c.x, y: c.y, mx: c.x * inputScale, my: c.y * inputScale, mz: 0 }))
  );
  const inputPoints: ManifoldDataPoint[] = points.map((p) => ({
    x: p.x,
    y: p.y,
    mx: p.x * inputScale,
    my: p.y * inputScale,
    mz: 0,
    label: p.label,
  }));

  const inputKeyframe: ManifoldLayerKeyframe = {
    layerIndex: 0,
    id: 'input',
    label: 'Input',
    shortLabel: 'In',
    subtitle: 'Flat ℝ² Cartesian Coordinates',
    width: 2,
    bendIndex: 0,
    separability: estimateLinearSeparability2D(inputPoints),
    verticalLines: inputVertical,
    horizontalLines: inputHorizontal,
    points: inputPoints,
    cutLine: null,
  };

  const keyframes: ManifoldLayerKeyframe[] = [inputKeyframe];
  let prevRefFlat: Array<{ x: number; y: number }> = [];
  for (let i = 0; i < lines; i++) {
    for (let s = 0; s < samples; s++) {
      const v = inputVertical[i][s];
      prevRefFlat.push({ x: v.mx, y: v.my });
    }
  }

  for (let l = 0; l < numHidden; l++) {
    const kf = projectHiddenLayerKeyframe(
      l + 1,
      numHidden,
      net,
      gridActsByLayer[l],
      gridCoords,
      horizActsByLayer[l],
      horizCoords,
      pointActsByLayer[l],
      points,
      pointLogits,
      gridLogits,
      horizLogits,
      prevRefFlat
    );
    keyframes.push(kf);

    // Update alignment reference to this hidden layer for smooth continuity into the next layer
    prevRefFlat = [];
    for (let i = 0; i < lines; i++) {
      for (let s = 0; s < samples; s++) {
        const v = kf.verticalLines[i][s];
        prevRefFlat.push({ x: v.mx, y: v.my });
      }
    }
  }

  return {
    activation,
    hiddenLayers: [...hiddenLayers],
    trainedEpochs: trainEpochs,
    finalAccuracy: points.length > 0 ? correct / points.length : 0,
    keyframes,
  };
}

/**
 * Evaluates a damped Cardinal / Catmull-Rom spline value across four keyframe scalars.
 * Exact at u=0 (returns p1) and u=1 (returns p2); linear-combination weights preserve
 * strict straightness when every keyframe is an affine linear grid.
 */
export function evalCardinalSpline(
  p0: number,
  p1: number,
  p2: number,
  p3: number,
  u: number,
  tension = 0.42
): number {
  const u2 = u * u;
  const u3 = u2 * u;
  const m1 = tension * (p2 - p0);
  const m2 = tension * (p3 - p1);

  const h00 = 2 * u3 - 3 * u2 + 1;
  const h10 = u3 - 2 * u2 + u;
  const h01 = -2 * u3 + 3 * u2;
  const h11 = u3 - u2;

  return h00 * p1 + h10 * m1 + h01 * p2 + h11 * m2;
}

/**
 * Smoothly interpolates the entire Cartesian grid and dataset points at any continuous
 * manifold depth progress in [0, keyframes.length - 1].
 */
export function sampleManifoldFlow(
  sequence: ManifoldFlowSequence,
  progress: number,
  easing: ManifoldEasingMode = 'catmull-rom'
): InterpolatedManifoldFrame {
  const kfs = sequence.keyframes;
  const maxStage = Math.max(0, kfs.length - 1);
  const clamped = Math.max(0, Math.min(maxStage, progress));
  const seg = Math.min(Math.floor(clamped), Math.max(0, maxStage - 1));
  const rawU = clamped - seg;

  const kf0 = kfs[Math.max(0, seg - 1)];
  const kf1 = kfs[seg];
  const kf2 = kfs[Math.min(maxStage, seg + 1)];
  const kf3 = kfs[Math.min(maxStage, seg + 2)];

  const smoothU = rawU * rawU * (3 - 2 * rawU);
  const blendScalar = (a0: number, a1: number, a2: number, a3: number): number => {
    if (easing === 'linear') {
      return a1 + (a2 - a1) * rawU;
    }
    if (easing === 'smoothstep') {
      return a1 + (a2 - a1) * smoothU;
    }
    // Catmull-Rom / damped Cardinal spline across multi-layer manifold trajectory
    return evalCardinalSpline(a0, a1, a2, a3, rawU, 0.38);
  };

  const interpLineSet = (
    set0: ManifoldVertex[][],
    set1: ManifoldVertex[][],
    set2: ManifoldVertex[][],
    set3: ManifoldVertex[][]
  ): ManifoldVertex[][] =>
    set1.map((line, i) =>
      line.map((v1, s) => {
        const v0 = set0[i][s];
        const v2 = set2[i][s];
        const v3 = set3[i][s];
        return {
          x: v1.x,
          y: v1.y,
          mx: blendScalar(v0.mx, v1.mx, v2.mx, v3.mx),
          my: blendScalar(v0.my, v1.my, v2.my, v3.my),
          mz: blendScalar(v0.mz, v1.mz, v2.mz, v3.mz),
        };
      })
    );

  const verticalLines = interpLineSet(
    kf0.verticalLines,
    kf1.verticalLines,
    kf2.verticalLines,
    kf3.verticalLines
  );
  const horizontalLines = interpLineSet(
    kf0.horizontalLines,
    kf1.horizontalLines,
    kf2.horizontalLines,
    kf3.horizontalLines
  );

  const points: ManifoldDataPoint[] = kf1.points.map((p1, idx) => {
    const p0 = kf0.points[idx];
    const p2 = kf2.points[idx];
    const p3 = kf3.points[idx];
    return {
      x: p1.x,
      y: p1.y,
      mx: blendScalar(p0.mx, p1.mx, p2.mx, p3.mx),
      my: blendScalar(p0.my, p1.my, p2.my, p3.my),
      mz: blendScalar(p0.mz, p1.mz, p2.mz, p3.mz),
      label: p1.label,
    };
  });

  const bendIndex = computeManifoldBendIndex(verticalLines, horizontalLines);
  const separability = kf1.separability + (kf2.separability - kf1.separability) * smoothU;

  // Fade in the exact final straight decision cut during the last 40% of the final layer transition
  const finalKf = kfs[maxStage];
  const distToEnd = maxStage - clamped;
  const cutLineOpacity =
    finalKf.cutLine && distToEnd < 0.45 ? Math.max(0, Math.min(1, 1 - distToEnd / 0.45)) : 0;

  let stageLabel = kf1.label;
  if (rawU > 0.04 && rawU < 0.96 && kf1.layerIndex !== kf2.layerIndex) {
    stageLabel = `${kf1.label} → ${kf2.label}`;
  } else if (rawU >= 0.96) {
    stageLabel = kf2.label;
  }

  return {
    progress: clamped,
    fromLayer: kf1.layerIndex,
    toLayer: kf2.layerIndex,
    localT: rawU,
    stageLabel,
    bendIndex,
    separability,
    verticalLines,
    horizontalLines,
    points,
    cutLine: finalKf.cutLine,
    cutLineOpacity,
  };
}
