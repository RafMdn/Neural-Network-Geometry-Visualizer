import type { DataPoint } from './datasets';
import {
  activate,
  createNetwork,
  forwardSample,
  sigmoidScalar,
  type ActivationId,
  type NetworkModel,
} from './network';
import type { Camera3D, ProjectedPoint3D } from './surface3d';

export type SpaceChapterId =
  | 'impossible-cut'
  | 'matrix-transform'
  | 'activation-fold'
  | 'hidden-bowl'
  | 'output-slice'
  | 'deep-bridge';

export interface SpaceChapterMeta {
  id: SpaceChapterId;
  number: string;
  shortTitle: string;
  title: string;
  kicker: string;
  summary: string;
  keyInsight: string;
}

export const SPACE_CHAPTERS: SpaceChapterMeta[] = [
  {
    id: 'impossible-cut',
    number: '01',
    shortTitle: 'The Impossible Cut',
    title: 'Why No Straight Line Can Separate the Rings',
    kicker: 'Chapter 1 · The Geometric Mystery',
    summary:
      'Try dragging or rotating a straight cut across the Concentric Rings. Because the azure core sits completely inside the amber ring, any straight line traps points on the wrong side—yet lifting the plane into a 3D gravity well separates them cleanly.',
    keyInsight:
      'A straight cut caps near ~55% accuracy on Concentric Rings. Bending space downward in the center lets a single flat slice at z = 0 separate both classes.',
  },
  {
    id: 'matrix-transform',
    number: '02',
    shortTitle: 'Matrix Multiplication',
    title: 'What a Matrix Actually Does to Space',
    kicker: 'Chapter 2 · Linear Algebra as Geometry',
    summary:
      'Every neural network layer begins with W·x + b. The columns of W tell you where the basis arrows î and ĵ land, while b slides the origin. Scrub the matrix entries or drag î and ĵ on the grid to stretch, rotate, or shear space.',
    keyInsight:
      'Matrix multiplication keeps every straight line straight and every parallel pair parallel. Stack a hundred linear layers without a bend and the core still stays trapped inside the ring.',
  },
  {
    id: 'activation-fold',
    number: '03',
    shortTitle: 'The Fold',
    title: 'How One Activation Creases Flat Space',
    kicker: 'Chapter 3 · Nonlinearity',
    summary:
      'Before activation, a neuron z = w₁x₁ + w₂x₂ + b is just a tilted flat plank. Turning on ReLU snaps the entire negative half flat to zero—literally folding the sheet along a crease into a flat floor and an upward ramp.',
    keyInsight:
      'ReLU makes a crisp paper crease; Tanh and Sigmoid make smooth rubber bends. One fold alone only walls off one side—to enclose the center, we need several folds working together.',
  },
  {
    id: 'hidden-bowl',
    number: '04',
    shortTitle: 'Building the Bowl',
    title: 'A Single Hidden Layer Carves the Gravity Well',
    kicker: 'Chapter 4 · Composing ReLU Ramps',
    summary:
      'Place three ReLU neurons facing outward around the origin. Toggle each neuron on one by one: one ramp blocks a side, two form a corner trough, and three surround a flat triangular pocket right where the blue dots live.',
    keyInsight:
      'The middle layer identifies "what is the middle" by leaving the center flat at zero while bending every outer direction upward. In 3D hidden space (h₁, h₂, h₃), the blue cluster collapses to the origin.',
  },
  {
    id: 'output-slice',
    number: '05',
    shortTitle: 'Pulling the Center Down',
    title: 'Negative in the Core, Positive on the Rim',
    kicker: 'Chapter 5 · Output Layer & Sigmoid Slice',
    summary:
      'Once the hidden layer lifts the outer ring while keeping the center flat, the output layer has an easy job: a negative bias pulls the flat center below zero (-1), positive weights push the ramps above zero (+1), and Sigmoid turns height into class probability.',
    keyInsight:
      'That gravity-well bowl is not magic—it is literally the sum of three simple ReLU ramps shifted downward so z = 0 slices right between the core and the ring.',
  },
  {
    id: 'deep-bridge',
    number: '06',
    shortTitle: 'Deep Folding',
    title: 'From One Bowl to Deep Composition',
    kicker: 'Chapter 6 · Take It to the Workbench',
    summary:
      'Adding more hidden neurons rounds the triangular bowl into a smooth circular funnel; adding more hidden layers lets the network fold an already-folded sheet to unwind intertwined spirals. Open this exact bowl in the Network Visualizer to dissect every weight.',
    keyInsight:
      'Every complex decision boundary in deep learning is built from these exact primitives: matrix warps, activation folds, and weighted sums.',
  },
];

export interface Matrix2x2 {
  a: number; // w11 (i-hat x)
  b: number; // w12 (j-hat x)
  c: number; // w21 (i-hat y)
  d: number; // w22 (j-hat y)
}

export interface Vec2 {
  x: number;
  y: number;
}

export interface MatrixPreset {
  id: string;
  label: string;
  matrix: Matrix2x2;
  bias: Vec2;
  note: string;
}

export const MATRIX_PRESETS: MatrixPreset[] = [
  {
    id: 'identity',
    label: 'Identity',
    matrix: { a: 1, b: 0, c: 0, d: 1 },
    bias: { x: 0, y: 0 },
    note: 'Leaves space untouched: î = (1, 0), ĵ = (0, 1).',
  },
  {
    id: 'rotate',
    label: 'Rotate 45°',
    matrix: { a: 0.71, b: -0.71, c: 0.71, d: 0.71 },
    bias: { x: 0, y: 0 },
    note: 'Rigid rotation preserves area (det = 1.00) and angles.',
  },
  {
    id: 'shear',
    label: 'Shear',
    matrix: { a: 1, b: 0.75, c: 0, d: 1 },
    bias: { x: 0, y: 0 },
    note: 'Tilts vertical lines while keeping parallel lines parallel.',
  },
  {
    id: 'stretch',
    label: 'Stretch',
    matrix: { a: 1.35, b: 0, c: 0, d: 0.65 },
    bias: { x: 0.15, y: -0.1 },
    note: 'Squashes vertically, stretches horizontally, and shifts by b.',
  },
  {
    id: 'collapse',
    label: 'Collapse (det 0)',
    matrix: { a: 0.85, b: 0.85, c: 0.45, d: 0.45 },
    bias: { x: 0, y: 0 },
    note: 'Both basis arrows land on the same line—2D space flattens to 1D.',
  },
];

export interface LinearCutEvaluation {
  accuracy: number;
  correctCount: number;
  totalCount: number;
  w1: number;
  w2: number;
  bias: number;
  /** Segment endpoints clipped to [-bound, +bound]^2 */
  segment: [Vec2, Vec2] | null;
}

/**
 * Evaluates a single linear half-plane w1*x + w2*y + bias >= 0 on a binary dataset.
 * Picks the better polarity (+/-) so dragging the line reflects the best linear classifier on that cut.
 */
export function evaluateLinearCut(
  points: DataPoint[],
  angleRad: number,
  bias: number,
  bound = 1.05
): LinearCutEvaluation {
  const w1 = Math.cos(angleRad);
  const w2 = Math.sin(angleRad);

  let directCorrect = 0;
  let flippedCorrect = 0;
  for (let i = 0; i < points.length; i++) {
    const p = points[i];
    const z = w1 * p.x + w2 * p.y + bias;
    const predDirect: 0 | 1 = z >= 0 ? 1 : 0;
    if (predDirect === p.label) directCorrect++;
    else flippedCorrect++;
  }

  const bestCorrect = Math.max(directCorrect, flippedCorrect);
  const accuracy = points.length > 0 ? bestCorrect / points.length : 0;
  const segment = clipLineToSquare(w1, w2, bias, bound);

  return {
    accuracy,
    correctCount: bestCorrect,
    totalCount: points.length,
    w1,
    w2,
    bias,
    segment,
  };
}

export function clipLineToSquare(
  w1: number,
  w2: number,
  b: number,
  bound = 1.05
): [Vec2, Vec2] | null {
  const eps = 1e-7;
  if (Math.hypot(w1, w2) < eps) return null;

  const hits: Vec2[] = [];
  const pushUnique = (x: number, y: number) => {
    if (x < -bound - 1e-4 || x > bound + 1e-4 || y < -bound - 1e-4 || y > bound + 1e-4) {
      return;
    }
    const cx = Math.max(-bound, Math.min(bound, x));
    const cy = Math.max(-bound, Math.min(bound, y));
    for (const h of hits) {
      if (Math.hypot(h.x - cx, h.y - cy) < 1e-3) return;
    }
    hits.push({ x: cx, y: cy });
  };

  if (Math.abs(w2) > eps) {
    pushUnique(-bound, -(w1 * -bound + b) / w2);
    pushUnique(bound, -(w1 * bound + b) / w2);
  }
  if (Math.abs(w1) > eps) {
    pushUnique(-(w2 * -bound + b) / w1, -bound);
    pushUnique(-(w2 * bound + b) / w1, bound);
  }

  if (hits.length < 2) return null;
  return [hits[0], hits[1]];
}

export function applyAffine2D(
  x: number,
  y: number,
  matrix: Matrix2x2,
  bias: Vec2,
  blend = 1
): Vec2 {
  const tx = matrix.a * x + matrix.b * y + bias.x;
  const ty = matrix.c * x + matrix.d * y + bias.y;
  const t = Math.max(0, Math.min(1, blend));
  return {
    x: x + (tx - x) * t,
    y: y + (ty - y) * t,
  };
}

export function determinant2D(matrix: Matrix2x2): number {
  return matrix.a * matrix.d - matrix.b * matrix.c;
}

export interface SingleNeuronFoldSample {
  preActivation: number;
  activated: number;
  blendedHeight: number;
}

/**
 * Evaluates a single neuron z = slope * (cos(angle)*x + sin(angle)*y) + bias
 * and blends between the flat tilted linear plank (foldStrength=0) and
 * the activated folded sheet (foldStrength=1).
 */
export function evaluateSingleNeuronFold(
  x: number,
  y: number,
  angleRad: number,
  bias: number,
  activation: ActivationId,
  foldStrength = 1,
  slope = 2.6
): SingleNeuronFoldSample {
  const w1 = Math.cos(angleRad) * slope;
  const w2 = Math.sin(angleRad) * slope;
  const z = w1 * x + w2 * y + bias;
  // Pure ReLU (exact 0 floor) makes the geometric crease clearest in Chapter 3
  const act = activation === 'relu' ? Math.max(0, z) : activate(z, activation);
  const t = Math.max(0, Math.min(1, foldStrength));
  return {
    preActivation: z,
    activated: act,
    blendedHeight: z + (act - z) * t,
  };
}

export interface BowlNeuronDef {
  index: number;
  angleRad: number;
  w1: number;
  w2: number;
  bias: number;
  color: string;
  label: string;
}

export interface BowlModelParams {
  neuronCount: number;
  radius: number;
  slope: number;
  outWeight: number;
  outBias: number;
  activeMask: boolean[];
  /** 0 = raw logit height z_out, 1 = squashed readout mapped to [-1, +1] via 2*sigmoid(z)-1 */
  sigmoidSquash: number;
}

export const DEFAULT_BOWL_PARAMS: BowlModelParams = {
  neuronCount: 3,
  radius: 0.15,
  slope: 4.0,
  outWeight: 2.6,
  outBias: -2.55,
  activeMask: [true, true, true],
  sigmoidSquash: 0,
};

const BOWL_NEURON_COLORS = [
  '#0284c7', // sky-600
  '#d97706', // amber-600
  '#7c3aed', // violet-600
  '#059669', // emerald-600
  '#e11d48', // rose-600
  '#0891b2', // cyan-600
];

export function getBowlNeurons(params: Pick<BowlModelParams, 'neuronCount' | 'radius' | 'slope'>): BowlNeuronDef[] {
  const count = Math.max(3, Math.min(6, Math.round(params.neuronCount)));
  const neurons: BowlNeuronDef[] = [];
  for (let k = 0; k < count; k++) {
    const angleRad = -Math.PI / 2 + (k * Math.PI * 2) / count;
    const ux = Math.cos(angleRad);
    const uy = Math.sin(angleRad);
    neurons.push({
      index: k,
      angleRad,
      w1: ux * params.slope,
      w2: uy * params.slope,
      bias: -params.radius * params.slope,
      color: BOWL_NEURON_COLORS[k % BOWL_NEURON_COLORS.length],
      label: `Neuron ${k + 1}`,
    });
  }
  return neurons;
}

export interface BowlEvaluation {
  hidden: number[];
  summedRamp: number;
  logit: number;
  prob: number;
  /** Signed readout in [-1, +1]: -1 = blue core, +1 = amber ring */
  signedReadout: number;
  /** Display height blended between raw logit and scaled signed readout */
  displayHeight: number;
}

export function evaluateBowlPoint(
  x: number,
  y: number,
  params: BowlModelParams
): BowlEvaluation {
  const neurons = getBowlNeurons(params);
  const hidden: number[] = [];
  let summedRamp = 0;

  for (let k = 0; k < neurons.length; k++) {
    const n = neurons[k];
    const z = n.w1 * x + n.w2 * y + n.bias;
    const h = z > 0 ? z : 0;
    const isOn = params.activeMask[k] ?? true;
    const effective = isOn ? h : 0;
    hidden.push(effective);
    summedRamp += effective;
  }

  const logit = params.outWeight * summedRamp + params.outBias;
  const prob = sigmoidScalar(logit);
  const signedReadout = prob * 2 - 1; // [-1, +1]
  const t = Math.max(0, Math.min(1, params.sigmoidSquash));
  // Scale signedReadout to [-1.6, +1.6] so the squashed bowl sits cleanly in 3D space
  const displayHeight = logit * (1 - t) + signedReadout * 1.6 * t;

  return {
    hidden,
    summedRamp,
    logit,
    prob,
    signedReadout,
    displayHeight,
  };
}

export function evaluateBowlAccuracy(
  points: DataPoint[],
  params: BowlModelParams
): { accuracy: number; correctCount: number; totalCount: number; activeNeurons: number } {
  let correct = 0;
  for (let i = 0; i < points.length; i++) {
    const p = points[i];
    const ev = evaluateBowlPoint(p.x, p.y, params);
    const pred: 0 | 1 = ev.logit >= 0 ? 1 : 0;
    if (pred === p.label) correct++;
  }
  const activeNeurons = params.activeMask
    .slice(0, params.neuronCount)
    .filter(Boolean).length;
  return {
    accuracy: points.length > 0 ? correct / points.length : 0,
    correctCount: correct,
    totalCount: points.length,
    activeNeurons,
  };
}

/**
 * Builds a real ManifoldLab NetworkModel populated with the exact analytical
 * single-hidden-layer ReLU bowl weights, ready to hand off to the full Network Visualizer.
 */
export function buildBowlNetworkModel(params: BowlModelParams): NetworkModel {
  const count = Math.max(3, Math.min(6, Math.round(params.neuronCount)));
  const net = createNetwork([count], 'relu', 2026);
  const neurons = getBowlNeurons(params);

  // Layer 0: input (2) -> hidden (count)
  const l0 = net.layers[0];
  for (let k = 0; k < count; k++) {
    const n = neurons[k];
    l0.weights[k * 2 + 0] = n.w1;
    l0.weights[k * 2 + 1] = n.w2;
    l0.biases[k] = n.bias;
  }

  // Layer 1: hidden (count) -> output (1)
  const l1 = net.layers[1];
  for (let k = 0; k < count; k++) {
    const isOn = params.activeMask[k] ?? true;
    l1.weights[k] = isOn ? params.outWeight : 0;
  }
  l1.biases[0] = params.outBias;

  net.epoch = 1;
  return net;
}

/**
 * Clean right-handed 3D perspective projection matching LogitSurface3DCanvas conventions:
 * x = right, y = forward/depth, z = vertical up.
 */
export function projectSpacePoint3D(
  x: number,
  y: number,
  z: number,
  camera: Camera3D,
  width: number,
  height: number
): ProjectedPoint3D {
  const cosYaw = Math.cos(camera.yaw);
  const sinYaw = Math.sin(camera.yaw);
  const cosPitch = Math.cos(camera.pitch);
  const sinPitch = Math.sin(camera.pitch);

  const rx = x * cosYaw - y * sinYaw;
  const ry = x * sinYaw + y * cosYaw;

  const py = ry * sinPitch - z * cosPitch;
  const pz = ry * cosPitch + z * sinPitch;

  const camDist = 4.6;
  const perspective = camDist / Math.max(1.2, camDist - pz);
  const baseScale = Math.min(width, height) * 0.34 * camera.zoom;
  const scale = baseScale * perspective;

  return {
    sx: width * 0.5 + rx * scale,
    sy: height * 0.54 + py * scale,
    depth: pz,
    scale,
  };
}

// ============================================================================
// Live Training Animated Cartesian Grid Warping Engine
// ============================================================================

export interface WarpedGridVertex {
  /** Original orthogonal input coordinate x1 */
  x: number;
  /** Original orthogonal input coordinate x2 */
  y: number;
  /** Live warped 2D manifold coordinate (sign-locked output-aligned projection) */
  wx: number;
  /** Live warped 2D manifold coordinate (orthogonal secondary axis) */
  wy: number;
  /** Live network output pre-activation logit z(x, y) */
  z: number;
  /** First 3 hidden activations for 3D hidden-space origami sheet */
  h1: number;
  h2: number;
  h3: number;
}

export interface WarpedDataPoint {
  x: number;
  y: number;
  wx: number;
  wy: number;
  z: number;
  h1: number;
  h2: number;
  h3: number;
  label: 0 | 1;
}

export interface WarpedCartesianGridSnapshot {
  epoch: number;
  accuracy: number;
  loss: number;
  /** Average dimensionless curvature of orthogonal lines (0 = strictly straight/linear) */
  bendIndex: number;
  /** Vertical grid lines: constant x1 = c, varying x2 */
  verticalLines: WarpedGridVertex[][];
  /** Horizontal grid lines: constant x2 = c, varying x1 */
  horizontalLines: WarpedGridVertex[][];
  /** Warped dataset points synchronized to the exact same projection */
  warpedPoints: WarpedDataPoint[];
  /** Signed output decision threshold along the warped wx axis (vertical line wx = splitX) */
  splitX: number;
}

export function createGridTrainingNetwork(
  activation: ActivationId,
  hiddenWidth = 6,
  seed = 2026
): NetworkModel {
  const width = Math.max(3, Math.min(8, Math.round(hiddenWidth)));
  return createNetwork([width], activation, seed);
}

/**
 * Computes a sign-locked, continuous 2D basis (u1, u2) in hidden-layer space R^H:
 * - u1 aligns with the output layer's weight vector w_out (the separating normal)
 * - u2 is the component of the input-y correlation direction orthogonal to u1
 * This prevents sudden eigenvector sign flips while training epochs animate.
 */
function buildContinuousHiddenBasis(
  network: NetworkModel,
  sampleHidden: Float64Array[],
  sampleCoords: Vec2[]
): {
  mean: Float64Array;
  u1: Float64Array;
  u2: Float64Array;
  wOutNorm: number;
  wOutDotMean: number;
  outBias: number;
} {
  const lastLayer = network.layers[network.layers.length - 1];
  const hiddenDim = lastLayer.inSize;
  const n = sampleHidden.length;

  const mean = new Float64Array(hiddenDim);
  for (let i = 0; i < n; i++) {
    const h = sampleHidden[i];
    for (let d = 0; d < hiddenDim; d++) {
      mean[d] += h[d];
    }
  }
  if (n > 0) {
    for (let d = 0; d < hiddenDim; d++) mean[d] /= n;
  }

  // Primary axis u1: normalized output weights w_out
  const u1 = new Float64Array(hiddenDim);
  let wNormSq = 0;
  for (let d = 0; d < hiddenDim; d++) {
    const w = lastLayer.weights[d];
    u1[d] = w;
    wNormSq += w * w;
  }
  const wOutNorm = Math.sqrt(wNormSq);
  if (wOutNorm > 1e-6) {
    for (let d = 0; d < hiddenDim; d++) u1[d] /= wOutNorm;
  } else {
    u1[0] = 1;
  }

  // Secondary axis u2: correlate hidden activations with input y (fallback input x),
  // then decorrelate against the active output-axis variance (sum_i p1_i * dh_i) so
  // p1 and p2 are statistically uncorrelated across the grid even when w_out has a
  // nullspace component (e.g. Linear networks in R^H never collapse into a 1D sliver).
  const corrY = new Float64Array(hiddenDim);
  const corrX = new Float64Array(hiddenDim);
  const covU1 = new Float64Array(hiddenDim);
  let sumP1Sq = 0;

  for (let i = 0; i < n; i++) {
    const h = sampleHidden[i];
    const cx = sampleCoords[i].x;
    const cy = sampleCoords[i].y;
    let p1 = 0;
    for (let d = 0; d < hiddenDim; d++) {
      p1 += (h[d] - mean[d]) * u1[d];
    }
    sumP1Sq += p1 * p1;
    for (let d = 0; d < hiddenDim; d++) {
      const dh = h[d] - mean[d];
      corrY[d] += dh * cy;
      corrX[d] += dh * cx;
      covU1[d] += dh * p1;
    }
  }

  const decorrelate = (vec: Float64Array): { dir: Float64Array; activeSpread: number } => {
    const dir = new Float64Array(hiddenDim);
    if (sumP1Sq > 1e-8) {
      let vDotCov = 0;
      for (let d = 0; d < hiddenDim; d++) vDotCov += vec[d] * covU1[d];
      const alpha = vDotCov / sumP1Sq;
      for (let d = 0; d < hiddenDim; d++) {
        dir[d] = vec[d] - alpha * u1[d];
      }
    } else {
      let dot = 0;
      for (let d = 0; d < hiddenDim; d++) dot += vec[d] * u1[d];
      for (let d = 0; d < hiddenDim; d++) {
        dir[d] = vec[d] - dot * u1[d];
      }
    }

    let nSq = 0;
    for (let d = 0; d < hiddenDim; d++) nSq += dir[d] * dir[d];
    const norm = Math.sqrt(nSq);
    if (norm > 1e-6) {
      for (let d = 0; d < hiddenDim; d++) dir[d] /= norm;
    } else {
      return { dir, activeSpread: 0 };
    }

    // Measure actual spread of dh·dir across samples so we never pick a nullspace vector
    let spreadSq = 0;
    for (let i = 0; i < n; i++) {
      const h = sampleHidden[i];
      let p2 = 0;
      for (let d = 0; d < hiddenDim; d++) p2 += (h[d] - mean[d]) * dir[d];
      spreadSq += p2 * p2;
    }
    return { dir, activeSpread: Math.sqrt(spreadSq / Math.max(1, n)) };
  };

  let sec = decorrelate(corrY);
  const secX = decorrelate(corrX);
  if (secX.activeSpread > sec.activeSpread * 1.4 && sec.activeSpread < 0.08) {
    sec = secX;
  } else if (sec.activeSpread < 1e-4) {
    sec = secX;
  }
  if (sec.activeSpread < 1e-5) {
    // Deterministic fallback basis vector
    for (let k = 0; k < hiddenDim; k++) {
      const fallback = new Float64Array(hiddenDim);
      fallback[k] = 1;
      const cand = decorrelate(fallback);
      if (cand.activeSpread > sec.activeSpread) {
        sec = cand;
      }
    }
  }

  let wOutDotMean = 0;
  for (let d = 0; d < hiddenDim; d++) {
    wOutDotMean += lastLayer.weights[d] * mean[d];
  }

  return {
    mean,
    u1,
    u2: sec.dir,
    wOutNorm,
    wOutDotMean,
    outBias: lastLayer.biases[0],
  };
}

/**
 * Measures average bend/curvature of originally straight orthogonal grid lines.
 * Returns 0 when every line remains strictly straight (e.g. linear activation).
 */
export function computeGridBendIndex(
  verticalLines: WarpedGridVertex[][],
  horizontalLines: WarpedGridVertex[][]
): number {
  const allLines = [...verticalLines, ...horizontalLines];
  let totalRatio = 0;
  let counted = 0;

  for (let l = 0; l < allLines.length; l++) {
    const pts = allLines[l];
    if (pts.length < 3) continue;
    const first = pts[0];
    const last = pts[pts.length - 1];
    const dx = last.wx - first.wx;
    const dy = last.wy - first.wy;
    const chord = Math.hypot(dx, dy);

    // Also include path-length excess for folded-back lines where endpoints meet!
    let pathLen = 0;
    for (let i = 1; i < pts.length; i++) {
      pathLen += Math.hypot(pts[i].wx - pts[i - 1].wx, pts[i].wy - pts[i - 1].wy);
    }
    if (pathLen < 1e-4) continue;

    if (chord < 1e-4) {
      // Hairpin fold back onto itself
      totalRatio += 0.5;
      counted++;
      continue;
    }

    let maxPerp = 0;
    for (let i = 1; i < pts.length - 1; i++) {
      const px = pts[i].wx - first.wx;
      const py = pts[i].wy - first.wy;
      const perp = Math.abs(px * dy - py * dx) / chord;
      if (perp > maxPerp) maxPerp = perp;
    }
    // Normalize by pathLen so both gentle curves and tight hairpins score smoothly
    totalRatio += maxPerp / Math.max(chord, pathLen * 0.5);
    counted++;
  }

  return counted > 0 ? totalRatio / counted : 0;
}

/**
 * Evaluates a live orthogonal Cartesian grid through a training network, returning
 * both 2D warped coordinates (wx, wy), 3D logit heights (z), and 3D hidden coords (h1..h3).
 */
export function evaluateWarpedCartesianGrid(
  network: NetworkModel,
  points: DataPoint[],
  lineCount = 9,
  samplesPerLine = 25,
  bound = 1.0
): WarpedCartesianGridSnapshot {
  const lines = Math.max(3, lineCount);
  const samples = Math.max(5, samplesPerLine);
  const hiddenLayerIdx = Math.max(0, network.layers.length - 1);

  interface RawEval {
    x: number;
    y: number;
    z: number;
    h: Float64Array;
  }

  const evalSingle = (x: number, y: number): RawEval => {
    const cache = forwardSample(network, x, y);
    const hiddenActs = cache.activations[hiddenLayerIdx];
    const z = cache.preActivations[network.layers.length - 1][0];
    return { x, y, z, h: hiddenActs };
  };

  const rawVertical: RawEval[][] = [];
  const rawHorizontal: RawEval[][] = [];
  const allHidden: Float64Array[] = [];
  const allCoords: Vec2[] = [];

  for (let i = 0; i < lines; i++) {
    const fixed = -bound + (i / (lines - 1)) * (2 * bound);
    const vCol: RawEval[] = [];
    const hRow: RawEval[] = [];
    for (let s = 0; s < samples; s++) {
      const sweep = -bound + (s / (samples - 1)) * (2 * bound);
      const evV = evalSingle(fixed, sweep);
      vCol.push(evV);
      allHidden.push(evV.h);
      allCoords.push({ x: fixed, y: sweep });

      const evH = evalSingle(sweep, fixed);
      hRow.push(evH);
    }
    rawVertical.push(vCol);
    rawHorizontal.push(hRow);
  }

  const rawPoints = points.map((p) => ({
    ...evalSingle(p.x, p.y),
    label: p.label,
  }));

  const basis = buildContinuousHiddenBasis(network, allHidden, allCoords);

  const projectHidden = (h: Float64Array): { p1: number; p2: number } => {
    let p1 = 0;
    let p2 = 0;
    for (let d = 0; d < basis.mean.length; d++) {
      const dh = h[d] - basis.mean[d];
      p1 += dh * basis.u1[d];
      p2 += dh * basis.u2[d];
    }
    return { p1, p2 };
  };

  // Normalize each projected axis independently so both linear affine parallelograms
  // and nonlinear curved manifolds fill the 2D square cleanly while keeping the exact
  // z = 0 linear cut aligned at wx = splitX.
  let maxAbsX = 0;
  let maxAbsY = 0;
  for (let i = 0; i < rawVertical.length; i++) {
    for (let s = 0; s < rawVertical[i].length; s++) {
      const pr = projectHidden(rawVertical[i][s].h);
      const ax = Math.abs(pr.p1);
      const ay = Math.abs(pr.p2);
      if (ax > maxAbsX) maxAbsX = ax;
      if (ay > maxAbsY) maxAbsY = ay;
    }
  }
  const scaleX = maxAbsX > 1e-4 ? 0.84 / maxAbsX : 1.0;
  const scaleY = maxAbsY > 1e-4 ? 0.88 / maxAbsY : 1.0;

  const toVertex = (ev: RawEval): WarpedGridVertex => {
    const pr = projectHidden(ev.h);
    return {
      x: ev.x,
      y: ev.y,
      wx: pr.p1 * scaleX,
      wy: pr.p2 * scaleY,
      z: ev.z,
      h1: ev.h[0] ?? 0,
      h2: ev.h[1] ?? 0,
      h3: ev.h[2] ?? 0,
    };
  };

  const verticalLines = rawVertical.map((col) => col.map(toVertex));
  const horizontalLines = rawHorizontal.map((row) => row.map(toVertex));

  let correct = 0;
  let lossSum = 0;
  const warpedPoints: WarpedDataPoint[] = rawPoints.map((rp) => {
    const pr = projectHidden(rp.h);
    const prob = sigmoidScalar(rp.z);
    const pred: 0 | 1 = prob >= 0.5 ? 1 : 0;
    if (pred === rp.label) correct++;
    const eps = 1e-7;
    const pClamped = Math.max(eps, Math.min(1 - eps, prob));
    lossSum += -(rp.label * Math.log(pClamped) + (1 - rp.label) * Math.log(1 - pClamped));
    return {
      x: rp.x,
      y: rp.y,
      wx: pr.p1 * scaleX,
      wy: pr.p2 * scaleY,
      z: rp.z,
      h1: rp.h[0] ?? 0,
      h2: rp.h[1] ?? 0,
      h3: rp.h[2] ?? 0,
      label: rp.label,
    };
  });

  // Where z_out = 0 falls along the normalized wx axis:
  // w_out·(h - mean) + w_out·mean + b_out = 0 => p1 = -(w_out·mean + b_out) / ||w_out||
  const splitRaw =
    basis.wOutNorm > 1e-6 ? -(basis.wOutDotMean + basis.outBias) / basis.wOutNorm : 0;
  const splitX = splitRaw * scaleX;

  const bendIndex = computeGridBendIndex(verticalLines, horizontalLines);

  return {
    epoch: network.epoch,
    accuracy: points.length > 0 ? correct / points.length : 0,
    loss: points.length > 0 ? lossSum / points.length : 0,
    bendIndex,
    verticalLines,
    horizontalLines,
    warpedPoints,
    splitX,
  };
}

/**
 * Smoothly interpolates two WarpedCartesianGridSnapshots at factor t in [0, 1]
 * for fluid 60fps canvas animation between training epoch batches.
 */
export function interpolateWarpedGrid(
  from: WarpedCartesianGridSnapshot,
  to: WarpedCartesianGridSnapshot,
  t: number
): WarpedCartesianGridSnapshot {
  const a = Math.max(0, Math.min(1, t));
  if (a <= 0.001) return from;
  if (a >= 0.999) return to;

  const lerp = (u: number, v: number) => u + (v - u) * a;
  const lerpLine = (
    lA: WarpedGridVertex[],
    lB: WarpedGridVertex[]
  ): WarpedGridVertex[] =>
    lB.map((vb, idx) => {
      const va = lA[idx] ?? vb;
      return {
        x: vb.x,
        y: vb.y,
        wx: lerp(va.wx, vb.wx),
        wy: lerp(va.wy, vb.wy),
        z: lerp(va.z, vb.z),
        h1: lerp(va.h1, vb.h1),
        h2: lerp(va.h2, vb.h2),
        h3: lerp(va.h3, vb.h3),
      };
    });

  return {
    epoch: Math.round(lerp(from.epoch, to.epoch)),
    accuracy: lerp(from.accuracy, to.accuracy),
    loss: lerp(from.loss, to.loss),
    bendIndex: lerp(from.bendIndex, to.bendIndex),
    verticalLines: to.verticalLines.map((col, i) =>
      lerpLine(from.verticalLines[i] ?? col, col)
    ),
    horizontalLines: to.horizontalLines.map((row, i) =>
      lerpLine(from.horizontalLines[i] ?? row, row)
    ),
    warpedPoints: to.warpedPoints.map((pb, i) => {
      const pa = from.warpedPoints[i] ?? pb;
      return {
        x: pb.x,
        y: pb.y,
        wx: lerp(pa.wx, pb.wx),
        wy: lerp(pa.wy, pb.wy),
        z: lerp(pa.z, pb.z),
        h1: lerp(pa.h1, pb.h1),
        h2: lerp(pa.h2, pb.h2),
        h3: lerp(pa.h3, pb.h3),
        label: pb.label,
      };
    }),
    splitX: lerp(from.splitX, to.splitX),
  };
}

