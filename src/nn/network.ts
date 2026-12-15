import { createPrng, type DataPoint } from './datasets';

export type ActivationId = 'tanh' | 'relu' | 'sigmoid' | 'linear';

export interface ActivationSpec {
  id: ActivationId;
  label: string;
  shortNote: string;
  hasBend: boolean;
}

export const ACTIVATION_SPECS: ActivationSpec[] = [
  {
    id: 'tanh',
    label: 'Tanh (Smooth Bend)',
    shortNote: 'Smooth S-curve between -1 and +1; clean soft half-planes.',
    hasBend: true,
  },
  {
    id: 'relu',
    label: 'ReLU (Sharp Hinge)',
    shortNote: 'Zero below threshold, linear above; folds space into crisp polygons.',
    hasBend: true,
  },
  {
    id: 'sigmoid',
    label: 'Sigmoid (Soft Step)',
    shortNote: 'Smooth 0-to-1 gate; classical soft half-plane.',
    hasBend: true,
  },
  {
    id: 'linear',
    label: 'Linear (No Bend)',
    shortNote: 'No nonlinearity: stacked layers collapse into one flat straight line.',
    hasBend: false,
  },
];

export interface LayerState {
  inSize: number;
  outSize: number;
  // Row-major weights: weights[out * inSize + in]
  weights: Float64Array;
  biases: Float64Array;
  // Adam optimizer moment estimates
  mW: Float64Array;
  vW: Float64Array;
  mB: Float64Array;
  vB: Float64Array;
}

export interface GradientEpochRecord {
  epoch: number;
  /** L2 norm of the loss gradient (weights + biases) for each layer l = 0..L-1 */
  layerNorms: number[];
}

export interface NetworkModel {
  hiddenLayers: number[];
  activation: ActivationId;
  layers: LayerState[];
  epoch: number;
  adamStep: number;
  lossHistory: number[];
  gradientNormHistory: GradientEpochRecord[];
  seed: number;
}

export interface ForwardCache {
  preActivations: Float64Array[];
  activations: Float64Array[]; // index 0 = input [x, y], index L = output [logit]
  outputProb: number;
}

export interface TrainingMetrics {
  epoch: number;
  loss: number;
  accuracy: number;
}

export interface LineSegment {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export function activate(z: number, id: ActivationId): number {
  switch (id) {
    case 'tanh':
      return Math.tanh(z);
    case 'relu':
      return z > 0 ? z : 0.02 * z; // tiny leaky slope prevents dead neurons while keeping crisp hinge
    case 'sigmoid': {
      const clamped = Math.max(-30, Math.min(30, z));
      return 1 / (1 + Math.exp(-clamped));
    }
    case 'linear':
      return z;
  }
}

export function activateDerivativeFromZ(z: number, a: number, id: ActivationId): number {
  switch (id) {
    case 'tanh':
      return 1 - a * a;
    case 'relu':
      return z > 0 ? 1 : 0.02;
    case 'sigmoid':
      return a * (1 - a);
    case 'linear':
      return 1;
  }
}

export function sigmoidScalar(z: number): number {
  const clamped = Math.max(-30, Math.min(30, z));
  return 1 / (1 + Math.exp(-clamped));
}

export function createNetwork(
  hiddenLayers: number[],
  activation: ActivationId,
  seed = 1337
): NetworkModel {
  const sizes = [2, ...hiddenLayers, 1];
  const rand = createPrng(seed);
  const layers: LayerState[] = [];

  for (let l = 0; l < sizes.length - 1; l++) {
    const inSize = sizes[l];
    const outSize = sizes[l + 1];
    const weights = new Float64Array(outSize * inSize);
    const biases = new Float64Array(outSize);

    // Scale initialization for clean initial half-plane diversity in [-1, 1]
    const isFirstHidden = l === 0 && sizes.length > 2;
    const std =
      activation === 'relu'
        ? Math.sqrt(2 / inSize)
        : isFirstHidden
          ? 1.6 / Math.sqrt(inSize)
          : Math.sqrt(2 / (inSize + outSize));

    for (let o = 0; o < outSize; o++) {
      for (let i = 0; i < inSize; i++) {
        // Box-Muller normal sample
        const u1 = Math.max(1e-7, rand());
        const u2 = rand();
        const g = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
        weights[o * inSize + i] = g * std;
      }
      if (isFirstHidden) {
        // Spread initial half-plane offsets across [-0.5, 0.5] so Layer 1 splits different regions
        biases[o] = (rand() - 0.5) * 0.9;
      } else if (activation === 'relu' && l < sizes.length - 2) {
        biases[o] = 0.05;
      } else {
        biases[o] = (rand() - 0.5) * 0.2;
      }
    }

    layers.push({
      inSize,
      outSize,
      weights,
      biases,
      mW: new Float64Array(outSize * inSize),
      vW: new Float64Array(outSize * inSize),
      mB: new Float64Array(outSize),
      vB: new Float64Array(outSize),
    });
  }

  return {
    hiddenLayers: [...hiddenLayers],
    activation,
    layers,
    epoch: 0,
    adamStep: 0,
    lossHistory: [],
    gradientNormHistory: [],
    seed,
  };
}

export function cloneNetwork(net: NetworkModel): NetworkModel {
  return {
    hiddenLayers: [...net.hiddenLayers],
    activation: net.activation,
    epoch: net.epoch,
    adamStep: net.adamStep,
    lossHistory: [...net.lossHistory],
    gradientNormHistory: net.gradientNormHistory.map((r) => ({
      epoch: r.epoch,
      layerNorms: [...r.layerNorms],
    })),
    seed: net.seed,
    layers: net.layers.map((l) => ({
      inSize: l.inSize,
      outSize: l.outSize,
      weights: new Float64Array(l.weights),
      biases: new Float64Array(l.biases),
      mW: new Float64Array(l.mW),
      vW: new Float64Array(l.vW),
      mB: new Float64Array(l.mB),
      vB: new Float64Array(l.vB),
    })),
  };
}

export function forwardSample(net: NetworkModel, x: number, y: number): ForwardCache {
  const numLayers = net.layers.length;
  const preActivations: Float64Array[] = new Array(numLayers);
  const activations: Float64Array[] = new Array(numLayers + 1);
  activations[0] = new Float64Array([x, y]);

  for (let l = 0; l < numLayers; l++) {
    const layer = net.layers[l];
    const prev = activations[l];
    const zArr = new Float64Array(layer.outSize);
    const aArr = new Float64Array(layer.outSize);
    const isOutput = l === numLayers - 1;

    for (let o = 0; o < layer.outSize; o++) {
      let sum = layer.biases[o];
      const rowOffset = o * layer.inSize;
      for (let i = 0; i < layer.inSize; i++) {
        sum += layer.weights[rowOffset + i] * prev[i];
      }
      zArr[o] = sum;
      aArr[o] = isOutput ? sigmoidScalar(sum) : activate(sum, net.activation);
    }

    preActivations[l] = zArr;
    activations[l + 1] = aArr;
  }

  return {
    preActivations,
    activations,
    outputProb: activations[numLayers][0],
  };
}

export function evaluateMetrics(net: NetworkModel, data: DataPoint[]): TrainingMetrics {
  if (data.length === 0) {
    return { epoch: net.epoch, loss: 0, accuracy: 1 };
  }

  let totalLoss = 0;
  let correct = 0;

  for (let n = 0; n < data.length; n++) {
    const pt = data[n];
    const { outputProb } = forwardSample(net, pt.x, pt.y);
    const p = Math.max(1e-7, Math.min(1 - 1e-7, outputProb));
    totalLoss += -(pt.label * Math.log(p) + (1 - pt.label) * Math.log(1 - p));
    const pred = outputProb >= 0.5 ? 1 : 0;
    if (pred === pt.label) correct++;
  }

  return {
    epoch: net.epoch,
    loss: totalLoss / data.length,
    accuracy: correct / data.length,
  };
}

export function trainEpoch(
  net: NetworkModel,
  data: DataPoint[],
  learningRate = 0.03,
  l2Reg = 0.0005
): TrainingMetrics {
  if (data.length === 0) {
    return { epoch: net.epoch, loss: 0, accuracy: 1 };
  }

  const numLayers = net.layers.length;
  const gradW = net.layers.map((l) => new Float64Array(l.weights.length));
  const gradB = net.layers.map((l) => new Float64Array(l.biases.length));
  const deltas = net.layers.map((l) => new Float64Array(l.outSize));

  let totalLoss = 0;
  let correct = 0;

  for (let n = 0; n < data.length; n++) {
    const pt = data[n];
    const cache = forwardSample(net, pt.x, pt.y);
    const p = Math.max(1e-7, Math.min(1 - 1e-7, cache.outputProb));
    totalLoss += -(pt.label * Math.log(p) + (1 - pt.label) * Math.log(1 - p));
    if ((cache.outputProb >= 0.5 ? 1 : 0) === pt.label) correct++;

    // Binary cross-entropy + sigmoid output derivative: dL/dz_out = p - y
    deltas[numLayers - 1][0] = cache.outputProb - pt.label;

    // Backpropagate deltas
    for (let l = numLayers - 2; l >= 0; l--) {
      const currLayer = net.layers[l];
      const nextLayer = net.layers[l + 1];
      const currDelta = deltas[l];
      const nextDelta = deltas[l + 1];
      const zCurr = cache.preActivations[l];
      const aCurr = cache.activations[l + 1];

      for (let i = 0; i < currLayer.outSize; i++) {
        let err = 0;
        for (let o = 0; o < nextLayer.outSize; o++) {
          err += nextLayer.weights[o * nextLayer.inSize + i] * nextDelta[o];
        }
        currDelta[i] = err * activateDerivativeFromZ(zCurr[i], aCurr[i], net.activation);
      }
    }

    // Accumulate gradients
    for (let l = 0; l < numLayers; l++) {
      const layer = net.layers[l];
      const prevA = cache.activations[l];
      const delta = deltas[l];
      const gW = gradW[l];
      const gB = gradB[l];

      for (let o = 0; o < layer.outSize; o++) {
        const d = delta[o];
        gB[o] += d;
        const rowOffset = o * layer.inSize;
        for (let i = 0; i < layer.inSize; i++) {
          gW[rowOffset + i] += d * prevA[i];
        }
      }
    }
  }

  // Adam update
  net.adamStep += 1;
  const beta1 = 0.9;
  const beta2 = 0.999;
  const eps = 1e-8;
  const bc1 = 1 - Math.pow(beta1, net.adamStep);
  const bc2 = 1 - Math.pow(beta2, net.adamStep);
  const invN = 1 / data.length;

  const layerNorms: number[] = new Array(numLayers);

  for (let l = 0; l < numLayers; l++) {
    const layer = net.layers[l];
    const gW = gradW[l];
    const gB = gradB[l];
    let gradSqSum = 0;

    for (let idx = 0; idx < layer.weights.length; idx++) {
      const dataGrad = gW[idx] * invN;
      gradSqSum += dataGrad * dataGrad;
      const g = dataGrad + l2Reg * layer.weights[idx];
      layer.mW[idx] = beta1 * layer.mW[idx] + (1 - beta1) * g;
      layer.vW[idx] = beta2 * layer.vW[idx] + (1 - beta2) * g * g;
      const mHat = layer.mW[idx] / bc1;
      const vHat = layer.vW[idx] / bc2;
      layer.weights[idx] -= (learningRate * mHat) / (Math.sqrt(vHat) + eps);
    }

    for (let o = 0; o < layer.outSize; o++) {
      const g = gB[o] * invN;
      gradSqSum += g * g;
      layer.mB[o] = beta1 * layer.mB[o] + (1 - beta1) * g;
      layer.vB[o] = beta2 * layer.vB[o] + (1 - beta2) * g * g;
      const mHat = layer.mB[o] / bc1;
      const vHat = layer.vB[o] / bc2;
      layer.biases[o] -= (learningRate * mHat) / (Math.sqrt(vHat) + eps);
    }

    layerNorms[l] = Math.sqrt(gradSqSum);
  }

  net.epoch += 1;
  const loss = totalLoss / data.length;
  net.lossHistory.push(loss);
  if (net.lossHistory.length > 300) {
    net.lossHistory.shift();
  }

  net.gradientNormHistory.push({
    epoch: net.epoch,
    layerNorms,
  });
  if (net.gradientNormHistory.length > 300) {
    net.gradientNormHistory.shift();
  }

  return {
    epoch: net.epoch,
    loss,
    accuracy: correct / data.length,
  };
}

/**
 * Normalizes a neuron's activation to [0, 1] for consistent 2D color mapping.
 * For output layer, already in [0, 1].
 * For tanh: maps [-1, 1] -> [0, 1].
 * For sigmoid: already [0, 1].
 * For relu / linear: uses smooth sigmoid/tanh squash around 0 so negative/zero vs positive is visually clear.
 */
export function normalizeNeuronValueForDisplay(
  value: number,
  activation: ActivationId,
  isOutputLayer: boolean
): number {
  if (isOutputLayer || activation === 'sigmoid') {
    return Math.max(0, Math.min(1, value));
  }
  if (activation === 'tanh') {
    return Math.max(0, Math.min(1, 0.5 * (value + 1)));
  }
  if (activation === 'relu') {
    // 0 -> 0.25 (inactive region), positive grows smoothly toward 1
    if (value <= 0) {
      return Math.max(0.05, 0.25 + value * 0.5);
    }
    return 0.25 + 0.75 * Math.tanh(value * 0.9);
  }
  // linear
  return 0.5 + 0.5 * Math.tanh(value * 0.85);
}

/**
 * Evaluates either the final output probability (target = null) or any specific neuron's
 * normalized field across a square grid in [-bound, bound] x [-bound, bound].
 */
export function evaluateFieldGrid(
  net: NetworkModel,
  resolution: number,
  bound = 1.05,
  target: { layerIndex: number; neuronIndex: number } | null = null
): Float32Array {
  const grid = new Float32Array(resolution * resolution);
  const numLayers = net.layers.length;
  const targetLayer = target ? target.layerIndex : numLayers - 1;
  const targetNeuron = target ? target.neuronIndex : 0;
  const isOutput = targetLayer === numLayers - 1;

  for (let row = 0; row < resolution; row++) {
    // row 0 = top (+bound), row res-1 = bottom (-bound)
    const y = bound - (row / (resolution - 1)) * (2 * bound);
    for (let col = 0; col < resolution; col++) {
      const x = -bound + (col / (resolution - 1)) * (2 * bound);
      const cache = forwardSample(net, x, y);
      const raw = cache.activations[targetLayer + 1][targetNeuron];
      grid[row * resolution + col] = normalizeNeuronValueForDisplay(
        raw,
        net.activation,
        isOutput
      );
    }
  }
  return grid;
}

/**
 * Evaluates mini 2D fields for every neuron in the network (hidden + output) in a single grid sweep.
 */
export function evaluateAllNeuronFields(
  net: NetworkModel,
  resolution = 24,
  bound = 1.05
): Float32Array[][] {
  const numLayers = net.layers.length;
  const fields: Float32Array[][] = net.layers.map((layer) =>
    Array.from({ length: layer.outSize }, () => new Float32Array(resolution * resolution))
  );

  for (let row = 0; row < resolution; row++) {
    const y = bound - (row / (resolution - 1)) * (2 * bound);
    for (let col = 0; col < resolution; col++) {
      const x = -bound + (col / (resolution - 1)) * (2 * bound);
      const cache = forwardSample(net, x, y);
      const idx = row * resolution + col;

      for (let l = 0; l < numLayers; l++) {
        const isOutput = l === numLayers - 1;
        const actArr = cache.activations[l + 1];
        for (let o = 0; o < actArr.length; o++) {
          fields[l][o][idx] = normalizeNeuronValueForDisplay(
            actArr[o],
            net.activation,
            isOutput
          );
        }
      }
    }
  }

  return fields;
}

/**
 * Computes the clipped line segment for w1*x + w2*y + b = 0 inside [-bound, bound]^2.
 * Each neuron in Hidden Layer 1 defines one exact half-plane split line.
 */
export function computeHalfPlaneLine(
  w1: number,
  w2: number,
  b: number,
  bound = 1.05
): LineSegment | null {
  const eps = 1e-6;
  if (Math.abs(w1) < eps && Math.abs(w2) < eps) {
    return null;
  }

  const intersections: Array<{ x: number; y: number }> = [];

  if (Math.abs(w2) >= eps) {
    // x = -bound and x = +bound
    const yLeft = -(w1 * -bound + b) / w2;
    if (yLeft >= -bound - 1e-4 && yLeft <= bound + 1e-4) {
      intersections.push({ x: -bound, y: Math.max(-bound, Math.min(bound, yLeft)) });
    }
    const yRight = -(w1 * bound + b) / w2;
    if (yRight >= -bound - 1e-4 && yRight <= bound + 1e-4) {
      intersections.push({ x: bound, y: Math.max(-bound, Math.min(bound, yRight)) });
    }
  }

  if (Math.abs(w1) >= eps) {
    // y = -bound and y = +bound
    const xBottom = -(w2 * -bound + b) / w1;
    if (xBottom > -bound + 1e-4 && xBottom < bound - 1e-4) {
      intersections.push({ x: xBottom, y: -bound });
    }
    const xTop = -(w2 * bound + b) / w1;
    if (xTop > -bound + 1e-4 && xTop < bound - 1e-4) {
      intersections.push({ x: xTop, y: bound });
    }
  }

  if (intersections.length < 2) {
    return null;
  }

  return {
    x1: intersections[0].x,
    y1: intersections[0].y,
    x2: intersections[1].x,
    y2: intersections[1].y,
  };
}
