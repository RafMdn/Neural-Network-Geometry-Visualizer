import type { GradientEpochRecord } from './network';

export interface GradientSeriesMeta {
  layerIndex: number;
  key: string;
  label: string;
  shortLabel: string;
  color: string;
  strokeDasharray?: string;
}

export type GradientFlowStatus =
  | 'idle'
  | 'healthy'
  | 'attenuated'
  | 'vanishing';

export interface GradientFlowDiagnosis {
  status: GradientFlowStatus;
  label: string;
  detail: string;
  firstLayerNorm: number | null;
  outputLayerNorm: number | null;
  /** Ratio ||grad L1|| / ||grad Output||; values << 1 indicate vanishing gradients */
  decayRatio: number | null;
}

export type GradientChartRow = {
  epoch: number;
} & Record<string, number>;

export const LOG_FLOOR = 1e-5;
export const VANISHING_NORM_THRESHOLD = 1e-2;

const HIDDEN_COLORS = ['#0284c7', '#d97706', '#0d9488'];
const OUTPUT_COLOR = '#334155';

/**
 * Build display metadata (key, label, color) for each trainable layer in the network.
 */
export function buildGradientSeriesMeta(numLayers: number): GradientSeriesMeta[] {
  const series: GradientSeriesMeta[] = [];
  const hiddenCount = Math.max(0, numLayers - 1);

  for (let l = 0; l < numLayers; l++) {
    const isOutput = l === numLayers - 1;
    series.push({
      layerIndex: l,
      key: `l${l}`,
      label: isOutput ? 'Output Layer' : `Hidden Layer ${l + 1}`,
      shortLabel: isOutput ? 'Output' : `H${l + 1}`,
      color: isOutput
        ? OUTPUT_COLOR
        : HIDDEN_COLORS[l % HIDDEN_COLORS.length],
      strokeDasharray: isOutput && hiddenCount > 0 ? '4 2' : undefined,
    });
  }

  return series;
}

/**
 * Format raw per-epoch gradient history into Recharts-ready rows.
 * - Downsamples smoothly if history exceeds `maxPoints` while always preserving the latest epoch.
 * - Clamps tiny values to `LOG_FLOOR` when `logScale` is enabled so logarithmic axes never break.
 */
export function formatGradientChartData(
  history: GradientEpochRecord[],
  numLayers: number,
  logScale: boolean,
  maxPoints = 150
): GradientChartRow[] {
  if (history.length === 0 || numLayers <= 0) return [];

  let sampled = history;
  if (history.length > maxPoints) {
    sampled = [];
    const step = (history.length - 1) / (maxPoints - 1);
    for (let i = 0; i < maxPoints - 1; i++) {
      sampled.push(history[Math.round(i * step)]);
    }
    sampled.push(history[history.length - 1]);
  }

  return sampled.map((rec) => {
    const row: GradientChartRow = { epoch: rec.epoch };
    for (let l = 0; l < numLayers; l++) {
      const raw = rec.layerNorms[l] ?? 0;
      const safeVal = Number.isFinite(raw) ? Math.max(0, raw) : 0;
      row[`l${l}`] = logScale ? Math.max(LOG_FLOOR, safeVal) : safeVal;
    }
    return row;
  });
}

/**
 * Format a gradient norm value cleanly for axis ticks and tooltips.
 */
export function formatGradientNorm(value: number): string {
  if (!Number.isFinite(value) || value === 0) return '0.000';
  if (value < 0.001) return value.toExponential(1);
  if (value < 0.1) return value.toFixed(4);
  if (value < 10) return value.toFixed(3);
  return value.toFixed(2);
}

/**
 * Diagnose vanishing or attenuated gradient flow by comparing the earliest hidden
 * layer's gradient L2 norm against the output layer over the most recent epochs.
 */
export function diagnoseGradientFlow(
  history: GradientEpochRecord[],
  numLayers: number
): GradientFlowDiagnosis {
  if (history.length === 0 || numLayers <= 0) {
    return {
      status: 'idle',
      label: 'Awaiting training',
      detail: 'Press Play or Step +15 to measure per-layer gradient norms.',
      firstLayerNorm: null,
      outputLayerNorm: null,
      decayRatio: null,
    };
  }

  // Average over the last up to 5 epochs for a steady, flicker-free diagnostic
  const windowSize = Math.min(5, history.length);
  let firstSum = 0;
  let outSum = 0;
  for (let i = history.length - windowSize; i < history.length; i++) {
    const norms = history[i].layerNorms;
    firstSum += norms[0] ?? 0;
    outSum += norms[numLayers - 1] ?? 0;
  }

  const firstLayerNorm = firstSum / windowSize;
  const outputLayerNorm = outSum / windowSize;

  if (numLayers === 1) {
    return {
      status: 'healthy',
      label: 'Single layer',
      detail: 'No hidden layers between input and output; gradients flow directly.',
      firstLayerNorm,
      outputLayerNorm,
      decayRatio: 1,
    };
  }

  const decayRatio =
    outputLayerNorm > 1e-10 ? firstLayerNorm / outputLayerNorm : 1;

  if (
    firstLayerNorm < 0.0025 ||
    (outputLayerNorm > 0.01 && decayRatio < 0.08)
  ) {
    return {
      status: 'vanishing',
      label: 'Vanishing gradients',
      detail:
        'Hidden Layer 1 receives <8% of the output gradient — early weights barely move.',
      firstLayerNorm,
      outputLayerNorm,
      decayRatio,
    };
  }

  if (
    firstLayerNorm < VANISHING_NORM_THRESHOLD ||
    (outputLayerNorm > 0.01 && decayRatio < 0.25)
  ) {
    return {
      status: 'attenuated',
      label: 'Attenuated flow',
      detail:
        'Gradients weaken substantially by Hidden Layer 1; compare Sigmoid vs Tanh or ReLU.',
      firstLayerNorm,
      outputLayerNorm,
      decayRatio,
    };
  }

  return {
    status: 'healthy',
    label: 'Healthy flow',
    detail: 'Strong gradient signal reaches Hidden Layer 1 across backpropagation.',
    firstLayerNorm,
    outputLayerNorm,
    decayRatio,
  };
}
