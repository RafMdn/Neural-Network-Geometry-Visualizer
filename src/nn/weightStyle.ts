export type EdgeFocusState = 'normal' | 'focused' | 'dimmed';

export interface EdgeVisualStyle {
  stroke: string;
  strokeWidth: number;
  opacity: number;
  polarity: 'positive' | 'negative' | 'neutral';
  normalizedMagnitude: number; // 0..1
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function lerpRgb(
  c1: [number, number, number],
  c2: [number, number, number],
  t: number
): [number, number, number] {
  const u = Math.max(0, Math.min(1, t));
  return [
    Math.round(lerp(c1[0], c2[0], u)),
    Math.round(lerp(c1[1], c2[1], u)),
    Math.round(lerp(c1[2], c2[2], u)),
  ];
}

// Neutral pale slate for near-zero weights
const ZERO_RGB: [number, number, number] = [148, 163, 184];
// Positive polarity: vibrant azure -> deep cobalt
const POS_MID_RGB: [number, number, number] = [2, 132, 199];
const POS_MAX_RGB: [number, number, number] = [3, 105, 161];
// Negative polarity: warm amber -> deep burnt sienna
const NEG_MID_RGB: [number, number, number] = [217, 119, 6];
const NEG_MAX_RGB: [number, number, number] = [180, 83, 9];

/**
 * Computes the maximum absolute weight across all layers (floored for numerical stability).
 */
export function computeMaxAbsWeight(
  layers: Array<{ weights: Float64Array }>
): number {
  let maxAbs = 0;
  for (let l = 0; l < layers.length; l++) {
    const w = layers[l].weights;
    for (let i = 0; i < w.length; i++) {
      const a = Math.abs(w[i]);
      if (a > maxAbs) maxAbs = a;
    }
  }
  return maxAbs;
}

/**
 * Computes SVG edge color, thickness, and opacity based on weight magnitude and polarity,
 * or neutral uniform structural styling when colorByWeight is disabled.
 */
export function computeEdgeStyle(
  weight: number,
  maxAbsWeight: number,
  colorByWeight: boolean,
  focusState: EdgeFocusState = 'normal'
): EdgeVisualStyle {
  const denom = Math.max(0.5, maxAbsWeight);
  const rawMag = Math.min(1, Math.abs(weight) / denom);

  if (!colorByWeight) {
    const opacity =
      focusState === 'focused' ? 0.78 : focusState === 'dimmed' ? 0.1 : 0.34;
    const strokeWidth = focusState === 'focused' ? 1.8 : 1.1;
    return {
      stroke: `rgba(100, 116, 139, ${opacity.toFixed(3)})`,
      strokeWidth,
      opacity,
      polarity: 'neutral',
      normalizedMagnitude: rawMag,
    };
  }

  // Perceptual curve so moderate weights remain distinguishable from near-zero weights
  const mag = Math.pow(rawMag, 0.72);
  const isPositive = weight >= 0;

  let rgb: [number, number, number];
  if (mag < 0.55) {
    const u = mag / 0.55;
    rgb = lerpRgb(ZERO_RGB, isPositive ? POS_MID_RGB : NEG_MID_RGB, u);
  } else {
    const u = (mag - 0.55) / 0.45;
    rgb = lerpRgb(
      isPositive ? POS_MID_RGB : NEG_MID_RGB,
      isPositive ? POS_MAX_RGB : NEG_MAX_RGB,
      u
    );
  }

  const baseOpacity = 0.18 + mag * 0.78;
  const opacity =
    focusState === 'focused'
      ? Math.min(1, 0.42 + mag * 0.58)
      : focusState === 'dimmed'
        ? 0.07
        : baseOpacity;

  const baseWidth = 0.65 + mag * 3.1;
  const strokeWidth = focusState === 'focused' ? baseWidth + 0.65 : baseWidth;

  return {
    stroke: `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, ${opacity.toFixed(3)})`,
    strokeWidth,
    opacity,
    polarity: isPositive ? 'positive' : 'negative',
    normalizedMagnitude: rawMag,
  };
}
