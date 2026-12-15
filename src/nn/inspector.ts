import {
  forwardSample,
  type ActivationId,
  type NetworkModel,
} from './network';

export interface IncomingTerm {
  inputIndex: number;
  inputLabel: string;
  inputValue: number;
  weight: number;
  contribution: number; // weight * inputValue
}

export interface OutgoingConnection {
  nextLayerIndex: number;
  targetNeuronIndex: number;
  targetLabel: string;
  weight: number;
}

export interface NeuronInspectionReport {
  layerIndex: number; // 0 .. net.layers.length - 1
  neuronIndex: number;
  layerTitle: string;
  isFirstHidden: boolean;
  isOutputLayer: boolean;
  activationId: ActivationId | 'sigmoid-output';
  activationSymbol: string;
  symbolicSumFormula: string;
  activationFormula: string;
  substitutedFormula: string;
  probePoint: { x: number; y: number };
  terms: IncomingTerm[];
  weightedSum: number;
  bias: number;
  preActivation: number; // z = weightedSum + bias
  activationValue: number; // a = f(z)
  predictedClass: 0 | 1 | null; // non-null only on output neuron
  outgoing: OutgoingConnection[];
}

function formatSigned(val: number, decimals = 2): string {
  const abs = Math.abs(val).toFixed(decimals);
  return val >= 0 ? `+ ${abs}` : `− ${abs}`;
}

function getActivationMeta(
  activation: ActivationId,
  isOutputLayer: boolean
): {
  id: ActivationId | 'sigmoid-output';
  symbol: string;
  formula: string;
} {
  if (isOutputLayer) {
    return {
      id: 'sigmoid-output',
      symbol: 'σ',
      formula: 'ŷ = σ(z) = 1 / (1 + e⁻ᶻ)',
    };
  }
  switch (activation) {
    case 'tanh':
      return {
        id: 'tanh',
        symbol: 'tanh',
        formula: 'a = tanh(z) = (eᶻ − e⁻ᶻ) / (eᶻ + e⁻ᶻ)',
      };
    case 'relu':
      return {
        id: 'relu',
        symbol: 'ReLU',
        formula: 'a = max(0.02z, z)',
      };
    case 'sigmoid':
      return {
        id: 'sigmoid',
        symbol: 'σ',
        formula: 'a = σ(z) = 1 / (1 + e⁻ᶻ)',
      };
    case 'linear':
      return {
        id: 'linear',
        symbol: 'id',
        formula: 'a = z  (no bend)',
      };
  }
}

const SUPERSCRIPTS = ['⁰', '¹', '²', '³', '⁴'];
function toSuperscript(n: number): string {
  return SUPERSCRIPTS[n] ?? `(${n})`;
}

/**
 * Computes complete mathematical inspection data for any hidden or output neuron
 * evaluated at a concrete 2D probe point (x, y).
 */
export function inspectNeuron(
  net: NetworkModel,
  layerIndex: number,
  neuronIndex: number,
  probePoint: { x: number; y: number }
): NeuronInspectionReport {
  const numLayers = net.layers.length;
  const safeLayerIdx = Math.max(0, Math.min(numLayers - 1, layerIndex));
  const layer = net.layers[safeLayerIdx];
  const safeNeuronIdx = Math.max(0, Math.min(layer.outSize - 1, neuronIndex));

  const isOutputLayer = safeLayerIdx === numLayers - 1;
  const isFirstHidden = safeLayerIdx === 0 && !isOutputLayer;

  const cache = forwardSample(net, probePoint.x, probePoint.y);
  const prevActivations = cache.activations[safeLayerIdx];
  const preActivation = cache.preActivations[safeLayerIdx][safeNeuronIdx];
  const activationValue = cache.activations[safeLayerIdx + 1][safeNeuronIdx];
  const bias = layer.biases[safeNeuronIdx];

  const terms: IncomingTerm[] = [];
  let weightedSum = 0;
  const rowOffset = safeNeuronIdx * layer.inSize;

  for (let i = 0; i < layer.inSize; i++) {
    const inputLabel =
      safeLayerIdx === 0
        ? i === 0
          ? 'x₁'
          : 'x₂'
        : `h${i + 1}${toSuperscript(safeLayerIdx)}`;
    const inputValue = prevActivations[i];
    const weight = layer.weights[rowOffset + i];
    const contribution = weight * inputValue;
    weightedSum += contribution;
    terms.push({
      inputIndex: i,
      inputLabel,
      inputValue,
      weight,
      contribution,
    });
  }

  // Build outgoing connections (to the next layer, if any)
  const outgoing: OutgoingConnection[] = [];
  if (!isOutputLayer) {
    const nextLayer = net.layers[safeLayerIdx + 1];
    const nextIsOutput = safeLayerIdx + 1 === numLayers - 1;
    for (let o = 0; o < nextLayer.outSize; o++) {
      const weight = nextLayer.weights[o * nextLayer.inSize + safeNeuronIdx];
      outgoing.push({
        nextLayerIndex: safeLayerIdx + 1,
        targetNeuronIndex: o,
        targetLabel: nextIsOutput ? 'Output ŷ' : `H${safeLayerIdx + 2}·${o + 1}`,
        weight,
      });
    }
  }

  const layerTitle = isOutputLayer
    ? 'Output Neuron'
    : `Hidden Layer ${safeLayerIdx + 1} · Neuron ${safeNeuronIdx + 1}`;

  const actMeta = getActivationMeta(net.activation, isOutputLayer);

  const symbolicSumFormula =
    safeLayerIdx === 0
      ? 'z = w₁·x₁ + w₂·x₂ + b'
      : `z = Σᵢ wᵢ·hᵢ${toSuperscript(safeLayerIdx)} + b`;

  // Concrete arithmetic substitution string
  const visibleTerms = terms.slice(0, 4);
  const termParts = visibleTerms.map((t, idx) => {
    const wStr =
      idx === 0 ? t.weight.toFixed(2) : formatSigned(t.weight, 2);
    return `${wStr}(${t.inputValue.toFixed(2)})`;
  });
  if (terms.length > 4) {
    termParts.push(`+ … (${terms.length - 4} more)`);
  }
  const substitutedFormula = `z = ${termParts.join(' ')} ${formatSigned(bias, 2)} = ${preActivation.toFixed(3)}`;

  return {
    layerIndex: safeLayerIdx,
    neuronIndex: safeNeuronIdx,
    layerTitle,
    isFirstHidden,
    isOutputLayer,
    activationId: actMeta.id,
    activationSymbol: actMeta.symbol,
    symbolicSumFormula,
    activationFormula: actMeta.formula,
    substitutedFormula,
    probePoint: { x: probePoint.x, y: probePoint.y },
    terms,
    weightedSum,
    bias,
    preActivation,
    activationValue,
    predictedClass: isOutputLayer ? (activationValue >= 0.5 ? 1 : 0) : null,
    outgoing,
  };
}
