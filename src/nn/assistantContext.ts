import { DATASET_CATALOG, type DatasetId } from './datasets';
import { inspectNeuron } from './inspector';
import type { NetworkModel, TrainingMetrics } from './network';
import type {
  InspectedNeuronSnapshot,
  SandboxContextSnapshot,
  StageViewMode,
} from './assistantPrompt';

export interface InspectedNeuronRef {
  layerIndex: number;
  neuronIndex: number;
}

/**
 * Captures a structured mathematical snapshot of the live neural network sandbox
 * so the Tutor assistant can reference exact weights, formulas, and activations.
 */
export function buildSandboxContextSnapshot(params: {
  network: NetworkModel;
  datasetId: DatasetId;
  metrics: TrainingMetrics;
  stageView: StageViewMode;
  selectedLatentLayer: number;
  showHalfPlanes: boolean;
  inspectedNeuron: InspectedNeuronRef | null;
  probePoint: { x: number; y: number };
  learningRate: number;
  noise: number;
}): SandboxContextSnapshot {
  const {
    network,
    datasetId,
    metrics,
    stageView,
    selectedLatentLayer,
    showHalfPlanes,
    inspectedNeuron,
    probePoint,
    learningRate,
    noise,
  } = params;

  const dataset =
    DATASET_CATALOG.find((d) => d.id === datasetId) ?? DATASET_CATALOG[0];

  // Always inspect either the explicitly selected neuron or the output neuron
  const targetLayerIdx = inspectedNeuron
    ? inspectedNeuron.layerIndex
    : network.layers.length - 1;
  const targetNeuronIdx = inspectedNeuron ? inspectedNeuron.neuronIndex : 0;

  const report = inspectNeuron(
    network,
    targetLayerIdx,
    targetNeuronIdx,
    probePoint
  );

  const sortedTerms = [...report.terms]
    .sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution))
    .slice(0, 5)
    .map((t) => ({
      inputLabel: t.inputLabel,
      inputValue: Number(t.inputValue.toFixed(4)),
      weight: Number(t.weight.toFixed(4)),
      contribution: Number(t.contribution.toFixed(4)),
    }));

  const neuronSnapshot: InspectedNeuronSnapshot = {
    layerTitle: report.layerTitle,
    isFirstHidden: report.isFirstHidden,
    isOutputLayer: report.isOutputLayer,
    symbolicSumFormula: report.symbolicSumFormula,
    activationFormula: report.activationFormula,
    substitutedFormula: report.substitutedFormula,
    weightedSum: Number(report.weightedSum.toFixed(4)),
    bias: Number(report.bias.toFixed(4)),
    preActivation: Number(report.preActivation.toFixed(4)),
    activationValue: Number(report.activationValue.toFixed(4)),
    predictedClass: report.predictedClass,
    topIncomingTerms: sortedTerms,
  };

  return {
    datasetId: dataset.id,
    datasetName: dataset.name,
    linearlySeparable: dataset.linearlySeparable,
    hiddenLayers: [...network.hiddenLayers],
    activation: network.activation,
    learningRate,
    noise,
    epoch: metrics.epoch,
    loss: Number(metrics.loss.toFixed(4)),
    accuracy: Number(metrics.accuracy.toFixed(4)),
    stageView,
    selectedLatentLayer,
    showHalfPlanes,
    probePoint: {
      x: Number(probePoint.x.toFixed(3)),
      y: Number(probePoint.y.toFixed(3)),
    },
    inspectedNeuron: neuronSnapshot,
  };
}
