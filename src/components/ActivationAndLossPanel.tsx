import React from 'react';
import {
  ACTIVATION_SPECS,
  activate,
  type ActivationId,
  type NetworkModel,
} from '../nn/network';
import type { InspectedNeuron } from './DecisionPlaneCanvas';

interface ActivationAndLossPanelProps {
  network: NetworkModel;
  activation: ActivationId;
  lossHistory: number[];
  inspectedNeuron: InspectedNeuron | null;
}

export const ActivationAndLossPanel: React.FC<ActivationAndLossPanelProps> = ({
  network,
  activation,
  lossHistory,
  inspectedNeuron,
}) => {
  const spec = ACTIVATION_SPECS.find((s) => s.id === activation)!;

  // Build SVG path for the activation function f(z) over z in [-3, 3]
  const actW = 180;
  const actH = 92;
  const zMin = -3;
  const zMax = 3;
  const yRange =
    activation === 'sigmoid'
      ? [0, 1]
      : activation === 'linear'
        ? [-3.2, 3.2]
        : activation === 'relu'
          ? [-0.5, 3.2]
          : [-1.4, 1.4];

  const actPoints: string[] = [];
  const steps = 48;
  for (let i = 0; i <= steps; i++) {
    const z = zMin + (i / steps) * (zMax - zMin);
    const fz = activate(z, activation);
    const px = (i / steps) * (actW - 16) + 8;
    const normY = (fz - yRange[0]) / (yRange[1] - yRange[0]);
    const clampedY = Math.max(0, Math.min(1, normY));
    const py = actH - 8 - clampedY * (actH - 16);
    actPoints.push(`${i === 0 ? 'M' : 'L'} ${px.toFixed(1)} ${py.toFixed(1)}`);
  }
  const zeroY =
    actH -
    8 -
    ((0 - yRange[0]) / (yRange[1] - yRange[0])) * (actH - 16);

  // Build SVG path for live training loss
  const lossW = 220;
  const lossH = 92;
  const maxLoss = Math.max(0.8, ...lossHistory, 0.01);
  const lossPath =
    lossHistory.length >= 2
      ? lossHistory
          .map((val, idx) => {
            const px =
              8 + (idx / Math.max(1, lossHistory.length - 1)) * (lossW - 16);
            const py =
              lossH - 10 - (Math.min(maxLoss, val) / maxLoss) * (lossH - 20);
            return `${idx === 0 ? 'M' : 'L'} ${px.toFixed(1)} ${py.toFixed(1)}`;
          })
          .join(' ')
      : '';

  // Inspected neuron details (weights + bias)
  let neuronEquation: string | null = null;
  if (inspectedNeuron && network.layers[inspectedNeuron.layerIndex]) {
    const layer = network.layers[inspectedNeuron.layerIndex];
    const o = inspectedNeuron.neuronIndex;
    const b = layer.biases[o];
    if (inspectedNeuron.layerIndex === 0) {
      const w1 = layer.weights[o * 2 + 0];
      const w2 = layer.weights[o * 2 + 1];
      const sign2 = w2 >= 0 ? '+' : '-';
      const signB = b >= 0 ? '+' : '-';
      neuronEquation = `z = ${w1.toFixed(2)}x₁ ${sign2} ${Math.abs(w2).toFixed(2)}x₂ ${signB} ${Math.abs(b).toFixed(2)}`;
    } else {
      const incoming = Array.from(
        { length: Math.min(4, layer.inSize) },
        (_, i) => layer.weights[o * layer.inSize + i].toFixed(2)
      ).join(', ');
      const suffix = layer.inSize > 4 ? ', …' : '';
      neuronEquation = `w = [${incoming}${suffix}] · b = ${b.toFixed(2)}`;
    }
  }

  return (
    <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 pt-3 border-t border-slate-200">
      {/* Activation Bend Curve */}
      <div className="flex flex-col gap-1.5">
        <div className="flex items-center justify-between gap-2 text-xs">
          <span className="font-semibold text-slate-800">
            Activation Curve · {spec.label.split(' ')[0]}
          </span>
          <span
            className={`font-medium ${spec.hasBend ? 'text-sky-700' : 'text-amber-700'}`}
          >
            {spec.hasBend ? 'Nonlinear Bend' : 'Flat Linear'}
          </span>
        </div>

        <div className="rounded-lg border border-slate-200 bg-slate-50/60 p-2 flex items-center gap-3">
          <svg
            width={actW}
            height={actH}
            viewBox={`0 0 ${actW} ${actH}`}
            className="w-[140px] h-[72px] shrink-0"
            aria-label={`Activation function curve for ${spec.label}`}
          >
            <line
              x1={8}
              y1={zeroY}
              x2={actW - 8}
              y2={zeroY}
              stroke="#cbd5e1"
              strokeWidth={1}
            />
            <line
              x1={actW / 2}
              y1={8}
              x2={actW / 2}
              y2={actH - 8}
              stroke="#cbd5e1"
              strokeWidth={1}
            />
            <path
              d={actPoints.join(' ')}
              fill="none"
              stroke={spec.hasBend ? '#0284c7' : '#d97706'}
              strokeWidth={2.5}
              strokeLinecap="round"
            />
          </svg>
          <p className="text-xs text-slate-600 leading-relaxed">
            {spec.shortNote}
          </p>
        </div>
      </div>

      {/* Live Loss Curve or Neuron Equation */}
      <div className="flex flex-col gap-1.5">
        <div className="flex items-center justify-between gap-2 text-xs">
          <span className="font-semibold text-slate-800">
            {neuronEquation ? 'Inspected Neuron Weights' : 'Training Loss Over Epochs'}
          </span>
          <span className="font-mono tabular-nums text-slate-500">
            {lossHistory.length > 0
              ? `Loss ${lossHistory[lossHistory.length - 1].toFixed(3)}`
              : 'Ready'}
          </span>
        </div>

        <div className="rounded-lg border border-slate-200 bg-slate-50/60 p-2 flex flex-col justify-center min-h-[88px]">
          {neuronEquation ? (
            <div className="flex flex-col gap-1 px-1">
              <code className="text-xs font-mono text-slate-800 break-all">
                {neuronEquation}
              </code>
              <p className="text-xs text-slate-500">
                {inspectedNeuron?.layerIndex === 0
                  ? 'Zero-crossing z = 0 forms the straight half-plane boundary.'
                  : 'Weighted sum of previous layer activations, then bent.'}
              </p>
            </div>
          ) : lossHistory.length >= 2 ? (
            <svg
              width={lossW}
              height={lossH}
              viewBox={`0 0 ${lossW} ${lossH}`}
              className="w-full h-[72px]"
              aria-label="Training loss chart"
            >
              <line
                x1={8}
                y1={lossH - 10}
                x2={lossW - 8}
                y2={lossH - 10}
                stroke="#cbd5e1"
                strokeWidth={1}
              />
              <path
                d={lossPath}
                fill="none"
                stroke="#0f172a"
                strokeWidth={2}
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
          ) : (
            <p className="text-xs text-slate-500 px-1">
              Press Train to watch binary cross-entropy loss fall as layers bend the boundary.
            </p>
          )}
        </div>
      </div>
    </div>
  );
};
