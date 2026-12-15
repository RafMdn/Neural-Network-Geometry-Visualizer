import React from 'react';
import { ArrowRight } from 'lucide-react';
import type { DatasetId } from '../nn/datasets';
import type { ActivationId } from '../nn/network';
import type { InspectedNeuron } from './DecisionPlaneCanvas';

export interface GuidedStageConfig {
  id: string;
  stepNumber: string;
  title: string;
  summary: string;
  dataset: DatasetId;
  hiddenLayers: number[];
  activation: ActivationId;
  epochsToRun: number;
  showHalfPlanes: boolean;
  inspectTarget: InspectedNeuron | null;
}

export const GUIDED_STAGES: GuidedStageConfig[] = [
  {
    id: 'no-bend',
    stepNumber: '01.',
    title: 'Without a Bend (Straight Line)',
    summary:
      'Linear activation stacks matrix multiplies into one flat line. Even 3 layers cannot bend around the spiral.',
    dataset: 'spiral',
    hiddenLayers: [6, 6],
    activation: 'linear',
    epochsToRun: 90,
    showHalfPlanes: false,
    inspectTarget: null,
  },
  {
    id: 'half-plane',
    stepNumber: '02.',
    title: 'First Layer Half-Planes',
    summary:
      'Add a nonlinear bend. Every neuron in Hidden Layer 1 slices the 2D plane along a single soft straight line.',
    dataset: 'spiral',
    hiddenLayers: [6, 6],
    activation: 'tanh',
    epochsToRun: 140,
    showHalfPlanes: true,
    inspectTarget: { layerIndex: 0, neuronIndex: 0 },
  },
  {
    id: 'regions',
    stepNumber: '03.',
    title: 'Layer 2 Combines Regions',
    summary:
      'The second hidden layer adds and subtracts those half-planes, carving wedges, bands, and enclosed pockets.',
    dataset: 'spiral',
    hiddenLayers: [6, 6],
    activation: 'tanh',
    epochsToRun: 260,
    showHalfPlanes: true,
    inspectTarget: { layerIndex: 1, neuronIndex: 0 },
  },
  {
    id: 'spiral-mastery',
    stepNumber: '04.',
    title: 'Conquering the Spiral',
    summary:
      'Deep composition assembles those regions into smooth arms that wrap cleanly around both intertwined spirals.',
    dataset: 'spiral',
    hiddenLayers: [8, 8, 4],
    activation: 'tanh',
    epochsToRun: 380,
    showHalfPlanes: false,
    inspectTarget: null,
  },
];

interface GuidedStagesProps {
  activeStageId: string | null;
  onSelectStage: (stage: GuidedStageConfig) => void;
}

export const GuidedStages: React.FC<GuidedStagesProps> = ({
  activeStageId,
  onSelectStage,
}) => {
  return (
    <section id="stages" className="flex flex-col gap-5">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-2">
        <div>
          <h2 className="text-xl font-semibold tracking-tight text-slate-900">
            Guided Geometric Experiments
          </h2>
          <p className="text-sm text-slate-600 mt-1 max-w-2xl">
            Step through each stage of composition to see how straight cuts fold into regions and spiral boundaries.
          </p>
        </div>
        <span className="text-xs text-slate-500 whitespace-nowrap">
          Click any stage to run it live
        </span>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        {GUIDED_STAGES.map((stage) => {
          const active = activeStageId === stage.id;
          return (
            <button
              key={stage.id}
              type="button"
              onClick={() => onSelectStage(stage)}
              aria-pressed={active}
              className={`group text-left p-5 rounded-xl border transition-all flex flex-col justify-between gap-4 cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-600 ${
                active
                  ? 'bg-sky-50/70 border-sky-600 shadow-xs'
                  : 'bg-white border-slate-200 hover:border-slate-300 hover:bg-slate-50/50'
              }`}
            >
              <div className="flex flex-col gap-2">
                <div className="flex items-center justify-between gap-2 text-xs text-slate-500 font-mono">
                  <span>{stage.stepNumber}</span>
                  <span>
                    {stage.activation === 'linear' ? 'Linear' : 'Tanh'} · [{stage.hiddenLayers.join('-')}]
                  </span>
                </div>
                <h3 className="text-base font-semibold text-slate-900 leading-snug">
                  {stage.title}
                </h3>
                <p className="text-sm text-slate-600 leading-relaxed">
                  {stage.summary}
                </p>
              </div>

              <div className="flex items-center gap-1.5 text-xs font-semibold text-sky-700 group-hover:translate-x-0.5 transition-transform">
                <span>Run stage</span>
                <ArrowRight className="w-3.5 h-3.5" />
              </div>
            </button>
          );
        })}
      </div>
    </section>
  );
};
