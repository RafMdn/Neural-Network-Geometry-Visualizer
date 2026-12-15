import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Minus, Palette, Plus } from 'lucide-react';
import {
  evaluateAllNeuronFields,
  type NetworkModel,
} from '../nn/network';
import {
  computeEdgeStyle,
  computeMaxAbsWeight,
  type EdgeFocusState,
} from '../nn/weightStyle';
import type { InspectedNeuron } from './DecisionPlaneCanvas';

interface NetworkGraphProps {
  network: NetworkModel;
  renderTick: number;
  inspectedNeuron: InspectedNeuron | null;
  activeLatentLayer: number | null;
  onSelectNeuron: (target: InspectedNeuron | null) => void;
  onSelectLayer: (layerIndex: number) => void;
  onChangeNeuronCount: (hiddenLayerIdx: number, delta: number) => void;
  onAddHiddenLayer: () => void;
  onRemoveHiddenLayer: () => void;
}

const MINI_RES = 24;

function sampleRamp(t: number): [number, number, number] {
  const clamped = Math.max(0, Math.min(1, t));
  if (clamped < 0.5) {
    const u = clamped * 2;
    return [
      Math.round(14 + (248 - 14) * u),
      Math.round(135 + (250 - 135) * u),
      Math.round(201 + (252 - 201) * u),
    ];
  }
  const u = (clamped - 0.5) * 2;
  return [
    Math.round(248 + (217 - 248) * u),
    Math.round(250 + (119 - 250) * u),
    Math.round(252 + (6 - 252) * u),
  ];
}

interface NeuronThumbnailProps {
  field: Float32Array | 'input-x' | 'input-y';
  size: number;
}

const NeuronThumbnail: React.FC<NeuronThumbnailProps> = ({ field, size }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const img = ctx.createImageData(MINI_RES, MINI_RES);
    const buf = img.data;

    for (let r = 0; r < MINI_RES; r++) {
      const y = 1 - (r / (MINI_RES - 1)) * 2;
      for (let c = 0; c < MINI_RES; c++) {
        const x = -1 + (c / (MINI_RES - 1)) * 2;
        const idx = r * MINI_RES + c;
        let val = 0.5;
        if (field === 'input-x') {
          val = (x + 1) * 0.5;
        } else if (field === 'input-y') {
          val = (y + 1) * 0.5;
        } else {
          val = field[idx];
        }
        const [red, green, blue] = sampleRamp(val);
        const p = idx * 4;
        buf[p] = red;
        buf[p + 1] = green;
        buf[p + 2] = blue;
        buf[p + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
  }, [field]);

  return (
    <canvas
      ref={canvasRef}
      width={MINI_RES}
      height={MINI_RES}
      style={{ width: size, height: size }}
      className="block rounded-[4px]"
    />
  );
};

export const NetworkGraph: React.FC<NetworkGraphProps> = ({
  network,
  renderTick,
  inspectedNeuron,
  activeLatentLayer,
  onSelectNeuron,
  onSelectLayer,
  onChangeNeuronCount,
  onAddHiddenLayer,
  onRemoveHiddenLayer,
}) => {
  const [colorByWeight, setColorByWeight] = useState<boolean>(true);

  const fields = useMemo(
    () => evaluateAllNeuronFields(network, MINI_RES, 1.05),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [network, renderTick]
  );

  const maxAbsWeight = useMemo(
    () => computeMaxAbsWeight(network.layers),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [network, renderTick]
  );

  // Compute clean SVG coordinates for edges between columns
  const columnCount = network.hiddenLayers.length + 2; // input + hidden + output
  const svgW = 520;
  const svgH = 390;
  const padX = 48;
  const usableW = svgW - padX * 2;

  const columnSizes = [2, ...network.hiddenLayers, 1];
  const nodePositions: Array<Array<{ x: number; y: number }>> = columnSizes.map(
    (count, colIdx) => {
      const x =
        columnCount === 1
          ? svgW / 2
          : padX + (colIdx / (columnCount - 1)) * usableW;
      const maxSpan =
        count === 2
          ? 148
          : Math.min(svgH - 44, count * 46);
      const startY = (svgH - maxSpan) / 2 + maxSpan / (count * 2);
      const stepY = count === 1 ? 0 : maxSpan / count;
      return Array.from({ length: count }, (_, rowIdx) => ({
        x,
        y: count === 1 ? svgH / 2 : startY + rowIdx * stepY,
      }));
    }
  );

  const nodeSize = Math.max(...columnSizes) >= 8 ? 34 : 38;

  const isSelected = (layerIdx: number, neuronIdx: number) =>
    activeLatentLayer === null &&
    inspectedNeuron !== null &&
    inspectedNeuron.layerIndex === layerIdx &&
    inspectedNeuron.neuronIndex === neuronIdx;

  const isOutputSelected =
    activeLatentLayer === null &&
    (inspectedNeuron === null ||
      inspectedNeuron.layerIndex === network.layers.length - 1);

  return (
    <div className="flex flex-col gap-3">
      {/* Architecture header bar */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-sm font-semibold text-slate-900">
            Layer-by-Layer Composition
          </h2>
          <p className="text-xs text-slate-500">
            Click a layer title for its 2D latent space, or a neuron for its decision boundary
          </p>
        </div>

        <div className="flex items-center gap-1.5 flex-wrap">
          <button
            type="button"
            onClick={() => setColorByWeight((v) => !v)}
            aria-pressed={colorByWeight}
            className={`inline-flex items-center gap-1.5 px-2.5 py-1 text-xs font-medium rounded-md border transition-colors whitespace-nowrap shrink-0 cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-600 ${
              colorByWeight
                ? 'bg-slate-900 text-white border-slate-900 hover:bg-slate-800'
                : 'bg-white text-slate-700 border-slate-200 hover:bg-slate-50'
            }`}
          >
            <Palette className="w-3.5 h-3.5" />
            <span>Weight Colors</span>
          </button>
          <button
            type="button"
            onClick={onRemoveHiddenLayer}
            disabled={network.hiddenLayers.length === 0}
            aria-label="Remove hidden layer"
            className="inline-flex items-center gap-1 px-2.5 py-1 text-xs font-medium rounded-md border border-slate-200 bg-white text-slate-700 hover:bg-slate-50 disabled:opacity-40 disabled:cursor-not-allowed transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Minus className="w-3.5 h-3.5" />
            <span>Layer</span>
          </button>
          <button
            type="button"
            onClick={onAddHiddenLayer}
            disabled={network.hiddenLayers.length >= 3}
            aria-label="Add hidden layer"
            className="inline-flex items-center gap-1 px-2.5 py-1 text-xs font-medium rounded-md border border-slate-200 bg-white text-slate-700 hover:bg-slate-50 disabled:opacity-40 disabled:cursor-not-allowed transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Plus className="w-3.5 h-3.5" />
            <span>Layer</span>
          </button>
        </div>
      </div>

      {/* Clickable Layer Headers & Neuron Count Controls */}
      <div
        className="grid gap-1 text-center"
        style={{ gridTemplateColumns: `repeat(${columnCount}, minmax(0, 1fr))` }}
      >
        <div className="flex flex-col items-center justify-start gap-1 min-w-0">
          <button
            type="button"
            onClick={() => onSelectLayer(0)}
            aria-pressed={activeLatentLayer === 0}
            aria-label="Visualize Inputs 2D latent space"
            className={`px-2 py-1 rounded-md border text-[11px] font-semibold transition-colors whitespace-nowrap cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-600 ${
              activeLatentLayer === 0
                ? 'bg-sky-50 text-sky-800 border-sky-300'
                : 'bg-transparent text-slate-700 border-transparent hover:bg-slate-100 hover:border-slate-200'
            }`}
          >
            Inputs
          </button>
          <span className="text-[11px] text-slate-400 font-mono">x₁, x₂</span>
        </div>

        {network.hiddenLayers.map((count, hIdx) => {
          const latentIdx = hIdx + 1;
          const isLayerActive = activeLatentLayer === latentIdx;
          const fullTitle =
            hIdx === 0
              ? 'Hidden 1 · Cuts'
              : hIdx === 1
                ? 'Hidden 2 · Regions'
                : 'Hidden 3 · Shapes';

          return (
            <div key={hIdx} className="flex flex-col items-center gap-1 min-w-0">
              <button
                type="button"
                onClick={() => onSelectLayer(latentIdx)}
                aria-pressed={isLayerActive}
                aria-label={`Visualize Hidden Layer ${hIdx + 1} 2D latent space`}
                className={`px-2 py-1 rounded-md border text-[11px] font-semibold transition-colors whitespace-nowrap truncate max-w-full cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-600 ${
                  isLayerActive
                    ? 'bg-sky-50 text-sky-800 border-sky-300'
                    : 'bg-transparent text-slate-700 border-transparent hover:bg-slate-100 hover:border-slate-200'
                }`}
              >
                <span className="sm:hidden">H{hIdx + 1}</span>
                <span className="hidden sm:inline">{fullTitle}</span>
              </button>
              <div className="inline-flex items-center gap-0.5 sm:gap-1">
                <button
                  type="button"
                  onClick={() => onChangeNeuronCount(hIdx, -1)}
                  disabled={count <= 1}
                  aria-label={`Decrease neurons in Hidden Layer ${hIdx + 1}`}
                  className="w-5 h-5 sm:w-6 sm:h-6 inline-flex items-center justify-center rounded border border-slate-200 bg-white text-slate-600 hover:bg-slate-100 disabled:opacity-35 disabled:cursor-not-allowed cursor-pointer"
                >
                  <Minus className="w-3 h-3" />
                </button>
                <span className="text-xs font-mono tabular-nums text-slate-700 w-3.5 sm:w-4 text-center">
                  {count}
                </span>
                <button
                  type="button"
                  onClick={() => onChangeNeuronCount(hIdx, 1)}
                  disabled={count >= 8}
                  aria-label={`Increase neurons in Hidden Layer ${hIdx + 1}`}
                  className="w-5 h-5 sm:w-6 sm:h-6 inline-flex items-center justify-center rounded border border-slate-200 bg-white text-slate-600 hover:bg-slate-100 disabled:opacity-35 disabled:cursor-not-allowed cursor-pointer"
                >
                  <Plus className="w-3 h-3" />
                </button>
              </div>
            </div>
          );
        })}

        <div className="flex flex-col items-center justify-start gap-1 min-w-0">
          <button
            type="button"
            onClick={() => onSelectLayer(columnCount - 1)}
            aria-pressed={activeLatentLayer === columnCount - 1}
            aria-label="Visualize Output 2D latent space"
            className={`px-2 py-1 rounded-md border text-[11px] font-semibold transition-colors whitespace-nowrap cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-600 ${
              activeLatentLayer === columnCount - 1
                ? 'bg-sky-50 text-sky-800 border-sky-300'
                : 'bg-transparent text-slate-700 border-transparent hover:bg-slate-100 hover:border-slate-200'
            }`}
          >
            Output
          </button>
          <span className="text-[11px] text-slate-400 font-mono">ŷ ∈ [0,1]</span>
        </div>
      </div>

      {/* Interactive SVG Connections + Neuron Mini-Maps */}
      <div
        className="relative w-full h-[390px] rounded-xl border border-slate-200 bg-white overflow-hidden"
        data-testid="network-graph-stage"
        data-weight-colors={colorByWeight ? 'on' : 'off'}
      >
        <svg
          viewBox={`0 0 ${svgW} ${svgH}`}
          preserveAspectRatio="none"
          className="absolute inset-0 w-full h-full pointer-events-none"
          aria-hidden="true"
        >
          {/* Active Latent Layer Column Highlight */}
          {activeLatentLayer !== null &&
            nodePositions[activeLatentLayer]?.[0] && (
              <rect
                x={nodePositions[activeLatentLayer][0].x - 28}
                y={10}
                width={56}
                height={svgH - 20}
                rx={10}
                fill="rgba(2, 132, 199, 0.06)"
                stroke="rgba(2, 132, 199, 0.28)"
                strokeWidth={1.25}
                strokeDasharray="4 4"
              />
            )}
          {network.layers.map((layer, lIdx) => {
            const leftCol = nodePositions[lIdx];
            const rightCol = nodePositions[lIdx + 1];

            return leftCol.flatMap((src, i) =>
              rightCol.map((dst, o) => {
                const w = layer.weights[o * layer.inSize + i];

                const hasNeuronFocus =
                  activeLatentLayer === null && inspectedNeuron !== null;
                const connectedToFocus =
                  hasNeuronFocus &&
                  ((inspectedNeuron.layerIndex === lIdx &&
                    inspectedNeuron.neuronIndex === o) ||
                    (inspectedNeuron.layerIndex === lIdx - 1 &&
                      inspectedNeuron.neuronIndex === i));

                const focusState: EdgeFocusState = !hasNeuronFocus
                  ? 'normal'
                  : connectedToFocus
                    ? 'focused'
                    : 'dimmed';

                const edgeStyle = computeEdgeStyle(
                  w,
                  maxAbsWeight,
                  colorByWeight,
                  focusState
                );

                return (
                  <line
                    key={`${lIdx}-${i}-${o}`}
                    x1={src.x}
                    y1={src.y}
                    x2={dst.x}
                    y2={dst.y}
                    stroke={edgeStyle.stroke}
                    strokeWidth={edgeStyle.strokeWidth}
                    strokeLinecap="round"
                  />
                );
              })
            );
          })}
        </svg>

        {/* Neuron Nodes positioned cleanly matching the SVG coordinates */}
        {nodePositions.map((col, colIdx) =>
          col.map((pos, rowIdx) => {
            const leftPct = (pos.x / svgW) * 100;
            const topPct = (pos.y / svgH) * 100;

            if (colIdx === 0) {
              // Input nodes (x1, x2)
              return (
                <div
                  key={`in-${rowIdx}`}
                  style={{
                    left: `${leftPct}%`,
                    top: `${topPct}%`,
                    transform: 'translate(-50%, -50%)',
                  }}
                  className="absolute flex items-center"
                >
                  <span className="absolute right-full mr-1.5 text-[11px] font-mono font-semibold text-slate-600">
                    {rowIdx === 0 ? 'x₁' : 'x₂'}
                  </span>
                  <div className="p-0.5 rounded-md border border-slate-300 bg-white shadow-xs">
                    <NeuronThumbnail
                      field={rowIdx === 0 ? 'input-x' : 'input-y'}
                      size={nodeSize}
                    />
                  </div>
                </div>
              );
            }

            const layerIdx = colIdx - 1;
            const isOut = layerIdx === network.layers.length - 1;
            const active = isOut
              ? isOutputSelected
              : isSelected(layerIdx, rowIdx);

            const field = fields[layerIdx]?.[rowIdx];
            const label = isOut
              ? 'Inspect Final Output Neuron'
              : `Inspect Hidden Layer ${layerIdx + 1}, Neuron ${rowIdx + 1}`;

            return (
              <button
                key={`n-${layerIdx}-${rowIdx}`}
                type="button"
                onClick={() =>
                  onSelectNeuron(
                    isOut ? null : { layerIndex: layerIdx, neuronIndex: rowIdx }
                  )
                }
                aria-label={label}
                aria-pressed={active}
                style={{
                  left: `${leftPct}%`,
                  top: `${topPct}%`,
                  transform: 'translate(-50%, -50%)',
                }}
                className={`group absolute p-0.5 rounded-md bg-white transition-all cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-600 ${
                  active
                    ? 'ring-2 ring-slate-900 shadow-sm scale-105'
                    : 'border border-slate-300 hover:border-slate-500 hover:scale-105'
                }`}
              >
                {field && (
                  <NeuronThumbnail
                    field={field}
                    size={isOut ? 44 : nodeSize}
                  />
                )}
              </button>
            );
          })
        )}
      </div>

      {/* Unboxed Weight Polarity & Magnitude Scale */}
      <div
        data-testid="weight-color-legend"
        className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-600"
      >
        {colorByWeight ? (
          <>
            <div className="flex items-center gap-2">
              <span className="font-mono font-medium text-amber-800 whitespace-nowrap">
                − Negative
              </span>
              <span
                aria-hidden="true"
                className="w-24 h-1.5 rounded-full inline-block"
                style={{
                  background:
                    'linear-gradient(90deg, #b45309 0%, #d97706 24%, #cbd5e1 50%, #0284c7 76%, #0369a1 100%)',
                }}
              />
              <span className="font-mono font-medium text-sky-800 whitespace-nowrap">
                + Positive
              </span>
            </div>
            <span className="font-mono tabular-nums text-slate-500 whitespace-nowrap">
              Width &amp; intensity ∝ |w| · max {maxAbsWeight.toFixed(2)}
            </span>
          </>
        ) : (
          <span className="text-slate-500">
            Uniform neutral connections · Enable Weight Colors to show magnitude &amp; polarity
          </span>
        )}
      </div>
    </div>
  );
};
