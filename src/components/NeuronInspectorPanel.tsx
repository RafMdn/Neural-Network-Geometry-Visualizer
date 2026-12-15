import React, { useMemo } from 'react';
import { ArrowRight, Crosshair } from 'lucide-react';
import { activate, sigmoidScalar, type NetworkModel } from '../nn/network';
import { inspectNeuron } from '../nn/inspector';
import {
  formatSelectedPointFullLabel,
  type SelectedPoint,
} from '../nn/pointSelection';
import type { InspectedNeuron } from './DecisionPlaneCanvas';

interface NeuronInspectorPanelProps {
  network: NetworkModel;
  renderTick: number;
  inspectedNeuron: InspectedNeuron | null;
  selectedPoint: SelectedPoint;
  layoutSize?: 'half' | 'full';
  embedded?: boolean;
  onChangeCustomPoint: (x: number, y: number) => void;
  onPickDatasetSample: (label: 0 | 1) => void;
  onSelectNeuron: (target: InspectedNeuron | null) => void;
}

export const NeuronInspectorPanel: React.FC<NeuronInspectorPanelProps> = ({
  network,
  renderTick,
  inspectedNeuron,
  selectedPoint,
  layoutSize = 'full',
  embedded = false,
  onChangeCustomPoint,
  onPickDatasetSample,
  onSelectNeuron,
}) => {
  const targetLayer = inspectedNeuron
    ? Math.min(inspectedNeuron.layerIndex, network.layers.length - 1)
    : network.layers.length - 1;
  const targetNeuron = inspectedNeuron ? inspectedNeuron.neuronIndex : 0;

  const report = useMemo(
    () =>
      inspectNeuron(network, targetLayer, targetNeuron, {
        x: selectedPoint.x,
        y: selectedPoint.y,
      }),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [network, renderTick, targetLayer, targetNeuron, selectedPoint.x, selectedPoint.y]
  );

  // Max contribution for scaling the inline horizontal bars cleanly
  const maxAbsContribution = Math.max(
    0.25,
    Math.abs(report.bias),
    ...report.terms.map((t) => Math.abs(t.contribution))
  );

  // Build SVG curve of this neuron's activation function f(z) with live (z, f(z)) dot
  const svgW = 240;
  const svgH = 104;
  const zRange = Math.max(4, Math.min(8, Math.abs(report.preActivation) + 1.5));
  const yMin =
    report.isOutputLayer || report.activationId === 'sigmoid'
      ? -0.08
      : report.activationId === 'relu'
        ? -0.5
        : report.activationId === 'linear'
          ? -zRange
          : -1.25;
  const yMax =
    report.isOutputLayer || report.activationId === 'sigmoid'
      ? 1.08
      : report.activationId === 'relu'
        ? zRange
        : report.activationId === 'linear'
          ? zRange
          : 1.25;

  const toSvgX = (z: number) =>
    10 + ((Math.max(-zRange, Math.min(zRange, z)) + zRange) / (2 * zRange)) * (svgW - 20);
  const toSvgY = (val: number) =>
    svgH -
    10 -
    ((Math.max(yMin, Math.min(yMax, val)) - yMin) / (yMax - yMin)) * (svgH - 20);

  const curvePath = useMemo(() => {
    const pts: string[] = [];
    const steps = 60;
    for (let i = 0; i <= steps; i++) {
      const z = -zRange + (i / steps) * (2 * zRange);
      const y = report.isOutputLayer
        ? sigmoidScalar(z)
        : activate(z, network.activation);
      pts.push(
        `${i === 0 ? 'M' : 'L'} ${toSvgX(z).toFixed(1)} ${toSvgY(y).toFixed(1)}`
      );
    }
    return pts.join(' ');
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [report.isOutputLayer, network.activation, zRange, yMin, yMax]);

  const dotX = toSvgX(report.preActivation);
  const dotY = toSvgY(report.activationValue);
  const zeroX = toSvgX(0);
  const zeroY = toSvgY(0);

  const formatNum = (n: number, d = 3) => (n >= 0 ? `+${n.toFixed(d)}` : n.toFixed(d));

  const isCompact = layoutSize === 'half';
  const selectedLabel = formatSelectedPointFullLabel(selectedPoint);

  return (
    <section
      aria-label="Neuron values and formula inspector"
      data-testid="neuron-inspector-panel"
      data-inspected-title={report.layerTitle}
      data-selected-point-index={selectedPoint.dataIndex ?? 'custom'}
      data-selected-point-coords={`${selectedPoint.x.toFixed(2)},${selectedPoint.y.toFixed(2)}`}
      data-layout-size={layoutSize}
      className={
        embedded
          ? 'flex flex-col gap-4'
          : 'p-5 rounded-xl border border-slate-200 bg-white flex flex-col gap-4'
      }
    >
      {/* Header Row */}
      <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-slate-200">
        <div className="flex flex-col gap-0.5">
          <div className="flex flex-wrap items-center gap-2">
            <h2 className="text-sm font-semibold text-slate-900">
              Neuron Inspector · {report.layerTitle}
            </h2>
            <span className="text-slate-300" aria-hidden="true">·</span>
            <span
              data-testid="inspector-selected-point-label"
              className="inline-flex items-center gap-1.5 text-xs font-mono tabular-nums text-slate-700 font-medium"
            >
              {selectedPoint.trueLabel === 0 ? (
                <span className="w-2 h-2 rounded-full bg-sky-600 inline-block shrink-0" aria-hidden="true" />
              ) : selectedPoint.trueLabel === 1 ? (
                <span className="w-2 h-2 bg-amber-600 inline-block rotate-45 shrink-0" aria-hidden="true" />
              ) : (
                <Crosshair className="w-3 h-3 text-slate-500 shrink-0" aria-hidden="true" />
              )}
              <span>
                {selectedLabel} ({report.probePoint.x.toFixed(2)}, {report.probePoint.y.toFixed(2)})
              </span>
            </span>
          </div>
          <p className="text-xs text-slate-500">
            Exact weights, incoming activations, weighted sum z, and activation output evaluated at the selected point
          </p>
        </div>

        <div className="flex items-center gap-2 text-xs font-mono tabular-nums">
          <span className="text-slate-500">z =</span>
          <span className="font-semibold text-slate-900">
            {formatNum(report.preActivation, 3)}
          </span>
          <span className="text-slate-300" aria-hidden="true">→</span>
          <span className="text-slate-500">
            {report.isOutputLayer ? 'ŷ =' : `${report.activationSymbol}(z) =`}
          </span>
          <span
            className={`font-semibold ${
              report.isOutputLayer
                ? report.predictedClass === 1
                  ? 'text-amber-700'
                  : 'text-sky-700'
                : report.activationValue >= 0
                  ? 'text-sky-700'
                  : 'text-amber-700'
            }`}
          >
            {report.isOutputLayer
              ? report.activationValue.toFixed(3)
              : formatNum(report.activationValue, 3)}
          </span>
          {report.isOutputLayer && (
            <>
              <span className="text-slate-300" aria-hidden="true">·</span>
              <span className="font-sans font-medium text-slate-700">
                {report.predictedClass === 1 ? 'Class B' : 'Class A'}
              </span>
            </>
          )}
        </div>
      </div>

      {/* Structured Math Breakdown: 3 columns when full-width, 3 balanced vertical bands when side-by-side */}
      <div
        className={
          isCompact
            ? 'flex flex-col gap-4'
            : 'grid grid-cols-1 lg:grid-cols-12 gap-6 lg:gap-0 lg:divide-x lg:divide-slate-200'
        }
      >
        {/* Band / Column 1: Formula & Live Activation Curve */}
        <div
          className={
            isCompact
              ? 'grid grid-cols-1 sm:grid-cols-12 gap-4 items-start'
              : 'lg:col-span-4 lg:pr-5 flex flex-col gap-3'
          }
        >
          <div
            className={
              isCompact
                ? 'sm:col-span-7 flex flex-col gap-2.5'
                : 'flex flex-col gap-3'
            }
          >
          <div className="flex flex-col gap-1.5">
            <span className="text-xs font-semibold text-slate-800">
              1. Neuron Equations
            </span>
            <div className="flex flex-col gap-1 font-mono text-xs text-slate-800 bg-slate-50 px-3 py-2.5 rounded-lg">
              <div>{report.symbolicSumFormula}</div>
              <div className="text-sky-800">{report.activationFormula}</div>
            </div>
          </div>

          <div className="flex flex-col gap-1">
            <span className="text-xs font-semibold text-slate-800">
              2. Plugged-In Calculation
            </span>
            <p className="font-mono text-[11px] leading-relaxed text-slate-700 break-words tabular-nums">
              {report.substitutedFormula}
            </p>
            <p className="font-mono text-[11px] text-sky-800 tabular-nums">
              {report.isOutputLayer
                ? `ŷ = σ(${report.preActivation.toFixed(3)}) = ${report.activationValue.toFixed(4)}`
                : `a = ${report.activationSymbol}(${report.preActivation.toFixed(3)}) = ${report.activationValue.toFixed(4)}`}
            </p>
          </div>

          </div>

          {/* Live operating point (z, f(z)) plotted on the bend */}
          <div
            className={
              isCompact
                ? 'sm:col-span-5 flex flex-col gap-1'
                : 'flex flex-col gap-1 pt-1'
            }
          >
            <div className="flex items-center justify-between text-[11px] text-slate-500">
              <span className="font-medium text-slate-700">
                Operating Point on {report.isOutputLayer ? 'Sigmoid' : report.activationSymbol}
              </span>
              <span className="font-mono tabular-nums">
                ({report.preActivation.toFixed(2)}, {report.activationValue.toFixed(2)})
              </span>
            </div>
            <svg
              viewBox={`0 0 ${svgW} ${svgH}`}
              className="w-full h-[104px] rounded-lg bg-slate-50"
              aria-label={`Activation curve showing current operating point z=${report.preActivation.toFixed(2)}, output=${report.activationValue.toFixed(2)}`}
            >
              {/* Axes */}
              <line
                x1={10}
                y1={zeroY}
                x2={svgW - 10}
                y2={zeroY}
                stroke="#cbd5e1"
                strokeWidth={1}
              />
              <line
                x1={zeroX}
                y1={10}
                x2={zeroX}
                y2={svgH - 10}
                stroke="#cbd5e1"
                strokeWidth={1}
              />
              {/* Curve */}
              <path
                d={curvePath}
                fill="none"
                stroke="#0284c7"
                strokeWidth={2}
                strokeLinecap="round"
              />
              {/* Dashed projections from operating point */}
              <line
                x1={dotX}
                y1={dotY}
                x2={dotX}
                y2={zeroY}
                stroke="#0f172a"
                strokeWidth={1}
                strokeDasharray="3 3"
                opacity={0.45}
              />
              <line
                x1={dotX}
                y1={dotY}
                x2={zeroX}
                y2={dotY}
                stroke="#0f172a"
                strokeWidth={1}
                strokeDasharray="3 3"
                opacity={0.45}
              />
              {/* Live dot */}
              <circle
                cx={dotX}
                cy={dotY}
                r={4.5}
                fill="#0f172a"
                stroke="#ffffff"
                strokeWidth={1.75}
              />
            </svg>
          </div>
        </div>

        {/* Band / Column 2: Complete Incoming Weights & Activations Table */}
        <div
          className={
            isCompact
              ? 'pt-3 border-t border-slate-200 flex flex-col gap-2'
              : 'lg:col-span-5 lg:px-5 flex flex-col gap-2'
          }
        >
          <div className="flex items-center justify-between text-xs">
            <span className="font-semibold text-slate-800">
              Incoming Activations &amp; Weights ({report.terms.length})
            </span>
            <span className="text-[11px] text-slate-500">
              {report.layerIndex > 0 ? 'Click an input row to inspect it' : 'Raw 2D inputs'}
            </span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-xs border-collapse">
              <thead>
                <tr className="border-b border-slate-200 text-[11px] text-slate-500 font-medium text-left">
                  <th className="py-1.5 pr-2 font-medium">Input</th>
                  <th className="py-1.5 px-2 text-right font-medium">Value aᵢ</th>
                  <th className="py-1.5 px-2 text-right font-medium">Weight wᵢ</th>
                  <th className="py-1.5 pl-2 text-right font-medium">wᵢ · aᵢ</th>
                </tr>
              </thead>
              <tbody className="font-mono tabular-nums divide-y divide-slate-100">
                {report.terms.map((term) => {
                  const barPct = Math.min(
                    100,
                    (Math.abs(term.contribution) / maxAbsContribution) * 100
                  );
                  const canJumpUpstream = report.layerIndex > 0;
                  return (
                    <tr
                      key={term.inputIndex}
                      className="hover:bg-slate-50/90 transition-colors"
                    >
                      <td className="py-1.5 pr-2 text-slate-700 font-medium whitespace-nowrap">
                        {canJumpUpstream ? (
                          <button
                            type="button"
                            onClick={() =>
                              onSelectNeuron({
                                layerIndex: report.layerIndex - 1,
                                neuronIndex: term.inputIndex,
                              })
                            }
                            aria-label={`Jump to upstream neuron ${term.inputLabel}`}
                            className="text-sky-700 hover:underline cursor-pointer"
                          >
                            {term.inputLabel}
                          </button>
                        ) : (
                          term.inputLabel
                        )}
                      </td>
                      <td className="py-1.5 px-2 text-right text-slate-700">
                        {formatNum(term.inputValue, 3)}
                      </td>
                      <td
                        className={`py-1.5 px-2 text-right font-medium ${
                          term.weight >= 0 ? 'text-sky-700' : 'text-amber-700'
                        }`}
                      >
                        {formatNum(term.weight, 3)}
                      </td>
                      <td className="py-1.5 pl-2 text-right">
                        <div className="flex items-center justify-end gap-2">
                          <span className="w-12 h-1.5 bg-slate-100 rounded-full overflow-hidden inline-flex items-center shrink-0">
                            <span
                              className={`h-full rounded-full ${
                                term.contribution >= 0
                                  ? 'bg-sky-600'
                                  : 'bg-amber-600'
                              }`}
                              style={{ width: `${barPct}%` }}
                            />
                          </span>
                          <span
                            className={`w-14 text-right ${
                              term.contribution >= 0
                                ? 'text-slate-900'
                                : 'text-slate-900'
                            }`}
                          >
                            {formatNum(term.contribution, 3)}
                          </span>
                        </div>
                      </td>
                    </tr>
                  );
                })}
                {/* Bias & Total z rows */}
                <tr className="bg-slate-50/70">
                  <td className="py-1.5 pr-2 font-sans font-medium text-slate-600">
                    Bias b
                  </td>
                  <td className="py-1.5 px-2 text-right text-slate-400">1.000</td>
                  <td
                    className={`py-1.5 px-2 text-right font-medium ${
                      report.bias >= 0 ? 'text-sky-700' : 'text-amber-700'
                    }`}
                  >
                    {formatNum(report.bias, 3)}
                  </td>
                  <td className="py-1.5 pl-2 text-right font-medium text-slate-900">
                    {formatNum(report.bias, 3)}
                  </td>
                </tr>
                <tr className="border-t border-slate-200 font-semibold">
                  <td className="py-2 pr-2 font-sans text-slate-900" colSpan={3}>
                    Pre-activation z = Σ(wᵢ·aᵢ) + b
                  </td>
                  <td className="py-2 pl-2 text-right text-slate-900">
                    {formatNum(report.preActivation, 3)}
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>

        {/* Band / Column 3: Probe Point Controls & Outgoing Connections */}
        <div
          className={
            isCompact
              ? 'pt-3 border-t border-slate-200 grid grid-cols-1 sm:grid-cols-2 gap-4 items-start'
              : 'lg:col-span-3 lg:pl-5 flex flex-col gap-4'
          }
        >
          <div className="flex flex-col gap-2.5">
            <div className="flex items-center justify-between text-xs gap-2">
              <span className="font-semibold text-slate-800 inline-flex items-center gap-1.5">
                <Crosshair className="w-3.5 h-3.5 text-slate-500" />
                <span>Selected Point (x₁, x₂)</span>
              </span>
              <span className="font-mono text-[11px] text-slate-600 truncate">
                {selectedPoint.dataIndex !== null
                  ? `#${selectedPoint.dataIndex + 1}`
                  : 'Custom'}
              </span>
            </div>

            {selectedPoint.trueLabel !== null && report.isOutputLayer && (
              <div className="flex items-center justify-between text-[11px] px-2.5 py-1.5 rounded-md bg-slate-50 border border-slate-200/80">
                <span className="text-slate-600">
                  True:{' '}
                  <strong
                    className={
                      selectedPoint.trueLabel === 0
                        ? 'text-sky-700'
                        : 'text-amber-700'
                    }
                  >
                    {selectedPoint.trueLabel === 0 ? 'Class A' : 'Class B'}
                  </strong>
                </span>
                <span
                  className={`font-semibold ${
                    report.predictedClass === selectedPoint.trueLabel
                      ? 'text-emerald-700'
                      : 'text-rose-700'
                  }`}
                >
                  {report.predictedClass === selectedPoint.trueLabel
                    ? 'Correct'
                    : 'Misclassified'}
                </span>
              </div>
            )}

            <label className="flex flex-col gap-1">
              <div className="flex items-center justify-between text-xs">
                <span className="font-mono text-slate-600">x₁</span>
                <span className="font-mono tabular-nums text-slate-900">
                  {report.probePoint.x.toFixed(2)}
                </span>
              </div>
              <input
                type="range"
                aria-label="Selected point x1 coordinate"
                min={-1}
                max={1}
                step={0.02}
                value={report.probePoint.x}
                onChange={(e) =>
                  onChangeCustomPoint(
                    parseFloat(e.target.value),
                    report.probePoint.y
                  )
                }
                className="lab-slider w-full"
              />
            </label>

            <label className="flex flex-col gap-1">
              <div className="flex items-center justify-between text-xs">
                <span className="font-mono text-slate-600">x₂</span>
                <span className="font-mono tabular-nums text-slate-900">
                  {report.probePoint.y.toFixed(2)}
                </span>
              </div>
              <input
                type="range"
                aria-label="Selected point x2 coordinate"
                min={-1}
                max={1}
                step={0.02}
                value={report.probePoint.y}
                onChange={(e) =>
                  onChangeCustomPoint(
                    report.probePoint.x,
                    parseFloat(e.target.value)
                  )
                }
                className="lab-slider w-full"
              />
            </label>

            <div className="flex items-center gap-1.5 pt-0.5">
              <button
                type="button"
                onClick={() => onPickDatasetSample(0)}
                className="flex-1 px-2 py-1.5 text-xs font-medium rounded-md border border-slate-200 bg-white text-sky-700 hover:bg-sky-50 transition-colors whitespace-nowrap cursor-pointer"
              >
                Class A Sample
              </button>
              <button
                type="button"
                onClick={() => onPickDatasetSample(1)}
                className="flex-1 px-2 py-1.5 text-xs font-medium rounded-md border border-slate-200 bg-white text-amber-700 hover:bg-amber-50 transition-colors whitespace-nowrap cursor-pointer"
              >
                Class B Sample
              </button>
            </div>
            <p className="text-[11px] text-slate-500">
              Click any point on the Decision Plane, 3D Surface, or Latent Space — it stays synced here and highlighted on the plot.
            </p>
          </div>

          {/* Outgoing Connections or Final Classification */}
          <div
            className={
              isCompact
                ? 'flex flex-col gap-2'
                : 'pt-3 border-t border-slate-200 flex flex-col gap-2'
            }
          >
            {report.outgoing.length > 0 ? (
              <>
                <span className="text-xs font-semibold text-slate-800">
                  Outgoing Weights ({report.outgoing.length})
                </span>
                <div className="grid grid-cols-2 gap-1.5">
                  {report.outgoing.map((conn) => (
                    <button
                      key={`${conn.nextLayerIndex}-${conn.targetNeuronIndex}`}
                      type="button"
                      onClick={() =>
                        onSelectNeuron(
                          conn.nextLayerIndex === network.layers.length - 1
                            ? null
                            : {
                                layerIndex: conn.nextLayerIndex,
                                neuronIndex: conn.targetNeuronIndex,
                              }
                        )
                      }
                      aria-label={`Inspect downstream ${conn.targetLabel} with weight ${conn.weight.toFixed(2)}`}
                      className="flex items-center justify-between gap-1 px-2 py-1 rounded-md border border-slate-200 bg-white hover:bg-slate-50 text-[11px] font-mono tabular-nums transition-colors cursor-pointer"
                    >
                      <span className="text-slate-600 inline-flex items-center gap-0.5 truncate">
                        <ArrowRight className="w-2.5 h-2.5 text-slate-400 shrink-0" />
                        <span>{conn.targetLabel}</span>
                      </span>
                      <span
                        className={`font-semibold shrink-0 ${
                          conn.weight >= 0 ? 'text-sky-700' : 'text-amber-700'
                        }`}
                      >
                        {formatNum(conn.weight, 2)}
                      </span>
                    </button>
                  ))}
                </div>
              </>
            ) : (
              <div className="flex flex-col gap-1">
                <span className="text-xs font-semibold text-slate-800">
                  Final Decision Rule
                </span>
                <p className="text-xs text-slate-600 leading-relaxed">
                  Output probability{' '}
                  <span className="font-mono tabular-nums font-semibold text-slate-900">
                    ŷ = {report.activationValue.toFixed(3)}
                  </span>{' '}
                  is {report.activationValue >= 0.5 ? '≥ 0.50' : '< 0.50'}, predicting{' '}
                  <strong
                    className={
                      report.predictedClass === 1
                        ? 'text-amber-700'
                        : 'text-sky-700'
                    }
                  >
                    {report.predictedClass === 1 ? 'Class B' : 'Class A'}
                  </strong>{' '}
                  ({(Math.max(report.activationValue, 1 - report.activationValue) * 100).toFixed(1)}% confidence).
                </p>
              </div>
            )}
          </div>
        </div>
      </div>
    </section>
  );
};
