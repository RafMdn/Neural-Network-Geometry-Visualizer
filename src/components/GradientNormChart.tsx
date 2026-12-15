import React, { useEffect, useMemo, useState } from 'react';
import { AlertTriangle, CheckCircle2 } from 'lucide-react';
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { GradientEpochRecord } from '../nn/network';
import {
  LOG_FLOOR,
  VANISHING_NORM_THRESHOLD,
  buildGradientSeriesMeta,
  diagnoseGradientFlow,
  formatGradientChartData,
  formatGradientNorm,
  type GradientSeriesMeta,
} from '../nn/gradients';

interface GradientNormChartProps {
  history: GradientEpochRecord[];
  numLayers: number;
  renderTick: number;
}

interface CustomTooltipProps {
  active?: boolean;
  label?: number | string;
  payload?: Array<{
    dataKey?: string;
    value?: number;
    color?: string;
    name?: string;
  }>;
  seriesByKey: Record<string, GradientSeriesMeta>;
}

const GradientTooltip: React.FC<CustomTooltipProps> = ({
  active,
  label,
  payload,
  seriesByKey,
}) => {
  if (!active || !payload || payload.length === 0) return null;

  return (
    <div className="rounded-lg border border-slate-200 bg-white/95 shadow-md px-3 py-2 text-xs backdrop-blur-xs">
      <div className="font-mono font-semibold text-slate-900 pb-1 mb-1 border-b border-slate-100 tabular-nums">
        Epoch {label}
      </div>
      <div className="flex flex-col gap-1">
        {payload.map((entry) => {
          const key = String(entry.dataKey ?? '');
          const meta = seriesByKey[key];
          const val = typeof entry.value === 'number' ? entry.value : 0;
          return (
            <div
              key={key}
              className="flex items-center justify-between gap-4 font-mono tabular-nums"
            >
              <span className="inline-flex items-center gap-1.5 font-sans text-slate-700">
                <span
                  className="inline-block w-2.5 h-0.5 rounded-full shrink-0"
                  style={{ backgroundColor: meta?.color ?? entry.color }}
                />
                <span>{meta?.label ?? entry.name}</span>
              </span>
              <span className="font-semibold text-slate-900">
                {formatGradientNorm(val)}
              </span>
            </div>
          );
        })}
      </div>
    </div>
  );
};

export const GradientNormChart: React.FC<GradientNormChartProps> = ({
  history,
  numLayers,
  renderTick,
}) => {
  const [scaleMode, setScaleMode] = useState<'linear' | 'log'>('linear');
  const [hiddenKeys, setHiddenKeys] = useState<Set<string>>(() => new Set());

  // Reset hidden series if architecture depth changes
  useEffect(() => {
    setHiddenKeys(new Set());
  }, [numLayers]);

  const seriesMeta = useMemo(
    () => buildGradientSeriesMeta(numLayers),
    [numLayers]
  );

  const seriesByKey = useMemo(() => {
    const map: Record<string, GradientSeriesMeta> = {};
    for (const s of seriesMeta) {
      map[s.key] = s;
    }
    return map;
  }, [seriesMeta]);

  const logScale = scaleMode === 'log';

  const chartData = useMemo(
    () => formatGradientChartData(history, numLayers, logScale),
    // renderTick guarantees fresh snapshots when NetworkModel mutates history in-place
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [history, numLayers, logScale, renderTick]
  );

  const diagnosis = useMemo(
    () => diagnoseGradientFlow(history, numLayers),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [history, numLayers, renderTick]
  );

  const latestRecord =
    history.length > 0 ? history[history.length - 1] : null;

  const toggleSeries = (key: string) => {
    setHiddenKeys((prev) => {
      const next = new Set(prev);
      if (next.has(key)) {
        next.delete(key);
      } else if (next.size < seriesMeta.length - 1) {
        // Always keep at least one layer series visible
        next.add(key);
      }
      return next;
    });
  };

  return (
    <div
      data-testid="gradient-norm-panel"
      data-gradient-status={diagnosis.status}
      className="pt-4 border-t border-slate-200 flex flex-col gap-3"
    >
      {/* Top Row: Title + Scale Toggle (never jumps between statuses) */}
      <div className="flex items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2 text-xs min-w-0">
          <h3 className="font-semibold text-slate-900 whitespace-nowrap">
            Gradient Norms Across Layers
          </h3>
          <span className="text-slate-300" aria-hidden="true">
            ·
          </span>
          <span className="font-mono text-slate-500 whitespace-nowrap">
            ‖∇L‖₂ per epoch
          </span>
        </div>

        {/* Linear / Log Y-Axis Scale Switch */}
        <div
          role="group"
          aria-label="Gradient norm Y-axis scale"
          className="inline-flex items-center gap-0.5 p-0.5 bg-slate-100 rounded-md shrink-0"
        >
          <button
            type="button"
            onClick={() => setScaleMode('linear')}
            aria-pressed={scaleMode === 'linear'}
            className={`px-2 py-0.5 text-[11px] font-medium rounded transition-colors whitespace-nowrap cursor-pointer ${
              scaleMode === 'linear'
                ? 'bg-white text-slate-900 shadow-2xs'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            Linear
          </button>
          <button
            type="button"
            onClick={() => setScaleMode('log')}
            aria-pressed={scaleMode === 'log'}
            className={`px-2 py-0.5 text-[11px] font-medium rounded transition-colors whitespace-nowrap cursor-pointer ${
              scaleMode === 'log'
                ? 'bg-white text-sky-700 shadow-2xs'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            Log
          </button>
        </div>
      </div>

      {/* Diagnostic Status & Concise Explanation */}
      <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-xs">
        <div
          data-testid="gradient-diagnosis-status"
          className="inline-flex items-center gap-1.5 font-medium whitespace-nowrap"
        >
          {diagnosis.status === 'vanishing' ? (
            <>
              <AlertTriangle
                className="w-3.5 h-3.5 text-rose-600 shrink-0"
                aria-hidden="true"
              />
              <span className="text-rose-700 font-semibold">
                {diagnosis.label}
              </span>
            </>
          ) : diagnosis.status === 'attenuated' ? (
            <>
              <AlertTriangle
                className="w-3.5 h-3.5 text-amber-600 shrink-0"
                aria-hidden="true"
              />
              <span className="text-amber-700 font-semibold">
                {diagnosis.label}
              </span>
            </>
          ) : diagnosis.status === 'healthy' ? (
            <>
              <CheckCircle2
                className="w-3.5 h-3.5 text-emerald-600 shrink-0"
                aria-hidden="true"
              />
              <span className="text-emerald-700 font-semibold">
                {diagnosis.label}
              </span>
            </>
          ) : (
            <span className="text-slate-500">{diagnosis.label}</span>
          )}

          {diagnosis.decayRatio !== null && numLayers > 1 && (
            <>
              <span className="text-slate-300" aria-hidden="true">
                ·
              </span>
              <span
                title="Ratio of Hidden Layer 1 gradient norm to Output Layer gradient norm"
                className="font-mono tabular-nums text-slate-700"
              >
                L1/Out {diagnosis.decayRatio.toFixed(2)}×
              </span>
            </>
          )}
        </div>

        <span className="text-slate-300 hidden sm:inline" aria-hidden="true">
          —
        </span>
        <p className="text-slate-500 leading-relaxed">{diagnosis.detail}</p>
      </div>

      {/* Interactive Layer Legend with Live Norm Values */}
      <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5 text-xs">
        {seriesMeta.map((series) => {
          const isHidden = hiddenKeys.has(series.key);
          const latestVal = latestRecord
            ? latestRecord.layerNorms[series.layerIndex]
            : null;
          return (
            <button
              key={series.key}
              type="button"
              onClick={() => toggleSeries(series.key)}
              aria-pressed={!isHidden}
              title={`Toggle ${series.label} line`}
              className={`inline-flex items-center gap-1.5 transition-opacity cursor-pointer whitespace-nowrap ${
                isHidden ? 'opacity-40 line-through' : 'opacity-100'
              }`}
            >
              <svg
                width="16"
                height="4"
                viewBox="0 0 16 4"
                className="shrink-0"
                aria-hidden="true"
              >
                <line
                  x1="0"
                  y1="2"
                  x2="16"
                  y2="2"
                  stroke={series.color}
                  strokeWidth="2.5"
                  strokeLinecap="round"
                  strokeDasharray={series.strokeDasharray ? '4 3' : undefined}
                />
              </svg>
              <span className="font-medium text-slate-700">
                {series.shortLabel}
              </span>
              {latestVal !== null && latestVal !== undefined && (
                <span className="font-mono tabular-nums text-slate-500">
                  {formatGradientNorm(latestVal)}
                </span>
              )}
            </button>
          );
        })}
      </div>

      {/* Recharts Line Graph */}
      <div
        data-testid="gradient-norm-chart"
        className="rounded-lg border border-slate-200 bg-slate-50/50 px-2 pt-3 pb-1"
      >
        {chartData.length >= 2 ? (
          <div className="w-full h-[184px] min-w-0">
            <ResponsiveContainer width="100%" height={184}>
              <LineChart
                data={chartData}
                margin={{ top: 6, right: 12, left: 2, bottom: 4 }}
              >
                <CartesianGrid
                  stroke="#e2e8f0"
                  strokeDasharray="3 3"
                  vertical={false}
                />
                <XAxis
                  dataKey="epoch"
                  type="number"
                  domain={['dataMin', 'dataMax']}
                  tick={{ fontSize: 11, fill: '#64748b' }}
                  tickLine={false}
                  axisLine={{ stroke: '#cbd5e1' }}
                  minTickGap={28}
                />
                <YAxis
                  scale={logScale ? 'log' : 'auto'}
                  domain={logScale ? [LOG_FLOOR, 'auto'] : [0, 'auto']}
                  allowDataOverflow={false}
                  tickFormatter={formatGradientNorm}
                  tick={{ fontSize: 11, fill: '#64748b' }}
                  tickLine={false}
                  axisLine={false}
                  width={50}
                />
                <Tooltip
                  content={<GradientTooltip seriesByKey={seriesByKey} />}
                />
                {logScale && (
                  <ReferenceLine
                    y={VANISHING_NORM_THRESHOLD}
                    stroke="#d97706"
                    strokeDasharray="4 3"
                    strokeOpacity={0.7}
                  />
                )}
                {seriesMeta.map((series) =>
                  hiddenKeys.has(series.key) ? null : (
                    <Line
                      key={series.key}
                      type="monotone"
                      dataKey={series.key}
                      name={series.label}
                      stroke={series.color}
                      strokeWidth={2}
                      strokeDasharray={series.strokeDasharray}
                      dot={false}
                      activeDot={{ r: 3.5, strokeWidth: 1.5 }}
                      isAnimationActive={false}
                    />
                  )
                )}
              </LineChart>
            </ResponsiveContainer>
          </div>
        ) : (
          <div className="h-[132px] flex flex-col items-center justify-center text-center px-4 gap-1">
            <p className="text-xs font-medium text-slate-600">
              No gradient telemetry recorded yet
            </p>
            <p className="text-xs text-slate-500 max-w-md leading-relaxed">
              Press <strong className="font-semibold text-slate-700">Play</strong> or{' '}
              <strong className="font-semibold text-slate-700">Step +15</strong> to plot per-layer gradient norms{' '}
              <code className="font-mono text-[11px] bg-white px-1 py-0.5 rounded border border-slate-200">
                ‖∇L‖₂
              </code>
              . Try <strong className="font-semibold text-slate-700">Sigmoid</strong> vs{' '}
              <strong className="font-semibold text-slate-700">Tanh / ReLU</strong> on 3 hidden layers to observe vanishing gradients.
            </p>
          </div>
        )}
      </div>
    </div>
  );
};
