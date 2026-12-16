import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowLeft,
  ArrowRight,
  Box,
  Compass,
  Grid3x3,
  Layers,
  Pause,
  Play,
  RotateCcw,
  SkipForward,
  Spline,
} from 'lucide-react';
import { generateDataset } from '../nn/datasets';
import {
  trainEpoch,
  type ActivationId,
  type NetworkModel,
} from '../nn/network';
import {
  CAMERA_PRESETS_3D,
  DEFAULT_CAMERA_3D,
  type Camera3D,
} from '../nn/surface3d';
import {
  DEFAULT_BOWL_PARAMS,
  MATRIX_PRESETS,
  SPACE_CHAPTERS,
  buildBowlNetworkModel,
  createGridTrainingNetwork,
  determinant2D,
  evaluateBowlAccuracy,
  evaluateBowlPoint,
  evaluateLinearCut,
  evaluateWarpedCartesianGrid,
  getBowlNeurons,
  type BowlModelParams,
  type Matrix2x2,
  type Vec2,
  type WarpedCartesianGridSnapshot,
} from '../nn/spaceLesson';
import {
  buildManifoldFlowSequence,
  sampleManifoldFlow,
  type InterpolatedManifoldFrame,
  type ManifoldEasingMode,
  type ManifoldFlowSequence,
} from '../nn/manifoldFlow';
import { SpaceTransformationCanvas } from './SpaceTransformationCanvas';

export interface SpaceTransformationCourseProps {
  onOpenInVisualizer: (network: NetworkModel) => void;
}

const FOLD_ACTIVATIONS: { id: ActivationId; label: string; note: string }[] = [
  { id: 'relu', label: 'ReLU', note: 'Sharp paper crease: flat floor at 0, linear ramp above.' },
  { id: 'tanh', label: 'Tanh', note: 'Smooth rubber S-bend between −1 and +1.' },
  { id: 'sigmoid', label: 'Sigmoid', note: 'Smooth step between 0 and +1.' },
  { id: 'linear', label: 'Linear', note: 'No bend at all — stays a flat tilted plank.' },
];

export const SpaceTransformationCourse: React.FC<SpaceTransformationCourseProps> = ({
  onOpenInVisualizer,
}) => {
  const ringsData = useMemo(() => generateDataset('rings', 180, 0.025, 42), []);

  const [chapterIndex, setChapterIndex] = useState<number>(0);
  const chapter = SPACE_CHAPTERS[chapterIndex];

  // Chapter 1 state: Straight line cut & 3D gravity-well peek
  const [cutAngle, setCutAngle] = useState<number>(0.55);
  const [cutBias, setCutBias] = useState<number>(0.0);
  const [peek3D, setPeek3D] = useState<number>(0);

  // Chapter 2 state: 2x2 Matrix & Bias
  const [matrix, setMatrix] = useState<Matrix2x2>({ a: 1.0, b: 0.45, c: 0.1, d: 1.0 });
  const [biasVec, setBiasVec] = useState<Vec2>({ x: 0, y: 0 });
  const [matrixBlend, setMatrixBlend] = useState<number>(1);
  const [showMatrixPoints, setShowMatrixPoints] = useState<boolean>(true);

  // Chapter 3 state: Single neuron activation fold
  const [foldAngle, setFoldAngle] = useState<number>(0.6);
  const [foldBias, setFoldBias] = useState<number>(-0.35);
  const [foldActivation, setFoldActivation] = useState<ActivationId>('relu');
  const [foldStrength, setFoldStrength] = useState<number>(1);

  // Chapter 4, 5, 6 state: Analytical single-hidden-layer ReLU gravity well
  const [bowlParams, setBowlParams] = useState<BowlModelParams>(DEFAULT_BOWL_PARAMS);
  const [chapter4View, setChapter4View] = useState<'surface' | 'hidden3d'>('surface');
  const [showZeroSlice, setShowZeroSlice] = useState<boolean>(true);

  // Shared 3D camera
  const [camera, setCamera] = useState<Camera3D>(DEFAULT_CAMERA_3D);

  // Stage overlay mode: chapter lesson controls | live epoch grid | smooth hidden-layer manifold flow
  const [stageMode, setStageMode] = useState<'lesson' | 'epoch-grid' | 'manifold-flow'>('lesson');
  const animatedGridEnabled = stageMode === 'epoch-grid';
  const manifoldFlowEnabled = stageMode === 'manifold-flow';

  // Live Training Animated Cartesian Grid state (Epoch Grid mode)
  const [gridTrainingActive, setGridTrainingActive] = useState<boolean>(false);
  const [gridActivation, setGridActivation] = useState<ActivationId>('tanh');
  const [liveGridMorph, setLiveGridMorph] = useState<number>(1);
  const gridNetRef = useRef<NetworkModel>(createGridTrainingNetwork('tanh', 6, 2026));
  const initialGridSnap = useMemo(
    () => evaluateWarpedCartesianGrid(gridNetRef.current, ringsData, 9, 25, 1.0),
    [ringsData]
  );
  const [gridTransition, setGridTransition] = useState<{
    from: WarpedCartesianGridSnapshot;
    to: WarpedCartesianGridSnapshot;
    startTime: number;
    durationMs: number;
  }>(() => ({
    from: initialGridSnap,
    to: initialGridSnap,
    startTime: 0,
    durationMs: 0,
  }));
  const latestGridSnapRef = useRef<WarpedCartesianGridSnapshot>(initialGridSnap);
  latestGridSnapRef.current = gridTransition.to;

  // Smooth Hidden-Layer Manifold Flow state (Input -> Layer 1 -> Layer 2 -> Layer 3)
  const [manifoldActivation, setManifoldActivation] = useState<ActivationId>('tanh');
  const [manifoldProgress, setManifoldProgress] = useState<number>(0);
  const [manifoldPlaying, setManifoldPlaying] = useState<boolean>(false);
  const [manifoldSpeed, setManifoldSpeed] = useState<number>(1);
  const [manifoldLoopMode, setManifoldLoopMode] = useState<'ping-pong' | 'loop'>('ping-pong');
  const [manifoldEasing, setManifoldEasing] = useState<ManifoldEasingMode>('catmull-rom');
  const [manifoldShowTrails, setManifoldShowTrails] = useState<boolean>(true);
  const manifoldCacheRef = useRef<Partial<Record<ActivationId, ManifoldFlowSequence>>>({});
  const manifoldSequence = useMemo(() => {
    const cached = manifoldCacheRef.current[manifoldActivation];
    if (cached) return cached;
    const built = buildManifoldFlowSequence(
      ringsData,
      manifoldActivation,
      [6, 6, 4],
      140,
      2026,
      9,
      25,
      1.0
    );
    manifoldCacheRef.current[manifoldActivation] = built;
    return built;
  }, [ringsData, manifoldActivation]);

  const [manifoldTelemetry, setManifoldTelemetry] = useState<{
    stageLabel: string;
    bendIndex: number;
    separability: number;
  }>(() => {
    const f0 = sampleManifoldFlow(manifoldSequence, 0, 'catmull-rom');
    return {
      stageLabel: f0.stageLabel,
      bendIndex: f0.bendIndex,
      separability: f0.separability,
    };
  });

  // Sync HUD telemetry immediately whenever user manually scrubs or switches activation/easing
  useEffect(() => {
    if (manifoldPlaying) return;
    const f = sampleManifoldFlow(manifoldSequence, manifoldProgress, manifoldEasing);
    setManifoldTelemetry({
      stageLabel: f.stageLabel,
      bendIndex: f.bendIndex,
      separability: f.separability,
    });
  }, [manifoldSequence, manifoldProgress, manifoldEasing, manifoldPlaying]);

  const handleManifoldProgressSync = useCallback(
    (prog: number, frame: InterpolatedManifoldFrame) => {
      setManifoldProgress(prog);
      setManifoldTelemetry({
        stageLabel: frame.stageLabel,
        bendIndex: frame.bendIndex,
        separability: frame.separability,
      });
    },
    []
  );

  const resetGridTraining = useCallback(
    (nextAct: ActivationId, autoPlay = false) => {
      const freshNet = createGridTrainingNetwork(nextAct, 6, 2026);
      gridNetRef.current = freshNet;
      const snap = evaluateWarpedCartesianGrid(freshNet, ringsData, 9, 25, 1.0);
      latestGridSnapRef.current = snap;
      setGridTransition({
        from: snap,
        to: snap,
        startTime: performance.now(),
        durationMs: 0,
      });
      setGridTrainingActive(autoPlay);
    },
    [ringsData]
  );

  const stepGridEpochs = useCallback(
    (count: number, durationMs = 240) => {
      const prev = latestGridSnapRef.current;
      const net = gridNetRef.current;
      const lr = net.activation === 'relu' ? 0.035 : 0.055;
      for (let i = 0; i < count; i++) {
        trainEpoch(net, ringsData, lr);
      }
      const next = evaluateWarpedCartesianGrid(net, ringsData, 9, 25, 1.0);
      latestGridSnapRef.current = next;
      setGridTransition({
        from: prev,
        to: next,
        startTime: performance.now(),
        durationMs,
      });
      if (net.epoch >= 180) {
        setGridTrainingActive(false);
      }
    },
    [ringsData]
  );

  // Real-time paced training loop while Epoch Grid is playing
  useEffect(() => {
    if (!animatedGridEnabled || !gridTrainingActive) return;
    let rafId = 0;
    let lastBatch = 0;
    const batchIntervalMs = 220;

    const tick = (now: number) => {
      if (lastBatch === 0 || now - lastBatch >= batchIntervalMs) {
        lastBatch = now;
        stepGridEpochs(3, 210);
      }
      rafId = requestAnimationFrame(tick);
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [animatedGridEnabled, gridTrainingActive, stepGridEpochs]);

  const handleSelectStageMode = (nextMode: 'lesson' | 'epoch-grid' | 'manifold-flow') => {
    setStageMode(nextMode);
    if (nextMode === 'epoch-grid') {
      setManifoldPlaying(false);
      if (gridNetRef.current.epoch === 0) {
        setGridTrainingActive(true);
      }
    } else if (nextMode === 'manifold-flow') {
      setGridTrainingActive(false);
      setManifoldPlaying(true);
    } else {
      setGridTrainingActive(false);
      setManifoldPlaying(false);
    }
  };

  const handleSelectGridActivation = (act: ActivationId) => {
    setGridActivation(act);
    resetGridTraining(act, true);
  };

  const handleSelectManifoldActivation = (act: ActivationId) => {
    setManifoldActivation(act);
    setManifoldProgress(0);
    setManifoldPlaying(true);
  };

  const cutEval = useMemo(
    () => evaluateLinearCut(ringsData, cutAngle, cutBias),
    [ringsData, cutAngle, cutBias]
  );

  const det = useMemo(() => determinant2D(matrix), [matrix]);
  const bowlNeurons = useMemo(() => getBowlNeurons(bowlParams), [bowlParams]);

  // For Chapter 1 peek & Chapter 6 we always ensure full active mask for the chosen neuronCount
  const effectiveBowlParams: BowlModelParams = useMemo(() => {
    if (chapter.id === 'impossible-cut') {
      return {
        ...DEFAULT_BOWL_PARAMS,
        neuronCount: 6,
        activeMask: [true, true, true, true, true, true],
        outWeight: 1.45,
        outBias: -2.4,
        sigmoidSquash: 0,
      };
    }
    if (chapter.id === 'deep-bridge') {
      const count = bowlParams.neuronCount;
      const tunedOutWeight = count === 3 ? 2.6 : count === 4 ? 2.1 : 1.45;
      const tunedOutBias = count === 3 ? -2.55 : count === 4 ? -2.65 : -2.55;
      return {
        ...bowlParams,
        activeMask: Array.from({ length: count }, () => true),
        outWeight: tunedOutWeight,
        outBias: tunedOutBias,
      };
    }
    return bowlParams;
  }, [chapter.id, bowlParams]);

  const bowlAccuracy = useMemo(
    () => evaluateBowlAccuracy(ringsData, effectiveBowlParams),
    [ringsData, effectiveBowlParams]
  );

  const centerEval = useMemo(
    () => evaluateBowlPoint(0, 0, effectiveBowlParams),
    [effectiveBowlParams]
  );
  const rimEval = useMemo(
    () => evaluateBowlPoint(0.75, 0, effectiveBowlParams),
    [effectiveBowlParams]
  );

  const is3DStage =
    (chapter.id === 'impossible-cut' && peek3D >= 0.05) ||
    chapter.id === 'activation-fold' ||
    chapter.id === 'hidden-bowl' ||
    chapter.id === 'output-slice' ||
    chapter.id === 'deep-bridge';

  const handleSelectChapter = (idx: number) => {
    const clamped = Math.max(0, Math.min(SPACE_CHAPTERS.length - 1, idx));
    const targetId = SPACE_CHAPTERS[clamped].id;
    setChapterIndex(clamped);

    // Ensure clean pedagogical defaults when entering Chapter 4 or 5
    if (targetId === 'hidden-bowl') {
      setBowlParams((prev) => ({
        ...DEFAULT_BOWL_PARAMS,
        neuronCount: 3,
        activeMask:
          prev.neuronCount === 3 && prev.activeMask.length === 3
            ? prev.activeMask
            : [true, true, true],
        sigmoidSquash: 0,
      }));
    } else if (targetId === 'output-slice') {
      setBowlParams((prev) => ({
        ...DEFAULT_BOWL_PARAMS,
        neuronCount: 3,
        activeMask: [true, true, true],
        outWeight: prev.outWeight,
        outBias: prev.outBias,
        sigmoidSquash: prev.sigmoidSquash,
      }));
    }
  };

  const handleToggleBowlNeuron = (idx: number) => {
    setBowlParams((prev) => {
      const nextMask = prev.activeMask.slice(0, 3);
      while (nextMask.length < 3) nextMask.push(true);
      nextMask[idx] = !nextMask[idx];
      return { ...prev, neuronCount: 3, activeMask: nextMask };
    });
  };

  const handleSetActiveNeuronCount = (activeCount: number) => {
    setBowlParams((prev) => ({
      ...prev,
      neuronCount: 3,
      activeMask: [activeCount >= 1, activeCount >= 2, activeCount >= 3],
    }));
  };

  const handleResetChapter = () => {
    if (chapter.id === 'impossible-cut') {
      setCutAngle(0.55);
      setCutBias(0);
      setPeek3D(0);
    } else if (chapter.id === 'matrix-transform') {
      setMatrix({ a: 1.0, b: 0.45, c: 0.1, d: 1.0 });
      setBiasVec({ x: 0, y: 0 });
      setMatrixBlend(1);
    } else if (chapter.id === 'activation-fold') {
      setFoldAngle(0.6);
      setFoldBias(-0.35);
      setFoldActivation('relu');
      setFoldStrength(1);
    } else {
      setBowlParams(DEFAULT_BOWL_PARAMS);
      setChapter4View('surface');
      setShowZeroSlice(true);
    }
    setCamera(DEFAULT_CAMERA_3D);
  };

  const handleLaunchVisualizer = () => {
    const net = buildBowlNetworkModel(effectiveBowlParams);
    onOpenInVisualizer(net);
  };

  const activeCountCh4 = bowlParams.activeMask.slice(0, 3).filter(Boolean).length;

  return (
    <section
      aria-label="Space Transformation Interactive Course"
      data-testid="space-transformation-course"
      data-chapter-id={chapter.id}
      className="flex flex-col gap-4 pb-8"
    >
      {/* Course Header + Chapter Progress Bar */}
      <div className="flex flex-col gap-3">
        <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-3">
          <div className="max-w-2xl">
            <h1 className="text-xl sm:text-2xl font-bold tracking-tight text-slate-900 text-balance">
              Space Transformation: How Networks Fold Flat Geometry Into a Bowl
            </h1>
            <p className="text-sm text-slate-600 mt-1 leading-relaxed">
              A step-by-step interactive lab tracing Concentric Rings from a single impossible cut, through matrix multiplication and ReLU creases, to a 3D gravity well sliced cleanly at z = 0.
            </p>
          </div>
          <div className="flex items-center gap-3 text-xs font-mono tabular-nums text-slate-500 shrink-0">
            <span>
              Chapter {chapterIndex + 1} / {SPACE_CHAPTERS.length}
            </span>
            <span aria-hidden="true">·</span>
            <button
              type="button"
              onClick={handleResetChapter}
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 font-sans font-medium text-slate-700 bg-white border border-slate-200 rounded-lg hover:bg-slate-50 transition-colors cursor-pointer whitespace-nowrap"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              <span>Reset Step</span>
            </button>
          </div>
        </div>

        {/* Clean Segmented Chapter Navigation Strip */}
        <nav
          aria-label="Course chapters"
          className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2"
        >
          {SPACE_CHAPTERS.map((ch, idx) => {
            const isActive = idx === chapterIndex;
            const isPast = idx < chapterIndex;
            return (
              <button
                key={ch.id}
                type="button"
                onClick={() => handleSelectChapter(idx)}
                aria-current={isActive ? 'step' : undefined}
                className={`text-left px-3 py-2.5 rounded-xl border transition-colors cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-600 ${
                  isActive
                    ? 'bg-slate-900 border-slate-900 text-white'
                    : isPast
                      ? 'bg-white border-slate-200 text-slate-800 hover:border-slate-300'
                      : 'bg-white/70 border-slate-200 text-slate-600 hover:bg-white hover:text-slate-900'
                }`}
              >
                <div
                  className={`text-[11px] font-mono tabular-nums ${
                    isActive ? 'text-sky-300' : 'text-slate-400'
                  }`}
                >
                  {ch.number}
                </div>
                <div className="text-xs font-semibold truncate mt-0.5">
                  {ch.shortTitle}
                </div>
              </button>
            );
          })}
        </nav>
      </div>

      {/* Main Two-Zone Interactive Sandbox Layout (62% Stage / 38% Concept & Control Deck) */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left Zone: Live Interactive 2D/3D Canvas Stage */}
        <div className="lg:col-span-7 xl:col-span-8 flex flex-col gap-2.5">
          {/* Compact Stage Toolbar: Contextual Live Readout + Stage Mode Selector + 3D Camera Presets */}
          <div className="px-3.5 py-2 rounded-xl border border-slate-200 bg-white flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-2.5 text-xs font-mono tabular-nums text-slate-700">
              {manifoldFlowEnabled ? (
                <>
                  <span>
                    Stage{' '}
                    <strong className="text-slate-900" data-testid="manifold-flow-stage">
                      {manifoldTelemetry.stageLabel}
                    </strong>
                  </span>
                  <span className="text-slate-300" aria-hidden="true">·</span>
                  <span>
                    Bend{' '}
                    <strong
                      data-testid="manifold-flow-bend"
                      className={
                        manifoldTelemetry.bendIndex > 0.04
                          ? 'text-amber-700'
                          : 'text-slate-600'
                      }
                    >
                      {manifoldTelemetry.bendIndex.toFixed(2)}
                    </strong>
                  </span>
                  <span className="text-slate-300" aria-hidden="true">·</span>
                  <span>
                    Separable{' '}
                    <strong
                      data-testid="manifold-flow-sep"
                      className={
                        manifoldTelemetry.separability >= 0.9
                          ? 'text-emerald-700'
                          : 'text-sky-700'
                      }
                    >
                      {Math.round(manifoldTelemetry.separability * 100)}%
                    </strong>
                  </span>
                </>
              ) : animatedGridEnabled ? (
                <>
                  <span>
                    Epoch{' '}
                    <strong className="text-slate-900" data-testid="animated-grid-epoch">
                      {gridTransition.to.epoch}
                    </strong>
                  </span>
                  <span className="text-slate-300" aria-hidden="true">·</span>
                  <span>
                    Accuracy{' '}
                    <strong
                      className={
                        gridTransition.to.accuracy >= 0.92
                          ? 'text-emerald-700'
                          : 'text-sky-700'
                      }
                    >
                      {Math.round(gridTransition.to.accuracy * 100)}%
                    </strong>
                  </span>
                  <span className="text-slate-300" aria-hidden="true">·</span>
                  <span>
                    Bend{' '}
                    <strong
                      data-testid="animated-grid-bend"
                      className={
                        gridTransition.to.bendIndex > 0.04
                          ? 'text-amber-700'
                          : 'text-slate-600'
                      }
                    >
                      {gridTransition.to.bendIndex.toFixed(2)}
                    </strong>
                  </span>
                </>
              ) : (
                <>
                  {chapter.id === 'impossible-cut' && (
                    <>
                      <span>
                        Mode:{' '}
                        <strong className="text-slate-900">
                          {peek3D < 0.05 ? 'Flat 2D Line' : '3D Gravity Well'}
                        </strong>
                      </span>
                      <span className="text-slate-300" aria-hidden="true">·</span>
                      <span>
                        Accuracy:{' '}
                        <strong
                          className={
                            peek3D < 0.05 ? 'text-amber-700' : 'text-emerald-700'
                          }
                        >
                          {peek3D < 0.05
                            ? `${Math.round(cutEval.accuracy * 100)}%`
                            : `${Math.round(bowlAccuracy.accuracy * 100)}%`}
                        </strong>
                      </span>
                    </>
                  )}

                  {chapter.id === 'matrix-transform' && (
                    <>
                      <span>
                        det(W) ={' '}
                        <strong
                          className={
                            Math.abs(det) < 0.08
                              ? 'text-red-600'
                              : det < 0
                                ? 'text-amber-700'
                                : 'text-sky-700'
                          }
                        >
                          {det.toFixed(2)}
                        </strong>
                      </span>
                      <span className="text-slate-300" aria-hidden="true">·</span>
                      <span className="font-sans text-slate-600">
                        {Math.abs(det) < 0.08
                          ? 'Space collapsed to 1D'
                          : det < 0
                            ? 'Orientation flipped'
                            : `Area scaled ${Math.abs(det).toFixed(2)}×`}
                      </span>
                    </>
                  )}

                  {chapter.id === 'activation-fold' && (
                    <>
                      <span>
                        Activation:{' '}
                        <strong className="text-slate-900 uppercase">
                          {foldActivation}
                        </strong>
                      </span>
                      <span className="text-slate-300" aria-hidden="true">·</span>
                      <span>
                        Fold:{' '}
                        <strong className="text-sky-700">
                          {Math.round(foldStrength * 100)}%
                        </strong>
                      </span>
                    </>
                  )}

                  {chapter.id === 'hidden-bowl' && (
                    <>
                      <span>
                        Active Ramps:{' '}
                        <strong className="text-slate-900">{activeCountCh4} / 3</strong>
                      </span>
                      <span className="text-slate-300" aria-hidden="true">·</span>
                      <span className="font-sans text-slate-600">
                        {activeCountCh4 === 3
                          ? 'Enclosed valley formed'
                          : activeCountCh4 === 2
                            ? 'Open V-trough (1 side still open)'
                            : activeCountCh4 === 1
                              ? 'Single half-plane ramp'
                              : 'Flat zero floor'}
                      </span>
                    </>
                  )}

                  {(chapter.id === 'output-slice' || chapter.id === 'deep-bridge') && (
                    <>
                      <span>
                        Core z(0,0):{' '}
                        <strong className="text-sky-700">
                          {centerEval.logit.toFixed(2)}
                        </strong>
                      </span>
                      <span className="text-slate-300" aria-hidden="true">·</span>
                      <span>
                        Rim z(0.75,0):{' '}
                        <strong className="text-amber-700">
                          {rimEval.logit >= 0 ? '+' : ''}
                          {rimEval.logit.toFixed(2)}
                        </strong>
                      </span>
                      <span className="text-slate-300" aria-hidden="true">·</span>
                      <span>
                        Accuracy:{' '}
                        <strong
                          className={
                            bowlAccuracy.accuracy >= 0.95
                              ? 'text-emerald-700'
                              : 'text-amber-700'
                          }
                        >
                          {Math.round(bowlAccuracy.accuracy * 100)}%
                        </strong>
                      </span>
                    </>
                  )}
                </>
              )}
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <div
                role="group"
                aria-label="Stage visualization mode"
                className="inline-flex items-center gap-0.5 p-0.5 bg-slate-100 rounded-lg border border-slate-200/80"
              >
                <button
                  type="button"
                  onClick={() => handleSelectStageMode('lesson')}
                  aria-pressed={stageMode === 'lesson'}
                  data-testid="lesson-mode-toggle"
                  className={`px-2.5 py-1 text-xs font-medium rounded-md transition-colors cursor-pointer whitespace-nowrap ${
                    stageMode === 'lesson'
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  Lesson
                </button>
                <button
                  type="button"
                  onClick={() =>
                    handleSelectStageMode(stageMode === 'epoch-grid' ? 'lesson' : 'epoch-grid')
                  }
                  aria-pressed={animatedGridEnabled}
                  data-testid="animated-grid-toggle"
                  className={`inline-flex items-center gap-1 px-2.5 py-1 text-xs font-medium rounded-md transition-colors cursor-pointer whitespace-nowrap ${
                    animatedGridEnabled
                      ? 'bg-sky-600 text-white'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  <Grid3x3 className="w-3.5 h-3.5" />
                  <span>Epoch Grid</span>
                </button>
                <button
                  type="button"
                  onClick={() =>
                    handleSelectStageMode(
                      stageMode === 'manifold-flow' ? 'lesson' : 'manifold-flow'
                    )
                  }
                  aria-pressed={manifoldFlowEnabled}
                  data-testid="manifold-flow-toggle"
                  className={`inline-flex items-center gap-1 px-2.5 py-1 text-xs font-medium rounded-md transition-colors cursor-pointer whitespace-nowrap ${
                    manifoldFlowEnabled
                      ? 'bg-slate-900 text-white'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  <Spline className="w-3.5 h-3.5" />
                  <span>Manifold Flow</span>
                </button>
              </div>

              {is3DStage && (
                <div
                  role="group"
                  aria-label="3D camera presets"
                  className="inline-flex items-center gap-1 p-0.5 bg-slate-100 rounded-lg"
                >
                  {CAMERA_PRESETS_3D.map((preset) => (
                    <button
                      key={preset.id}
                      type="button"
                      onClick={() => setCamera(preset.camera)}
                      className="px-2 py-1 text-[11px] font-medium text-slate-600 hover:text-slate-900 hover:bg-white rounded-md transition-colors cursor-pointer whitespace-nowrap"
                    >
                      {preset.label}
                    </button>
                  ))}
                </div>
              )}
            </div>
          </div>

          {/* Smooth Hidden-Layer Manifold Flow Control Strip */}
          {manifoldFlowEnabled && (
            <div
              data-testid="manifold-flow-controls"
              className="px-4 py-2.5 rounded-xl border border-slate-200 bg-slate-50/90 flex flex-col gap-2.5"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => setManifoldPlaying((p) => !p)}
                    className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-semibold rounded-lg transition-colors cursor-pointer whitespace-nowrap ${
                      manifoldPlaying
                        ? 'bg-slate-900 text-white hover:bg-slate-800'
                        : 'bg-sky-600 text-white hover:bg-sky-700'
                    }`}
                  >
                    {manifoldPlaying ? (
                      <>
                        <Pause className="w-3.5 h-3.5" />
                        <span>Pause</span>
                      </>
                    ) : (
                      <>
                        <Play className="w-3.5 h-3.5" />
                        <span>Play Flow</span>
                      </>
                    )}
                  </button>

                  <button
                    type="button"
                    onClick={() => {
                      setManifoldPlaying(false);
                      setManifoldProgress(0);
                    }}
                    aria-label="Reset manifold interpolation to Input Space"
                    className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-200 hover:bg-slate-50 rounded-lg transition-colors cursor-pointer whitespace-nowrap"
                  >
                    <RotateCcw className="w-3.5 h-3.5" />
                    <span>Input</span>
                  </button>
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  <div
                    role="group"
                    aria-label="Manifold flow network activation"
                    className="inline-flex items-center gap-0.5 p-0.5 bg-white border border-slate-200 rounded-lg"
                  >
                    {(['tanh', 'relu', 'linear'] as ActivationId[]).map((act) => {
                      const active = act === manifoldActivation;
                      return (
                        <button
                          key={act}
                          type="button"
                          onClick={() => handleSelectManifoldActivation(act)}
                          aria-pressed={active}
                          className={`px-2 py-1 text-[11px] font-medium rounded-md transition-colors cursor-pointer whitespace-nowrap ${
                            active
                              ? 'bg-slate-900 text-white'
                              : 'text-slate-600 hover:text-slate-900'
                          }`}
                        >
                          {act === 'tanh' ? 'Tanh' : act === 'relu' ? 'ReLU' : 'Linear'}
                        </button>
                      );
                    })}
                  </div>

                  <div
                    role="group"
                    aria-label="Manifold flow interpolation curve"
                    className="inline-flex items-center gap-0.5 p-0.5 bg-white border border-slate-200 rounded-lg"
                  >
                    {(
                      [
                        { id: 'catmull-rom', label: 'Spline' },
                        { id: 'smoothstep', label: 'Smooth' },
                      ] as const
                    ).map((opt) => {
                      const active = opt.id === manifoldEasing;
                      return (
                        <button
                          key={opt.id}
                          type="button"
                          onClick={() => setManifoldEasing(opt.id)}
                          aria-pressed={active}
                          className={`px-2 py-1 text-[11px] font-medium rounded-md transition-colors cursor-pointer whitespace-nowrap ${
                            active
                              ? 'bg-sky-600 text-white'
                              : 'text-slate-600 hover:text-slate-900'
                          }`}
                        >
                          {opt.label}
                        </button>
                      );
                    })}
                  </div>

                  <div
                    role="group"
                    aria-label="Playback speed"
                    className="inline-flex items-center gap-0.5 p-0.5 bg-white border border-slate-200 rounded-lg"
                  >
                    {[0.5, 1, 1.5].map((spd) => {
                      const active = manifoldSpeed === spd;
                      return (
                        <button
                          key={spd}
                          type="button"
                          onClick={() => setManifoldSpeed(spd)}
                          aria-pressed={active}
                          className={`px-1.5 py-1 text-[11px] font-mono tabular-nums rounded-md transition-colors cursor-pointer whitespace-nowrap ${
                            active
                              ? 'bg-slate-900 text-white'
                              : 'text-slate-600 hover:text-slate-900'
                          }`}
                        >
                          {spd}×
                        </button>
                      );
                    })}
                  </div>

                  {!is3DStage && (
                    <button
                      type="button"
                      onClick={() => setManifoldShowTrails((v) => !v)}
                      aria-pressed={manifoldShowTrails}
                      className={`px-2 py-1 text-[11px] font-medium rounded-lg border transition-colors cursor-pointer whitespace-nowrap ${
                        manifoldShowTrails
                          ? 'bg-sky-50 border-sky-300 text-sky-800'
                          : 'bg-white border-slate-200 text-slate-600 hover:text-slate-900'
                      }`}
                    >
                      Trails
                    </button>
                  )}

                  <button
                    type="button"
                    onClick={() =>
                      setManifoldLoopMode((m) => (m === 'ping-pong' ? 'loop' : 'ping-pong'))
                    }
                    aria-label="Toggle loop mode"
                    className="px-2 py-1 text-[11px] font-medium rounded-lg border border-slate-200 bg-white text-slate-600 hover:text-slate-900 transition-colors cursor-pointer whitespace-nowrap"
                  >
                    {manifoldLoopMode === 'ping-pong' ? 'Ping-Pong' : 'Loop'}
                  </button>
                </div>
              </div>

              {/* Continuous Hidden-Layer Scrubber & Clickable Manifold Stops */}
              <div className="flex flex-col gap-1.5">
                <input
                  type="range"
                  min={0}
                  max={manifoldSequence.keyframes.length - 1}
                  step={0.01}
                  value={manifoldProgress}
                  aria-label="Hidden layer manifold interpolation progress"
                  onChange={(e) => {
                    setManifoldPlaying(false);
                    setManifoldProgress(parseFloat(e.target.value));
                  }}
                  className="lab-slider w-full"
                />
                <div className="grid grid-cols-4 gap-1.5">
                  {manifoldSequence.keyframes.map((kf, idx) => {
                    const isNearest = Math.round(manifoldProgress) === idx;
                    return (
                      <button
                        key={kf.id}
                        type="button"
                        onClick={() => {
                          setManifoldPlaying(false);
                          setManifoldProgress(idx);
                        }}
                        aria-current={isNearest ? 'step' : undefined}
                        className={`px-2 py-1 rounded-md text-xs font-medium flex items-center justify-between gap-1 border transition-colors cursor-pointer ${
                          isNearest
                            ? 'bg-white border-sky-400 text-slate-900 shadow-2xs'
                            : 'bg-white/60 border-slate-200/80 text-slate-600 hover:bg-white hover:text-slate-900'
                        }`}
                      >
                        <span className="truncate">{kf.label}</span>
                        <span className="text-[10px] font-mono tabular-nums text-slate-400 shrink-0">
                          {kf.width}D
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>
            </div>
          )}

          {/* Live Training Strip (shown when Epoch Grid is enabled) */}
          {animatedGridEnabled && (
            <div
              data-testid="animated-grid-controls"
              className="px-4 py-2 rounded-xl border border-sky-200 bg-sky-50/50 flex flex-wrap items-center justify-between gap-2.5"
            >
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => setGridTrainingActive((v) => !v)}
                  className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-semibold rounded-lg transition-colors cursor-pointer whitespace-nowrap ${
                    gridTrainingActive
                      ? 'bg-slate-900 text-white hover:bg-slate-800'
                      : 'bg-sky-600 text-white hover:bg-sky-700'
                  }`}
                >
                  {gridTrainingActive ? (
                    <>
                      <Pause className="w-3.5 h-3.5" />
                      <span>Pause</span>
                    </>
                  ) : (
                    <>
                      <Play className="w-3.5 h-3.5" />
                      <span>Train Grid</span>
                    </>
                  )}
                </button>

                <button
                  type="button"
                  onClick={() => {
                    setGridTrainingActive(false);
                    stepGridEpochs(10, 320);
                  }}
                  className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-200 hover:bg-slate-50 rounded-lg transition-colors cursor-pointer whitespace-nowrap"
                >
                  <SkipForward className="w-3.5 h-3.5" />
                  <span>Step +10</span>
                </button>

                <button
                  type="button"
                  onClick={() => resetGridTraining(gridActivation, false)}
                  aria-label="Reset animated grid training to epoch 0"
                  className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-200 hover:bg-slate-50 rounded-lg transition-colors cursor-pointer whitespace-nowrap"
                >
                  <RotateCcw className="w-3.5 h-3.5" />
                  <span>Reset</span>
                </button>
              </div>

              <div className="flex flex-wrap items-center gap-3">
                <div
                  role="group"
                  aria-label="Animated grid network activation"
                  className="inline-flex items-center gap-1 p-0.5 bg-white border border-slate-200 rounded-lg"
                >
                  {(['tanh', 'relu', 'linear'] as ActivationId[]).map((act) => {
                    const active = act === gridActivation;
                    return (
                      <button
                        key={act}
                        type="button"
                        onClick={() => handleSelectGridActivation(act)}
                        aria-pressed={active}
                        className={`px-2 py-1 text-[11px] font-medium rounded-md transition-colors cursor-pointer whitespace-nowrap ${
                          active
                            ? 'bg-slate-900 text-white'
                            : 'text-slate-600 hover:text-slate-900'
                        }`}
                      >
                        {act === 'tanh' ? 'Tanh' : act === 'relu' ? 'ReLU' : 'Linear'}
                      </button>
                    );
                  })}
                </div>

                <label className="flex items-center gap-2 text-xs text-slate-700">
                  <span className="font-medium whitespace-nowrap">Warp</span>
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.02}
                    value={liveGridMorph}
                    aria-label="Cartesian grid warp intensity"
                    onChange={(e) => setLiveGridMorph(parseFloat(e.target.value))}
                    className="lab-slider w-20 sm:w-24"
                  />
                  <span className="font-mono tabular-nums text-[11px] text-slate-500 w-8 text-right">
                    {Math.round(liveGridMorph * 100)}%
                  </span>
                </label>
              </div>
            </div>
          )}

          <SpaceTransformationCanvas
            chapterId={chapter.id}
            ringsData={ringsData}
            cutAngle={cutAngle}
            cutBias={cutBias}
            peek3D={peek3D}
            onChangeCut={(a, b) => {
              setCutAngle(a);
              setCutBias(b);
            }}
            matrix={matrix}
            biasVec={biasVec}
            matrixBlend={matrixBlend}
            showMatrixPoints={showMatrixPoints}
            onChangeMatrix={setMatrix}
            foldAngle={foldAngle}
            foldBias={foldBias}
            foldActivation={foldActivation}
            foldStrength={foldStrength}
            bowlParams={effectiveBowlParams}
            chapter4View={chapter4View}
            showZeroSlice={showZeroSlice}
            animatedGridEnabled={animatedGridEnabled}
            liveGridFrom={gridTransition.from}
            liveGridTo={gridTransition.to}
            liveGridTransitionStart={gridTransition.startTime}
            liveGridTransitionMs={gridTransition.durationMs}
            liveGridMorph={liveGridMorph}
            manifoldFlowEnabled={manifoldFlowEnabled}
            manifoldSequence={manifoldSequence}
            manifoldProgress={manifoldProgress}
            manifoldPlaying={manifoldPlaying}
            manifoldSpeed={manifoldSpeed}
            manifoldLoopMode={manifoldLoopMode}
            manifoldEasing={manifoldEasing}
            manifoldShowTrails={manifoldShowTrails}
            onManifoldProgressSync={handleManifoldProgressSync}
            camera={camera}
            onChangeCamera={setCamera}
          />
        </div>

        {/* Right Zone: Narrative & Interactive Control Deck */}
        <aside className="lg:col-span-5 xl:col-span-4 rounded-xl border border-slate-200 bg-white p-5 flex flex-col gap-5">
          {/* Chapter Title & Concise Explanation */}
          <div>
            <p className="text-xs font-medium text-sky-700">{chapter.kicker}</p>
            <h2 className="text-lg font-bold tracking-tight text-slate-900 mt-1 text-balance">
              {chapter.title}
            </h2>
            <p className="text-sm text-slate-600 mt-2 leading-relaxed">
              {chapter.summary}
            </p>
          </div>

          <hr className="border-slate-100" />

          {stageMode !== 'lesson' && (
            <div className="px-3 py-2 rounded-lg bg-sky-50 border border-sky-200/80 flex items-center justify-between gap-2 text-xs text-sky-900">
              <span>
                {manifoldFlowEnabled
                  ? 'Manifold Flow is driving the stage.'
                  : 'Epoch Grid training is driving the stage.'}
              </span>
              <button
                type="button"
                onClick={() => handleSelectStageMode('lesson')}
                className="font-semibold text-sky-700 hover:text-sky-900 underline underline-offset-2 cursor-pointer whitespace-nowrap"
              >
                Use chapter sliders
              </button>
            </div>
          )}

          {/* === CHAPTER 1 CONTROLS === */}
          {chapter.id === 'impossible-cut' && (
            <div className="flex flex-col gap-4">
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-semibold text-slate-800">
                  View Mode
                </span>
                <div
                  role="group"
                  aria-label="Chapter 1 view mode"
                  className="inline-flex items-center gap-1 p-1 bg-slate-100 rounded-lg"
                >
                  <button
                    type="button"
                    onClick={() => setPeek3D(0)}
                    aria-pressed={peek3D < 0.05}
                    className={`px-3 py-1 text-xs font-medium rounded-md transition-colors cursor-pointer whitespace-nowrap ${
                      peek3D < 0.05
                        ? 'bg-white text-slate-900 shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    2D Straight Cut
                  </button>
                  <button
                    type="button"
                    onClick={() => setPeek3D(1)}
                    aria-pressed={peek3D >= 0.05}
                    className={`px-3 py-1 text-xs font-medium rounded-md transition-colors cursor-pointer whitespace-nowrap ${
                      peek3D >= 0.05
                        ? 'bg-white text-sky-700 shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    Peek 3D Gravity Well
                  </button>
                </div>
              </div>

              {peek3D < 0.05 ? (
                <>
                  <label className="flex flex-col gap-1.5 text-xs">
                    <span className="flex justify-between text-slate-700 font-medium">
                      <span>Cut Angle (θ)</span>
                      <span className="font-mono tabular-nums text-slate-500">
                        {Math.round((cutAngle * 180) / Math.PI)}°
                      </span>
                    </span>
                    <input
                      type="range"
                      min={-Math.PI}
                      max={Math.PI}
                      step={0.05}
                      value={cutAngle}
                      onChange={(e) => setCutAngle(parseFloat(e.target.value))}
                      className="lab-slider w-full"
                    />
                  </label>

                  <label className="flex flex-col gap-1.5 text-xs">
                    <span className="flex justify-between text-slate-700 font-medium">
                      <span>Line Offset (b)</span>
                      <span className="font-mono tabular-nums text-slate-500">
                        {cutBias >= 0 ? '+' : ''}
                        {cutBias.toFixed(2)}
                      </span>
                    </span>
                    <input
                      type="range"
                      min={-0.95}
                      max={0.95}
                      step={0.02}
                      value={cutBias}
                      onChange={(e) => setCutBias(parseFloat(e.target.value))}
                      className="lab-slider w-full"
                    />
                  </label>

                  <div className="font-mono text-xs bg-slate-50 border border-slate-200 rounded-lg px-3 py-2 text-slate-700 tabular-nums">
                    {cutEval.w1.toFixed(2)}·x₁ {cutEval.w2 >= 0 ? '+' : '−'}{' '}
                    {Math.abs(cutEval.w2).toFixed(2)}·x₂{' '}
                    {cutBias >= 0 ? '+' : '−'} {Math.abs(cutBias).toFixed(2)} = 0
                  </div>
                </>
              ) : (
                <label className="flex flex-col gap-1.5 text-xs">
                  <span className="flex justify-between text-slate-700 font-medium">
                    <span>Gravity-Well Depth</span>
                    <span className="font-mono tabular-nums text-slate-500">
                      {Math.round(peek3D * 100)}%
                    </span>
                  </span>
                  <input
                    type="range"
                    min={0.1}
                    max={1}
                    step={0.05}
                    value={peek3D}
                    onChange={(e) => setPeek3D(parseFloat(e.target.value))}
                    className="lab-slider w-full"
                  />
                </label>
              )}
            </div>
          )}

          {/* === CHAPTER 2 CONTROLS: LIVE 2x2 MATRIX === */}
          {chapter.id === 'matrix-transform' && (
            <div className="flex flex-col gap-4">
              {/* Preset Buttons */}
              <div className="flex flex-wrap gap-1.5">
                {MATRIX_PRESETS.map((p) => (
                  <button
                    key={p.id}
                    type="button"
                    onClick={() => {
                      setMatrix(p.matrix);
                      setBiasVec(p.bias);
                      setMatrixBlend(1);
                    }}
                    className="px-2.5 py-1.5 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200/80 rounded-lg transition-colors cursor-pointer whitespace-nowrap"
                  >
                    {p.label}
                  </button>
                ))}
              </div>

              {/* Editable 2x2 Matrix Display */}
              <div className="rounded-lg border border-slate-200 bg-slate-50/70 p-3">
                <div className="flex items-center justify-between text-[11px] text-slate-500 mb-2">
                  <span className="font-mono font-semibold text-slate-700">
                    x&apos; = W · x + b
                  </span>
                  <span>
                    <span className="text-sky-700 font-mono font-semibold">Col 1 = î</span>
                    {' · '}
                    <span className="text-amber-700 font-mono font-semibold">Col 2 = ĵ</span>
                  </span>
                </div>

                <div className="grid grid-cols-2 gap-2.5">
                  <label className="flex flex-col gap-1 text-xs">
                    <span className="flex justify-between font-mono text-sky-700">
                      <span>w₁₁ (îₓ)</span>
                      <span className="tabular-nums">{matrix.a.toFixed(2)}</span>
                    </span>
                    <input
                      type="range"
                      min={-1.6}
                      max={1.6}
                      step={0.05}
                      value={matrix.a}
                      onChange={(e) =>
                        setMatrix((m) => ({ ...m, a: parseFloat(e.target.value) }))
                      }
                      className="lab-slider w-full"
                    />
                  </label>

                  <label className="flex flex-col gap-1 text-xs">
                    <span className="flex justify-between font-mono text-amber-700">
                      <span>w₁₂ (ĵₓ)</span>
                      <span className="tabular-nums">{matrix.b.toFixed(2)}</span>
                    </span>
                    <input
                      type="range"
                      min={-1.6}
                      max={1.6}
                      step={0.05}
                      value={matrix.b}
                      onChange={(e) =>
                        setMatrix((m) => ({ ...m, b: parseFloat(e.target.value) }))
                      }
                      className="lab-slider w-full"
                    />
                  </label>

                  <label className="flex flex-col gap-1 text-xs">
                    <span className="flex justify-between font-mono text-sky-700">
                      <span>w₂₁ (îᵧ)</span>
                      <span className="tabular-nums">{matrix.c.toFixed(2)}</span>
                    </span>
                    <input
                      type="range"
                      min={-1.6}
                      max={1.6}
                      step={0.05}
                      value={matrix.c}
                      onChange={(e) =>
                        setMatrix((m) => ({ ...m, c: parseFloat(e.target.value) }))
                      }
                      className="lab-slider w-full"
                    />
                  </label>

                  <label className="flex flex-col gap-1 text-xs">
                    <span className="flex justify-between font-mono text-amber-700">
                      <span>w₂₂ (ĵᵧ)</span>
                      <span className="tabular-nums">{matrix.d.toFixed(2)}</span>
                    </span>
                    <input
                      type="range"
                      min={-1.6}
                      max={1.6}
                      step={0.05}
                      value={matrix.d}
                      onChange={(e) =>
                        setMatrix((m) => ({ ...m, d: parseFloat(e.target.value) }))
                      }
                      className="lab-slider w-full"
                    />
                  </label>
                </div>

                {/* Bias shift sliders */}
                <div className="grid grid-cols-2 gap-2.5 mt-3 pt-3 border-t border-slate-200/80">
                  <label className="flex flex-col gap-1 text-xs">
                    <span className="flex justify-between font-mono text-slate-600">
                      <span>Bias b₁</span>
                      <span className="tabular-nums">{biasVec.x.toFixed(2)}</span>
                    </span>
                    <input
                      type="range"
                      min={-0.8}
                      max={0.8}
                      step={0.05}
                      value={biasVec.x}
                      onChange={(e) =>
                        setBiasVec((v) => ({ ...v, x: parseFloat(e.target.value) }))
                      }
                      className="lab-slider w-full"
                    />
                  </label>

                  <label className="flex flex-col gap-1 text-xs">
                    <span className="flex justify-between font-mono text-slate-600">
                      <span>Bias b₂</span>
                      <span className="tabular-nums">{biasVec.y.toFixed(2)}</span>
                    </span>
                    <input
                      type="range"
                      min={-0.8}
                      max={0.8}
                      step={0.05}
                      value={biasVec.y}
                      onChange={(e) =>
                        setBiasVec((v) => ({ ...v, y: parseFloat(e.target.value) }))
                      }
                      className="lab-slider w-full"
                    />
                  </label>
                </div>
              </div>

              <label className="flex flex-col gap-1.5 text-xs">
                <span className="flex justify-between text-slate-700 font-medium">
                  <span>Interpolate Transform (Original → W·x + b)</span>
                  <span className="font-mono tabular-nums text-slate-500">
                    {Math.round(matrixBlend * 100)}%
                  </span>
                </span>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.02}
                  value={matrixBlend}
                  onChange={(e) => setMatrixBlend(parseFloat(e.target.value))}
                  className="lab-slider w-full"
                />
              </label>

              <label className="inline-flex items-center gap-2 text-xs text-slate-700 cursor-pointer select-none">
                <input
                  type="checkbox"
                  checked={showMatrixPoints}
                  onChange={(e) => setShowMatrixPoints(e.target.checked)}
                  className="rounded border-slate-300 text-sky-600 focus:ring-sky-600"
                />
                <span>Overlay Concentric Rings points on warped grid</span>
              </label>
            </div>
          )}

          {/* === CHAPTER 3 CONTROLS: SINGLE NEURON FOLD === */}
          {chapter.id === 'activation-fold' && (
            <div className="flex flex-col gap-4">
              <div>
                <span className="text-xs font-semibold text-slate-800 block mb-1.5">
                  Activation Function (The Bend)
                </span>
                <div
                  role="group"
                  aria-label="Chapter 3 activation function"
                  className="grid grid-cols-4 gap-1 p-1 bg-slate-100 rounded-lg"
                >
                  {FOLD_ACTIVATIONS.map((act) => {
                    const active = act.id === foldActivation;
                    return (
                      <button
                        key={act.id}
                        type="button"
                        onClick={() => setFoldActivation(act.id)}
                        aria-pressed={active}
                        className={`px-2 py-1.5 text-xs font-medium rounded-md transition-colors cursor-pointer whitespace-nowrap ${
                          active
                            ? 'bg-white text-sky-700 shadow-xs'
                            : 'text-slate-600 hover:text-slate-900'
                        }`}
                      >
                        {act.label}
                      </button>
                    );
                  })}
                </div>
                <p className="text-xs text-slate-500 mt-1.5">
                  {FOLD_ACTIVATIONS.find((a) => a.id === foldActivation)?.note}
                </p>
              </div>

              <label className="flex flex-col gap-1.5 text-xs">
                <span className="flex justify-between text-slate-700 font-medium">
                  <span>Fold Strength (Flat Plank → Activated Sheet)</span>
                  <span className="font-mono tabular-nums text-slate-500">
                    {Math.round(foldStrength * 100)}%
                  </span>
                </span>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.02}
                  value={foldStrength}
                  onChange={(e) => setFoldStrength(parseFloat(e.target.value))}
                  className="lab-slider w-full"
                />
              </label>

              <label className="flex flex-col gap-1.5 text-xs">
                <span className="flex justify-between text-slate-700 font-medium">
                  <span>Crease Angle (θ)</span>
                  <span className="font-mono tabular-nums text-slate-500">
                    {Math.round((foldAngle * 180) / Math.PI)}°
                  </span>
                </span>
                <input
                  type="range"
                  min={-Math.PI}
                  max={Math.PI}
                  step={0.05}
                  value={foldAngle}
                  onChange={(e) => setFoldAngle(parseFloat(e.target.value))}
                  className="lab-slider w-full"
                />
              </label>

              <label className="flex flex-col gap-1.5 text-xs">
                <span className="flex justify-between text-slate-700 font-medium">
                  <span>Crease Offset (Bias b)</span>
                  <span className="font-mono tabular-nums text-slate-500">
                    {foldBias >= 0 ? '+' : ''}
                    {foldBias.toFixed(2)}
                  </span>
                </span>
                <input
                  type="range"
                  min={-1.5}
                  max={1.5}
                  step={0.05}
                  value={foldBias}
                  onChange={(e) => setFoldBias(parseFloat(e.target.value))}
                  className="lab-slider w-full"
                />
              </label>

              <div className="font-mono text-xs bg-slate-50 border border-slate-200 rounded-lg px-3 py-2 text-slate-700 tabular-nums">
                h(x) = {foldActivation}(
                {(Math.cos(foldAngle) * 2.6).toFixed(2)}·x₁{' '}
                {Math.sin(foldAngle) >= 0 ? '+' : '−'}{' '}
                {Math.abs(Math.sin(foldAngle) * 2.6).toFixed(2)}·x₂{' '}
                {foldBias >= 0 ? '+' : '−'} {Math.abs(foldBias).toFixed(2)})
              </div>
            </div>
          )}

          {/* === CHAPTER 4 CONTROLS: 3 HIDDEN RELU NEURONS === */}
          {chapter.id === 'hidden-bowl' && (
            <div className="flex flex-col gap-4">
              {/* View Switcher: 3D Summed Bowl vs 3D Hidden Space (h1, h2, h3) */}
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-semibold text-slate-800">
                  3D View
                </span>
                <div
                  role="group"
                  aria-label="Chapter 4 3D representation"
                  className="inline-flex items-center gap-1 p-1 bg-slate-100 rounded-lg"
                >
                  <button
                    type="button"
                    onClick={() => setChapter4View('surface')}
                    aria-pressed={chapter4View === 'surface'}
                    className={`inline-flex items-center gap-1 px-2.5 py-1 text-xs font-medium rounded-md transition-colors cursor-pointer whitespace-nowrap ${
                      chapter4View === 'surface'
                        ? 'bg-white text-slate-900 shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    <Layers className="w-3.5 h-3.5" />
                    <span>Summed Bowl</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => setChapter4View('hidden3d')}
                    aria-pressed={chapter4View === 'hidden3d'}
                    className={`inline-flex items-center gap-1 px-2.5 py-1 text-xs font-medium rounded-md transition-colors cursor-pointer whitespace-nowrap ${
                      chapter4View === 'hidden3d'
                        ? 'bg-white text-sky-700 shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    <Box className="w-3.5 h-3.5" />
                    <span>Hidden (h₁, h₂, h₃)</span>
                  </button>
                </div>
              </div>

              {/* Quick progression steps: 1 -> 2 -> 3 ramps */}
              <div>
                <span className="text-xs font-semibold text-slate-800 block mb-1.5">
                  Assemble the Bowl Step by Step
                </span>
                <div className="grid grid-cols-3 gap-1.5">
                  {[
                    { n: 1, label: '1 Ramp' },
                    { n: 2, label: '2 Ramps' },
                    { n: 3, label: 'All 3 (Bowl)' },
                  ].map((step) => {
                    const active = activeCountCh4 === step.n;
                    return (
                      <button
                        key={step.n}
                        type="button"
                        onClick={() => handleSetActiveNeuronCount(step.n)}
                        aria-pressed={active}
                        className={`px-2.5 py-1.5 text-xs font-medium rounded-lg border transition-colors cursor-pointer whitespace-nowrap ${
                          active
                            ? 'bg-sky-600 border-sky-600 text-white'
                            : 'bg-white border-slate-200 text-slate-700 hover:bg-slate-50'
                        }`}
                      >
                        {step.label}
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* Individual Hidden Neuron Switches */}
              <div className="flex flex-col gap-2">
                {bowlNeurons.slice(0, 3).map((n, idx) => {
                  const isOn = bowlParams.activeMask[idx] ?? true;
                  return (
                    <button
                      key={n.index}
                      type="button"
                      onClick={() => handleToggleBowlNeuron(idx)}
                      aria-pressed={isOn}
                      className={`flex items-center justify-between px-3 py-2 rounded-lg border text-left transition-colors cursor-pointer ${
                        isOn
                          ? 'bg-slate-50 border-slate-300 text-slate-900'
                          : 'bg-white border-slate-200 text-slate-400 hover:text-slate-600'
                      }`}
                    >
                      <span className="flex items-center gap-2 text-xs font-semibold">
                        <span
                          className="w-2.5 h-2.5 rounded-full shrink-0"
                          style={{ backgroundColor: isOn ? n.color : '#cbd5e1' }}
                          aria-hidden="true"
                        />
                        <span>Hidden {n.label} (ReLU)</span>
                      </span>
                      <span className="text-[11px] font-mono">
                        {isOn ? 'ON · active ramp' : 'OFF'}
                      </span>
                    </button>
                  );
                })}
              </div>

              <label className="flex flex-col gap-1.5 text-xs">
                <span className="flex justify-between text-slate-700 font-medium">
                  <span>Center Pocket Radius</span>
                  <span className="font-mono tabular-nums text-slate-500">
                    {bowlParams.radius.toFixed(2)}
                  </span>
                </span>
                <input
                  type="range"
                  min={0.0}
                  max={0.42}
                  step={0.01}
                  value={bowlParams.radius}
                  onChange={(e) =>
                    setBowlParams((p) => ({ ...p, radius: parseFloat(e.target.value) }))
                  }
                  className="lab-slider w-full"
                />
              </label>
            </div>
          )}

          {/* === CHAPTER 5 CONTROLS: OUTPUT WEIGHT, BIAS & SIGMOID === */}
          {chapter.id === 'output-slice' && (
            <div className="flex flex-col gap-4">
              <label className="flex flex-col gap-1.5 text-xs">
                <span className="flex justify-between text-slate-700 font-medium">
                  <span>Output Bias b_out (Pulls Core Down)</span>
                  <span className="font-mono tabular-nums text-sky-700">
                    {bowlParams.outBias.toFixed(2)}
                  </span>
                </span>
                <input
                  type="range"
                  min={-4.5}
                  max={0.5}
                  step={0.05}
                  value={bowlParams.outBias}
                  onChange={(e) =>
                    setBowlParams((p) => ({ ...p, outBias: parseFloat(e.target.value) }))
                  }
                  className="lab-slider w-full"
                />
              </label>

              <label className="flex flex-col gap-1.5 text-xs">
                <span className="flex justify-between text-slate-700 font-medium">
                  <span>Output Weight w_out (Lifts Ring Up)</span>
                  <span className="font-mono tabular-nums text-amber-700">
                    +{bowlParams.outWeight.toFixed(2)}
                  </span>
                </span>
                <input
                  type="range"
                  min={0.4}
                  max={4.5}
                  step={0.05}
                  value={bowlParams.outWeight}
                  onChange={(e) =>
                    setBowlParams((p) => ({ ...p, outWeight: parseFloat(e.target.value) }))
                  }
                  className="lab-slider w-full"
                />
              </label>

              <label className="flex flex-col gap-1.5 text-xs">
                <span className="flex justify-between text-slate-700 font-medium">
                  <span>Sigmoid Readout Squash (Raw z → −1..+1)</span>
                  <span className="font-mono tabular-nums text-slate-500">
                    {Math.round(bowlParams.sigmoidSquash * 100)}%
                  </span>
                </span>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={bowlParams.sigmoidSquash}
                  onChange={(e) =>
                    setBowlParams((p) => ({
                      ...p,
                      sigmoidSquash: parseFloat(e.target.value),
                    }))
                  }
                  className="lab-slider w-full"
                />
              </label>

              <label className="inline-flex items-center gap-2 text-xs text-slate-700 cursor-pointer select-none">
                <input
                  type="checkbox"
                  checked={showZeroSlice}
                  onChange={(e) => setShowZeroSlice(e.target.checked)}
                  className="rounded border-slate-300 text-sky-600 focus:ring-sky-600"
                />
                <span>Show z = 0 decision slice & floor contour</span>
              </label>

              <div className="font-mono text-xs bg-slate-50 border border-slate-200 rounded-lg px-3 py-2 text-slate-700 tabular-nums">
                z_out = {bowlParams.outWeight.toFixed(2)}·(h₁ + h₂ + h₃){' '}
                {bowlParams.outBias >= 0 ? '+' : '−'}{' '}
                {Math.abs(bowlParams.outBias).toFixed(2)}
              </div>
            </div>
          )}

          {/* === CHAPTER 6 CONTROLS: SCALING NEURONS & HANDOFF TO WORKBENCH === */}
          {chapter.id === 'deep-bridge' && (
            <div className="flex flex-col gap-4">
              <div>
                <span className="text-xs font-semibold text-slate-800 block mb-1.5">
                  Hidden Neurons in the Single Layer
                </span>
                <div
                  role="group"
                  aria-label="Hidden neuron count"
                  className="grid grid-cols-3 gap-1.5"
                >
                  {[
                    { n: 3, label: '3 · Triangle' },
                    { n: 4, label: '4 · Square' },
                    { n: 6, label: '6 · Smooth' },
                  ].map((opt) => {
                    const active = effectiveBowlParams.neuronCount === opt.n;
                    return (
                      <button
                        key={opt.n}
                        type="button"
                        onClick={() =>
                          setBowlParams((p) => ({
                            ...p,
                            neuronCount: opt.n,
                            activeMask: Array.from({ length: opt.n }, () => true),
                          }))
                        }
                        aria-pressed={active}
                        className={`px-2.5 py-2 text-xs font-medium rounded-lg border transition-colors cursor-pointer whitespace-nowrap ${
                          active
                            ? 'bg-slate-900 border-slate-900 text-white'
                            : 'bg-white border-slate-200 text-slate-700 hover:bg-slate-50'
                        }`}
                      >
                        {opt.label}
                      </button>
                    );
                  })}
                </div>
              </div>

              <div className="font-mono text-xs bg-slate-50 border border-slate-200 rounded-lg px-3 py-2.5 text-slate-700 leading-relaxed">
                <div>x ∈ ℝ² → W₁x + b₁ ∈ ℝ^{effectiveBowlParams.neuronCount}</div>
                <div>h = ReLU(W₁x + b₁) → ŷ = σ(W₂h + b₂)</div>
              </div>

              <button
                type="button"
                onClick={handleLaunchVisualizer}
                data-testid="open-bowl-in-visualizer-btn"
                className="w-full inline-flex items-center justify-center gap-2 px-4 py-2.5 text-xs font-semibold text-white bg-sky-600 hover:bg-sky-700 rounded-lg transition-colors cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-600"
              >
                <Compass className="w-4 h-4" />
                <span>Open This Bowl in Network Visualizer</span>
                <ArrowRight className="w-3.5 h-3.5" />
              </button>
            </div>
          )}

          {/* Key Geometric Takeaway (subtle hairline surface, no thick left bar) */}
          <div className="rounded-lg border border-slate-200 bg-slate-50/80 p-3.5 text-xs text-slate-700 leading-relaxed">
            <span className="font-semibold text-slate-900 block mb-1">
              Geometric takeaway
            </span>
            {chapter.keyInsight}
          </div>

          {/* Step-by-Step Footer Navigation */}
          <div className="flex items-center justify-between gap-2 pt-2 border-t border-slate-100">
            <button
              type="button"
              onClick={() => handleSelectChapter(chapterIndex - 1)}
              disabled={chapterIndex === 0}
              className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-200 rounded-lg hover:bg-slate-50 disabled:opacity-40 disabled:cursor-not-allowed transition-colors cursor-pointer whitespace-nowrap"
            >
              <ArrowLeft className="w-3.5 h-3.5" />
              <span>Previous</span>
            </button>

            {chapterIndex < SPACE_CHAPTERS.length - 1 ? (
              <button
                type="button"
                onClick={() => handleSelectChapter(chapterIndex + 1)}
                className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-semibold text-white bg-slate-900 hover:bg-slate-800 rounded-lg transition-colors cursor-pointer whitespace-nowrap"
              >
                <span>Next: {SPACE_CHAPTERS[chapterIndex + 1].shortTitle}</span>
                <ArrowRight className="w-3.5 h-3.5" />
              </button>
            ) : (
              <button
                type="button"
                onClick={handleLaunchVisualizer}
                className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-semibold text-white bg-sky-600 hover:bg-sky-700 rounded-lg transition-colors cursor-pointer whitespace-nowrap"
              >
                <span>Launch Visualizer</span>
                <ArrowRight className="w-3.5 h-3.5" />
              </button>
            )}
          </div>
        </aside>
      </div>
    </section>
  );
};
