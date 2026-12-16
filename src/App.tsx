import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Eye,
  EyeOff,
  LayoutGrid,
  MessageSquare,
  Pause,
  Play,
  RotateCcw,
  SkipForward,
} from 'lucide-react';
import {
  DATASET_CATALOG,
  generateDataset,
  type DataPoint,
  type DatasetId,
} from './nn/datasets';
import {
  ACTIVATION_SPECS,
  createNetwork,
  evaluateFieldGrid,
  evaluateMetrics,
  trainEpoch,
  type ActivationId,
  type NetworkModel,
  type TrainingMetrics,
} from './nn/network';
import {
  TRAINING_PACE_CONFIGS,
  appendBoundaryKeyframe,
  extractLayer1Params,
  type BoundaryKeyframe,
  type TrainingPace,
} from './nn/boundaryAnimation';
import {
  DECISION_FIELD_BOUND,
  DECISION_FIELD_RES,
  DecisionPlaneCanvas,
  type InspectedNeuron,
} from './components/DecisionPlaneCanvas';
import { LatentSpaceCanvas } from './components/LatentSpaceCanvas';
import { LogitSurface3DCanvas } from './components/LogitSurface3DCanvas';
import { NetworkGraph } from './components/NetworkGraph';
import { ActivationAndLossPanel } from './components/ActivationAndLossPanel';
import { GradientNormChart } from './components/GradientNormChart';
import { NeuronInspectorPanel } from './components/NeuronInspectorPanel';
import { DockablePanel } from './components/DockablePanel';
import {
  WorkspaceLayoutOverlay,
  type WorkspaceOverlaySummary,
} from './components/WorkspaceLayoutOverlay';
import { GuidedStages, type GuidedStageConfig } from './components/GuidedStages';
import { AssistantChatDrawer } from './components/AssistantChatDrawer';
import { SpaceTransformationCourse } from './components/SpaceTransformationCourse';
import { buildSandboxContextSnapshot } from './nn/assistantContext';
import {
  reconcileSelectedPoint,
  selectCustomCoordinate,
  selectDatasetPoint,
  type SelectedPoint,
} from './nn/pointSelection';
import {
  DEFAULT_WORKSPACE_LAYOUT,
  WORKSPACE_PANEL_META,
  WORKSPACE_PRESETS,
  colSpanToTailwindClass,
  deserializeWorkspaceLayout,
  detectActivePreset,
  dropPanelInQuadrant,
  nudgePanel,
  resolvePanelColSpans,
  serializeWorkspaceLayout,
  togglePanelWidth,
  type QuadrantId,
  type WorkspacePanelConfig,
  type WorkspacePanelId,
  type WorkspacePresetId,
} from './layout/workspaceLayout';

const WORKSPACE_LAYOUT_KEY = 'manifoldlab-workspace-layout-v1';
const LEGACY_WORKSPACE_LAYOUT_KEY = 'bend-compose-workspace-layout-v1';

function captureBoundaryKeyframe(
  net: NetworkModel,
  m: TrainingMetrics
): BoundaryKeyframe {
  return {
    epoch: net.epoch,
    loss: m.loss,
    accuracy: m.accuracy,
    grid: evaluateFieldGrid(net, DECISION_FIELD_RES, DECISION_FIELD_BOUND, null),
    layer1Params: extractLayer1Params(net),
  };
}

export default function App() {
  const [activePage, setActivePage] = useState<'visualizer' | 'space-transformation'>(() => {
    if (typeof window !== 'undefined') {
      const params = new URLSearchParams(window.location.search);
      if (params.get('view') === 'space-transformation' || window.location.hash === '#space-transformation') {
        return 'space-transformation';
      }
    }
    return 'visualizer';
  });
  const [datasetId, setDatasetId] = useState<DatasetId>('spiral');
  const [noise, setNoise] = useState<number>(0.03);
  const [data, setData] = useState<DataPoint[]>(() =>
    generateDataset('spiral', 200, 0.03, 42)
  );

  const [hiddenLayers, setHiddenLayers] = useState<number[]>([8, 8, 4]);
  const [activation, setActivation] = useState<ActivationId>('tanh');
  const [learningRate, setLearningRate] = useState<number>(0.03);
  const [isTraining, setIsTraining] = useState<boolean>(false);
  const [showHalfPlanes, setShowHalfPlanes] = useState<boolean>(false);
  const [inspectedNeuron, setInspectedNeuron] =
    useState<InspectedNeuron | null>(null);
  const [stageView, setStageView] = useState<'decision' | 'surface3d' | 'latent'>('decision');
  const [selectedLatentLayer, setSelectedLatentLayer] = useState<number>(3);
  const [addPointMode, setAddPointMode] = useState<'none' | 0 | 1>('none');
  const [activeStageId, setActiveStageId] = useState<string | null>(null);
  const [isChatOpen, setIsChatOpen] = useState<boolean>(false);
  const [selectedPoint, setSelectedPoint] = useState<SelectedPoint>(
    () =>
      selectDatasetPoint(generateDataset('spiral', 200, 0.03, 42), 24) ??
      selectCustomCoordinate(0.42, 0.28)
  );
  const sampleCursorRef = useRef<{ 0: number; 1: number }>({ 0: 0, 1: 0 });
  const [workspacePanels, setWorkspacePanels] = useState<
    WorkspacePanelConfig[]
  >(() => {
    try {
      return deserializeWorkspaceLayout(
        window.localStorage.getItem(WORKSPACE_LAYOUT_KEY) ??
          window.localStorage.getItem(LEGACY_WORKSPACE_LAYOUT_KEY)
      );
    } catch {
      return DEFAULT_WORKSPACE_LAYOUT;
    }
  });
  const [layoutOverlay, setLayoutOverlay] = useState<{
    open: boolean;
    activePanelId: WorkspacePanelId | null;
    isPointerDragging: boolean;
    pointerPos: { x: number; y: number } | null;
  }>({
    open: false,
    activePanelId: null,
    isPointerDragging: false,
    pointerPos: null,
  });

  useEffect(() => {
    try {
      window.localStorage.setItem(
        WORKSPACE_LAYOUT_KEY,
        serializeWorkspaceLayout(workspacePanels)
      );
    } catch {
      // Ignore storage quota or sandbox errors
    }
  }, [workspacePanels]);

  const networkRef = useRef<NetworkModel>(createNetwork([8, 8, 4], 'tanh', 1337));
  const [renderTick, setRenderTick] = useState<number>(0);
  const [resetNonce, setResetNonce] = useState<number>(0);
  const [metrics, setMetrics] = useState<TrainingMetrics>(() =>
    evaluateMetrics(networkRef.current, data)
  );
  const [trainingPace, setTrainingPace] = useState<TrainingPace>('normal');
  const [smoothTransitions, setSmoothTransitions] = useState<boolean>(() => {
    if (typeof window === 'undefined' || !window.matchMedia) return true;
    return !window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  });
  const [showEvolutionTrails, setShowEvolutionTrails] = useState<boolean>(true);
  const [boundaryHistory, setBoundaryHistory] = useState<BoundaryKeyframe[]>(() => [
    captureBoundaryKeyframe(
      networkRef.current,
      evaluateMetrics(networkRef.current, data)
    ),
  ]);
  const [stepTransitionFrames, setStepTransitionFrames] = useState<
    BoundaryKeyframe[] | null
  >(null);
  const [transitionDurationMs, setTransitionDurationMs] = useState<number>(0);

  const dataRef = useRef(data);
  dataRef.current = data;
  const lrRef = useRef(learningRate);
  lrRef.current = learningRate;
  const paceRef = useRef(trainingPace);
  paceRef.current = trainingPace;
  const boundaryHistoryRef = useRef(boundaryHistory);
  boundaryHistoryRef.current = boundaryHistory;

  const syncMetrics = useCallback(() => {
    setMetrics(evaluateMetrics(networkRef.current, dataRef.current));
    setRenderTick((t) => t + 1);
  }, []);

  const rebuildNetwork = useCallback(
    (
      nextHidden: number[],
      nextActivation: ActivationId,
      seed = 1337,
      pretrainEpochs = 0,
      nextData?: DataPoint[]
    ) => {
      const targetData = nextData ?? dataRef.current;
      const net = createNetwork(nextHidden, nextActivation, seed);
      let latest = evaluateMetrics(net, targetData);
      let history: BoundaryKeyframe[] = [captureBoundaryKeyframe(net, latest)];

      // Record evenly spaced keyframes during Guided Stage pretraining so full evolution can be scrubbed/replayed
      const sampleStride =
        pretrainEpochs > 0 ? Math.max(1, Math.floor(pretrainEpochs / 22)) : 1;

      for (let i = 1; i <= pretrainEpochs; i++) {
        latest = trainEpoch(net, targetData, lrRef.current);
        if (i % sampleStride === 0 || i === pretrainEpochs) {
          history = appendBoundaryKeyframe(
            history,
            captureBoundaryKeyframe(net, latest),
            64
          );
        }
      }

      networkRef.current = net;
      boundaryHistoryRef.current = history;
      setBoundaryHistory(history);
      setStepTransitionFrames(null);
      setTransitionDurationMs(0);
      setResetNonce((n) => n + 1);
      setMetrics(latest);
      setRenderTick((t) => t + 1);
    },
    []
  );

  // Smoothly paced training loop while Play is active (canvas interpolates at 60fps between batches)
  useEffect(() => {
    if (!isTraining) return;
    let rafId = 0;
    let lastBatchTime = 0;

    const tick = (now: number) => {
      const cfg = TRAINING_PACE_CONFIGS[paceRef.current];
      if (lastBatchTime === 0 || now - lastBatchTime >= cfg.batchIntervalMs) {
        lastBatchTime = now;
        const net = networkRef.current;
        const currentData = dataRef.current;
        let latest = evaluateMetrics(net, currentData);
        for (let i = 0; i < cfg.epochsPerBatch; i++) {
          latest = trainEpoch(net, currentData, lrRef.current);
        }
        const kf = captureBoundaryKeyframe(net, latest);
        const nextHistory = appendBoundaryKeyframe(
          boundaryHistoryRef.current,
          kf,
          64
        );
        boundaryHistoryRef.current = nextHistory;
        setBoundaryHistory(nextHistory);
        setStepTransitionFrames(null);
        setTransitionDurationMs(cfg.transitionMs);
        setMetrics(latest);
        setRenderTick((t) => t + 1);
      }
      rafId = requestAnimationFrame(tick);
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [isTraining]);

  const handleSelectDataset = (id: DatasetId) => {
    setIsTraining(false);
    setActiveStageId(null);
    setDatasetId(id);
    const nextData = generateDataset(id, 200, noise, 42);
    setData(nextData);
    dataRef.current = nextData;
    setSelectedPoint((prev) => reconcileSelectedPoint(prev, nextData));
    setInspectedNeuron(null);
    rebuildNetwork(hiddenLayers, activation, 1337, 0, nextData);
  };

  const handleNoiseChange = (nextNoise: number) => {
    setNoise(nextNoise);
    const nextData = generateDataset(datasetId, 200, nextNoise, 42);
    setData(nextData);
    dataRef.current = nextData;
    setSelectedPoint((prev) => reconcileSelectedPoint(prev, nextData));
    setMetrics(evaluateMetrics(networkRef.current, nextData));
    setRenderTick((t) => t + 1);
  };

  const handleSelectActivation = (nextAct: ActivationId) => {
    setIsTraining(false);
    setActiveStageId(null);
    setActivation(nextAct);
    setInspectedNeuron(null);
    rebuildNetwork(hiddenLayers, nextAct, 1337, 0);
  };

  const handleStep = () => {
    setIsTraining(false);
    const net = networkRef.current;
    const currentData = dataRef.current;
    const startKf =
      boundaryHistoryRef.current[boundaryHistoryRef.current.length - 1] ??
      captureBoundaryKeyframe(net, evaluateMetrics(net, currentData));

    const transitionFrames: BoundaryKeyframe[] = [startKf];
    let nextHistory = boundaryHistoryRef.current;
    let latest = metrics;

    for (let i = 1; i <= 15; i++) {
      latest = trainEpoch(net, currentData, learningRate);
      if (i % 5 === 0) {
        const kf = captureBoundaryKeyframe(net, latest);
        transitionFrames.push(kf);
        nextHistory = appendBoundaryKeyframe(nextHistory, kf, 64);
      }
    }

    boundaryHistoryRef.current = nextHistory;
    setBoundaryHistory(nextHistory);
    setStepTransitionFrames(transitionFrames);
    setTransitionDurationMs(460);
    setMetrics(latest);
    setRenderTick((t) => t + 1);
  };

  const handleReset = () => {
    setIsTraining(false);
    setActiveStageId(null);
    setInspectedNeuron(null);
    const freshSeed = Math.floor(Math.random() * 9000) + 100;
    rebuildNetwork(hiddenLayers, activation, freshSeed, 0);
  };

  const handleChangeNeuronCount = (layerIdx: number, delta: number) => {
    setIsTraining(false);
    setActiveStageId(null);
    const next = hiddenLayers.map((c, idx) =>
      idx === layerIdx ? Math.max(1, Math.min(8, c + delta)) : c
    );
    setHiddenLayers(next);
    setInspectedNeuron(null);
    rebuildNetwork(next, activation, 1337, 0);
  };

  const handleAddHiddenLayer = () => {
    if (hiddenLayers.length >= 3) return;
    setIsTraining(false);
    setActiveStageId(null);
    const next = [...hiddenLayers, 4];
    setHiddenLayers(next);
    setInspectedNeuron(null);
    setSelectedLatentLayer((prev) => Math.min(prev, next.length + 1));
    rebuildNetwork(next, activation, 1337, 0);
  };

  const handleRemoveHiddenLayer = () => {
    if (hiddenLayers.length === 0) return;
    setIsTraining(false);
    setActiveStageId(null);
    const next = hiddenLayers.slice(0, -1);
    setHiddenLayers(next);
    setInspectedNeuron(null);
    setSelectedLatentLayer((prev) => Math.min(prev, next.length));
    rebuildNetwork(next, activation, 1337, 0);
  };

  const handleSelectLayerForLatent = (layerIdx: number) => {
    setSelectedLatentLayer(layerIdx);
    setStageView('latent');
  };

  const handleSelectNeuron = (target: InspectedNeuron | null) => {
    setInspectedNeuron(target);
    setStageView((cur) => (cur === 'surface3d' ? 'surface3d' : 'decision'));
  };

  const handleAddPoint = (x: number, y: number, label: 0 | 1) => {
    const nextData = [...data, { x, y, label }];
    setData(nextData);
    dataRef.current = nextData;
    const newlySelected = selectDatasetPoint(nextData, nextData.length - 1);
    if (newlySelected) {
      setSelectedPoint(newlySelected);
    }
    syncMetrics();
  };

  const handlePickDatasetSample = (label: 0 | 1) => {
    const matchingIndices: number[] = [];
    for (let i = 0; i < dataRef.current.length; i++) {
      if (dataRef.current[i].label === label) {
        matchingIndices.push(i);
      }
    }
    if (matchingIndices.length === 0) return;
    const idx = sampleCursorRef.current[label] % matchingIndices.length;
    sampleCursorRef.current[label] = idx + 1;
    const dataIndex = matchingIndices[idx];
    const next = selectDatasetPoint(dataRef.current, dataIndex);
    if (next) {
      setSelectedPoint(next);
    }
  };

  const handleChangeCustomPoint = (x: number, y: number) => {
    setSelectedPoint(selectCustomCoordinate(x, y));
  };

  const handleApplyPreset = (presetId: WorkspacePresetId) => {
    const preset = WORKSPACE_PRESETS.find((p) => p.id === presetId);
    if (!preset) return;
    setWorkspacePanels(preset.panels.map((p) => ({ ...p })));
  };

  const handleMovePanelEarlier = (id: WorkspacePanelId) => {
    setWorkspacePanels((prev) => nudgePanel(prev, id, -1));
  };

  const handleMovePanelLater = (id: WorkspacePanelId) => {
    setWorkspacePanels((prev) => nudgePanel(prev, id, 1));
  };

  const handleTogglePanelWidth = (id: WorkspacePanelId) => {
    setWorkspacePanels((prev) => togglePanelWidth(prev, id));
  };

  const handleOpenOverlayDrag = useCallback(
    (id: WorkspacePanelId, pos: { x: number; y: number }) => {
      setLayoutOverlay({
        open: true,
        activePanelId: id,
        isPointerDragging: true,
        pointerPos: pos,
      });
    },
    []
  );

  const handleOpenOverlayClick = useCallback((id: WorkspacePanelId | null) => {
    setLayoutOverlay({
      open: true,
      activePanelId: id,
      isPointerDragging: false,
      pointerPos: null,
    });
  }, []);

  const handleCloseLayoutOverlay = useCallback(() => {
    setLayoutOverlay({
      open: false,
      activePanelId: null,
      isPointerDragging: false,
      pointerPos: null,
    });
  }, []);

  const handleDropPanelInQuadrant = useCallback(
    (panelId: WorkspacePanelId, quadrant: QuadrantId) => {
      setWorkspacePanels((prev) =>
        dropPanelInQuadrant(prev, panelId, quadrant)
      );
      setLayoutOverlay({
        open: false,
        activePanelId: null,
        isPointerDragging: false,
        pointerPos: null,
      });
    },
    []
  );

  const activePreset = detectActivePreset(workspacePanels);
  const panelSpans = resolvePanelColSpans(workspacePanels);

  const handleSelectStage = (stage: GuidedStageConfig) => {
    setIsTraining(false);
    setActiveStageId(stage.id);
    setDatasetId(stage.dataset);
    const nextData = generateDataset(stage.dataset, 200, noise, 42);
    setData(nextData);
    dataRef.current = nextData;
    setSelectedPoint((prev) => reconcileSelectedPoint(prev, nextData));

    setHiddenLayers(stage.hiddenLayers);
    setActivation(stage.activation);
    setShowHalfPlanes(stage.showHalfPlanes);
    setInspectedNeuron(stage.inspectTarget);
    setSelectedLatentLayer(stage.hiddenLayers.length);
    if (stage.inspectTarget !== null) {
      setStageView('decision');
    }

    rebuildNetwork(
      stage.hiddenLayers,
      stage.activation,
      1337,
      stage.epochsToRun,
      nextData
    );

    document.getElementById('sandbox')?.scrollIntoView({
      behavior: 'smooth',
      block: 'start',
    });
  };

  const activeDataset = DATASET_CATALOG.find((d) => d.id === datasetId)!;
  const accuracyPct = (metrics.accuracy * 100).toFixed(1);
  const statusLabel =
    activation === 'linear' && !activeDataset.linearlySeparable && metrics.epoch > 10
      ? 'Straight-line limit'
      : metrics.accuracy >= 0.94
        ? 'Separated'
        : isTraining
          ? 'Training'
          : metrics.epoch === 0
            ? 'Untrained'
            : 'Paused';

  const assistantSnapshot = useMemo(
    () =>
      buildSandboxContextSnapshot({
        network: networkRef.current,
        datasetId,
        metrics,
        stageView,
        selectedLatentLayer,
        showHalfPlanes,
        inspectedNeuron,
        probePoint: { x: selectedPoint.x, y: selectedPoint.y },
        learningRate,
        noise,
      }),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [
      datasetId,
      metrics,
      stageView,
      selectedLatentLayer,
      showHalfPlanes,
      inspectedNeuron,
      selectedPoint,
      learningRate,
      noise,
      renderTick,
    ]
  );

  const handleOpenBowlInVisualizer = useCallback((bowlNet: NetworkModel) => {
    setIsTraining(false);
    setActiveStageId(null);
    setDatasetId('rings');
    setNoise(0.025);
    const nextData = generateDataset('rings', 200, 0.025, 42);
    setData(nextData);
    dataRef.current = nextData;
    setSelectedPoint((prev) => reconcileSelectedPoint(prev, nextData));
    setHiddenLayers([...bowlNet.hiddenLayers]);
    setActivation(bowlNet.activation);
    setInspectedNeuron(null);
    setShowHalfPlanes(true);
    setStageView('surface3d');

    const latest = evaluateMetrics(bowlNet, nextData);
    const history: BoundaryKeyframe[] = [captureBoundaryKeyframe(bowlNet, latest)];
    networkRef.current = bowlNet;
    boundaryHistoryRef.current = history;
    setBoundaryHistory(history);
    setStepTransitionFrames(null);
    setTransitionDurationMs(0);
    setResetNonce((n) => n + 1);
    setMetrics(latest);
    setRenderTick((t) => t + 1);
    setActivePage('visualizer');
    if (typeof window !== 'undefined') {
      window.scrollTo({ top: 0, behavior: 'smooth' });
    }
  }, []);

  return (
    <div
      className="min-h-screen flex flex-col bg-slate-50 text-slate-900"
      data-page={activePage}
      data-epoch={metrics.epoch}
      data-accuracy={accuracyPct}
      data-activation={activation}
    >
      {/* Top Bar Contract: 3 zones, gap-8, single-line controls */}
      <header className="sticky top-0 z-30 bg-white/95 backdrop-blur border-b border-slate-200">
        <div className="max-w-[1380px] mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-4 sm:gap-8">
          <a
            href="#sandbox"
            onClick={(e) => {
              e.preventDefault();
              setActivePage('visualizer');
            }}
            className="text-lg font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0"
          >
            ManifoldLab
          </a>

          <nav
            aria-label="Primary navigation"
            className="flex items-center gap-4 sm:gap-6 text-sm font-medium text-slate-600"
          >
            <button
              type="button"
              onClick={() => setActivePage('visualizer')}
              aria-current={activePage === 'visualizer' ? 'page' : undefined}
              className={`py-1 border-b-2 transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                activePage === 'visualizer'
                  ? 'border-sky-600 text-slate-900 font-semibold'
                  : 'border-transparent hover:text-slate-900'
              }`}
            >
              Visualizer
            </button>
            <button
              type="button"
              onClick={() => {
                setIsTraining(false);
                setActivePage('space-transformation');
              }}
              aria-current={activePage === 'space-transformation' ? 'page' : undefined}
              className={`py-1 border-b-2 transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                activePage === 'space-transformation'
                  ? 'border-sky-600 text-slate-900 font-semibold'
                  : 'border-transparent hover:text-slate-900'
              }`}
            >
              Space Transformation
            </button>
          </nav>

          <div className="flex items-center gap-2.5 shrink-0">
            <button
              type="button"
              onClick={() => setIsChatOpen(true)}
              data-testid="open-tutor-btn"
              className="hidden sm:inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-semibold text-slate-700 bg-white border border-slate-200 rounded-lg hover:bg-slate-50 hover:text-slate-900 transition-colors whitespace-nowrap shrink-0 cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-600"
            >
              <MessageSquare className="w-3.5 h-3.5 text-sky-600" />
              <span>Ask Tutor</span>
            </button>
            {activePage === 'visualizer' ? (
              <button
                type="button"
                onClick={() => setIsTraining((v) => !v)}
                className="inline-flex items-center gap-2 px-3.5 sm:px-4 py-2 text-xs font-semibold text-white bg-sky-600 rounded-lg hover:bg-sky-700 transition-colors whitespace-nowrap shrink-0 cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-600"
              >
                {isTraining ? (
                  <>
                    <Pause className="w-3.5 h-3.5" />
                    <span>Pause Training</span>
                  </>
                ) : (
                  <>
                    <Play className="w-3.5 h-3.5" />
                    <span>Train Network</span>
                  </>
                )}
              </button>
            ) : (
              <button
                type="button"
                onClick={() => setActivePage('visualizer')}
                className="hidden sm:inline-flex items-center gap-2 px-3.5 sm:px-4 py-2 text-xs font-semibold text-white bg-slate-900 rounded-lg hover:bg-slate-800 transition-colors whitespace-nowrap shrink-0 cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-600"
              >
                <span>Open Visualizer</span>
              </button>
            )}
          </div>
        </div>
      </header>

      <main className="flex-1 max-w-[1380px] w-full mx-auto px-4 sm:px-6 py-6 flex flex-col gap-10">
        {activePage === 'space-transformation' ? (
          <SpaceTransformationCourse
            onOpenInVisualizer={handleOpenBowlInVisualizer}
          />
        ) : (
        <>
        {/* Compact Intro + Live Simulation Control Strip */}
        <section id="sandbox" className="flex flex-col gap-5">
          <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4">
            <div className="max-w-2xl">
              <h1 className="text-2xl sm:text-[28px] font-bold tracking-tight text-slate-900 text-balance">
                How Neural Networks Bend Half-Planes Into Spirals
              </h1>
              <p className="text-sm text-slate-600 mt-1.5 leading-relaxed">
                Every neuron in Layer 1 cuts the plane with one straight line. With a nonlinear bend between layers, deeper neurons combine those cuts into bounded regions and wrap around intricate data.
              </p>
            </div>

            {/* Clean Unboxed Live Telemetry */}
            <div className="flex flex-wrap items-center gap-4 text-sm font-mono tabular-nums text-slate-700 shrink-0">
              <div>
                <span className="text-slate-400 mr-1.5">Epoch</span>
                <span className="font-semibold text-slate-900">{metrics.epoch}</span>
              </div>
              <span className="text-slate-300" aria-hidden="true">·</span>
              <div>
                <span className="text-slate-400 mr-1.5">Loss</span>
                <span className="font-semibold text-slate-900">
                  {metrics.loss.toFixed(3)}
                </span>
              </div>
              <span className="text-slate-300" aria-hidden="true">·</span>
              <div>
                <span className="text-slate-400 mr-1.5">Accuracy</span>
                <span
                  className={`font-semibold ${
                    metrics.accuracy >= 0.94
                      ? 'text-emerald-700'
                      : activation === 'linear' && metrics.epoch > 10
                        ? 'text-amber-700'
                        : 'text-slate-900'
                  }`}
                >
                  {accuracyPct}%
                </span>
              </div>
              <span className="text-slate-300" aria-hidden="true">·</span>
              <span className="text-xs font-sans font-medium text-slate-600">
                {statusLabel}
              </span>
            </div>
          </div>

          {/* Primary Simulation Toolbar */}
          <div className="p-3.5 rounded-xl border border-slate-200 bg-white flex flex-wrap items-center justify-between gap-4">
            {/* Playback & Step */}
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => setIsTraining((v) => !v)}
                className={`inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-semibold rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  isTraining
                    ? 'bg-slate-900 text-white hover:bg-slate-800'
                    : 'bg-sky-600 text-white hover:bg-sky-700'
                }`}
              >
                {isTraining ? (
                  <>
                    <Pause className="w-3.5 h-3.5" />
                    <span>Pause</span>
                  </>
                ) : (
                  <>
                    <Play className="w-3.5 h-3.5" />
                    <span>Play</span>
                  </>
                )}
              </button>

              <button
                type="button"
                onClick={handleStep}
                className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200/80 rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                <SkipForward className="w-3.5 h-3.5" />
                <span>Step +15</span>
              </button>

              <button
                type="button"
                onClick={handleReset}
                aria-label="Reset network weights"
                className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-200 hover:bg-slate-50 rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                <span>Reset</span>
              </button>
            </div>

            {/* Dataset Segmented Control */}
            <div className="flex items-center gap-2 flex-wrap">
              <span className="text-xs font-medium text-slate-500">Dataset</span>
              <div
                role="group"
                aria-label="Select dataset"
                className="inline-flex items-center gap-1 p-1 bg-slate-100 rounded-lg"
              >
                {DATASET_CATALOG.map((ds) => {
                  const active = ds.id === datasetId;
                  return (
                    <button
                      key={ds.id}
                      type="button"
                      onClick={() => handleSelectDataset(ds.id)}
                      aria-pressed={active}
                      className={`px-2.5 py-1 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                        active
                          ? 'bg-white text-slate-900 shadow-xs'
                          : 'text-slate-600 hover:text-slate-900'
                      }`}
                    >
                      {ds.name}
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Activation ("The Bend") Selector */}
            <div className="flex items-center gap-2 flex-wrap">
              <span className="text-xs font-medium text-slate-500">
                Activation
              </span>
              <div
                role="group"
                aria-label="Select activation function"
                className="inline-flex items-center gap-1 p-1 bg-slate-100 rounded-lg"
              >
                {ACTIVATION_SPECS.map((act) => {
                  const active = act.id === activation;
                  return (
                    <button
                      key={act.id}
                      type="button"
                      onClick={() => handleSelectActivation(act.id)}
                      aria-pressed={active}
                      className={`px-2.5 py-1 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                        active
                          ? act.hasBend
                            ? 'bg-white text-sky-700 shadow-xs'
                            : 'bg-white text-amber-700 shadow-xs'
                          : 'text-slate-600 hover:text-slate-900'
                      }`}
                    >
                      {act.id === 'linear'
                        ? 'Linear (No Bend)'
                        : act.id === 'tanh'
                          ? 'Tanh'
                          : act.id === 'relu'
                            ? 'ReLU'
                            : 'Sigmoid'}
                    </button>
                  );
                })}
              </div>
            </div>
          </div>

          {/* Workspace Arrangement Strip: 1-Click Presets + Drag-and-Drop Hint */}
          <div className="flex flex-wrap items-center justify-between gap-3 px-1">
            <div className="flex items-center gap-2 flex-wrap">
              <span className="text-xs font-medium text-slate-500">
                Workspace Layout
              </span>
              <div
                role="group"
                aria-label="Workspace layout presets"
                className="inline-flex items-center gap-1 p-1 bg-slate-200/70 rounded-lg"
              >
                {WORKSPACE_PRESETS.map((preset) => {
                  const active = activePreset === preset.id;
                  return (
                    <button
                      key={preset.id}
                      type="button"
                      onClick={() => handleApplyPreset(preset.id)}
                      aria-pressed={active}
                      title={preset.description}
                      className={`px-2.5 py-1 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                        active
                          ? 'bg-white text-slate-900 shadow-xs'
                          : 'text-slate-600 hover:text-slate-900'
                      }`}
                    >
                      {preset.label}
                    </button>
                  );
                })}
              </div>
              {activePreset === 'custom' && (
                <button
                  type="button"
                  onClick={() => handleApplyPreset('default')}
                  className="text-xs font-medium text-sky-700 hover:underline whitespace-nowrap cursor-pointer"
                >
                  Reset layout
                </button>
              )}
            </div>

            <div className="flex items-center gap-3 flex-wrap">
              <span className="text-xs text-slate-500">
                Hold & drag any section bar (0.5s) or click to arrange in 4 corners
              </span>
              <button
                type="button"
                onClick={() => handleOpenOverlayClick(null)}
                data-testid="open-layout-overlay-btn"
                className="inline-flex items-center gap-1.5 px-2.5 py-1 text-xs font-medium text-slate-700 bg-white border border-slate-200 hover:bg-slate-50 hover:text-slate-900 rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                <LayoutGrid className="w-3.5 h-3.5 text-sky-600" />
                <span>Arrange Grid</span>
              </button>
            </div>
          </div>

          {/* Movable, Dockable 12-Column Interactive Workspace */}
          <div
            data-testid="workspace-grid"
            className="scroll-mt-20 grid grid-cols-1 lg:grid-cols-12 gap-6 items-start"
          >
            {workspacePanels.map((panel, idx) => {
              const span = panelSpans[idx];
              const colSpanClass = colSpanToTailwindClass(span);
              const meta = WORKSPACE_PANEL_META[panel.id];
              const isFullWidth = span === 12;

              let content: React.ReactNode = null;

              if (panel.id === 'stage') {
                content = (
                  <div
                    className={
                      isFullWidth
                        ? 'max-w-[680px] mx-auto w-full flex flex-col gap-4'
                        : 'flex flex-col gap-4'
                    }
                  >
                    {/* Sub-view Switcher */}
                    <div className="flex items-center justify-between gap-2 pb-3 border-b border-slate-200">
                      <div
                        role="tablist"
                        aria-label="Stage visualization mode"
                        className="inline-flex items-center gap-1 p-1 bg-slate-100 rounded-lg"
                      >
                        <button
                          type="button"
                          role="tab"
                          aria-selected={stageView === 'decision'}
                          onClick={() => setStageView('decision')}
                          className={`px-2.5 py-1 text-xs font-semibold rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                            stageView === 'decision'
                              ? 'bg-white text-slate-900 shadow-xs'
                              : 'text-slate-600 hover:text-slate-900'
                          }`}
                        >
                          Decision Plane
                        </button>
                        <button
                          type="button"
                          role="tab"
                          aria-selected={stageView === 'surface3d'}
                          onClick={() => setStageView('surface3d')}
                          className={`px-2.5 py-1 text-xs font-semibold rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                            stageView === 'surface3d'
                              ? 'bg-white text-sky-700 shadow-xs'
                              : 'text-slate-600 hover:text-slate-900'
                          }`}
                        >
                          3D Surface
                        </button>
                        <button
                          type="button"
                          role="tab"
                          aria-selected={stageView === 'latent'}
                          onClick={() => {
                            setSelectedLatentLayer((prev) =>
                              Math.min(prev, hiddenLayers.length + 1)
                            );
                            setStageView('latent');
                          }}
                          className={`px-2.5 py-1 text-xs font-semibold rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                            stageView === 'latent'
                              ? 'bg-white text-sky-700 shadow-xs'
                              : 'text-slate-600 hover:text-slate-900'
                          }`}
                        >
                          Latent Space
                        </button>
                      </div>

                      <span className="hidden sm:inline text-[11px] text-slate-500 whitespace-nowrap">
                        {stageView === 'decision'
                          ? 'Input Coordinates'
                          : stageView === 'surface3d'
                            ? 'Z-Axis Logits'
                            : 'Transformed Space'}
                      </span>
                    </div>

                    {stageView === 'decision' ? (
                      <>
                        <DecisionPlaneCanvas
                          network={networkRef.current}
                          data={data}
                          renderTick={renderTick}
                          resetNonce={resetNonce}
                          isTraining={isTraining}
                          inspectedNeuron={inspectedNeuron}
                          showHalfPlanes={showHalfPlanes}
                          addPointMode={addPointMode}
                          selectedPoint={selectedPoint}
                          boundaryHistory={boundaryHistory}
                          stepTransitionFrames={stepTransitionFrames}
                          transitionDurationMs={transitionDurationMs}
                          smoothTransitions={smoothTransitions}
                          showEvolutionTrails={showEvolutionTrails}
                          trainingPace={trainingPace}
                          onChangePace={setTrainingPace}
                          onToggleSmooth={() => setSmoothTransitions((v) => !v)}
                          onToggleTrails={() => setShowEvolutionTrails((v) => !v)}
                          onSelectPoint={setSelectedPoint}
                          onAddPoint={handleAddPoint}
                          onResetInspection={() => setInspectedNeuron(null)}
                        />

                        {/* Canvas Tool Strip: Split Lines + Draw Points */}
                        <div className="pt-3 border-t border-slate-200 flex flex-wrap items-center justify-between gap-2">
                          <button
                            type="button"
                            onClick={() => setShowHalfPlanes((v) => !v)}
                            aria-pressed={showHalfPlanes}
                            className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg border transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                              showHalfPlanes
                                ? 'bg-slate-900 text-white border-slate-900'
                                : 'bg-white text-slate-700 border-slate-200 hover:bg-slate-50'
                            }`}
                          >
                            {showHalfPlanes ? (
                              <Eye className="w-3.5 h-3.5" />
                            ) : (
                              <EyeOff className="w-3.5 h-3.5" />
                            )}
                            <span>Layer 1 Split Lines</span>
                          </button>

                          <div className="flex items-center gap-1 text-xs">
                            <span className="text-slate-500 mr-1">
                              Click plot:
                            </span>
                            <button
                              type="button"
                              onClick={() =>
                                setAddPointMode((m) => (m === 0 ? 'none' : 0))
                              }
                              aria-pressed={addPointMode === 0}
                              className={`px-2 py-1 rounded-md border text-xs font-medium whitespace-nowrap cursor-pointer ${
                                addPointMode === 0
                                  ? 'bg-sky-600 text-white border-sky-600'
                                  : 'bg-white text-slate-700 border-slate-200 hover:bg-slate-50'
                              }`}
                            >
                              + Class A
                            </button>
                            <button
                              type="button"
                              onClick={() =>
                                setAddPointMode((m) => (m === 1 ? 'none' : 1))
                              }
                              aria-pressed={addPointMode === 1}
                              className={`px-2 py-1 rounded-md border text-xs font-medium whitespace-nowrap cursor-pointer ${
                                addPointMode === 1
                                  ? 'bg-amber-600 text-white border-amber-600'
                                  : 'bg-white text-slate-700 border-slate-200 hover:bg-slate-50'
                              }`}
                            >
                              + Class B
                            </button>
                          </div>
                        </div>
                      </>
                    ) : stageView === 'surface3d' ? (
                      <LogitSurface3DCanvas
                        network={networkRef.current}
                        data={data}
                        renderTick={renderTick}
                        inspectedNeuron={inspectedNeuron}
                        selectedPoint={selectedPoint}
                        onSelectPoint={setSelectedPoint}
                        onResetInspection={() => setInspectedNeuron(null)}
                      />
                    ) : (
                      <LatentSpaceCanvas
                        network={networkRef.current}
                        data={data}
                        renderTick={renderTick}
                        selectedLayerIndex={selectedLatentLayer}
                        selectedPoint={selectedPoint}
                        onSelectPoint={setSelectedPoint}
                        onSelectLayer={handleSelectLayerForLatent}
                      />
                    )}
                  </div>
                );
              } else if (panel.id === 'network') {
                content = (
                  <div className="flex flex-col gap-5">
                    <NetworkGraph
                      network={networkRef.current}
                      renderTick={renderTick}
                      inspectedNeuron={inspectedNeuron}
                      activeLatentLayer={
                        stageView === 'latent'
                          ? Math.min(selectedLatentLayer, hiddenLayers.length + 1)
                          : null
                      }
                      onSelectNeuron={handleSelectNeuron}
                      onSelectLayer={handleSelectLayerForLatent}
                      onChangeNeuronCount={handleChangeNeuronCount}
                      onAddHiddenLayer={handleAddHiddenLayer}
                      onRemoveHiddenLayer={handleRemoveHiddenLayer}
                    />

                    {/* Labeled Parameter Sliders */}
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 pt-3 border-t border-slate-200">
                      <label className="flex flex-col gap-1.5">
                        <div className="flex items-center justify-between text-xs">
                          <span className="font-medium text-slate-700">
                            Learning Rate
                          </span>
                          <span className="font-mono tabular-nums text-slate-900">
                            {learningRate.toFixed(3)} / step
                          </span>
                        </div>
                        <input
                          type="range"
                          min={0.005}
                          max={0.08}
                          step={0.005}
                          value={learningRate}
                          onChange={(e) =>
                            setLearningRate(parseFloat(e.target.value))
                          }
                          className="lab-slider w-full"
                        />
                      </label>

                      <label className="flex flex-col gap-1.5">
                        <div className="flex items-center justify-between text-xs">
                          <span className="font-medium text-slate-700">
                            Dataset Noise
                          </span>
                          <span className="font-mono tabular-nums text-slate-900">
                            {noise.toFixed(2)} std
                          </span>
                        </div>
                        <input
                          type="range"
                          min={0}
                          max={0.14}
                          step={0.01}
                          value={noise}
                          onChange={(e) =>
                            handleNoiseChange(parseFloat(e.target.value))
                          }
                          className="lab-slider w-full"
                        />
                      </label>
                    </div>

                    <ActivationAndLossPanel
                      network={networkRef.current}
                      activation={activation}
                      lossHistory={networkRef.current.lossHistory}
                      inspectedNeuron={null}
                    />

                    <GradientNormChart
                      history={networkRef.current.gradientNormHistory}
                      numLayers={networkRef.current.layers.length}
                      renderTick={renderTick}
                    />
                  </div>
                );
              } else {
                content = (
                  <NeuronInspectorPanel
                    network={networkRef.current}
                    renderTick={renderTick}
                    inspectedNeuron={inspectedNeuron}
                    selectedPoint={selectedPoint}
                    layoutSize={isFullWidth ? 'full' : 'half'}
                    embedded
                    onChangeCustomPoint={handleChangeCustomPoint}
                    onPickDatasetSample={handlePickDatasetSample}
                    onSelectNeuron={handleSelectNeuron}
                  />
                );
              }

              return (
                <DockablePanel
                  key={panel.id}
                  id={panel.id}
                  title={meta.title}
                  width={panel.width}
                  colSpanClass={colSpanClass}
                  isFirst={idx === 0}
                  isLast={idx === workspacePanels.length - 1}
                  isActiveInOverlay={
                    layoutOverlay.open && layoutOverlay.activePanelId === panel.id
                  }
                  onOpenOverlayDrag={handleOpenOverlayDrag}
                  onOpenOverlayClick={handleOpenOverlayClick}
                  onMoveEarlier={handleMovePanelEarlier}
                  onMoveLater={handleMovePanelLater}
                  onToggleWidth={handleTogglePanelWidth}
                >
                  {content}
                </DockablePanel>
              );
            })}
          </div>
        </section>

        {/* Guided Progressive Stages */}
        <GuidedStages
          activeStageId={activeStageId}
          onSelectStage={handleSelectStage}
        />

        {/* Concise Geometric Intuition Breakdown */}
        <section
          id="intuition"
          className="pt-6 border-t border-slate-200 grid grid-cols-1 md:grid-cols-3 gap-6 pb-8"
        >
          <div className="flex flex-col gap-1.5">
            <span className="text-xs font-mono text-slate-400">01. First Hidden Layer</span>
            <h3 className="text-base font-semibold text-slate-900">
              Soft Half-Plane Cuts
            </h3>
            <p className="text-sm text-slate-600 leading-relaxed">
              Each neuron computes{' '}
              <code className="text-xs font-mono bg-slate-100 px-1 py-0.5 rounded">
                f(w₁x₁ + w₂x₂ + b)
              </code>
              . Before the bend, its threshold is a straight line separating one side of the plane from the other.
            </p>
          </div>

          <div className="flex flex-col gap-1.5">
            <span className="text-xs font-mono text-slate-400">02. Second Hidden Layer</span>
            <h3 className="text-base font-semibold text-slate-900">
              Combining Cuts Into Regions
            </h3>
            <p className="text-sm text-slate-600 leading-relaxed">
              Without a bend, weighted sums of lines just yield another line. With a bend, Layer 2 weights intersect multiple half-planes into wedges, bands, and closed polygons.
            </p>
          </div>

          <div className="flex flex-col gap-1.5">
            <span className="text-xs font-mono text-slate-400">03. Deeper Layers</span>
            <h3 className="text-base font-semibold text-slate-900">
              Intricate Shapes Like Spirals
            </h3>
            <p className="text-sm text-slate-600 leading-relaxed">
              Later layers union and sculpt those intermediate regions into curved, disjoint pockets capable of wrapping seamlessly around intertwined spiral arms.
            </p>
          </div>
        </section>
        </>
        )}
      </main>

      <WorkspaceLayoutOverlay
        isOpen={layoutOverlay.open}
        panels={workspacePanels}
        activePanelId={layoutOverlay.activePanelId}
        isPointerDragging={layoutOverlay.isPointerDragging}
        pointerPos={layoutOverlay.pointerPos}
        summary={
          {
            datasetName: activeDataset.name,
            stageView,
            accuracyPct,
            architecture: [2, ...hiddenLayers, 1].join(' → '),
            activationName:
              activation === 'linear'
                ? 'Linear'
                : activation === 'tanh'
                  ? 'Tanh'
                  : activation === 'relu'
                    ? 'ReLU'
                    : 'Sigmoid',
            inspectedLabel: inspectedNeuron
              ? `Hidden ${inspectedNeuron.layerIndex + 1} · N${inspectedNeuron.neuronIndex + 1}`
              : 'Output Neuron',
            selectedPointLabel:
              selectedPoint.dataIndex !== null
                ? `#${selectedPoint.dataIndex + 1} (${selectedPoint.x.toFixed(2)}, ${selectedPoint.y.toFixed(2)})`
                : `(${selectedPoint.x.toFixed(2)}, ${selectedPoint.y.toFixed(2)})`,
          } satisfies WorkspaceOverlaySummary
        }
        onSelectCard={(id) =>
          setLayoutOverlay((cur) => ({
            ...cur,
            activePanelId: id,
            isPointerDragging: false,
            pointerPos: null,
          }))
        }
        onStartCardDrag={(id, pos) =>
          setLayoutOverlay((cur) => ({
            ...cur,
            activePanelId: id,
            isPointerDragging: true,
            pointerPos: pos,
          }))
        }
        onUpdatePointerPos={(pos) =>
          setLayoutOverlay((cur) => ({
            ...cur,
            pointerPos: pos,
          }))
        }
        onDropInQuadrant={handleDropPanelInQuadrant}
        onResetDefault={() => {
          handleApplyPreset('default');
          handleCloseLayoutOverlay();
        }}
        onClose={handleCloseLayoutOverlay}
      />

      <AssistantChatDrawer
        isOpen={isChatOpen}
        onClose={() => setIsChatOpen(false)}
        snapshot={assistantSnapshot}
      />
    </div>
  );
}
