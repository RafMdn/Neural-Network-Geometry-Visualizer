import React, { useCallback, useEffect, useRef, useState } from 'react';
import { History, Pause, Play, Radio, Waves } from 'lucide-react';
import type { DataPoint } from '../nn/datasets';
import {
  computeHalfPlaneLine,
  evaluateFieldGrid,
  forwardSample,
  type NetworkModel,
} from '../nn/network';
import {
  findNearestDataPoint,
  formatSelectedPointShortLabel,
  selectPointFromPlaneClick,
  type SelectedPoint,
} from '../nn/pointSelection';
import {
  TRAINING_PACE_CONFIGS,
  clamp01,
  easeOutCubic,
  extractIsoContourSegments,
  extractLayer1Params,
  interpolateFieldGrids,
  interpolateLayer1Params,
  sampleBoundaryHistory,
  selectGhostTrailKeyframes,
  type BoundaryKeyframe,
  type ContourSegment,
  type TrainingPace,
} from '../nn/boundaryAnimation';

export interface InspectedNeuron {
  layerIndex: number;
  neuronIndex: number;
}

export const DECISION_FIELD_RES = 112;
export const DECISION_FIELD_BOUND = 1.05;

interface DecisionPlaneCanvasProps {
  network: NetworkModel;
  data: DataPoint[];
  renderTick: number;
  resetNonce: number;
  isTraining: boolean;
  inspectedNeuron: InspectedNeuron | null;
  showHalfPlanes: boolean;
  addPointMode: 'none' | 0 | 1;
  selectedPoint: SelectedPoint;
  boundaryHistory: BoundaryKeyframe[];
  /** Optional multi-keyframe micro-sequence to glide through on Step +15 */
  stepTransitionFrames: BoundaryKeyframe[] | null;
  transitionDurationMs: number;
  smoothTransitions: boolean;
  showEvolutionTrails: boolean;
  trainingPace: TrainingPace;
  onChangePace: (pace: TrainingPace) => void;
  onToggleSmooth: () => void;
  onToggleTrails: () => void;
  onSelectPoint: (pt: SelectedPoint) => void;
  onAddPoint: (x: number, y: number, label: 0 | 1) => void;
  onResetInspection: () => void;
}

// Diverging scientific color ramp:
// 0.0 -> Azure (#0284C7), 0.5 -> Clean Off-White (#F8FAFC), 1.0 -> Amber (#D97706)
function sampleColorRamp(t: number): [number, number, number] {
  const clamped = t < 0 ? 0 : t > 1 ? 1 : t;
  if (clamped < 0.5) {
    const u = clamped * 2;
    const r = Math.round(14 + (248 - 14) * u);
    const g = Math.round(135 + (250 - 135) * u);
    const b = Math.round(201 + (252 - 201) * u);
    return [r, g, b];
  } else {
    const u = (clamped - 0.5) * 2;
    const r = Math.round(248 + (217 - 248) * u);
    const g = Math.round(250 + (119 - 250) * u);
    const b = Math.round(252 + (6 - 252) * u);
    return [r, g, b];
  }
}

const contourCache = new WeakMap<Float32Array, ContourSegment[]>();

function getCachedContour(grid: Float32Array, res: number): ContourSegment[] {
  const hit = contourCache.get(grid);
  if (hit) return hit;
  const computed = extractIsoContourSegments(grid, res, 0.5);
  contourCache.set(grid, computed);
  return computed;
}

export const DecisionPlaneCanvas: React.FC<DecisionPlaneCanvasProps> = ({
  network,
  data,
  renderTick,
  resetNonce,
  isTraining,
  inspectedNeuron,
  showHalfPlanes,
  addPointMode,
  selectedPoint,
  boundaryHistory,
  stepTransitionFrames,
  transitionDurationMs,
  smoothTransitions,
  showEvolutionTrails,
  trainingPace,
  onChangePace,
  onToggleSmooth,
  onToggleTrails,
  onSelectPoint,
  onAddPoint,
  onResetInspection,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const offscreenRef = useRef<HTMLCanvasElement | null>(null);
  const imgDataRef = useRef<ImageData | null>(null);

  // Persistent reusable buffers for zero-GC 60fps canvas animation
  const displayGridRef = useRef<Float32Array | null>(null);
  const displayL1Ref = useRef<Float64Array | null>(null);
  const lastResetNonceRef = useRef<number>(resetNonce);
  const lastInspectedKeyRef = useRef<string>('output');
  const liveAnimRafRef = useRef<number>(0);

  // History replay & scrub state (canvas runs at 60fps; UI readout syncs at ~16fps to avoid React re-render storm)
  const [replayProgress, setReplayProgress] = useState<number | null>(null);
  const [isReplaying, setIsReplaying] = useState<boolean>(false);
  const replayProgressRef = useRef<number | null>(null);
  const replayRafRef = useRef<number>(0);

  const [hoverProbe, setHoverProbe] = useState<{
    x: number;
    y: number;
    prob: number;
    dataIndex: number | null;
  } | null>(null);

  // Keep latest render-overlay props accessible to rAF draw loop without restarting animations
  const overlayPropsRef = useRef({
    data,
    inspectedNeuron,
    showHalfPlanes,
    selectedPoint,
    hoverDataIndex: hoverProbe?.dataIndex ?? null,
    showEvolutionTrails,
    boundaryHistory,
  });
  overlayPropsRef.current = {
    data,
    inspectedNeuron,
    showHalfPlanes,
    selectedPoint,
    hoverDataIndex: hoverProbe?.dataIndex ?? null,
    showEvolutionTrails,
    boundaryHistory,
  };

  // Exit replay automatically when training starts, dataset resets, or user inspects a single neuron
  useEffect(() => {
    if (isTraining || inspectedNeuron !== null || boundaryHistory.length <= 1) {
      if (replayRafRef.current) {
        cancelAnimationFrame(replayRafRef.current);
        replayRafRef.current = 0;
      }
      replayProgressRef.current = null;
      setIsReplaying(false);
      setReplayProgress(null);
    }
  }, [isTraining, inspectedNeuron, resetNonce, boundaryHistory.length]);

  const drawFrame = useCallback(
    (
      grid: Float32Array,
      layer1Params: Float64Array | null,
      trailAnchorIndex: number | null
    ) => {
      const canvas = canvasRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      const {
        data: pts,
        inspectedNeuron: inspected,
        showHalfPlanes: halfPlanes,
        selectedPoint: selPt,
        hoverDataIndex,
        showEvolutionTrails: trailsEnabled,
        boundaryHistory: history,
      } = overlayPropsRef.current;

      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const displaySize = 460;
      if (canvas.width !== displaySize * dpr || canvas.height !== displaySize * dpr) {
        canvas.width = displaySize * dpr;
        canvas.height = displaySize * dpr;
      }

      if (!offscreenRef.current) {
        offscreenRef.current = document.createElement('canvas');
        offscreenRef.current.width = DECISION_FIELD_RES;
        offscreenRef.current.height = DECISION_FIELD_RES;
      }
      const offscreen = offscreenRef.current;
      const offCtx = offscreen.getContext('2d');
      if (!offCtx) return;

      if (!imgDataRef.current) {
        imgDataRef.current = offCtx.createImageData(
          DECISION_FIELD_RES,
          DECISION_FIELD_RES
        );
      }
      const imgData = imgDataRef.current;
      const buf = imgData.data;

      for (let i = 0; i < grid.length; i++) {
        const [r, g, b] = sampleColorRamp(grid[i]);
        const p = i * 4;
        buf[p] = r;
        buf[p + 1] = g;
        buf[p + 2] = b;
        buf[p + 3] = 255;
      }
      offCtx.putImageData(imgData, 0, 0);

      ctx.save();
      ctx.scale(dpr, dpr);
      ctx.clearRect(0, 0, displaySize, displaySize);

      // 1. Smooth bilinear heatmap
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = 'high';
      ctx.drawImage(offscreen, 0, 0, displaySize, displaySize);

      const bound = DECISION_FIELD_BOUND;
      const toPxX = (x: number) => ((x + bound) / (2 * bound)) * displaySize;
      const toPxY = (y: number) => ((bound - y) / (2 * bound)) * displaySize;
      const cellScale = displaySize / (DECISION_FIELD_RES - 1);

      // 2. Subtle coordinate axes (x = 0, y = 0)
      ctx.strokeStyle = 'rgba(15, 23, 42, 0.13)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(toPxX(0), 0);
      ctx.lineTo(toPxX(0), displaySize);
      ctx.moveTo(0, toPxY(0));
      ctx.lineTo(displaySize, toPxY(0));
      ctx.stroke();

      // 3. Ghost evolution trails (previous 0.5 iso-contours) in Output view
      if (
        trailsEnabled &&
        inspected === null &&
        trailAnchorIndex !== null &&
        history.length >= 2
      ) {
        const trails = selectGhostTrailKeyframes(history, trailAnchorIndex, 4);
        for (let tIdx = 0; tIdx < trails.length; tIdx++) {
          const { keyframe, opacity } = trails[tIdx];
          const segs = getCachedContour(keyframe.grid, DECISION_FIELD_RES);
          if (segs.length === 0) continue;
          ctx.save();
          ctx.strokeStyle = `rgba(30, 64, 175, ${(opacity * 0.85).toFixed(3)})`;
          ctx.lineWidth = 1.15;
          ctx.lineCap = 'round';
          ctx.setLineDash([5, 4]);
          ctx.beginPath();
          for (let s = 0; s < segs.length; s++) {
            const seg = segs[s];
            ctx.moveTo(seg.x1 * cellScale, seg.y1 * cellScale);
            ctx.lineTo(seg.x2 * cellScale, seg.y2 * cellScale);
          }
          ctx.stroke();
          ctx.restore();
        }
      }

      // 4. Crisp sub-pixel Marching Squares 0.5 decision boundary contour
      const activeSegments = extractIsoContourSegments(
        grid,
        DECISION_FIELD_RES,
        0.5
      );
      if (activeSegments.length > 0) {
        ctx.save();
        ctx.lineCap = 'round';
        ctx.beginPath();
        for (let s = 0; s < activeSegments.length; s++) {
          const seg = activeSegments[s];
          ctx.moveTo(seg.x1 * cellScale, seg.y1 * cellScale);
          ctx.lineTo(seg.x2 * cellScale, seg.y2 * cellScale);
        }
        // Subtle white halo for contrast over deep Azure/Amber
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.58)';
        ctx.lineWidth = 3.6;
        ctx.stroke();
        // Crisp slate decision contour
        ctx.strokeStyle = 'rgba(15, 23, 42, 0.86)';
        ctx.lineWidth = 1.85;
        ctx.stroke();
        ctx.restore();
      }

      // 5. Smoothly interpolated Layer 1 half-plane split lines
      const isInspectingL1 = inspected !== null && inspected.layerIndex === 0;
      if ((halfPlanes || isInspectingL1) && layer1Params && layer1Params.length >= 3) {
        const neuronCount = Math.floor(layer1Params.length / 3);
        for (let n = 0; n < neuronCount; n++) {
          const w1 = layer1Params[n * 3];
          const w2 = layer1Params[n * 3 + 1];
          const b = layer1Params[n * 3 + 2];
          const seg = computeHalfPlaneLine(w1, w2, b, bound);
          if (!seg) continue;

          const isFocused = isInspectingL1 && inspected?.neuronIndex === n;
          ctx.save();
          ctx.beginPath();
          ctx.moveTo(toPxX(seg.x1), toPxY(seg.y1));
          ctx.lineTo(toPxX(seg.x2), toPxY(seg.y2));
          if (isFocused) {
            ctx.strokeStyle = '#0f172a';
            ctx.lineWidth = 2.4;
            ctx.setLineDash([]);
          } else {
            ctx.strokeStyle = 'rgba(15, 23, 42, 0.45)';
            ctx.lineWidth = 1.25;
            ctx.setLineDash([5, 4]);
          }
          ctx.stroke();
          ctx.restore();
        }
      }

      // 6. Data points (Class A = Azure circle, Class B = Amber diamond)
      const dimPoints = inspected !== null;
      for (let i = 0; i < pts.length; i++) {
        if (selPt.dataIndex === i) continue;
        const pt = pts[i];
        const px = toPxX(pt.x);
        const py = toPxY(pt.y);
        const isHovered = hoverDataIndex === i;

        ctx.save();
        ctx.globalAlpha = isHovered ? 1 : dimPoints ? 0.62 : 0.96;

        if (pt.label === 0) {
          ctx.beginPath();
          ctx.arc(px, py, isHovered ? 5.6 : 4.4, 0, Math.PI * 2);
          ctx.fillStyle = '#0284c7';
          ctx.fill();
          ctx.lineWidth = isHovered ? 2 : 1.5;
          ctx.strokeStyle = isHovered ? '#0f172a' : '#ffffff';
          ctx.stroke();
        } else {
          const r = isHovered ? 6.4 : 5.2;
          ctx.beginPath();
          ctx.moveTo(px, py - r);
          ctx.lineTo(px + r, py);
          ctx.lineTo(px, py + r);
          ctx.lineTo(px - r, py);
          ctx.closePath();
          ctx.fillStyle = '#d97706';
          ctx.fill();
          ctx.lineWidth = isHovered ? 2 : 1.5;
          ctx.strokeStyle = isHovered ? '#0f172a' : '#ffffff';
          ctx.stroke();
        }
        ctx.restore();
      }

      // 7. Synchronized Selected Point target ring, guides & callout
      {
        const px = toPxX(selPt.x);
        const py = toPxY(selPt.y);

        ctx.save();
        ctx.strokeStyle = 'rgba(15, 23, 42, 0.28)';
        ctx.lineWidth = 1;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(px, py + 11);
        ctx.lineTo(px, displaySize);
        ctx.moveTo(0, py);
        ctx.lineTo(px - 11, py);
        ctx.stroke();
        ctx.setLineDash([]);

        ctx.strokeStyle = 'rgba(255, 255, 255, 0.96)';
        ctx.lineWidth = 4.2;
        ctx.beginPath();
        ctx.arc(px, py, 10.5, 0, Math.PI * 2);
        ctx.stroke();

        ctx.strokeStyle = '#0f172a';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(px, py, 10.5, 0, Math.PI * 2);
        ctx.moveTo(px - 15.5, py);
        ctx.lineTo(px - 8, py);
        ctx.moveTo(px + 8, py);
        ctx.lineTo(px + 15.5, py);
        ctx.moveTo(px, py - 15.5);
        ctx.lineTo(px, py - 8);
        ctx.moveTo(px, py + 8);
        ctx.lineTo(px, py + 15.5);
        ctx.stroke();

        if (selPt.dataIndex !== null && selPt.trueLabel !== null) {
          if (selPt.trueLabel === 0) {
            ctx.beginPath();
            ctx.arc(px, py, 6, 0, Math.PI * 2);
            ctx.fillStyle = '#0284c7';
            ctx.fill();
            ctx.lineWidth = 2;
            ctx.strokeStyle = '#ffffff';
            ctx.stroke();
          } else {
            const r = 7;
            ctx.beginPath();
            ctx.moveTo(px, py - r);
            ctx.lineTo(px + r, py);
            ctx.lineTo(px, py + r);
            ctx.lineTo(px - r, py);
            ctx.closePath();
            ctx.fillStyle = '#d97706';
            ctx.fill();
            ctx.lineWidth = 2;
            ctx.strokeStyle = '#ffffff';
            ctx.stroke();
          }
        } else {
          ctx.beginPath();
          ctx.arc(px, py, 4.2, 0, Math.PI * 2);
          ctx.fillStyle = '#0f172a';
          ctx.fill();
          ctx.lineWidth = 1.8;
          ctx.strokeStyle = '#ffffff';
          ctx.stroke();
        }

        const shortLabel = formatSelectedPointShortLabel(selPt);
        const tagText = `${shortLabel} (${selPt.x.toFixed(2)}, ${selPt.y.toFixed(2)})`;
        ctx.font = '600 10.5px ui-monospace, SFMono-Regular, Menlo, monospace';
        const padX = 6;
        const boxW = ctx.measureText(tagText).width + padX * 2;
        const boxH = 19;

        const preferRight = px + 16 + boxW < displaySize - 8;
        const boxX = preferRight
          ? Math.min(displaySize - boxW - 8, px + 14)
          : Math.max(8, px - 14 - boxW);
        const boxY =
          py - boxH - 10 > 24
            ? py - boxH - 8
            : Math.min(displaySize - boxH - 26, py + 12);

        ctx.fillStyle = 'rgba(15, 23, 42, 0.92)';
        ctx.beginPath();
        ctx.roundRect(boxX, boxY, boxW, boxH, 5);
        ctx.fill();

        ctx.fillStyle = '#ffffff';
        ctx.textBaseline = 'middle';
        ctx.fillText(tagText, boxX + padX, boxY + boxH / 2 + 0.5);
        ctx.restore();
      }

      ctx.restore();
    },
    []
  );

  // Live mode: smooth interpolation animation whenever the network trains or steps
  useEffect(() => {
    if (replayProgressRef.current !== null) return;

    if (liveAnimRafRef.current) {
      cancelAnimationFrame(liveAnimRafRef.current);
      liveAnimRafRef.current = 0;
    }

    const inspectedKey = inspectedNeuron
      ? `${inspectedNeuron.layerIndex}:${inspectedNeuron.neuronIndex}`
      : 'output';

    const didReset = lastResetNonceRef.current !== resetNonce;
    const didSwitchNeuron = lastInspectedKeyRef.current !== inspectedKey;
    lastResetNonceRef.current = resetNonce;
    lastInspectedKeyRef.current = inspectedKey;

    const latestHistoryFrame =
      inspectedNeuron === null && boundaryHistory.length > 0
        ? boundaryHistory[boundaryHistory.length - 1]
        : null;

    const targetGrid =
      latestHistoryFrame && latestHistoryFrame.epoch === network.epoch
        ? latestHistoryFrame.grid
        : evaluateFieldGrid(
            network,
            DECISION_FIELD_RES,
            DECISION_FIELD_BOUND,
            inspectedNeuron
          );

    const targetL1 =
      latestHistoryFrame && latestHistoryFrame.epoch === network.epoch
        ? latestHistoryFrame.layer1Params
        : extractLayer1Params(network);

    const trailAnchor =
      inspectedNeuron === null && boundaryHistory.length >= 2
        ? boundaryHistory.length - 1
        : null;

    const shouldSnap =
      !smoothTransitions ||
      didReset ||
      didSwitchNeuron ||
      transitionDurationMs <= 0 ||
      !displayGridRef.current ||
      displayGridRef.current.length !== targetGrid.length;

    if (shouldSnap) {
      const nextGrid = new Float32Array(targetGrid);
      const nextL1 = targetL1 ? new Float64Array(targetL1) : null;
      displayGridRef.current = nextGrid;
      displayL1Ref.current = nextL1;
      drawFrame(nextGrid, nextL1, trailAnchor);
      return;
    }

    // Multi-keyframe smooth morph for Step +15 (glides through intermediate epochs)
    if (
      inspectedNeuron === null &&
      stepTransitionFrames &&
      stepTransitionFrames.length >= 2
    ) {
      const frames = stepTransitionFrames;
      const startTime = performance.now();
      const duration = Math.max(120, transitionDurationMs);
      const scratchGrid =
        displayGridRef.current ?? new Float32Array(targetGrid.length);
      const scratchL1 = targetL1 ? new Float64Array(targetL1.length) : null;

      const animateStepSeq = (now: number) => {
        const rawT = clamp01((now - startTime) / duration);
        const easedT = easeOutCubic(rawT);
        const sampled = sampleBoundaryHistory(frames, easedT, scratchGrid, scratchL1);
        if (sampled) {
          displayGridRef.current = sampled.grid;
          displayL1Ref.current = sampled.layer1Params;
          drawFrame(sampled.grid, sampled.layer1Params, trailAnchor);
        }
        if (rawT < 1) {
          liveAnimRafRef.current = requestAnimationFrame(animateStepSeq);
        } else {
          liveAnimRafRef.current = 0;
        }
      };

      liveAnimRafRef.current = requestAnimationFrame(animateStepSeq);
      return () => {
        if (liveAnimRafRef.current) {
          cancelAnimationFrame(liveAnimRafRef.current);
          liveAnimRafRef.current = 0;
        }
      };
    }

    // Standard smooth interpolation from current in-flight display grid to new target
    const fromGrid = new Float32Array(displayGridRef.current!);
    const fromL1 = displayL1Ref.current
      ? new Float64Array(displayL1Ref.current)
      : null;
    const scratchGrid = displayGridRef.current!;
    const scratchL1 = targetL1 ? new Float64Array(targetL1.length) : null;
    const startTime = performance.now();
    const duration = Math.max(32, transitionDurationMs);
    const useLinearVelocity = isTraining;

    const animateToTarget = (now: number) => {
      const rawT = clamp01((now - startTime) / duration);
      const t = useLinearVelocity ? rawT : easeOutCubic(rawT);
      const nextGrid = interpolateFieldGrids(fromGrid, targetGrid, t, scratchGrid);
      const nextL1 = interpolateLayer1Params(fromL1, targetL1, t, scratchL1);
      displayGridRef.current = nextGrid;
      displayL1Ref.current = nextL1;
      drawFrame(nextGrid, nextL1, trailAnchor);

      if (rawT < 1) {
        liveAnimRafRef.current = requestAnimationFrame(animateToTarget);
      } else {
        liveAnimRafRef.current = 0;
      }
    };

    liveAnimRafRef.current = requestAnimationFrame(animateToTarget);
    return () => {
      if (liveAnimRafRef.current) {
        cancelAnimationFrame(liveAnimRafRef.current);
        liveAnimRafRef.current = 0;
      }
    };
  }, [
    network,
    renderTick,
    resetNonce,
    inspectedNeuron,
    boundaryHistory,
    stepTransitionFrames,
    transitionDurationMs,
    smoothTransitions,
    isTraining,
    drawFrame,
  ]);

  // Redraw overlay changes immediately (selected point, hover highlight, split lines, trails) without restarting field interpolation
  useEffect(() => {
    if (replayProgressRef.current !== null) {
      const sampled = sampleBoundaryHistory(
        boundaryHistory,
        replayProgressRef.current,
        displayGridRef.current ?? undefined,
        displayL1Ref.current
      );
      if (sampled) {
        displayGridRef.current = sampled.grid;
        displayL1Ref.current = sampled.layer1Params;
        drawFrame(sampled.grid, sampled.layer1Params, sampled.toIndex);
      }
      return;
    }

    if (displayGridRef.current && liveAnimRafRef.current === 0) {
      const trailAnchor =
        inspectedNeuron === null && boundaryHistory.length >= 2
          ? boundaryHistory.length - 1
          : null;
      drawFrame(displayGridRef.current, displayL1Ref.current, trailAnchor);
    }
  }, [
    data,
    showHalfPlanes,
    showEvolutionTrails,
    selectedPoint.x,
    selectedPoint.y,
    selectedPoint.dataIndex,
    selectedPoint.trueLabel,
    hoverProbe?.dataIndex,
    boundaryHistory,
    inspectedNeuron,
    drawFrame,
  ]);

  // Draw canvas at a continuous normalized replay position in [0, 1]
  const renderAtReplayProgress = useCallback(
    (progress: number) => {
      const history = overlayPropsRef.current.boundaryHistory;
      if (history.length < 2) return;
      const u = clamp01(progress);
      replayProgressRef.current = u;

      const sampled = sampleBoundaryHistory(
        history,
        u,
        displayGridRef.current ?? undefined,
        displayL1Ref.current
      );
      if (!sampled) return;

      displayGridRef.current = sampled.grid;
      displayL1Ref.current = sampled.layer1Params;
      drawFrame(sampled.grid, sampled.layer1Params, sampled.toIndex);
    },
    [drawFrame]
  );

  // Smooth wall-clock 60fps Epoch Evolution Replay loop with throttled (~16fps) React UI sync
  useEffect(() => {
    if (!isReplaying || boundaryHistory.length < 2) return;

    if (liveAnimRafRef.current) {
      cancelAnimationFrame(liveAnimRafRef.current);
      liveAnimRafRef.current = 0;
    }

    const startProgress =
      replayProgressRef.current === null || replayProgressRef.current >= 0.995
        ? 0
        : replayProgressRef.current;

    const baseDurationMs =
      trainingPace === 'slow' ? 4200 : trainingPace === 'fast' ? 1800 : 2800;
    const remainingDurationMs = Math.max(
      400,
      baseDurationMs * (1 - startProgress)
    );

    const startTime = performance.now();
    let lastUiSync = startTime;
    renderAtReplayProgress(startProgress);
    setReplayProgress(startProgress);

    const tickReplay = (now: number) => {
      const elapsed = Math.max(0, now - startTime);
      const frac = clamp01(elapsed / remainingDurationMs);
      const curProgress = clamp01(
        startProgress + (1 - startProgress) * frac
      );

      renderAtReplayProgress(curProgress);

      if (curProgress >= 1) {
        replayRafRef.current = 0;
        setReplayProgress(1);
        setIsReplaying(false);
        return;
      }

      if (now - lastUiSync >= 64) {
        lastUiSync = now;
        setReplayProgress(curProgress);
      }

      replayRafRef.current = requestAnimationFrame(tickReplay);
    };

    replayRafRef.current = requestAnimationFrame(tickReplay);
    return () => {
      if (replayRafRef.current) {
        cancelAnimationFrame(replayRafRef.current);
        replayRafRef.current = 0;
      }
    };
  }, [isReplaying, boundaryHistory.length, trainingPace, renderAtReplayProgress]);

  const handleToggleReplay = () => {
    if (boundaryHistory.length < 2) return;
    if (isReplaying) {
      setIsReplaying(false);
      if (replayProgressRef.current !== null) {
        setReplayProgress(replayProgressRef.current);
      }
      return;
    }
    const startFrom =
      replayProgressRef.current === null || replayProgressRef.current >= 0.995
        ? 0
        : replayProgressRef.current;
    replayProgressRef.current = startFrom;
    setReplayProgress(startFrom);
    setIsReplaying(true);
  };

  const handleScrubChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (boundaryHistory.length < 2) return;
    const u = parseFloat(e.target.value) / 1000;
    if (isReplaying) {
      setIsReplaying(false);
    }
    if (u >= 0.999) {
      // Snapping to the rightmost end returns seamlessly to Live mode
      replayProgressRef.current = null;
      setReplayProgress(null);
      const last = boundaryHistory[boundaryHistory.length - 1];
      displayGridRef.current = new Float32Array(last.grid);
      displayL1Ref.current = last.layer1Params
        ? new Float64Array(last.layer1Params)
        : null;
      drawFrame(displayGridRef.current, displayL1Ref.current, boundaryHistory.length - 1);
      return;
    }
    setReplayProgress(u);
    renderAtReplayProgress(u);
  };

  const handleReturnLive = () => {
    if (replayRafRef.current) {
      cancelAnimationFrame(replayRafRef.current);
      replayRafRef.current = 0;
    }
    setIsReplaying(false);
    replayProgressRef.current = null;
    setReplayProgress(null);
    if (boundaryHistory.length > 0) {
      const last = boundaryHistory[boundaryHistory.length - 1];
      displayGridRef.current = new Float32Array(last.grid);
      displayL1Ref.current = last.layer1Params
        ? new Float64Array(last.layer1Params)
        : null;
      drawFrame(
        displayGridRef.current,
        displayL1Ref.current,
        boundaryHistory.length >= 2 ? boundaryHistory.length - 1 : null
      );
    }
  };

  const clientToDomain = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return null;
    const rect = canvas.getBoundingClientRect();
    const nx = (e.clientX - rect.left) / rect.width;
    const ny = (e.clientY - rect.top) / rect.height;
    const x = -DECISION_FIELD_BOUND + nx * (2 * DECISION_FIELD_BOUND);
    const y = DECISION_FIELD_BOUND - ny * (2 * DECISION_FIELD_BOUND);
    return { x, y };
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const pt = clientToDomain(e);
    if (!pt) return;
    const nearest =
      addPointMode === 'none' ? findNearestDataPoint(data, pt.x, pt.y) : null;
    const evalX = nearest ? nearest.point.x : pt.x;
    const evalY = nearest ? nearest.point.y : pt.y;
    const cache = forwardSample(network, evalX, evalY);
    const targetLayer = inspectedNeuron
      ? inspectedNeuron.layerIndex
      : network.layers.length - 1;
    const targetNeuron = inspectedNeuron ? inspectedNeuron.neuronIndex : 0;
    const val = cache.activations[targetLayer + 1]?.[targetNeuron] ?? cache.outputProb;
    setHoverProbe({
      x: evalX,
      y: evalY,
      prob: val,
      dataIndex: nearest ? nearest.index : null,
    });
  };

  const handleClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const pt = clientToDomain(e);
    if (!pt) return;
    if (addPointMode === 'none') {
      onSelectPoint(selectPointFromPlaneClick(data, pt.x, pt.y));
      return;
    }
    onAddPoint(pt.x, pt.y, addPointMode);
  };

  const isOutputView = inspectedNeuron === null;
  const isHistoricalView = replayProgress !== null && isOutputView;
  const maxRecordedEpoch =
    boundaryHistory.length > 0
      ? boundaryHistory[boundaryHistory.length - 1].epoch
      : network.epoch;
  const sampledReplayMeta =
    replayProgress !== null && boundaryHistory.length >= 2
      ? sampleBoundaryHistory(boundaryHistory, replayProgress)
      : null;
  const displayedReplayEpoch = sampledReplayMeta
    ? Math.round(sampledReplayMeta.epoch)
    : maxRecordedEpoch;
  const displayedReplayAccPct = sampledReplayMeta
    ? Math.round(sampledReplayMeta.accuracy * 100)
    : null;

  const layerLabel = inspectedNeuron
    ? inspectedNeuron.layerIndex === network.layers.length - 1
      ? 'Output Neuron'
      : `Hidden Layer ${inspectedNeuron.layerIndex + 1} · Neuron ${inspectedNeuron.neuronIndex + 1}`
    : 'Final Output Boundary';

  const layerRoleHint = inspectedNeuron
    ? inspectedNeuron.layerIndex === 0
      ? 'Splits the plane along one straight half-plane line'
      : inspectedNeuron.layerIndex === network.layers.length - 1
        ? 'Combines earlier regions into the final classification'
        : 'Combines previous layer cuts into a bounded region'
    : 'Combined output of all layers across the 2D input plane';

  return (
    <div
      className="flex flex-col gap-3"
      data-selected-point-index={selectedPoint.dataIndex ?? 'custom'}
      data-selected-point-coords={`${selectedPoint.x.toFixed(2)},${selectedPoint.y.toFixed(2)}`}
      data-boundary-keyframes={boundaryHistory.length}
      data-replay-mode={isHistoricalView ? 'replay' : 'live'}
      data-smooth-transitions={smoothTransitions ? 'on' : 'off'}
      data-evolution-trails={showEvolutionTrails ? 'on' : 'off'}
    >
      <div className="flex items-center justify-between gap-2 min-h-[32px]">
        <div className="min-w-0">
          <div className="flex items-center gap-2 text-sm font-semibold text-slate-900">
            <span className="truncate">{layerLabel}</span>
          </div>
          <p className="text-xs text-slate-500 truncate">{layerRoleHint}</p>
        </div>
        {!isOutputView && (
          <button
            type="button"
            onClick={onResetInspection}
            className="px-2.5 py-1 text-xs font-medium text-sky-700 bg-sky-50 border border-sky-200 rounded-md hover:bg-sky-100 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            Back to Output
          </button>
        )}
      </div>

      <div className="relative w-full max-w-[500px] mx-auto aspect-square rounded-xl border border-slate-200 bg-white overflow-hidden shadow-xs">
        <canvas
          ref={canvasRef}
          data-testid="decision-plane-canvas"
          onMouseMove={handleMouseMove}
          onMouseLeave={() => setHoverProbe(null)}
          onClick={handleClick}
          className={`w-full h-full block ${
            hoverProbe?.dataIndex !== null && hoverProbe !== null
              ? 'cursor-pointer'
              : 'cursor-crosshair'
          }`}
        />

        {/* Replay mode indicator inside canvas top-right */}
        {isHistoricalView && (
          <div
            data-testid="replay-epoch-badge"
            className="pointer-events-none absolute top-2 right-2.5 px-2 py-1 rounded-md bg-slate-900/90 text-white text-[11px] font-mono tabular-nums shadow-xs"
          >
            Replay · Ep {displayedReplayEpoch}
            {displayedReplayAccPct !== null ? ` · ${displayedReplayAccPct}% acc` : ''}
          </div>
        )}

        {/* Subtle axis edge markers */}
        <span className="pointer-events-none absolute bottom-1.5 right-2.5 text-[11px] font-mono text-slate-600/80 bg-white/75 px-1 rounded">
          x₁
        </span>
        <span className="pointer-events-none absolute top-1.5 left-2.5 text-[11px] font-mono text-slate-600/80 bg-white/75 px-1 rounded">
          x₂
        </span>

        {/* Live hover readout (does not overwrite the selected point) */}
        {hoverProbe && (
          <div className="pointer-events-none absolute bottom-2 left-2.5 px-2 py-1 rounded bg-white/95 border border-slate-200 text-[11px] font-mono tabular-nums text-slate-700">
            {hoverProbe.dataIndex !== null ? `#${hoverProbe.dataIndex + 1} · ` : ''}
            ({hoverProbe.x.toFixed(2)}, {hoverProbe.y.toFixed(2)}) · val{' '}
            {hoverProbe.prob.toFixed(2)}
          </div>
        )}
      </div>

      {/* Clean unboxed legend & coordinate note */}
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-600">
        <div className="flex items-center gap-3">
          <span className="inline-flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-full bg-sky-600 inline-block" aria-hidden="true" />
            <span>Class A</span>
          </span>
          <span className="text-slate-300" aria-hidden="true">·</span>
          <span className="inline-flex items-center gap-1.5">
            <span
              className="w-2.5 h-2.5 bg-amber-600 inline-block rotate-45"
              aria-hidden="true"
            />
            <span>Class B</span>
          </span>
        </div>
        <span className="font-mono text-[11px] text-slate-500">
          Domain [-1, +1]² ·{' '}
          {addPointMode === 'none' ? 'Click any point to select' : 'Click to add point'}
        </span>
      </div>

      {/* Smooth Boundary Evolution & Replay Strip */}
      <div
        className="pt-3 border-t border-slate-200 flex flex-col gap-2.5"
        data-testid="boundary-evolution-controls"
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <span className="text-xs font-medium text-slate-600">
              Evolution Pace
            </span>
            <div
              role="group"
              aria-label="Training boundary animation pace"
              className="inline-flex items-center gap-0.5 p-0.5 bg-slate-100 rounded-lg"
            >
              {(['slow', 'normal', 'fast'] as TrainingPace[]).map((paceId) => {
                const cfg = TRAINING_PACE_CONFIGS[paceId];
                const active = trainingPace === paceId;
                return (
                  <button
                    key={paceId}
                    type="button"
                    onClick={() => onChangePace(paceId)}
                    aria-pressed={active}
                    className={`px-2 py-1 text-[11px] font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                      active
                        ? 'bg-white text-slate-900 shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    {cfg.label}
                  </button>
                );
              })}
            </div>
          </div>

          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={onToggleSmooth}
              aria-pressed={smoothTransitions}
              title="Smoothly interpolate the decision boundary between training epochs"
              className={`inline-flex items-center gap-1 px-2.5 py-1 text-[11px] font-medium rounded-md border transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                smoothTransitions
                  ? 'bg-sky-50 text-sky-700 border-sky-200'
                  : 'bg-white text-slate-600 border-slate-200 hover:bg-slate-50'
              }`}
            >
              <Waves className="w-3.5 h-3.5" />
              <span>Smooth</span>
            </button>

            <button
              type="button"
              onClick={onToggleTrails}
              aria-pressed={showEvolutionTrails}
              title="Overlay fading contour trails from recent epochs"
              className={`inline-flex items-center gap-1 px-2.5 py-1 text-[11px] font-medium rounded-md border transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                showEvolutionTrails
                  ? 'bg-slate-900 text-white border-slate-900'
                  : 'bg-white text-slate-600 border-slate-200 hover:bg-slate-50'
              }`}
            >
              <History className="w-3.5 h-3.5" />
              <span>Trails</span>
            </button>
          </div>
        </div>

        {/* Recorded Epoch Timeline & Smooth Replay Scrubber */}
        {isOutputView && boundaryHistory.length >= 2 ? (
          <div className="flex items-center gap-2.5">
            <button
              type="button"
              onClick={handleToggleReplay}
              data-testid="replay-evolution-btn"
              className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium rounded-lg border transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                isReplaying
                  ? 'bg-slate-900 text-white border-slate-900'
                  : 'bg-white text-slate-700 border-slate-200 hover:bg-slate-50'
              }`}
            >
              {isReplaying ? (
                <>
                  <Pause className="w-3.5 h-3.5" />
                  <span>Pause</span>
                </>
              ) : (
                <>
                  <Play className="w-3.5 h-3.5 text-sky-600" />
                  <span>Replay</span>
                </>
              )}
            </button>

            <input
              type="range"
              min={0}
              max={1000}
              step={1}
              value={Math.round((replayProgress ?? 1) * 1000)}
              onChange={handleScrubChange}
              aria-label="Scrub decision boundary evolution across epochs"
              data-testid="evolution-scrubber"
              className="lab-slider flex-1 min-w-0"
            />

            <span
              data-testid="evolution-epoch-readout"
              className="text-[11px] font-mono tabular-nums text-slate-600 whitespace-nowrap shrink-0"
            >
              Ep {displayedReplayEpoch} / {maxRecordedEpoch}
            </span>

            {isHistoricalView && (
              <button
                type="button"
                onClick={handleReturnLive}
                data-testid="return-live-btn"
                className="inline-flex items-center gap-1 px-2 py-1 text-[11px] font-semibold text-sky-700 bg-sky-50 border border-sky-200 rounded-md hover:bg-sky-100 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                <Radio className="w-3 h-3" />
                <span>Live</span>
              </button>
            )}
          </div>
        ) : (
          <p className="text-[11px] text-slate-500">
            {isOutputView
              ? 'Play or step epochs to record and scrub smooth boundary evolution.'
              : 'Return to Final Output view to replay recorded epoch evolution.'}
          </p>
        )}
      </div>
    </div>
  );
};
