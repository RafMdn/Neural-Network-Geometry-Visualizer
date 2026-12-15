import React, { useEffect, useRef, useState } from 'react';
import {
  ArrowLeft,
  ArrowRight,
  Columns2,
  GripVertical,
  LayoutGrid,
  Maximize2,
} from 'lucide-react';
import type {
  PanelWidth,
  WorkspacePanelId,
} from '../layout/workspaceLayout';

const HOLD_TO_OVERLAY_MS = 450;

interface DockablePanelProps {
  id: WorkspacePanelId;
  title: string;
  width: PanelWidth;
  colSpanClass: string;
  isFirst: boolean;
  isLast: boolean;
  isActiveInOverlay: boolean;
  onOpenOverlayDrag: (
    id: WorkspacePanelId,
    pos: { x: number; y: number }
  ) => void;
  onOpenOverlayClick: (id: WorkspacePanelId) => void;
  onMoveEarlier: (id: WorkspacePanelId) => void;
  onMoveLater: (id: WorkspacePanelId) => void;
  onToggleWidth: (id: WorkspacePanelId) => void;
  children: React.ReactNode;
}

export const DockablePanel: React.FC<DockablePanelProps> = ({
  id,
  title,
  width,
  colSpanClass,
  isFirst,
  isLast,
  isActiveInOverlay,
  onOpenOverlayDrag,
  onOpenOverlayClick,
  onMoveEarlier,
  onMoveLater,
  onToggleWidth,
  children,
}) => {
  const [isHolding, setIsHolding] = useState(false);
  const holdTimerRef = useRef<number | null>(null);
  const pointerStateRef = useRef<{
    startX: number;
    startY: number;
    lastX: number;
    lastY: number;
    triggeredOverlay: boolean;
  } | null>(null);

  const clearHoldTracking = () => {
    if (holdTimerRef.current !== null) {
      window.clearTimeout(holdTimerRef.current);
      holdTimerRef.current = null;
    }
    pointerStateRef.current = null;
    setIsHolding(false);
  };

  useEffect(() => {
    return () => {
      if (holdTimerRef.current !== null) {
        window.clearTimeout(holdTimerRef.current);
      }
    };
  }, []);

  const handleDragHandlePointerDown = (
    e: React.PointerEvent<HTMLButtonElement>
  ) => {
    if (e.button !== 0) return;

    const startX = e.clientX;
    const startY = e.clientY;
    pointerStateRef.current = {
      startX,
      startY,
      lastX: startX,
      lastY: startY,
      triggeredOverlay: false,
    };
    setIsHolding(true);

    const onWindowMove = (moveEvent: PointerEvent) => {
      if (!pointerStateRef.current) return;
      pointerStateRef.current.lastX = moveEvent.clientX;
      pointerStateRef.current.lastY = moveEvent.clientY;
    };

    const cleanupListeners = () => {
      window.removeEventListener('pointermove', onWindowMove);
      window.removeEventListener('pointerup', onWindowUp);
      window.removeEventListener('pointercancel', onWindowCancel);
    };

    const onWindowCancel = () => {
      cleanupListeners();
      clearHoldTracking();
    };

    const onWindowUp = (upEvent: PointerEvent) => {
      cleanupListeners();
      const state = pointerStateRef.current;
      clearHoldTracking();
      if (!state || state.triggeredOverlay) return;

      const dist = Math.hypot(
        upEvent.clientX - state.startX,
        upEvent.clientY - state.startY
      );
      if (dist < 10) {
        onOpenOverlayClick(id);
      }
    };

    window.addEventListener('pointermove', onWindowMove);
    window.addEventListener('pointerup', onWindowUp);
    window.addEventListener('pointercancel', onWindowCancel);

    holdTimerRef.current = window.setTimeout(() => {
      const state = pointerStateRef.current;
      if (!state) return;
      state.triggeredOverlay = true;
      cleanupListeners();
      setIsHolding(false);
      holdTimerRef.current = null;
      onOpenOverlayDrag(id, { x: state.lastX, y: state.lastY });
    }, HOLD_TO_OVERLAY_MS);
  };

  const handleDragHandleKeyDown = (
    e: React.KeyboardEvent<HTMLButtonElement>
  ) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      onOpenOverlayClick(id);
    }
  };

  return (
    <div
      data-testid={`workspace-panel-${id}`}
      data-panel-width={width}
      className={`${colSpanClass} rounded-xl border bg-white flex flex-col transition-all ${
        isActiveInOverlay
          ? 'border-sky-500 ring-2 ring-sky-500/25 opacity-60'
          : 'border-slate-200 opacity-100'
      }`}
    >
      {/* Integrated Dock & 4-Corner Arrange Handle Bar */}
      <div className="relative flex items-center justify-between gap-2 px-3 py-1.5 bg-slate-50/80 border-b border-slate-200/80 rounded-t-xl select-none">
        <button
          type="button"
          data-testid={`dock-handle-${id}`}
          onPointerDown={handleDragHandlePointerDown}
          onKeyDown={handleDragHandleKeyDown}
          aria-label={`Drag or click to arrange ${title} in four-corner grid`}
          title="Hold & drag (0.5s) or click to open the 4-corner layout grid"
          className="group flex-1 flex items-center gap-2 min-w-0 px-1.5 py-1 rounded-md text-left cursor-grab active:cursor-grabbing hover:bg-slate-200/50 transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-600"
        >
          <GripVertical
            className={`w-3.5 h-3.5 shrink-0 transition-colors ${
              isHolding
                ? 'text-sky-600'
                : 'text-slate-400 group-hover:text-slate-600'
            }`}
            aria-hidden="true"
          />
          <span className="text-[11px] font-semibold tracking-wide uppercase text-slate-500 group-hover:text-slate-800 truncate transition-colors">
            {title}
          </span>
          <span
            className={`hidden sm:inline-flex items-center gap-1 text-[11px] font-medium whitespace-nowrap transition-opacity ${
              isHolding
                ? 'text-sky-700 opacity-100'
                : 'text-slate-400 opacity-0 group-hover:opacity-100'
            }`}
          >
            <LayoutGrid className="w-3 h-3" aria-hidden="true" />
            <span>{isHolding ? 'Opening 4-corner grid…' : 'Hold or click to arrange'}</span>
          </span>
        </button>

        {/* Keyboard & 1-click reorder + width controls */}
        <div
          className="flex items-center gap-1 shrink-0"
          onPointerDown={(e) => e.stopPropagation()}
          onMouseDown={(e) => e.stopPropagation()}
        >
          <button
            type="button"
            disabled={isFirst}
            onClick={() => onMoveEarlier(id)}
            aria-label={`Move ${title} earlier`}
            title="Move earlier"
            className="w-6 h-6 inline-flex items-center justify-center rounded border border-transparent text-slate-500 hover:text-slate-900 hover:bg-white hover:border-slate-200 disabled:opacity-30 disabled:pointer-events-none transition-colors cursor-pointer"
          >
            <ArrowLeft className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            disabled={isLast}
            onClick={() => onMoveLater(id)}
            aria-label={`Move ${title} later`}
            title="Move later"
            className="w-6 h-6 inline-flex items-center justify-center rounded border border-transparent text-slate-500 hover:text-slate-900 hover:bg-white hover:border-slate-200 disabled:opacity-30 disabled:pointer-events-none transition-colors cursor-pointer"
          >
            <ArrowRight className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={() => onToggleWidth(id)}
            aria-label={
              width === 'full'
                ? `Switch ${title} to half width (side-by-side)`
                : `Switch ${title} to full width`
            }
            title={
              width === 'full'
                ? 'Shrink to half width to place side by side'
                : 'Expand to full width'
            }
            className="inline-flex items-center gap-1 px-2 py-0.5 ml-1 text-[11px] font-medium rounded border border-slate-200 bg-white text-slate-600 hover:text-slate-900 hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            {width === 'full' ? (
              <>
                <Columns2 className="w-3 h-3 text-slate-500" />
                <span>Side-by-Side</span>
              </>
            ) : (
              <>
                <Maximize2 className="w-3 h-3 text-slate-500" />
                <span>Full Width</span>
              </>
            )}
          </button>
        </div>

        {/* 450ms Hold Progress Line */}
        {isHolding && (
          <div
            aria-hidden="true"
            className="absolute left-0 right-0 bottom-0 h-[2px] bg-sky-100 overflow-hidden"
          >
            <div className="h-full w-full bg-sky-600 animate-hold-progress" />
          </div>
        )}
      </div>

      {/* Panel Content */}
      <div className="p-5 flex flex-col gap-4 flex-1 min-w-0">{children}</div>
    </div>
  );
};
