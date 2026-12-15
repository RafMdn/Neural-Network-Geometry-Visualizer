import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  GripHorizontal,
  LayoutGrid,
  Plus,
  RotateCcw,
  X,
} from 'lucide-react';
import {
  QUADRANT_META,
  QUADRANT_ORDER,
  WORKSPACE_PANEL_META,
  getQuadrantRowPartner,
  panelsToQuadrants,
  type QuadrantId,
  type WorkspacePanelConfig,
  type WorkspacePanelId,
} from '../layout/workspaceLayout';

export interface WorkspaceOverlaySummary {
  datasetName: string;
  stageView: 'decision' | 'surface3d' | 'latent';
  accuracyPct: string;
  architecture: string;
  activationName: string;
  inspectedLabel: string;
  selectedPointLabel: string;
}

interface WorkspaceLayoutOverlayProps {
  isOpen: boolean;
  panels: WorkspacePanelConfig[];
  activePanelId: WorkspacePanelId | null;
  isPointerDragging: boolean;
  pointerPos: { x: number; y: number } | null;
  summary: WorkspaceOverlaySummary;
  onSelectCard: (id: WorkspacePanelId | null) => void;
  onStartCardDrag: (
    id: WorkspacePanelId,
    pos: { x: number; y: number }
  ) => void;
  onUpdatePointerPos: (pos: { x: number; y: number }) => void;
  onDropInQuadrant: (
    panelId: WorkspacePanelId,
    quadrant: QuadrantId
  ) => void;
  onResetDefault: () => void;
  onClose: () => void;
}

const MiniPanelSchematic: React.FC<{
  panelId: WorkspacePanelId;
  summary: WorkspaceOverlaySummary;
}> = ({ panelId, summary }) => {
  if (panelId === 'stage') {
    const modeLabel =
      summary.stageView === 'surface3d'
        ? '3D Surface'
        : summary.stageView === 'latent'
          ? 'Latent Space'
          : '2D Decision Plane';

    return (
      <div className="flex flex-col gap-2.5 flex-1 min-h-0">
        <div className="flex items-center justify-between gap-2 text-xs text-slate-500">
          <span className="truncate font-medium text-slate-700">{modeLabel}</span>
          <span className="font-mono tabular-nums shrink-0">
            {summary.datasetName} · {summary.accuracyPct}%
          </span>
        </div>

        <div className="flex-1 min-h-[112px] rounded-xl border border-slate-200/90 bg-slate-50 overflow-hidden flex items-center justify-center p-2">
          {summary.stageView === 'surface3d' ? (
            <svg
              viewBox="0 0 220 110"
              className="w-full h-full max-h-[126px]"
              aria-hidden="true"
            >
              <defs>
                <linearGradient id="mini3d" x1="0" y1="0" x2="1" y2="1">
                  <stop offset="0%" stopColor="#d97706" stopOpacity="0.82" />
                  <stop offset="50%" stopColor="#f8fafc" stopOpacity="0.7" />
                  <stop offset="100%" stopColor="#0284c7" stopOpacity="0.88" />
                </linearGradient>
              </defs>
              <polygon
                points="110,16 196,52 110,96 24,58"
                fill="#e2e8f0"
                fillOpacity="0.35"
                stroke="#cbd5e1"
                strokeWidth="1"
              />
              <path
                d="M36,64 C65,24 105,12 135,34 C158,50 172,42 188,52 C164,74 134,88 106,82 C76,76 58,82 36,64 Z"
                fill="url(#mini3d)"
                stroke="#0f172a"
                strokeOpacity="0.28"
                strokeWidth="1.2"
              />
              <path
                d="M46,60 C82,42 128,46 174,56"
                fill="none"
                stroke="#0f172a"
                strokeWidth="1.5"
                strokeDasharray="3 3"
              />
              <circle cx="118" cy="48" r="4.5" fill="#0284c7" stroke="#ffffff" strokeWidth="1.8" />
            </svg>
          ) : summary.stageView === 'latent' ? (
            <svg
              viewBox="0 0 220 110"
              className="w-full h-full max-h-[126px]"
              aria-hidden="true"
            >
              <path
                d="M22,74 Q82,36 146,56 T198,34"
                fill="none"
                stroke="#cbd5e1"
                strokeWidth="1.2"
              />
              <path
                d="M28,90 Q98,62 152,72 T196,58"
                fill="none"
                stroke="#cbd5e1"
                strokeWidth="1.2"
              />
              <line x1="110" y1="12" x2="110" y2="98" stroke="#94a3b8" strokeDasharray="3 3" strokeWidth="1" />
              {[
                [46, 66], [58, 54], [64, 72], [72, 48], [80, 62], [54, 80],
              ].map(([cx, cy], idx) => (
                <circle key={idx} cx={cx} cy={cy} r="3.6" fill="#0284c7" />
              ))}
              {[
                [146, 36], [158, 48], [166, 30], [174, 44], [154, 62], [178, 60],
              ].map(([cx, cy], idx) => (
                <rect
                  key={idx}
                  x={cx - 3.2}
                  y={cy - 3.2}
                  width="6.4"
                  height="6.4"
                  fill="#d97706"
                  transform={`rotate(45 ${cx} ${cy})`}
                />
              ))}
            </svg>
          ) : (
            <svg
              viewBox="0 0 220 110"
              className="w-full h-full max-h-[126px]"
              aria-hidden="true"
            >
              <rect x="8" y="6" width="204" height="98" rx="8" fill="#0284c7" fillOpacity="0.16" />
              <path
                d="M24,98 C30,44 74,16 122,22 C164,27 176,56 154,78 C134,96 90,92 84,66 C80,46 106,36 124,48"
                fill="none"
                stroke="#d97706"
                strokeWidth="16"
                strokeLinecap="round"
                strokeOpacity="0.72"
              />
              <path
                d="M24,98 C30,44 74,16 122,22 C164,27 176,56 154,78 C134,96 90,92 84,66 C80,46 106,36 124,48"
                fill="none"
                stroke="#ffffff"
                strokeWidth="1.6"
                strokeDasharray="4 4"
                strokeOpacity="0.9"
              />
              <circle cx="96" cy="54" r="5" fill="#0284c7" stroke="#0f172a" strokeWidth="1.8" />
            </svg>
          )}
        </div>
      </div>
    );
  }

  if (panelId === 'network') {
    const columns = [
      { x: 30, ys: [36, 74] },
      { x: 86, ys: [20, 44, 68, 92] },
      { x: 142, ys: [28, 56, 84] },
      { x: 192, ys: [56] },
    ];

    return (
      <div className="flex flex-col gap-2.5 flex-1 min-h-0">
        <div className="flex items-center justify-between gap-2 text-xs text-slate-500">
          <span className="font-mono tabular-nums text-slate-700 truncate">
            [{summary.architecture}]
          </span>
          <span className="shrink-0">{summary.activationName}</span>
        </div>

        <div className="flex-1 min-h-[112px] rounded-xl border border-slate-200/90 bg-slate-50 overflow-hidden flex items-center justify-center p-2">
          <svg
            viewBox="0 0 220 110"
            className="w-full h-full max-h-[126px]"
            aria-hidden="true"
          >
            {columns.slice(0, -1).map((col, ci) =>
              col.ys.map((y1, i) =>
                columns[ci + 1].ys.map((y2, j) => {
                  const positive = (ci + i + j) % 2 === 0;
                  return (
                    <line
                      key={`${ci}-${i}-${j}`}
                      x1={col.x}
                      y1={y1}
                      x2={columns[ci + 1].x}
                      y2={y2}
                      stroke={positive ? '#0284c7' : '#d97706'}
                      strokeOpacity="0.45"
                      strokeWidth={positive ? 1.5 : 1.1}
                    />
                  );
                })
              )
            )}
            {columns.map((col, ci) =>
              col.ys.map((y, idx) => (
                <rect
                  key={`n-${ci}-${idx}`}
                  x={col.x - 7}
                  y={y - 7}
                  width="14"
                  height="14"
                  rx="3.5"
                  fill={ci === columns.length - 1 ? '#0284c7' : '#ffffff'}
                  stroke={ci === columns.length - 1 ? '#0f172a' : '#64748b'}
                  strokeWidth="1.5"
                />
              ))
            )}
          </svg>
        </div>
      </div>
    );
  }

  return (
    <div className="flex flex-col gap-2.5 flex-1 min-h-0">
      <div className="flex items-center justify-between gap-2 text-xs text-slate-500">
        <span className="font-medium text-slate-700 truncate">
          {summary.inspectedLabel}
        </span>
        <span className="font-mono tabular-nums shrink-0 truncate max-w-[140px]">
          {summary.selectedPointLabel}
        </span>
      </div>

      <div className="flex-1 min-h-[112px] rounded-xl border border-slate-200/90 bg-slate-50 overflow-hidden p-3 flex items-center gap-3">
        <div className="flex-1 flex flex-col gap-2 min-w-0">
          <div className="font-mono text-[11px] text-slate-700 bg-white border border-slate-200/80 rounded-md px-2 py-1 truncate">
            z = Σ wᵢ·aᵢ + b
          </div>
          <div className="flex flex-col gap-1.5">
            <div className="flex items-center gap-2">
              <span className="w-5 text-[10px] font-mono text-slate-500">w₁</span>
              <div className="flex-1 h-2 rounded-full bg-slate-200/80 overflow-hidden">
                <div className="h-full w-4/5 bg-sky-600 rounded-full" />
              </div>
            </div>
            <div className="flex items-center gap-2">
              <span className="w-5 text-[10px] font-mono text-slate-500">w₂</span>
              <div className="flex-1 h-2 rounded-full bg-slate-200/80 overflow-hidden">
                <div className="h-full w-3/5 bg-amber-600 rounded-full" />
              </div>
            </div>
            <div className="flex items-center gap-2">
              <span className="w-5 text-[10px] font-mono text-slate-500">b</span>
              <div className="flex-1 h-2 rounded-full bg-slate-200/80 overflow-hidden">
                <div className="h-full w-2/5 bg-slate-500 rounded-full" />
              </div>
            </div>
          </div>
        </div>

        <svg
          viewBox="0 0 88 76"
          className="w-20 h-16 shrink-0 bg-white rounded-lg border border-slate-200/80 p-1"
          aria-hidden="true"
        >
          <line x1="8" y1="38" x2="80" y2="38" stroke="#e2e8f0" strokeWidth="1" />
          <line x1="44" y1="8" x2="44" y2="68" stroke="#e2e8f0" strokeWidth="1" />
          <path
            d="M10,62 C26,62 34,54 44,38 C54,22 62,14 78,14"
            fill="none"
            stroke="#0284c7"
            strokeWidth="2.2"
            strokeLinecap="round"
          />
          <circle cx="58" cy="20" r="4" fill="#0f172a" stroke="#ffffff" strokeWidth="1.5" />
        </svg>
      </div>
    </div>
  );
};

export const WorkspaceLayoutOverlay: React.FC<WorkspaceLayoutOverlayProps> = ({
  isOpen,
  panels,
  activePanelId,
  isPointerDragging,
  pointerPos,
  summary,
  onSelectCard,
  onStartCardDrag,
  onUpdatePointerPos,
  onDropInQuadrant,
  onResetDefault,
  onClose,
}) => {
  const slots = useMemo(() => panelsToQuadrants(panels), [panels]);
  const quadrantRefs = useRef<Partial<Record<QuadrantId, HTMLDivElement | null>>>({});
  const [hoveredQuadrant, setHoveredQuadrant] = useState<QuadrantId | null>(null);
  const cardDragCandidateRef = useRef<{
    panelId: WorkspacePanelId;
    startX: number;
    startY: number;
    startedDrag: boolean;
  } | null>(null);

  const hitTestQuadrant = (x: number, y: number): QuadrantId | null => {
    for (const q of QUADRANT_ORDER) {
      const el = quadrantRefs.current[q];
      if (!el) continue;
      const rect = el.getBoundingClientRect();
      if (
        x >= rect.left &&
        x <= rect.right &&
        y >= rect.top &&
        y <= rect.bottom
      ) {
        return q;
      }
    }
    return null;
  };

  // Update hovered quadrant when pointerPos moves during drag
  useEffect(() => {
    if (!isOpen || !isPointerDragging || !pointerPos) {
      if (!isPointerDragging) {
        setHoveredQuadrant(null);
      }
      return;
    }
    setHoveredQuadrant(hitTestQuadrant(pointerPos.x, pointerPos.y));
  }, [isOpen, isPointerDragging, pointerPos]);

  // Global keyboard Escape to cancel overlay
  useEffect(() => {
    if (!isOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        onClose();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [isOpen, onClose]);

  // Handle pointer move & drop while dragging inside or from outside the overlay
  useEffect(() => {
    if (!isOpen) return;

    const handlePointerMove = (e: PointerEvent) => {
      const candidate = cardDragCandidateRef.current;
      if (candidate && !candidate.startedDrag) {
        const dist = Math.hypot(
          e.clientX - candidate.startX,
          e.clientY - candidate.startY
        );
        if (dist >= 6) {
          candidate.startedDrag = true;
          onStartCardDrag(candidate.panelId, { x: e.clientX, y: e.clientY });
          setHoveredQuadrant(hitTestQuadrant(e.clientX, e.clientY));
        }
        return;
      }

      if (isPointerDragging) {
        onUpdatePointerPos({ x: e.clientX, y: e.clientY });
        setHoveredQuadrant(hitTestQuadrant(e.clientX, e.clientY));
      }
    };

    const handlePointerUp = (e: PointerEvent) => {
      const candidate = cardDragCandidateRef.current;
      if (candidate) {
        const wasDragging = candidate.startedDrag;
        cardDragCandidateRef.current = null;
        if (!wasDragging) {
          // Handled as a click on the quadrant button
          return;
        }
      }

      if (isPointerDragging && activePanelId) {
        const targetQ = hitTestQuadrant(e.clientX, e.clientY);
        if (targetQ) {
          onDropInQuadrant(activePanelId, targetQ);
        } else {
          onClose();
        }
      }
    };

    window.addEventListener('pointermove', handlePointerMove);
    window.addEventListener('pointerup', handlePointerUp);
    window.addEventListener('pointercancel', handlePointerUp);
    return () => {
      window.removeEventListener('pointermove', handlePointerMove);
      window.removeEventListener('pointerup', handlePointerUp);
      window.removeEventListener('pointercancel', handlePointerUp);
    };
  }, [
    isOpen,
    isPointerDragging,
    activePanelId,
    onStartCardDrag,
    onUpdatePointerPos,
    onDropInQuadrant,
    onClose,
  ]);

  if (!isOpen) return null;

  const sourceQuadrant = activePanelId
    ? QUADRANT_ORDER.find((q) => slots[q] === activePanelId) ?? null
    : null;

  const handleQuadrantClick = (quadrant: QuadrantId) => {
    const occupant = slots[quadrant];
    if (activePanelId) {
      if (occupant === activePanelId) {
        // Clicking the already-selected card keeps overlay open or toggles selection
        onSelectCard(null);
        return;
      }
      onDropInQuadrant(activePanelId, quadrant);
    } else if (occupant) {
      onSelectCard(occupant);
    }
  };

  const getDropHint = (quadrant: QuadrantId): string => {
    const occupant = slots[quadrant];
    const meta = QUADRANT_META[quadrant];
    if (!activePanelId) {
      return occupant
        ? 'Click or drag to move'
        : 'Open 4th corner — drop any view here';
    }
    if (occupant === activePanelId) {
      return isPointerDragging
        ? 'Original corner — release to keep'
        : 'Selected — click or drag to another corner';
    }
    if (occupant) {
      return `Swap with ${WORKSPACE_PANEL_META[occupant].shortTitle}`;
    }
    const partner = slots[getQuadrantRowPartner(quadrant)];
    if (partner && partner !== activePanelId) {
      return `Pair beside ${WORKSPACE_PANEL_META[partner].shortTitle} on ${meta.row} row`;
    }
    return `Place in ${meta.label}`;
  };

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Arrange workspace in four corners"
      data-testid="workspace-layout-overlay"
      onClick={(e) => {
        if (e.target === e.currentTarget && !isPointerDragging) {
          onClose();
        }
      }}
      className="fixed inset-0 z-50 bg-slate-950/45 backdrop-blur-md flex flex-col items-center justify-center p-5 sm:p-8 select-none animate-overlay-in"
    >
      {/* Top Spatial HUD Bar */}
      <div className="w-full max-w-5xl flex flex-wrap items-center justify-between gap-4 mb-5 px-4 py-3 rounded-2xl bg-white/95 border border-slate-200/90 shadow-lg">
        <div className="flex items-center gap-3 min-w-0">
          <div className="w-9 h-9 rounded-xl bg-sky-50 border border-sky-200/80 flex items-center justify-center shrink-0">
            <LayoutGrid className="w-4 h-4 text-sky-600" aria-hidden="true" />
          </div>
          <div className="min-w-0">
            <h2 className="text-sm sm:text-base font-semibold text-slate-900 tracking-tight">
              Arrange Workspace · 4-Corner Grid
            </h2>
            <p className="text-xs text-slate-600 truncate">
              {activePanelId
                ? isPointerDragging
                  ? `Drop ${WORKSPACE_PANEL_META[activePanelId].shortTitle} into any corner to place it and return to the workspace`
                  : `Moving ${WORKSPACE_PANEL_META[activePanelId].shortTitle} — click any corner or drag a minimized view`
                : 'Drag any minimized view into one of the four corners, or click to pick and place'}
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={onResetDefault}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-slate-50 hover:bg-slate-100 rounded-lg border border-slate-200 transition-colors whitespace-nowrap cursor-pointer"
          >
            <RotateCcw className="w-3.5 h-3.5 text-slate-500" />
            <span>Reset Default</span>
          </button>
          <button
            type="button"
            onClick={onClose}
            aria-label="Cancel layout arrangement"
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-semibold text-white bg-slate-900 hover:bg-slate-800 rounded-lg transition-colors whitespace-nowrap cursor-pointer"
          >
            <X className="w-3.5 h-3.5" />
            <span>Cancel</span>
          </button>
        </div>
      </div>

      {/* Viewport Cut Into 4 Quadrants (2 x 2) */}
      <div
        data-testid="quadrant-grid"
        className="relative w-full max-w-5xl grid grid-cols-1 sm:grid-cols-2 gap-4 sm:gap-5"
      >
        {QUADRANT_ORDER.map((quadrant) => {
          const occupant = slots[quadrant];
          const meta = QUADRANT_META[quadrant];
          const isSource = sourceQuadrant === quadrant;
          const isSelected = activePanelId !== null && occupant === activePanelId;
          const isHoveredTarget =
            hoveredQuadrant === quadrant && activePanelId !== null;
          const canDropHere = activePanelId !== null && !isSource;
          const dropHint = getDropHint(quadrant);

          return (
            <div
              key={quadrant}
              ref={(el) => {
                quadrantRefs.current[quadrant] = el;
              }}
              data-testid={`quadrant-slot-${quadrant}`}
              data-quadrant-occupant={occupant ?? 'empty'}
              data-drop-active={isHoveredTarget ? 'true' : 'false'}
              onPointerDown={(e) => {
                if (e.button !== 0 || isPointerDragging || !occupant) return;
                cardDragCandidateRef.current = {
                  panelId: occupant,
                  startX: e.clientX,
                  startY: e.clientY,
                  startedDrag: false,
                };
              }}
              className={`relative rounded-2xl border-2 transition-all duration-150 flex flex-col min-h-[215px] sm:min-h-[245px] ${
                isHoveredTarget
                  ? 'border-sky-500 bg-white shadow-2xl ring-4 ring-sky-400/30 scale-[1.01]'
                  : isSelected
                    ? 'border-sky-500 bg-white/95 shadow-xl ring-2 ring-sky-400/25'
                    : occupant
                      ? 'border-white/85 bg-white/92 hover:bg-white hover:border-sky-300 shadow-lg'
                      : 'border-dashed border-white/60 bg-slate-900/25 hover:bg-slate-900/35 hover:border-sky-300/90'
              } ${
                isSource && isPointerDragging ? 'opacity-45 border-dashed' : 'opacity-100'
              }`}
            >
              {/* Full-slot accessible action button for click-to-place & keyboard */}
              <button
                type="button"
                onClick={() => handleQuadrantClick(quadrant)}
                aria-label={
                  occupant
                    ? `${meta.label} corner: ${WORKSPACE_PANEL_META[occupant].title}. ${dropHint}`
                    : `${meta.label} corner: Open slot. ${dropHint}`
                }
                className="flex flex-col flex-1 w-full h-full p-4 text-left rounded-2xl cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-500"
              >
                {/* Quadrant Header Row */}
                <div className="flex items-center justify-between gap-2 pb-2.5 mb-2.5 border-b border-slate-200/80">
                  <div className="flex items-center gap-2 min-w-0">
                    {occupant ? (
                      <GripHorizontal
                        className={`w-4 h-4 shrink-0 ${
                          isSelected || isHoveredTarget
                            ? 'text-sky-600'
                            : 'text-slate-400'
                        }`}
                        aria-hidden="true"
                      />
                    ) : (
                      <Plus
                        className={`w-4 h-4 shrink-0 ${
                          isHoveredTarget ? 'text-sky-600' : 'text-slate-200'
                        }`}
                        aria-hidden="true"
                      />
                    )}
                    <span
                      className={`text-sm font-semibold truncate ${
                        occupant || isHoveredTarget
                          ? 'text-slate-900'
                          : 'text-white'
                      }`}
                    >
                      {occupant
                        ? WORKSPACE_PANEL_META[occupant].title
                        : 'Open 4th Slot'}
                    </span>
                  </div>

                  <span
                    className={`text-[11px] font-mono uppercase tracking-wide whitespace-nowrap shrink-0 ${
                      isHoveredTarget
                        ? 'text-sky-700 font-semibold'
                        : occupant
                          ? 'text-slate-400'
                          : 'text-slate-200/90'
                    }`}
                  >
                    {meta.label}
                  </span>
                </div>

                {/* Minimized View Preview or Open Slot */}
                {occupant ? (
                  <MiniPanelSchematic panelId={occupant} summary={summary} />
                ) : isHoveredTarget && isPointerDragging ? (
                  <div className="flex-1 min-h-[112px] rounded-xl border-2 border-dashed border-sky-300 bg-sky-50/60 transition-colors" />
                ) : (
                  <div className="flex-1 flex flex-col items-center justify-center text-center px-4 gap-2">
                    <div
                      className={`w-10 h-10 rounded-xl border flex items-center justify-center transition-colors ${
                        isHoveredTarget
                          ? 'border-sky-300 bg-sky-50 text-sky-600'
                          : 'border-white/30 bg-white/10 text-white/90'
                      }`}
                    >
                      <Plus className="w-5 h-5" aria-hidden="true" />
                    </div>
                    <p
                      className={`text-xs font-medium max-w-[240px] leading-relaxed ${
                        isHoveredTarget ? 'text-slate-700' : 'text-slate-100/90'
                      }`}
                    >
                      {isHoveredTarget
                        ? dropHint
                        : 'Drop a view here to pair two sections side by side on this row'}
                    </p>
                  </div>
                )}

                {/* Quiet Footer Action Hint */}
                <div className="pt-2.5 mt-2.5 border-t border-slate-200/70 flex items-center justify-between gap-2 text-[11px]">
                  <span
                    className={`font-medium truncate ${
                      isHoveredTarget
                        ? 'text-sky-700'
                        : canDropHere
                          ? occupant
                            ? 'text-sky-700/90'
                            : 'text-sky-100'
                          : occupant
                            ? 'text-slate-500'
                            : 'text-slate-200/80'
                    }`}
                  >
                    {dropHint}
                  </span>
                  {occupant && slots[getQuadrantRowPartner(quadrant)] === null && (
                    <span className="text-slate-400 whitespace-nowrap shrink-0">
                      Auto full-width
                    </span>
                  )}
                </div>
              </button>
            </div>
          );
        })}
      </div>

      {/* Floating Minimized Card Tracking Cursor During Active Pointer Drag */}
      {isPointerDragging && activePanelId && pointerPos && (
        <div
          data-testid="floating-drag-preview"
          style={{
            transform: `translate3d(${Math.round(pointerPos.x - 135)}px, ${Math.round(pointerPos.y - 34)}px, 0)`,
          }}
          className="fixed top-0 left-0 z-[60] w-[270px] pointer-events-none rounded-xl border-2 border-sky-500 bg-white/95 shadow-2xl p-3 flex flex-col gap-1.5 backdrop-blur-sm"
        >
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-1.5 min-w-0">
              <GripHorizontal className="w-3.5 h-3.5 text-sky-600 shrink-0" />
              <span className="text-xs font-semibold text-slate-900 truncate">
                {WORKSPACE_PANEL_META[activePanelId].title}
              </span>
            </div>
            <span className="text-[10px] font-mono text-sky-700 shrink-0">
              {hoveredQuadrant ? QUADRANT_META[hoveredQuadrant].label : 'Move'}
            </span>
          </div>
          <p className="text-[11px] text-slate-600 truncate">
            {hoveredQuadrant
              ? getDropHint(hoveredQuadrant)
              : 'Hover over any of the four corners to drop'}
          </p>
        </div>
      )}
    </div>
  );
};
