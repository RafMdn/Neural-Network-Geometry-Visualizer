import React from 'react';
import {
  ArrowLeft,
  ArrowRight,
  Columns2,
  GripVertical,
  Maximize2,
} from 'lucide-react';
import type {
  PanelWidth,
  WorkspacePanelId,
} from '../layout/workspaceLayout';

interface DockablePanelProps {
  id: WorkspacePanelId;
  title: string;
  width: PanelWidth;
  colSpanClass: string;
  isFirst: boolean;
  isLast: boolean;
  isDragging: boolean;
  isDropTarget: boolean;
  onDragStart: (id: WorkspacePanelId) => void;
  onDragOver: (id: WorkspacePanelId) => void;
  onDragLeave: (id: WorkspacePanelId) => void;
  onDrop: (targetId: WorkspacePanelId, sourceId?: WorkspacePanelId) => void;
  onDragEnd: () => void;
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
  isDragging,
  isDropTarget,
  onDragStart,
  onDragOver,
  onDragLeave,
  onDrop,
  onDragEnd,
  onMoveEarlier,
  onMoveLater,
  onToggleWidth,
  children,
}) => {
  const handleDragStart = (e: React.DragEvent<HTMLDivElement>) => {
    e.dataTransfer.setData('text/plain', id);
    e.dataTransfer.effectAllowed = 'move';
    onDragStart(id);
  };

  const handleDragOver = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.dataTransfer.dropEffect = 'move';
    onDragOver(id);
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    const raw = e.dataTransfer.getData('text/plain');
    const sourceId =
      raw === 'stage' || raw === 'network' || raw === 'inspector'
        ? raw
        : undefined;
    onDrop(id, sourceId);
  };

  return (
    <div
      data-testid={`workspace-panel-${id}`}
      data-panel-width={width}
      onDragOver={handleDragOver}
      onDragLeave={(e) => {
        if (!e.currentTarget.contains(e.relatedTarget as Node | null)) {
          onDragLeave(id);
        }
      }}
      onDrop={handleDrop}
      className={`${colSpanClass} rounded-xl border bg-white flex flex-col transition-all ${
        isDropTarget
          ? 'border-sky-500 ring-2 ring-sky-500/30 bg-sky-50/20'
          : 'border-slate-200'
      } ${isDragging ? 'opacity-55' : 'opacity-100'}`}
    >
      {/* Integrated Dock & Reorder Handle Bar */}
      <div
        draggable
        data-testid={`dock-handle-${id}`}
        onDragStart={handleDragStart}
        onDragEnd={onDragEnd}
        title="Drag to move this section"
        className="flex items-center justify-between gap-2 px-4 py-2 bg-slate-50/80 border-b border-slate-200/80 rounded-t-xl cursor-grab active:cursor-grabbing select-none"
      >
        <div className="flex items-center gap-2 min-w-0">
          <GripVertical
            className="w-3.5 h-3.5 text-slate-400 shrink-0"
            aria-hidden="true"
          />
          <span className="text-[11px] font-semibold tracking-wide uppercase text-slate-500 truncate">
            {title}
          </span>
          {isDropTarget && (
            <span className="text-[11px] font-medium text-sky-700 whitespace-nowrap">
              · Drop here to move
            </span>
          )}
        </div>

        {/* Keyboard & 1-click reorder + width controls */}
        <div
          className="flex items-center gap-1 shrink-0"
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
      </div>

      {/* Panel Content */}
      <div className="p-5 flex flex-col gap-4 flex-1 min-w-0">{children}</div>
    </div>
  );
};
