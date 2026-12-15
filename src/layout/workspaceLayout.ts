export type WorkspacePanelId = 'stage' | 'network' | 'inspector';

export type PanelWidth = 'half' | 'full';

export interface WorkspacePanelConfig {
  id: WorkspacePanelId;
  width: PanelWidth;
}

export type WorkspacePresetId =
  | 'default'
  | 'network-inspector'
  | 'stage-inspector';

export interface WorkspacePreset {
  id: WorkspacePresetId;
  label: string;
  description: string;
  panels: WorkspacePanelConfig[];
}

export const WORKSPACE_PANEL_META: Record<
  WorkspacePanelId,
  { title: string; shortTitle: string }
> = {
  stage: {
    title: 'Decision Plane · 3D · Latent',
    shortTitle: 'Decision Plane',
  },
  network: {
    title: 'Network Graph',
    shortTitle: 'Network',
  },
  inspector: {
    title: 'Neuron Inspector',
    shortTitle: 'Inspector',
  },
};

export const WORKSPACE_PRESETS: WorkspacePreset[] = [
  {
    id: 'default',
    label: 'Default',
    description: 'Decision Plane + Network on top, Neuron Inspector full width below',
    panels: [
      { id: 'stage', width: 'half' },
      { id: 'network', width: 'half' },
      { id: 'inspector', width: 'full' },
    ],
  },
  {
    id: 'network-inspector',
    label: 'Network + Inspector',
    description: 'Network Graph and Neuron Inspector side by side on top',
    panels: [
      { id: 'network', width: 'half' },
      { id: 'inspector', width: 'half' },
      { id: 'stage', width: 'full' },
    ],
  },
  {
    id: 'stage-inspector',
    label: 'Plane + Inspector',
    description: 'Decision Plane and Neuron Inspector side by side on top',
    panels: [
      { id: 'stage', width: 'half' },
      { id: 'inspector', width: 'half' },
      { id: 'network', width: 'full' },
    ],
  },
];

export const DEFAULT_WORKSPACE_LAYOUT: WorkspacePanelConfig[] =
  WORKSPACE_PRESETS[0].panels.map((p) => ({ ...p }));

const ALL_PANEL_IDS: WorkspacePanelId[] = ['stage', 'network', 'inspector'];

/**
 * Reorder panels by moving `fromId` into the slot currently occupied by `toId`.
 */
export function reorderPanels(
  panels: WorkspacePanelConfig[],
  fromId: WorkspacePanelId,
  toId: WorkspacePanelId
): WorkspacePanelConfig[] {
  if (fromId === toId) return panels;
  const fromIdx = panels.findIndex((p) => p.id === fromId);
  const toIdx = panels.findIndex((p) => p.id === toId);
  if (fromIdx === -1 || toIdx === -1) return panels;

  const next = panels.map((p) => ({ ...p }));
  const [moved] = next.splice(fromIdx, 1);
  next.splice(toIdx, 0, moved);
  return next;
}

/**
 * Move a panel one position earlier (-1) or later (+1).
 */
export function nudgePanel(
  panels: WorkspacePanelConfig[],
  id: WorkspacePanelId,
  delta: -1 | 1
): WorkspacePanelConfig[] {
  const idx = panels.findIndex((p) => p.id === id);
  if (idx === -1) return panels;
  const targetIdx = idx + delta;
  if (targetIdx < 0 || targetIdx >= panels.length) return panels;

  const next = panels.map((p) => ({ ...p }));
  const temp = next[idx];
  next[idx] = next[targetIdx];
  next[targetIdx] = temp;
  return next;
}

/**
 * Toggle a panel between half width (side-by-side) and full width (12 cols).
 */
export function togglePanelWidth(
  panels: WorkspacePanelConfig[],
  id: WorkspacePanelId
): WorkspacePanelConfig[] {
  return panels.map((p) =>
    p.id === id
      ? { ...p, width: p.width === 'full' ? 'half' : 'full' }
      : { ...p }
  );
}

export type GridColSpan = 5 | 6 | 7 | 12;

/**
 * Resolve 12-column desktop grid spans for every panel in order.
 * - Full-width panels always take 12 columns.
 * - Adjacent half-width pairs fill 12 columns cleanly:
 *   - Stage + Network (in either order) use the balanced 5 / 7 split.
 *   - Any other side-by-side pair (e.g. Network + Inspector) uses 6 / 6.
 * - A lone half-width panel on its row takes 6 columns so the user sees its half size.
 */
export function resolvePanelColSpans(
  panels: WorkspacePanelConfig[]
): GridColSpan[] {
  const spans: GridColSpan[] = new Array(panels.length).fill(12);
  let i = 0;

  while (i < panels.length) {
    const cur = panels[i];
    if (cur.width === 'full') {
      spans[i] = 12;
      i += 1;
      continue;
    }

    const next = panels[i + 1];
    if (next && next.width === 'half') {
      const pairIsStageAndNetwork =
        (cur.id === 'stage' && next.id === 'network') ||
        (cur.id === 'network' && next.id === 'stage');
      if (pairIsStageAndNetwork) {
        spans[i] = cur.id === 'stage' ? 5 : 7;
        spans[i + 1] = next.id === 'stage' ? 5 : 7;
      } else {
        spans[i] = 6;
        spans[i + 1] = 6;
      }
      i += 2;
    } else {
      spans[i] = 6;
      i += 1;
    }
  }

  return spans;
}

export function colSpanToTailwindClass(span: GridColSpan): string {
  switch (span) {
    case 5:
      return 'lg:col-span-5';
    case 6:
      return 'lg:col-span-6';
    case 7:
      return 'lg:col-span-7';
    case 12:
      return 'lg:col-span-12';
  }
}

export function detectActivePreset(
  panels: WorkspacePanelConfig[]
): WorkspacePresetId | 'custom' {
  for (const preset of WORKSPACE_PRESETS) {
    if (
      preset.panels.length === panels.length &&
      preset.panels.every(
        (p, idx) =>
          panels[idx]?.id === p.id && panels[idx]?.width === p.width
      )
    ) {
      return preset.id;
    }
  }
  return 'custom';
}

export function serializeWorkspaceLayout(
  panels: WorkspacePanelConfig[]
): string {
  return JSON.stringify(panels);
}

export function deserializeWorkspaceLayout(
  raw: string | null
): WorkspacePanelConfig[] {
  if (!raw) return DEFAULT_WORKSPACE_LAYOUT;
  try {
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed) || parsed.length !== ALL_PANEL_IDS.length) {
      return DEFAULT_WORKSPACE_LAYOUT;
    }
    const seen = new Set<string>();
    const valid: WorkspacePanelConfig[] = [];
    for (const item of parsed) {
      if (
        !item ||
        typeof item !== 'object' ||
        !ALL_PANEL_IDS.includes(item.id) ||
        seen.has(item.id) ||
        (item.width !== 'half' && item.width !== 'full')
      ) {
        return DEFAULT_WORKSPACE_LAYOUT;
      }
      seen.add(item.id);
      valid.push({ id: item.id, width: item.width });
    }
    return valid;
  } catch {
    return DEFAULT_WORKSPACE_LAYOUT;
  }
}

export type QuadrantId =
  | 'top-left'
  | 'top-right'
  | 'bottom-left'
  | 'bottom-right';

export type QuadrantSlots = Record<QuadrantId, WorkspacePanelId | null>;

export const QUADRANT_ORDER: QuadrantId[] = [
  'top-left',
  'top-right',
  'bottom-left',
  'bottom-right',
];

export const QUADRANT_META: Record<
  QuadrantId,
  { label: string; row: 'top' | 'bottom'; side: 'left' | 'right' }
> = {
  'top-left': { label: 'Top Left', row: 'top', side: 'left' },
  'top-right': { label: 'Top Right', row: 'top', side: 'right' },
  'bottom-left': { label: 'Bottom Left', row: 'bottom', side: 'left' },
  'bottom-right': { label: 'Bottom Right', row: 'bottom', side: 'right' },
};

/**
 * Project the linear panel list onto the 2x2 (4-corner) workspace grid.
 * - `[half, half, full]` -> Top-Left, Top-Right, Bottom-Left (Bottom-Right open)
 * - `[full, half, half]` -> Top-Left (Top-Right open), Bottom-Left, Bottom-Right
 * - Any other combination fills Top-Left, Top-Right, Bottom-Left cleanly.
 */
export function panelsToQuadrants(
  panels: WorkspacePanelConfig[]
): QuadrantSlots {
  const slots: QuadrantSlots = {
    'top-left': null,
    'top-right': null,
    'bottom-left': null,
    'bottom-right': null,
  };

  if (panels.length === 0) return slots;

  // If the first panel is full-width, it occupies the top row by itself,
  // placing the remaining two panels on the bottom row.
  if (panels[0].width === 'full' && panels.length >= 3) {
    slots['top-left'] = panels[0].id;
    slots['top-right'] = null;
    slots['bottom-left'] = panels[1].id;
    slots['bottom-right'] = panels[2].id;
    return slots;
  }

  slots['top-left'] = panels[0]?.id ?? null;
  slots['top-right'] = panels[1]?.id ?? null;
  slots['bottom-left'] = panels[2]?.id ?? null;
  slots['bottom-right'] = null;
  return slots;
}

/**
 * Convert a 4-corner grid arrangement back into ordered WorkspacePanelConfigs.
 * - A row containing 2 panels renders both side-by-side (`half`).
 * - A row containing 1 panel expands that panel across the row (`full`).
 */
export function quadrantsToPanels(
  slots: QuadrantSlots
): WorkspacePanelConfig[] {
  const topIds = [slots['top-left'], slots['top-right']].filter(
    (id): id is WorkspacePanelId => id !== null
  );
  const bottomIds = [slots['bottom-left'], slots['bottom-right']].filter(
    (id): id is WorkspacePanelId => id !== null
  );

  const result: WorkspacePanelConfig[] = [];

  if (topIds.length === 1) {
    result.push({ id: topIds[0], width: 'full' });
  } else {
    for (const id of topIds) {
      result.push({ id, width: 'half' });
    }
  }

  if (bottomIds.length === 1) {
    result.push({ id: bottomIds[0], width: 'full' });
  } else {
    for (const id of bottomIds) {
      result.push({ id, width: 'half' });
    }
  }

  return result;
}

/**
 * Place `draggedId` into `targetQuadrant` on the 4-corner layout grid.
 * - Dropping onto an occupied corner swaps the two views.
 * - Dropping onto the open 4th corner moves the view there, pairing it with
 *   its new row neighbor and expanding the vacated row's solo view to full width.
 */
export function dropPanelInQuadrant(
  panels: WorkspacePanelConfig[],
  draggedId: WorkspacePanelId,
  targetQuadrant: QuadrantId
): WorkspacePanelConfig[] {
  const slots = panelsToQuadrants(panels);
  const sourceQuadrant = QUADRANT_ORDER.find((q) => slots[q] === draggedId);
  if (!sourceQuadrant || sourceQuadrant === targetQuadrant) {
    return panels;
  }

  const occupant = slots[targetQuadrant];
  const nextSlots: QuadrantSlots = { ...slots };
  nextSlots[targetQuadrant] = draggedId;
  nextSlots[sourceQuadrant] = occupant;

  return quadrantsToPanels(nextSlots);
}

export function getQuadrantRowPartner(quadrant: QuadrantId): QuadrantId {
  switch (quadrant) {
    case 'top-left':
      return 'top-right';
    case 'top-right':
      return 'top-left';
    case 'bottom-left':
      return 'bottom-right';
    case 'bottom-right':
      return 'bottom-left';
  }
}

