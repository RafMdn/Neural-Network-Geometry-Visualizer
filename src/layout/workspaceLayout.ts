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
