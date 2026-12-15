import test from 'node:test';
import assert from 'node:assert/strict';
import {
  DEFAULT_WORKSPACE_LAYOUT,
  WORKSPACE_PRESETS,
  detectActivePreset,
  deserializeWorkspaceLayout,
  nudgePanel,
  reorderPanels,
  resolvePanelColSpans,
  serializeWorkspaceLayout,
  togglePanelWidth,
} from './workspaceLayout';

test('reorderPanels moves dragged section cleanly forward and backward', () => {
  const movedUp = reorderPanels(DEFAULT_WORKSPACE_LAYOUT, 'inspector', 'stage');
  assert.deepEqual(
    movedUp.map((p) => p.id),
    ['inspector', 'stage', 'network']
  );

  const movedBack = reorderPanels(movedUp, 'inspector', 'network');
  assert.deepEqual(
    movedBack.map((p) => p.id),
    ['stage', 'network', 'inspector']
  );
});

test('nudgePanel swaps adjacent panels and respects array boundaries', () => {
  const nudged = nudgePanel(DEFAULT_WORKSPACE_LAYOUT, 'inspector', -1);
  assert.deepEqual(
    nudged.map((p) => p.id),
    ['stage', 'inspector', 'network']
  );

  const clampedStart = nudgePanel(DEFAULT_WORKSPACE_LAYOUT, 'stage', -1);
  assert.deepEqual(
    clampedStart.map((p) => p.id),
    ['stage', 'network', 'inspector']
  );

  const clampedEnd = nudgePanel(DEFAULT_WORKSPACE_LAYOUT, 'inspector', 1);
  assert.deepEqual(
    clampedEnd.map((p) => p.id),
    ['stage', 'network', 'inspector']
  );
});

test('resolvePanelColSpans assigns 5/7 for Stage+Network and 6/6 for Network+Inspector', () => {
  assert.deepEqual(resolvePanelColSpans(DEFAULT_WORKSPACE_LAYOUT), [5, 7, 12]);

  const netInsp = WORKSPACE_PRESETS.find((p) => p.id === 'network-inspector')!;
  assert.deepEqual(resolvePanelColSpans(netInsp.panels), [6, 6, 12]);

  const stageInsp = WORKSPACE_PRESETS.find((p) => p.id === 'stage-inspector')!;
  assert.deepEqual(resolvePanelColSpans(stageInsp.panels), [6, 6, 12]);

  // Swapped Network + Stage still uses 7 / 5
  const swapped = reorderPanels(DEFAULT_WORKSPACE_LAYOUT, 'network', 'stage');
  assert.deepEqual(resolvePanelColSpans(swapped), [7, 5, 12]);
});

test('togglePanelWidth and detectActivePreset track presets and custom layouts', () => {
  assert.equal(detectActivePreset(DEFAULT_WORKSPACE_LAYOUT), 'default');

  const custom = togglePanelWidth(DEFAULT_WORKSPACE_LAYOUT, 'inspector');
  assert.equal(custom[2].width, 'half');
  assert.equal(detectActivePreset(custom), 'custom');

  // Reordering and toggling back to match network-inspector preset
  const netInsp = WORKSPACE_PRESETS.find((p) => p.id === 'network-inspector')!;
  assert.equal(detectActivePreset(netInsp.panels), 'network-inspector');
});

test('serialize and deserialize safely handle valid layouts and corrupt input', () => {
  const netInsp = WORKSPACE_PRESETS.find((p) => p.id === 'network-inspector')!;
  const raw = serializeWorkspaceLayout(netInsp.panels);
  assert.deepEqual(deserializeWorkspaceLayout(raw), netInsp.panels);

  assert.deepEqual(deserializeWorkspaceLayout(null), DEFAULT_WORKSPACE_LAYOUT);
  assert.deepEqual(
    deserializeWorkspaceLayout('{invalid json'),
    DEFAULT_WORKSPACE_LAYOUT
  );
  assert.deepEqual(
    deserializeWorkspaceLayout(JSON.stringify([{ id: 'stage', width: 'half' }])),
    DEFAULT_WORKSPACE_LAYOUT
  );
});
