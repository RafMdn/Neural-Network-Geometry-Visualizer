import test from 'node:test';
import assert from 'node:assert/strict';
import {
  DEFAULT_WORKSPACE_LAYOUT,
  WORKSPACE_PRESETS,
  detectActivePreset,
  deserializeWorkspaceLayout,
  dropPanelInQuadrant,
  nudgePanel,
  panelsToQuadrants,
  quadrantsToPanels,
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

test('panelsToQuadrants maps default and top-full layouts to the 2x2 corner grid', () => {
  assert.deepEqual(panelsToQuadrants(DEFAULT_WORKSPACE_LAYOUT), {
    'top-left': 'stage',
    'top-right': 'network',
    'bottom-left': 'inspector',
    'bottom-right': null,
  });

  const topFull = [
    { id: 'stage' as const, width: 'full' as const },
    { id: 'inspector' as const, width: 'half' as const },
    { id: 'network' as const, width: 'half' as const },
  ];
  assert.deepEqual(panelsToQuadrants(topFull), {
    'top-left': 'stage',
    'top-right': null,
    'bottom-left': 'inspector',
    'bottom-right': 'network',
  });
  assert.deepEqual(quadrantsToPanels(panelsToQuadrants(topFull)), topFull);
});

test('dropPanelInQuadrant swaps occupied corners cleanly and matches presets', () => {
  // Dragging Inspector into Top-Right swaps with Network -> Plane + Inspector
  const swapped = dropPanelInQuadrant(
    DEFAULT_WORKSPACE_LAYOUT,
    'inspector',
    'top-right'
  );
  assert.deepEqual(swapped, [
    { id: 'stage', width: 'half' },
    { id: 'inspector', width: 'half' },
    { id: 'network', width: 'full' },
  ]);
  assert.equal(detectActivePreset(swapped), 'stage-inspector');

  // Dropping onto its own corner is a no-op
  assert.deepEqual(
    dropPanelInQuadrant(DEFAULT_WORKSPACE_LAYOUT, 'stage', 'top-left'),
    DEFAULT_WORKSPACE_LAYOUT
  );
});

test('dropPanelInQuadrant moves a panel into the open 4th corner and rebalances rows', () => {
  // Moving Network from Top-Right into Bottom-Right leaves Stage full-width on top
  // and pairs Inspector + Network side-by-side on the bottom row
  const movedToEmpty = dropPanelInQuadrant(
    DEFAULT_WORKSPACE_LAYOUT,
    'network',
    'bottom-right'
  );
  assert.deepEqual(movedToEmpty, [
    { id: 'stage', width: 'full' },
    { id: 'inspector', width: 'half' },
    { id: 'network', width: 'half' },
  ]);
  assert.deepEqual(resolvePanelColSpans(movedToEmpty), [12, 6, 6]);

  // Moving Inspector from Bottom-Left into Top-Right brings it back beside Stage
  const movedBackUp = dropPanelInQuadrant(movedToEmpty, 'inspector', 'top-right');
  assert.deepEqual(movedBackUp, [
    { id: 'stage', width: 'half' },
    { id: 'inspector', width: 'half' },
    { id: 'network', width: 'full' },
  ]);
});

