import test from 'node:test';
import assert from 'node:assert/strict';
import { generateDataset } from './datasets';
import {
  findNearestDataPoint,
  findNearestProjectedIndex,
  formatSelectedPointFullLabel,
  formatSelectedPointShortLabel,
  reconcileSelectedPoint,
  selectCustomCoordinate,
  selectDatasetPoint,
  selectPointFromPlaneClick,
} from './pointSelection';

test('selectPointFromPlaneClick snaps to nearby dataset point and preserves exact metadata', () => {
  const data = generateDataset('spiral', 120, 0.02, 42);
  const target = data[17];

  // Click slightly offset from point #18 (index 17)
  const selected = selectPointFromPlaneClick(
    data,
    target.x + 0.015,
    target.y - 0.012,
    0.085
  );

  assert.equal(selected.dataIndex, 17);
  assert.equal(selected.trueLabel, target.label);
  assert.ok(Math.abs(selected.x - target.x) < 1e-6);
  assert.ok(Math.abs(selected.y - target.y) < 1e-6);
  assert.equal(formatSelectedPointShortLabel(selected), '#18');
  assert.equal(
    formatSelectedPointFullLabel(selected),
    `Point #18 · ${target.label === 0 ? 'Class A' : 'Class B'}`
  );
});

test('selectPointFromPlaneClick selects custom coordinate when clicking open space', () => {
  const data = generateDataset('xor', 80, 0.01, 42);
  // (0, 0) is empty in XOR quadrants (points start at radius >= 0.14)
  const selected = selectPointFromPlaneClick(data, 0.0, 0.0, 0.085);

  assert.equal(selected.dataIndex, null);
  assert.equal(selected.trueLabel, null);
  assert.equal(selected.x, 0);
  assert.equal(selected.y, 0);
  assert.equal(formatSelectedPointShortLabel(selected), 'Selected');
  assert.equal(formatSelectedPointFullLabel(selected), 'Custom Point');
});

test('selectDatasetPoint and reconcileSelectedPoint stay synced when noise changes', () => {
  const clean = generateDataset('spiral', 100, 0.01, 42);
  const noisy = generateDataset('spiral', 100, 0.12, 42);

  const initial = selectDatasetPoint(clean, 25);
  assert.ok(initial);
  assert.equal(initial.dataIndex, 25);

  const reconciled = reconcileSelectedPoint(initial, noisy);
  assert.equal(reconciled.dataIndex, 25);
  assert.equal(reconciled.trueLabel, noisy[25].label);
  assert.ok(Math.abs(reconciled.x - Math.max(-1, Math.min(1, noisy[25].x))) < 1e-6);
});

test('findNearestDataPoint and findNearestProjectedIndex respect radius thresholds', () => {
  const data = [
    { x: -0.5, y: -0.5, label: 0 as const },
    { x: 0.6, y: 0.4, label: 1 as const },
  ];

  assert.equal(findNearestDataPoint(data, 0.58, 0.41, 0.05)?.index, 1);
  assert.equal(findNearestDataPoint(data, 0.0, 0.0, 0.05), null);

  const projected = [
    { x: 100, y: 120 },
    { x: 250, y: 310 },
  ];
  assert.equal(findNearestProjectedIndex(projected, 254, 307, 12), 1);
  assert.equal(findNearestProjectedIndex(projected, 20, 20, 12), null);
});

test('selectCustomCoordinate clamps coordinates cleanly to [-1, 1]', () => {
  const pt = selectCustomCoordinate(1.4, -1.8);
  assert.equal(pt.x, 1);
  assert.equal(pt.y, -1);
  assert.equal(pt.dataIndex, null);
  assert.equal(pt.trueLabel, null);
});
