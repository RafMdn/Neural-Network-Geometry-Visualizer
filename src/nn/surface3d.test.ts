import test from 'node:test';
import assert from 'node:assert/strict';
import { generateDataset } from './datasets';
import { createNetwork, forwardSample, trainEpoch } from './network';
import {
  DEFAULT_CAMERA_3D,
  buildSortedSurfaceQuads,
  evaluateDataPointLogits,
  evaluateLogitSurface,
  projectPoint3D,
} from './surface3d';

test('evaluateLogitSurface matches forwardSample raw output logits exactly', () => {
  const net = createNetwork([6, 4], 'tanh', 77);
  const surface = evaluateLogitSurface(net, 9, 1.0, null);

  assert.equal(surface.resolution, 9);
  assert.equal(surface.logits.length, 81);
  assert.equal(surface.isOutputLayer, true);

  // Check corner & center nodes match forwardSample exact pre-activation logit
  const lastLayer = net.layers.length - 1;
  for (const [row, col] of [
    [0, 0],
    [4, 4],
    [8, 8],
    [2, 7],
  ]) {
    const x = surface.xs[col];
    const y = surface.ys[row];
    const cache = forwardSample(net, x, y);
    const expectedLogit = cache.preActivations[lastLayer][0];
    assert.ok(
      Math.abs(surface.logits[row * 9 + col] - expectedLogit) < 1e-6,
      `Expected logit ${expectedLogit}, got ${surface.logits[row * 9 + col]}`
    );
  }
});

test('linear network produces a strictly flat 3D logit plane (planarityR2 ≈ 1)', () => {
  const data = generateDataset('spiral', 120, 0.02, 42);
  const linearNet = createNetwork([6, 6], 'linear', 1337);
  for (let i = 0; i < 40; i++) {
    trainEpoch(linearNet, data, 0.03);
  }

  const surface = evaluateLogitSurface(linearNet, 17, 1.0, null);
  assert.ok(
    surface.planarityR2 > 0.9999,
    `Linear network logit surface should be strictly flat, got R²=${surface.planarityR2}`
  );
});

test('trained nonlinear spiral network produces a strongly curved 3D logit landscape', () => {
  const data = generateDataset('spiral', 180, 0.02, 42);
  const net = createNetwork([8, 8, 4], 'tanh', 1337);
  for (let i = 0; i < 240; i++) {
    trainEpoch(net, data, 0.03);
  }

  const surface = evaluateLogitSurface(net, 19, 1.0, null);
  assert.ok(
    surface.minLogit < -1.5 && surface.maxLogit > 1.5,
    `Trained spiral should form strong positive ridges and negative valleys, got [${surface.minLogit}, ${surface.maxLogit}]`
  );
  assert.ok(
    surface.planarityR2 < 0.75,
    `Trained spiral logit surface should be strongly non-planar, got R²=${surface.planarityR2}`
  );

  // Layer 1 neuron pre-activation should still be a flat plane
  const l1Surface = evaluateLogitSurface(net, 13, 1.0, {
    layerIndex: 0,
    neuronIndex: 0,
  });
  assert.ok(
    l1Surface.planarityR2 > 0.9999,
    `Layer 1 pre-activation z should be strictly planar, got R²=${l1Surface.planarityR2}`
  );
});

test('projectPoint3D elevates positive Z above negative Z and buildSortedSurfaceQuads sorts back-to-front', () => {
  const low = projectPoint3D(0, 0, -0.8, DEFAULT_CAMERA_3D, 460, 460);
  const high = projectPoint3D(0, 0, 0.8, DEFAULT_CAMERA_3D, 460, 460);
  // Screen Y increases downward, so higher +Z must have smaller sy
  assert.ok(
    high.sy < low.sy - 20,
    `Positive Z should project higher on screen: high.sy=${high.sy}, low.sy=${low.sy}`
  );

  const net = createNetwork([6, 4], 'tanh', 42);
  const surface = evaluateLogitSurface(net, 12, 1.0, null);
  const quads = buildSortedSurfaceQuads(surface, DEFAULT_CAMERA_3D, 460, 460);
  assert.equal(quads.length, 11 * 11);

  for (let i = 1; i < quads.length; i++) {
    assert.ok(
      quads[i].avgDepth >= quads[i - 1].avgDepth - 1e-9,
      'Quads must be sorted back-to-front by ascending camera depth'
    );
  }

  const pts = evaluateDataPointLogits(net, generateDataset('xor', 20, 0.02, 1), null);
  assert.equal(pts.length, 20);
  assert.ok(pts.every((p) => Number.isFinite(p.logit)));
});
