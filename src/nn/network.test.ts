import test from 'node:test';
import assert from 'node:assert/strict';
import { generateDataset } from './datasets';
import {
  computeHalfPlaneLine,
  createNetwork,
  evaluateFieldGrid,
  evaluateMetrics,
  forwardSample,
  trainEpoch,
} from './network';

test('linear activation cannot solve XOR beyond near-chance', () => {
  const data = generateDataset('xor', 160, 0.02, 7);
  const net = createNetwork([6, 6], 'linear', 101);
  for (let i = 0; i < 150; i++) {
    trainEpoch(net, data, 0.03);
  }
  const metrics = evaluateMetrics(net, data);
  assert.ok(
    metrics.accuracy < 0.65,
    `Expected linear network on XOR to stay near linear bound, got ${metrics.accuracy}`
  );
});

test('nonlinear tanh activation solves XOR cleanly', () => {
  const data = generateDataset('xor', 160, 0.02, 7);
  const net = createNetwork([6, 4], 'tanh', 101);
  for (let i = 0; i < 200; i++) {
    trainEpoch(net, data, 0.035);
  }
  const metrics = evaluateMetrics(net, data);
  assert.ok(
    metrics.accuracy >= 0.96,
    `Expected nonlinear tanh network on XOR to achieve >=96%, got ${metrics.accuracy}`
  );
});

test('multi-layer nonlinear network learns the two-spiral dataset', () => {
  const data = generateDataset('spiral', 200, 0.02, 42);
  const net = createNetwork([8, 8, 4], 'tanh', 1337);
  const initial = evaluateMetrics(net, data);

  for (let i = 0; i < 400; i++) {
    trainEpoch(net, data, 0.03);
  }
  const finalMetrics = evaluateMetrics(net, data);

  assert.ok(
    finalMetrics.loss < initial.loss * 0.25,
    `Expected spiral loss to drop sharply: initial=${initial.loss}, final=${finalMetrics.loss}`
  );
  assert.ok(
    finalMetrics.accuracy >= 0.94,
    `Expected spiral accuracy >=94%, got ${finalMetrics.accuracy}`
  );
});

test('linear network fails on two-spiral dataset (straight line limit)', () => {
  const data = generateDataset('spiral', 200, 0.02, 42);
  const net = createNetwork([8, 8, 4], 'linear', 1337);
  for (let i = 0; i < 200; i++) {
    trainEpoch(net, data, 0.03);
  }
  const finalMetrics = evaluateMetrics(net, data);
  assert.ok(
    finalMetrics.accuracy < 0.65,
    `Expected linear network on spiral to stay below 65%, got ${finalMetrics.accuracy}`
  );
});

test('Layer 1 half-plane line matches zero pre-activation crossing', () => {
  const net = createNetwork([4, 4], 'tanh', 55);
  const layer0 = net.layers[0];
  for (let n = 0; n < layer0.outSize; n++) {
    const w1 = layer0.weights[n * 2 + 0];
    const w2 = layer0.weights[n * 2 + 1];
    const b = layer0.biases[n];
    const seg = computeHalfPlaneLine(w1, w2, b, 1.05);
    if (seg) {
      const midX = (seg.x1 + seg.x2) / 2;
      const midY = (seg.y1 + seg.y2) / 2;
      const cache = forwardSample(net, midX, midY);
      // preActivation should be 0 on the half-plane line, so tanh(0) == 0
      assert.ok(
        Math.abs(cache.preActivations[0][n]) < 1e-6,
        `Expected pre-activation ~0 on half-plane line, got ${cache.preActivations[0][n]}`
      );
      assert.ok(Math.abs(cache.activations[1][n]) < 1e-6);
    }
  }
});

test('evaluateFieldGrid returns normalized values in [0, 1]', () => {
  const net = createNetwork([6, 4], 'relu', 21);
  const grid = evaluateFieldGrid(net, 16, 1.05, null);
  assert.equal(grid.length, 256);
  for (let i = 0; i < grid.length; i++) {
    assert.ok(grid[i] >= 0 && grid[i] <= 1, `Out of bounds field value: ${grid[i]}`);
  }
});
