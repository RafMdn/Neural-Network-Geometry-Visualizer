import test from 'node:test';
import assert from 'node:assert/strict';
import { generateDataset } from './datasets';
import { createNetwork, trainEpoch } from './network';
import {
  computeLatentSpace,
  getLatentLayers,
  jacobiEigenSymmetric,
} from './latent';

test('jacobiEigenSymmetric recovers exact eigenvalues for 2x2 symmetric matrix', () => {
  // [[3, 1], [1, 3]] has eigenvalues 4 and 2
  const res = jacobiEigenSymmetric([
    [3, 1],
    [1, 3],
  ]);
  assert.ok(Math.abs(res.values[0] - 4) < 1e-6);
  assert.ok(Math.abs(res.values[1] - 2) < 1e-6);
  // Eigenvectors are orthonormal
  const v0 = res.vectors[0];
  const v1 = res.vectors[1];
  const dotProd = v0[0] * v1[0] + v0[1] * v1[1];
  assert.ok(Math.abs(dotProd) < 1e-6);
});

test('input space latent projection keeps grid lines strictly straight and orthogonal', () => {
  const data = generateDataset('spiral', 120, 0.02, 42);
  const net = createNetwork([6, 4], 'tanh', 101);
  const res = computeLatentSpace(net, data, { layerIndex: 0, mode: 'pca' });

  assert.equal(res.layer.isInput, true);
  assert.equal(res.explainedVariance, 1);
  assert.equal(res.points.length, 120);

  // Horizontal grid lines should have constant y across all samples
  for (const line of res.gridHorizontal) {
    const y0 = line[0].y;
    for (const v of line) {
      assert.ok(Math.abs(v.y - y0) < 1e-6);
    }
  }
});

test('linear network hidden layer preserves straightness of coordinate grid lines (affine only)', () => {
  const data = generateDataset('spiral', 160, 0.02, 42);
  const net = createNetwork([6, 6], 'linear', 1337);
  for (let i = 0; i < 60; i++) {
    trainEpoch(net, data, 0.03);
  }

  const res = computeLatentSpace(net, data, { layerIndex: 2, mode: 'pca' });
  // Every warped horizontal grid line must remain collinear (zero bend!)
  for (const line of res.gridHorizontal) {
    const first = line[0];
    const last = line[line.length - 1];
    const dx = last.x - first.x;
    const dy = last.y - first.y;
    const len = Math.hypot(dx, dy);
    if (len < 1e-5) continue;
    for (const pt of line) {
      const distToLine = Math.abs((pt.x - first.x) * dy - (pt.y - first.y) * dx) / len;
      assert.ok(
        distToLine < 1e-4,
        `Linear network bent a grid line by ${distToLine}`
      );
    }
  }
});

test('trained nonlinear spiral network dramatically increases 2D linear separability in final hidden layer', () => {
  const data = generateDataset('spiral', 200, 0.02, 42);
  const net = createNetwork([8, 8, 4], 'tanh', 1337);
  for (let i = 0; i < 360; i++) {
    trainEpoch(net, data, 0.03);
  }

  const inputRes = computeLatentSpace(net, data, { layerIndex: 0, mode: 'pca' });
  const finalHiddenRes = computeLatentSpace(net, data, {
    layerIndex: 3,
    mode: 'output-aligned',
  });

  assert.ok(
    inputRes.linearSeparability < 0.72,
    `Input spiral should not be linearly separable, got ${inputRes.linearSeparability}`
  );
  assert.ok(
    finalHiddenRes.linearSeparability >= 0.94,
    `Final hidden layer should unwind spiral to >=94% linear separability, got ${finalHiddenRes.linearSeparability}`
  );
  assert.ok(
    finalHiddenRes.decisionLine !== null,
    'Output-aligned final hidden layer should expose exact linear decision boundary'
  );
});

test('1-neuron hidden layer and output layer handle projection without NaN', () => {
  const data = generateDataset('xor', 80, 0.02, 7);
  const net = createNetwork([1], 'tanh', 77);
  const layers = getLatentLayers(net);
  assert.equal(layers.length, 3); // Input, Hidden 1, Output

  for (const layer of layers) {
    const res = computeLatentSpace(net, data, {
      layerIndex: layer.index,
      mode: 'pca',
    });
    for (const pt of res.points) {
      assert.ok(Number.isFinite(pt.x) && Number.isFinite(pt.y));
    }
  }
});

test('neuron-pair axes mode respects selected axes indices', () => {
  const data = generateDataset('rings', 100, 0.02, 9);
  const net = createNetwork([5, 4], 'relu', 99);
  const res = computeLatentSpace(net, data, {
    layerIndex: 1,
    mode: 'axes',
    axisX: 2,
    axisY: 4,
  });
  assert.equal(res.modeUsed, 'axes');
  assert.deepEqual(res.axisLabels, ['Neuron h3', 'Neuron h5']);
  assert.ok(res.explainedVariance >= 0 && res.explainedVariance <= 1);
});
