import test from 'node:test';
import assert from 'node:assert/strict';
import { generateDataset } from './datasets';
import { cloneNetwork, createNetwork, trainEpoch } from './network';
import {
  LOG_FLOOR,
  buildGradientSeriesMeta,
  diagnoseGradientFlow,
  formatGradientChartData,
  formatGradientNorm,
} from './gradients';

test('trainEpoch records per-layer L2 gradient norms and caps history cleanly', () => {
  const data = generateDataset('spiral', 120, 0.02, 42);
  const net = createNetwork([8, 8, 4], 'tanh', 1337);
  assert.equal(net.gradientNormHistory.length, 0);

  for (let i = 0; i < 12; i++) {
    trainEpoch(net, data, 0.03);
  }

  assert.equal(net.gradientNormHistory.length, 12);
  const latest = net.gradientNormHistory[net.gradientNormHistory.length - 1];
  assert.equal(latest.epoch, 12);
  assert.equal(latest.layerNorms.length, 4); // H1, H2, H3, Output
  for (const norm of latest.layerNorms) {
    assert.ok(Number.isFinite(norm) && norm >= 0, `Invalid gradient norm: ${norm}`);
  }

  const copy = cloneNetwork(net);
  assert.deepEqual(copy.gradientNormHistory, net.gradientNormHistory);
});

test('deep Sigmoid network exhibits stronger Layer 1 gradient attenuation than ReLU', () => {
  const data = generateDataset('spiral', 160, 0.02, 42);
  const sigNet = createNetwork([8, 8, 4], 'sigmoid', 1337);
  const reluNet = createNetwork([8, 8, 4], 'relu', 1337);

  for (let i = 0; i < 10; i++) {
    trainEpoch(sigNet, data, 0.03);
    trainEpoch(reluNet, data, 0.03);
  }

  const sigDiag = diagnoseGradientFlow(sigNet.gradientNormHistory, sigNet.layers.length);
  const reluDiag = diagnoseGradientFlow(reluNet.gradientNormHistory, reluNet.layers.length);

  assert.ok(sigDiag.firstLayerNorm !== null && reluDiag.firstLayerNorm !== null);
  assert.ok(sigDiag.decayRatio !== null && reluDiag.decayRatio !== null);
  assert.ok(
    sigDiag.firstLayerNorm < reluDiag.firstLayerNorm,
    `Expected Sigmoid L1 gradient (${sigDiag.firstLayerNorm}) < ReLU L1 gradient (${reluDiag.firstLayerNorm})`
  );
  assert.ok(
    sigDiag.status === 'vanishing' || sigDiag.status === 'attenuated',
    `Expected Sigmoid 3-hidden-layer flow to be vanishing or attenuated, got ${sigDiag.status}`
  );
});

test('diagnoseGradientFlow classifies idle, healthy, attenuated, and vanishing regimes', () => {
  assert.equal(diagnoseGradientFlow([], 4).status, 'idle');

  const vanishing = diagnoseGradientFlow(
    [{ epoch: 5, layerNorms: [0.0004, 0.003, 0.02, 0.14] }],
    4
  );
  assert.equal(vanishing.status, 'vanishing');
  assert.ok(vanishing.decayRatio !== null && vanishing.decayRatio < 0.05);

  const attenuated = diagnoseGradientFlow(
    [{ epoch: 5, layerNorms: [0.015, 0.04, 0.08, 0.12] }],
    4
  );
  assert.equal(attenuated.status, 'attenuated');

  const healthy = diagnoseGradientFlow(
    [{ epoch: 5, layerNorms: [0.11, 0.13, 0.12, 0.15] }],
    4
  );
  assert.equal(healthy.status, 'healthy');
});

test('formatGradientChartData clamps zero values safely in log scale and downsamples large histories', () => {
  const history = Array.from({ length: 240 }, (_, idx) => ({
    epoch: idx + 1,
    layerNorms: [idx === 0 ? 0 : 0.0001 * (idx + 1), 0.12],
  }));

  const logRows = formatGradientChartData(history, 2, true, 60);
  assert.equal(logRows.length, 60);
  assert.equal(logRows[0].epoch, 1);
  assert.equal(logRows[0].l0, LOG_FLOOR);
  assert.equal(logRows[logRows.length - 1].epoch, 240);

  const linRows = formatGradientChartData(history, 2, false, 60);
  assert.equal(linRows[0].l0, 0);

  const meta = buildGradientSeriesMeta(4);
  assert.deepEqual(
    meta.map((m) => m.shortLabel),
    ['H1', 'H2', 'H3', 'Output']
  );
  assert.equal(formatGradientNorm(0.00034), '3.4e-4');
  assert.equal(formatGradientNorm(0.1423), '0.142');
});
