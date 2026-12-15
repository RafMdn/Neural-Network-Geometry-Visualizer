import test from 'node:test';
import assert from 'node:assert/strict';
import { createNetwork, forwardSample } from './network';
import { inspectNeuron } from './inspector';

test('inspectNeuron reproduces exact forwardSample pre-activation and activation for Layer 1', () => {
  const net = createNetwork([6, 4], 'tanh', 42);
  const probe = { x: 0.45, y: -0.32 };
  const report = inspectNeuron(net, 0, 2, probe);
  const cache = forwardSample(net, probe.x, probe.y);

  assert.equal(report.layerTitle, 'Hidden Layer 1 · Neuron 3');
  assert.equal(report.terms.length, 2);
  assert.equal(report.terms[0].inputLabel, 'x₁');
  assert.equal(report.terms[1].inputLabel, 'x₂');

  const recomputedZ =
    report.terms.reduce((sum, t) => sum + t.weight * t.inputValue, 0) +
    report.bias;
  assert.ok(Math.abs(recomputedZ - report.preActivation) < 1e-10);
  assert.ok(
    Math.abs(report.preActivation - cache.preActivations[0][2]) < 1e-10
  );
  assert.ok(
    Math.abs(report.activationValue - cache.activations[1][2]) < 1e-10
  );
  assert.equal(report.outgoing.length, 4);
  assert.equal(report.outgoing[0].targetLabel, 'H2·1');
});

test('inspectNeuron exposes all incoming hidden activations for deeper layers and output neuron', () => {
  const net = createNetwork([8, 6, 4], 'relu', 99);
  const probe = { x: -0.6, y: 0.25 };

  const l2Report = inspectNeuron(net, 1, 0, probe);
  assert.equal(l2Report.terms.length, 8);
  assert.equal(l2Report.terms[0].inputLabel, 'h1¹');
  assert.equal(l2Report.outgoing.length, 4);
  assert.equal(l2Report.predictedClass, null);

  const outReport = inspectNeuron(net, 3, 0, probe);
  assert.equal(outReport.isOutputLayer, true);
  assert.equal(outReport.layerTitle, 'Output Neuron');
  assert.equal(outReport.terms.length, 4);
  assert.equal(outReport.outgoing.length, 0);
  assert.ok(outReport.activationValue >= 0 && outReport.activationValue <= 1);
  assert.equal(
    outReport.predictedClass,
    outReport.activationValue >= 0.5 ? 1 : 0
  );
});

test('inspectNeuron handles zero-hidden-layer network cleanly', () => {
  const net = createNetwork([], 'linear', 17);
  const report = inspectNeuron(net, 0, 0, { x: 0.2, y: 0.8 });
  assert.equal(report.isOutputLayer, true);
  assert.equal(report.terms.length, 2);
  assert.equal(report.terms[0].inputLabel, 'x₁');
  assert.equal(report.outgoing.length, 0);
});
