import test from 'node:test';
import assert from 'node:assert/strict';
import { createNetwork, evaluateMetrics, trainEpoch } from './network';
import { generateDataset } from './datasets';
import { buildSandboxContextSnapshot } from './assistantContext';
import {
  buildHistoryFallbackInput,
  formatSystemInstruction,
  getSuggestedPrompts,
  sanitizeSnapshot,
  validateChatRequest,
} from './assistantPrompt';

test('buildSandboxContextSnapshot extracts live formulas, weights, and metrics', () => {
  const data = generateDataset('spiral', 120, 0.03, 42);
  const net = createNetwork([6, 4], 'tanh', 1337);
  let metrics = evaluateMetrics(net, data);
  for (let i = 0; i < 5; i++) {
    metrics = trainEpoch(net, data, 0.03);
  }

  const snapshot = buildSandboxContextSnapshot({
    network: net,
    datasetId: 'spiral',
    metrics,
    stageView: 'decision',
    selectedLatentLayer: 2,
    showHalfPlanes: true,
    inspectedNeuron: { layerIndex: 0, neuronIndex: 2 },
    probePoint: { x: 0.42, y: -0.35 },
    learningRate: 0.03,
    noise: 0.03,
  });

  assert.equal(snapshot.datasetId, 'spiral');
  assert.equal(snapshot.datasetName, 'Two Spirals');
  assert.equal(snapshot.linearlySeparable, false);
  assert.deepEqual(snapshot.hiddenLayers, [6, 4]);
  assert.equal(snapshot.epoch, 5);
  assert.ok(snapshot.inspectedNeuron);
  assert.equal(
    snapshot.inspectedNeuron.layerTitle,
    'Hidden Layer 1 · Neuron 3'
  );
  assert.equal(snapshot.inspectedNeuron.isFirstHidden, true);
  assert.ok(snapshot.inspectedNeuron.symbolicSumFormula.includes('x₁'));
  assert.ok(snapshot.inspectedNeuron.substitutedFormula.includes('z ='));
  assert.equal(snapshot.inspectedNeuron.topIncomingTerms.length, 2);
});

test('formatSystemInstruction embeds live architecture, view, and neuron math', () => {
  const net = createNetwork([8, 8, 4], 'linear', 1337);
  const data = generateDataset('spiral', 80, 0.03, 42);
  const metrics = evaluateMetrics(net, data);

  const snapshot = buildSandboxContextSnapshot({
    network: net,
    datasetId: 'spiral',
    metrics,
    stageView: 'surface3d',
    selectedLatentLayer: 3,
    showHalfPlanes: false,
    inspectedNeuron: null,
    probePoint: { x: 0.1, y: 0.2 },
    learningRate: 0.03,
    noise: 0.03,
  });

  const instruction = formatSystemInstruction(snapshot);
  assert.ok(instruction.includes('Two Spirals'));
  assert.ok(instruction.includes('2 -> 8 -> 8 -> 4 -> 1'));
  assert.ok(instruction.includes('3D Perspective Logit Surface'));
  assert.ok(instruction.includes('Output Neuron'));
  assert.ok(instruction.includes('z ='));
});

test('getSuggestedPrompts adapts to linear limitation, 3D surface, and latent space', () => {
  const net = createNetwork([8, 8], 'linear', 1337);
  const data = generateDataset('spiral', 80, 0.03, 42);
  const metrics = evaluateMetrics(net, data);

  const linearSnap = buildSandboxContextSnapshot({
    network: net,
    datasetId: 'spiral',
    metrics,
    stageView: 'decision',
    selectedLatentLayer: 2,
    showHalfPlanes: false,
    inspectedNeuron: null,
    probePoint: { x: 0, y: 0 },
    learningRate: 0.03,
    noise: 0.03,
  });
  const linearPrompts = getSuggestedPrompts(linearSnap);
  assert.equal(linearPrompts.length, 3);
  assert.ok(linearPrompts[0].toLowerCase().includes('linear'));

  const surfacePrompts = getSuggestedPrompts({
    ...linearSnap,
    activation: 'tanh',
    stageView: 'surface3d',
  });
  assert.ok(surfacePrompts[0].includes('3D'));

  const latentPrompts = getSuggestedPrompts({
    ...linearSnap,
    activation: 'tanh',
    stageView: 'latent',
    selectedLatentLayer: 2,
  });
  assert.ok(latentPrompts[0].includes('Layer 2'));
});

test('validateChatRequest rejects empty or oversized messages and sanitizes inputs', () => {
  assert.equal(validateChatRequest(null).ok, false);
  assert.equal(validateChatRequest({ message: '   ' }).ok, false);
  assert.equal(validateChatRequest({ message: 'a'.repeat(2005) }).ok, false);

  const valid = validateChatRequest({
    message: '  Why do spirals need nonlinear activations?  ',
    sessionId: 'invalid session id with spaces!',
    history: [
      { role: 'user', text: 'Hi' },
      { role: 'system', text: 'ignored role' },
      { role: 'assistant', text: 'Hello!' },
    ],
    snapshot: {
      datasetId: 'spiral',
      datasetName: 'Two Spirals',
      linearlySeparable: false,
      hiddenLayers: [8, 8, 4],
      activation: 'tanh',
      epoch: 120,
      loss: 0.04,
      accuracy: 0.99,
      stageView: 'decision',
      probePoint: { x: 99, y: -99 },
    },
  });

  assert.equal(valid.ok, true);
  if (valid.ok) {
    assert.equal(
      valid.value.message,
      'Why do spirals need nonlinear activations?'
    );
    assert.equal(valid.value.sessionId, null);
    assert.equal(valid.value.history.length, 2);
    assert.ok(valid.value.snapshot);
    assert.equal(valid.value.snapshot.probePoint.x, 2);
    assert.equal(valid.value.snapshot.probePoint.y, -2);
  }
});

test('sanitizeSnapshot returns null for malformed primitives and buildHistoryFallbackInput preserves turns', () => {
  assert.equal(sanitizeSnapshot('bad'), null);
  assert.equal(sanitizeSnapshot([]), null);

  const combined = buildHistoryFallbackInput(
    [
      { role: 'user', text: 'What is a logit?' },
      { role: 'assistant', text: 'It is the raw pre-activation score z.' },
    ],
    'How does sigmoid turn it into a probability?'
  );
  assert.ok(combined.includes('Learner: What is a logit?'));
  assert.ok(combined.includes('Tutor: It is the raw pre-activation score z.'));
  assert.ok(
    combined.includes("Learner's new question: How does sigmoid turn it into a probability?")
  );
});
