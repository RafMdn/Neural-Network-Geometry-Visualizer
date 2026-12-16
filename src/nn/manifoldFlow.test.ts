import test from 'node:test';
import assert from 'node:assert/strict';
import { generateDataset } from './datasets';
import {
  buildManifoldFlowSequence,
  evalCardinalSpline,
  sampleManifoldFlow,
} from './manifoldFlow';

test('evalCardinalSpline passes exactly through endpoints p1 (u=0) and p2 (u=1)', () => {
  assert.equal(evalCardinalSpline(0, 1, 3, 2, 0), 1);
  assert.equal(evalCardinalSpline(0, 1, 3, 2, 1), 3);
  const mid = evalCardinalSpline(0, 1, 3, 4, 0.5);
  assert.ok(mid > 1.5 && mid < 2.5, `expected smooth midpoint near 2, got ${mid}`);
});

test('nonlinear tanh multi-layer sequence curves orthogonal grid lines across hidden layers and separates rings', () => {
  const rings = generateDataset('rings', 140, 0.025, 42);
  const seq = buildManifoldFlowSequence(rings, 'tanh', [6, 6, 4], 140, 2026, 7, 17, 1.0);

  assert.equal(seq.keyframes.length, 4); // Input + 3 hidden layers
  assert.equal(seq.keyframes[0].id, 'input');
  assert.ok(seq.keyframes[0].bendIndex < 1e-6, 'input grid must start strictly straight');
  assert.ok(
    seq.finalAccuracy >= 0.9,
    `expected multi-layer tanh accuracy >= 90%, got ${(seq.finalAccuracy * 100).toFixed(1)}%`
  );

  const finalKf = seq.keyframes[3];
  assert.ok(
    finalKf.bendIndex > 0.08,
    `expected final hidden manifold to curve/fold grid lines, got bendIndex=${finalKf.bendIndex}`
  );
  assert.ok(finalKf.cutLine !== null, 'final hidden layer should expose exact linear decision cut');
  assert.ok(
    finalKf.separability >= 0.9,
    `expected final hidden manifold separability >= 90%, got ${(finalKf.separability * 100).toFixed(1)}%`
  );
});

test('linear multi-layer network keeps grid lines strictly straight across every layer and mid-spline frame', () => {
  const rings = generateDataset('rings', 120, 0.025, 42);
  const seq = buildManifoldFlowSequence(rings, 'linear', [6, 6, 4], 60, 2026, 7, 17, 1.0);

  for (const kf of seq.keyframes) {
    assert.ok(
      kf.bendIndex < 1e-4,
      `expected linear keyframe ${kf.label} to stay straight, got bendIndex=${kf.bendIndex}`
    );
  }

  // Even mid-Catmull-Rom interpolation across layers must keep lines strictly straight
  const midFrame = sampleManifoldFlow(seq, 1.47, 'catmull-rom');
  assert.ok(
    midFrame.bendIndex < 1e-4,
    `expected mid-interpolation linear grid to remain strictly straight, got bendIndex=${midFrame.bendIndex}`
  );
});

test('sampleManifoldFlow matches integer keyframes exactly and transitions smoothly across segments', () => {
  const rings = generateDataset('rings', 100, 0.025, 42);
  const seq = buildManifoldFlowSequence(rings, 'relu', [6, 5, 4], 120, 2026, 7, 15, 1.0);

  const f0 = sampleManifoldFlow(seq, 0, 'catmull-rom');
  assert.equal(f0.stageLabel, 'Input');
  assert.equal(f0.cutLineOpacity, 0);
  assert.ok(
    Math.abs(f0.verticalLines[3][7].mx - seq.keyframes[0].verticalLines[3][7].mx) < 1e-6
  );

  const fMid = sampleManifoldFlow(seq, 1.5, 'catmull-rom');
  assert.equal(fMid.stageLabel, 'Layer 1 → Layer 2');
  assert.equal(fMid.cutLineOpacity, 0);
  assert.ok(Number.isFinite(fMid.verticalLines[3][7].mx));
  assert.ok(Number.isFinite(fMid.verticalLines[3][7].mz));

  const fEnd = sampleManifoldFlow(seq, 3.0, 'catmull-rom');
  assert.equal(fEnd.stageLabel, 'Layer 3');
  assert.equal(fEnd.cutLineOpacity, 1);
  assert.ok(
    Math.abs(fEnd.verticalLines[3][7].mx - seq.keyframes[3].verticalLines[3][7].mx) < 1e-6
  );
});
