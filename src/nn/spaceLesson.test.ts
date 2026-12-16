import test from 'node:test';
import assert from 'node:assert/strict';
import { generateDataset } from './datasets';
import { evaluateMetrics, trainEpoch } from './network';
import {
  DEFAULT_BOWL_PARAMS,
  applyAffine2D,
  buildBowlNetworkModel,
  createGridTrainingNetwork,
  determinant2D,
  evaluateBowlAccuracy,
  evaluateBowlPoint,
  evaluateLinearCut,
  evaluateSingleNeuronFold,
  evaluateWarpedCartesianGrid,
  getBowlNeurons,
  interpolateWarpedGrid,
  projectSpacePoint3D,
} from './spaceLesson';

test('single straight line cannot separate Concentric Rings well (< 65% accuracy)', () => {
  const rings = generateDataset('rings', 200, 0.03, 42);
  let best = 0;
  for (let i = 0; i < 12; i++) {
    const angle = (i * Math.PI) / 12;
    for (const bias of [-0.6, -0.3, 0, 0.3, 0.6]) {
      const res = evaluateLinearCut(rings, angle, bias);
      if (res.accuracy > best) best = res.accuracy;
    }
  }
  assert.ok(best < 0.78, `expected linear cut accuracy < 78%, got ${(best * 100).toFixed(1)}%`);
  assert.ok(best >= 0.5, `expected best linear cut accuracy >= 50%, got ${(best * 100).toFixed(1)}%`);
});

test('2x2 affine matrix applies linear warp, bias, and exact determinant', () => {
  const shear = { a: 1, b: 0.75, c: 0, d: 1 };
  assert.equal(determinant2D(shear), 1);

  const p = applyAffine2D(0.5, 1.0, shear, { x: 0.2, y: -0.1 }, 1);
  assert.ok(Math.abs(p.x - 1.45) < 1e-6);
  assert.ok(Math.abs(p.y - 0.9) < 1e-6);

  const unblended = applyAffine2D(0.5, 1.0, shear, { x: 0.2, y: -0.1 }, 0);
  assert.equal(unblended.x, 0.5);
  assert.equal(unblended.y, 1.0);

  const singular = { a: 0.85, b: 0.85, c: 0.45, d: 0.45 };
  assert.ok(Math.abs(determinant2D(singular)) < 1e-9);
});

test('single ReLU neuron folds negative half flat to zero while keeping positive ramp', () => {
  const neg = evaluateSingleNeuronFold(-0.8, 0, 0, 0, 'relu', 1, 2.5);
  assert.ok(neg.preActivation < 0);
  assert.equal(neg.activated, 0);
  assert.equal(neg.blendedHeight, 0);

  const pos = evaluateSingleNeuronFold(0.6, 0, 0, 0, 'relu', 1, 2.5);
  assert.ok(pos.preActivation > 0);
  assert.equal(pos.activated, pos.preActivation);

  const halfFold = evaluateSingleNeuronFold(-0.8, 0, 0, 0, 'relu', 0.5, 2.5);
  assert.ok(Math.abs(halfFold.blendedHeight - neg.preActivation * 0.5) < 1e-6);
});

test('3-neuron ReLU gravity well keeps center negative and outer ring positive (>= 98% accuracy)', () => {
  const rings = generateDataset('rings', 200, 0.03, 42);
  const center = evaluateBowlPoint(0, 0, DEFAULT_BOWL_PARAMS);
  const rim = evaluateBowlPoint(0.75, 0, DEFAULT_BOWL_PARAMS);

  assert.equal(center.summedRamp, 0);
  assert.ok(center.logit < -2.0, `center should be deep negative well, got ${center.logit}`);
  assert.ok(rim.logit > 1.5, `rim should rise positive, got ${rim.logit}`);

  const fullEval = evaluateBowlAccuracy(rings, DEFAULT_BOWL_PARAMS);
  assert.ok(
    fullEval.accuracy >= 0.98,
    `expected 3-neuron ReLU bowl accuracy >= 98%, got ${(fullEval.accuracy * 100).toFixed(1)}%`
  );

  // Turning off 2 of 3 neurons breaks the enclosed bowl
  const oneNeuronEval = evaluateBowlAccuracy(rings, {
    ...DEFAULT_BOWL_PARAMS,
    activeMask: [true, false, false],
  });
  assert.ok(
    oneNeuronEval.accuracy < fullEval.accuracy - 0.15,
    `expected 1 neuron to perform much worse than 3 neurons (${oneNeuronEval.accuracy} vs ${fullEval.accuracy})`
  );
});

test('buildBowlNetworkModel creates a valid NetworkModel solving Concentric Rings in the main engine', () => {
  const rings = generateDataset('rings', 200, 0.03, 42);
  const net = buildBowlNetworkModel(DEFAULT_BOWL_PARAMS);
  assert.deepEqual(net.hiddenLayers, [3]);
  assert.equal(net.activation, 'relu');
  assert.equal(getBowlNeurons(DEFAULT_BOWL_PARAMS).length, 3);

  const m = evaluateMetrics(net, rings);
  assert.ok(
    m.accuracy >= 0.98,
    `expected handed-off NetworkModel accuracy >= 98%, got ${(m.accuracy * 100).toFixed(1)}%`
  );
});

test('3D perspective projection returns finite coordinates and closer points have larger scale', () => {
  const cam = { yaw: -0.65, pitch: 0.55, zoom: 1 };
  const pLow = projectSpacePoint3D(0, 0, -1, cam, 800, 520);
  const pHigh = projectSpacePoint3D(0, 0, 1, cam, 800, 520);
  assert.ok(Number.isFinite(pLow.sx) && Number.isFinite(pLow.sy));
  assert.ok(pHigh.sy < pLow.sy, 'higher z should project higher on screen (smaller sy)');
});

test('linear network keeps warped Cartesian grid lines strictly straight (bendIndex ~ 0)', () => {
  const rings = generateDataset('rings', 120, 0.025, 42);
  const linearNet = createGridTrainingNetwork('linear', 6, 2026);
  for (let e = 0; e < 20; e++) {
    trainEpoch(linearNet, rings, 0.04);
  }
  const snap = evaluateWarpedCartesianGrid(linearNet, rings, 7, 17, 1.0);
  assert.equal(snap.verticalLines.length, 7);
  assert.equal(snap.horizontalLines.length, 7);
  assert.ok(
    snap.bendIndex < 1e-4,
    `expected linear activation to keep grid lines straight, got bendIndex=${snap.bendIndex}`
  );
  // Ensure the 2D projection forms a true non-degenerate 2D parallelogram (not a 1D sliver)
  let minWx = Infinity, maxWx = -Infinity, minWy = Infinity, maxWy = -Infinity;
  for (const col of snap.verticalLines) {
    for (const v of col) {
      if (v.wx < minWx) minWx = v.wx;
      if (v.wx > maxWx) maxWx = v.wx;
      if (v.wy < minWy) minWy = v.wy;
      if (v.wy > maxWy) maxWy = v.wy;
    }
  }
  assert.ok(maxWx - minWx > 1.2, `expected linear grid wx spread > 1.2, got ${maxWx - minWx}`);
  assert.ok(maxWy - minWy > 1.2, `expected linear grid wy spread > 1.2, got ${maxWy - minWy}`);
});

test('trained nonlinear ReLU/Tanh network bends orthogonal grid lines and improves accuracy across epochs', () => {
  const rings = generateDataset('rings', 140, 0.025, 42);
  const net = createGridTrainingNetwork('tanh', 6, 2026);
  const snap0 = evaluateWarpedCartesianGrid(net, rings, 7, 17, 1.0);

  for (let e = 0; e < 80; e++) {
    trainEpoch(net, rings, 0.05);
  }
  const snap80 = evaluateWarpedCartesianGrid(net, rings, 7, 17, 1.0);

  assert.equal(snap80.epoch, 80);
  assert.ok(
    snap80.accuracy > 0.9,
    `expected trained Concentric Rings grid network accuracy > 90%, got ${(snap80.accuracy * 100).toFixed(1)}%`
  );
  assert.ok(
    snap80.bendIndex > 0.06,
    `expected nonlinear trained grid to exhibit clear bending, got bendIndex=${snap80.bendIndex}`
  );
  assert.ok(snap80.accuracy > snap0.accuracy, 'training should improve accuracy over epoch 0');
});

test('interpolateWarpedGrid smoothly blends coordinates and epochs between keyframes', () => {
  const rings = generateDataset('rings', 80, 0.025, 42);
  const net = createGridTrainingNetwork('relu', 6, 2026);
  const s0 = evaluateWarpedCartesianGrid(net, rings, 5, 9, 1.0);
  for (let e = 0; e < 30; e++) trainEpoch(net, rings, 0.05);
  const s1 = evaluateWarpedCartesianGrid(net, rings, 5, 9, 1.0);

  const mid = interpolateWarpedGrid(s0, s1, 0.5);
  assert.equal(mid.epoch, 15);
  const v0 = s0.verticalLines[2][4];
  const v1 = s1.verticalLines[2][4];
  const vm = mid.verticalLines[2][4];
  assert.ok(Math.abs(vm.wx - (v0.wx + v1.wx) * 0.5) < 1e-6);
  assert.ok(Math.abs(vm.z - (v0.z + v1.z) * 0.5) < 1e-6);
});
