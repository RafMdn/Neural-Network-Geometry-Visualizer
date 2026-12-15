import test from 'node:test';
import assert from 'node:assert/strict';
import {
  appendBoundaryKeyframe,
  easeInOutCubic,
  easeOutCubic,
  extractIsoContourSegments,
  extractLayer1Params,
  interpolateFieldGrids,
  interpolateLayer1Params,
  sampleBoundaryHistory,
  selectGhostTrailKeyframes,
  type BoundaryKeyframe,
} from './boundaryAnimation';
import { createNetwork } from './network';

test('easing functions hit endpoints cleanly and remain monotonic', () => {
  assert.equal(easeOutCubic(0), 0);
  assert.equal(easeOutCubic(1), 1);
  assert.equal(easeInOutCubic(0), 0);
  assert.equal(easeInOutCubic(1), 1);
  assert.equal(easeInOutCubic(0.5), 0.5);

  let prevOut = -1;
  let prevInOut = -1;
  for (let i = 0; i <= 20; i++) {
    const t = i / 20;
    const o = easeOutCubic(t);
    const io = easeInOutCubic(t);
    assert.ok(o >= prevOut, `easeOutCubic should be monotonic at t=${t}`);
    assert.ok(io >= prevInOut, `easeInOutCubic should be monotonic at t=${t}`);
    prevOut = o;
    prevInOut = io;
  }
});

test('interpolateFieldGrids blends grids accurately and reuses destination buffer', () => {
  const from = new Float32Array([0, 0.2, 0.8, 1]);
  const to = new Float32Array([1, 0.6, 0.2, 0]);
  const out = new Float32Array(4);

  const mid = interpolateFieldGrids(from, to, 0.5, out);
  assert.equal(mid, out);
  assert.ok(Math.abs(mid[0] - 0.5) < 1e-6);
  assert.ok(Math.abs(mid[1] - 0.4) < 1e-6);
  assert.ok(Math.abs(mid[2] - 0.5) < 1e-6);
  assert.ok(Math.abs(mid[3] - 0.5) < 1e-6);

  const start = interpolateFieldGrids(from, to, 0, out);
  assert.deepEqual(Array.from(start), Array.from(from));

  const end = interpolateFieldGrids(from, to, 1, out);
  assert.deepEqual(Array.from(end), Array.from(to));
});

test('extractLayer1Params and interpolateLayer1Params match network layer 1 weights and biases', () => {
  const netA = createNetwork([3], 'tanh', 101);
  const netB = createNetwork([3], 'tanh', 202);
  const paramsA = extractLayer1Params(netA);
  const paramsB = extractLayer1Params(netB);

  assert.ok(paramsA && paramsB);
  assert.equal(paramsA.length, 9);
  assert.equal(paramsA[0], netA.layers[0].weights[0]);
  assert.equal(paramsA[1], netA.layers[0].weights[1]);
  assert.equal(paramsA[2], netA.layers[0].biases[0]);

  const blended = interpolateLayer1Params(paramsA, paramsB, 0.25);
  assert.ok(blended);
  for (let i = 0; i < paramsA.length; i++) {
    const expected = paramsA[i] * 0.75 + paramsB[i] * 0.25;
    assert.ok(Math.abs(blended[i] - expected) < 1e-9);
  }
});

test('extractIsoContourSegments finds exact sub-pixel vertical boundary on linear ramp', () => {
  // 3x3 grid where column 0 = 0.0, column 1 = 0.4, column 2 = 0.8
  // Level 0.5 lies strictly between col 1 (0.4) and col 2 (0.8) at x = 1 + (0.5 - 0.4)/0.4 = 1.25
  const grid = new Float32Array([
    0.0, 0.4, 0.8,
    0.0, 0.4, 0.8,
    0.0, 0.4, 0.8,
  ]);

  const segs = extractIsoContourSegments(grid, 3, 0.5);
  assert.equal(segs.length, 2); // 2 cell rows between col 1 and col 2
  for (const s of segs) {
    assert.ok(Math.abs(s.x1 - 1.25) < 1e-6);
    assert.ok(Math.abs(s.x2 - 1.25) < 1e-6);
  }

  // Uniform grid above or below threshold produces zero segments
  const flat = new Float32Array(9).fill(0.9);
  assert.equal(extractIsoContourSegments(flat, 3, 0.5).length, 0);
});

test('appendBoundaryKeyframe preserves epoch 0 and latest epoch under capacity cap', () => {
  let history: BoundaryKeyframe[] = [];
  for (let epoch = 0; epoch <= 40; epoch += 2) {
    history = appendBoundaryKeyframe(
      history,
      {
        epoch,
        loss: Math.max(0.05, 1 - epoch * 0.02),
        accuracy: Math.min(1, 0.5 + epoch * 0.01),
        grid: new Float32Array([epoch / 40, 1 - epoch / 40]),
        layer1Params: new Float64Array([epoch, 0, 0]),
      },
      12
    );
  }

  assert.equal(history.length, 12);
  assert.equal(history[0].epoch, 0);
  assert.equal(history[history.length - 1].epoch, 40);

  // Epochs stay strictly increasing
  for (let i = 1; i < history.length; i++) {
    assert.ok(history[i].epoch > history[i - 1].epoch);
  }
});

test('sampleBoundaryHistory smoothly interpolates epoch, metrics, and grid values', () => {
  const kf0: BoundaryKeyframe = {
    epoch: 0,
    loss: 0.7,
    accuracy: 0.5,
    grid: new Float32Array([0.1, 0.9]),
    layer1Params: new Float64Array([1, 0, 0]),
  };
  const kf1: BoundaryKeyframe = {
    epoch: 20,
    loss: 0.3,
    accuracy: 0.9,
    grid: new Float32Array([0.9, 0.1]),
    layer1Params: new Float64Array([3, 2, -1]),
  };

  const mid = sampleBoundaryHistory([kf0, kf1], 0.5);
  assert.ok(mid);
  assert.equal(mid.epoch, 10);
  assert.ok(Math.abs(mid.loss - 0.5) < 1e-6);
  assert.ok(Math.abs(mid.accuracy - 0.7) < 1e-6);
  assert.ok(Math.abs(mid.grid[0] - 0.5) < 1e-6);
  assert.ok(Math.abs(mid.grid[1] - 0.5) < 1e-6);
  assert.ok(mid.layer1Params);
  assert.ok(Math.abs(mid.layer1Params[0] - 2) < 1e-6);
  assert.ok(Math.abs(mid.layer1Params[2] - -0.5) < 1e-6);
});

test('selectGhostTrailKeyframes returns earlier keyframes with monotonically increasing opacity', () => {
  const history: BoundaryKeyframe[] = Array.from({ length: 10 }, (_, idx) => ({
    epoch: idx * 5,
    loss: 0.7 - idx * 0.05,
    accuracy: 0.5 + idx * 0.04,
    grid: new Float32Array([idx / 10]),
    layer1Params: null,
  }));

  const trails = selectGhostTrailKeyframes(history, 9, 4);
  assert.equal(trails.length, 4);
  for (let i = 0; i < trails.length; i++) {
    assert.ok(trails[i].keyframe.epoch < history[9].epoch);
    if (i > 0) {
      assert.ok(trails[i].keyframe.epoch > trails[i - 1].keyframe.epoch);
      assert.ok(trails[i].opacity > trails[i - 1].opacity);
    }
  }
});
