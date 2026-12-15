import test from 'node:test';
import assert from 'node:assert/strict';
import { computeEdgeStyle, computeMaxAbsWeight } from './weightStyle';

test('computeMaxAbsWeight finds largest absolute weight across layers', () => {
  const maxW = computeMaxAbsWeight([
    { weights: new Float64Array([0.4, -1.8, 0.9]) },
    { weights: new Float64Array([2.6, -0.3]) },
  ]);
  assert.ok(Math.abs(maxW - 2.6) < 1e-9);
});

test('colorByWeight=false returns uniform neutral styling regardless of polarity or magnitude', () => {
  const posStrong = computeEdgeStyle(3.0, 3.0, false, 'normal');
  const negWeak = computeEdgeStyle(-0.05, 3.0, false, 'normal');

  assert.equal(posStrong.polarity, 'neutral');
  assert.equal(negWeak.polarity, 'neutral');
  assert.equal(posStrong.stroke, negWeak.stroke);
  assert.equal(posStrong.strokeWidth, negWeak.strokeWidth);
});

test('colorByWeight=true differentiates positive vs negative polarity and scales width/opacity by magnitude', () => {
  const posStrong = computeEdgeStyle(2.5, 2.5, true, 'normal');
  const negStrong = computeEdgeStyle(-2.5, 2.5, true, 'normal');
  const posWeak = computeEdgeStyle(0.1, 2.5, true, 'normal');

  assert.equal(posStrong.polarity, 'positive');
  assert.equal(negStrong.polarity, 'negative');
  assert.notEqual(posStrong.stroke, negStrong.stroke);

  // Stronger weight is thicker and more opaque than weak weight
  assert.ok(posStrong.strokeWidth > posWeak.strokeWidth);
  assert.ok(posStrong.opacity > posWeak.opacity);
  // Equal magnitude positive and negative weights share identical thickness
  assert.ok(Math.abs(posStrong.strokeWidth - negStrong.strokeWidth) < 1e-9);
});

test('focused and dimmed edge states adjust opacity cleanly', () => {
  const focused = computeEdgeStyle(1.2, 2.0, true, 'focused');
  const dimmed = computeEdgeStyle(1.2, 2.0, true, 'dimmed');
  assert.ok(focused.opacity > dimmed.opacity * 5);
  assert.ok(focused.strokeWidth > dimmed.strokeWidth);
});
