import assert from 'node:assert/strict';
import {test} from 'node:test';
import {batches, comparisons, difference} from '../app/lib/flash-residuals.ts';

test('the film example compares paired mHC training steps on one GPU', () => {
  const row = comparisons('single', 8).find(r => r.name === 'mHC');
  assert.deepEqual(row.reference, {time: 677.87, memory: 62.84});
  assert.deepEqual(row.variants[0].value, {time: 250.22, memory: 49.72});
  assert.equal(difference(row, 'time').toFixed(2), '2.71');
  assert.equal(difference(row, 'memory').toFixed(2), '13.12');
});

test('an exhausted reference has no paired speedup or saving', () => {
  assert.deepEqual(batches, [1, 2, 4, 6, 8]);
  assert.throws(() => comparisons('single', 3), RangeError);
  const msar = comparisons('single', 8).find(r => r.name === 'Block MSAR');
  assert.equal(msar.reference, null);
  assert.deepEqual(msar.variants.map(v => v.value.memory), [54.93, 43.45]);
  assert.equal(difference(msar, 'time'), null);
  assert.equal(difference(msar, 'memory'), null);
  for (const batch of batches) {
    const rows = comparisons('single', batch);
    assert.equal(rows.length, 6);
    assert.ok(rows.every(r => r.batch === batch));
    for (const row of rows.filter(r => r.reference)) {
      assert.ok(difference(row, 'time') > 0);
      assert.ok(Number.isFinite(difference(row, 'memory')));
    }
  }
});

test('the trainer comparisons use each method’s own reference and microbatch', () => {
  const dense = comparisons('dense').find(r => r.name === 'mHC');
  assert.equal(dense.batch, 4);
  assert.deepEqual(dense.variants.map(v => [v.label, v.value.time]), [['Exact', 1600.51], ['Fast', 1120.16]]);
  assert.equal(difference(dense, 'time').toFixed(2), '2.26');
  const moe = comparisons('moe');
  assert.equal(moe.find(r => r.name === 'mHC').batch, 8);
  const more = moe.find(r => r.name === 'MoRE');
  assert.equal(more.batch, 4);
  assert.equal(difference(more, 'time').toFixed(3), '1.092');
});
