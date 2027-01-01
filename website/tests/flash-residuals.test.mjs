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

test('the library distinguishes designs, research directions and shared operators', async () => {
  const {catalog} = await import('../app/lib/flash-residuals-catalog.ts');
  const shelves = catalog.map(shelf => shelf.groups.flatMap(group => group.items));
  assert.deepEqual(shelves.map(items => items.length), [14, 6, 7]);
  assert.equal(new Set(shelves.flat().map(item => item.name)).size, 27);
  const grad = shelves[2].find(item => item.name === 'GradSum');
  assert.equal(grad.module, 'flash_residuals.ops.base');
  assert.match(grad.description, /accumulates gradients/);
  assert.ok(shelves[1].every(item => item.file === 'modules/research.py'));
});

test('each library import is public and links to the matching implementation', async () => {
  const {catalog} = await import('../app/lib/flash-residuals-catalog.ts');
  const {readFileSync} = await import('node:fs');
  const source = file => readFileSync(new URL('../../flash_residuals/' + file, import.meta.url), 'utf8');
  for (const shelf of catalog) {
    for (const item of shelf.groups.flatMap(group => group.items)) {
      const namespace = item.module.split('.').slice(1);
      const exports = source([...namespace, '__init__.py'].join('/'));
      for (const entry of item.api.split(', ')) {
        assert.match(exports, new RegExp('["\x27]' + entry + '["\x27]'));
        assert.match(source(item.file), new RegExp('(?:class|def) ' + entry + '\\b'));
      }
    }
  }
});
