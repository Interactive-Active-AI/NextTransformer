import assert from 'node:assert/strict';
import { test } from 'node:test';
import { readdirSync, readFileSync } from 'node:fs';
import { claimableCells, companionControls, openCells, publishedCells, publishedRecords } from '../app/lib/scaling-progress.ts';
import { t3, t4, budget } from '../app/lib/scaling.ts';

test('only the sixteen public T3 designs enter the study manifest', () => {
  assert.deepEqual(t3.depths, [16, 20, 28, 32]);
  assert.equal(t3.sequenceLength, 2048);
  assert.equal(t3.seed, 42);
  assert.equal(t3.valueEmbeddings, false);
  assert.equal(t3.trainingFlops, 1e20);
  assert.equal(t3.families.length, 4);
  assert.equal(t3.cells.length, 16);
  assert.equal(new Set(t3.cells.map(c => c.id)).size, 16);
  for (const f of t3.families) {
    assert.deepEqual(t3.cells.filter(c => c.family === f.id).map(c => c.layers), t3.depths);
  }
  for (const c of t3.cells) {
    assert.equal(c.width, c.layers * 64);
    assert.equal(c.heads * c.headDim, c.width);
    assert.equal(c.id, c.family + '-T3-L' + c.layers);
    // Only Vanilla Dense keeps a dense FFN in every layer; the other three route.
    assert.equal(c.expertWidth, c.family === 'dense' ? undefined : c.width / 4);
    if (c.family === 'kda-dsa') {
      assert.equal(c.kdaLayers, 3 * c.dsaLayers);
      assert.equal(c.kdaLayers + c.dsaLayers, c.layers);
      assert.equal(c.estimatedUpdates, null);
      assert.equal(c.estimatedTokens, null);
      continue;
    }
    if (c.family === 'looped') assert.equal(c.preLayers + 2*c.coreLayers + c.postLayers, c.layers);
    const d = c.width, L = c.layers;
    const active = c.family === 'dense' ? 12*d*d*L : 12*d*d + (L-1)*(8.5*d*d + 256*d);
    const rate = 6*active + 12*t3.sequenceLength*d*L + 6*d*t3.vocabSize;
    assert.equal(c.estimatedUpdates, Math.round(t3.trainingFlops / rate / t3.globalBatchTokens));
    assert.equal(c.estimatedTokens, c.estimatedUpdates * t3.globalBatchTokens);
  }
});

test('planning scenarios convert per-run costs to hours and eight-GPU days', () => {
  for (const gpu of t3.hardware) for (let scenario = 0; scenario < 3; scenario++) {
    const total = t3.families.reduce((sum, f) => {
      const {hours, days} = budget(f, gpu, scenario);
      assert.ok(Math.abs(days * 192 - hours) <= Number.EPSILON * hours);
      return sum + days * t3.depths.length;
    }, 0);
    if (scenario === 1) assert.equal(total.toFixed(1), gpu === 'H200' ? '15.9' : '36.9');
    assert.ok(total > 0);
  }
  const historical = JSON.parse(readFileSync(new URL('../../results/scaling/runs/dense_200b.json', import.meta.url)));
  assert.equal(historical.model.sequenceLength, 4096);
});

// Reuse the published 4K record's real endpoint and task schema for this fixture.
test('only matching T3 designs with complete endpoints count as published', () => {
  const anchor = JSON.parse(readFileSync(new URL('../../results/scaling/runs/dense_200b.json', import.meta.url)));
  const cell = t3.cells.find(c => c.id === 'dense-T3-L20');
  const run = { ...anchor, id: cell.id, family: cell.family, protocol: t3.protocol,
    model: { sequenceLength: t3.sequenceLength, width: cell.width, heads: cell.heads } };
  const partialTasks = { ...run.finalCore.tasks };
  delete partialTasks.boolq;
  assert.deepEqual([...publishedCells([anchor, run, run])], [cell.id]);
  for (const change of [
    { id: 'dense-T4-L20' }, { family: 'moe' }, { protocol: anchor.protocol },
    { model: anchor.model }, { model: { ...run.model, width: 1 } },
    { finalBpb: {} }, { finalCore: { ...run.finalCore, tasks: partialTasks } },
    { core: [] }, { training: { steps: run.training.steps + 1 } },
  ]) {
    assert.equal(publishedCells([{ ...run, ...change }]).size, 0);
  }
});

test('a published cell keeps the record the inspector reads its endpoint from', () => {
  const ids = ['dense-T3-L20', 'dense-T3-L28'];
  const records = publishedRecords(ids.map(id =>
    JSON.parse(readFileSync(new URL(`../../results/scaling/runs/${id}.json`, import.meta.url)))));
  assert.deepEqual([...records.keys()], ids);
  for (const run of records.values()) {
    assert.ok(Number.isFinite(run.finalBpb.val) && Number.isFinite(run.finalCore.value));
  }
});

test('a published cell stops being offered for contribution', () => {
  const published = new Set(['dense-T3-L20', 'dense-T3-L28']);
  const open = openCells(published);
  assert.equal(open.length, t3.cells.length - published.size);
  assert.ok(!open.some(c => published.has(c.id)));
  // Every family still has work left, so none of the four disappears from the picker.
  assert.deepEqual([...new Set(open.map(c => c.family))], t3.families.map(f => f.id));
  assert.deepEqual(openCells(new Set(t3.cells.map(c => c.id))), []);
});

test('Looped R4 primary runs populate the four T3 Looped slots and controls stay separate', () => {
  const runsDir = new URL('../../results/scaling/runs/', import.meta.url);
  const runFiles = readdirSync(runsDir).filter(name => name.endsWith('.json'));
  const allRuns = runFiles.map(name => JSON.parse(readFileSync(new URL(name, runsDir))));
  const published = publishedRecords(allRuns);
  for (const depth of t3.depths) {
    const slot = `looped-T3-L${depth}`;
    assert.ok(published.has(slot), `missing published slot ${slot}`);
    assert.equal(published.get(slot).id, `looped-r4-t3-l${depth}`);
  }
  const expectedOpenIds = t3.cells
    .filter(cell => cell.family === 'moe' && !runFiles.includes(`${cell.id}.json`))
    .map(cell => cell.id);
  const expectedPublishedIds = t3.cells.map(cell => cell.id).filter(id => !expectedOpenIds.includes(id));
  assert.deepEqual([...published.keys()].sort(), expectedPublishedIds.sort());
  const controls = companionControls(allRuns);
  assert.deepEqual(controls.get('looped-T3-L20')?.map(r => r.id), ['looped-r4-t3-l20-shell']);
  assert.deepEqual(controls.get('looped-T3-L32')?.map(r => r.id), ['looped-r4-t3-l32-embed']);
  assert.equal(controls.has('looped-T3-L16'), false);
  assert.equal(controls.has('looped-T3-L28'), false);
  assert.deepEqual(openCells(published).map(cell => cell.id), expectedOpenIds);
});

test('the twelve public T4 designs match the 2.30e20 FLOPs budget and R4 Looped shell', () => {
  assert.equal(t4.tier, 'T4');
  assert.deepEqual(t4.depths, [20, 28, 36]);
  assert.equal(t4.sequenceLength, 2048);
  assert.equal(t4.seed, 42);
  assert.equal(t4.valueEmbeddings, false);
  assert.equal(t4.trainingFlops, 2.3e20);
  assert.equal(t4.families.length, 4);
  assert.equal(t4.cells.length, 12);
  assert.equal(new Set(t4.cells.map(c => c.id)).size, 12);
  for (const c of t4.cells) {
    assert.equal(c.width, c.layers * 64);
    assert.equal(c.heads * c.headDim, c.width);
    assert.equal(c.id, c.family + '-T4-L' + c.layers);
    assert.ok(Number.isInteger(c.estimatedUpdates) && c.estimatedUpdates > 0);
    assert.equal(c.estimatedTokens, c.estimatedUpdates * t4.globalBatchTokens);
    if (c.family === 'looped') {
      assert.equal(c.loops, 4);
      assert.equal(c.preLayers, 4);
      assert.equal(c.postLayers, 4);
      assert.equal(c.preLayers + 4 * c.coreLayers + c.postLayers, c.layers);
      assert.equal(c.uniqueLayers, c.preLayers + c.coreLayers + c.postLayers);
    }
    if (c.family === 'kda-dsa') {
      assert.equal(c.kdaLayers, 3 * c.dsaLayers);
      assert.equal(c.kdaLayers + c.dsaLayers, c.layers);
    }
  }
  const claimable = claimableCells(new Set(), t4);
  assert.equal(claimable.length, 12);
  assert.deepEqual(claimable.filter(c => c.family === 'moe').map(c => c.id), [
    'moe-T4-L20', 'moe-T4-L28', 'moe-T4-L36',
  ]);
  // Verify T4 primary Looped R4 mapping (l20-shell -> looped-T4-L20, l20 -> companion control)
  const sample = JSON.parse(readFileSync(new URL('../../results/scaling/runs/looped-r4-t3-l20-shell.json', import.meta.url)));
  const t4Shell = { ...sample, id: 'looped-r4-t4-l20-shell', training: { ...sample.training, steps: 83600 }, core: [{ step: 83600, value: sample.finalCore.value }] };
  const t4Thin = { ...sample, id: 'looped-r4-t4-l20', training: { ...sample.training, steps: 83600 }, core: [{ step: 83600, value: sample.finalCore.value }] };
  const pubT4 = publishedRecords([t4Shell, t4Thin], t4);
  assert.deepEqual([...pubT4.keys()], ['looped-T4-L20']);
  assert.equal(pubT4.get('looped-T4-L20').id, 'looped-r4-t4-l20-shell');
  const ctrlT4 = companionControls([t4Shell, t4Thin], t4);
  assert.deepEqual(ctrlT4.get('looped-T4-L20')?.map(r => r.id), ['looped-r4-t4-l20']);
});

test('Looped R4 primary T4 runs populate all three T4 Looped slots and l32 stays separate', () => {
  const runsDir = new URL('../../results/scaling/runs/', import.meta.url);
  const runFiles = readdirSync(runsDir).filter(name => name.endsWith('.json'));
  const allRuns = runFiles.map(name => JSON.parse(readFileSync(new URL(name, runsDir))));
  const published = publishedRecords(allRuns, t4);
  const expectedLooped = [
    ['looped-T4-L20', 'looped-r4-t4-l20-shell'],
    ['looped-T4-L28', 'looped-r4-t4-l28'],
    ['looped-T4-L36', 'looped-r4-t4-l36'],
  ];
  for (const [slot, runId] of expectedLooped) {
    assert.ok(published.has(slot), `missing published T4 slot ${slot}`);
    assert.equal(published.get(slot).id, runId);
  }
  assert.ok(runFiles.includes('looped-r4-t4-l32.json'), 'interior l32 record should be present');
  assert.equal(published.has('looped-T4-L32'), false);
  const open = openCells(published, t4);
  assert.ok(!open.some(cell => cell.family === 'looped'));
});

test('Hybrid KDA–DSA T4 runs populate all three T4 Hybrid slots', () => {
  const runsDir = new URL('../../results/scaling/runs/', import.meta.url);
  const runFiles = readdirSync(runsDir).filter(name => name.endsWith('.json'));
  const allRuns = runFiles.map(name => JSON.parse(readFileSync(new URL(name, runsDir))));
  const published = publishedRecords(allRuns, t4);
  for (const depth of t4.depths) {
    const slot = `kda-dsa-T4-L${depth}`;
    assert.ok(published.has(slot), `missing published T4 slot ${slot}`);
    assert.equal(published.get(slot).id, slot);
  }
  const open = openCells(published, t4);
  assert.ok(!open.some(cell => cell.family === 'kda-dsa'));
});
