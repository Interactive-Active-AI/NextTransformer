import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {test} from 'node:test';
import {buildMoeTracks, hasLegacyCurves, moeAddress} from '../app/lib/moe.ts';
import {leaderboardEntries, rankingCheckpoint} from '../app/lib/leaderboard.ts';

const small='d768-240tpp', large='d1024-240tpp';
const path=(area,track,key)=>'moe/'+area+'/'+track+'/'+key+'.json';
const read=file=>JSON.parse(readFileSync(new URL('../../'+file,import.meta.url),'utf8'));
test('the Results note follows the selected run and its budget, independently of the baseline', () => {
  const record = (track, key) => read(path('results', track, key));
  for (const track of [small, large]) {
    for (const key of ['baseline', 'hc', 'mhc', 'simplehc', 'ihc']) {
      assert.equal(hasLegacyCurves(record(track, key)), true);
    }
    assert.equal(hasLegacyCurves({track, method: 'new_method'}), false);
  }
  for (const key of ['looped_moe', 'loopmoe_full']) assert.equal(hasLegacyCurves(record(small, key)), true);
  assert.equal(hasLegacyCurves(record(large, 'more')), true);
  for (const key of ['more', 'mor', 'gated_deltanet', 'gdn2', 'kda_plus', 'mamba3_siso']) {
    assert.equal(hasLegacyCurves(record(small, key)), false);
  }
  assert.equal(hasLegacyCurves({...record(small, 'ihc'), curve_protocol: 'uniform128-mid6-v2'}), false);
});

function sample() {
  const files={configs:{}, costs:{}, audits:{}, results:{}, plugins:{}};
  for(const [track,key] of [[small,'baseline'],[small,'hc'],[large,'baseline']]){
    const configPath=path('configs',track,key);
    const config=read(configPath);
    files.configs[configPath]=config;
    const costPath=config.calibration.cost_record;
    files.costs[costPath]=read(costPath);
  }
  for(const [bucket,area] of [['audits','evidence/audits'],['results','results']]){
    const file=path(area,small,'baseline');
    files[bucket][file]=read(file);
  }
  return files;
}
test('MoE budgets admit models separately from ranked runs and retain the original launch identity',()=>{
  const [s,l]=buildMoeTracks(sample());
  assert.equal(s.id,small); assert.equal(l.id,large);
  assert.equal(s.tokens,14073462784); assert.equal(l.tokens,34064564224);
  assert.equal(s.models.length,2); assert.equal(l.models.length,1);
  assert.equal(s.runs.length,1); assert.equal(l.runs.length,0);
  assert.notEqual(s.baseline.id,l.baseline.id);
  const rules={finalStep:s.updates,separateFinalEvaluation:true};
  for(const [metric,expected,periodic] of [['core','23.51','28.09'],['val','0.7708','0.7498']]){
    const format=v=>metric==='core'?(v*100).toFixed(2):v.toFixed(4);
    const step=rankingCheckpoint(s.baseline.run,metric,s.updates,s.runs,s.updates);
    assert.equal(step,s.updates);
    assert.equal(format(leaderboardEntries(s.runs,metric,'final',step,undefined,rules)[0].value),expected);
    assert.equal(format(leaderboardEntries(s.runs,metric,'replay',step,undefined,rules)[0].value),periodic);
  }
  assert.equal(moeAddress('leaderboard'),'#leaderboard');
  assert.equal(moeAddress('results',large,'baseline'),'#results?track=d1024-240tpp&method=baseline');
});
test('MoE leaderboard compute uses audited full-run totals and never falls back to a configuration target', () => {
  const files = sample();
  const recordPath = path('results', small, 'baseline');
  const record = files.results[recordPath];
  const compute = () => buildMoeTracks(files)[0].baseline.run.trainingCompute;
  const full = compute();
  assert.equal(full.averageGflopsPerInputToken.toFixed(6), '0.936885');
  assert.equal(full.trainingFlopsEstimate, record.training_flops);
  assert.equal(full.source, recordPath);
  assert.equal(full.final, true);
  delete record.training_flops;
  assert.equal(compute(), undefined);
});
test('a new published arm automatically joins its budget once its matching audit is present',()=>{
  const f=sample(), hc=f.configs[path('configs',small,'hc')];
  const record=structuredClone(f.results[path('results',small,'baseline')]);
  const audit=structuredClone(f.audits[path('evidence/audits',small,'baseline')]);
  Object.assign(record,{method:'hc',name:'Hyper-Connections',model_hash:hc.model_hash,audit:path('evidence/audits',small,'hc')});
  Object.assign(audit,{method:'hc',model_hash:hc.model_hash});
  record.final.moe_core+=0.01;
  f.results[path('results',small,'hc')]=record;
  assert.equal(buildMoeTracks(f)[0].runs.length,1);
  f.audits[record.audit]={...audit,track:large};
  assert.equal(buildMoeTracks(f)[0].runs.length,1);
  f.audits[record.audit]={...audit,passed:false};
  assert.equal(buildMoeTracks(f)[0].runs.length,1);
  f.audits[record.audit]=audit;
  const [s,l]=buildMoeTracks(f);
  const entries=leaderboardEntries(s.runs,'core','final',undefined,undefined,{finalStep:s.updates,separateFinalEvaluation:true});
  assert.equal(entries[0].run.methodId,'moe/'+small+'/hc');
  assert.equal(entries[0].run.name, 'HC');
  assert.equal(s.models.find(model => model.key === 'hc').name, 'HC');
  assert.equal(record.name, 'Hyper-Connections');
  assert.equal(entries[1].run.id,s.baseline.id);
  assert.equal(l.runs.length,0);
  delete record.final.val_macro_bpb;
  assert.equal(buildMoeTracks(f)[0].runs.length,1);
});

test('the four hybrid methods rank once each with their shared-width calibration and original IDs', () => {
  const files = sample();
  const hybrids = [
    ['kda_plus', 'KDA+', 576, '25.38', '0.7638'],
    ['gdn2', 'GDN-2', 576, '25.30', '0.7644'],
    ['gated_deltanet', 'GDN', 1024, '24.72', '0.7671'],
    ['mamba3_siso', 'Mamba-3', 512, '24.52', '0.7657'],
  ];
  for (const [key] of hybrids) {
    const file = path('configs', small, key);
    const config = files.configs[file] = read(file);
    const cost = config.calibration.cost_record;
    files.costs[cost] = read(cost);
    const result = path('results', small, key);
    const record = files.results[result] = read(result);
    files.audits[record.audit] = read(record.audit);
  }
  const [track] = buildMoeTracks(files);
  const rules = {finalStep: track.updates, separateFinalEvaluation: true};
  const entries = leaderboardEntries(track.runs, 'core', 'final', undefined, undefined, rules);
  for (const [key, name, shared, core, val] of hybrids) {
    const id = 'moe/' + small + '/' + key;
    const model = track.models.find(m => m.id === id);
    assert.equal(model.config.model.expert_width, 384);
    assert.equal(model.config.model.shared_expert_width, shared);
    const rows = entries.filter(e => e.run.methodId === id);
    assert.equal(rows.length, 1);
    assert.equal(rows[0].run.name, name);
    assert.equal((rows[0].core * 100).toFixed(2), core);
    assert.equal(rows[0].val.toFixed(4), val);
  }
});

test('MoRE ranks on both 240 TPP tracks with its audited configurations', () => {
  const files = sample();
  for (const [trackName, expectedGroups, core, val] of [
    [small, 64, '25.12', '0.7611'],
    [large, 16, '35.99', '0.6902'],
  ]) {
    const cfgFile = path('configs', trackName, 'more');
    const cfg = files.configs[cfgFile] = read(cfgFile);
    const cost = cfg.calibration.cost_record;
    files.costs[cost] = read(cost);
    const resFile = path('results', trackName, 'more');
    const rec = files.results[resFile] = read(resFile);
    files.audits[rec.audit] = read(rec.audit);
    assert.equal(cfg.model.options.groups, expectedGroups);
    assert.equal((rec.final.moe_core * 100).toFixed(2), core);
    assert.equal(rec.final.val_macro_bpb.toFixed(4), val);
  }
  const tracks = buildMoeTracks(files);
  for (const [trackName, core, val] of [[small, '25.12', '0.7611'], [large, '35.99', '0.6902']]) {
    const track = tracks.find(t => t.id === trackName);
    const entries = leaderboardEntries(track.runs, 'core', 'final', undefined, undefined, {
      finalStep: track.updates, separateFinalEvaluation: true,
    });
    const row = entries.find(e => e.run.methodId === 'moe/' + trackName + '/more');
    assert.ok(row);
    assert.equal(row.run.name, 'MoRE');
    assert.equal((row.core * 100).toFixed(2), core);
    assert.equal(row.val.toFixed(4), val);
  }
});
