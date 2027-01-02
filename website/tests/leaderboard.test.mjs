import assert from 'node:assert/strict';
import {test} from 'node:test';
import {runs,methods,arena} from './results.mjs';
import {coreOnly,listed} from '../app/lib/arena.ts';
import {weightedDenseRun} from '../app/lib/core-scores.ts';
import {FINAL_STEP,rankingChoice,coreLengthGroups,leaderboardEntries,preferredRuns,rankingCheckpoint} from '../app/lib/leaderboard.ts';

const run=(id,core,val,extra={})=>({id,methodId:id,cohort:'external',name:id,step:FINAL_STEP,core,val,...extra});
const a=run('a',[{step:8000,value:.9},{step:FINAL_STEP,value:.3}],[{step:8000,value:.8},{step:FINAL_STEP,value:.7}],{finalBpb:.01});
const b=run('b',[{step:8000,value:.2},{step:FINAL_STEP,value:.4}],[{step:8000,value:.9},{step:FINAL_STEP,value:.75}],{finalBpb:.005});
const partial=run('partial',[{step:8000,value:.99}],[{step:8000,value:.1}],{step:8000,status:'partial'});

test('Dense ranks by independent Final BPB or final CORE, with no periodic BPB fallback',()=>{
 const core=leaderboardEntries([a,b,partial],'core','final',undefined);
 assert.deepEqual(core.map(e=>[e.run.id,e.rank]),[['b',1],['a',2],['partial',undefined]]);
 const val=leaderboardEntries([a,b,partial],'val','final',undefined);
 assert.deepEqual(val.map(e=>[e.run.id,e.rank]),[['b',1],['a',2],['partial',undefined]]);
 assert.equal(val[0].value,.005);
 assert.equal(leaderboardEntries([a,b],'val','replay',FINAL_STEP)[0].value,.7);
 for(const finalBpb of [undefined,null,NaN,Infinity]){
  const [missing]=leaderboardEntries([{...a,finalBpb}],'val','final',FINAL_STEP);
  assert.equal(missing.rank,undefined);
  assert.equal(missing.val,undefined);
 }
 assert.equal(val[2].latestVal.value,.1);
 assert.equal(partial.val.length,1);
});

test('replay ranks only exact shared steps and never future observations',()=>{
 assert.equal(rankingCheckpoint(a,'core',7999),undefined);
 assert.equal(rankingCheckpoint(a,'core',12000),8000);
 const early=leaderboardEntries([a,b,partial],'core','replay',8000);
 assert.equal(early[0].run.id,'partial');
 const gap=leaderboardEntries([a,b,partial],'core','replay',16000);
 assert.ok(gap.every(e=>e.rank===undefined));
 assert.ok(gap.every(e=>e.latestCore.step===8000));
 const before=leaderboardEntries([a,b,partial],'core','replay',undefined);
 assert.ok(before.every(e=>e.rank===undefined&&e.latestCore===undefined));
});

test('ties share ranks; invalid final scores and different budgets stay unranked',()=>{
 const tied=run('tie',[{step:FINAL_STEP,value:.4}],[]);
 const invalid=run('invalid',[{step:FINAL_STEP,value:NaN}],[]);
 const otherBudget=run('other-budget',[{step:FINAL_STEP,value:.8}],[],{proof:{total_steps:100000}});
 const entries=leaderboardEntries([a,b,tied,invalid,otherBudget],'core','final');
 assert.deepEqual(entries.filter(e=>e.rank).map(e=>e.rank),[1,1,3]);
 assert.equal(entries.find(e=>e.run.id==='invalid').rank,undefined);
 assert.equal(entries.find(e=>e.run.id==='other-budget').rank,undefined);
});

test('experiment preference unifies sources by latest record without selecting the best score',()=>{
 const older={...a,methodId:'same',cohort:'native-v3',lastRecordedAt:10};
 const newer={...b,methodId:'same',cohort:'external',lastRecordedAt:20};
 assert.deepEqual(preferredRuns([older,newer,partial]).map(r=>r.id),['b','partial']);
 assert.equal(preferredRuns([older,newer],true).length,2);
});

test('a core-only run ranks on CORE and is left out of the validation BPB ranking',()=>{
 const only=run=>run.id==='a';
 const core=leaderboardEntries([a,b],'core','final',undefined,only);
 assert.deepEqual(core.map(e=>[e.run.id,e.rank]),[['b',1],['a',2]]);
 const val=leaderboardEntries([a,b],'val','final',undefined,only);
 assert.deepEqual(val.map(e=>[e.run.id,e.rank]),[['b',1],['a',undefined]]);
 assert.equal(val[1].val,a.finalBpb);
 assert.ok(val[1].coreOnly&&!val[0].coreOnly);
});

test('CORE length groups compare measured inputs with training length and list each method once',()=>{
 const result=(name,trainingTokens,maxTokens,maxEvaluatedTokens)=>({
  ...a,name,coreContext:{trainingTokens,maxTokens,maxEvaluatedTokens,truncation:maxTokens===null?'none':'left'}
 });
 const equal=result('A',2048,2048,2048), shorter=result('B',2048,1024,1024);
 const longer=result('C',2048,4096,4096), full=result('D',2048,null,5835);
 const fits=result('E',8192,null,5835), paddedCap=result('F',8192,16384,5835);
 assert.deepEqual(coreLengthGroups([b,full,longer,equal,shorter,equal,fits,paddedCap,{...full,name:'Pending',core:[]}],r=>r.name),
  {within:['A','B','E','F'],beyond:['C','D']});
});

test('ranking links default to BPB and restrict equal CORE to Dense',()=>{
 for(const moe of [true,false]){
  for(const key of [null,'bpb','invalid']) assert.equal(rankingChoice(key,moe),'bpb');
  assert.equal(rankingChoice('core',moe),'core');
  assert.equal(rankingChoice('equal',moe),moe?'bpb':'equal');
 }
});

test('Dense final ranks retain incomplete records, exclude arena-only runs and respect CORE-only eligibility',()=>{
 const cards=arena(),only=r=>coreOnly(r.methodId,cards);
 const pool=preferredRuns(listed(runs(),methods(),cards).runs).map(weightedDenseRun);
 const core=leaderboardEntries(pool,'core','final',FINAL_STEP,only);
 const val=leaderboardEntries(pool,'val','final',FINAL_STEP,only);
 const dense=core.find(e=>e.run.methodId==='dense_full');
 assert.equal((dense.value*100).toFixed(4),'35.2154');
 const loom=core.find(e=>e.run.methodId==='loomformer_v2');
 assert.equal((loom.value*100).toFixed(3),'40.495');
 assert.ok(val.some(e=>!e.run.complete && e.rank));
 assert.ok(val.some(e=>e.coreOnly && e.val!==undefined && !e.rank));
 assert.ok(val.some(e=>e.run.methodId==='circle' && e.rank===undefined));
 for(const e of val){
  assert.equal(e.val,e.run.finalBpb??undefined);
  assert.equal(e.rank!==undefined,Number.isFinite(e.run.finalBpb)&&!e.coreOnly&&!e.differentBudget);
 }
});
