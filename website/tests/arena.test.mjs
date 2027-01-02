import assert from 'node:assert/strict';
import {test} from 'node:test';
import {LEVELS,arenaOnlyRuns,arenaRows,coreOnly,listed,originOf,provenance,researcherName,researchers} from '../app/lib/arena.ts';
import {ARENA_POST_URL,ARENA_TRACE_URL,BLOG_URL,arenaPublication} from '../app/lib/links.ts';
import {weightedDenseRun} from '../app/lib/core-scores.ts';
import {fullDenseBaseline} from '../app/lib/baseline.ts';
import {FINAL_STEP,leaderboardEntries,preferredRuns} from '../app/lib/leaderboard.ts';
import {arena,methods,runs} from './results.mjs';

const ranks=(pool,metric)=>new Map(leaderboardEntries(pool.map(weightedDenseRun),metric,'final',undefined,run=>coreOnly(run.methodId,arena())).flatMap(e=>e.rank===undefined?[]:[[e.run.id,e.rank]]));
// The arena ranks from the leaderboard's runs: arena-only runs are left out, as in arena.tsx.
const published=()=>{const all=runs(),pool=preferredRuns(listed(all,methods(),arena()).runs);return {all,pool,baseline:fullDenseBaseline(all),ranks:{core:ranks(pool,'core'),val:ranks(pool,'val')}};};

test('every published card names a model card and its runs, with a known involvement level',()=>{
 const cards=arena(),known=new Set(methods().map(m=>m.id)),ids=new Set(runs().map(r=>r.id));
 assert.ok(cards.length>=1);
 for(const card of cards){
  assert.ok(known.has(card.methodId),card.id);
  assert.ok(card.runIds.every(id=>ids.has(id)),card.id);
  assert.ok(card.researcher.involvement in LEVELS,card.id);
  assert.ok(['arena-v1','arena-v2'].includes(card.arenaProtocol),card.id);
  if(card.status==='arena-only')assert.equal(card.arenaProtocol,'arena-v2',card.id);
 }
});

test('each published research trace opens the matching session, without assigning new entries a replay',()=>{
 const cards=arena();
 const sessions=[['hydra','opus'],['ngram-canon-attnres','fable'],['canon-depth-lab','gpt6']];
 for(const [id,session] of sessions){
  const entry=cards.find(c=>c.id===id);
  assert.equal(entry.arenaProtocol,'arena-v2');
  assert.deepEqual(arenaPublication(entry.id),{post:ARENA_POST_URL,trace:ARENA_TRACE_URL+'?session='+session});
 }
 const post=BLOG_URL+'attnres-canon/';
 assert.deepEqual(arenaPublication('attnres-canon'),{post,trace:post+'trace/'});
 assert.equal(arenaPublication('circle-loop'),undefined);
 assert.equal(arenaPublication('future-entry'),undefined);
});

test('Circle Loop is the legacy L3 example and keeps its measured leaderboard place',()=>{
 const {all,baseline,ranks:r}=published(),[row]=arenaRows(arena().filter(c=>c.id==='circle-loop'),all,methods(),baseline,r);
 assert.equal(row.entry.status,'legacy');
 assert.equal(row.entry.researcher.involvement,'L3');
 assert.equal(row.run.step,FINAL_STEP);
 assert.equal(row.core,row.run.core.find(p=>p.step===FINAL_STEP).value);
 assert.ok(Math.abs(row.coreDelta-(row.core-baseline.core.find(p=>p.step===FINAL_STEP).value))<1e-12);
 assert.equal(row.rankCore,r.core.get(row.run.id));
 assert.equal(researcherName(row.entry),'ChatGPT + Codex');
});

test('provenance marks arena methods only, and rows without a run stay unranked',()=>{
 const cards=arena();
 assert.equal(originOf('circle',cards),'agent');
 assert.equal(originOf('dense_full',cards),'human');
 assert.equal(provenance('gdn',cards),undefined);
 const pending={...cards[0],id:'pending',methodId:'pending',runIds:[],status:'admitted',submitted:'2026-12-01'};
 const {all,baseline,ranks:r}=published(),rows=arenaRows([...cards,pending],all,methods(),baseline,r);
 const row=rows.find(x=>x.entry.id==='pending');
 assert.equal(row.run,undefined);
 assert.equal(row.rankCore,undefined);
 assert.equal(row.coreDelta,undefined);
 const order=['complete','arena-only','admitted','legacy','retracted'],statuses=rows.map(x=>x.entry.status);
 assert.deepEqual(statuses,[...statuses].sort((a,b)=>order.indexOf(a)-order.indexOf(b)));
 const groups=researchers(rows),legacy=groups.find(g=>g.rows.some(x=>x.entry.id==='circle-loop'));
 assert.equal(groups.reduce((n,g)=>n+g.rows.length,0),rows.length);
 assert.ok(legacy.levels.includes('L3'));
});

test('arena entries rank on CORE only and keep their measured validation BPB',()=>{
 const cards=arena(),{all,pool,baseline,ranks:r}=published();
 for(const card of cards.filter(c=>c.status==='complete')){
  assert.ok(coreOnly(card.methodId,cards),card.id);
  const [row]=arenaRows([card],all,methods(),baseline,r);
  assert.equal(row.rankCore,r.core.get(row.run.id));
  assert.equal(row.rankVal,undefined);
  assert.equal(row.val,row.run.val.find(p=>p.step===FINAL_STEP).value);
  const val=leaderboardEntries(pool,'val','final',undefined,run=>coreOnly(run.methodId,cards)).find(e=>e.run.id===row.run.id);
  assert.ok(val.coreOnly&&val.rank===undefined&&val.val===row.run.finalBpb);
 }
 assert.equal(coreOnly('circle',cards),false);
 assert.equal(r.val.get('circle'),undefined); // Circle has no separate Final BPB.
});

test('an arena-only entry shows its scores in the arena but leaves the leaderboard, the charts and the atlas',()=>{
 const cards=arena(),template=cards.find(c=>c.status==='complete')??cards[0];
 const entry={...template,id:'gdn-entry',methodId:'gdn',runIds:['gdn'],arenaProtocol:'arena-v2',status:'arena-only',statusNote:null};
 const entries=[...cards,entry],all=runs(),shown=listed(all,methods(),entries);
 assert.ok(arenaOnlyRuns(entries).has('gdn'));
 assert.ok(!shown.runs.some(r=>r.id==='gdn')&&!shown.methods.some(m=>m.id==='gdn'));
 assert.equal(shown.runs.length,all.length-1-[...arenaOnlyRuns(cards)].length);
 const pool=preferredRuns(shown.runs),r={core:ranks(pool,'core'),val:ranks(pool,'val')};
 const [row]=arenaRows([entry],all,methods(),fullDenseBaseline(all),r);
 assert.equal(row.run.id,'gdn');
 assert.equal(row.core,row.run.core.find(p=>p.step===FINAL_STEP).value);
 assert.equal(row.rankCore,undefined);
 for(const card of cards.filter(c=>c.status==='arena-only'))
  assert.ok(card.runIds.every(id=>!shown.runs.some(x=>x.id===id)),card.id);
});
