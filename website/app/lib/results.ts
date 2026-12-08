/// <reference types="vite/client" />
// Published records: every JSON file under results/ in the repository, bundled at build time.
import { companionControls, publishedRecords, type RunSummary } from './scaling-progress';
import { t3, t4 } from './scaling';
import type {ArenaEntry,Method,Run} from './types';
import historicalCore from '../../../results/core-context.json';
const runFiles=import.meta.glob('../../../results/runs/*.json',{eager:true,import:'default'}) as Record<string,Run>;
const methodFiles=import.meta.glob('../../../results/methods/*.json',{eager:true,import:'default'}) as Record<string,Method>;
const arenaFiles=import.meta.glob('../../../results/arena/*.json',{eager:true,import:'default'}) as Record<string,ArenaEntry>;
const byOrder=(a:any,b:any)=>(a.order??Number.MAX_SAFE_INTEGER)-(b.order??Number.MAX_SAFE_INTEGER)||String(a.id).localeCompare(String(b.id));
export const runs:Run[]=Object.values(runFiles).map(run=>{
 if(run.coreContext || !Object.hasOwn(historicalCore.legacyRunSha256,run.id)) return run;
 const n=historicalCore.legacyMaxTokens;
 return {...run,coreContext:{trainingTokens:n,truncation:'left' as const,maxTokens:n,maxEvaluatedTokens:n}};
}).sort(byOrder);
export const methods:Method[]=Object.values(methodFiles).sort(byOrder);
export const arenaEntries:ArenaEntry[]=Object.values(arenaFiles).sort(byOrder);
const latest=Math.max(0,...runs.map(r=>r.lastRecordedAt??0));
export const updatedAt=latest?new Date(latest*1000).toISOString():'';
export const SOURCE='Repository records · results/';

// Completed T3 results are repository records, updated when Pages rebuilds.
const t3Runs = import.meta.glob('../../../results/scaling/runs/*.json',
  { eager: true, import: 'default' }) as Record<string, RunSummary>;
const t3RunValues = Object.values(t3Runs);
export const publishedT3 = publishedRecords(t3RunValues, t3);
export const t3Controls = companionControls(t3RunValues, t3);
export const publishedT4 = publishedRecords(t3RunValues, t4);
export const t4Controls = companionControls(t3RunValues, t4);
