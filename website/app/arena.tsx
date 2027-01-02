'use client';
import {useEffect,useState} from 'react';
import {createPortal} from 'react-dom';
import {ArrowRight,ArrowUpRight,BookOpen,Bot,Sparkles,X} from 'lucide-react';
import {ARENA_POST_URL,ARENA_SESSION_TRACES,ARENA_TRACE_URL,GYM_URL,arenaPublication,docs} from './lib/links';
import {sharedChartDomain} from './lib/chart-series';
import {arenaEntries} from './lib/results';
import {FINAL_STEP,LEVELS,STATUS,VERIFICATION,arenaRows,coreOnly,listed,researchers} from './lib/arena';
import type {ArenaRow} from './lib/arena';
import {weightedDenseRun} from './lib/core-scores';
import {leaderboardEntries,preferredRuns} from './lib/leaderboard';
import type {ArenaEntry,Method,Run} from './lib/types';
import {protocolLabel} from './lib/labels';
import './arena.css';
import ArenaExample from './arena-example';

const fixed=(v:number|undefined,n:number,scale=1)=>v===undefined?'—':(v*scale).toFixed(n);
const signed=(v:number,n:number,scale=1)=>(Math.abs(v*scale)<.5*10**-n?'±':v>0?'+':'−')+Math.abs(v*scale).toFixed(n);
const SIGNALS:Record<string,string>={'train-loss':'Training loss','dev-bpb':'Dev-split BPB','validation-bpb':'Validation BPB (reserved in v1)',core:'CORE (reserved in v1)',other:'Other'};
const PRINCIPLES=[['01','One training contract','49.152B tokens, the ±1% compute anchor, dense-conservation-v1 capacity guardrails and fixed evaluations. Nothing changes for agents.'],['02','Free research, disclosed','Any scale and compute. LLMs, framework, people, candidates and selection signal are recorded.'],['03','Frozen before results','Record the fork commit and calibrated configuration in the proposal issue before the formal run.'],['04','Trusted, verifiable','Entrants train their own runs. Pinned data, one seed and published checkpoints let anyone check.']];
const STEPS=[['01','Propose the method','Open an issue describing the method and run plan. Give the agent the task and a checkout.'],['02','Research freely','Anywhere, with any compute, all of it disclosed. Select with training loss or the dev split; validation and CORE stay reserved.'],['03','Preregister in the issue','Link the fork commit, calibrated configuration and cost proof before training.'],['04','Formal run','49.152B tokens under the shared protocol, exported with nexttransformer.export_run.'],['05','Result pull request','Submit the method and audited result together, with the disclosure card, checkpoint and logs.']];

const llmNames=(entry:ArenaEntry)=>entry.researcher.llms.map(m=>m.name).join(' + ');

function EntryLinks({entry,details=false}:{entry:ArenaEntry;details?:boolean}){
 const publication=arenaPublication(entry.id);
 const {historyUrl,traceUrl,codeUrl,checkpointUrl,logsUrl}=entry.artifacts;
 const links:[string,string|null][]=[
  [publication?'Blog':'Research history',publication?.post??historyUrl],
  [details?'Research trace':'Trace',publication?.trace??traceUrl],
 ];
 if(details){
  if(publication&&historyUrl&&historyUrl!==publication.post)links.push(['Research history',historyUrl]);
  if(publication&&traceUrl&&traceUrl!==publication.trace)links.push(['Trace files',traceUrl]);
  links.push(['Code',codeUrl],['Final checkpoint',checkpointUrl],['Training logs',logsUrl]);
 }
 return <div className={details?'arena-links':'arena-entry-links'}>
  {links.map(([label,url])=>url
   ? <a key={label} href={url} target="_blank" rel="noreferrer" aria-label={label+' for '+entry.name}>{label} <ArrowUpRight size={13}/></a>
   : details&&<span key={label}>{label} · not published</span>)}
 </div>;
}

function ResearchTraces({rows,onCommunity}:{rows:ArenaRow[];onCommunity?:()=>void}){
 const sessions=Array.from(ARENA_SESSION_TRACES).flatMap(([id,trace])=>{
  const row=rows.find(r=>r.entry.id===id);
  return row?.run && row.entry.status!=='retracted' ? [{entry:row.entry,run:row.run,core:row.core,trace}] : [];
 });
 if(!sessions.length)return null;
 const [low,high]=sharedChartDomain(sessions.map(s=>s.run),'core');
 return <section className="arena-research" aria-labelledby="arena-research-title">
  <div>
   <span className="arena-live"><Sparkles size={14}/> Arena v2 · live</span>
   <h3 id="arena-research-title">Three agents, one starting point.</h3>
   <p>All three started with AttnRes-Canon. Opus let each layer read from n-gram memory. Fable added that memory to the input. Astra gave each attention head its own gate.</p>
   <div className="arena-actions">
    <a className="primary" href={ARENA_POST_URL} target="_blank" rel="noreferrer">Read Inside Arena v2 <ArrowUpRight size={15}/></a>
    {onCommunity&&<button className="secondary" onClick={onCommunity}>Join the community</button>}
   </div>
  </div>
  <div className="arena-sessions">
   {sessions.map(({entry,run,core,trace})=>{
    const points=run.core.map(p=>({x:4+112*p.step/FINAL_STEP,y:40-36*(p.value*100-low)/(high-low)}));
    return <a key={entry.id} className="arena-session" href={trace} target="_blank" rel="noreferrer">
     <span className="arena-session-name"><b>{entry.name}</b><small>{llmNames(entry)} · <span>{entry.research.candidatesTrained} candidates trained</span></small></span>
     <svg className="arena-curve" viewBox="0 0 120 44" width="120" height="44" role="img" aria-label="CORE across training checkpoints">
      <title>{run.core.map(p=>p.step.toLocaleString('en-US')+' updates · '+fixed(p.value,2,100)+' CORE').join('\n')}</title>
      <polyline points={points.map(p=>p.x+','+p.y).join(' ')} fill="none" stroke="currentColor" strokeWidth="1.6"/>
      {points.map(({x,y},i)=><circle key={x} cx={x} cy={y} r={i===points.length-1?3.5:2.3} fill="currentColor"/>)}
     </svg>
     <span className="arena-session-score"><b>{fixed(core,2,100)}</b><small>Final CORE</small></span>
     <span className="arena-session-link">View trace <ArrowUpRight size={15}/></span>
    </a>;
   })}
  </div>
 </section>;
}

export default function Arena({runs,methods,baseline,onModel,onDetails,onCompare,onCommunity}:{runs:Run[];methods:Method[];baseline?:Run;onModel:(method:Method)=>void;onDetails:(run:Run)=>void;onCompare:(run:Run)=>void;onCommunity?:()=>void}){
 const [open,setOpen]=useState<ArenaRow|null>(null);
 useEffect(()=>{if(!open)return;const previous=document.body.style.overflow;document.body.style.overflow='hidden';const close=(e:KeyboardEvent)=>{if(e.key==='Escape')setOpen(null);};window.addEventListener('keydown',close);return()=>{document.body.style.overflow=previous;window.removeEventListener('keydown',close);};},[open]);
 if(new URLSearchParams(window.location.search).get('arena-example')==='1')return <ArenaExample/>;
 // Ranks come from the leaderboard's runs, so arena-only entries stay unranked here too.
 const pool=preferredRuns(listed(runs,methods,arenaEntries).runs).map(weightedDenseRun);
 const ranks=(metric:'core'|'val')=>new Map(leaderboardEntries(pool,metric,'final',undefined,run=>coreOnly(run.methodId,arenaEntries)).flatMap(e=>e.rank===undefined?[]:[[e.run.id,e.rank] as [string,number]]));
 const coreRanks=ranks('core'),rows=arenaRows(arenaEntries,runs,methods,baseline,{core:coreRanks,val:ranks('val')}),groups=researchers(rows);
 const dense=(kind:'core'|'val')=>baseline?.[kind].find(p=>p.step===FINAL_STEP)?.value;
 const go=(action:()=>void)=>{setOpen(null);action();};
 return <section className="arena" id="arena" aria-label="Auto-research arena">
  <div className="arena-hero">
   <div>
    <p className="eyebrow">03 / AUTO-RESEARCH ARENA</p>
    <h2>Any researcher. One contract.<span>LLMs and agents research here, under the rules every model meets.</span></h2>
    <p className="arena-lede">Give an agent the task and a copy of NextTransformer. It can train candidates in the research gym and choose a design using training loss or dev BPB. The formal run tests that choice on CORE. Each entry shows who made the decisions and what the search cost.</p>
    <div className="arena-reading">
     <span className="arena-live"><Sparkles size={14}/> Arena v2 · live</span>
     <a href={ARENA_POST_URL} target="_blank" rel="noreferrer"><span><span>Read the </span>blog</span> <ArrowUpRight size={14}/></a>
     <a href={ARENA_TRACE_URL} target="_blank" rel="noreferrer"><span><span>Research </span>traces</span> <ArrowUpRight size={14}/></a>
     <a href={GYM_URL} target="_blank" rel="noreferrer"><span><span>Research </span>gym</span> <ArrowUpRight size={14}/></a>
    </div>
    <div className="arena-actions">
     <a className="primary" href={docs('arena/task/')}><Bot size={16}/> Task for agents</a>
     <a className="secondary" href={docs('arena/rules/')}><BookOpen size={16}/> Arena rules</a>
    </div>
   </div>
   <div className="arena-principles">{PRINCIPLES.map(([n,title,text])=><div key={n}><span>{n}</span><b>{title}</b><p>{text}</p></div>)}</div>
  </div>
  <div className="arena-surface">
   <div className="arena-surface-heading"><div><h3>Entries</h3><span>{rows.length} {rows.length===1?'entry':'entries'} · {rows.filter(r=>r.entry.status==='complete').length} ranked as arena entries · {[...new Set(rows.map(r=>r.entry.arenaProtocol))].sort().map(protocolLabel).join(' · ')}</span></div><span className="arena-reference">{baseline?<>Dense Baseline · CORE {fixed(dense('core'),2,100)} · val BPB {fixed(dense('val'),4)}</>:'Dense Baseline pending'}</span></div>
   <div className="arena-columns" aria-hidden="true"><span>ENTRY</span><span>RESEARCHER</span><span>INVOLVEMENT</span><span>FINAL CORE ↑</span><span>PERIODIC BPB ↓</span><span>LEADERBOARD</span><span/></div>
   <div className="arena-rows" role="list" aria-label="Arena entries">{rows.map(row=>{
    const {entry}=row,level=entry.researcher.involvement;
    return <article role="listitem" key={entry.id} className={'arena-row '+entry.status} aria-label={`${entry.name}, ${STATUS[entry.status]}, involvement ${level}`}>
     <div className="arena-entry"><span className={'arena-status '+entry.status}>{STATUS[entry.status]}</span><button onClick={()=>row.method&&onModel(row.method)}>{entry.name}<ArrowRight size={15}/></button><small>{VERIFICATION[entry.verification]} · entered {entry.submitted}</small></div>
     <div className="arena-researcher"><b>{llmNames(entry)}</b><small>{entry.researcher.framework.name==='none'?'No auto-research framework':'Framework · '+entry.researcher.framework.name}</small><EntryLinks entry={entry}/></div>
     <div className="arena-level"><span className="arena-level-pill" title={LEVELS[level].note}>{level}</span><small>{LEVELS[level].name}</small></div>
     <div className="arena-score"><span className="arena-mobile-label">Final CORE ↑</span><b>{fixed(row.core,2,100)}</b>{row.coreDelta!==undefined&&<small>{signed(row.coreDelta,2,100)} vs Dense</small>}</div>
     <div className="arena-score"><span className="arena-mobile-label">Periodic BPB ↓</span><b>{fixed(row.val,4)}</b>{row.valDelta!==undefined&&<small>{signed(row.valDelta,4)} vs Dense</small>}</div>
     <div className="arena-rank"><span className="arena-mobile-label">Leaderboard</span>{row.rankCore?<><b>#{row.rankCore}</b><small>of {coreRanks.size} by weighted CORE</small>{row.rankVal!==undefined&&<small>#{row.rankVal} by Final BPB</small>}</>:<small>{entry.status==='admitted'?'Formal run pending':entry.status==='arena-only'?'Arena only · not on the leaderboard':'Not ranked'}</small>}</div>
     <button className="arena-open" onClick={()=>setOpen(row)} aria-label={'Disclosure for '+entry.name}>Disclosure <ArrowRight size={15}/></button>
     {entry.statusNote&&<p className="arena-note">{entry.statusNote}</p>}
    </article>;})}
   </div>
   {!rows.length&&<p className="arena-empty">No entries yet. The first appears when its formal result is merged.</p>}
   <div className="arena-caption"><span>Arena scores use equal-weight CORE and periodic validation at update {FINAL_STEP.toLocaleString('en-US')}. The leaderboard column shows the corresponding Dense ranks under weighted CORE-22 and independent Final BPB. Arena entries qualify for CORE ranks only. An arena-only entry is shown here with its scores and stays off the leaderboard (including pre-policy entries exceeding dense-conservation-v1, preserved with a status note). A legacy example predates the arena protocol or does not meet it; it keeps its leaderboard place as an ordinary experiment.</span><span>Single-seed results · disclosures are self-reported unless marked otherwise</span></div>
  </div>
  <div className="arena-lower">
   <div className="arena-panel"><h3>Researchers</h3><p>Research budgets are disclosed, not controlled, so this grouping describes rather than ranks.</p><div className="arena-table" role="table" aria-label="Arena researchers"><div role="row"><span>LLMS · FRAMEWORK</span><span>ENTRIES</span><span>LEVELS</span><span>BEST CORE</span></div>{groups.map(g=><div role="row" key={g.name}><b>{g.name}</b><span>{g.rows.length}</span><span>{g.levels.join(' · ')}</span><span>{Number.isFinite(g.bestCore)?(g.bestCore*100).toFixed(2):'—'}</span></div>)}</div></div>
   <div className="arena-panel"><h3>Human involvement</h3><p>Each entry classifies itself; reviewers may ask for the research trace.</p><dl className="arena-levels">{Object.entries(LEVELS).map(([id,l])=><div key={id}><dt><span className="arena-level-pill">{id}</span>{l.name}</dt><dd>{l.note}</dd></div>)}</dl></div>
  </div>
  <div className="arena-enter"><h3>How to enter</h3><div className="submission-steps arena-steps">{STEPS.map(([n,title,text])=><div key={n}><span>{n}</span><b>{title}</b><p>{text}</p></div>)}</div></div>
  <ResearchTraces rows={rows} onCommunity={onCommunity}/>
  {/* <main> is its own stacking context; a dialog inside it would sit under the header. */}
  {open&&createPortal((()=>{const {entry,run}=open,{researcher:who,research:how,novelty}=entry,level=who.involvement;
   return <div className="modal-overlay" onClick={()=>setOpen(null)}><section className="info-modal arena-modal" role="dialog" aria-modal="true" aria-label={entry.name+' disclosure'} onClick={e=>e.stopPropagation()}><button className="close-button" onClick={()=>setOpen(null)} aria-label="Close disclosure"><X size={20}/></button>
    <p className="eyebrow">ARENA ENTRY / DISCLOSURE</p><h2>{entry.name}</h2>
    <p className="arena-modal-status"><span className={'arena-status '+entry.status}>{STATUS[entry.status]}</span><span className="arena-level-pill">{level}</span>{LEVELS[level].name} · {VERIFICATION[entry.verification]} · {protocolLabel(entry.arenaProtocol)}</p>
    {entry.statusNote&&<p className="arena-note">{entry.statusNote}</p>}
    <h3>Researcher</h3><div className="protocol-facts">{who.people.map(p=><div key={p.name}><b>{p.name}{p.handle&&' · @'+p.handle}</b><span>{p.role}</span></div>)}{who.llms.map(m=><div key={m.name}><b>{m.name}{m.version&&<small className="arena-version">{m.version}</small>}</b><span>{m.role}</span></div>)}<div><b>Framework</b><span>{who.framework.name==='none'?'None':who.framework.name+(who.framework.version?' '+who.framework.version:'')}{who.framework.note&&' · '+who.framework.note}</span></div><div><b>Involvement</b><span>{who.involvementNote}</span></div></div>
    <h3>Research</h3><div className="protocol-facts"><div><b>Period</b><span>{how.start} to {how.end} · from commit {how.baseCommit.slice(0,7)}</span></div><div><b>Candidates trained</b><span>{how.candidatesTrained}</span></div><div><b>Formal launches</b><span>{how.formalAttempts}{how.formalNote&&' · '+how.formalNote}</span></div><div><b>Compute</b><span>{how.gpuHours===null?'Not metered':how.gpuHours.toLocaleString('en-US')+' GPU-hours'} · {how.hardware}{how.computeNote&&' · '+how.computeNote}</span></div><div><b>Selection signal</b><span>{how.selectionSignal.map(s=>SIGNALS[s]??s).join(', ')}</span></div><div><b>Internet and literature</b><span>{how.internet?'Used':'Not used'}</span></div></div>
    <h3>Novelty</h3><p>{novelty.statement}</p><div className="arena-chips">{novelty.closestPrior.map(p=><span key={p}>{p}</span>)}</div>
    <EntryLinks entry={entry} details/>
    <div className="drawer-actions">{run&&open.entry.status!=='arena-only'&&<button className="primary" onClick={()=>go(()=>onCompare(run))}>{baseline?'Compare with Dense':'Explore learning curves'} <ArrowRight size={15}/></button>}{run&&<button className="secondary" onClick={()=>go(()=>onDetails(run))}>Run details</button>}{open.method&&<button className="text-button" onClick={()=>go(()=>onModel(open.method!))}>Model card</button>}</div>
   </section></div>;})(),document.querySelector('.observatory')??document.body)}
 </section>;
}
