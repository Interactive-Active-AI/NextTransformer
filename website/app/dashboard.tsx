'use client';
import {useEffect,useMemo,useRef,useState,useSyncExternalStore} from 'react';
import {TONES} from './lib/palette';
import {ArrowUpRight,ArrowRight,Plus,Play,Pause,RotateCcw,Search,X,Check,Upload,Download,ChevronDown,GitBranch,Activity,BookOpen,SlidersHorizontal,CheckCircle2,FileJson,Layers,ExternalLink,Users} from 'lucide-react';
import Community from './community';
import RepoButton from './repo-button';
import {BLOG_URL,REPO_URL,REPO_FILE,asset,docs} from './lib/links';
import type {Dataset,Method,Run,Point} from './lib/types';
import Architecture from './architecture';
import ArchitecturePreview from './architecture-preview';
import SmallMultiples from './small-multiples';
import AllCurves from './all-curves';
import Pagination from './pagination';
import ComputeDetails,{ComputeValue} from './training-compute';
import {getTrainingCompute} from './lib/training-compute';
import CoreBreakdown from './core-breakdown';
import Leaderboard from './leaderboard';
import MoeObservatory, {TrackSelector} from './moe-observatory';
import {moeTracks} from './lib/moe-data';
import {moeAddress} from './lib/moe';
import Arena from './arena';
import Scaling from './scaling';
import FlashResiduals from './flash-residuals';
import ScalingContribute from './scaling-contribute';
import Constellation from './constellation';
import {attachRipples} from './ripple';
import {preferredRuns, rankingChoice, type RankingChoice} from './lib/leaderboard';
import {weightedDenseRun} from './lib/core-scores';
import {LEVELS,listed,provenance} from './lib/arena';
import {arenaEntries} from './lib/results';
import Chart, {SERIES_COLORS,chartName,seriesColor} from './learning-chart';
import {fullDenseBaseline} from './lib/baseline';
import {bpbDifference} from './lib/chart-series';
import {ledgerLabel,protocolLabel} from './lib/labels';

const COLORS=SERIES_COLORS;
const FAMILY:any={looped:{name:'Looped',cn:'Recurrent depth',color:TONES.looped.ink,soft:TONES.looped.soft,num:'01',note:'Reuse computation across depth.',type:'loop'},sparse:{name:'Sparse',cn:'Sparse connectivity',color:TONES.sparse.ink,soft:TONES.sparse.soft,num:'02',note:'Choose the connections that matter.',type:'sparse'},linear:{name:'Linear',cn:'Stateful attention',color:TONES.linear.ink,soft:TONES.linear.soft,num:'03',note:'Carry history in a compact state.',type:'state'},residual:{name:'Residual',cn:'Residual pathways',color:TONES.residual.ink,soft:TONES.residual.soft,num:'04',note:'Change how sublayers read and write across depth.',type:'residual'},hybrid:{name:'Hybrid',cn:'Mixed layer types',color:TONES.hybrid.ink,soft:TONES.hybrid.soft,num:'05',note:'Interleave compact-state layers with full attention.',type:'hybrid'},others:{name:'Others',cn:'Local windows, shared keys',color:TONES.others.ink,soft:TONES.others.soft,num:'06',note:'Limit the attention window, or share or compress keys and values.',type:'others'}};
const TABS=[['overview','Results','results'],['leaderboard','Leaderboard','leaderboard'],['arena','Arena','arena'],['scaling','Scaling','scaling'],['atlas','Model atlas','atlas'],['flash-residuals','Flash Residuals','flash-residuals'],['contribute','Contribute','contribute']];
// The view is the address (#leaderboard, #arena, ...), so views can be shared and the back button returns to the previous one.
const subscribeHash=(notify:()=>void)=>{window.addEventListener('popstate',notify);window.addEventListener('hashchange',notify);return()=>{window.removeEventListener('popstate',notify);window.removeEventListener('hashchange',notify);};};
const viewOf=(hash:string)=>TABS.find(t=>'#'+t[2]===hash.split('?')[0])?.[0]??'overview';
const fmt=(v:number|undefined,n=4)=>Number.isFinite(v)?v!.toFixed(n):'—';
const latest=(a:Point[],s:number)=>a.filter(p=>p.step<=s).at(-1);
const pending=(m:Method)=>m.status==='planned'||m.status==='pending';
const num=(n:number)=>new Intl.NumberFormat('en-US').format(Math.round(n));
function saveFile(name:string,value:any){const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(value,null,2)],{type:'application/json'}));a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);}


function Diagram({type='loop',methodId,nodes,loop=true,large=false}:{type?:string;methodId?:string;nodes?:string[];loop?:boolean;large?:boolean}){return <div className={'architecture '+(large?'large':'')}><Architecture methodId={methodId??type} nodes={nodes} loop={loop} large={large}/></div>;}

export default function Dashboard({initial,initialMethods}:{initial:Dataset;initialMethods:Method[]}){
 const [data,setData]=useState(initial),[methods,setMethods]=useState(initialMethods),[cursor,setCursor]=useState(46875),[playing,setPlaying]=useState(false),[speed,setSpeed]=useState(1),[query,setQuery]=useState(''),[selected,setSelected]=useState<string[]>([]),[model,setModel]=useState<Method|null>(null),[community,setCommunity]=useState(false),[notice,setNotice]=useState(''),[allRange,setAllRange]=useState(false),[showAttempts,setShowAttempts]=useState(false),[protocol,setProtocol]=useState(false),[inspect,setInspect]=useState<Run|null>(null);
 const [bpbView,setBpbView]=useState('grid'),[focusId,setFocusId]=useState(''),[family,setFamily]=useState(''),[metric,setMetric]=useState<'val'|'core'>('val'),[benchmarks,setBenchmarks]=useState(false),[benchmarkView,setBenchmarkView]=useState<'pair'|'matrix'>('pair'),[atlasPage,setAtlasPage]=useState(0);
 useEffect(()=>setAtlasPage(0),[query,family]);
 const viewHash=useSyncExternalStore(subscribeHash,()=>window.location.hash,()=>'');
 const tab=viewOf(viewHash);
 const params=new URLSearchParams(viewHash.split('?')[1]);
 const contributionCell=params.get('cell');
 const trackView=['overview','leaderboard','atlas'].includes(tab);
 const moeTrack=trackView ? moeTracks.find(track=>track.id===params.get('track')) : undefined;
 const ranking=rankingChoice(params.get('metric'),!!moeTrack);
 function onRanking(choice:RankingChoice){
   const next=new URLSearchParams(params);
   next.set('metric',choice);
   window.history.replaceState(null,'','#leaderboard?'+next);
   window.dispatchEvent(new Event('popstate'));
 }
 function setTab(id:string,track:string|null=moeTrack?.id??null,method?:string){
   const view=TABS.find(t=>t[0]===id)?.[2]??'results';
   let hash=moeAddress(view,['overview','leaderboard','atlas'].includes(id)?track??undefined:undefined,method);
   if(id==='leaderboard' && tab===id && ranking==='core') hash+=(track?'&':'?')+'metric=core';
   if(!track && ranking==='equal' && ((tab==='leaderboard' && id==='overview') || (tab==='overview' && id==='leaderboard'))) hash+='?metric=equal';
   if(window.location.hash!==hash){
     window.history.pushState(null,'',hash);
     window.dispatchEvent(new Event('popstate'));
   }
   if(id==='flash-residuals'||tab==='flash-residuals') window.scrollTo({top:0,behavior:'instant'});
   if(id==='contribute') requestAnimationFrame(()=>document.getElementById('contribute')?.scrollIntoView({block:'start'}));
 }
 useEffect(()=>attachRipples(),[]);
 const maxReplayStep=Math.max(46875,...data.runs.map(r=>r.step));
 useEffect(()=>{if(viewOf(window.location.hash)!=='overview'||window.matchMedia('(prefers-reduced-motion: reduce)').matches)return;setCursor(8000);setPlaying(true);},[]);
 useEffect(()=>{if(!playing||moeTrack||tab==='flash-residuals')return;let id:number,previous=performance.now();const tick=(now:number)=>{const d=now-previous;previous=now;setCursor(c=>{const n=c+d*3.8*speed;if(n>=maxReplayStep){setPlaying(false);return maxReplayStep;}return n;});id=requestAnimationFrame(tick);};id=requestAnimationFrame(tick);return()=>cancelAnimationFrame(id);},[playing,speed,maxReplayStep,moeTrack,tab]);
 useEffect(()=>{if(!notice)return;const id=setTimeout(()=>setNotice(''),5000);return()=>clearTimeout(id);},[notice]);
 const dialogOpen=!!(model||protocol||inspect||benchmarks);
 useEffect(()=>{if(!dialogOpen)return;const previousOverflow=document.body.style.overflow;document.body.style.overflow='hidden';const close=(e:KeyboardEvent)=>{if(e.key==='Escape'){setModel(null);setProtocol(false);setInspect(null);setBenchmarks(false);}};window.addEventListener('keydown',close);return()=>{document.body.style.overflow=previousOverflow;window.removeEventListener('keydown',close);};},[dialogOpen]);
 // Arena-only entries stay out of the results, the leaderboard and the atlas; the arena and model cards still see every run.
 // Verify the original record first. All displayed deltas use the same scoring rule as the selected series.
 const equalCore=tab==='arena'||((tab==='leaderboard'||tab==='overview')&&ranking==='equal');
 const coreLabel=equalCore?'Equal CORE-22':'Weighted CORE-22';
 useEffect(()=>{if(tab==='overview'&&equalCore)setMetric('core');},[tab,equalCore]);
 const shown=useMemo(()=>{
   const pool=listed(data.runs,methods,arenaEntries);
   return equalCore ? pool : {...pool,runs:pool.runs.map(weightedDenseRun)};
 },[data.runs,methods,equalCore]);
 const accepted=useMemo(()=>fullDenseBaseline(data.runs),[data.runs]);
 const baseline=shown.runs.find(run=>run.id===accepted?.id);
 const originalRecord=inspect&&data.runs.find(run=>run.id===inspect.id);
 const familyMethods=shown.methods.filter(m=>!family||m.family===family||m.family==='baseline');
 const baseRuns=shown.runs.filter(r=>familyMethods.some(m=>m.id===r.methodId));
 const preferred=preferredRuns(baseRuns,showAttempts);
 const availableRuns=baseline?[baseline,...preferred.filter(r=>r.id!==baseline.id&&(showAttempts||r.methodId!=='dense_full'))]:preferred;
 const runs=availableRuns.filter(r=>r.id===baseline?.id||!selected.length||selected.includes(r.id)||selected.includes(r.methodId));
 const focusChoices=runs.filter(r=>r.methodId!=='dense_full');
 const focusedRun=focusChoices.find(r=>r.id===focusId)??focusChoices.find(r=>r.methodId==='fixed_recursive')??focusChoices[0];
 const denseRun=baseline;
 const pair=[denseRun,focusedRun].filter((r):r is Run=>!!r);
 const pairEnd=focusedRun?.val.at(-1)?.step??maxReplayStep;
 const pairedRuns=pair.map(r=>({...r,val:r.val.filter(p=>p.step<=pairEnd)}));
 const bpbRuns=bpbView==='delta'?bpbDifference(pairedRuns,denseRun):pairedRuns;
 const coreRuns=pair.map(r=>({...r,core:r.core.filter(p=>p.step<=pairEnd)}));
 const cards=shown.methods.filter(m=>(!family||m.family===family||m.family==='baseline')&&(!query||(chartName(m)+' '+m.name+' '+m.description+' '+m.id).toLowerCase().includes(query.toLowerCase())));
 const modelRun=model?preferredRuns(data.runs,false).find(r=>r.methodId===model.id):undefined;
 const modelCompute=getTrainingCompute(modelRun);
 const atlasSize=9,activeAtlasPage=Math.min(atlasPage,Math.max(0,Math.ceil(cards.length/atlasSize)-1));
 const toggle=(id:string)=>setSelected(s=>{const base=s.length?s:availableRuns.map(r=>r.id);const next=base.includes(id)?base.filter(x=>x!==id):[...base,id];return next.length?next:['__none__'];});
 const color=(id:string)=>seriesColor(id,methods);
 function compareRun(run:Run){setFocusId(run.id);setSelected([run.id,'dense_full']);setBpbView('focus');if(tab==='leaderboard')setMetric(ranking==='bpb'?'val':'core');setTab('overview');setTimeout(()=>document.getElementById('trajectories')?.scrollIntoView({behavior:'smooth',block:'start'}),50);}
 const modelArena=model?provenance(model.id,arenaEntries):undefined;
 function compare(m:Method,peers=false){setFocusId(availableRuns.find(r=>r.methodId===m.id)?.id??'');setSelected(peers?methods.filter(x=>x.family===m.family||x.id==='dense_full').map(x=>x.id):[m.id,'dense_full']);setFamily(peers&&m.family!=='baseline'?m.family:'');setBpbView(peers?'grid':'focus');setTab('overview');setModel(null);setTimeout(()=>document.getElementById('trajectories')?.scrollIntoView({behavior:'smooth',block:'start'}),50);}


 return <div className={tab==='flash-residuals'?'observatory flash-view':'observatory'}>
  <header className="topbar"><div className="brand-cluster"><a className="brand" href="#" onClick={e=>{e.preventDefault();setTab('overview');}}><span className="brand-mark">N<span>↗</span></span><b>NextTransformer</b></a><a className="iaai-brand" href="https://github.com/Interactive-Active-AI" target="_blank" rel="noreferrer" aria-label="IAAI · Interactive & Active AI"><img src={asset('brand/iaai.png')} width="34" height="34" alt="IAAI logo"/><b>IAAI</b><span>Interactive <i>&amp;</i> Active AI</span></a></div><div className="header-actions"><a className="header-link" href={docs()}>Docs</a><a className="header-link" href={BLOG_URL}>Blog</a><RepoButton/><button className="header-link" onClick={()=>setCommunity(true)}>Community</button>{moeTrack?<a className="header-link subtle" href={docs('moe/protocol/')}>About the benchmark</a>:<button className="header-link subtle" onClick={()=>setProtocol(true)}>About the benchmark</button>}<button className="primary small" aria-label="Contribute" onClick={()=>setTab('contribute')}><Plus size={15}/><span className="contribute-label">Contribute</span></button></div></header>
  <div className="dream-sky" aria-hidden="true"><i/><i/><span>✦</span><span>✧</span><span>✦</span></div>
  <main>
   <div className="workspace-navigation" id="workspace"><nav className="tabs" aria-label="Research views">{TABS.map(([id,label])=><button key={id} aria-pressed={tab===id} onClick={()=>setTab(id)} className={tab===id?'active':''}>{label}</button>)}</nav><span className="workspace-count">{tab==='flash-residuals'?'Residual connections':moeTrack?`${moeTrack.runs.length} published · ${moeTrack.models.length} admitted`:`${shown.runs.length} experiments · ${shown.methods.length} models`}</span></div>
   {trackView&&<TrackSelector track={moeTrack} onChange={id=>setTab(tab,id??null)}/>}
   {tab==='overview'&&!moeTrack&&<section className="hero workbench-intro observatory-hero"><div className="hero-copy"><p className="eyebrow">THE TRANSFORMER OBSERVATORY</p><h1>Toward the Next Generation<em>of Transformers.</em></h1><p className="hero-description">{shown.methods.length} architectures, one training budget. Follow how each one learns, and see where it lands.</p><div className="intro-facts"><span><b>49.152B</b> tokens</span><span><b>46,875</b> updates</span><span><b>22</b> benchmarks</span><button onClick={()=>setProtocol(true)}>Protocol <ArrowUpRight size={14}/></button></div><div className="hero-actions"><button className="primary" onClick={()=>setTab('leaderboard')}>Explore the leaderboard <ArrowRight size={15}/></button><button className="secondary" onClick={()=>setTab('arena')}>Enter the arena</button></div></div><Constellation coreLabel={coreLabel} runs={preferredRuns(shown.runs)} methods={shown.methods} baseline={baseline} onModel={setModel}/></section>}
   {moeTrack&&<MoeObservatory ranking={ranking} onRanking={onRanking} key={moeTrack.id+':'+tab} track={moeTrack} view={tab} method={params.get('method')} navigate={(view,method)=>setTab(view,moeTrack.id,method)}/>}
   {trackView&&!moeTrack&&<div className="workspace-filters"><div className="family-filter" role="group" aria-label="Architecture family">{[['','All'],['looped','Looped'],['sparse','Sparse'],['linear','Linear'],['residual','Residual'],['hybrid','Hybrid'],['others','Others']].map(([id,label])=><button key={id} aria-pressed={family===id} onClick={()=>{setFamily(id);setSelected([]);}}>{id&&<i style={{background:FAMILY[id].color}}/>}{label}</button>)}</div></div>}
   {tab==='leaderboard'&&!moeTrack&&<Leaderboard ranking={ranking} onRanking={onRanking} runs={availableRuns} methods={methods} baseline={denseRun} cursor={cursor} playing={playing} onReplay={()=>{setCursor(8000);setPlaying(true);}} onPause={()=>setPlaying(false)} onCursor={step=>{setPlaying(false);setCursor(step);}} onModel={setModel} onDetails={setInspect} onCompare={compareRun}/>}
   {tab==='arena'&&<Arena runs={data.runs} methods={methods} baseline={denseRun} onModel={setModel} onDetails={setInspect} onCompare={compareRun} onCommunity={()=>setCommunity(true)}/>}
   {tab==='scaling'&&<Scaling/>}
   {tab==='flash-residuals'&&<FlashResiduals/>}
   {tab==='overview'&&!moeTrack&&<section className="trajectories" id="trajectories" aria-label="Learning curves">
    <div className="results-topline"><div><p className="eyebrow">01 / RESULTS</p><h2>Learning curves.<em>Every method against one Dense baseline.</em></h2><span>{availableRuns.length} experiments · all sources together</span></div><div className="heading-controls"><span className="connection"><i/>Repository records</span></div></div>
    {!denseRun&&<p className="baseline-status">SSSL retains the historical results. The new full-attention Dense Baseline is pending; relative Dense metrics appear after its full-run evaluation and compute audit are accepted.</p>}<div className="chart-card results-surface"><div className="results-toolbar"><div className="metric-switch" role="group" aria-label="Chart metric"><button aria-pressed={metric==='val'} onClick={()=>setMetric('val')}>Validation BPB <span>↓</span></button><button aria-pressed={metric==='core'} onClick={()=>setMetric('core')}>{coreLabel} <span>↑</span></button>{equalCore&&<button onClick={()=>{setMetric('core');setTab('overview');}}>Weighted CORE-22 <span>↑</span></button>}</div><div className="chart-mode" aria-label="Chart comparison view">{[['focus',denseRun?'vs Dense':'Focused view'],['all','All curves'],['grid','Small multiples'],...(metric==='val'&&denseRun?[['delta','Δ vs Dense']]:[])].map(([id,label])=><button key={id} className={(metric==='core'&&bpbView==='delta'?'focus':bpbView)===id?'active':''} aria-pressed={(metric==='core'&&bpbView==='delta'?'focus':bpbView)===id} onClick={()=>{setBpbView(id);if(id==='all')setSelected([]);}}>{label}</button>)}</div></div>
     {bpbView==='all'?<AllCurves runs={runs} methods={methods} metric={metric} cursor={cursor} max={maxReplayStep} allRange={allRange}/>:bpbView==='grid'?<SmallMultiples runs={runs} methods={methods} baseline={denseRun} metric={metric} cursor={cursor} max={maxReplayStep} allRange={allRange} onFocus={run=>{setFocusId(run.id);setBpbView('focus');}}/>:<>
     <div className="results-mobile-method"><label>Compare a method<select aria-label="Compare a method" value={focusedRun?.id??''} onChange={e=>setFocusId(e.target.value)}>{focusChoices.map(r=><option key={r.id} value={r.id}>{chartName(methods.find(m=>m.id===r.methodId))}</option>)}</select></label></div>
     <div className={'bpb-body '+'with-rail'}><div className="bpb-plot"><div className="plot-key">{denseRun&&<span><i className="dense-key"/>Dense Baseline</span>}{(focusedRun?[focusedRun]:[]).map(r=><span key={r.id}><i style={{background:color(r.methodId)}}/>{chartName(methods.find(m=>m.id===r.methodId))}</span>)}<small>{metric==='core'?coreLabel+' ×100 · higher is better':bpbView==='delta'?'Δ BPB · below zero is better':'Bits / byte · lower is better'}</small></div><Chart runs={metric==='val'?bpbRuns:coreRuns} methods={methods} metric={metric} cursor={cursor} max={pairEnd} allRange={allRange} wide compact delta={metric==='val'&&bpbView==='delta'}/><div className="plot-caption"><span>Training step</span><span>{metric==='core'?'Markers are evaluations · connecting lines are visual guides':bpbView==='delta'?'Exact shared checkpoints':'Hover a curve for measured checkpoints'}</span></div></div>
      {<aside className="method-rail"><div className="rail-heading"><span>COMPARE A METHOD</span><small>{metric==='core'?'CORE':'BPB'}</small></div><div className="rail-options">{focusChoices.map(r=><button key={r.id} onClick={()=>setFocusId(r.id)} className={r.id===focusedRun?.id?'active':''} aria-pressed={r.id===focusedRun?.id}><i style={{background:color(r.methodId)}}/><span>{chartName(methods.find(m=>m.id===r.methodId))}</span><b>{fmt((latest(r[metric],cursor)?.value??NaN)*(metric==='core'?100:1),metric==='core'?2:4)}</b></button>)}{!focusChoices.length&&<p>No method records yet.</p>}</div></aside>}
     </div>
     </>}
     <div className="playback"><button className="play-button" onClick={()=>{if(cursor>=maxReplayStep)setCursor(allRange?0:8000);setPlaying(!playing);}} aria-label={playing?'Pause replay':'Play training replay'}>{playing?<Pause size={16}/>:<Play size={16}/>}</button><div className="playback-label"><b>{playing?'Replaying':'Training replay'}</b><span>step {num(cursor)}</span></div><input aria-label="Replay step" type="range" min={allRange?0:8000} max={maxReplayStep} value={cursor} onChange={e=>{setPlaying(false);setCursor(+e.target.value);}}/><button className="speed" onClick={()=>setSpeed(s=>s===1?2:s===2?4:1)}>{speed}×</button><button className="text-button" onClick={()=>{setPlaying(false);setCursor(maxReplayStep);}}>Latest <ArrowRight size={13}/></button></div>
     <div className="results-tools"><details className="series-filters"><summary>Experiments & range <span>{runs.length} shown</span></summary><div className="filter-options"><label className="checkbox"><input type="checkbox" checked={showAttempts} onChange={e=>setShowAttempts(e.target.checked)}/>All attempts</label><label className="checkbox"><input type="checkbox" checked={allRange} onChange={e=>setAllRange(e.target.checked)}/>Full training range</label><button className="text-button" onClick={()=>setSelected([])}>Reset selection</button></div><div className="legend">{availableRuns.map(r=><button key={r.id} onClick={()=>toggle(r.id)} className={selected.length&&!selected.includes(r.id)&&!selected.includes(r.methodId)?'muted':''}><i style={{background:color(r.methodId)}}/>{chartName(methods.find(m=>m.id===r.methodId))}{showAttempts&&<em className="attempt-name">{r.name}</em>}</button>)}</div></details><div className="benchmark-shortcuts"><span>22 benchmarks</span><button onClick={()=>{setBenchmarkView('pair');setBenchmarks(true);}}>Paired dots <ArrowUpRight size={14}/></button><button onClick={()=>{setBenchmarkView('matrix');setBenchmarks(true);}}>Model heatmap <ArrowUpRight size={14}/></button></div></div>
    </div>
    {bpbView!=='grid'&&bpbView!=='all'&&<div className="comparison-compute"><span>AVG TRAIN GFLOPs / INPUT TOKEN</span>{denseRun&&<div><label>Dense Baseline</label><ComputeValue run={denseRun} baseline={denseRun} cursor={cursor}/></div>}{focusedRun&&<div><label>{chartName(methods.find(m=>m.id===focusedRun.methodId))}</label><ComputeValue run={focusedRun} baseline={denseRun} cursor={cursor}/></div>}<span className="compute-unit-note">Training-path estimate</span></div>}
    <div className="results-bottomline"><span>Single seed · measured checkpoints only</span><button onClick={()=>setTab('leaderboard')}>Compare final rankings <ArrowRight size={14}/></button></div>
    {data.warning&&<p className="source-warning">{data.warning}</p>}
   </section>}
   {tab==='atlas'&&!moeTrack&&<section className="atlas compact-atlas" id="methods"><div className="directory-heading"><div><p className="eyebrow">05 / MODEL ATLAS</p><h2>Model atlas.<em>{cards.length} ways to spend one budget.</em></h2><p>Open a model to explore its architecture, paper and evidence. Hover a card to see it run.</p></div><label className="search"><Search size={16}/><input placeholder="Search models or mechanisms" value={query} onChange={e=>setQuery(e.target.value)}/></label></div><div className="model-directory">{cards.slice(activeAtlasPage*atlasSize,(activeAtlasPage+1)*atlasSize).map(m=><article className="directory-card" key={m.id} style={{'--family-color':FAMILY[m.family]?.color??'#526B85'} as any}><button className="directory-open" onClick={()=>setModel(m)}><span className="directory-meta"><span>{FAMILY[m.family]?.name??'Baseline'}</span><span>{pending(m)?'Results coming soon':data.runs.some(r=>r.methodId===m.id)?'Measured':'Awaiting results'}</span></span><h3>{chartName(m)}<ArrowUpRight size={16}/></h3><p>{m.tagline}</p><ArchitecturePreview method={m}/></button><div className="directory-bottom"><span>{m.params?((m.params/1e9).toFixed(2)+'B params'):'Params —'} · {m.blocks||'—'} blocks</span><button onClick={()=>pending(m)?setModel(m):compare(m)} aria-label={(pending(m)?'Open model card for ':'Explore ')+chartName(m)}>{pending(m)?'Model card':denseRun?'Compare':'Explore'} <ArrowRight size={14}/></button></div></article>)}</div><Pagination page={activeAtlasPage} total={cards.length} size={atlasSize} onChange={setAtlasPage} label="Models"/>{!cards.length&&<p className="empty-table">No matching models.</p>}</section>}
   {tab==='contribute'&&<section className="contribute-page" id="contribute">
     <div className="contribution-hero">
       <p className="eyebrow">06 / CONTRIBUTE</p>
       <h2>Contribute a benchmark result.</h2>
       <p>Choose the Dense 49.152B-token protocol or a MoE budget, then submit the audited run for that comparison.</p>
       <div>
         <a className="primary" href={docs('guides/submit-a-result/')}><BookOpen size={16}/> Dense submission guide</a>
         <a className="secondary" href={REPO_FILE+'moe/README.md#submitting-a-method'}>MoE submission guide <ArrowUpRight size={15}/></a>
         <a className="secondary" href={REPO_URL+'/tree/main/results'} target="_blank" rel="noreferrer"><Activity size={16}/> Browse results</a>
         <button className="secondary" onClick={()=>setTab('arena')}><Layers size={16}/> Enter the arena</button>
       </div>
     </div>
     <h3>Dense submissions</h3>
     <div className="submission-steps">{[['01','Train under the protocol','An admitted configuration: 49.152B tokens, the frozen batch, schedule and evaluations'],['02','Audit and export','nexttransformer.audit_run checks the run directory; nexttransformer.export_run writes the record'],['03','Open a pull request','results/runs/<model>.json with its audit, plus a model card for a new model'],['04','Review and publish','A maintainer reviews and merges; the site is rebuilt from main']].map(x=><div key={x[0]}><span>{x[0]}</span><b>{x[1]}</b><p>{x[2]}</p></div>)}</div>
     <ScalingContribute key={contributionCell} initialCell={contributionCell}/>
   </section>}
  </main><footer><a className="footer-brand" href="#">NextTransformer <span>·</span> a study of computation</a><div><a href={docs()}>Docs</a><a href={BLOG_URL}>Blog</a><a href={REPO_URL} target="_blank" rel="noreferrer">GitHub</a><button onClick={()=>setCommunity(true)}>Community</button>{moeTrack?<a href={docs('moe/protocol/')}>Protocol</a>:<button onClick={()=>setProtocol(true)}>Protocol</button>}<span>MIT License · single-seed results</span></div></footer>
  {benchmarks&&<div className="modal-overlay" onClick={()=>setBenchmarks(false)}><section className="info-modal benchmark-modal" role="dialog" aria-modal="true" aria-label="Individual CORE benchmarks" onClick={e=>e.stopPropagation()}><div className="benchmark-modal-heading"><div><p className="eyebrow">BEYOND THE AGGREGATE</p><h2>22 benchmarks. A closer look.</h2></div><button className="icon-button" aria-label="Close benchmarks" onClick={()=>setBenchmarks(false)}><X size={20}/></button></div><CoreBreakdown embedded initialView={benchmarkView} runs={availableRuns} methods={methods} baseline={denseRun} focusedId={focusedRun?.id} cursor={cursor} onFocus={id=>{setSelected([]);setFocusId(id);}} onShowAll={()=>{setFamily('');setSelected([]);setFocusId('');}}/></section></div>}
  {model&&<div className="modal-overlay" onClick={()=>setModel(null)}><section className="model-drawer" role="dialog" aria-modal="true" aria-label={chartName(model)} onClick={e=>e.stopPropagation()}><button className="close-button" aria-label="Close model card" onClick={()=>setModel(null)}><X size={20}/></button><p className="eyebrow">{FAMILY[model.family]?.name??'BASELINE'} / MODEL CARD</p><h2>{chartName(model)}</h2><p className="drawer-tagline">{model.tagline}</p><div className="drawer-diagram">{(model as any).figureUrl?<img className="uploaded-figure" src={(model as any).figureUrl} alt={chartName(model)+' architecture figure'}/>:<Diagram type={model.diagram} methodId={model.id.startsWith('community-')?'custom':model.id} nodes={(model as any).architecture?.nodes} loop={(model as any).architecture?.loop} large/>}<span>Mechanism illustration · see the model description for details</span></div><div className="model-stats"><div><span>PARAMETERS</span><b>{model.params?(model.params/1e9).toFixed(3)+'B':'Not supplied'}</b></div><div><span>PHYSICAL BLOCKS</span><b>{model.blocks||'Pending'}</b></div><div><span>AVG TRAIN GFLOPs / INPUT TOKEN</span><b>{modelCompute?modelCompute.averageGflopsPerInputToken.toFixed(6):'Not reported'}</b></div></div><ComputeDetails run={modelRun} baseline={denseRun} target={model.flops}/><p className="model-description">{model.description}</p><ul className="mechanisms">{model.mechanism.map((s,i)=><li key={i}><span>0{i+1}</span>{s}</li>)}</ul><div className="paper-box"><BookOpen size={18}/><div><span>Paper / original source</span>{model.paperUrl&&!model.paperUrl.startsWith(REPO_URL)?<a href={model.paperUrl} target="_blank" rel="noreferrer">{model.paperTitle}<ArrowUpRight size={14}/></a>:<strong>{model.paperTitle}</strong>}</div></div><p className="model-limitation">{model.limitations}</p><div className="drawer-actions"><button className="primary" disabled={pending(model)} onClick={()=>compare(model)}>{pending(model)?'Results coming soon':denseRun?'Compare with Dense':'Explore learning curves'} <ArrowRight size={15}/></button><button className="secondary" onClick={()=>compare(model,true)}>Compare with peers</button><button className="text-button" onClick={()=>saveFile(model.id+'-model-card.json',model)}>Model card <Download size={14}/></button></div><div className="drawer-meta"><span>{model.costModel?ledgerLabel(model.costModel):model.cohort==='native-v3'?'Original matrix-cost accounting':'See experiment accounting'}</span></div>{modelArena&&<button className="drawer-arena" onClick={()=>{setModel(null);setTab('arena');}}>Auto-research · {modelArena.researcher.involvement} {LEVELS[modelArena.researcher.involvement].name.toLowerCase()} · read how it was found in the arena <ArrowRight size={14}/></button>}</section></div>}
  {protocol&&<div className="modal-overlay" onClick={()=>setProtocol(false)}><section className="info-modal" role="dialog" aria-modal="true" aria-label="Benchmark protocol" onClick={e=>e.stopPropagation()}><button className="close-button" onClick={()=>setProtocol(false)} aria-label="Close protocol"><X size={20}/></button><p className="eyebrow">ABOUT THE BENCHMARK</p><h2>A common ground for different architectures.</h2><p>NextTransformer studies how recurrent depth, sparse connections and linear state change language-model learning. The Dense Baseline uses full causal attention in every layer. {denseRun?'It was calibrated and trained separately under the same budget, and every relative comparison uses it.':'Its results are pending.'} The historical SSSL model, three local-attention layers followed by a full causal layer, keeps its own results; they are never reused as Dense results.</p><div className="protocol-facts">{[['Training data','ClimbMix · shared train/validation split'],['Input budget','49.152 billion tokens'],['Context','2,048 tokens · BOS best-fit packing'],['Updates','46,875 · 1,048,576 tokens per update'],['Randomness','Single seed: 42'],['Validation','Periodic BPB at step 0, every 250 steps and the last step, plus independent Final BPB'],['CORE','22 tasks at 8k, 16k, 24k, 32k, 40k and 46,875'],['Optimization','Muon + AdamW · BF16'],['Compute target','4.672398 GFLOPs / input token for reference configurations'],['Capacity guardrails','dense-conservation-v1: lookup ≤ 704.6M · compute density ≥ 3.0 FLOPs/param · state ≤ 32 GiB · pre-checked by --formal']].map(([k,v])=><div key={k}><b>{k}</b><span>{v}</span></div>)}</div><h3>Reading the results</h3><p>Compare architectures by independent Final BPB (lower is better). The training curves use periodic validation. For downstream use, check weighted CORE-22 and the individual tasks. Each task keeps half its original weight plus half its fixed reliability weight. The leaderboard also offers historical equal-weight scores.</p><p>Reference configurations target the same average theoretical training cost. Actual run costs, implementation versions and available evaluations are retained with each experiment. Original runs and community submissions remain identifiable.</p><h3>Contributing</h3><p>Every entry is a file in the repository, added by a pull request that the maintainer reviews before merging. Architectures found by LLMs or auto-research agents enter through the Arena, under the same protocol, with a disclosure of how they were found.</p><p className="protocol-links"><a href={docs('protocol/overview/')}>Read the full protocol <ArrowUpRight size={14}/></a><a href={docs('getting-started/quick-start/')}>Quick start <ArrowUpRight size={14}/></a></p></section></div>}
  {inspect&&<div className="modal-overlay" onClick={()=>setInspect(null)}><section className="info-modal experiment-modal" role="dialog" aria-modal="true" aria-label="Experiment details" onClick={e=>e.stopPropagation()}><button className="close-button" onClick={()=>setInspect(null)} aria-label="Close experiment"><X size={20}/></button><p className="eyebrow">EXPERIMENT RECORD</p><h2>{chartName(methods.find(m=>m.id===inspect.methodId))||inspect.methodId}</h2><p className="experiment-subtitle">{inspect.source}</p>{inspect.comparisonNote&&<p role="note">{inspect.comparisonNote}</p>}<div className="model-stats"><div><span>RECORDED STEP</span><b>{num(inspect.step)}</b></div><div><span>VAL CHECKPOINTS</span><b>{inspect.val.length}</b></div><div><span>CORE CHECKPOINTS</span><b>{inspect.core.length}</b></div></div><p><b>Final BPB</b> {fmt(inspect.finalBpb,6)} · <b>{coreLabel}</b> {fmt((inspect.core.find(p=>p.step===46875)?.value??NaN)*100,3)}</p><div className="charts-grid">{(['val','core']as const).map(metric=><div key={metric}><h3>{metric==='val'?'Periodic BPB':coreLabel+' ×100'}</h3><Chart runs={[inspect]} methods={methods} metric={metric} cursor={46875}/></div>)}</div><div className="experiment-compute"><span>AVG TRAIN GFLOPs / INPUT TOKEN</span><ComputeValue run={inspect} baseline={denseRun}/></div><ComputeDetails run={inspect} baseline={denseRun}/><h3>Configuration and provenance</h3><div className="protocol-facts"><div><b>Protocol</b><span>{protocolLabel(inspect.protocol)}</span></div><div><b>Source version</b><span>{String((inspect as any).proof?.src_head||(inspect as any).proof?.source_snapshot_sha256||'Original native implementation').slice(0,12)}</span></div><div><b>Recorded cost</b><span>{(inspect as any).proof?.cost_proof_gflops_per_token?fmt((inspect as any).proof.cost_proof_gflops_per_token,6)+' GFLOPs / token':'See original cost definition'}</span></div><div><b>Record status</b><span>{inspect.status==='finished'?'Training complete':'Partial training records'} · {(inspect as any).reportedAudit??'Original study'}</span></div></div><p>The original run records periodic validation, the independent final pass when available and equal-weight CORE. The site computes weighted CORE from the recorded task scores.</p><button className="primary" onClick={()=>saveFile(inspect.methodId+'-experiment.json',originalRecord)}><Download size={16}/> Download original measurements</button></section></div>}
  {community&&<Community onClose={()=>setCommunity(false)}/>}
  {notice&&<div className="toast" role="status"><CheckCircle2 size={17}/>{notice}</div>}
 </div>;
}

