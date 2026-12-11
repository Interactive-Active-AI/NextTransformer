import { memo, useState } from 'react';
import { Activity, ArrowDownToLine, ArrowUpRight, BookOpen, Check, CircleDashed, Layers3 } from 'lucide-react';
import { docs, REPO_FILE, REPO_URL } from './lib/links';
import { publishedT3, publishedT4, t3Controls, t4Controls } from './lib/results';
import { budget, t3, t4, tiers } from './lib/scaling';
import type { Cell, Family, Hardware, Tier, TierSpec } from './lib/scaling';
import { claimableCells } from './lib/scaling-progress';
import './scaling.css';

const colors: Record<string,string> = {dense:'#536e88',moe:'#967752','kda-dsa':'#7c6693',looped:'#a26c76'};
const configUrls: Record<Tier, string> = {
  T3: new URL('../../configs/scaling/t3.json', import.meta.url).href,
  T4: new URL('../../configs/scaling/t4.json', import.meta.url).href,
};
const number = (value:number,digits=0) => value.toLocaleString('en-US',{minimumFractionDigits:digits,maximumFractionDigits:digits});

function Tradeoff({spec,family,cell,onPick}:{spec:TierSpec;family:Family;cell:Cell;onPick:(depth:number)=>void}) {
  const cells=spec.cells.filter(c=>c.family===family.id);
  const points=cells.filter(c=>c.estimatedTokens!==null);
  const minL=spec.depths[0], span=Math.max(1, spec.depths[spec.depths.length-1]-minL);
  const x=(depth:number)=>25+((depth-minL)/span)*250;
  const maxB=spec.tier==='T4'?120:70;
  const ticks=spec.tier==='T4'?[15,40,100]:[10,25,60];
  const y=(tokens:number)=>85-65*Math.log(tokens/7e9)/Math.log(maxB/7);
  return <div className="ts-figure">
    <div className="ts-fig-top"><span>{points.length?'Training tokens by depth':'Mixer composition by depth'}</span><small>{points.length?(spec.tier==='T4'&&family.id!=='dense'?'Proven budget':'Planning estimate'):'Layers per model'}</small></div>
    {points.length ? <svg viewBox="0 0 310 115" role="img" aria-label="Training tokens decline with depth at the fixed compute budget.">
      {ticks.map(b=><g key={b}><line x1="24" x2="280" y1={y(b*1e9)} y2={y(b*1e9)} className="ts-gridline"/><text x="287" y={y(b*1e9)+3}>{b}B</text></g>)}
      <polyline points={points.map(c=>x(c.layers)+','+y(c.estimatedTokens!)).join(' ')} fill="none" stroke={colors[family.id]} strokeWidth="2"/>
      {points.map(c=><g key={c.id}><circle cx={x(c.layers)} cy={y(c.estimatedTokens!)} r={cell.id===c.id?5:3.5} fill={cell.id===c.id?colors[family.id]:'white'} stroke={colors[family.id]} strokeWidth="2"/><text x={x(c.layers)} y="107" textAnchor="middle">L{c.layers}</text></g>)}
    </svg>:<div className="ts-mix">{cells.map(c=><button key={c.id} onClick={()=>onPick(c.layers)} aria-pressed={c.id===cell.id}><b>L{c.layers}</b><span>{Array.from({length:c.layers/4},(_,i)=><i key={i}/>)}</span><small>{c.kdaLayers} + {c.dsaLayers}</small></button>)}</div>}
  </div>;
}

function Scaling() {
  const [tier,setTier]=useState<Tier>('T3');
  const [hardware,setHardware]=useState<Hardware>('H200');
  const [unit,setUnit]=useState<'days'|'hours'>('days');
  const [scenario,setScenario]=useState(1);
  const [activeFamily,setFamily]=useState('dense');
  const [depth,setDepth]=useState(20);
  const spec: TierSpec = tiers[tier];
  const published = tier === 'T4' ? publishedT4 : publishedT3;
  const controlMap = tier === 'T4' ? t4Controls : t3Controls;
  const pickTier=(next:Tier)=>{
    setTier(next);
    if (!tiers[next].depths.includes(depth)) setDepth(next==='T4'?28:20);
  };
  const effectiveDepth = spec.depths.includes(depth) ? depth : spec.depths[0];
  const family=spec.families.find(f=>f.id===activeFamily)!;
  const cell=spec.cells.find(c=>c.family===activeFamily&&c.layers===effectiveDepth)!;
  const counts=(f:Family)=>spec.cells.filter(c=>c.family===f.id).length;
  const perRun=(f:Family)=>budget(f,hardware,scenario,spec)[unit];
  const max=Math.max(...spec.families.map(perRun));
  const total=spec.families.reduce((a,f)=>a+perRun(f)*counts(f),0);
  const quantity=(v:number)=>number(v,unit==='days'?1:0);
  const unitText=unit==='days'?'node-days':'GPU-hours';
  const measured=published.get(cell.id);
  const controls=controlMap.get(cell.id)??[];
  const tokens=cell.estimatedTokens===null?'Pending proof':number(cell.estimatedTokens/1e9,2)+'B';
  const blocked=family.claimBlockedBy;
  const note=cell.estimatedTokens===null
    ? 'The dense burn-in and sparse phase need separate cost proofs.'
    : blocked
      ? `Claims open after ${blocked} is resolved.`
      : measured&&measured.id!==cell.id
        ? `Four-pass Looped R4 record matched to the ${tier} compute budget; token and update counts match the planning ledger.`
        : tier==='T4'&&family.id==='kda-dsa'
          ? 'Updates and tokens are fixed by the two-stage (burn-in + sparse) T4 operator cost proofs.'
          : tier==='T4'&&family.id==='moe'
            ? 'Updates and tokens follow the Vanilla MoE T4 operator cost proof.'
            : 'Token and update counts use the planning ledger, rounded to whole updates.';
  const loops=measured?.model?.loops??cell.loops??(cell.preLayers!==undefined?2:undefined);
  const pre=measured?.model?.preLayers??cell.preLayers;
  const core=measured?.model?.coreLayers??cell.coreLayers;
  const post=measured?.model?.postLayers??cell.postLayers;
  const shape=pre!==undefined&&core!==undefined&&post!==undefined&&loops!==undefined?pre+' + '+core+' × '+loops+' + '+post:cell.kdaLayers!==undefined?cell.kdaLayers+' KDA + '+cell.dsaLayers+' DSA':cell.expertWidth!==undefined?'256 / 8 / 1':'4 × width';
  const shapeLabel=pre!==undefined?(loops===4?'Prelude / core / coda (R4)':'Prelude / core / coda'):cell.kdaLayers!==undefined?'Mixer layers':cell.expertWidth!==undefined?'Routed / selected / shared':'FFN expansion';
  const t4ClaimableCount=claimableCells(publishedT4, t4).length;
  const roadmap: [string, string, string, boolean][] = [
    ['T3','Size sweep',`${publishedT3.size} / ${t3.cells.length} published`,true],
    ['T4','Refine the fit',publishedT4.size?`${publishedT4.size} / ${t4.cells.length} published · Open`:'Open',true],
    ['T5','Check the forecast','Planned',false],
    ['C200','Final blind test','Held out',false],
  ];
  return <section className="t3-study" id="scaling" aria-labelledby="ts-title">
    <header className="ts-hero">
      <div><div className="ts-eyeline"><i/>Scaling study <span>/</span> 2K pretraining</div><h1 id="ts-title">Scaling at fixed compute<span>.</span></h1>
        <p>How should each architecture divide one training budget between model size and tokens?</p>
        <div className="ts-facts"><span><b>2,048</b> context</span><span><b>42</b> seed</span><span><b>4</b> families</span></div></div>
      <div className="ts-anchor"><div><Layers3 size={18}/><span>{tier} budget per run</span></div><strong>{tier==='T4'?'2.3 × ':''}10<sup>20</sup> <small>FLOPs</small></strong><p>One compute target across {spec.cells.length} planned runs.</p></div>
    </header>
    <ol className="ts-road" aria-label="Research stages">{roadmap.map(([id,title,status,selectable])=><li key={id} className={id===tier?'current':selectable?'open':''}>
      {selectable
        ? <button type="button" className="ts-road-btn" aria-pressed={id===tier} onClick={()=>pickTier(id as Tier)}><div><b>{id}</b> <small>{status}</small></div><span>{title}</span></button>
        : <><div><b>{id}</b> <small>{status}</small></div><span>{title}</span></>}
    </li>)}</ol>
    <div className="ts-progress" aria-label="Public study progress">
      <span><Check size={14}/> {spec.cells.length} {tier} designs available</span>
      <span>{published.size} / {spec.cells.length} {tier} results published</span>
      {tier==='T3'
        ? <button type="button" className="ts-inline-link" onClick={()=>pickTier('T4')}>T4 open ({t4ClaimableCount} claimable) →</button>
        : <a href="#contribute">{t4ClaimableCount} T4 cells open to claim <ArrowUpRight size={12}/></a>}
      <a href={REPO_FILE+'results/scaling/runs/dense_200b.json'} target="_blank" rel="noreferrer">Completed 4K reference <ArrowUpRight size={12}/></a>
    </div>
    <section className="ts-sweep" aria-labelledby="ts-sweep-title">
      <div className="ts-section-heading"><div><h2 id="ts-sweep-title">{tier} budget by family</h2><p>Each family spans {spec.depths.slice(0,-1).join(', ')} and {spec.depths[spec.depths.length-1]} layers. Select a row to inspect its design.</p></div><a href={docs('scaling/protocol/')}><BookOpen size={15}/> Protocol <ArrowUpRight size={13}/></a></div>
      <div className="ts-toolbar">
        <div className="ts-control"><span>Stage</span><div role="group" aria-label="Study stage">{(['T3','T4'] as const).map(s=><button aria-pressed={s===tier} key={s} onClick={()=>pickTier(s)}>{s}</button>)}</div></div>
        <div className="ts-control"><span>Hardware</span><div role="group" aria-label="Hardware">{(['A100','H200'] as const).map(g=><button aria-pressed={g===hardware} key={g} onClick={()=>setHardware(g)}>{g}</button>)}</div></div>
        <div className="ts-control"><span>Unit</span><div role="group" aria-label="Budget unit">{(['days','hours'] as const).map(u=><button aria-pressed={u===unit} key={u} onClick={()=>setUnit(u)}>{u==='days'?'8-GPU days':'GPU-hours'}</button>)}</div></div>
        <label className="ts-scenario">Throughput <select value={scenario} onChange={e=>setScenario(Number(e.target.value))}><option value={0}>Lower</option><option value={1}>Central</option><option value={2}>Higher</option></select></label>
      </div>
      <div className="ts-main-grid">
        <div className="ts-cost"><div className="ts-cost-label"><span>Architecture family</span><span>Per run</span><span>{spec.depths.length===3?'Three runs':'Four runs'}</span></div>
          {spec.families.map(f=><button key={f.id} className="ts-row" aria-pressed={activeFamily===f.id} onClick={()=>setFamily(f.id)}>
            <span className="ts-row-name"><i style={{background:colors[f.id]}}/>{f.name}{f.claimBlockedBy&&<small className="ts-badge">awaiting {f.claimBlockedBy}</small>}</span><span className="ts-row-value">{quantity(perRun(f))}</span>
            <span className="ts-bar-value">{quantity(perRun(f)*counts(f))}<i><em style={{width:(perRun(f)/max*100)+'%',background:colors[f.id]}}/></i></span>
          </button>)}
          <div className="ts-total"><span>{tier} total <small>{spec.cells.length} planned runs</small></span><b>{quantity(total)} <small>{unitText}</small></b></div>
          <p className="ts-fine">Estimates include 15% operating overhead. One node-day is eight {hardware} GPUs for 24 hours. Pilots are budgeted separately.</p>
        </div>
        <aside className="ts-inspect" aria-live="polite">
          <div className="ts-inspect-heading"><div><small>{tier} configuration</small><h3>{family.name}</h3></div><a href={configUrls[tier]} download={tier.toLowerCase()+'.json'} aria-label={'Download the public '+tier+' configuration'}><ArrowDownToLine size={17}/></a></div>
          <div className="ts-depth" role="group" aria-label="Execution depth">{spec.depths.map(l=><button key={l} onClick={()=>setDepth(l)} aria-pressed={l===effectiveDepth}>L{l}</button>)}</div>
          <Tradeoff spec={spec} family={family} cell={cell} onPick={setDepth}/>
          <dl className="ts-values">{[['Width / heads',number(cell.width)+' / '+cell.heads],[shapeLabel,shape],['Training tokens',tokens],['Updates',cell.estimatedUpdates===null?'Pending proof':number(cell.estimatedUpdates)]].map(([k,v])=><div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>
          <p className="ts-note">{note}</p>
          {measured&&<div className="ts-measured"><small>{measured.id===cell.id?'Measured at the endpoint':'Measured at the endpoint · Looped R4 (4-pass)'}</small>
            <dl className="ts-values">{[['Final validation BPB',number(measured.finalBpb!.val,4)],['CORE-22',number(measured.finalCore!.value,4)]].map(([k,v])=><div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>
            {controls.length>0&&<div className="ts-controls"><small>Matched R4 control</small>{controls.map(ctrl=>{
              const label=ctrl.id.endsWith('-shell')&&ctrl.model?.preLayers!==undefined
                ? `Shell layout (${ctrl.model.preLayers} + ${ctrl.model.coreLayers} × ${ctrl.model.loops} + ${ctrl.model.postLayers})`
                : ctrl.id.endsWith('-embed')
                  ? 'Embedding input skip'
                  : ctrl.model?.preLayers!==undefined
                    ? `Thin-shell (${ctrl.model.preLayers} + ${ctrl.model.coreLayers} × ${ctrl.model.loops} + ${ctrl.model.postLayers})`
                    : ctrl.name??ctrl.id;
              return <div className="ts-control-row" key={ctrl.id}><a href={REPO_FILE+'results/scaling/runs/'+ctrl.id+'.json'} target="_blank" rel="noreferrer">{label} ↗</a><b>BPB {number(ctrl.finalBpb!.val,4)} · CORE {number(ctrl.finalCore!.value,4)}</b></div>;
            })}</div>}
          </div>}
          <div className="ts-cell-status"><span>{measured
            ? <a href={REPO_FILE+'results/scaling/runs/'+measured.id+'.json'} target="_blank" rel="noreferrer">{measured.id===cell.id?'Published result ↗':'Published R4 result ↗'}</a>
            : blocked
              ? <a href={REPO_URL+'/issues/'+blocked.slice(1)} target="_blank" rel="noreferrer">Awaiting {blocked} ↗</a>
              : 'Formal result pending'}</span>
            <a href={measured||blocked?'#contribute':'#contribute?cell='+encodeURIComponent(cell.id)}>{measured?'Contribute to an open cell':blocked?'View open cells':'Contribute to '+cell.id} <ArrowUpRight size={12}/></a></div>
        </aside>
      </div>
    </section>
    <section className="ts-method"><div className="ts-section-heading"><div><h2>Reading the study</h2><p>Designs share ClimbMix, the tokenizer, seed and evaluation. Each family changes one size variable.</p></div></div>
      <div className="ts-notes"><article><Activity size={18}/><h3>Find the fit</h3><p>Use final validation BPB across T3 and T4 to select size and token count. Track CORE-22 as a downstream check.</p></article><article><CircleDashed size={18}/><h3>Forecast before training</h3><p>Publish the T5 predictions, score them, then include those observations in the final fit.</p></article><article><Check size={18}/><h3>Hold out C200</h3><p>Freeze forecasts across all four families before the final test. The historical 4K Dense run supplies the compute reference.</p></article></div>
      <details><summary>Recipe, budget assumptions and participation</summary><p>{family.description} The selected configuration uses a {cell.ffnWidth.toLocaleString('en-US')}-wide dense FFN{cell.expertWidth===undefined?' in every layer':' in its first layer, then routes each token to eight of 256 experts of width '+cell.expertWidth.toLocaleString('en-US')+' plus one shared expert'}. Model width is 64 × execution depth. All families omit value embeddings.</p>
        <p>For {family.name} the {hardware} planning rates are {family.effectiveTflops[spec.hardware.indexOf(hardware)].join(' / ')} effective TFLOP/s per device (lower / central / higher). These are estimates pending measurements. The published configurations are planning specifications; a run requires a matching trainer and cost proof.</p>
        <a href={docs('scaling/contribute/')}>Contribution guide <ArrowUpRight size={13}/></a></details>
    </section>
  </section>;
}

export default memo(Scaling);
