import {useEffect, useRef, useState} from 'react';
import {ArrowDown, ArrowUpRight, BookOpen, Pause, Play} from 'lucide-react';
import {asset, docs, FLASH_POST_URL, REPO_FILE} from './lib/links';
import {batches, comparisons, difference, profiles, sources, type Metric, type Profile} from './lib/flash-residuals';
import ResidualCatalog from './flash-residuals-catalog';
import './flash-residuals.css';

const library = REPO_FILE + 'flash_residuals/';
const guide = docs('guides/flash-residuals/');
const submissions = docs('guides/flash-residuals-submissions/');
const example = comparisons('sm80').find(row => row.name === 'mHC')!;

function Film() {
  const player = useRef<HTMLVideoElement>(null);
  const [started, setStarted] = useState(false);
  const [failed, setFailed] = useState(false);
  function start() {
    const film = player.current;
    if (!film) return;
    setStarted(true);
    film.focus();
    void film.play().catch(() => setFailed(Boolean(film.error)));
  }

  return <figure className="fr-film">
    <div className="fr-screen">
      <video ref={player} controls={started} playsInline preload="none" tabIndex={started ? 0 : -1}
        aria-label="How Flash Residuals works" poster={asset('flash-residuals/poster.webp')}
        src={asset('flash-residuals/film.mp4?v=b96f5876f4')} onError={() => setFailed(true)}>
        <track kind="subtitles" label="English" srcLang="en" src={asset('flash-residuals/en.vtt?v=693d7a3383')}/>
        <track kind="subtitles" label="中文" srcLang="zh" src={asset('flash-residuals/zh.vtt?v=c4bbc0d016')}/>
      </video>
      {!started && <button className="fr-play" onClick={start} aria-label="Play the Flash Residuals film">
        <span><Play size={16} fill="currentColor"/> Play film</span>
      </button>}
    </div>
    <figcaption>{failed ? <a href={FLASH_POST_URL}>Video unavailable. Read the article <ArrowUpRight size={14}/></a>
      : <><span>Watch Flash Residuals · 2:20</span><span>Subtitles · EN / ZH</span></>}</figcaption>
  </figure>;
}

const stages = [
  {name: 'Read', text: 'Combine four streams into a single input for the attention layer. The fast path normalizes it in the same kernel.'},
  {name: 'Mix', text: 'Each output stream gets a different blend of the inputs. The fast path waits until the attention output is ready to compute this blend.'},
  {name: 'Write', text: 'Add a share of the attention output to each blend. Combining mix and write avoids storing the entire mixed state and reading it back.'},
];
const input = [0.6, 0.2, 0.8, 0.4];
const read = [0.5, 0.25, 0.15, 0.1];
const mix = [0.55, 0.2, 0.15, 0.1];
const write = [0.7, 0.4, 0.2, 0.5];
const update = 0.3;
const weighted = (weights: number[]) => weights.reduce((sum, w, i) => sum + w * input[i], 0);
const coefficient = (out: number, i: number) => mix[(i - out + 4) % 4];
const blend = (out: number) => weighted(input.map((_, i) => coefficient(out, i)));
const y = (i: number) => 96 + 48 * i;
const fixed = (v: number) => v.toFixed(2);

function StreamDiagram({stage, output}: {stage: number; output: number}) {
  return <svg className="fr-diagram" viewBox="0 0 560 282" role="img"
    aria-label="Four inputs feed one attention layer. Each stream mixes the inputs and receives part of the attention output.">
    <g className={'fr-path fr-read' + (stage === 0 ? ' fr-lit' : '')}>
      {input.map((_, i) => <path key={i} d={'M 64 ' + y(i) + ' C 145 ' + y(i) + ' 105 36 202 36'} strokeWidth={2 + 7 * read[i]}/>)}
    </g>
    <g className="fr-node-labels"><text x="34" y="49">Inputs</text><text x="526" y="49">Outputs</text></g>
    <g className="fr-layer">
      <rect x="201" y="10" width="158" height="52" rx="26"/>
      <text x="280" y="43">Attention</text>
    </g>
    <g className={'fr-path fr-mix' + (stage === 1 ? ' fr-lit' : '')}>
      {input.map((_, i) => input.map((_, j) =>
        <path key={i * 4 + j} className={output !== j ? 'fr-faint' : ''}
          d={'M 64 ' + y(i) + ' H 155 C 240 ' + y(i) + ' 274 ' + y(j) + ' 366 ' + y(j) + ' H 438'}
          strokeWidth={1.5 + coefficient(j, i) * 8}/>
      ))}
    </g>
    <g className={'fr-path fr-write' + (stage === 2 ? ' fr-lit' : '')}>
      {input.map((_, j) => <g key={j} className={output !== j ? 'fr-faint' : ''}>
        <path d={'M 358 36 C 417 36 388 ' + y(j) + ' 439 ' + y(j)} strokeWidth={2 + 5 * write[j]}/>
        <path d={'M 458 ' + y(j) + ' H 496'} strokeWidth={4}/>
      </g>)}
    </g>
    {input.map((value, i) => <g key={i} transform={'translate(0 ' + y(i) + ')'}>
      <rect className="fr-in" x="2" y="-19" width="64" height="38" rx="11"/>
      <text x="34" y="7">{fixed(value)}</text>
      <g className={i === output ? 'fr-selected' : ''}>
        <circle cx="447" r="14"/>
        <path d="M441 0h12 M447 -6v12" strokeWidth="2" stroke="currentColor"/>
        <rect x="494" y="-19" width="64" height="38" rx="11"/>
        <text x="526" y="7">{fixed(blend(i) + write[i] * update)}</text>
      </g>
    </g>)}
  </svg>;
}

function Walkthrough() {
  const [stage, setStage] = useState(0);
  const [output, setOutput] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [visible, setVisible] = useState(false);
  const figure = useRef<HTMLElement>(null);
  useEffect(() => {
    const motion = window.matchMedia('(prefers-reduced-motion: reduce)');
    function updateMotion() { setPlaying(!motion.matches); }
    updateMotion();
    motion.addEventListener('change', updateMotion);
    const observer = new IntersectionObserver(([entry]) => setVisible(entry.isIntersecting));
    if (figure.current) observer.observe(figure.current);
    return () => {
      observer.disconnect();
      motion.removeEventListener('change', updateMotion);
    };
  }, []);
  useEffect(() => {
    if (!playing || !visible) return;
    const timer = window.setInterval(() => setStage(i => (i + 1) % stages.length), 5200);
    return () => window.clearInterval(timer);
  }, [playing, visible]);

  const weights = stage === 0 ? read : input.map((_, i) => coefficient(output, i));
  return <section className="fr-section fr-walk" aria-labelledby="fr-walk-title">
    <div>
      <p className="eyebrow">02 &nbsp; / &nbsp; AN EXAMPLE WITH mHC</p>
      <h2 id="fr-walk-title">How mHC uses four streams</h2>
      <p>A standard residual connection adds a layer’s output to its input. Manifold-constrained hyper-connections (mHC) carry several streams instead.</p>
      <div className="fr-steps" role="group" aria-label="Explore the three operations">
        {stages.map((s, i) => <button key={s.name} aria-pressed={stage === i}
          onClick={() => {setPlaying(false); setStage(i);}}>{s.name}</button>)}
        <button aria-label={playing ? 'Pause walkthrough' : 'Play walkthrough'}
          onClick={() => setPlaying(p => !p)}>{playing ? <Pause size={16}/> : <Play size={16}/>}</button>
      </div>
      <div className="fr-explanation">
        {stages.map((s, i) => <p key={s.name} aria-hidden={stage !== i}>{s.text}</p>)}
      </div>
    </div>
    <figure ref={figure} className={'fr-plot' + (playing && visible ? ' fr-running' : '')}>
      <div className="fr-streams" role="group" aria-label="Trace one output stream">
        <span>Trace output</span>
        {input.map((_, i) => <button key={i} aria-label={'Output stream ' + (i + 1)} aria-pressed={output === i}
          onClick={() => {setOutput(i); setPlaying(false); if (!stage) setStage(1);}}>{i + 1}</button>)}
      </div>
      <StreamDiagram stage={stage} output={output}/>
      <figcaption>
        <b>{stage === 0 ? 'Read weights' : stage === 1 ? 'Mix weights' : 'Write to stream ' + (output + 1)}</b>
        <span>{stage < 2 ? weights.map(n => Math.round(n * 100) + '%').join('  ·  ') + '  →  ' +
          fixed(stage === 0 ? weighted(read) : blend(output)) :
          fixed(blend(output)) + ' + ' + fixed(write[output]) + ' × ' + fixed(update) + ' = ' + fixed(blend(output) + write[output] * update)}</span>
      </figcaption>
      <p>Illustrative values for one channel. Assume the attention output is 0.30.</p>
    </figure>
  </section>;
}

function Measurements() {
  const [profile, setProfile] = useState<Profile>('sm80');
  const [batch, setBatch] = useState(8);
  const [method, setMethod] = useState('mHC');
  const [metric, setMetric] = useState<Metric>('time');
  const options = comparisons(profile, batch);
  const row = options.find(option => option.name === method) ?? options[0];
  const single = profile === 'single';
  const time = metric === 'time';
  const unit = time ? 'ms' : 'GiB';
  const point = difference(row, metric);
  const series = [{label: 'Reference', value: row.reference}, ...row.variants];
  const max = Math.max(...series.map(({value}) => value?.[metric] ?? 0));
  const selected = row.variants.at(-1)!;
  const name = selected.label.toLowerCase();
  const caption = !row.reference || !selected.value || point === null
    ? 'The reference ran out of memory, so we cannot compare the two runs.'
    : time
      ? 'The ' + name + ' step took ' + fixed(row.reference.time - selected.value.time) + ' ms less than the reference.'
      : 'The ' + name + ' run used ' + (100 * point / row.reference.memory).toFixed(1) + '% less peak memory per GPU.';
  return <section className="fr-section fr-measurements" aria-labelledby="fr-results">
    <p className="eyebrow">03 &nbsp; / &nbsp; PUBLISHED MEASUREMENTS</p>
    <h2 tabIndex={-1} id="fr-results">What changes in a training step?</h2>
    <p>Compare implementations of the same architecture. Each timing includes the forward pass, backward pass and optimizer update.</p>
    <div className="fr-panel">
      <div className="fr-toolbar">
        <div className="fr-profiles" role="group" aria-label="Benchmark setup">
          {(Object.keys(profiles) as Profile[]).map(id =>
            <button key={id} aria-pressed={id === profile} onClick={() => {
              setProfile(id);
              if (!comparisons(id, batch).some(option => option.name === method)) setMethod('mHC');
            }}>{profiles[id]}</button>)}
        </div>
        <label>{profile === 'sm80' ? 'Configuration' : 'Method'}<select value={method} onChange={e => setMethod(e.target.value)}>
          {options.map(option => <option key={option.name} value={option.name}>
            {option.name.replace('Single-Pass · ', 'SP · ').replace(' · Muon + AdamW', ' · Muon')}
          </option>)}
        </select></label>
        {single && <label>Batch<select value={batch} onChange={e => setBatch(Number(e.target.value))}>
          {batches.map(size => <option key={size}>{size}</option>)}
        </select></label>}
      </div>
      <div className="fr-chart">
        <div className="fr-summary" aria-live="polite">
          <span>{row.name} · {single ? 'Batch ' : 'Microbatch '}{row.batch}</span>
          <strong>{point === null ? 'OOM' : fixed(point) + (time ? '×' : ' GiB')}</strong>
          <p>{caption}</p>
        </div>
        <div>
          <div className="fr-toggle" role="group" aria-label="Measurement">
            <button aria-pressed={time} onClick={() => setMetric('time')}>Step time</button>
            <button aria-pressed={!time} onClick={() => setMetric('memory')}>Peak memory</button>
          </div>
          {series.map(({label, value}) => <div key={label} className="fr-bar">
            <div><span>{label}</span><b>{value ? fixed(value[metric]) + ' ' + unit : 'Out of memory'}</b></div>
            <div className="fr-rail" aria-hidden="true">
              {value && <div className={'fr-fill fr-' + label.toLowerCase()} style={{width: value[metric] / max * 100 + '%'}}/>}
            </div>
          </div>)}
        </div>
      </div>
      <div className="fr-notes">
        <p>{profile === 'sm80' ?
          'One 80 GB SM80 GPU. Standalone mHC and iHC use AdamW and 1,024 tokens per sequence. Dense uses 2,048 and MoE uses 4,096. Dense Single-Pass mHC (SP) uses fuse_update_read or fuse_all. The Muon configurations also use AdamW.' :
          single ? 'One 80 GB SM90 GPU. The standalone model has 23 layers, width 1,536 and a 2,048-token context. Mean of six steps after three warmups. Peak memory includes warmup.' :
          'Eight 80 GB SM80 GPUs. ' + (profile === 'dense' ? 'Dense training with a 2,048-token context and a short test schedule.' :
          'MoE training at width 768 with a 4,096-token context.') + ' Each update covers 262,144 tokens. Two alternating rounds of 10 warmups and 30 timed steps per implementation.'}</p>
        <a href={library + 'benchmarks/measurements/' + sources[profile]}>Raw data <ArrowUpRight size={15}/></a>
      </div>
    </div>
    <p className="fr-context">{profile === 'sm80' ? <>
      <strong>All 23 training checks passed.</strong> In 22 pairs, Fast and the reference matched on loss and global gradient norm at every step. Each model updated its own weights for 50 steps.{' '}
      <a href={FLASH_POST_URL + '#training'}>Compare the curves</a> · <a href={library + 'benchmarks/reports/sm80.md#3-numerical-scope'}>Test settings</a>
    </> : 'This December 2026 study uses a separate training setup. Compare runs within the same profile and batch size.'}</p>
    <aside className="fr-scale-note">
      <div>
        <h3>How far can you scale the model?</h3>
        <p>Two separate tests used batches of four 2,048-token sequences. Each comparison uses the same method and GPU within that test.</p>
        <a href={FLASH_POST_URL + '#scaling'}>Explore the full sweeps <ArrowUpRight size={15}/></a>
      </div>
      <div>
        <a href={library + 'benchmarks/measurements/depth.json'}>48 layers · width 1,536 <ArrowUpRight size={15}/></a>
        <p>On one SM80 GPU, a SimpleHC step went from 703.76 to 539.48 ms. Peak memory fell from 58.89 to 50.89 GiB.</p>
      </div>
      <div>
        <a href={library + 'benchmarks/measurements/ihc_hidden_sm90.json'}>23 layers · width 3,072 <ArrowUpRight size={15}/></a>
        <p>On one SM90 GPU, the iHC reference ran out of memory. The optimized version fit at 73.66 GiB and took 351.46 ms per step.</p>
      </div>
    </aside>
  </section>;
}

function Integration() {
  return <section className="fr-section fr-extend" aria-labelledby="fr-use">
    <div>
      <p className="eyebrow">04 &nbsp; / &nbsp; USING THE LIBRARY</p>
      <h2 id="fr-use">Try it in your model</h2>
      <p>The standalone package works without NextTransformer. Run a PyTorch reference on CPU or GPU, then check the fused implementation on supported CUDA inputs. Compare outputs and gradients before timing a full step.</p>
      <p>NextTransformer keeps speedups off by default. Its Dense and MoE trainers use <code>--speedups</code> to select implementations. Formal runs allow only supported exact options. Fast modes are for research and can change numerical results.</p>
      <a href={guide}>Training modes and commands <ArrowUpRight size={15}/></a>
      <div className="fr-submission">
        <h3>Submit an operator</h3>
        <p>Start with a PyTorch reference and tests for outputs and gradients. For a fused path, document supported inputs and pair each timing with its reference. A library contribution needs no full model training run.</p>
        <a href={submissions}>Submission guide <ArrowUpRight size={15}/></a>
        <a href={library + 'CONTRIBUTING.md#4-open-the-pull-request'}>PR checklist <ArrowUpRight size={15}/></a>
      </div>
    </div>
    <div className="fr-example">
      <b>One call for a residual update and RMSNorm</b>
      <pre><code>{'import torch\nfrom flash_residuals.ops.base import add_norm\n\nx = torch.randn(2, 16, 512)\nupdate = torch.randn_like(x)\nstate, h = add_norm(x, update)\n'}<span># state is the sum. h is its normalized copy.</span></code></pre>
      <p>You can test a new connection without editing the trainer. The example plugins show how to register Gated Residual and Single-Pass mHC, then compare your implementation with the reference.</p>
      <a href={library + 'README.md#quick-usage'}>Module examples <ArrowUpRight size={15}/></a>
      <a href={library + 'examples/plugins/README.md'}>Plugin examples <ArrowUpRight size={15}/></a>
    </div>
  </section>;
}

export default function FlashResiduals() {
  useEffect(() => {
    const previous = document.title;
    document.title = 'Flash Residuals · NextTransformer';
    return () => { document.title = previous; };
  }, []);
  return <article className="fr-page">
    <section className="fr-intro">
      <div>
        <p className="eyebrow">PYTORCH &nbsp; / &nbsp; TRITON &nbsp; / &nbsp; CUDA</p>
        <h1>Flash <em>Residuals</em></h1>
        <p>Try 20 residual designs or build your own with 37 groups of operators and tools. On one 80 GB SM80 GPU, Fast cut step time and peak memory in all nine training configurations we timed.</p>
        <div className="fr-actions">
          <a href={guide}><BookOpen size={17}/> <span className="fr-long">Get started</span><span className="fr-short">Docs</span></a>
          <a href={FLASH_POST_URL}><span className="fr-long">Read the article</span><span className="fr-short">Article</span> <ArrowUpRight size={15}/></a>
          <a href={library + 'README.md'}>Source <ArrowUpRight size={15}/></a>
          <a href={submissions}><span className="fr-long">Submit an operator</span><span className="fr-short">Submit</span> <ArrowUpRight size={15}/></a>
        </div>
      </div>
      <Film/>
    </section>
    <ResidualCatalog/>
    <Walkthrough/>
    <button className="fr-highlight" onClick={() => {
      const target = document.getElementById('fr-results');
      target?.focus({preventScroll: true});
      target?.scrollIntoView({block: 'start'});
    }}>
      <span>mHC example <small>SM80 · B2</small></span>
      <span><b>{fixed(difference(example, 'time')!)}×</b> vs. PyTorch</span>
      <span><b>{fixed(difference(example, 'memory')!)} GiB</b> lower peak memory</span>
      <span>Explore data <ArrowDown size={16}/></span>
    </button>
    <Measurements/>
    <Integration/>
  </article>;
}
