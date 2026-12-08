import { useEffect, useRef, useState } from 'react';
import { ArrowUpRight, BookOpen } from 'lucide-react';
import { REPO_FILE, REPO_URL, docs } from './lib/links';
import { t3, t4, type Cell, type Tier, type TierSpec } from './lib/scaling';
import { publishedT3, publishedT4 } from './lib/results';
import { claimableCells, openCells } from './lib/scaling-progress';

const example = new URL('../../nexttransformer/scaling/reference_blocks.py?no-inline', import.meta.url).href;
const resourcesByTier: Record<Tier, Record<string, { next: string; links: [string, string][] }>> = {
  T3: {
    dense: {
      next: 'Connect the no-VE dense backbone at the selected width and verify its cost and resume behavior.',
      links: [['Dense backbone', 'nexttransformer/models/backbone.py'], ['No-VE configuration', 'configs/others/mha_no_ve.json']],
    },
    moe: {
      next: 'Start with the CPU top-k reference. Integrate expert dispatch and load balancing, then verify the T3 recipe.',
      links: [['RoutedFFN · download .py', example], ['Megatron-Core · distributed experts', 'https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/transformer/moe/moe_layer.py']],
    },
    'kda-dsa': {
      next: 'Start with the 3:1 CPU group. Integrate the trainable stack and verify separate burn-in and sparse-phase costs.',
      links: [['KdaDsaGroup · download .py', example], ['KDA mixer', 'nexttransformer/models/linear.py'], ['DSA mixer', 'nexttransformer/models/sparse.py']],
    },
    looped: {
      next: 'Four-pass R4 primary runs and two controls are published under configs/scaling/looped_r4/ and populate the T3 Looped slots. Follow issue #99 for details.',
      links: [['Expert-parallel trainer', 'nexttransformer/scaling/train_moe.py'], ['R4 recipes and controls', 'configs/scaling/looped_r4/README.md'], ['Claim and progress · #99', 'https://github.com/Interactive-Active-AI/NextTransformer/issues/99']],
    },
  },
  T4: {
    dense: {
      next: 'Run the pinned T4 Dense configuration (2.30 × 10²⁰ FLOPs) with nexttransformer.scaling.train and export the completed record.',
      links: [['T4 manifest', 'configs/scaling/t4.json'], ['Dense scaling trainer', 'nexttransformer/scaling/train.py'], ['T4 Dense L20 config', 'configs/scaling/t4_dense_l20.json'], ['T4 Dense L36 config', 'configs/scaling/t4_dense_l36.json']],
    },
    moe: {
      next: 'T4 Vanilla MoE specifications are published in t4.json; claiming opens once the T3 Vanilla MoE results and trainer (#68) merge.',
      links: [['T4 manifest', 'configs/scaling/t4.json'], ['T3 Vanilla MoE · #68', 'https://github.com/Interactive-Active-AI/NextTransformer/issues/68']],
    },
    'kda-dsa': {
      next: 'Run the pinned T4 KDA–DSA configuration backed by the two-stage T4 operator cost proofs and export the completed record.',
      links: [['T4 cost proofs', 'evidence/costs/scaling-t4-experts-20261208/README.md'], ['Expert-family trainer', 'nexttransformer/scaling/expert_train.py'], ['T4 KDA–DSA L20 config', 'configs/scaling/t4_kda_dsa_l20.json'], ['T4 KDA–DSA L36 config', 'configs/scaling/t4_kda_dsa_l36.json']],
    },
    looped: {
      next: 'Run the four-pass Looped R4 T4 shell configs (l20-shell, l28, l36) via launch/scaling/looped_r4_t4.sh and export each record under its looped-r4-t4-* ID.',
      links: [['T4 Looped R4 recipes', 'configs/scaling/looped_r4_t4/README.md'], ['T4 launcher', 'launch/scaling/looped_r4_t4.sh'], ['Expert-parallel trainer', 'nexttransformer/scaling/train_moe.py']],
    },
  },
};

type Entry = { tier: Tier; spec: TierSpec; cell: Cell };

const allEntries: Entry[] = [
  ...t3.cells.map(cell => ({ tier: 'T3' as const, spec: t3, cell })),
  ...t4.cells.map(cell => ({ tier: 'T4' as const, spec: t4, cell })),
];

export default function ScalingContribute({ initialCell }: { initialCell: string | null }) {
  const openT3 = openCells(publishedT3, t3);
  const claimableT4 = claimableCells(publishedT4, t4);
  const blockedT4 = openCells(publishedT4, t4).filter(c => !claimableT4.some(x => x.id === c.id));
  const defaultId = allEntries.find(e => e.cell.id === initialCell)?.cell.id
    ?? claimableT4[0]?.id ?? openT3[0]?.id ?? t3.cells[0].id;
  const [id, setId] = useState(defaultId);
  const entry = allEntries.find(e => e.cell.id === id) ?? allEntries[0];
  const { tier, spec, cell } = entry;
  const publishedMap = tier === 'T4' ? publishedT4 : publishedT3;
  const published = publishedMap.get(id);
  const family = spec.families.find(f => f.id === cell.family)!;
  const blocked = !published && Boolean(family.claimBlockedBy);
  const material = resourcesByTier[tier][cell.family];
  const section = useRef<HTMLElement>(null);
  useEffect(() => {
    if (initialCell) {
      if (allEntries.some(e => e.cell.id === initialCell)) setId(initialCell);
      section.current?.scrollIntoView({ block: 'start' });
    }
  }, [initialCell]);
  const issue = new URL(REPO_URL + '/issues/new');
  issue.search = new URLSearchParams({ template: 'scaling_cell.yml', title: '[Scaling] ' + id, cell: id }).toString();
  const existing = REPO_URL + '/issues?q=' + encodeURIComponent('is:issue is:open "' + id + '"');
  return <section ref={section} className="ts-join" aria-labelledby="ts-join-title">
    <div className="ts-section-heading"><div><h2 id="ts-join-title">Contribute to 2K scaling (T3 &amp; T4)</h2>
      <p>Choose an open T3 or T4 configuration to find its reference code and contribution form. A published cell closes to new runs; {openT3.length} of {t3.cells.length} T3 cells and {claimableT4.length} of {t4.cells.length} T4 cells are open to claim ({blockedT4.length} T4 Vanilla MoE cells await #68).</p></div>
      <a href="#scaling">View study <ArrowUpRight size={14}/></a></div>
    <label className="ts-join-select">Scaling configuration
      <select value={id} onChange={e=>setId(e.target.value)}>
        {published&&<option value={id}>{id} · published</option>}
        {t3.families.map(f=>{const cells=openT3.filter(c=>c.family===f.id);return cells.length?<optgroup key={'T3-'+f.id} label={'T3 · '+f.name}>{cells.map(c=><option key={c.id} value={c.id}>{c.id}</option>)}</optgroup>:null})}
        {t4.families.map(f=>{
          const open=claimableT4.filter(c=>c.family===f.id);
          const waiting=blockedT4.filter(c=>c.family===f.id);
          if (!open.length && !waiting.length) return null;
          const label = waiting.length ? `T4 · ${f.name} (awaiting ${f.claimBlockedBy})` : `T4 · ${f.name}`;
          return <optgroup key={'T4-'+f.id} label={label}>
            {open.map(c=><option key={c.id} value={c.id}>{c.id}</option>)}
            {waiting.map(c=><option key={c.id} value={c.id}>{c.id} · awaiting {f.claimBlockedBy}</option>)}
          </optgroup>;
        })}
      </select></label>
    <div aria-live="polite"><p><strong>{published ? 'Result published. This cell is closed to new runs.' : blocked ? `Awaiting T3 Vanilla MoE (${family.claimBlockedBy}) before claiming opens.` : 'Open to claim.'}</strong>{' '}
      {published ? <a href={REPO_FILE+'results/scaling/runs/'+published.id+'.json'} target="_blank" rel="noreferrer">View the published record</a> : material.next}</p>
      <div className="ts-reference-links" aria-label="Reference code">{material.links.map(([name,path])=><a key={path} href={path === example || path.startsWith('https://') ? path : REPO_FILE + path} download={path === example ? 'reference_blocks.py' : undefined} target="_blank" rel="noreferrer">{name} <ArrowUpRight size={12}/></a>)}</div>
    </div>
    <div className="ts-join-actions">{published
      ? <span>Select an open configuration above to claim one.</span>
      : blocked
        ? <a className="primary small" href={REPO_URL+'/issues/68'} target="_blank" rel="noreferrer">Track T3 Vanilla MoE (#68) <ArrowUpRight size={14}/></a>
        : <a className="primary small" href={issue.href} target="_blank" rel="noreferrer">Open a {tier} issue <ArrowUpRight size={14}/></a>}
      <a href={existing} target="_blank" rel="noreferrer">Find existing work</a>
      <a href={docs('scaling/contribute/')}>Scaling guide <BookOpen size={14}/></a></div>
  </section>;
}
