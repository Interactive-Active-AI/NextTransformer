import sm80 from '../../../flash_residuals/benchmarks/measurements/training_sm80.json' with {type: 'json'};
import sweep from '../../../flash_residuals/benchmarks/measurements/batch_sm90.json' with {type: 'json'};
import training from '../../../flash_residuals/benchmarks/measurements/wbs5_level3_e2e_timing_sm80.json' with {type: 'json'};

export type Metric = 'time' | 'memory';
type Reading = {time: number; memory: number};
type Variant = {label: string; value: Reading | null};
export type Comparison = {
  name: string;
  batch: number;
  reference: Reading | null;
  variants: Variant[];
};

export const batches = sweep.rows.map(row => row.batch_size);
export const sources = {
  sm80: 'training_sm80.json',
  single: 'batch_sm90.json',
  dense: 'wbs5_level3_e2e_timing_sm80.json',
  moe: 'wbs5_level3_e2e_timing_sm80.json',
};
export type Profile = keyof typeof sources;
export const profiles = {sm80: '1 × SM80', single: '1 × SM90', dense: 'Dense · 8 GPUs', moe: 'MoE · 8 GPUs'};

const configurations: Record<string, [string, number]> = {
  mhc: ['mHC', 2],
  ihc: ['iHC', 2],
  dense_gated: ['Dense Gated · AdamW', 2],
  moe_gated: ['MoE Gated · AdamW', 4],
  dense_gated_native: ['Dense Gated · Muon + AdamW', 2],
  single_pass_4_adam: ['Single-Pass · read · AdamW', 2],
  single_pass_4_native: ['Single-Pass · read · Muon + AdamW', 2],
  single_pass_5_adam: ['Single-Pass · all · AdamW', 2],
  single_pass_5_native: ['Single-Pass · all · Muon + AdamW', 2],
};

const paired: Comparison[] = sm80.timings.map(({id, ms, peakGiB}) => {
  const [name, batch] = configurations[id];
  return {
    name, batch, reference: {time: ms[0], memory: peakGiB[0]},
    variants: [{label: 'Fast', value: {time: ms[1], memory: peakGiB[1]}}],
  };
});

function reading(row: {ms: number | null; mem_gib: number | null; oom: boolean}): Reading | null {
  if (row.oom || row.ms === null || row.mem_gib === null) return null;
  return {time: row.ms, memory: row.mem_gib};
}

function benchmark(batch: number): Comparison[] {
  const point = sweep.rows.find(row => row.batch_size === batch);
  if (!point) throw new RangeError('No published benchmark for this batch size.');
  const r = point.results;
  const pair = (name: string, ref: typeof r.msar_torch, fast: typeof r.msar_fast): Comparison => ({
    name, batch, reference: reading(ref), variants: [{label: 'Optimized', value: reading(fast)}],
  });
  const msar = pair('Block MSAR', r.msar_torch, r.msar_fast);
  msar.variants.push({label: 'Recompute', value: reading(r.msar_recompute_fast)});
  return [
    pair('mHC', r.mhc_torch, r.mhc_fast),
    pair('SimpleHC', r.simplehc_torch, r.simplehc_fast),
    pair('HC', r.hc_torch, r.hc_fast),
    pair('Block AttnRes', r.attnres_torch, r.attnres_fast),
    msar,
    pair('ButterflyRes', r.butterfly_res_torch, r.butterfly_res_fast),
  ];
}

type Timing = {mean_ms_per_step: number; peak_gib: number};
function trainer(name: string, batch: number, ref: Timing, fast: Timing, exact?: Timing): Comparison {
  const value = (r: Timing) => ({time: r.mean_ms_per_step, memory: r.peak_gib});
  const variants = [{label: 'Fast', value: value(fast)}];
  if (exact) variants.unshift({label: 'Exact', value: value(exact)});
  return {name, batch, reference: value(ref), variants};
}

// Keep each trainer's microbatch fixed within a pair. The MoRE batch-8
// reference exhausted memory, so it cannot be paired with batch 4.
const d = training.dense_2k.methods, m = training.moe_d768.methods;
const denseBatch = training.dense_2k.micro_batch;
const dense = [
  trainer('mHC', denseBatch, d.mhc.ref, d.mhc.exact_mhc_fast, d.mhc.exact),
  trainer('SimpleHC', denseBatch, d.simplehc.ref, d.simplehc.exact_simplehc_fast),
  trainer('HC', denseBatch, d.hc.ref, d.hc.exact_hc_fast, d.hc.exact),
];
const moe = [
  trainer('mHC', m.mhc.micro_batch, m.mhc.ref, m.mhc.mhc_fast, m.mhc.exact),
  trainer('SimpleHC', m.simplehc.micro_batch, m.simplehc.ref, m.simplehc.simplehc),
  trainer('HC', m.hc.micro_batch, m.hc.ref, m.hc.hc_fast, m.hc.exact),
  trainer('iHC', m.ihc.micro_batch, m.ihc.ref, m.ihc.ihc),
  trainer('MoRE', m.more_mb4.micro_batch, m.more_mb4.ref, m.more_mb4.more),
];

export function comparisons(profile: Profile, batch = 8): Comparison[] {
  if (profile === 'single') return benchmark(batch);
  return {sm80: paired, dense, moe}[profile];
}

export function difference(row: Comparison, metric: Metric) {
  const ref = row.reference, optimized = row.variants.at(-1)?.value;
  if (!ref || !optimized) return null;
  return metric === 'time' ? ref.time / optimized.time : ref.memory - optimized.memory;
}
