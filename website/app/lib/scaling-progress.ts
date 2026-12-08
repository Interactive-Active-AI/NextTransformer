import { CORE_TASKS } from './core-scores.ts';
import { t3, type Cell, type TierSpec } from './scaling.ts';

export type RunSummary = {
  id: string;
  name?: string;
  family: string;
  protocol: string;
  model?: {
    sequenceLength: number;
    width: number;
    heads: number;
    layers?: number;
    uniqueLayers?: number;
    preLayers?: number;
    coreLayers?: number;
    postLayers?: number;
    loops?: number;
    coreInput?: string;
  };
  training?: { steps: number; inputTokens?: number; gpuHours?: number };
  core?: { step: number; value: number }[];
  finalBpb?: { val: number; train?: number };
  finalCore?: { value: number; tasks: Record<string, number> };
};

function matchesCellGeometry(run: RunSummary, cell: Cell, spec: TierSpec): boolean {
  return (
    run.protocol === spec.protocol &&
    run.model?.sequenceLength === spec.sequenceLength &&
    run.model.width === cell.width &&
    run.model.heads === cell.heads &&
    (run.model.layers === undefined || run.model.layers === cell.layers)
  );
}

function isCompleteEndpoint(run: RunSummary): boolean {
  const endpoint = run.core?.at(-1);
  const final = run.finalCore;
  return Boolean(
    endpoint &&
    run.training &&
    Number.isInteger(run.training.steps) &&
    run.training.steps > 0 &&
    endpoint.step === run.training.steps &&
    Number.isFinite(final?.value) &&
    endpoint.value === final?.value &&
    Number.isFinite(run.finalBpb?.val) &&
    CORE_TASKS.every(task => Number.isFinite(final?.tasks?.[task.id]))
  );
}

function primaryLoopedR4Id(tier: string, depth: number): string {
  const tag = tier.toLowerCase();
  // At T4, the primary L20 Looped R4 cell uses the uniform 4 + c x 4 + 4 shell (`l20-shell`).
  if (tag === 't4' && depth === 20) return 'looped-r4-t4-l20-shell';
  return `looped-r4-${tag}-l${depth}`;
}

// The record behind each published cell, so a view can show the measured endpoint and not only that one exists.
// For the Looped family, primary four-pass R4 records populate the T3 and T4 Looped slots.
export function publishedRecords(records: RunSummary[], spec: TierSpec = t3) {
  const completed = new Map<string, RunSummary>();
  for (const run of records) {
    const exact = spec.cells.find(c => c.id === run.id && c.family === run.family);
    const loopedPrimary = !exact && run.family === 'looped'
      ? spec.cells.find(c => c.family === 'looped' && run.id === primaryLoopedR4Id(spec.tier, c.layers))
      : undefined;
    const cell = exact ?? loopedPrimary;
    if (!cell || !matchesCellGeometry(run, cell, spec) || !isCompleteEndpoint(run)) continue;
    if (exact || !completed.has(cell.id)) completed.set(cell.id, run);
  }
  return completed;
}

// Matched Looped R4 controls displayed alongside their primary depth cell.
export function companionControls(records: RunSummary[], spec: TierSpec = t3) {
  const controls = new Map<string, RunSummary[]>();
  const tag = spec.tier.toLowerCase();
  const re = new RegExp(`^looped-r4-${tag}-l(\\d+)(?:-(.+))?$`);
  for (const run of records) {
    if (run.family !== 'looped') continue;
    const match = re.exec(run.id);
    if (!match) continue;
    const depth = Number(match[1]);
    if (run.id === primaryLoopedR4Id(spec.tier, depth)) continue;
    const cell = spec.cells.find(c => c.family === 'looped' && c.layers === depth);
    if (!cell || !matchesCellGeometry(run, cell, spec) || !isCompleteEndpoint(run)) continue;
    const list = controls.get(cell.id) ?? [];
    if (!list.some(item => item.id === run.id)) {
      list.push(run);
      controls.set(cell.id, list);
    }
  }
  return controls;
}

export function publishedCells(records: RunSummary[], spec: TierSpec = t3) {
  return new Set(publishedRecords(records, spec).keys());
}

// Scaling records are immutable, so a cell that has one cannot receive a second run and is no longer open to claim.
export function openCells(published: { has(id: string): boolean }, spec: TierSpec = t3) {
  return spec.cells.filter(c => !published.has(c.id));
}

// Open cells whose family is not blocked on an earlier tier's merge (e.g., Vanilla MoE T4 awaiting #68).
export function claimableCells(published: { has(id: string): boolean }, spec: TierSpec = t3) {
  const blocked = new Set(spec.families.filter(f => f.claimBlockedBy).map(f => f.id));
  return openCells(published, spec).filter(c => !blocked.has(c.family));
}
