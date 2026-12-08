import { CORE_TASKS } from './core-scores.ts';
import { t3 } from './scaling.ts';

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

function matchesCellGeometry(run: RunSummary, cell: (typeof t3.cells)[number]): boolean {
  return (
    run.protocol === t3.protocol &&
    run.model?.sequenceLength === t3.sequenceLength &&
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

// The record behind each published cell, so a view can show the measured endpoint and not only that one exists.
// For the Looped family, primary four-pass R4 records (`looped-r4-t3-l<depth>`) populate the four T3 slots.
export function publishedRecords(records: RunSummary[]) {
  const completed = new Map<string, RunSummary>();
  for (const run of records) {
    const exact = t3.cells.find(c => c.id === run.id && c.family === run.family);
    const loopedPrimary = !exact && run.family === 'looped'
      ? t3.cells.find(c => c.family === 'looped' && run.id === `looped-r4-t3-l${c.layers}`)
      : undefined;
    const cell = exact ?? loopedPrimary;
    if (!cell || !matchesCellGeometry(run, cell) || !isCompleteEndpoint(run)) continue;
    if (exact || !completed.has(cell.id)) completed.set(cell.id, run);
  }
  return completed;
}

// Matched Looped R4 controls (`looped-r4-t3-l<depth>-<variant>`) displayed alongside their primary depth cell.
export function companionControls(records: RunSummary[]) {
  const controls = new Map<string, RunSummary[]>();
  for (const run of records) {
    if (run.family !== 'looped') continue;
    const match = /^looped-r4-t3-l(\d+)-(.+)$/.exec(run.id);
    if (!match) continue;
    const depth = Number(match[1]);
    const cell = t3.cells.find(c => c.family === 'looped' && c.layers === depth);
    if (!cell || !matchesCellGeometry(run, cell) || !isCompleteEndpoint(run)) continue;
    const list = controls.get(cell.id) ?? [];
    if (!list.some(item => item.id === run.id)) {
      list.push(run);
      controls.set(cell.id, list);
    }
  }
  return controls;
}

export function publishedCells(records: RunSummary[]) {
  return new Set(publishedRecords(records).keys());
}

// Scaling records are immutable, so a cell that has one cannot receive a second run and is no longer open to claim.
export function openCells(published: { has(id: string): boolean }) {
  return t3.cells.filter(c => !published.has(c.id));
}
