import t3Spec from '../../../configs/scaling/t3.json' with { type: 'json' };
import t4Spec from '../../../configs/scaling/t4.json' with { type: 'json' };

export const t3 = t3Spec;
export const t4: TierSpec = t4Spec;
export const tiers = { T3: t3, T4: t4 } as const;
export type Tier = keyof typeof tiers;
export type TierSpec = {
  protocol: string;
  tier: string;
  trainingFlops: number;
  depths: number[];
  sequenceLength: number;
  seed: number;
  globalBatchTokens: number;
  vocabSize: number;
  valueEmbeddings: boolean;
  nodeSize: number;
  overheadFraction: number;
  hardware: string[];
  families: Family[];
  cells: Cell[];
};
export type Family = {
  id: string;
  name: string;
  description: string;
  recipe: Record<string, unknown>;
  effectiveTflops: number[][];
  claimBlockedBy?: string;
};
export type Cell = {
  id: string;
  family: string;
  layers: number;
  width: number;
  heads: number;
  headDim: number;
  ffnWidth: number;
  expertWidth?: number;
  kdaLayers?: number;
  dsaLayers?: number;
  preLayers?: number;
  coreLayers?: number;
  postLayers?: number;
  uniqueLayers?: number;
  loops?: number;
  estimatedUpdates: number | null;
  estimatedTokens: number | null;
};
export type Hardware = 'A100' | 'H200';

export function budget(family: Family, hardware: Hardware, scenario: number, spec: TierSpec = t3) {
  const rate = family.effectiveTflops[spec.hardware.indexOf(hardware)][scenario];
  const hours = spec.trainingFlops * (1 + spec.overheadFraction) / (rate * 3.6e15);
  return { hours, days: hours / (spec.nodeSize * 24) };
}
