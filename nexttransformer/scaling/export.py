"""Export a finished scaling-stage run as a results/scaling record, or check every record.

    python -m nexttransformer.scaling.export RUN_DIR --config configs/scaling/dense_200b.json --id dense_200b \\
        --name 'Dense · 200B tokens · 4K' --family dense --wandb URL --checkpoint URL
    python -m nexttransformer.scaling.export --check

Export reads only rank zero's records in RUN_DIR: provenance.json, run_status.json, metrics.jsonl, bpb_final.json
and core_final.json. It refuses a run unless training completed with this configuration, every scheduled validation
and full 22-task CORE evaluation is present, and the final records agree with the event history. A record keeps
scientific quantities only, never host names, paths, devices or commands. Scaling-stage records are not leaderboard
entries, and existing records are immutable: an identical export is a no-op.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import re
import statistics

from nexttransformer.scaling.config import config_hash, load_config
from nexttransformer.scaling.expert_train import config_hash as expert_config_hash, load_expert_config
from nexttransformer.scaling.moe_recipe import load_moe_config, model_record, moe_config_hash

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO/'results/scaling/runs'
FIELDS = ('id', 'name', 'family', 'protocol', 'config', 'configSha256', 'model', 'parameters', 'training', 'source',
          'val', 'core', 'finalBpb', 'finalCore', 'links')
CORE_TASKS = 22
MOE_BLOCK_COUNTS = {'block_total', 'block_active_unique', 'block_active_executed'}


def by_step(rows, kind):
    return {row['step']: row for row in rows if row.get('event') == kind}


def _load_any_config(config):
    raw = json.loads(Path(config).read_text())
    if 'cost_proof' in raw:
        mc, tc, _ = load_expert_config(config)
        return mc, tc, expert_config_hash(mc, tc), 'expert'
    if 'family' in raw.get('model', {}):
        mc, tc = load_moe_config(config)
        return mc, tc, moe_config_hash(mc, tc), 'moe'
    mc, tc = load_config(config)
    return mc, tc, config_hash(mc, tc), False


def _legacy_flat_moe_config_hash(mc, tc):
    """Return the digest from before Looped fields were added, for flat Vanilla MoE only."""
    if (mc.family != 'moe' or mc.loops != 1 or mc.unique_layers != mc.layers
            or (mc.pre_layers, mc.core_layers, mc.post_layers, mc.core_residual_scale) != (None, None, None, 1.0)):
        return None
    model = model_record(mc)
    for key in ('pre_layers', 'core_layers', 'post_layers', 'core_residual_scale'):
        model.pop(key)
    return hashlib.sha256(json.dumps({'model': model, 'train': asdict(tc)}, sort_keys=True).encode()).hexdigest()


def record(run, config, run_id, name, family, wandb=None, checkpoint=None):
    run, config = Path(run), Path(config)
    mc, tc, expected_hash, kind = _load_any_config(config)
    if kind == 'moe' and family != mc.family:
        raise ValueError(f'export family {family} differs from configuration family {mc.family}')
    if kind == 'expert' and family != mc.family.replace('_', '-'):
        raise ValueError(f'export family {family} differs from configuration family {mc.family}')
    registered = re.fullmatch(r'looped-T3-L([0-9]+)', run_id)
    if registered:
        baseline = REPO/'configs/scaling'/f't3_looped_l{registered[1]}.json'
        if family != 'looped' or not baseline.is_file() or expected_hash != moe_config_hash(*load_moe_config(baseline)):
            raise ValueError(f'{run_id} is reserved for its registered two-pass Looped configuration')
    provenance = json.loads((run/'provenance.json').read_text())
    status = json.loads((run/'run_status.json').read_text())
    rows = [json.loads(line) for line in (run/'metrics.jsonl').read_text().splitlines() if line.strip()]
    train, val, core = by_step(rows, 'train'), by_step(rows, 'validation'), by_step(rows, 'core')
    if status.get('phase') != 'training_complete' or status.get('step') != tc.steps or provenance.get('smoke'):
        raise ValueError('the run has not completed training')
    digest = provenance['config_sha256']
    if digest != expected_hash:
        legacy_hash = (_legacy_flat_moe_config_hash(mc, tc)
                       if kind == 'moe' and MOE_BLOCK_COUNTS.isdisjoint(provenance) else None)
        if legacy_hash is None or digest != legacy_hash:
            raise ValueError(f'the run was not trained with {config}')
    missing = [s for s in tc.validation_steps() if s not in val]+[s for s in tc.core_steps() if s not in core]
    if missing:
        raise ValueError(f'missing scheduled evaluations at steps {missing}')
    if any(not core[s].get('full_core') or len(core[s]['centered_results']) != CORE_TASKS for s in tc.core_steps()):
        raise ValueError(f'every CORE evaluation must cover the full {CORE_TASKS} tasks')
    final_bpb = json.loads((run/'bpb_final.json').read_text())
    final_core = json.loads((run/'core_final.json').read_text())
    if not math.isclose(final_core['core_metric'], core[tc.steps]['core_metric'], rel_tol=1e-12):
        raise ValueError('core_final.json differs from the event history')
    last = train[max(train)]
    mfu = [r['mfu'] for r in train.values() if r.get('mfu')]
    if kind == 'expert':
        model_info = {
            'layers': mc.layers, 'uniqueLayers': mc.n_layer,
            'width': mc.width, 'heads': mc.heads, 'ffnWidth': 4 * mc.width,
            'expertWidth': mc.expert_width, 'routedExperts': mc.routed_experts, 'topK': mc.top_k,
            'sharedExperts': 1, 'sequenceLength': mc.sequence_len, 'vocabSize': mc.vocab_size,
        }
        if mc.pattern:
            model_info['pattern'] = list(mc.pattern)
            model_info['burninSteps'] = mc.burnin_steps
            model_info['sparseTopK'] = mc.sparse_topk
        counts = provenance['parameters']
        param_info = {
            'total': counts['total'],
            'blocks': counts['blocks'],
            'activeExecutedBlocks': counts['executed_block_active'],
            'blocksAndHead': provenance['logical_scaling_parameters'],
        }
        gflops = provenance['main_term_GFLOPs_per_token']
        theoretical_gflops = gflops.get('sparse', next(iter(gflops.values())))
    elif kind == 'moe':
        loop_info = {
            'preLayers': mc.pre_layers, 'coreLayers': mc.core_layers, 'postLayers': mc.post_layers,
            'loops': mc.loops, 'coreResidualScale': mc.core_residual_scale,
        } if mc.loops > 1 else {'loops': mc.loops}
        model_info = {
            'layers': mc.layers, 'uniqueLayers': mc.unique_layers, **loop_info,
            'width': mc.width, 'heads': mc.heads, 'expertWidth': mc.expert_width,
            'routedExperts': mc.routed_experts, 'topK': mc.top_k,
            'sequenceLength': mc.sequence_len, 'vocabSize': mc.vocab_size,
        }
        if mc.core_input != 'embedding' or mc.decay_reference_parameters is not None:
            model_info['coreInput'] = mc.core_input
        if mc.decay_reference_parameters is not None:
            model_info['muonDecayReferenceParameters'] = mc.decay_reference_parameters
        block_counts = provenance
        if not MOE_BLOCK_COUNTS <= provenance.keys():
            block_counts = mc.weight_counts()
            blocks_and_head = block_counts['block_total'] + block_counts['embedding_and_head'] // 2
            if (provenance.get('parameters') != block_counts['model_total']
                    or provenance.get('scaling_parameters') != blocks_and_head):
                raise ValueError('provenance parameter counts differ from the configuration')
        param_info = {
            'total': provenance['parameters'],
            'blocks': block_counts['block_total'],
            'activeUniqueBlocks': block_counts['block_active_unique'],
            'activeExecutedBlocks': block_counts['block_active_executed'],
            'blocksAndHead': provenance['scaling_parameters'],
        }
        theoretical_gflops = provenance['theoretical_GFLOPs_per_token']
    else:
        head = mc.width*mc.vocab_size
        model_info = {'layers': mc.dense_layers, 'width': mc.width, 'heads': mc.heads, 'mlpWidth': mc.mlp_width,
                      'sequenceLength': mc.sequence_len, 'vocabSize': mc.vocab_size}
        param_info = {'total': provenance['parameters'], 'blocks': provenance['scaling_parameters']-head,
                      'blocksAndHead': provenance['scaling_parameters']}
        theoretical_gflops = provenance['theoretical_GFLOPs_per_token']
    return {
        'id': run_id, 'name': name, 'family': family, 'protocol': tc.protocol,
        'config': config.resolve().relative_to(REPO).as_posix(), 'configSha256': digest,
        'model': model_info,
        'parameters': param_info,
        'training': {'steps': tc.steps, 'inputTokens': last['input_tokens'], 'globalBatchTokens': tc.global_batch_tokens,
                     'worldSize': provenance['world_size'], 'microBatch': provenance['micro_batch'],
                     'gradientAccumulation': provenance['gradient_accumulation'],
                     **({'expertParallelSize': provenance['expert_parallel_size']}
                        if 'expert_parallel_size' in provenance else {}),
                     **({'recomputePolicy': provenance['recompute_policy'],
                         'recomputedPhysicalLayers': provenance['recompute_layers'],
                         **({'cacheExpertWeights': provenance['cache_expert_weights']}
                            if 'cache_expert_weights' in provenance else {})}
                        if 'recompute_policy' in provenance else {}),
                     'theoreticalGflopsPerToken': theoretical_gflops,
                     'trainingFlopsEstimate': float(last['training_flops_estimate']), 'gpuHours': last['gpu_hours'],
                     'medianMfu': statistics.median(mfu) if mfu else None},
        'source': {'sha256': provenance['source_sha256'], 'nativeManifestSha256': provenance['native_manifest_sha256'],
                   'dataSha256': provenance['data'], 'torch': provenance['torch'], 'cuda': provenance['cuda'],
                   'attention': provenance['attention']},
        'val': [{'step': s, 'value': val[s]['val_bpb']} for s in sorted(val)],
        'core': [{'step': s, 'value': core[s]['core_metric']} for s in sorted(core)],
        'finalBpb': {'val': final_bpb['val']['val_bpb'], 'train': final_bpb['train']['train_bpb']},
        'finalCore': {'value': final_core['core_metric'], 'tasks': final_core['centered_results']},
        'links': {'wandb': wandb, 'checkpoint': checkpoint},
    }


def check(results=None):
    problems = []
    for path in sorted(Path(results or RESULTS).glob('*.json')):
        run = json.loads(path.read_text())
        if tuple(run) != FIELDS or run['id'] != path.stem:
            problems.append(f'{path.name}: fields or id do not match the record schema')
            continue
        for key in ('val', 'core'):
            steps = [p['step'] for p in run[key]]
            if steps != sorted(set(steps)) or not all(math.isfinite(p['value']) for p in run[key]):
                problems.append(f'{path.name}: {key} must have increasing steps and finite values')
        if run['core'][-1]['step'] != run['training']['steps'] or len(run['finalCore']['tasks']) != CORE_TASKS:
            problems.append(f'{path.name}: the final CORE evaluation is missing or incomplete')
        if any(url and not url.startswith('https://') for url in run['links'].values()):
            problems.append(f'{path.name}: links must be https URLs')
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('run', nargs='?', type=Path)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--id')
    parser.add_argument('--name')
    parser.add_argument('--family', default='dense')
    parser.add_argument('--wandb')
    parser.add_argument('--checkpoint')
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args(argv)
    if args.check:
        problems = check()
        print('\n'.join(problems) or 'scaling records: ok')
        return 1 if problems else 0
    if not (args.run and args.config and args.id and args.name):
        parser.error('export needs RUN_DIR, --config, --id and --name')
    run = record(args.run, args.config, args.id, args.name, args.family, args.wandb, args.checkpoint)
    path = RESULTS/f'{args.id}.json'
    text = json.dumps(run, indent=1, ensure_ascii=False)+'\n'
    if path.exists() and path.read_text() != text:
        raise SystemExit(f'{path} already holds a different record; scaling records are immutable')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    print(f'wrote {path}: final val_bpb {run["finalBpb"]["val"]:.4f}, '
          f'CORE {run["finalCore"]["value"]:.4f}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
