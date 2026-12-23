"""Export of a finished scaling-stage run directory as a results/scaling record."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import pytest

from nexttransformer.scaling import export
from nexttransformer.scaling.config import ScalingTrainConfig
from nexttransformer.scaling.moe_recipe import load_moe_config, load_t3_recipe, model_record, moe_config_hash

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT/'configs/scaling/dense_200b.json'
TASKS = {f'task_{i}': i/100 for i in range(22)}


def write_run(root, skip_validation=None, config=CONFIG):
    mc, tc, digest, kind = export._load_any_config(config)
    root.mkdir()
    (root/'provenance.json').write_text(json.dumps({
        'config_sha256': digest, 'smoke': False, 'parameters': 4_990_000_000,
        **(mc.weight_counts() if kind == "moe" else {}),
        **({"parameters": {"total": 50, "blocks": 40, "executed_block_active": 30},
            "logical_scaling_parameters": 45, "main_term_GFLOPs_per_token": {"joint": 2.6}} if kind == "expert" else {}),
        'scaling_parameters': 3_229_618_880, 'world_size': 32, 'micro_batch': 2, 'gradient_accumulation': 8,
        'theoretical_GFLOPs_per_token': 21.9, 'source_sha256': 'a'*64, 'native_manifest_sha256': 'b'*64,
        'data': 'c'*64, 'torch': '2.9.1+cu128', 'cuda': '12.8', 'attention': 'fa3',
        'nodes': ['node-a'], 'device': 'accelerator', 'command': ['train']}))
    (root/'run_status.json').write_text(json.dumps({'phase': 'training_complete', 'step': tc.steps}))
    rows = [{'event': 'validation', 'step': s, 'val_bpb': 1-s/1e6} for s in tc.validation_steps() if s != skip_validation]
    rows += [{'event': 'core', 'step': s, 'core_metric': s/4e5, 'centered_results': TASKS, 'full_core': True}
             for s in tc.core_steps()]
    rows.append({'event': 'train', 'step': tc.steps, 'input_tokens': tc.total_tokens, 'mfu': .46,
                 'training_flops_estimate': 10**20, 'gpu_hours': 2400.})
    (root/'metrics.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    (root/'bpb_final.json').write_text(json.dumps({'val': {'val_bpb': .8}, 'train': {'train_bpb': .79}}))
    (root/'core_final.json').write_text(json.dumps({'core_metric': tc.steps/4e5, 'centered_results': TASKS}))
    return tc


def test_export_writes_an_immutable_record_without_machine_details(tmp_path, monkeypatch):
    tc = write_run(tmp_path/'run')
    monkeypatch.setattr(export, 'RESULTS', tmp_path/'results')
    args = [str(tmp_path/'run'), '--config', str(CONFIG), '--id', 'dense_200b', '--name', 'Dense', '--family', 'dense',
            '--checkpoint', 'https://huggingface.co/org/model']
    assert export.main(args) == 0 and export.main(args) == 0
    run = json.loads((tmp_path/'results/dense_200b.json').read_text())
    assert tuple(run) == export.FIELDS and run['config'] == 'configs/scaling/dense_200b.json'
    assert run['parameters']['blocks'] == 3_229_618_880-2560*32768
    assert len(run['val']) == len(tc.validation_steps()) and run['core'][-1]['step'] == tc.steps
    assert not any(word in json.dumps(run) for word in ('node-a', 'accelerator', '"command"', '"nodes"'))
    assert export.check(tmp_path/'results') == []
    run['val'].reverse()
    (tmp_path/'results/dense_200b.json').write_text(json.dumps(run))
    assert export.check(tmp_path/'results')


@pytest.mark.parametrize('change', ['validation', 'status', 'core'])
def test_export_refuses_an_incomplete_run(tmp_path, change):
    tc = write_run(tmp_path/'run', skip_validation=1000 if change == 'validation' else None)
    if change == 'status':
        (tmp_path/'run/run_status.json').write_text(json.dumps({'phase': 'stopped', 'step': tc.steps-1}))
    if change == 'core':
        (tmp_path/'run/core_final.json').write_text(json.dumps({'core_metric': 0., 'centered_results': TASKS}))
    with pytest.raises(ValueError):
        export.record(tmp_path/'run', CONFIG, 'dense_200b', 'Dense', 'dense')


@pytest.mark.parametrize('depth,steps,config_hash', [
    (16, 63_357, 'c5f500696d88ae2a04bbca8041dbb8d56aef3f48787acdd1a46ea73c2ccf1465'),
    (20, 36_348, 'edbe3c8d0475ff3b76eba50f556fe3c0ca1ea27010d6ff31841a0e5daeffaece'),
    (28, 15_107, 'd9aaf372ff8aa94d2eccd5f881905f2db0d44e58b67b27df0b8f3675b1f1a264'),
    (32, 10_545, 'a87f98d33e9b543f49793392133c875d15312639f3677726fe7be260b0aab0e0'),
])
def test_flat_moe_config_hash_matches_frozen_run(depth, steps, config_hash):
    mc = load_t3_recipe(f'moe-T3-L{depth}')
    tc = ScalingTrainConfig(protocol='nextt-scale-2k-v1', global_batch_tokens=mc.global_batch_tokens,
                            total_tokens=steps * mc.global_batch_tokens)
    assert export._legacy_flat_moe_config_hash(mc, tc) == config_hash
    assert moe_config_hash(mc, tc) != config_hash


def test_looped_l32_keeps_legacy_config_hash():
    config = ROOT/'configs/scaling/t3_looped_l32.json'
    legacy = json.loads(config.read_text())
    for key in ('shared_experts', 'first_layer_dense', 'value_embeddings', 'window_pattern'):
        legacy['model'].pop(key)
    digest = hashlib.sha256(json.dumps(legacy, sort_keys=True).encode()).hexdigest()
    assert moe_config_hash(*load_moe_config(config)) == digest


@pytest.mark.parametrize('mismatch', [None, 'parameters', 'scaling_parameters'])
def test_export_flat_moe_with_legacy_parameter_counts(tmp_path, monkeypatch, mismatch):
    mc = load_t3_recipe('moe-T3-L16')
    tc = ScalingTrainConfig(protocol='nextt-scale-2k-v1', global_batch_tokens=mc.global_batch_tokens,
                            total_tokens=mc.global_batch_tokens)
    config = tmp_path/'moe.json'
    config.write_text(json.dumps({'model': asdict(mc), 'train': asdict(tc)}))
    run = tmp_path/'run'
    write_run(run, config=config)
    path = run/'provenance.json'
    provenance = json.loads(path.read_text())
    counts = mc.weight_counts()
    blocks_and_head = counts['block_total'] + counts['embedding_and_head'] // 2
    digest = export._legacy_flat_moe_config_hash(mc, tc)
    provenance.update(config_sha256=digest, parameters=counts['model_total'], scaling_parameters=blocks_and_head)
    for key in ('block_total', 'block_active_unique', 'block_active_executed'):
        provenance.pop(key)
    if mismatch:
        provenance[mismatch] += 1
    path.write_text(json.dumps(provenance))
    monkeypatch.setattr(export, 'REPO', tmp_path.resolve())

    args = (run, config, 'moe-T3-L16', 'Vanilla MoE', 'moe')
    if mismatch:
        with pytest.raises(ValueError, match='provenance parameter counts'):
            export.record(*args)
        return
    row = export.record(*args)
    assert row['configSha256'] == digest
    assert row['parameters'] == {
        'total': counts['model_total'], 'blocks': counts['block_total'],
        'activeUniqueBlocks': counts['block_active_unique'],
        'activeExecutedBlocks': counts['block_active_executed'], 'blocksAndHead': blocks_and_head,
    }
    assert row['model']['loops'] == 1
    assert not {'preLayers', 'coreLayers', 'postLayers', 'coreResidualScale'} & row['model'].keys()
    assert isinstance(row['training']['trainingFlopsEstimate'], float)


@pytest.mark.parametrize('family, block_fields', [
    ('moe', ('block_total',)),
    ('moe', ('block_total', 'block_active_unique', 'block_active_executed')),
    ('looped', ()),
])
def test_export_refuses_legacy_hash_outside_historical_flat_moe(tmp_path, monkeypatch, family, block_fields):
    mc = load_t3_recipe('moe-T3-L16')
    tc = ScalingTrainConfig(protocol='nextt-scale-2k-v1', global_batch_tokens=mc.global_batch_tokens,
                            total_tokens=mc.global_batch_tokens)
    model = model_record(mc)
    for key in ('pre_layers', 'core_layers', 'post_layers', 'core_residual_scale'):
        model.pop(key)
    model['family'] = family
    raw = {'model': model, 'train': asdict(tc)}
    config = tmp_path/'model.json'
    config.write_text(json.dumps(raw))
    run = tmp_path/'run'
    write_run(run, config=config)
    monkeypatch.setattr(export, 'REPO', tmp_path)
    args = (run, config, 'test-run', 'Test run', family)
    assert export.record(*args)['configSha256'] == moe_config_hash(*load_moe_config(config))

    path = run/'provenance.json'
    provenance = json.loads(path.read_text())
    provenance['config_sha256'] = hashlib.sha256(json.dumps(raw, sort_keys=True).encode()).hexdigest()
    for key in ('block_total', 'block_active_unique', 'block_active_executed'):
        if key not in block_fields:
            provenance.pop(key)
    path.write_text(json.dumps(provenance))
    with pytest.raises(ValueError, match='the run was not trained with'):
        export.record(*args)


def test_looped_export_keeps_four_pass_results_separate(tmp_path):
    config = ROOT/'configs/scaling/looped_r4/l32.json'
    write_run(tmp_path/'run', config=config)
    row = export.record(tmp_path/'run', config, 'looped-r4-t3-l32', 'Looped R4 L32', 'looped')
    assert row['model']['loops'] == 4 and row['model']['coreInput'] == 'prelude'
    assert {'preLayers', 'coreLayers', 'postLayers', 'coreResidualScale'} <= row['model'].keys()
    assert row['parameters']['activeUniqueBlocks'] < row['parameters']['activeExecutedBlocks']
    with pytest.raises(ValueError, match='reserved for its registered two-pass'):
        export.record(tmp_path/'run', config, 'looped-T3-L32', 'Looped L32', 'looped')
    with pytest.raises(ValueError, match='export family'):
        export.record(tmp_path/'run', config, 'looped-r4-t3-l32', 'Looped R4 L32', 'dense')

    baseline = ROOT/'configs/scaling/t3_looped_l32.json'
    write_run(tmp_path/'reference', config=baseline)
    row = export.record(tmp_path/'reference', baseline, 'looped-T3-L32', 'Looped L32', 'looped')
    assert row['model']['loops'] == 2
    with pytest.raises(ValueError, match='reserved for its registered two-pass'):
        export.record(tmp_path/'reference', baseline, 'looped-T3-L20', 'Looped L20', 'looped')


def test_expert_looped_export_distinguishes_executed_and_stored_layers(tmp_path, monkeypatch):
    from nexttransformer.scaling.expert_model import load_architecture

    arch = load_architecture("looped-T3-L20")
    config = tmp_path / "expert.json"
    config.write_text(json.dumps({"model": asdict(arch), "train": json.loads(CONFIG.read_text())["train"],
                                  "cost_proof": "unused-in-export"}))
    write_run(tmp_path / "run", config=config)
    monkeypatch.setattr(export, "REPO", tmp_path)
    row = export.record(tmp_path / "run", config, "looped-experiment", "Looped", "looped")
    assert row["model"]["layers"] == len(arch.execution_order) == 20
    assert row["model"]["uniqueLayers"] == len(set(arch.execution_order)) == 13


def test_expert_export_handles_recompute_policy_without_cache_expert_weights(tmp_path, monkeypatch):
    from nexttransformer.scaling.expert_model import load_architecture

    arch = load_architecture("kda-dsa-T4-L20")
    config = tmp_path / "hybrid.json"
    config.write_text(json.dumps({"model": asdict(arch), "train": json.loads(CONFIG.read_text())["train"],
                                  "cost_proof": "unused-in-export"}))
    run = tmp_path / "run"
    write_run(run, config=config)
    prov_path = run / "provenance.json"
    prov = json.loads(prov_path.read_text())
    prov["recompute_policy"] = "kda"
    prov["recompute_layers"] = 15
    prov.pop("cache_expert_weights", None)
    prov_path.write_text(json.dumps(prov))
    monkeypatch.setattr(export, "REPO", tmp_path)
    row = export.record(run, config, "kda-dsa-T4-L20", "Hybrid (KDA\u2013DSA) \u00b7 T4-L20 \u00b7 2K", "kda-dsa")
    assert row["training"]["recomputePolicy"] == "kda"
    assert row["training"]["recomputedPhysicalLayers"] == 15
    assert "cacheExpertWeights" not in row["training"]
