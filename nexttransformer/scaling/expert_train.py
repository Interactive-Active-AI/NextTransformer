"""T3 pretraining of the expert families (Vanilla MoE, Hybrid KDA-DSA, Looped) on one node.

The run contract is that of `nexttransformer.scaling.train`, which trained the published Dense T3 cells:
the frozen 8-stream BestFitStream layout (every update reads the same 512 sequences), validation every
1,000 updates, an independent final BPB, node-local checkpoints that restore every rank's state, and the
event history and W&B run on rank zero. It differs where the expert families require:

- Experts are split over groups of --expert-parallel consecutive ranks; each group holds every expert
  once and the groups replicate one another. There is no DDP: `expert_optimizer.synchronize_gradients`
  averages replicated gradients and combines expert gradients over replicas, and the gradient norm
  includes every expert. The expert layout is an execution choice: it changes memory and speed, not the
  mathematics, and a resume must keep it.
- Compute is BF16 without autocast, the convention of the 49B trainer that validated KDA and DSA.
- Training FLOPs per update are the cell's main term (`expert_cost`), stage by stage. A full run requires
  the cell's published cost proof, with the same budget, recorded on the current source.
- Full CORE runs after training from the final and milestone checkpoints, each rank holding the whole
  consolidated model without expert parallelism. CORE gives ranks unequal numbers of variable-length
  examples, which the experts' collective exchanges cannot follow; the scores are those of the same weights.

--dry-run prints the plan, --benchmark times updates, --smoke-steps runs a bounded test (both may use
--synthetic-data before the data is staged; such smoke runs skip evaluation), --core-only evaluates CORE
for a run's existing checkpoints.
"""
from nexttransformer.runtime.site import add_runtime_arguments, bootstrap_runtime
if __name__ == '__main__':
    bootstrap_runtime()

import argparse
from dataclasses import asdict, replace
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import statistics
import sys
import time

import torch
import torch.distributed as dist

from nanochat.flash_attention import USE_FA3
from nanochat.loss_eval import evaluate_bpb as upstream_bpb
from nanochat.tokenizer import RustBPETokenizer
from nexttransformer.evaluation.context import add_core_max_tokens, check_full_context, resume_core_limit
from nexttransformer.evaluation.metrics import Metrics
from nexttransformer.evaluation.native import CountedModel, evaluate_bpb, evaluate_core
from nexttransformer.native.optimizer import set_schedule
from nexttransformer.protocol.fingerprint import ROOT
from nexttransformer.runtime.data import BestFitStream, verify_resources
from nexttransformer.runtime.files import atomic_json
from nexttransformer.runtime.process import (initialize, synchronize, source_manifest, append_event, initial_state,
                                             rewind_events)
from nexttransformer.runtime.tracking import start_tracker
from nexttransformer.runtime.tracking_auth import preflight
from nexttransformer.scaling.checkpoint import (topology, agree, common_step, complete_steps, gather, node_directory,
                                                set_aside_after, prune)
from nexttransformer.scaling.config import ScalingTrainConfig
from nexttransformer.scaling.expert_checkpoint import consolidated_state, load_expert_checkpoint, save_expert_checkpoint
from nexttransformer.scaling.expert_cost import ROWS, main_term_formula, stages
from nexttransformer.scaling.expert_model import (MANIFEST, ExpertArchitecture, build_expert_model, load_architecture,
                                                  parameter_counts)
from nexttransformer.scaling.moe_recipe import manifest_for_cell
from nexttransformer.scaling.expert_optimizer import (EXPERT_BANKS, build_optimizer, logical_parameters,
                                                      muon_weight_decay, synchronize_gradients)
from nexttransformer.scaling.train import (NONFINITE_EXIT, archive_records, check_nodes, data_identity, peak_flops,
                                           request_stop, stop_signal)

# Settings that may differ from the manifest: the routing pilot settings, frozen on the dev shard, and the
# CPU reference path's DSA query chunk, which changes execution only.
ADJUSTABLE = ('aux_loss_coeff', 'z_loss_coeff', 'router_init_std', 'reference_chunk')


def load_expert_config(path):
    raw = json.loads(Path(path).read_text())
    if set(raw) != {'model', 'train', 'cost_proof'}:
        raise ValueError('configuration requires model, train and cost_proof sections')
    arch = ExpertArchitecture(**{**raw['model'], 'pattern': tuple(raw['model'].get('pattern', ()))})
    train = ScalingTrainConfig(**raw['train'])
    for name in ('global_batch_tokens', 'val_tokens', 'final_bpb_tokens'):
        if getattr(train, name) % arch.sequence_len:
            raise ValueError(f'{name} must contain whole sequences')
    return arch, train, raw['cost_proof']


def config_hash(arch, train):
    return hashlib.sha256(json.dumps({'model': asdict(arch), 'train': asdict(train)}, sort_keys=True).encode()).hexdigest()


def is_manifest_cell(cell):
    return any(c['id'] == cell for c in json.loads(manifest_for_cell(cell).read_text())['cells'])


def check_cell(arch, train, proof_path):
    """A full run trains a manifest cell with its proven budget. Returns the proof and its stale source files."""
    expected, actual = asdict(load_architecture(arch.cell_id)), asdict(arch)
    differ = sorted(k for k in actual if actual[k] != expected[k] and k not in ADJUSTABLE)
    if differ:
        raise ValueError(f'{arch.cell_id} differs from the manifest in {differ}')
    proof = json.loads((ROOT/proof_path).read_text())
    if proof['cell'] != arch.cell_id or proof['protocol'] != train.protocol:
        raise ValueError('the cost proof belongs to another cell or protocol')
    if proof['plan']['tokens'] != train.total_tokens or train.global_batch_tokens != ROWS*arch.sequence_len:
        raise ValueError('the training budget differs from the cost proof')
    for stage in stages(arch):
        if proof['stages'][stage]['main_term']['total'] != main_term_formula(arch, stage):
            raise ValueError(f'the {stage} main term of the proof differs from the current formula')
    stale = sorted(f for f, digest in proof['source']['files'].items()
                   if not (ROOT/f).exists() or hashlib.sha256((ROOT/f).read_bytes()).hexdigest() != digest)
    return proof, stale


def stage_of(arch, step):
    names = stages(arch)
    return names[0] if len(names) == 1 else ('burnin' if step < arch.burnin_steps else 'sparse')


class SyntheticStream:
    """Seeded uniform tokens for benchmarks before the data is staged; never a training run."""

    def __init__(self, vocab_size, sequence_len, rank):
        self.vocab_size, self.sequence_len = vocab_size, sequence_len
        self.generator = torch.Generator().manual_seed(1000 + rank)
        self.rows = 0

    def batch(self, batch_size, device):
        rows = torch.randint(self.vocab_size, (batch_size, self.sequence_len + 1), generator=self.generator)
        self.rows += batch_size
        return rows[:, :-1].to(device, non_blocking=True), rows[:, 1:].to(device, non_blocking=True)

    def state_dict(self):
        return dict(generator=self.generator.get_state(), rows=self.rows)

    def load_state_dict(self, state):
        self.generator.set_state(state['generator'])
        self.rows = state['rows']


class ShardedBestFitStream:
    """Splits the frozen stream_world BestFitStream across world = k * stream_world ranks.

    Ranks sharing logical stream `rank % stream_world` take disjoint micro-batch slices from the
    same underlying stream, so every global update consumes the exact same 512 sequences as an
    8-rank run.
    """

    def __init__(self, data_dir, tokenizer, split, rank, world, sequence_len, stream_world=8):
        if world % stream_world:
            raise ValueError(f'world_size ({world}) must be a multiple of stream_world ({stream_world})')
        self.stream_world = stream_world
        self.n_shards = world // stream_world
        self.shard = rank // stream_world
        self._stream = BestFitStream(data_dir, tokenizer, split, rank % stream_world, stream_world, sequence_len)

    @property
    def rows(self):
        return self._stream.rows // self.n_shards

    def batch(self, batch_size, device):
        all_rows = [self._stream._row() for _ in range(self.n_shards * batch_size)]
        mine = all_rows[self.shard * batch_size:(self.shard + 1) * batch_size]
        rows = torch.tensor(mine, dtype=torch.long)
        x, y = rows[:, :-1].contiguous(), rows[:, 1:].contiguous()
        if device.type == 'cuda':
            x, y = x.pin_memory(), y.pin_memory()
        return x.to(device, non_blocking=True), y.to(device, non_blocking=True)

    def batches(self, batch_size, device):
        while True:
            yield self.batch(batch_size, device)

    def state_dict(self):
        return {'stream_world': self.stream_world, 'shard': self.shard, 'n_shards': self.n_shards,
                'inner': self._stream.state_dict()}

    def load_state_dict(self, state):
        if (state.get('stream_world'), state.get('shard'), state.get('n_shards')) != (
                self.stream_world, self.shard, self.n_shards):
            raise ValueError('sharded data stream layout changed on resume')
        self._stream.load_state_dict(state['inner'])


@torch.no_grad()
def evaluate_bpb_streams(model, tokenizer, data_dir, resources, tokens, batch, rank, world, device,
                         split='val', stream_world=8):
    if world <= stream_world:
        return evaluate_bpb(model, tokenizer, data_dir, resources, tokens, batch, rank, world, device, split)
    denominator = batch * world * model.config.sequence_len
    if tokens % denominator:
        raise ValueError('BPB token budget must divide the distributed evaluation batch')
    stream = ShardedBestFitStream(data_dir, tokenizer, split, rank, world, model.config.sequence_len, stream_world)
    token_bytes = torch.load(Path(resources)/'tokenizer/token_bytes.pt', map_location=device, weights_only=True)
    metrics = Metrics(model.config.routing_steps, model.config.architecture == 'circle')
    was_training = model.training
    model.eval(); synchronize(device); start = time.perf_counter()
    try:
        value = upstream_bpb(CountedModel(model, metrics), stream.batches(batch, device), tokens//denominator, token_bytes)
        result = metrics.result(device)
        synchronize(device)
        if result['input_tokens'] != tokens:
            raise RuntimeError('BPB input token count drift')
        return {**result, 'val_bpb' if split == 'val' else 'train_bpb': value,
                'seconds': time.perf_counter()-start, 'split': split, 'protocol': 'nanochat_bos_bestfit'}
    finally:
        model.train(was_training)


@torch.no_grad()
def global_grad_norm(model, expert_group):
    """Norm of the whole gradient: replicated parameters once, every rank's experts once."""
    replicated, experts = [], []
    for name, p in model.named_parameters():
        (experts if name.endswith(EXPERT_BANKS) else replicated).append(p.grad)
    total = torch.stack(torch._foreach_norm(replicated)).double().square().sum()
    expert = torch.stack(torch._foreach_norm(experts)).double().square().sum()
    if expert_group is not None:
        dist.all_reduce(expert, group=expert_group)
    return float((total + expert).sqrt())


def max_violation(loads):
    """(max - mean) / mean of each executed routed layer's expert loads."""
    mean = loads.mean(1)
    return ((loads.max(1).values - mean) / mean.clamp_min(1)).tolist()


def evaluation_model(arch, tc, directory, device):
    """The consolidated one-rank model of a checkpoint, for CORE."""
    state, saved = consolidated_state(directory)
    if saved['architecture'] != asdict(arch) or saved['train_config'] != asdict(tc):
        raise ValueError('CORE configuration differs from the checkpoint')
    model = build_expert_model(arch, device)
    model.load_state_dict(state, strict=True)
    model.set_step(saved['state']['step'])
    # As in the 49B trainer: CORE inputs have any length, and DSA's kernel needs multiples of 128 tokens.
    # The reference path computes the same function.
    model.set_sparse_backend('reference')
    return model, saved['state']


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_runtime_arguments(parser)
    add_core_max_tokens(parser)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--world-size', type=int, default=8, help='dry-run planning only; runtime uses torchrun WORLD_SIZE')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--resume', default='never',
                        help='never, auto (newest checkpoint complete on every node; fresh start if none) or a step')
    parser.add_argument('--allow-source-change', action='store_true', help='resume with changed source files (recorded)')
    parser.add_argument('--smoke-steps', type=int, default=0, help='explicit short test, never a completed pretraining run')
    parser.add_argument('--smoke-val-tokens', type=int, default=0, help='0 uses one complete distributed evaluation batch')
    parser.add_argument('--stop-after', type=int, default=0, help='checkpoint and stop after this many updates of this launch')
    parser.add_argument('--benchmark', type=int, default=0, metavar='STEPS',
                        help='time STEPS updates; no evaluation, checkpoints, tracking or run records')
    parser.add_argument('--synthetic-data', action='store_true',
                        help='seeded uniform tokens for benchmarks and smoke runs; skips evaluation')
    parser.add_argument('--core-only', action='store_true', help="evaluate CORE for this run's pending checkpoints")
    parser.add_argument('--expert-parallel', type=int, default=0,
                        help='ranks per expert group (default: all ranks of the node); the groups replicate each other')
    parser.add_argument('--stream-world', type=int, default=8,
                        help='logical BestFitStream count (formal runs lock this to 8)')
    parser.add_argument('--log-every', type=int, default=10)
    parser.add_argument('--keep-local', type=int, default=2, help='rolling checkpoints kept on each node besides milestones')
    args = parser.parse_args(argv)
    args.micro_batch = int(args.micro_batch or 4)
    if args.log_every < 1: parser.error('--log-every must be positive')
    if args.resume not in ('never', 'auto') and not args.resume.isdigit():
        parser.error('--resume takes never, auto or a step')
    if args.benchmark and (args.smoke_steps or args.stop_after or args.resume != 'never' or args.core_only):
        parser.error('--benchmark cannot be combined with smoke, stop, resume or CORE options')
    if args.synthetic_data and not (args.benchmark or args.smoke_steps):
        parser.error('--synthetic-data is for benchmarks and smoke runs only')
    if args.keep_local < 2: parser.error('--keep-local must keep at least two checkpoints')
    arch, tc, proof_path = load_expert_config(args.config)
    rows = tc.global_batch_tokens//arch.sequence_len
    stage_flops = {s: main_term_formula(arch, s, rows=rows) for s in stages(arch)}
    counts = parameter_counts(build_expert_model(arch, 'meta'))
    if args.dry_run:
        print(json.dumps({'model': asdict(arch), 'train': asdict(tc), 'config_sha256': config_hash(arch, tc),
                          'cost_proof': proof_path, 'parameters': counts, 'steps': tc.steps,
                          'stage_updates': {s: sum(stage_of(arch, i) == s for i in range(tc.steps)) for s in stages(arch)},
                          'accumulation': tc.accumulation(arch, args.world_size, args.micro_batch),
                          'validation_events': len(tc.validation_steps()), 'core_steps': tc.core_steps(),
                          'main_term_GFLOPs_per_token': {s: f/tc.global_batch_tokens/1e9 for s, f in stage_flops.items()},
                          'total_training_flops': sum(stage_flops[stage_of(arch, i)] for i in range(tc.steps))}, indent=2))
        return
    benchmark = bool(args.benchmark)
    smoke = benchmark or bool(args.smoke_steps)
    proof, stale = (check_cell(arch, tc, proof_path) if is_manifest_cell(arch.cell_id) and not benchmark
                    else (None, []))
    # Training needs the proven budget on the current source; evaluating existing checkpoints does not.
    if not smoke and not args.core_only and (proof is None or (stale and not args.allow_source_change)):
        raise ValueError('a full run needs its cost proof recorded on the current source'
                         + (f'; changed since the proof: {stale}' if stale else ''))
    output = args.output or args.runtime_dir/'runs'/(args.run_name or 'scaling_'+args.config.stem)
    for number in (signal.SIGTERM, signal.SIGINT):
        signal.signal(number, request_stop)
    if int(os.environ.get('RANK', '0')) == 0 and not benchmark:
        preflight(args.wandb_mode)
    rank, world, device = initialize(tc.seed)
    node, local_rank, local_world = topology()
    expert_parallel = args.expert_parallel or local_world
    if expert_parallel > local_world or local_world % expert_parallel:
        raise ValueError('expert groups must stay inside a node and divide local ranks evenly')
    if world % local_world or world % expert_parallel or arch.routed_experts % expert_parallel:
        raise ValueError('expert groups must divide the ranks and the experts evenly')
    stream_world = args.stream_world
    if not smoke and not args.core_only:
        if stream_world != 8 or world % 8:
            raise ValueError('formal runs require world_size to be a multiple of the frozen 8-stream layout')
    elif world > stream_world and world % stream_world:
        raise ValueError('world_size must be a multiple of --stream-world when sharding streams')
    # Every rank creates every group, in the same order.
    groups = [dist.new_group(list(range(i, i+expert_parallel))) for i in range(0, world, expert_parallel)] if world > 1 else []
    replicas = [dist.new_group(list(range(i, world, expert_parallel))) for i in range(expert_parallel)] if world > 1 else []
    expert_group = groups[rank//expert_parallel] if expert_parallel > 1 else None
    replica_group = replicas[rank % expert_parallel] if world//expert_parallel > 1 else None
    accumulation = tc.accumulation(arch, world, args.micro_batch)
    run_lock = None
    if not benchmark and local_rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        run_lock = (output/f'run.node{node:03d}.lock').open('a')
        fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if world > 1: dist.barrier()
    if args.synthetic_data:
        record, manifest_hash, tokenizer = dict(data_revision='synthetic', data_inventory_sha256='synthetic',
                                                validation_sha256='synthetic', tokenizer_sha256='synthetic'), None, None
    else:
        record, manifest_hash = verify_resources(args.resources, args.data_dir)
        os.environ['NANOCHAT_BASE_DIR'] = str(args.resources)
        tokenizer = RustBPETokenizer.from_directory(args.resources/'tokenizer')
        if tokenizer.get_vocab_size() != arch.vocab_size: raise ValueError('model/tokenizer vocabulary mismatch')
    source = source_manifest()
    identity = dict(source_sha256=source['sha256'], data=data_identity(record), config_sha256=config_hash(arch, tc),
                    torch=torch.__version__, cuda=torch.version.cuda, attention='fa3' if USE_FA3 else 'sdpa')
    hosts = check_nodes(identity)
    data_dir = args.data_dir or (args.resources/'base_data_climbmix' if args.resources else None)

    if args.core_only:
        resumed = common_step(output)
        if resumed is None: raise ValueError('no complete checkpoint to evaluate')
        evaluate_pending_core(args, arch, output, node, device, tokenizer, resumed, tc, rank)
        if world > 1: dist.destroy_process_group()
        return
    resumed = None
    if not benchmark:
        if args.resume == 'never':
            if not agree(not (output/'provenance.json').exists(), device):
                raise ValueError('output already contains a run; use --resume auto or a new --output directory')
        else:
            resumed = common_step(output) if args.resume == 'auto' else int(args.resume)
            if resumed is not None and not agree(resumed in complete_steps(output, node), device):
                raise ValueError(f'checkpoint {resumed} is not complete on every node')
            if local_rank == 0:
                set_aside_after(output, -1 if resumed is None else resumed, node)
            if rank == 0 and resumed is None:
                archive_records(output)
        if world > 1: dist.barrier()
    train = (SyntheticStream(arch.vocab_size, arch.sequence_len, rank) if args.synthetic_data
             else ShardedBestFitStream(data_dir, tokenizer, 'train', rank, world, arch.sequence_len, stream_world)
             if world > stream_world
             else BestFitStream(data_dir, tokenizer, 'train', rank, world, arch.sequence_len))
    stop_step = min(tc.steps, args.benchmark or args.smoke_steps) if smoke else tc.steps
    val_tokens = (args.smoke_val_tokens or args.micro_batch*world*arch.sequence_len) if smoke else tc.val_tokens
    if val_tokens % (args.micro_batch*world*arch.sequence_len):
        raise ValueError('validation tokens must divide the distributed evaluation batch')
    model = build_expert_model(arch, device, expert_group)
    if device.type == 'cuda':
        model.set_sparse_backend('kernel')
    optimizer = build_optimizer(model, tc, replica_group)
    state = initial_state(identity['data'])
    if resumed is not None:
        saved = load_expert_checkpoint(output, resumed, model, optimizer, train, device)
        if saved['train_config'] != asdict(tc): raise ValueError('resume configuration differs from checkpoint')
        state = saved['state']
        if state['data_manifest_sha256'] != identity['data']:
            raise ValueError('resume data or tokenizer differs from checkpoint')
        if state['input_tokens'] != state['step']*tc.global_batch_tokens or \
                state['next_global_sequence'] != state['input_tokens']//arch.sequence_len:
            raise ValueError('checkpoint token cursor is inconsistent')
        if train.rows*world*arch.sequence_len != state['input_tokens']:
            raise ValueError('exact rank-local data cursor differs from checkpoint token count')
        if state.get('smoke', False) != smoke:
            raise ValueError('smoke checkpoints cannot be promoted to pretraining runs')
        if state['source_sha256'] != source['sha256'] and not args.allow_source_change:
            raise ValueError('resume source files differ from checkpoint; preserve them or pass --allow-source-change')
        del saved
        args.core_max_tokens = resume_core_limit(state, args.core_max_tokens, arch.sequence_len)
    state['core_max_tokens'] = args.core_max_tokens
    if not smoke:
        check_full_context(arch, args.core_max_tokens)
    previous_source = state.get('source_sha256')
    state['source_sha256'], state['smoke'] = source['sha256'], smoke
    # The native evaluation reports forward FLOPs; the main-term convention charges training as 3 x forward.
    model.forward_flops_per_token = stage_flops[stages(arch)[-1]]/tc.global_batch_tokens/3
    if not benchmark and rank == 0:
        if resumed is not None:
            rewind_events(output, state['step'])
        atomic_json(output/('provenance.json' if resumed is None else f'resume_{state["step"]:08d}.json'), {
            'model': asdict(arch), 'train': asdict(tc), **identity, 'source': source,
            'previous_source_sha256': previous_source, 'cost_proof': proof_path,
            'cost_proof_stale_files': stale, 'core_max_tokens': args.core_max_tokens, 'command': sys.argv,
            'world_size': world, 'local_world_size': local_world, 'expert_parallel_size': expert_parallel,
            'stream_world': stream_world if world > stream_world else world, 'nodes': hosts,
            'device': torch.cuda.get_device_name(device) if device.type == 'cuda' else str(device),
            'micro_batch': args.micro_batch, 'gradient_accumulation': accumulation, 'compute': 'bf16 without autocast',
            'native_manifest_sha256': manifest_hash, 'smoke': smoke, 'parameters': counts,
            'logical_scaling_parameters': logical_parameters(model), 'muon_weight_decay': muon_weight_decay(model, tc),
            'main_term_GFLOPs_per_token': {s: f/tc.global_batch_tokens/1e9 for s, f in stage_flops.items()}})
    peak = peak_flops(device)
    tracker_args = argparse.Namespace(**{**vars(args), 'output': output, 'resume': resumed is not None,
                                         'wandb_mode': 'disabled' if benchmark else args.wandb_mode})
    with start_tracker(tracker_args, rank, arch, tc, state, source['sha256'], device) as tracker:
        model.train()

        def record(event):
            if rank == 0:
                tracker.log(event)
                append_event(output, event)
                print(json.dumps(event), flush=True)

        def validation(step):
            if benchmark or args.synthetic_data or step in state['completed_val_steps']: return
            result = evaluate_bpb_streams(model, tokenizer, data_dir, args.resources, val_tokens, args.micro_batch,
                                          rank, world, device, stream_world=stream_world)
            state['completed_val_steps'].append(step)
            state['validation_forward_flops'] += result['forward_flops_estimate']
            state['validation_seconds'] += result['seconds']
            record({'event': 'validation', 'step': step, **result})
            if rank == 0: atomic_json(output/f'val_{step:08d}.json', {'event': 'validation', 'step': step, **result})

        if state['step'] == 0: validation(0)
        phase, launched, timings = None, state['step'], []
        last_checkpoint = node_directory(output, resumed, node) if resumed is not None else None
        for step in range(state['step'], stop_step):
            synchronize(device); start = time.perf_counter(); data_seconds = 0.
            if device.type == 'cuda': torch.cuda.reset_peak_memory_stats(device)
            model.set_step(step)
            stage = stage_of(arch, step)
            optimizer.zero_grad(set_to_none=True)
            scale = set_schedule(optimizer, step, tc)
            sums = torch.zeros(5, dtype=torch.float64, device=device)
            loads = None
            for micro in range(accumulation):
                t = time.perf_counter()
                x, y = train.batch(args.micro_batch, device)
                data_seconds += time.perf_counter()-t
                loss = model(x, y)
                (loss/accumulation).backward()
                terms = model.last_terms
                sums += torch.stack([terms['lm_loss'], loss.detach(), terms['router_balance'], terms['router_z'],
                                     terms['index_loss']]).double()/accumulation
                current = torch.stack(model.last_loads).double()
                loads = current if loads is None else loads+current
            synchronize_gradients(model, None, expert_group, replica_group)
            grad_norm = global_grad_norm(model, expert_group)
            if world > 1:
                dist.all_reduce(sums)
                dist.all_reduce(loads)
            sums /= world
            values = sums.tolist()
            if accumulation*args.micro_batch*arch.sequence_len*world != tc.global_batch_tokens:
                raise RuntimeError('training input-token budget drift')
            if not agree(math.isfinite(grad_norm) and math.isfinite(values[0]), device):
                record({'event': 'nonfinite', 'step': step+1, 'lm_loss': values[0], 'grad_norm': grad_norm})
                phase = 'nonfinite'
                break
            synchronize(device); optimizer_start = time.perf_counter()
            optimizer.step()
            synchronize(device); optimizer_seconds = time.perf_counter()-optimizer_start
            duration = time.perf_counter()-start
            state['step'] = step+1; state['input_tokens'] += tc.global_batch_tokens
            state['next_global_sequence'] = state['input_tokens']//arch.sequence_len
            state['training_flops_estimate'] += stage_flops[stage]; state['training_seconds'] += duration
            memory = torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else 0
            timings.append((duration, data_seconds, optimizer_seconds, memory, stage_flops[stage]))
            if not benchmark and ((step+1) % args.log_every == 0 or step == launched or step+1 == stop_step):
                violation = max_violation(loads)
                record({'event': 'train', 'step': step+1, 'stage': stage, 'input_tokens': state['input_tokens'],
                        'lm_loss': values[0], 'loss': values[1], 'router_balance_loss': values[2],
                        'router_z_loss': values[3], 'index_loss': values[4], 'grad_norm': grad_norm,
                        'lr_multiplier': scale, 'training_flops_estimate': state['training_flops_estimate'],
                        'step_flops_estimate': stage_flops[stage], 'tokens_per_second': tc.global_batch_tokens/duration,
                        'mfu': stage_flops[stage]/(duration*world*peak) if peak else None, 'step_seconds': duration,
                        'data_seconds': data_seconds, 'optimizer_seconds': optimizer_seconds,
                        'gpu_hours': world*state['training_seconds']/3600, 'peak_memory_bytes': memory,
                        'max_violation_mean': statistics.fmean(violation), 'max_violation_max': max(violation),
                        'max_violation_per_layer': violation})
            if state['step'] % tc.val_every == 0 or state['step'] == stop_step: validation(state['step'])
            requested = bool(stop_signal) or (rank == 0 and not benchmark and (output/'STOP').exists())
            stop = not agree(not requested, device) or (args.stop_after and state['step']-launched >= args.stop_after)
            if not benchmark and (state['step'] % tc.checkpoint_every == 0 or state['step'] == stop_step or stop):
                last_checkpoint = save_expert_checkpoint(output, model, optimizer, train, tc, state,
                                                         milestone=not smoke and tc.is_milestone(state['step']))
                if local_rank == 0: prune(output, node, args.keep_local)
            if stop and state['step'] < stop_step:
                if rank == 0 and (output/'STOP').exists(): (output/'STOP').rename(output/f'STOP.consumed-{state["step"]:08d}')
                phase = 'stopped'
                break
        complete = phase is None and not smoke and state['step'] == tc.steps
        if complete:
            # The final checkpoint precedes these evaluations; a restart repeats only the unfinished ones.
            final_bpb = {split: evaluate_bpb_streams(model, tokenizer, data_dir, args.resources, tc.final_bpb_tokens,
                                                     args.micro_batch, rank, world, device, split, stream_world=stream_world)
                         for split in ('train', 'val')}
            if rank == 0: atomic_json(output/'bpb_final.json', final_bpb)
            record({'event': 'final_bpb', 'step': state['step'],
                    **{split+'_bpb': result[split+'_bpb'] for split, result in final_bpb.items()}})
        phase = phase or ('smoke_complete' if smoke else 'evaluating_core' if complete else 'stopped')
        if benchmark and timings:
            measured = timings[min(3, len(timings)-1):]
            memory = torch.tensor(float(max(t[3] for t in measured)), device=device)
            if world > 1: dist.all_reduce(memory, op=dist.ReduceOp.MAX)
            seconds = statistics.median(t[0] for t in measured)
            summary = {'event': 'benchmark', 'cell': arch.cell_id, 'world_size': world,
                       'expert_parallel_size': expert_parallel, 'micro_batch': args.micro_batch,
                       'gradient_accumulation': accumulation, 'global_batch_tokens': tc.global_batch_tokens,
                       'synthetic_data': args.synthetic_data, 'attention': identity['attention'],
                       'measured_steps': len(measured), 'step_seconds': seconds,
                       'data_seconds': statistics.median(t[1] for t in measured),
                       'optimizer_seconds': statistics.median(t[2] for t in measured),
                       'tokens_per_second_per_gpu': tc.global_batch_tokens/seconds/world,
                       'mfu': statistics.median(t[4] for t in measured)/(seconds*world*peak) if peak else None,
                       'gpu_hours_for_budget': world*sum(stage_flops[stage_of(arch, i)] for i in range(tc.steps))
                                               / statistics.median(t[4] for t in measured)*seconds/3600,
                       'peak_memory_gib': memory.item()/2**30}
            if rank == 0:
                print(json.dumps(summary), flush=True)
                if args.output:
                    args.output.mkdir(parents=True, exist_ok=True)
                    atomic_json(args.output/'benchmark.json', summary)
        elif not benchmark:
            write_run_status(output, {'phase': phase, **state,
                             'checkpoint': str(last_checkpoint) if last_checkpoint else None}, rank)
    if complete:
        del model, optimizer
        if device.type == 'cuda': torch.cuda.empty_cache()
        evaluate_pending_core(args, arch, output, node, device, tokenizer, state['step'], tc, rank)
    if world > 1: dist.destroy_process_group()
    if phase == 'nonfinite': sys.exit(NONFINITE_EXIT)


def write_run_status(output, status, rank):
    node, local_rank, _ = topology()
    if rank == 0:
        atomic_json(output/'run_status.json', status)
    if local_rank == 0:
        atomic_json(output/f'status.node{node:03d}.json',
                    {'phase': status['phase'], 'step': status['step'], 'time': time.time()})


def core_result_path(output, step, final_step):
    return output/('core_final.json' if step == final_step else f'core_{step:08d}.json')


def evaluate_pending_core(args, arch, output, node, device, tokenizer, step, tc, rank):
    """Agree on one checkpoint per collective and publish completion after every required result."""
    done, status = set(), None
    if rank == 0:
        # A result file is written before its event. An interrupted write or a rewind can leave
        # a file without an active event, in which case that checkpoint still needs evaluation.
        history = output/'metrics.jsonl'
        if history.is_file():
            with history.open() as lines:
                for event in map(json.loads, filter(str.strip, lines)):
                    if event.get('event') == 'core' and core_result_path(output, event['step'], tc.steps).is_file():
                        done.add(event['step'])
        if (output/'run_status.json').is_file():
            saved = json.loads((output/'run_status.json').read_text())
            if saved['step'] == tc.steps and saved['phase'] in ('evaluating_core', 'training_complete'):
                status = saved

    # Training records live on rank zero. Every node has its own checkpoint files.
    reports = gather((complete_steps(output, node), done, status))
    available = set.intersection(*(set(steps) for steps, _, _ in reports))
    _, done, status = reports[0]
    through = tc.steps if status is not None else step
    pending = [s for s in tc.core_steps() if s <= through and s not in done]
    if status is not None:
        if status['phase'] == 'training_complete' and pending:
            write_run_status(output, {**status, 'phase': 'evaluating_core'}, rank)
        missing = sorted(set(pending) - available)
        if missing:
            raise ValueError(f'scheduled CORE checkpoints missing on one or more nodes: {missing}')
    run_core(args, arch, output, node, device, tokenizer, [s for s in pending if s in available], tc, rank)
    if status is not None:
        if dist.is_initialized():
            dist.barrier()  # Rank zero must finish writing the last result before any watchdog exits.
        write_run_status(output, {**status, 'phase': 'training_complete'}, rank)


def run_core(args, arch, output, node, device, tokenizer, steps, tc, rank):
    """Full CORE of each listed checkpoint, every rank holding the consolidated model."""
    for step in steps:
        model, state = evaluation_model(arch, tc, node_directory(output, step, node), device)
        if state['step'] != step: raise RuntimeError('checkpoint step differs from its directory')
        core_limit = resume_core_limit(state, args.core_max_tokens, arch.sequence_len)
        rows = tc.global_batch_tokens//arch.sequence_len
        model.forward_flops_per_token = main_term_formula(arch, stages(arch)[-1], rows=rows)/tc.global_batch_tokens/3
        # CORE inputs vary in length; compiled kernels specialized to one length (KDA's gated output) run
        # eagerly, with the same arithmetic.
        with torch.compiler.set_stance('force_eager'):
            result = evaluate_core(model, tokenizer, args.resources, device,
                                   tc.core_max_per_task if step < tc.steps else -1, core_max_tokens=core_limit)
        event = {'event': 'core', 'step': step, **result}
        if rank == 0:
            atomic_json(core_result_path(output, step, tc.steps), event)
            append_event(output, event)
            print(json.dumps(event), flush=True)
        del model
        if device.type == 'cuda': torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
