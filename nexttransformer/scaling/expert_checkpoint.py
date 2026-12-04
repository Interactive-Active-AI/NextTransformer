"""Checkpoints of expert-parallel T3 runs, in the layout of `nexttransformer.scaling.checkpoint`.

checkpoint_<step>/node_<n>/ holds `model.pt` (the replicated parameters, configurations and run state,
written once per node), one `rank_<r>.pt` per rank (its optimizer shard, RNG states and data cursor, and,
for the ranks of the first expert group, their routed-expert banks; the other groups hold replicas of the
same banks) and `complete.json` (sizes and SHA-256 of every node's files). A run resumes on the same
rank layout; `consolidated_state` rebuilds the one-rank state dict from a node's files.
"""
from dataclasses import asdict
import json
import socket

import torch
import torch.distributed as dist

from nexttransformer.runtime.files import atomic_json, sha256
from nexttransformer.runtime.process import restore_rng, rng_state
from nexttransformer.scaling.checkpoint import agree, gather, node_directory, topology
from nexttransformer.scaling.expert_optimizer import EXPERT_BANKS


def split_state(model):
    state = model.state_dict()
    experts = {name: tensor for name, tensor in state.items() if name.endswith(EXPERT_BANKS)}
    return {name: tensor for name, tensor in state.items() if name not in experts}, experts


def save_expert_checkpoint(output, model, optimizer, stream, train_config, state, milestone=False):
    node, local_rank, local_world = topology()
    rank, world = (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)
    directory = node_directory(output, state['step'], node)
    if local_rank == 0:
        directory.mkdir(parents=True, exist_ok=False)
    if world > 1:
        dist.barrier()
    files = {}

    def write(name, payload):
        temporary = directory/(name+'.tmp')
        torch.save(payload, temporary)
        temporary.replace(directory/name)
        files[name] = {'bytes': (directory/name).stat().st_size, 'sha256': sha256(directory/name)}

    replicated, experts = split_state(model)
    parallel = model.routed_layers[0].parallel
    write(f'rank_{rank:04d}.pt', {'experts': experts if local_rank < parallel else None,
                                   'optimizer': optimizer.state_dict(), 'rng': rng_state(),
                                   'data': stream.state_dict(), 'optimizer_step': model.optimizer_step})
    if local_rank == 0:
        write('model.pt', {'model': replicated, 'architecture': asdict(model.arch), 'train_config': asdict(train_config),
                           'state': state, 'world_size': world, 'local_world_size': local_world,
                           'expert_parallel_size': model.routed_layers[0].parallel})
    nodes = {}
    for entry in gather({'node': node, 'host': socket.gethostname(), 'files': files}):
        nodes.setdefault(f"{entry['node']:03d}", {'host': entry['host'], 'files': {}})['files'].update(entry['files'])
    if local_rank == 0:
        atomic_json(directory/'complete.json', {'step': state['step'], 'world_size': world, 'local_world_size': local_world,
                                                'milestone': milestone, 'nodes': dict(sorted(nodes.items()))})
    if world > 1:
        dist.barrier()
    return directory


def load_expert_checkpoint(output, step, model, optimizer, stream, device):
    node, local_rank, local_world = topology()
    rank, world = (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)
    directory = node_directory(output, step, node)
    try:
        manifest = json.loads((directory/'complete.json').read_text())
        files = manifest['nodes'][f'{node:03d}']['files']
        layout = (manifest['world_size'], manifest['local_world_size']) == (world, local_world)
        parallel = model.routed_layers[0].parallel
        owner_rank = rank - local_rank + (local_rank % parallel)
        needed = sorted({f'rank_{rank:04d}.pt', f'rank_{owner_rank:04d}.pt', 'model.pt'})
        ok = layout and all((directory/name).stat().st_size == files[name]['bytes'] and
                            sha256(directory/name) == files[name]['sha256'] for name in needed)
    except (OSError, KeyError, ValueError):
        ok = False
    if not agree(ok, device):
        raise ValueError(f'checkpoint {step} is missing, has another rank layout or fails its checksum on some rank')
    saved = torch.load(directory/'model.pt', map_location='cpu', weights_only=False, mmap=True)
    local = torch.load(directory/f'rank_{rank:04d}.pt', map_location='cpu', weights_only=False)
    if saved['architecture'] != asdict(model.arch) or saved['expert_parallel_size'] != model.routed_layers[0].parallel:
        raise ValueError('checkpoint architecture or expert layout differs from this run')
    experts = local['experts'] if local_rank < parallel else torch.load(
        directory/f'rank_{owner_rank:04d}.pt', map_location='cpu', weights_only=False, mmap=True)['experts']
    model.load_state_dict({**saved['model'], **experts}, strict=True)
    model.set_step(local['optimizer_step'])
    optimizer.load_state_dict(local['optimizer'])
    stream.load_state_dict(local['data'])
    restore_rng(local['rng'])
    return saved


def consolidated_state(directory):
    """The one-rank state dict of a checkpoint: replicated parameters and every rank's expert banks in order."""
    saved = torch.load(directory/'model.pt', map_location='cpu', weights_only=False, mmap=True)
    # The first P ranks on any node form that node's first expert group and hold every expert shard once.
    ranks = sorted(directory.glob('rank_*.pt'))[:saved['expert_parallel_size']]
    if len(ranks) != saved['expert_parallel_size']:
        raise ValueError('checkpoint directory does not hold a complete expert group')
    banks = [torch.load(path, map_location='cpu', weights_only=False, mmap=True)['experts'] for path in ranks]
    state = dict(saved['model'])
    for name in banks[0]:
        state[name] = torch.cat([shard[name] for shard in banks])
    return state, saved
