"""Atomic native checkpoints include exact per-rank best-fit buffers and cursors.

Each rank hashes its payload while torch.save writes it. Rank zero gathers those records, so publishing
complete.json never re-reads the model or rank files.
"""
from pathlib import Path
from dataclasses import asdict
import hashlib
import json
import torch
import torch.distributed as dist
from nexttransformer.runtime.files import atomic_json, sha256
from nexttransformer.runtime.process import rng_state, restore_rng


class _HashingWriter:
    """A binary file that hashes every byte written through it."""

    def __init__(self, path):
        self.file = open(path, 'wb')
        self.digest, self.bytes = hashlib.sha256(), 0

    def write(self, data):
        data = memoryview(data)
        self.digest.update(data)
        self.bytes += len(data)
        return self.file.write(data)

    def flush(self): return self.file.flush()
    def seek(self, *args): return self.file.seek(*args)
    def tell(self): return self.file.tell()
    def __enter__(self): return self
    def __exit__(self, *_): self.file.close()


def _write(directory, name, payload):
    temporary = directory/(name+'.tmp')
    with _HashingWriter(temporary) as writer:
        torch.save(payload, writer)
        record = {'bytes': writer.bytes, 'sha256': writer.digest.hexdigest()}
    temporary.replace(directory/name)
    return record


def save_checkpoint(output, model, optimizer, stream, mc, tc, state, rank, world):
    directory = Path(output)/f'checkpoint_{state["step"]:08d}'
    # Never leave an old completion marker visible while replacing its payload.
    # Rank zero creates the directory before the other ranks write their shard.
    if rank == 0:
        directory.mkdir(parents=True, exist_ok=False)
    if world > 1: dist.barrier()
    files = {f'rank_{rank:04d}.pt': _write(directory, f'rank_{rank:04d}.pt',
             {'optimizer':optimizer.state_dict(), 'rng':rng_state(), 'data':stream.state_dict(),
              'routing_rng':model.routing_rng_state()})}
    if rank == 0:
        files['model.pt'] = _write(directory, 'model.pt',
            {'model':model.state_dict(), 'model_config':asdict(mc), 'train_config':asdict(tc),
             'state':state, 'world_size':world})
    if world > 1: dist.barrier()
    if world > 1:
        gathered = [None]*dist.get_world_size()
        dist.all_gather_object(gathered, files)
        files = dict(sorted((name, item) for records in gathered for name, item in records.items()))
    if rank == 0:
        atomic_json(directory/'complete.json', {'step':state['step'], 'world_size':world, 'files':files})
        atomic_json(Path(output)/'latest.json', {'step':state['step'], 'checkpoint':directory.name})
    if world > 1: dist.barrier()
    return directory


def load_checkpoint(path, model, optimizer=None, stream=None, rank=0, world=1):
    path = Path(path)
    manifest = json.loads((path/'complete.json').read_text())
    if optimizer is not None and manifest['world_size'] != world:
        raise ValueError('optimizer and data sharding require original world size')
    needed = ['model.pt']+([f'rank_{rank:04d}.pt'] if optimizer is not None else [])
    for name in needed:
        item = manifest['files'][name]
        if (path/name).stat().st_size != item['bytes'] or sha256(path/name) != item['sha256']:
            raise ValueError(f'checkpoint checksum mismatch: {name}')
    saved = torch.load(path/'model.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(saved['model'], strict=True)
    if optimizer is not None:
        local = torch.load(path/f'rank_{rank:04d}.pt', map_location='cpu', weights_only=False)
        optimizer.load_state_dict(local['optimizer'])
        stream.load_state_dict(local['data'])
        restore_rng(local['rng'])
        model.restore_routing_rng(local['routing_rng'])
    return saved
