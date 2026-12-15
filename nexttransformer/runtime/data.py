"""Upstream BOS-bestfit rows, with exact rank-local checkpoint state.

The algorithm and tie order match nanochat.dataloader. Row generation never
depends on microbatch size; each rank consumes the same rows per global update.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from nexttransformer.runtime.files import sha256, VALIDATION_SHARD, DATA_REVISION
from nexttransformer.runtime.resources import verify_upstream_sources


def tokenizer_fingerprint(resources):
    root = Path(resources)/'tokenizer'
    return hashlib.sha256(''.join(sha256(root/name) for name in ('tokenizer.pkl', 'token_bytes.pt')).encode()).hexdigest()


def data_inventory(data_dir):
    return [(p.name, p.stat().st_size) for p in sorted(Path(data_dir).glob('*.parquet'))]


def inventory_fingerprint(inventory):
    return hashlib.sha256(json.dumps(inventory, separators=(',', ':')).encode()).hexdigest()


def pack_buffer(buffer):
    """Lossless checkpoint form of pending documents: flattened token ids and document lengths.

    Token ids fit in int32, so a tensor copies and pickles far faster than a list of lists.
    """
    lengths = torch.tensor([len(document) for document in buffer], dtype=torch.int64)
    tokens = (torch.cat([torch.tensor(document, dtype=torch.int32) for document in buffer]) if buffer
              else torch.empty(0, dtype=torch.int32))
    return {'tokens': tokens, 'lengths': lengths}


def unpack_buffer(buffer):
    """Document lists from packed form; checkpoints written before the tensor format are lists."""
    if isinstance(buffer, list):
        return [list(document) for document in buffer]
    tokens, lengths = buffer['tokens'], buffer['lengths']
    lengths = lengths.tolist() if torch.is_tensor(lengths) else list(lengths)
    if not torch.is_tensor(tokens) or tokens.dtype != torch.int32 or sum(lengths) != tokens.numel():
        raise ValueError('checkpointed data buffer is not a valid token tensor')
    documents, start = [], 0
    for length in lengths:
        documents.append(tokens[start:start+length].tolist())
        start += length
    return documents


def verify_resources(resources, data_dir=None):
    resources = Path(resources)
    record = json.loads((resources/'native_manifest.json').read_text())
    if record['data_revision'] != DATA_REVISION or record['tokenizer_sha256'] != tokenizer_fingerprint(resources):
        raise ValueError('native resource provenance mismatch')
    data_dir = Path(data_dir) if data_dir is not None else resources/'base_data_climbmix'
    if inventory_fingerprint(data_inventory(data_dir)) != record['data_inventory_sha256']:
        raise ValueError('native dataset file inventory differs from the pinned manifest')
    if sha256(data_dir/VALIDATION_SHARD) != record['validation_sha256']:
        raise ValueError('native validation shard checksum differs')
    verify_upstream_sources(Path(__file__).resolve().parents[2], record['upstream_sources'])
    return record, sha256(resources/'native_manifest.json')


class BestFitStream:
    def __init__(self, data_dir, tokenizer, split, rank=0, world=1, sequence_len=2048,
                 buffer_size=1000, tokenizer_batch_size=128, tokenizer_threads=4):
        self.paths = sorted(Path(data_dir).glob('*.parquet'))
        if not self.paths or self.paths[-1].name != VALIDATION_SHARD:
            raise ValueError('native data requires the pinned final validation shard')
        self.paths = self.paths[:-1] if split == 'train' else self.paths[-1:]
        if split not in ('train', 'val') or not self.paths:
            raise ValueError('invalid split or no training shards')
        self.tokenizer, self.split = tokenizer, split
        self.rank, self.world = rank, world
        self.sequence_len, self.buffer_size = sequence_len, buffer_size
        self.tokenizer_batch_size, self.tokenizer_threads = tokenizer_batch_size, tokenizer_threads
        self.cursor = dict(pq_idx=0, rg_idx=rank, document_offset=0, epoch=1)
        self.buffer = []
        self.rows = 0
        self._loaded_key, self._texts = None, None
        self._pq_idx, self._pf = None, None
        self._len_arr = np.empty(max(buffer_size + tokenizer_batch_size, 16), dtype=np.int32)
        self._len_count = 0
        self._len_buf_id = id(self.buffer)
        self.identity = hashlib.sha256(json.dumps({
            'files': [(p.name, p.stat().st_size) for p in self.paths], 'rank':rank, 'world':world,
            'sequence_len': sequence_len, 'split':split, 'buffer':buffer_size,
            'tokenizer_batch_size':tokenizer_batch_size}, sort_keys=True).encode()).hexdigest()

    def _sync_lengths(self):
        n = len(self.buffer)
        if n > self._len_arr.shape[0]:
            self._len_arr = np.empty(max(n, self._len_arr.shape[0] * 2), dtype=np.int32)
        if n:
            self._len_arr[:n] = [len(doc) for doc in self.buffer]
        self._len_count = n
        self._len_buf_id = id(self.buffer)

    def _documents(self):
        c = self.cursor
        while True:
            if c['pq_idx'] >= len(self.paths):
                c.update(pq_idx=0, rg_idx=self.rank, document_offset=0, epoch=c['epoch']+1)
            key = (c['pq_idx'], c['rg_idx'], c['epoch'])
            if self._loaded_key != key:
                if self._pq_idx != c['pq_idx'] or self._pf is None:
                    self._pf = pq.ParquetFile(self.paths[c['pq_idx']])
                    self._pq_idx = c['pq_idx']
                if c['rg_idx'] >= self._pf.num_row_groups:
                    c.update(pq_idx=c['pq_idx']+1, rg_idx=self.rank, document_offset=0)
                    continue
                self._texts = self._pf.read_row_group(c['rg_idx']).column('text').to_pylist()
                self._loaded_key = key
            start = c['document_offset']
            batch = self._texts[start:start+self.tokenizer_batch_size]
            c['document_offset'] += len(batch)
            if c['document_offset'] >= len(self._texts):
                c.update(rg_idx=c['rg_idx']+self.world, document_offset=0)
            if batch: return batch

    def _pop_best(self, remaining):
        if self._len_count != len(self.buffer) or self._len_buf_id != id(self.buffer):
            self._sync_lengths()
        if len(self.buffer) < self.buffer_size:
            bos = self.tokenizer.get_bos_token_id()
            while len(self.buffer) < self.buffer_size:
                encoded = self.tokenizer.encode(self._documents(), prepend=bos,
                                                num_threads=self.tokenizer_threads)
                if encoded:
                    n = self._len_count
                    k = len(encoded)
                    self.buffer.extend(encoded)
                    if n + k > self._len_arr.shape[0]:
                        grown = np.empty(max(n + k, self._len_arr.shape[0] * 2), dtype=np.int32)
                        grown[:n] = self._len_arr[:n]
                        self._len_arr = grown
                    self._len_arr[n:n + k] = [len(doc) for doc in encoded]
                    self._len_count = n + k
        n = self._len_count
        arr = self._len_arr[:n]
        masked = np.where((arr > 0) & (arr <= remaining), arr, 0)
        best_idx = int(masked.argmax())
        if masked[best_idx] == 0:
            best_idx = int(arr.argmin())
        doc = self.buffer.pop(best_idx)
        if best_idx < n - 1:
            self._len_arr[best_idx:n - 1] = self._len_arr[best_idx + 1:n]
        self._len_count = n - 1
        return doc

    def _row(self):
        capacity = self.sequence_len+1
        row = []
        while len(row) < capacity:
            remaining = capacity-len(row)
            row.extend(self._pop_best(remaining)[:remaining])
        self.rows += 1
        return row

    def _fill_row(self, dest):
        capacity = self.sequence_len+1
        filled = 0
        while filled < capacity:
            remaining = capacity-filled
            doc = self._pop_best(remaining)
            take = len(doc) if len(doc) < remaining else remaining
            dest[filled:filled+take] = doc[:take]
            filled += take
        self.rows += 1

    def skip_rows(self, count):
        """Advance `count` packed rows without copying tokens or allocating batch tensors."""
        capacity = self.sequence_len+1
        for _ in range(count):
            filled = 0
            while filled < capacity:
                remaining = capacity-filled
                doc = self._pop_best(remaining)
                filled += len(doc) if len(doc) < remaining else remaining
            self.rows += 1

    def _host_batch(self, batch_size, pin_memory=False):
        seq = self.sequence_len
        x = torch.empty((batch_size, seq), dtype=torch.long, pin_memory=pin_memory)
        y = torch.empty((batch_size, seq), dtype=torch.long, pin_memory=pin_memory)
        if batch_size:
            x_np, y_np = x.numpy(), y.numpy()
            row_np = np.empty(seq+1, dtype=np.int64)
            for r in range(batch_size):
                self._fill_row(row_np)
                x_np[r] = row_np[:-1]
                y_np[r] = row_np[1:]
        return x, y

    def batch(self, batch_size, device):
        x, y = self._host_batch(batch_size, pin_memory=(device.type == 'cuda'))
        return x.to(device, non_blocking=True), y.to(device, non_blocking=True)

    def batches(self, batch_size, device):
        while True: yield self.batch(batch_size, device)

    def state_dict(self):
        return dict(identity=self.identity, cursor=dict(self.cursor), buffer=pack_buffer(self.buffer), rows=self.rows)

    def load_state_dict(self, state):
        if state['identity'] != self.identity: raise ValueError('data stream configuration changed on resume')
        self.cursor, self.buffer, self.rows = dict(state['cursor']), unpack_buffer(state['buffer']), state['rows']
        self._loaded_key, self._texts = None, None
        self._pq_idx, self._pf = None, None
        self._sync_lengths()
