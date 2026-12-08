"""SWDE and FDA long-document information extraction (Based, arXiv 2402.18668; JRT, 2407.05483).

SWDE (1,111 rows, ~1K tokens) is scored by case-insensitive substring containment at both scheduled and final
evaluations. FDA (1,102 field queries across 100 unique PDFs, ~2K tokens) is recorded at final evaluation as the unscored diagnostic probe
`fda_doc_f1`: SQuAD-normalized token-level F1 averaged within each unique `file_name`, then macro-averaged over
the 100 documents so multi-query PDFs do not dominate variance and benign surface affixes receive partial credit.
"""
from collections import defaultdict
import re

import pyarrow.parquet as pq
import torch
import torch.distributed as dist

from moe.evaluation.generate import greedy
from moe.evaluation.score import token_f1
from moe.tokenizer import EOT, Dolma2Tokenizer

DATASETS = {
    "fda": dict(repo="hazyresearch/based-fda", revision="42569d301e12fbcf8d5a69e04e892aa013e20314",
                file="data/validation-00000-of-00001.parquet",
                sha256="8be771261b43c826e39525697ca6b2d84102e5034066781221f171504c1a2542", rows=1102),
    "swde": dict(repo="hazyresearch/based-swde", revision="27f0223028a5d1ce174011051d3d22a5fafda830",
                 file="data/validation-00000-of-00001.parquet",
                 sha256="5a23577a07a8318667d0f1d353a46dda7716c7d60af6a1c8e676b2c56397980a", rows=1111),
}
MAX_NEW_TOKENS = 48


def contains(prediction, label):
    return bool(re.search(re.escape(label), prediction, re.IGNORECASE))


def rows(path, with_doc=False):
    cols = ["file_name", "text", "value"] if with_doc else ["text", "value"]
    table = pq.read_table(path, columns=cols)
    texts = table.column("text").to_pylist()
    values = table.column("value").to_pylist()
    if with_doc:
        files = table.column("file_name").to_pylist()
        return [(t.strip(), v.strip(), f.strip()) for t, v, f in zip(texts, values, files)]
    return [(t.strip(), v.strip()) for t, v in zip(texts, values)]


def doc_macro_f1(predictions, gold_values, doc_names):
    """Average SQuAD token-F1 within each document, then macro-average across unique documents."""
    by_doc = defaultdict(list)
    for pred, gold, doc in zip(predictions, gold_values, doc_names):
        by_doc[doc].append(token_f1(pred, gold))
    if not by_doc:
        return 0.0
    return sum(sum(vals) / len(vals) for vals in by_doc.values()) / len(by_doc)


@torch.no_grad()
def evaluate(model, paths, device, *, final=True, limit=None, batch_size=8):
    """paths: {task: parquet path}. Evaluates `swde` (and `fda_doc_f1` when final=True and 'fda' in paths)."""
    tokenizer = Dolma2Tokenizer()
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    vocab = min(tokenizer.vocab_size, model.config.vocab_size)
    result = {}

    def stop(j, generated):
        return "\n" in tokenizer.decode(generated)

    if "swde" in paths:
        data = rows(paths["swde"], with_doc=False)[:limit]
        mine = list(range(rank, len(data), world))
        prompts = tokenizer.encode([data[i][0] for i in mine], prepend=EOT) if mine else []
        outputs = greedy(model, prompts, device, max_new_tokens=MAX_NEW_TOKENS, batch_size=batch_size,
                         done=stop, vocab=vocab)
        correct = torch.zeros(len(data), dtype=torch.float64, device=device)
        for i, ids in zip(mine, outputs):
            prediction = tokenizer.decode([t for t in ids if t != EOT]).split("\n")[0]
            correct[i] = float(contains(prediction, data[i][1]))
        if world > 1:
            dist.all_reduce(correct)
        result["swde"] = correct.mean().item()

    if final and "fda" in paths:
        data = rows(paths["fda"], with_doc=True)[:limit]
        mine = list(range(rank, len(data), world))
        prompts = tokenizer.encode([data[i][0] for i in mine], prepend=EOT) if mine else []
        outputs = greedy(model, prompts, device, max_new_tokens=MAX_NEW_TOKENS, batch_size=batch_size,
                         done=stop, vocab=vocab)
        f1s = torch.zeros(len(data), dtype=torch.float64, device=device)
        for i, ids in zip(mine, outputs):
            prediction = tokenizer.decode([t for t in ids if t != EOT]).split("\n")[0]
            f1s[i] = float(token_f1(prediction, data[i][1]))
        if world > 1:
            dist.all_reduce(f1s)
        by_doc = defaultdict(list)
        for (_, _, doc), score_val in zip(data, f1s.tolist()):
            by_doc[doc].append(score_val)
        result["fda_doc_f1"] = sum(sum(v) / len(v) for v in by_doc.values()) / len(by_doc) if by_doc else 0.0

    return result
