"""Cost proofs of the T3 expert-family cells: per-update training FLOPs, and the token budget they fix.

The audit executes the full-size T3 model on fake tensors (no storage, no data) for one update:
512 packed rows of 2,048 tokens, the forward pass, the loss including routing and indexer terms,
and autograd's actual backward. Each counted operator is charged in two conventions at once.

- **Main term** (sets the budget): matmul-class FLOPs, every product charged at its full rectangular
  shape. Dense attention charges all S keys of each query, DSA its K selected keys, a KDA chunk
  tile its whole C x C square, and every executed weight matmul its forward and actual backward.
  This is the convention of the published Dense T3 records (72Ld^2 + 12SLd + 6dV) and of the
  manifest's Vanilla MoE and Looped estimates; the audit reproduces both exactly, which is what
  makes its Hybrid count comparable with them.
- **Operator ledger** `reference-aten-math-v2` (reported alongside): every floating operator,
  causal edges and chunk pairs only, as in the 49B cost proofs. Optimizer work is excluded from
  both columns here; the main-term convention never charged it.

Routed experts are dispatched with the balanced, shape-determined counts N*k/E: a dropless top-k
layer costs the same whatever the assignment. Hybrid has two stages: `burnin` (dense DSA attention
and a dense teacher for the first 512 updates) and `sparse` (top-256 attention afterwards).
"""
import argparse
from collections import defaultdict
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import time

import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from nexttransformer.models.config import CHUNK_BACKENDS
from nexttransformer.protocol.compute import FORMULA_VERSION, Ledger, attention_rules
from nexttransformer.protocol.fingerprint import ROOT, traced
from nexttransformer.scaling.expert_model import MANIFEST, RoutedExperts, build_expert_model, load_architecture
from nexttransformer.scaling.moe_recipe import manifest_for_cell

MAIN_TERM = "scaling-main-term-v1"
ROWS = 512   # rows of one T3 update: 512 x 2048 = 1,048,576 tokens


class ScalingLedger(Ledger):
    """The operator ledger, plus the main term: each matrix count at its unmasked rectangular shape.

    The parent charges a chunk tile's causal pairs and an attention call's required edges, and
    records the full shape as the padded envelope of the same operator. The matrix share of that
    envelope is the rectangular matrix count: padded * matrix / count, exact for every rule.
    Four operators of the routed FFN are added: the experts' grouped GEMM, the dispatch's
    index_select and top-k's backward scatter (data movement, zero like gather), and the router
    z-loss's logsumexp.
    """
    ZERO = Ledger.ZERO | {"scatter", "index_select"}

    def __init__(self, pair_block=None):
        super().__init__(pair_block)
        self.main = defaultdict(int)
        self.main_ops = defaultdict(int)

    def add(self, name, count, matrix=0, padded=None):
        super().add(name, count, matrix, padded)
        if matrix:
            whole, rest = divmod(int(count if padded is None else padded) * int(matrix), int(count))
            if rest:
                raise RuntimeError(f"nonintegral rectangular matrix count: {name}")
            self.main[self.phase] += whole
            self.main_ops[self.phase + "/" + name] += whole

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = func._schema.name.split("::")[-1]
        if name == "_grouped_mm":
            # Routed experts: rows [M, K] by per-expert matrices [G, K, N], or, for the weight gradient,
            # [K, M] by [M, N] contracted per expert segment of M. Either way 2 x M x K x N.
            result = func(*args, **(kwargs or {}))
            a, b = args[:2]
            if (a.dim(), b.dim()) == (2, 3):
                matrix = 2 * a.shape[0] * a.shape[1] * b.shape[2]
            elif (a.dim(), b.dim()) == (2, 2):
                matrix = 2 * a.shape[0] * a.shape[1] * b.shape[1]
            else:
                raise RuntimeError(f"unaccounted grouped matmul layout: {a.shape} x {b.shape}")
            self.add(str(func), matrix, matrix)
            return result
        if name == "logsumexp":
            # Router z-loss. Charged as its expansion: max, subtract, exp, sum, log and add back.
            result = func(*args, **(kwargs or {}))
            n, rows = args[0].numel(), result.numel()
            self.add(str(func), 2 * (n - rows) + 2 * n + 2 * rows)
            return result
        return super().__torch_dispatch__(func, types, args, kwargs)

    def scaling_report(self):
        report = self.report()
        report["main_term"] = dict(version=MAIN_TERM, phases=dict(self.main), total=sum(self.main.values()),
                                   operators=dict(sorted(self.main_ops.items())))
        return report


def stage_step(arch, stage):
    if stage not in stages(arch):
        raise ValueError(f"{arch.family} has no {stage} stage")
    return 0 if stage == "burnin" else arch.burnin_steps


def stages(arch):
    """Stage names in training order."""
    return ("burnin", "sparse") if arch.family == "kda-dsa" else ("joint",)


def audit(arch, stage, *, rows=ROWS, sequence_len=None):
    """Counts of one update of `rows` packed rows, executed on fake tensors."""
    t = sequence_len or arch.sequence_len
    pair = CHUNK_BACKENDS.get(arch.backend) if arch.family == "kda-dsa" else None
    if pair in (arch.width, arch.heads, arch.head_dim, arch.expert_width, arch.vocab_size, arch.gate_rank,
                arch.conv_size, arch.index_dim, arch.index_heads, arch.routed_experts, arch.top_k, t):
        raise ValueError("a model dimension equals the chunk length; C x C tiles would be ambiguous")
    ledger = ScalingLedger(pair)
    with FakeTensorMode(allow_non_fake_inputs=True):
        model = build_expert_model(replace(arch, sequence_len=max(t, arch.sequence_len)), "cpu")
        model.train()
        model.set_step(stage_step(arch, stage))
        for module in model.modules():
            if isinstance(module, RoutedExperts):
                module.accounting = True
        x = torch.zeros((rows, t), dtype=torch.long)
        with attention_rules(model, ledger, stage), ledger:
            loss = model(x, x)
            ledger.phase = "backward"
            loss.backward()
    report = ledger.scaling_report()
    if report["unknown"]:
        raise RuntimeError(f"uncovered floating operators: {report['unknown']}")
    report.update(stage=stage, rows=rows, sequence_len=t, tokens=rows * t)
    return report


def main_term_formula(arch, stage, *, rows=ROWS, sequence_len=None):
    """The main term derived by hand, as an independent check of the audited graph (integer FLOPs).

    Per token: 6 x executed weight matrices, with the DSA indexer's detached input giving 4 x;
    attention 12 x keys x d (S keys, or K selected); the DSA teacher's forward 2Sd and indexer
    scores 6 x heads x dim x S; KDA's three depthwise convolutions and its chunk algorithm; the
    head 6dV and the smear gate on T - 1 positions.
    """
    t = sequence_len or arch.sequence_len
    d, h, e, k, v = arch.width, arch.expert_width, arch.routed_experts, arch.top_k, arch.vocab_size
    tokens = rows * t
    padded_vocab = -(-v // 64) * 64
    total = 6 * d * padded_vocab * tokens + 6 * 24 * rows * (t - 1)
    for virtual, physical in enumerate(arch.execution_order):
        kind = arch.layout[physical]
        ffn = 8 * d * d if physical == 0 else d * e + (k + 1) * 2 * d * h
        total += 6 * ffn * tokens
        if kind == "attention":
            total += (6 * 4 * d * d + 12 * t * d) * tokens
        elif kind == "dsa":
            ih, idim = arch.index_heads, arch.index_dim
            keys = t if stage == "burnin" else min(arch.sparse_topk, t)
            total += (6 * 4 * d * d + 4 * (d * ih * idim + d * idim + d * ih) + 6 * ih * idim * t
                      + 12 * keys * d + 2 * t * d) * tokens
        else:
            total += (6 * (5 * d * d + d * arch.heads + 2 * d * arch.gate_rank) + 3 * 3 * 2 * arch.conv_size * d) * tokens
            total += rows * arch.heads * kda_chunk_main_term(t, CHUNK_BACKENDS[arch.backend], arch.head_dim)
    return total


def kda_chunk_main_term(t, chunk, dk, dv=None):
    """Main term of one row and head of the registered KDA chunk algorithm (`_kda_chunks`), with backward.

    Forward per chunk: the two C x C score tiles (4C^2 dk), the unit-triangular solve for w and u
    ((dk + dv) C (C - 1)), and the intra-chunk output (2C^2 dv); every chunk after the first reads the
    state twice (4C dk dv) and every chunk but the last writes it (2C dk dv). Backward doubles each
    product; the solve's backward is a second solve plus one C x C product for the matrix gradient.
    """
    dv = dv or dk
    n = -(-t // chunk)
    c = chunk
    products = 4 * c * c * dk * n + 2 * c * c * dv * n + 4 * c * dk * dv * (n - 1) + 2 * c * dk * dv * (n - 1)
    solve = (dk + dv) * c * (c - 1) * n
    return 3 * products + 2 * solve + 2 * c * c * (dk + dv) * n


def plan(arch, per_update, training_flops=10**20, global_batch_tokens=ROWS * 2048):
    """Whole updates whose cumulative main-term FLOPs are nearest the budget; stages in training order."""
    names = stages(arch)
    if arch.family != "kda-dsa":
        updates = round(training_flops / per_update[names[0]])
        counts = {names[0]: updates}
    else:
        burnin = arch.burnin_steps
        sparse = round((training_flops - burnin * per_update["burnin"]) / per_update["sparse"])
        counts = dict(burnin=burnin, sparse=sparse)
    total = sum(counts[s] * per_update[s] for s in names)
    updates = sum(counts.values())
    return dict(updates=updates, tokens=updates * global_batch_tokens, stage_updates=counts,
                cumulative_training_flops=total, relative_error=total / training_flops - 1)


def source_files(executed):
    files = sorted(f for f in executed if f.endswith(".py"))
    digest = {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in files}
    combined = hashlib.sha256(json.dumps(digest, sort_keys=True).encode()).hexdigest()
    return dict(files=digest, sha256=combined)


def proof(cell, manifest=None):
    started = time.monotonic()
    manifest_path = Path(manifest) if manifest else manifest_for_cell(cell)
    manifest_data = json.loads(manifest_path.read_text())
    training_flops = int(manifest_data["trainingFlops"])
    global_batch_tokens = int(manifest_data["globalBatchTokens"])
    records = {}
    with traced() as executed:
        arch = load_architecture(cell, manifest_path)
        for stage in stages(arch):
            records[stage] = audit(arch, stage)
    per_update = {s: r["main_term"]["total"] for s, r in records.items()}
    for stage, record in records.items():
        expected = main_term_formula(arch, stage)
        if record["main_term"]["total"] != expected:
            raise RuntimeError(f"{cell} {stage}: audited main term {record['main_term']['total']} != formula {expected}")
    tokens = ROWS * arch.sequence_len
    summary = {s: dict(main_term_flops_per_token=per_update[s] / tokens,
                       ledger_flops_per_token=r["total"] / tokens,
                       ledger_phases_per_token={k: v / tokens for k, v in r["phases"].items()})
               for s, r in records.items()}
    manifest_digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    return dict(cell=cell, protocol="nextt-scale-2k-v1", main_term_version=MAIN_TERM, ledger_version=FORMULA_VERSION,
                manifest_sha256=manifest_digest, architecture=asdict(arch), torch=torch.__version__,
                audit_seconds=time.monotonic() - started, per_token=summary,
                plan=plan(arch, per_update, training_flops=training_flops, global_batch_tokens=global_batch_tokens),
                stages=records, source=source_files(executed))


def summarize(directory, manifest=None):
    """One table of every proof in `directory`, beside the manifest's planning estimate."""
    manifest_path = Path(manifest) if manifest else MANIFEST
    manifest_data = json.loads(manifest_path.read_text())
    cells = {c["id"]: c for c in manifest_data["cells"]}
    rows = {}
    for path in sorted(Path(directory).glob("*-T[34]-L*.json")):
        record = json.loads(path.read_text())
        row = cells[record["cell"]]
        rows[record["cell"]] = dict(
            family=row["family"], **record["plan"],
            main_term_gflops_per_token={s: v["main_term_flops_per_token"] / 1e9 for s, v in record["per_token"].items()},
            ledger_gflops_per_token={s: v["ledger_flops_per_token"] / 1e9 for s, v in record["per_token"].items()},
            manifest_estimated_updates=row.get("estimatedUpdates"), manifest_sha256=record["manifest_sha256"],
            source_sha256=record["source"]["sha256"], proof=path.name)
    return dict(protocol="nextt-scale-2k-v1", main_term_version=MAIN_TERM, ledger_version=FORMULA_VERSION,
                training_flops=int(manifest_data["trainingFlops"]), cells=rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cells", nargs="+", required=True)
    parser.add_argument("--manifest", type=Path, help="optional scaling manifest path (defaults by cell tier)")
    parser.add_argument("--output", type=Path, required=True, help="directory for one <cell>.json per cell")
    parser.add_argument("--summary", action="store_true", help="then write summary.json over every proof there")
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    for cell in args.cells:
        record = proof(cell, manifest=args.manifest)
        (args.output / f"{cell}.json").write_text(json.dumps(record, indent=2) + "\n")
        p = record["plan"]
        print(json.dumps(dict(cell=cell, **{s: round(v["main_term_flops_per_token"] / 1e9, 6)
                                            for s, v in record["per_token"].items()},
                              updates=p["updates"], tokens=p["tokens"], relative_error=p["relative_error"],
                              seconds=round(record["audit_seconds"], 1))), flush=True)
    if args.summary:
        manifest_for_summary = args.manifest or manifest_for_cell(args.cells[0])
        (args.output / "summary.json").write_text(
            json.dumps(summarize(args.output, manifest=manifest_for_summary), indent=2) + "\n"
        )


if __name__ == "__main__":
    main()
