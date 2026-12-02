"""2K scaling-stage pretraining for MoE and Looped MoE families via Megatron-Core EP.

--dry-run prints the plan, --smoke-steps runs a bounded test. Formal runs enforce full
CORE-22 context, pinned data/tokenizer verification, deterministic BestFitStream cursors
and EP-safe evaluation and checkpointing.
"""
from nexttransformer.runtime.site import add_runtime_arguments, bootstrap_runtime
import argparse
from contextlib import nullcontext
from dataclasses import asdict
import fcntl
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import socket
import statistics
import sys
import time
import csv

import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint
import yaml

from nanochat.core_eval import evaluate_example
from nanochat.flash_attention import USE_FA3
from nanochat.loss_eval import evaluate_bpb as upstream_bpb
from nanochat.tokenizer import RustBPETokenizer
from nexttransformer.evaluation.context import add_core_max_tokens, check_full_context, core_context, resume_core_limit
from nexttransformer.evaluation.core import inference_view
from nexttransformer.evaluation.metrics import verify_core
from nexttransformer.native.optimizer import set_schedule
from nexttransformer.runtime.data import BestFitStream, verify_resources
from nexttransformer.runtime.files import atomic_json
from nexttransformer.runtime.process import (append_event, autocast, initial_state, reduce_sum, restore_rng,
                                             rewind_events, rng_state, source_manifest, synchronize)
from nexttransformer.runtime.tracking import start_tracker
from nexttransformer.runtime.tracking_auth import preflight
from nexttransformer.scaling.checkpoint import (agree, common_step, complete_steps, gather, node_directory, prune,
                                                set_aside_after, topology)
from nexttransformer.scaling.megatron_moe import build_model, cached_expert_weights, set_aux_loss_scale
from nexttransformer.scaling.megatron_optimizer import build_optimizer, clip_grad_norm_
from nexttransformer.scaling.moe_recipe import load_moe_config, model_record, moe_config_hash

PEAK_FLOPS = (("B200", 2250e12), ("H200", 989e12), ("H100", 989e12), ("H800", 989e12), ("H20", 148e12),
              ("A100", 312e12), ("A800", 312e12), ("L40S", 362e12))
NONFINITE_EXIT = 3
stop_signal = []


def _bootstrap_cli(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--dry-run" in argv or "--help" in argv or "-h" in argv:
        return
    if not any(a == "--site-config" or a.startswith("--site-config=") or
               a == "--runtime-dir" or a.startswith("--runtime-dir=") for a in argv):
        if not os.environ.get("NANOCHAT_RUNTIME"):
            out_dir = None
            for i, a in enumerate(argv):
                if a == "--output" and i + 1 < len(argv):
                    out_dir = Path(argv[i + 1]).expanduser().resolve().parent
                    break
                if a.startswith("--output="):
                    out_dir = Path(a.split("=", 1)[1]).expanduser().resolve().parent
                    break
            os.environ["NANOCHAT_RUNTIME"] = str(out_dir or (Path.cwd() / ".agent-work/runtime"))
    bootstrap_runtime(argv)


def peak_flops(device):
    if device.type != "cuda":
        return None
    name = torch.cuda.get_device_name(device)
    return next((peak for key, peak in PEAK_FLOPS if key in name), None)


def data_identity(record):
    keys = ("data_revision", "data_inventory_sha256", "validation_sha256", "tokenizer_sha256")
    return hashlib.sha256(json.dumps({k: record[k] for k in keys}, sort_keys=True).encode()).hexdigest()


def check_nodes(identity):
    node, _, _ = topology()
    entries = gather({"node": node, "host": socket.gethostname(), **identity})
    for key in identity:
        values = {}
        for entry in entries:
            values.setdefault(json.dumps(entry[key]), set()).add(entry["host"])
        if len(values) > 1:
            raise ValueError(f"nodes disagree on {key}: " + "; ".join(f"{sorted(h)} {v}" for v, h in values.items()))
    return {f"{e['node']:03d}": e["host"] for e in entries}


def request_stop(number, frame):
    stop_signal.append(number)
    signal.signal(number, signal.SIG_DFL)


def archive_records(output):
    archive = Path(output) / "restarts" / str(time.time_ns())
    for path in Path(output).iterdir():
        if path.is_file() and path.suffix in (".json", ".jsonl") and not path.name.startswith("status.node"):
            archive.mkdir(parents=True, exist_ok=True)
            try:
                path.rename(archive / path.name)
            except FileNotFoundError:
                pass


def build_ep_process_groups(rank, world, ep):
    from megatron.core.process_groups_config import ProcessGroupCollection
    if ep < 1 or world % ep:
        raise ValueError(f"world_size ({world}) must be divisible by ep ({ep})")
    pg = ProcessGroupCollection()
    if world == 1:
        single = dist.group.WORLD
        for name in (
            "tp", "pp", "mp", "embd", "pos_embd", "cp", "tp_cp", "hcp", "ep", "expt_tp",
            "tp_ep", "tp_ep_pp", "tp_ep_pp_with_egtp_remat", "tp_dp_cp", "dp", "dp_gtp_remat",
            "dp_cp", "dp_cp_gtp_remat", "dp_cp_ag", "gtp_remat", "expt_gtp_remat", "expt_dp",
            "expt_dp_gtp_remat", "expt_dp_ag", "intra_dp_cp", "intra_expt_dp",
            "inter_dist_opt", "intra_dist_opt",
        ):
            setattr(pg, name, single)
        return pg
    self_pg = None
    for r in range(world):
        g = dist.new_group([r])
        if r == rank:
            self_pg = g
    ep_pg = None
    for d in range(world // ep):
        g = dist.new_group(list(range(d * ep, (d + 1) * ep)))
        if d == rank // ep:
            ep_pg = g
    expt_dp_pg = None
    for e in range(ep):
        g = dist.new_group(list(range(e, world, ep)))
        if e == rank % ep:
            expt_dp_pg = g
    for name in ("tp", "pp", "mp", "embd", "pos_embd", "cp", "tp_cp", "hcp", "expt_tp", "tp_ep_pp",
                 "tp_ep_pp_with_egtp_remat", "gtp_remat", "expt_gtp_remat", "inter_dist_opt", "intra_dist_opt"):
        setattr(pg, name, self_pg)
    for name in ("ep", "tp_ep"):
        setattr(pg, name, ep_pg)
    for name in ("dp", "dp_cp", "tp_dp_cp", "intra_dp_cp", "dp_gtp_remat", "dp_cp_gtp_remat", "dp_cp_ag"):
        setattr(pg, name, dist.group.WORLD)
    for name in ("expt_dp", "intra_expt_dp", "expt_dp_gtp_remat", "expt_dp_ag"):
        setattr(pg, name, expt_dp_pg)
    return pg


def save_ep_checkpoint(output, model, optimizer, stream, mc, tc, state, ep, milestone=False):
    node, local_rank, local_world = topology()
    rank, world = (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)
    directory = node_directory(output, state["step"], node)
    if local_rank == 0:
        directory.mkdir(parents=True, exist_ok=False)
    if world > 1:
        dist.barrier()
    tmp = directory / f"rank_{rank:04d}.pt.tmp"
    final = directory / f"rank_{rank:04d}.pt"
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "rng": rng_state(),
        "data": stream.state_dict(),
        "routing_rng": model.routing_rng_state(),
    }, tmp)
    tmp.replace(final)
    # Publish a resumable checkpoint only after every rank has renamed its shard.
    if world > 1:
        dist.barrier()
    if local_rank == 0:
        atomic_json(directory / "meta.json", {
            "model_config": model_record(mc),
            "train_config": asdict(tc),
            "state": state,
            "world_size": world,
            "ep": ep,
            "local_world_size": local_world,
        })
        atomic_json(directory / "complete.json", {
            "step": state["step"],
            "world_size": world,
            "ep": ep,
            "local_world_size": local_world,
            "milestone": milestone,
        })
    if world > 1:
        dist.barrier()
    return directory.parent


def load_ep_checkpoint(output, step, model, optimizer, stream, device):
    node, _, _ = topology()
    rank = dist.get_rank() if dist.is_initialized() else 0
    directory = node_directory(output, step, node)
    meta = json.loads((directory / "meta.json").read_text())
    payload = torch.load(directory / f"rank_{rank:04d}.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model"])
    optimizer.load_state_dict(payload["optimizer"])
    for group in optimizer.param_groups:
        for param in group["params"]:
            st = optimizer.state.get(param)
            if st:
                for k, v in st.items():
                    if torch.is_tensor(v) and v.device != param.device:
                        st[k] = v.to(device=param.device)
    stream.load_state_dict(payload["data"])
    model.restore_routing_rng(payload["routing_rng"])
    restore_rng(payload["rng"])
    return meta


class _EvalBPBModel(torch.nn.Module):
    def __init__(self, model, device):
        super().__init__()
        self.model = model
        self.device = device

    def get_device(self):
        return self.device

    def forward(self, x, y, loss_reduction="none"):
        with autocast(self.device):
            return self.model(x, y, loss_reduction=loss_reduction)


class _EvalCoreModel(torch.nn.Module):
    def __init__(self, model, max_tokens, device):
        super().__init__()
        self.view = inference_view(model, max_tokens)
        self.max_seq_len = max_tokens
        self.device = device
        self.longest = 0

    def forward(self, input_ids):
        self.longest = max(self.longest, input_ids.size(1))
        with autocast(self.device):
            return self.view(input_ids)


@torch.no_grad()
def evaluate_bpb_ep(model, tokenizer, data_dir, resources, tokens, batch, rank, world, device, split="val"):
    seq_len = model.moe_recipe.sequence_len
    denominator = batch * world * seq_len
    if tokens % denominator:
        raise ValueError(f"BPB token budget ({tokens}) must divide eval batch ({denominator})")
    stream = BestFitStream(data_dir, tokenizer, split, rank, world, seq_len)
    token_bytes = torch.load(Path(resources) / "tokenizer/token_bytes.pt", map_location=device, weights_only=True)
    was_training = model.training
    model.eval()
    synchronize(device)
    start = time.perf_counter()
    try:
        value = upstream_bpb(_EvalBPBModel(model, device), stream.batches(batch, device), tokens // denominator, token_bytes)
        synchronize(device)
        return {
            "input_tokens": tokens,
            "val_bpb" if split == "val" else "train_bpb": value,
            "seconds": time.perf_counter() - start,
            "split": split,
            "protocol": "nanochat_bos_bestfit",
        }
    finally:
        model.train(was_training)


@torch.no_grad()
def evaluate_core_ep(model, tokenizer, resources, device, max_per_task=-1, *, core_max_tokens=None):
    verify_core(resources)
    resources = Path(resources).resolve()
    os.environ["NANOCHAT_BASE_DIR"] = str(resources)
    if max_per_task <= 0:
        check_full_context(model.moe_recipe, core_max_tokens)
    eval_bundle_dir = resources / "eval_bundle"
    tasks = yaml.safe_load((eval_bundle_dir / "core.yaml").read_text(encoding="utf-8"))["icl_tasks"]
    random_baselines = {}
    with (eval_bundle_dir / "eval_meta_data.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            random_baselines[row["Eval Task"]] = float(row["Random baseline"])
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    scorer = _EvalCoreModel(model, core_max_tokens, device)
    dummy = torch.zeros((1, 8), dtype=torch.long, device=device)
    was_training = model.training
    model.eval()
    synchronize(device)
    start = time.perf_counter()
    results = {}
    centered_results = {}
    try:
        for task in tasks:
            label = task["label"]
            task_meta = {
                "task_type": task["icl_task_type"],
                "dataset_uri": task["dataset_uri"],
                "num_fewshot": task["num_fewshot"][0],
                "continuation_delimiter": task.get("continuation_delimiter", " "),
            }
            data_path = eval_bundle_dir / "eval_data" / task_meta["dataset_uri"]
            data = [json.loads(line.strip()) for line in data_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            random.Random(1337).shuffle(data)
            if max_per_task > 0:
                data = data[:max(max_per_task, task_meta["num_fewshot"] + 1)]
            correct = torch.zeros(len(data), dtype=torch.float32, device=device)
            for base in range(0, len(data), world):
                idx = base + rank
                if idx < len(data):
                    correct[idx] = float(evaluate_example(idx, scorer, tokenizer, data, device, task_meta))
                else:
                    # Keep every EP rank in exact all-to-all lockstep on the tail chunk.
                    with autocast(device):
                        _ = scorer.view(dummy)
            if world > 1:
                dist.barrier()
                dist.all_reduce(correct, op=dist.ReduceOp.SUM)
            accuracy = correct.mean().item()
            results[label] = accuracy
            rb = random_baselines[label]
            centered_results[label] = (accuracy - 0.01 * rb) / (1.0 - 0.01 * rb)
        longest = torch.tensor(scorer.longest, device=device)
        if world > 1:
            dist.all_reduce(longest, op=dist.ReduceOp.MAX)
        synchronize(device)
        core_metric = sum(centered_results.values()) / len(centered_results)
        return {
            "results": results,
            "centered_results": centered_results,
            "core_metric": core_metric,
            "coreContext": core_context(model.moe_recipe.sequence_len, core_max_tokens, int(longest.item())),
            "seconds": time.perf_counter() - start,
            "full_core": max_per_task <= 0,
            "entries": len(tasks),
        }
    finally:
        model.train(was_training)


def _set_router_tracking(model, enabled):
    for m in model.modules():
        if hasattr(m, "track_load"):
            m.track_load = enabled


def _collect_router_stats(model, device):
    imbalances = []
    for block in model.transformer.h:
        mlp = getattr(block, "mlp", None)
        engine = getattr(mlp, "engine", None)
        router = getattr(engine, "router", None)
        load = getattr(router, "last_load", None)
        if load is None:
            continue
        vec = load.to(device=device, dtype=torch.float64)
        if dist.is_initialized() and dist.get_world_size() > 1:
            dist.all_reduce(vec, op=dist.ReduceOp.SUM)
        mean = vec.mean().clamp_min(1.0)
        imbalances.append((vec.max() / mean).item())
    if not imbalances:
        return None, None
    return max(imbalances), statistics.mean(imbalances)


def main(argv=None):
    _bootstrap_cli(argv)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    add_runtime_arguments(parser)
    add_core_max_tokens(parser)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--world-size", type=int, default=8, help="dry-run planning only; runtime uses WORLD_SIZE")
    parser.add_argument("--ep", type=int, default=8)
    parser.add_argument("--eval-micro-batch", type=int, default=0, help="0 uses --micro-batch")
    parser.add_argument("--recompute-policy", choices=("block", "attention"), default="block",
                        help="attention preserves MoE router, dispatch and expert activations for backward")
    parser.add_argument("--benchmark-no-checkpoint", action="store_true",
                        help="skip large optimizer checkpoints only in a fresh, bounded smoke benchmark")
    parser.add_argument("--recompute-layers", type=int, default=-1, help="-1 recomputes all unique blocks")
    parser.add_argument("--cache-expert-weights", action="store_true",
                        help="reuse BF16 expert weight packs across microbatches and core passes within each update")
    parser.add_argument("--no-grouped-gemm", action="store_true", help="use SequentialMLP instead of CUTLASS grouped_mm")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", default="never")
    parser.add_argument("--allow-source-change", action="store_true")
    parser.add_argument("--smoke-steps", type=int, default=0)
    parser.add_argument("--smoke-val-tokens", type=int, default=0)
    parser.add_argument("--smoke-core-per-task", type=int, default=0)
    parser.add_argument("--stop-after", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--keep-local", type=int, default=3)
    args = parser.parse_args(argv)
    args.micro_batch = int(args.micro_batch or 4)
    eval_batch = args.eval_micro_batch or args.micro_batch
    if args.benchmark_no_checkpoint and (args.smoke_steps <= 0 or args.stop_after or args.resume != "never"):
        parser.error("--benchmark-no-checkpoint needs a fresh bounded smoke run without --stop-after")
    if args.cache_expert_weights and args.no_grouped_gemm:
        parser.error("--cache-expert-weights requires grouped GEMM")
    if args.log_every < 1:
        parser.error("--log-every must be positive")
    if args.resume not in ("never", "auto") and not args.resume.isdigit():
        parser.error("--resume takes never, auto or a step")
    if args.keep_local < 2:
        parser.error("--keep-local must keep at least two checkpoints")
    mc, tc = load_moe_config(args.config)
    est = mc.estimate()
    wc = mc.weight_counts()
    if args.dry_run:
        accum = tc.accumulation(mc, args.world_size, args.micro_batch)
        print(json.dumps({
            "model": model_record(mc),
            "train": asdict(tc),
            "config_sha256": moe_config_hash(mc, tc),
            "weight_counts": wc,
            "steps": tc.steps,
            "accumulation": accum,
            "ep": args.ep,
            "flops_per_token_main_term": est["flops_per_token_main_term"],
            "total_training_flops_main_term": est["flops_per_token_main_term"] * tc.total_tokens,
            "validation_events": len(tc.validation_steps()),
            "core_steps": tc.core_steps(),
        }, indent=2))
        return

    smoke = bool(args.smoke_steps)
    output = args.output or args.runtime_dir / "runs" / (args.run_name or ("scaling_" + args.config.stem))
    for number in (signal.SIGTERM, signal.SIGINT):
        signal.signal(number, request_stop)
    if int(os.environ.get("RANK", "0")) == 0:
        preflight(args.wandb_mode)
    if not args.resources:
        raise ValueError("specify --resources or runtime_dir/site-config")

    node, local_rank, _ = topology()
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world == 1:
        args.ep = 1
    device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    torch.manual_seed(tc.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(tc.seed)

    accumulation = tc.accumulation(mc, world, args.micro_batch)
    lock_file = None
    if local_rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        lock_file = (output / f".lock.node{node:03d}").open("w")
        try:
            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"another trainer already owns {output} on node {node}") from None
    try:
        data_dir = args.data_dir or args.resources / "base_data_climbmix"
        record = verify_resources(args.resources, data_dir)
        manifest_hash = record[1]
        record = record[0]
        tokenizer = RustBPETokenizer.from_directory(args.resources / "tokenizer")
        if tokenizer.get_vocab_size() != mc.vocab_size:
            raise ValueError("vocabulary mismatch")
        source = source_manifest()
        identity = dict(
            source_sha256=source["sha256"],
            data=data_identity(record),
            config_sha256=moe_config_hash(mc, tc),
            torch=torch.__version__,
            cuda=torch.version.cuda,
            attention="fa3" if USE_FA3 else "sdpa",
            ep=args.ep,
        )
        hosts = check_nodes(identity)
        resumed = None
        if args.resume == "never":
            if not agree(not (output / "provenance.json").exists(), device):
                raise ValueError("output already contains a run; use --resume auto or a new --output directory")
        else:
            resumed = common_step(output) if args.resume == "auto" else int(args.resume)
            if resumed is not None and not agree(resumed in complete_steps(output, node), device):
                raise ValueError(f"checkpoint {resumed} is not complete on every node")
            if local_rank == 0:
                set_aside_after(output, -1 if resumed is None else resumed, node)
                if resumed is None:
                    archive_records(output)
            dist.barrier()

        pg = build_ep_process_groups(rank, world, args.ep)
        train_stream = BestFitStream(data_dir, tokenizer, "train", rank, world, mc.sequence_len)
        stop_step = min(tc.steps, args.smoke_steps) if smoke else tc.steps
        val_tokens = (args.smoke_val_tokens or eval_batch * world * mc.sequence_len) if smoke else tc.val_tokens
        if val_tokens % (eval_batch * world * mc.sequence_len):
            raise ValueError("validation tokens must divide the distributed evaluation batch")

        model = build_model(mc, pg_collection=pg, cpu_math=(device.type == "cpu"), grouped_gemm=not args.no_grouped_gemm)
        if args.ep == 1 and sum(p.numel() for p in model.parameters()) != wc["model_total"]:
            raise RuntimeError("EP=1 parameter count mismatch against MoERecipe.weight_counts()")
        recompute = mc.unique_layers if args.recompute_layers < 0 else min(args.recompute_layers, mc.unique_layers)
        for block in model.transformer.h[:recompute]:
            target = block if args.recompute_policy == "block" else block.attn
            target.forward = partial(checkpoint, target.forward, use_reentrant=False)
        cache_modules = ([m for m in model.modules() if hasattr(m, "step_weight_cache")]
                         if args.cache_expert_weights else [])
        optimizer = build_optimizer(model, tc, pg_collection=pg)

        state = initial_state(identity["data"])
        if resumed is not None:
            saved = load_ep_checkpoint(output, resumed, model, optimizer, train_stream, device)
            if saved["model_config"] != model_record(mc) or saved["train_config"] != asdict(tc):
                raise ValueError("resume configuration differs from checkpoint")
            if saved["world_size"] != world or saved["ep"] != args.ep:
                raise ValueError("resume world_size/ep differs from checkpoint")
            state = saved["state"]
            if state["data_manifest_sha256"] != identity["data"]:
                raise ValueError("resume data or tokenizer differs from checkpoint")
            if state["input_tokens"] != state["step"] * tc.global_batch_tokens:
                raise ValueError("checkpoint token cursor is inconsistent")
            if train_stream.rows * world * mc.sequence_len != state["input_tokens"]:
                raise ValueError("rank-local data cursor differs from checkpoint token count")
            if state.get("smoke", False) != smoke:
                raise ValueError("smoke checkpoints cannot be promoted to formal runs")
            if state["source_sha256"] != source["sha256"] and not args.allow_source_change:
                raise ValueError("resume source files differ from checkpoint; pass --allow-source-change")
            args.core_max_tokens = resume_core_limit(state, args.core_max_tokens, mc.sequence_len)
        state["core_max_tokens"] = args.core_max_tokens
        if not smoke:
            check_full_context(mc, args.core_max_tokens)
        previous_source = state.get("source_sha256")
        state["source_sha256"], state["smoke"] = source["sha256"], smoke
        flops_per_token = float(est["flops_per_token_main_term"])
        step_flops = flops_per_token * tc.global_batch_tokens

        if local_rank == 0:
            if rank == 0 and resumed is not None:
                rewind_events(output, state["step"])
            atomic_json(output / ("provenance.json" if resumed is None else f"resume_{state['step']:08d}.json"), {
                "model": model_record(mc), "train": asdict(tc), **identity, "source": source,
                "previous_source_sha256": previous_source, "core_max_tokens": args.core_max_tokens,
                "command": sys.argv, "world_size": world, "nodes": hosts,
                "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
                "micro_batch": args.micro_batch, "eval_micro_batch": eval_batch,
                "gradient_accumulation": accumulation, "recompute_layers": recompute,
                "cache_expert_weights": args.cache_expert_weights, "recompute_policy": args.recompute_policy,
                "grouped_gemm": not args.no_grouped_gemm, "native_manifest_sha256": manifest_hash,
                "smoke": smoke, "parameters": wc["model_total"], "block_total": wc["block_total"],
                "block_active_unique": wc["block_active_unique"],
                "block_active_executed": wc["block_active_executed"],
                "scaling_parameters": wc["block_total"] + wc["embedding_and_head"] // 2,
                "theoretical_GFLOPs_per_token": flops_per_token / 1e9,
            })

        peak = peak_flops(device)
        tracker_args = argparse.Namespace(**{**vars(args), "output": output, "resume": resumed is not None})
        core_steps = set(tc.core_steps())
        with start_tracker(tracker_args, rank, mc, tc, state, source["sha256"], device) as tracker:
            model.train()

            def record(event):
                if rank == 0:
                    tracker.log(event)
                    append_event(output, event)
                    print(json.dumps(event), flush=True)

            def validation(step):
                if step in state["completed_val_steps"]:
                    return
                res = evaluate_bpb_ep(model, tokenizer, data_dir, args.resources, val_tokens, eval_batch, rank, world, device)
                state["completed_val_steps"].append(step)
                state["validation_seconds"] += res["seconds"]
                record({"event": "validation", "step": step, **res})
                if rank == 0:
                    atomic_json(output / f"val_{step:08d}.json", {"event": "validation", "step": step, **res})

            if state["step"] == 0:
                validation(0)
            phase, launched, last_checkpoint = None, state["step"], None
            for step in range(state["step"], stop_step):
                synchronize(device)
                t0 = time.perf_counter()
                data_seconds = 0.0
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                optimizer.zero_grad(set_to_none=True)
                scale = set_schedule(optimizer, step, tc)
                track_this = ((step + 1) % args.log_every == 0) or (step + 1 == stop_step) or (step == launched)
                lm_loss_sum = torch.zeros((), dtype=torch.float64, device=device)
                with cached_expert_weights(cache_modules):
                    for micro in range(accumulation):
                        _set_router_tracking(model, track_this and micro == accumulation - 1)
                        td = time.perf_counter()
                        x, y = train_stream.batch(args.micro_batch, device)
                        data_seconds += time.perf_counter() - td
                        set_aux_loss_scale(1.0 / accumulation, device=device)
                        with autocast(device):
                            loss = model(x, targets=y)
                            (loss / accumulation).backward()
                        lm_loss_sum += loss.detach().double() / accumulation
                _set_router_tracking(model, False)
                if world > 1:
                    dist.all_reduce(lm_loss_sum, op=dist.ReduceOp.AVG)
                lm_loss = lm_loss_sum.item()
                grad_norm = clip_grad_norm_(optimizer, tc.grad_clip, device=device)
                if not (math.isfinite(grad_norm) and math.isfinite(lm_loss)):
                    record({"event": "nonfinite", "step": step + 1, "lm_loss": lm_loss, "grad_norm": grad_norm})
                    phase = "nonfinite"
                    break
                synchronize(device)
                opt_t0 = time.perf_counter()
                optimizer.step()
                synchronize(device)
                opt_seconds = time.perf_counter() - opt_t0
                duration = time.perf_counter() - t0
                state["step"] = step + 1
                state["input_tokens"] += tc.global_batch_tokens
                state["next_global_sequence"] = state["input_tokens"] // mc.sequence_len
                state["training_flops_estimate"] += step_flops
                state["training_seconds"] += duration
                memory = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
                if track_this:
                    max_imbal, mean_imbal = _collect_router_stats(model, device)
                    record({
                        "event": "train",
                        "step": state["step"],
                        "lm_loss": lm_loss,
                        "loss": lm_loss,
                        "input_tokens": state["input_tokens"],
                        "training_flops_estimate": state["training_flops_estimate"],
                        "tokens_per_second": tc.global_batch_tokens / duration,
                        "mfu": step_flops / (duration * world * peak) if peak else None,
                        "grad_norm": grad_norm,
                        "lr_multiplier": scale,
                        "router_max_load_ratio": max_imbal,
                        "router_mean_imbalance": mean_imbal,
                        "step_seconds": duration,
                        "data_seconds": data_seconds,
                        "optimizer_seconds": opt_seconds,
                        "gpu_hours": world * state["training_seconds"] / 3600.0,
                        "peak_memory_bytes": memory,
                    })
                if state["step"] % tc.val_every == 0 or state["step"] == stop_step:
                    validation(state["step"])
                if not smoke and state["step"] < tc.steps and state["step"] in core_steps:
                    res = evaluate_core_ep(model, tokenizer, args.resources, device, tc.core_max_per_task,
                                           core_max_tokens=args.core_max_tokens)
                    record({"event": "core", "step": state["step"], **res})
                    if rank == 0:
                        atomic_json(output / f"core_{state['step']:08d}.json", {"event": "core", "step": state["step"], **res})
                requested = bool(stop_signal) or (rank == 0 and (output / "STOP").exists())
                stop = not agree(not requested, device) or (args.stop_after and state["step"] - launched >= args.stop_after)
                save_due = state["step"] % tc.checkpoint_every == 0 or state["step"] == stop_step or stop
                if save_due and not args.benchmark_no_checkpoint:
                    last_checkpoint = save_ep_checkpoint(
                        output, model, optimizer, train_stream, mc, tc, state, args.ep,
                        milestone=not smoke and tc.is_milestone(state["step"]),
                    )
                    if local_rank == 0:
                        prune(output, node, args.keep_local)
                if stop and state["step"] < stop_step:
                    if rank == 0 and (output / "STOP").exists():
                        (output / "STOP").rename(output / f"STOP.consumed-{state['step']:08d}")
                    phase = "stopped"
                    break

            complete = phase is None and not smoke and state["step"] == tc.steps
            if complete:
                final_bpb = {
                    split: evaluate_bpb_ep(model, tokenizer, data_dir, args.resources, tc.final_bpb_tokens,
                                           eval_batch, rank, world, device, split)
                    for split in ("train", "val")
                }
                if rank == 0:
                    atomic_json(output / "bpb_final.json", final_bpb)
                record({
                    "event": "final_bpb",
                    "step": state["step"],
                    **{split + "_bpb": r[split + "_bpb"] for split, r in final_bpb.items()},
                })
                res = evaluate_core_ep(model, tokenizer, args.resources, device, core_max_tokens=args.core_max_tokens)
                if rank == 0:
                    atomic_json(output / "core_final.json", res)
                record({"event": "core", "step": state["step"], **res})
            elif smoke and phase is None and args.smoke_core_per_task > 0:
                res = evaluate_core_ep(model, tokenizer, args.resources, device, args.smoke_core_per_task,
                                       core_max_tokens=args.core_max_tokens)
                record({"event": "core", "step": state["step"], **res})
            phase = phase or ("smoke_complete" if smoke else "training_complete" if complete else "stopped")
            if rank == 0:
                atomic_json(output / "run_status.json", {
                    "phase": phase, **state,
                    "checkpoint": str(last_checkpoint) if last_checkpoint else None,
                    "final_core_complete": (output / "core_final.json").exists(),
                })
            if local_rank == 0:
                atomic_json(output / f"status.node{node:03d}.json", {"phase": phase, "step": state["step"], "time": time.time()})
    finally:
        if lock_file is not None:
            lock_file.close()
        if dist.is_initialized():
            dist.destroy_process_group()
    if phase == "nonfinite":
        sys.exit(NONFINITE_EXIT)


if __name__ == "__main__":
    main()
