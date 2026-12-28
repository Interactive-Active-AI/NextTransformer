"""Audit a finished formal MoE run, export its record, and check published records.

    python -m moe.audit runs/moe-d768-<method>                         # writes moe/evidence/audits/<track>/<method>.json
    python -m moe.audit runs/moe-d768-<method> --export --name "<display name>" \
        --throughput throughput-d768.json                              # writes moe/results/<track>/<method>.json
    python -m moe.audit --upgrade-record moe/results/<track>/<method>.json --final-eval eval.json
    python -m moe.audit --check                                         # validates every published record

The audit re-reads what the trainer wrote and checks it against the protocol: formal mode in every segment,
unchanged protocol/track/model fingerprints, every validation event, every scheduled 6-task MoE-CORE event,
the final full validation BPB and 11-task MoE-CORE (plus probes), the ledger (all updates, all tokens, charged
FLOPs within 2% of the track anchor) and a throughput measurement. It never records host names, paths or devices.
"""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path
import sys

from moe import compute
from moe.budgets import run_protocol
from moe.evaluation import CURVE_PROTOCOL
from moe.evaluation.bpb import sample_indices
from moe.evaluation.score import (
    CLUSTERS,
    final_core_from_centered,
    FINAL_CLUSTER_WEIGHTS,
    FINAL_ENTRIES,
    FINAL_TASK_CLUSTER_WEIGHTS,
    FINAL_WEIGHTS,
    MID_CLUSTER_WEIGHTS,
    MID_ENTRIES,
    MID_TASK_CLUSTER_WEIGHTS,
    MID_WEIGHTS,
    PROBES,
    mid_core_from_centered,
)
from moe.evaluation.short import FINAL_TASKS as FINAL_SHORT, MID_TASKS as MID_SHORT
from moe.spec import PROTOCOL, TRACKS, VALIDATION_SOURCES

HERE = Path(__file__).resolve().parent
AUDITS = HERE / "evidence" / "audits"
RESULTS = HERE / "results"
CURVE_TRACKS = {"d768-240tpp", "d1024-240tpp"}
# Only these exact pre-tag exports can pass without curve provenance.
CURVE_HISTORY = json.loads((HERE / "evaluation/curve_history.json").read_text())


def events(run_dir):
    """Last event of each (kind, step); a resumed run may repeat one."""
    out = {}
    for line in (Path(run_dir) / "metrics.jsonl").read_text().splitlines():
        e = json.loads(line)
        out[(e["event"], e.get("step"))] = e
    return out


def segments(run_dir):
    """run.json of every segment (the trainer keeps the latest; resumed segments archive earlier ones)."""
    paths = sorted(Path(run_dir).glob("run*.json"))
    return [json.loads(p.read_text()) for p in paths]


def numeric(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def published_scores(event, *, final=True):
    entries = FINAL_ENTRIES if final else MID_ENTRIES
    within = FINAL_TASK_CLUSTER_WEIGHTS if final else MID_TASK_CLUSTER_WEIGHTS
    flat = FINAL_WEIGHTS if final else MID_WEIGHTS
    cluster_w = FINAL_CLUSTER_WEIGHTS if final else MID_CLUSTER_WEIGHTS

    centered = event.get("centered", {})
    if tuple(centered) != entries or not all(numeric(v) for v in centered.values()):
        return False
    clusters = event.get("clusters", {})
    if set(clusters) != set(CLUSTERS) or not all(numeric(v) for v in clusters.values()):
        return False
    for c in CLUSTERS:
        expected_c = sum(within[c][t] * centered[t] for t in within[c])
        if not math.isclose(clusters[c], expected_c, rel_tol=1e-6, abs_tol=1e-6):
            return False
    expected_core = sum(flat[t] * centered[t] for t in entries)
    if not numeric(event.get("moe_core")) or not math.isclose(event["moe_core"], expected_core, rel_tol=1e-6, abs_tol=1e-6):
        return False
    if not math.isclose(event["moe_core"], sum(cluster_w[c] * clusters[c] for c in CLUSTERS), rel_tol=1e-6, abs_tol=1e-6):
        return False
    if final:
        probes = event.get("probes", {})
        if set(probes) != set(PROBES) or not all(numeric(v) for v in probes.values()):
            return False
    elif "probes" in event:
        if not isinstance(event["probes"], dict) or not all(numeric(v) for v in event["probes"].values()):
            return False
    return True


def complete(e, *, final=False):
    """Problems of one MoE-CORE event."""
    problems = []
    short, ruler, recall, score = (e.get(k, {}) for k in ("short", "ruler", "recall", "score"))
    expected_short = set(FINAL_SHORT if final else MID_SHORT)
    if not short.get("full") or not expected_short.issubset(set(short.get("centered", {}))):
        problems.append("the short tasks are not complete")
    if final:
        if "winogrande" not in (short.get("probes") or {}):
            problems.append("the short probe winogrande is missing")
        if "ruler_mk_niah_4k" not in ruler or "8192" not in ruler or set(recall) != {"swde", "fda_doc_f1"}:
            problems.append("the long tasks or probes are not complete")
        if not published_scores(score, final=True):
            problems.append("final MoE-CORE was not computed on all 11 tasks and probes")
    else:
        if "swde" not in recall:
            problems.append("the long task swde is missing")
        measured = {**short.get("centered", {}), "swde": recall.get("swde")}
        if any(score.get("centered", {}).get(t) != measured.get(t) for t in MID_ENTRIES):
            problems.append("scheduled MoE-CORE differs from the measured task scores")
        if not published_scores(score, final=False):
            problems.append("scheduled MoE-CORE was not computed on all 6 tasks")
    return problems


def scheduled_curves(track, ev):
    val = [[step, (ev.get(("eval", step)) or ev[("val", step)])["val"]["macro_bpb"]] for step in track.validation_steps]
    evals = []
    for step in track.core_steps:
        sc = ev[("eval", step)]["score"]
        entry = dict(step=step, moe_core=sc["moe_core"], clusters=sc["clusters"],
                     centered=sc["centered"], probes=sc.get("probes", {}))
        if "ruler_probe" in sc:
            entry["ruler_probe"] = sc["ruler_probe"]
        evals.append(entry)
    return val, evals


def curve_digest(validation, evaluations):
    payload = json.dumps([validation, evaluations], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def matching_mid(mid, final):
    """The trainer derives the last six task scores directly from the final pass."""
    scores = mid.get("centered", {})
    return all(numeric(scores.get(t)) and scores[t] == final.get("centered", {}).get(t) for t in MID_ENTRIES)


def check_curve_events(track, ev, final):
    problems = []
    steps = sorted(set(track.validation_steps) | set(track.core_steps))
    sources = final.get("val", {}).get("sources", {})
    expected = {}
    for source in VALIDATION_SOURCES:
        rows = sources.get(source, {}).get("rows")
        if not isinstance(rows, int) or rows <= 128:
            return [f"{source}: expected a full validation source with more than 128 rows"]
        expected[source] = sample_indices(rows, 128)
    for step in steps:
        event = ev.get(("eval", step)) or ev.get(("val", step), {})
        val = event.get("val", {})
        samples = val.get("sources", {})
        for source, indices in expected.items():
            sample = samples.get(source, {})
            if sample.get("rows") != 128 or sample.get("indices") != indices:
                problems.append(f"{source} at step {step}: expected 128 evenly spaced validation rows")
        if (set(samples) != set(VALIDATION_SOURCES) or not numeric(val.get("macro_bpb"))
                or not all(numeric(s.get("bpb")) for s in samples.values())
                or not math.isclose(val["macro_bpb"], sum(s["bpb"] for s in samples.values()) / len(samples))):
            problems.append(f"step {step}: validation BPB must equal the mean of all six sources")
        if problems:
            break
    last = ev.get(("eval", track.updates), {})
    if not matching_mid(last.get("score", {}), final.get("score", {})):
        problems.append("terminal Mid CORE task scores differ from the final evaluation")
    return problems


def audit(run_dir):
    run_dir = Path(run_dir)
    problems = []
    segs = segments(run_dir)
    if not segs:
        return ["run.json is missing"], {}
    run = segs[-1]
    track = TRACKS.get(run.get("track"))
    if track is None:
        return [f"unknown track {run.get('track')}"], {}
    protocol = run_protocol(track.name, run.get("protocol_hash"))
    for s in segs:
        if track.name in CURVE_TRACKS and s.get("curve_protocol") != CURVE_PROTOCOL:
            problems.append(f"every segment must use {CURVE_PROTOCOL}")
        if not s.get("formal"):
            problems.append("a training segment ran in research mode")
        if s.get("protocol_hash") != protocol.fingerprint:
            problems.append("protocol fingerprint differs from the current protocol")
        if s.get("track_hash") != track.fingerprint:
            problems.append("track fingerprint differs")
        if s.get("model_hash") != run.get("model_hash") or s.get("data_manifest_sha256") != run.get("data_manifest_sha256"):
            problems.append("segments disagree on model or data")
    ev = events(run_dir)
    for step in track.validation_steps:
        if ("val", step) not in ev and ("eval", step) not in ev:
            problems.append(f"missing validation event at step {step}")
    for step in track.core_steps:
        e = ev.get(("eval", step))
        if e is None:
            problems.append(f"missing MoE-CORE event at step {step}")
            continue
        problems += [f"step {step}: {p}" for p in complete(e, final=False)]
    final = ev.get(("final", track.updates))
    if final is None:
        problems.append("missing final evaluation (full validation BPB and MoE-CORE)")
    else:
        problems += [f"final: {p}" for p in complete(final, final=True)]
        if track.name in CURVE_TRACKS:
            problems.extend(check_curve_events(track, ev, final))
    ledger = json.loads((run_dir / "ledger.json").read_text()) if (run_dir / "ledger.json").exists() else {}
    if ledger.get("updates") != track.updates or ledger.get("input_tokens") != track.total_tokens:
        problems.append("ledger does not cover the full token budget")
    try:
        anchor = compute.anchor(track.name) * track.total_tokens
        gap = ledger.get("charged_flops", 0) / anchor - 1
        if abs(gap) > PROTOCOL.cumulative_tolerance:
            problems.append(f"cumulative compute {gap:+.2%} is outside the 2% window")
    except FileNotFoundError:
        gap = None
        problems.append("no baseline anchor for the track")
    throughput = [e for (kind, _), e in ev.items() if kind == "throughput"]
    if not throughput:
        problems.append("no throughput event")
    cfg_file = HERE / "configs" / track.name / f"{run.get('method')}.json"
    if cfg_file.exists():
        from moe.policy import review_moe_policy
        from moe.spec import load_config as load_moe_config
        cfg_obj, _ = load_moe_config(cfg_file)
        problems.extend(review_moe_policy(cfg_obj, dict(flops_per_token=run.get("flops_per_token", 0.0)))["findings"])
    summary = dict(method=run.get("method"), track=track.name, model_hash=run.get("model_hash"),
                   protocol_hash=protocol.fingerprint, track_hash=track.fingerprint,
                   data_manifest_sha256=run.get("data_manifest_sha256"), segments=len(segs),
                   world_sizes=sorted({s.get("world_size") for s in segs}), cumulative_gap=gap,
                   updates=ledger.get("updates"), input_tokens=ledger.get("input_tokens"),
                   problems=problems, passed=not problems)
    if track.name in CURVE_TRACKS and not problems:
        summary["curve_protocol"] = CURVE_PROTOCOL
        summary["curve_sha256"] = curve_digest(*scheduled_curves(track, ev))
    return problems, summary


def export(run_dir, name, throughput_file=None, note=None):
    problems, summary = audit(run_dir)
    if problems:
        raise ValueError("the audit failed:\n" + "\n".join(problems))
    run = segments(run_dir)[-1]
    track = TRACKS[run["track"]]
    protocol = run_protocol(track.name, run["protocol_hash"])
    ev = events(run_dir)
    val, evals = scheduled_curves(track, ev)
    final = ev[("final", track.updates)]
    fsc = final["score"]
    own = [e for (kind, _), e in ev.items() if kind == "throughput"][-1]
    record = dict(protocol=protocol.version, protocol_hash=protocol.fingerprint, track=track.name,
                  method=run["method"], name=name, model=run["model"], model_hash=run["model_hash"],
                  parameters=run["parameters"], flops_per_token=run["flops_per_token"],
                  training_flops=run["flops_per_token"] * track.total_tokens, tokens=track.total_tokens,
                  validation=val, evaluations=evals, final=dict(
                      val_macro_bpb=final["val"]["macro_bpb"], val_sources=final["val"]["sources"],
                      moe_core=fsc["moe_core"], clusters=fsc["clusters"],
                      centered=fsc["centered"], probes=fsc["probes"]),
                  throughput=dict(training=dict(tokens_per_second=own["tokens_per_second"],
                                                tokens_per_second_per_device=own["tokens_per_second_per_device"],
                                                mfu=own.get("mfu"), offload_activations=run.get("offload_activations", False))),
                  audit=f"moe/evidence/audits/{track.name}/{run['method']}.json", note=note)
    if track.name in CURVE_TRACKS:
        record["curve_protocol"] = summary["curve_protocol"]
    if throughput_file:
        harness = json.loads(Path(throughput_file).read_text())
        mine = next(r for r in harness["results"] if r["method"] == run["method"])
        record["throughput"]["harness"] = {k: mine[k] for k in (
            "tokens_per_second", "tokens_per_second_per_device", "mfu", "relative_throughput", "peak_memory_gib",
            "world_size", "micro_batch")}
        record["throughput"]["harness"]["offload_activations"] = mine.get("offload_activations", False)
    path = RESULTS / track.name / f"{run['method']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n")
    return path


def upgrade_record(record_path, final_eval_path):
    """Upgrade an existing published record in place using a verified moe.evaluate output and 6-task Mid-CORE."""
    record_path = Path(record_path)
    record = json.loads(record_path.read_text())
    final_eval = json.loads(Path(final_eval_path).read_text())
    track = TRACKS[record["track"]]
    if (final_eval.get("track"), final_eval.get("method"), final_eval.get("model_hash"), final_eval.get("step")) != (
            record["track"], record["method"], record["model_hash"], track.updates):
        raise ValueError("final evaluation provenance does not match the published record")
    if final_eval.get("partial"):
        raise ValueError("cannot upgrade a published record from a partial evaluation")

    new_evals = []
    for e in record["evaluations"]:
        recomputed = mid_core_from_centered(e["centered"], probes=e.get("probes"), ruler_probe=e.get("ruler_probe"))
        item = dict(step=e["step"], moe_core=recomputed["moe_core"], clusters=recomputed["clusters"],
                    centered=recomputed["centered"], probes=recomputed["probes"])
        if "ruler_probe" in recomputed:
            item["ruler_probe"] = recomputed["ruler_probe"]
        new_evals.append(item)
    record["evaluations"] = new_evals

    fsc = final_eval["score"]
    merged_centered = dict(fsc["centered"])
    merged_probes = dict(fsc.get("probes") or {})
    for pk, src in (
        ("ruler_mk_niah_4k", (final_eval.get("ruler") or {}).get("ruler_mk_niah_4k", merged_centered.get("ruler_mk_niah_4k"))),
        ("ruler_niah_8k", merged_probes.get("ruler_niah_8k", (final_eval.get("ruler") or {}).get("8192"))),
        ("fda_doc_f1", (final_eval.get("recall") or {}).get("fda_doc_f1", merged_centered.get("fda_doc_f1"))),
        ("winogrande", merged_probes.get("winogrande", ((final_eval.get("short") or {}).get("probes") or {}).get("winogrande"))),
    ):
        if pk not in merged_probes and src is not None:
            merged_probes[pk] = src
    recomputed_final = final_core_from_centered(merged_centered, probes=merged_probes)
    record["final"] = dict(
        val_macro_bpb=final_eval["val"]["macro_bpb"],
        val_sources=final_eval["val"]["sources"],
        moe_core=recomputed_final["moe_core"],
        clusters=recomputed_final["clusters"],
        centered=recomputed_final["centered"],
        probes=recomputed_final["probes"],
    )
    record_path.write_text(json.dumps(record, indent=2) + "\n")
    problems = check_record(record_path)
    if problems:
        raise ValueError("upgraded record failed audit check: " + "; ".join(problems))
    return record_path


def check_record(path):
    """Validate published evidence without changing the serialized protocol of early formal runs."""
    text = path.read_text()
    r = json.loads(text)
    method, track_name = path.stem, path.parent.name
    track = TRACKS.get(track_name)
    if track is None or (r.get("track"), r.get("method")) != (track_name, method):
        return ["file name disagrees with track/method"]
    problems = []
    protocol = run_protocol(track_name, r.get("protocol_hash"))
    if (r.get("protocol"), r.get("protocol_hash")) != (protocol.version, protocol.fingerprint):
        problems.append("protocol fingerprint differs")
    suffix = Path(track_name) / path.name
    config = json.loads((HERE / "configs" / suffix).read_text())
    calibration = config["calibration"]
    original_path = Path("evidence/costs") / suffix
    original = json.loads((HERE / original_path).read_text())
    cost = original
    original_ref = (Path("moe") / original_path).as_posix()
    if calibration["cost_record"] != original_ref:
        digest = calibration["source_sha256"]
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            return ["invalid source fingerprint for the re-audited cost proof"]
        versioned_path = original_path.parent / "reaudits" / f"{method}-{digest[:12]}.json"
        if calibration["cost_record"] != (Path("moe") / versioned_path).as_posix():
            return ["unexpected re-audited cost proof path"]
        cost = json.loads((HERE / versioned_path).read_text())
        metadata = {"source", "created", "reaudit_of", "measurement_input_tokens"}
        original_values = {k: v for k, v in original.items() if k not in metadata}
        current_values = {k: v for k, v in cost.items() if k not in metadata}
        if (cost.get("reaudit_of") != original_ref or cost["source"]["sha256"] != digest
                or current_values != original_values):
            return ["re-audited cost proof differs from the published proof"]
    if (calibration["status"] != "admitted"
            or cost.get("admitted") is not True or (cost.get("track"), cost.get("method")) != (track_name, method)
            or config["track_hash"] != track.fingerprint or config["model_hash"] != r.get("model_hash")
            or cost["model_hash"] != config["model_hash"] or config["model"] != r.get("model")):
        problems.append("record disagrees with the admitted configuration or cost proof")
    expected_audit = (Path("moe/evidence/audits") / suffix).as_posix()
    audit_doc = json.loads((AUDITS / suffix).read_text())
    if (r.get("audit") != expected_audit or audit_doc.get("passed") is not True or audit_doc.get("problems") != []
            or any(audit_doc.get(key) != r.get(key) for key in ("track", "method", "model_hash", "protocol_hash"))
            or audit_doc.get("track_hash") != track.fingerprint or audit_doc.get("updates") != track.updates
            or audit_doc.get("input_tokens") != track.total_tokens or r.get("tokens") != track.total_tokens):
        problems.append("no matching passing audit for the complete budget")
    evaluations = r.get("evaluations", [])
    if ([e.get("step") for e in evaluations] != list(track.core_steps)
            or not all(published_scores(e, final=False) for e in evaluations)):
        problems.append("scheduled MoE-CORE evaluations differ")
    validation = r.get("validation", [])
    if [s for s, _ in validation] != list(track.validation_steps) or not all(numeric(v) for _, v in validation):
        problems.append("periodic validation schedule or scores differ")
    final = r.get("final", {})
    sources = final.get("val_sources", {})
    if (not published_scores(final, final=True) or set(sources) != set(VALIDATION_SOURCES)
            or not all(numeric(v.get("bpb")) for v in sources.values()) or not numeric(final.get("val_macro_bpb"))
            or not math.isclose(final["val_macro_bpb"], sum(v["bpb"] for v in sources.values()) / len(VALIDATION_SOURCES),
                                rel_tol=1e-6, abs_tol=1e-6)):
        problems.append("invalid final MoE-CORE or full macro BPB")
    if track_name in CURVE_TRACKS:
        key = f"{track_name}/{method}"
        digest = hashlib.sha256(text.encode()).hexdigest()
        frozen = any(group.get(key) == digest for group in CURVE_HISTORY.values())
        if not frozen:
            if r.get("curve_protocol") != CURVE_PROTOCOL or audit_doc.get("curve_protocol") != CURVE_PROTOCOL:
                problems.append(f"new results and audits must use {CURVE_PROTOCOL}")
            if audit_doc.get("curve_sha256") != curve_digest(validation, evaluations):
                problems.append("training curves differ from the audited run")
            if not evaluations or not matching_mid(evaluations[-1], final):
                problems.append("terminal Mid CORE task scores differ from the final evaluation")
    from moe.policy import review_moe_policy
    from moe.spec import load_config as load_moe_config
    cfg_obj, _ = load_moe_config(HERE / "configs" / suffix)
    problems.extend(review_moe_policy(cfg_obj, cost)["findings"])
    return problems


def check():
    problems = []
    for path in sorted(RESULTS.glob("*/*.json")):
        try:
            errors = check_record(path)
        except (OSError, TypeError, ValueError, KeyError, AttributeError) as error:
            errors = [str(error)]
        problems.extend(f"{path.relative_to(HERE.parent)}: {error}" for error in errors)
    return problems


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", nargs="?", type=Path)
    p.add_argument("--export", action="store_true")
    p.add_argument("--name")
    p.add_argument("--throughput", type=Path, help="moe.throughput output measured on the same node")
    p.add_argument("--note")
    p.add_argument("--upgrade-record", type=Path, help="upgrade a published moe/results/<track>/<method>.json")
    p.add_argument("--final-eval", type=Path, help="moe.evaluate JSON output for --upgrade-record")
    p.add_argument("--check", action="store_true")
    args = p.parse_args(argv)
    if args.upgrade_record:
        if not args.final_eval:
            p.error("--upgrade-record needs --final-eval")
        out = upgrade_record(args.upgrade_record, args.final_eval)
        print(f"upgraded {out.resolve().relative_to(HERE.parent)}")
        raise SystemExit(0)
    if args.check:
        problems = check()
        print("\n".join(problems) if problems else f"{len(list(RESULTS.glob('*/*.json')))} MoE records are valid")
        raise SystemExit(1 if problems else 0)
    if args.run is None:
        p.error("pass a run directory, --upgrade-record, or --check")
    problems, summary = audit(args.run)
    if summary:
        path = AUDITS / summary["track"] / f"{summary['method']}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(summary, indent=2) + "\n")
        print(f"audit written to {path.relative_to(HERE.parent)}")
    print("\n".join(problems) if problems else "audit passed")
    if problems:
        raise SystemExit(1)
    if args.export:
        if not args.name:
            p.error("--export needs --name")
        print(f"record written to {export(args.run, args.name, args.throughput, args.note).relative_to(HERE.parent)}")


if __name__ == "__main__":
    sys.exit(main())
