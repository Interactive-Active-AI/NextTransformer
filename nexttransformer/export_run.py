"""Export a finished run directory as a results/ record, or check every record.

    python -m nexttransformer.audit_run RUN_DIR --method gdn
    python -m nexttransformer.export_run RUN_DIR --method gdn --name "Gated DeltaNet · GDN" \\
        --audit evidence/audits/gdn.json
    python -m nexttransformer.export_run --check

Export reads only the run directory (metrics.jsonl, provenance, status, CORE files). It
refuses a run unless every scheduled validation and full 22-task CORE event is present, the
per-task CORE scores reproduce the logged aggregate, the trainer's cumulative audit is
`matched`, every segment was trained with `--formal`, and the run used the pinned tokenizer and
the frozen protocol.

`--accept-baseline` records the maintainer's acceptance of a finished `dense_full` run as the
Dense baseline that every relative comparison uses. It needs the run's cumulative audit, and
`--check` allows one accepted baseline whose acceptance matches the run's provenance.
Existing records are immutable: an identical export is a no-op; a different run needs a new --file.
"""
import argparse
import hashlib
import json
import math
import os
import re
from functools import lru_cache
from pathlib import Path

from nexttransformer.protocol.spec import Protocol, TOKENIZER_SHA256
from nexttransformer.evaluation.context import core_context, validate_submission

REPO = Path(__file__).resolve().parents[1]
REPO_URL = "https://github.com/Interactive-Active-AI/NextTransformer"
GITHUB = REPO_URL+"/blob/main/"
RESULTS = REPO/"results"
P = Protocol()
VAL_STEPS, CORE_STEPS = list(P.validation_steps), list(P.core_steps)
# The historical SSSL Dense keeps method id "dense"; its model card is "sssl" (see the protocol documentation).
CARD_ALIASES = {"dense": "sssl"}
BASELINE = "dense_full"
REQUIRED = ("id", "methodId", "cohort", "name", "status", "step", "val", "core", "source", "protocol", "url")
FROZEN_COHORT = "frozen-replay-20261019"


def core_baselines():
    return {t["id"]: t["randomBaseline"] for t in json.loads((REPO/"website/data/core-tasks.json").read_text())["tasks"]}


def read_run(path):
    run = Path(path); val, core, final, last = {}, {}, None, None
    for line in (run/"metrics.jsonl").read_text().splitlines():
        e = json.loads(line)
        if e["event"] == "validation": val[e["step"]] = e["val_bpb"]
        elif e["event"] == "core":
            core[e["step"]] = dict(core_metric=e["core_metric"], results=e.get("results"), centered=e.get("centered_results"),
                                   full_core=e.get("full_core"), coreContext=e.get("coreContext"))
        elif e["event"] == "final_bpb": final = {k: v for k, v in e.items() if k != "event"}
        elif e["event"] == "train": last = e
    segments = ["provenance.json", *sorted(f.name for f in run.glob("resume_*.json"))]
    provenance = [json.loads((run/f).read_text()) for f in segments]
    return dict(run_dir=run.name, val=sorted(val.items()), core=sorted(core.items()), final_bpb=final, last=last,
                status=json.loads((run/"run_status.json").read_text()).get("final_status"),
                core_final_mtime=os.path.getmtime(run/"core_final.json"), provenance=provenance)


def check_metric(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{label}: expected a finite numeric metric")


def check_core(name, step, raw, centered, aggregate, tasks):
    check_metric(aggregate, f"{name}: CORE aggregate at {step}")
    if not isinstance(raw, dict) or not isinstance(centered, dict):
        raise ValueError(f"{name}: CORE at {step} needs raw and centered task scores")
    if set(raw) != set(tasks) or set(centered) != set(tasks):
        raise ValueError(f"{name}: CORE at {step} is not the full {len(tasks)}-task evaluation")
    for task, base in tasks.items():
        check_metric(raw[task], f"{name}: {task} raw score at {step}")
        check_metric(centered[task], f"{name}: {task} centered score at {step}")
        if abs((raw[task]-base)/(1-base)-centered[task]) > 1e-7: raise ValueError(f"{name}: {task} centering at {step}")
    if abs(sum(centered.values())/len(tasks)-aggregate) > 1e-7: raise ValueError(f"{name}: CORE aggregate at {step}")


def record(raw, method, name, audit=None, commit=None, cohort="reference-v1", accept_baseline=False, file=None,
           note=None, legacy_core_2048=False):
    tasks = core_baselines(); p = raw["provenance"][0]; last = raw["last"]
    val = [dict(step=int(s), value=v) for s, v in raw["val"]]
    if [x["step"] for x in val] != VAL_STEPS: raise ValueError(f"{method}: incomplete validation schedule")
    for point in val:
        check_metric(point["value"], f"{method}: validation BPB at {point['step']}")
    check_metric(raw["final_bpb"]["val_bpb"], f"{method}: final BPB")
    core, evaluations, contexts = [], [], []
    for step, c in raw["core"]:
        if not c["full_core"]: raise ValueError(f"{method}: CORE at {step} is a smoke evaluation")
        check_core(method, step, c["results"], c["centered"], c["core_metric"], tasks)
        context = c.get("coreContext")
        if legacy_core_2048:
            legacy = core_context(P.sequence_len, P.sequence_len, P.sequence_len)
            if context is not None and context != legacy:
                raise ValueError("the declared legacy CORE limit differs from the measured event")
            context = legacy
        if context is None:
            raise ValueError("missing CORE context in evaluation event; for verified historical 2048-token "
                             "left truncation, declare --legacy-core-2048")
        validate_submission(context)
        contexts.append(context)
        core.append(dict(step=int(step), value=c["core_metric"]))
        evaluations.append(dict(step=int(step), raw=c["results"], centered=c["centered"]))
    if [x["step"] for x in core] != CORE_STEPS: raise ValueError(f"{method}: incomplete CORE schedule")
    if any(ctx != contexts[0] for ctx in contexts):
        raise ValueError("CORE length policy differs between evaluation events")
    if raw["status"] != "matched" or last["step"] != P.steps or last["input_tokens"] != P.total_tokens:
        raise ValueError(f"{method}: run is not complete with a matched cumulative audit")
    if any(segment.get("admission", {}).get("mode", "formal") != "formal" for segment in raw["provenance"]):
        raise ValueError(f"{method}: a segment was trained in research mode; results need --formal in every segment")
    if p.get("tokenizer_sha256") != TOKENIZER_SHA256: raise ValueError(f"{method}: tokenizer differs from the pinned tokenizer")
    if p.get("protocol_hash") != P.fingerprint: raise ValueError(f"{method}: protocol hash differs from the frozen protocol")
    commit = commit or p["software"].get("git_commit")
    if not commit: raise ValueError(f"{method}: pass --commit with the source commit of the training code")
    if accept_baseline and (method != BASELINE or not audit or not re.fullmatch(r"[0-9a-f]{40}", commit)):
        raise ValueError(f"{method}: only a {BASELINE} run with its cumulative audit and full source commit can be the Dense baseline")
    path = RESULTS/"runs"/f"{file or CARD_ALIASES.get(method, method)}.json"
    published = path.relative_to(REPO).as_posix()
    run = dict(id=file or CARD_ALIASES.get(method, method), methodId=method, cohort=cohort, name=name, status="finished", step=P.steps, val=val, core=core,
               url=GITHUB+(audit or published),
               source="Run directory · cumulative audit", protocol=P.version,
               proof=dict(protocol=P.version, protocol_hash=p["protocol_hash"], src_head=commit,
                          science_hash=p["software"]["science_hash"], model_hash=p["model_hash"], tokenizer_sha256=p["tokenizer_sha256"],
                          data_manifest_sha256=p["data_manifest_sha256"], seed=P.seed, total_steps=P.steps,
                          total_input_tokens=P.total_tokens, global_batch_tokens=P.global_batch_tokens,
                          cost_proof_gflops_per_token=p["cost"]["flops_per_token"]/1e9,
                          cost_proof_vs_dense_pct=p["cost"]["relative_error"]*100,
                          native_attention=p["software"].get("native_attention"), sparse_backend=p["software"].get("sparse_backend"),
                          code_snapshot=p["software"].get("code_snapshot"),
                          **({"speedups": p["software"]["speedups"]} if p["software"].get("speedups") else {})),
               reportedAudit=raw["status"], lastRecordedAt=raw["core_final_mtime"], finalBpb=raw["final_bpb"]["val_bpb"],
               taskEvaluations=evaluations, coreContext=contexts[0], complete=True,
               trainingCompute=dict(averageGflopsPerInputToken=last["theory_flops"]/P.total_tokens/1e9,
                                    trainingFlopsEstimate=last["theory_flops"], inputTokens=P.total_tokens, step=P.steps, final=True,
                                    accounting="reference-aten-math-v2",
                                    source="Cumulative audit · "+(audit or published)))
    if accept_baseline:
        run["baselineAcceptance"] = dict(status="accepted", planVersion="v2", protocolHash=p["protocol_hash"], sourceCommit=commit,
                                         reportUrl=GITHUB+audit)
    if note: run["comparisonNote"] = note
    return run, path


@lru_cache(maxsize=1)
def legacy_inventory():
    return json.loads((RESULTS / "core-context.json").read_text())


def published_run(path):
    """Read an existing record and annotate the exact archived 2048-token runs."""
    content = path.read_bytes()
    run = json.loads(content)
    if "coreContext" not in run:
        inventory = legacy_inventory()
        if inventory["legacyRunSha256"].get(run.get("id")) == hashlib.sha256(content).hexdigest():
            cap = inventory["legacyMaxTokens"]
            run["coreContext"] = core_context(P.sequence_len, cap, cap)
    return run


def check(root=RESULTS):
    """Validate every record under results/: fields, unique ids, model cards, and complete formal runs."""
    tasks = core_baselines(); problems = []; seen = set(); accepted = []
    cards = {json.loads(p.read_text())["id"] for p in (root/"methods").glob("*.json")}
    problems += [f"{p.relative_to(root).as_posix()}: results/runs/ is flat, one file per run" for p in (root/"runs").iterdir() if p.is_dir()]
    for path in sorted((root/"runs").glob("*.json")):
        r = published_run(path); name = path.relative_to(root).as_posix()
        missing = [k for k in REQUIRED if k not in r]
        if missing: problems.append(f"{name}: missing {missing}"); continue
        if r["id"] in seen: problems.append(f"{name}: duplicate run id {r['id']}")
        seen.add(r["id"])
        if CARD_ALIASES.get(r["methodId"], r["methodId"]) not in cards: problems.append(f"{name}: no model card results/methods/{r['methodId']}.json")
        if any(k in r for k in ("entity", "project", "trackingState")): problems.append(f"{name}: tracking-service fields")
        if "coreContext" in r:
            try:
                validate_submission(r["coreContext"])
            except ValueError as error:
                problems.append(f"{name}: {error}")
        else:
            problems.append(f"{name}: a new result must declare coreContext")
        proof = r.get("proof") or {}
        if proof.get("tokenizer_sha256") not in (None, TOKENIZER_SHA256): problems.append(f"{name}: tokenizer differs from the pinned one")
        try:
            for kind in ("val", "core"):
                for point in r[kind]:
                    check_metric(point["value"], f"{name}: {kind} at {point['step']}")
            if "finalBpb" in r:
                check_metric(r["finalBpb"], f"{name}: final BPB")
        except (ValueError, KeyError, TypeError) as error:
            problems.append(f"{name}: invalid metrics: {error}")
            continue
        if r["status"] == "finished" and r["cohort"] in ("reference-v1", FROZEN_COHORT):
            if [x["step"] for x in r["val"]] != VAL_STEPS or [x["step"] for x in r["core"]] != CORE_STEPS:
                problems.append(f"{name}: finished run without the complete evaluation schedule")
            evaluations = r.get("taskEvaluations")
            try:
                if not isinstance(evaluations, list) or [e["step"] for e in evaluations] != CORE_STEPS:
                    raise ValueError("taskEvaluations must cover every scheduled CORE step exactly once, in order")
                aggregates = {point["step"]: point["value"] for point in r["core"]}
                for e in evaluations:
                    check_core(name, e["step"], e["raw"], e["centered"], aggregates[e["step"]], tasks)
            except (ValueError, KeyError, TypeError) as error:
                problems.append(f"{name}: invalid CORE evidence: {error}")
        if r["cohort"] == FROZEN_COHORT:
            from nexttransformer.export_frozen import check_audit
            audit_path = f"evidence/audits/{r['id']}.json"
            try:
                audit_bytes = (root.parent/audit_path).read_bytes()
                check_audit(r, json.loads(audit_bytes))
                if r.get("auditSha256") != hashlib.sha256(audit_bytes).hexdigest():
                    problems.append(f"{name}: cumulative audit hash differs")
            except (ValueError, KeyError, OSError, TypeError) as error:
                problems.append(f"{name}: frozen audit: {error}")
        acceptance = r.get("baselineAcceptance")
        if acceptance:
            accepted.append(name)
            if r["methodId"] != BASELINE or r["status"] != "finished" or not r.get("complete") or r.get("reportedAudit") != "matched":
                problems.append(f"{name}: baseline acceptance needs a complete, matched {BASELINE} run")
            if (acceptance.get("status"), acceptance.get("planVersion")) != ("accepted", "v2") \
                    or acceptance.get("protocolHash") != proof.get("protocol_hash") or acceptance.get("sourceCommit") != proof.get("src_head") \
                    or not str(acceptance.get("reportUrl", "")).startswith("https://"):
                problems.append(f"{name}: baseline acceptance differs from the run's provenance")
    if len(accepted) > 1: problems.append(f"more than one accepted Dense baseline: {accepted}")
    return problems


def ledger_mark(accounting):
    """README footnote for compute charged by a ledger other than the operator-level one; marks are not comparable."""
    if accounting.startswith("Historical matrix FLOPs"): return "¹"
    if accounting.endswith("all-backends-replay"): return "²"
    return ""


def method_labels():
    """Public chart and table labels. Standalone exports can use the full card names."""
    path = REPO/"website/data/method-labels.json"
    return json.loads(path.read_text()) if path.is_file() else {}


def leaderboard_rows(root=RESULTS, metric="bpb"):
    """One row per listed Dense method, matching the observatory's latest-attempt view."""
    from nexttransformer.arena import arena_only_runs
    from nexttransformer.evaluation.scoring import weighted_core

    if metric not in ("bpb", "core", "equal"):
        raise ValueError(f"Unknown ranking metric: {metric}")
    hidden = arena_only_runs(root)
    disclosures = (json.loads(p.read_text()) for p in (root/"arena").glob("*.json"))
    core_only = {c["methodId"] for c in disclosures if c["status"] in ("admitted", "complete")}
    labels = method_labels()
    cards = {card["id"]: card for card in (json.loads(p.read_text()) for p in (root/"methods").glob("*.json"))}
    def priority(run):
        # A later baseline repeat must not replace the accepted comparison point.
        return bool(run.get("baselineAcceptance")), run.get("lastRecordedAt") or 0

    latest = {}
    for path in sorted((root/"runs").glob("*.json")):
        run = json.loads(path.read_text())
        if run["status"] != "finished" or run["id"] in hidden:
            continue
        method = run["methodId"]
        if method not in latest or priority(run) > priority(latest[method][1]):
            latest[method] = path, run

    rows = []
    for method, (path, run) in latest.items():
        card = cards[CARD_ALIASES.get(method, method)]
        event = next(e for e in run["taskEvaluations"] if e["step"] == P.steps)
        equal = next(e["value"] for e in run["core"] if e["step"] == P.steps)
        compute = run.get("trainingCompute") or {}
        rows.append(dict(method=method, id=run["id"], name=labels.get(card["id"], card["name"]),
                         family=card["family"], base=bool(run.get("baselineAcceptance")),
                         core=100 * weighted_core(event["centered"]), equal=100 * equal,
                         bpb=run.get("finalBpb"), core_only=method in core_only, complete=run["complete"],
                         flops=compute.get("averageGflopsPerInputToken"), mark=ledger_mark(compute.get("accounting", "")),
                         record=path.relative_to(root.parent).as_posix()))
    return ranked(rows, metric)


def ranked(rows, metric):
    """Use unrounded values, competition ranks for ties and no rank for missing or ineligible measurements."""
    def key(row):
        value = row[metric]
        if value is None or (metric == "bpb" and row.get("core_only")):
            return math.inf, row["method"]
        return (value if metric == "bpb" else -value), row["method"]

    result = []
    previous = rank = None
    for position, row in enumerate(sorted(rows, key=key), 1):
        score, _ = key(row)
        if not math.isfinite(score):
            rank = None
        elif previous is None or abs(previous - score) > (1e-12 if metric == "bpb" else 1e-10):
            rank = position
        result.append(dict(row, rank=rank))
        previous = score
    return result


def summary(root=RESULTS, metric="bpb"):
    """Generate the Dense results table with deltas from the accepted baseline."""
    rows = leaderboard_rows(root, metric)
    base = next((row for row in rows if row["base"]), None)

    def delta(row, key, digits):
        if row["base"] or not base or row[key] is None or base[key] is None:
            return "—"
        return f"{row[key] - base[key]:+.{digits}f}"

    out = ["| Rank | Model | Family | Final BPB ↓ | Δ BPB | CORE-22 ↑ | Δ CORE | Equal ↑ | GFLOPs/token |",
           "|---:|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        link = f"[{row['name']}]({row['record']})"
        flags = ("†" if not row["complete"] else "") + ("‡" if row["core_only"] else "")
        cells = [str(row["rank"] or "—"), (f"**{link}**" if row["base"] else link) + flags, row["family"],
                 f"{row['bpb']:.6f}" if row["bpb"] is not None else "—", delta(row, "bpb", 6),
                 f"{row['core']:.3f}", delta(row, "core", 3), f"{row['equal']:.3f}",
                 f"{row['flops']:.3f}{row['mark']}" if row["flops"] else "—"]
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", nargs="?", type=Path)
    ap.add_argument("--check", action="store_true", help="validate every record under results/ and exit")
    ap.add_argument("--summary", action="store_true", help="print the Dense leaderboard and exit")
    ap.add_argument("--metric", choices=("bpb", "core", "equal"), default="bpb", help="rank --summary by Final BPB, weighted CORE-22 or historical equal CORE")
    ap.add_argument("--method"); ap.add_argument("--name")
    ap.add_argument("--legacy-core-2048", action="store_true",
                    help="declare the original 2048-token left crop for old logs lacking CORE context")
    ap.add_argument("--audit", help="repository path of the run's cumulative audit, e.g. evidence/audits/<method>.json")
    ap.add_argument("--commit", help="source commit of the training code (default: provenance git_commit)")
    ap.add_argument("--cohort", default="reference-v1")
    ap.add_argument("--file", help="file name under results/runs/ without .json (default: the model card id)")
    ap.add_argument("--note", help="provenance note shown with the run, e.g. that it was trained from a frozen branch")
    ap.add_argument("--accept-baseline", action="store_true",
                    help=f"record the maintainer's acceptance of this {BASELINE} run as the Dense baseline (needs --audit)")
    args = ap.parse_args(argv)
    if args.summary:
        print(summary(metric=args.metric)); return
    if args.check:
        problems = check()
        print("\n".join(problems) if problems else "results/: all records valid")
        raise SystemExit(1 if problems else 0)
    if not (args.run_dir and args.method and args.name):
        ap.error("RUN_DIR, --method and --name are required to export a run")
    run, path = record(read_run(args.run_dir), args.method, args.name, args.audit, args.commit, args.cohort,
                       args.accept_baseline, args.file, args.note, args.legacy_core_2048)
    payload = json.dumps(run, indent=1, ensure_ascii=False, allow_nan=False)+"\n"
    try:
        with path.open("x") as out:
            out.write(payload)
    except FileExistsError:
        if published_run(path) == run:
            print(f"unchanged {path.relative_to(REPO)}")
            return
        raise SystemExit(f"{path.relative_to(REPO)} already exists; pass a new --file to publish another run")
    print(f"wrote {path.relative_to(REPO)}: {len(run['val'])} validations, {len(run['core'])} CORE events")


if __name__ == "__main__":
    main()
