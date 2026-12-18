"""Single CPU pre-training protocol gate for Dense and MoE submissions.

Run before opening a proposal issue or launching `--formal` GPU training:

    python -m nexttransformer.checks.preflight --config configs/baseline/dense_full.json
    python -m nexttransformer.checks.preflight --config moe/configs/d768-240tpp/more.json
    python -m nexttransformer.checks.preflight --config configs/others/hydra.json --enforce-legacy

Checks (fail-closed, non-zero exit on any violation):
    1. Protocol, track, model, source fingerprint, and PyTorch build consistency.
    2. Compute calibration within the +/-1% track anchor window.
    3. Conservation policy:
       - Dense (`dense-conservation-v1`): graph-traced lookup cap (<= 14*V*d), static buffer
         cap (<= 64 MiB), compute-parameter density floor (rho >= 3.0), state ceiling (<= 32 GiB).
       - MoE (`moe-conservation-v1`): strict Value Embedding / extra lookup ban (embed.weight only),
         static buffer cap (<= 64 MiB), density floor (rho >= rho_base / 1.50), state ceiling.
"""
import argparse
import json
from pathlib import Path
import time

import torch

from nexttransformer.protocol.admission import review_cap_policy, review_config
from nexttransformer.protocol.policy import DenseCapPolicy, policy_status


def _is_moe_config(path: Path) -> bool:
    raw = json.loads(path.read_text())
    return "track" in raw and "track_hash" in raw


def check_dense(path: Path, *, enforce_legacy: bool = False):
    config, proof, findings = review_config(path)
    if enforce_legacy:
        extra = review_cap_policy(config, proof, enforce_legacy=True)
        for item in extra:
            if item not in findings:
                findings.append(item)
    return dict(
        track="dense",
        method=config.method,
        policy=DenseCapPolicy().version,
        policy_status=policy_status(config.method),
        flops_per_token=proof["flops_per_token"],
        parameters=proof["parameters"],
        passed=not findings,
        findings=findings,
    )


def check_moe(path: Path):
    from moe import compute
    from moe.policy import review_moe_policy
    from moe.spec import PROTOCOL, REPO, load_config

    config, calibration = load_config(path)
    findings = []
    if calibration.get("status") != "admitted":
        findings.append("configuration is not admitted (run `python -m moe.compute calibrate`)")
    record = json.loads((REPO / calibration["cost_record"]).read_text())
    if record["source"]["sha256"] != compute.source_digest(config.method)["sha256"]:
        findings.append("cost record source digest is stale; recalibrate")
    if record["torch"] != torch.__version__.split("+")[0]:
        findings.append(f"PyTorch build mismatch: proof={record['torch']}, current={torch.__version__.split('+')[0]}")
    gap = record["flops_per_token"] / compute.anchor(config.track) - 1
    if abs(gap) > PROTOCOL.preflight_tolerance:
        findings.append(f"FLOPs/token gap {gap:+.3%} exceeds +/-{PROTOCOL.preflight_tolerance:.0%} admission window")
    rep = review_moe_policy(config, record)
    findings.extend(rep["findings"])
    return dict(
        track=config.track,
        method=config.method,
        policy=rep["policy"],
        policy_status=rep["policy"],
        flops_per_token=record["flops_per_token"],
        parameters=rep["parameter_budget"]["total_params"],
        lookup_params=rep["parameter_budget"]["lookup_params"],
        compute_density=rep["compute_density"],
        passed=not findings,
        findings=findings,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path, help="Dense or MoE configuration JSON")
    parser.add_argument("--enforce-legacy", action="store_true", help="also fail on grandfathered pre-cap Dense entries")
    parser.add_argument("--control-flow", action="store_true",
                        help="also run a <1s CPU debug-scale real-vs-zero control-flow parity check")
    parser.add_argument("--json", action="store_true", help="print machine-readable JSON output")
    args = parser.parse_args(argv)

    started = time.monotonic()
    is_moe = _is_moe_config(args.config)
    result = check_moe(args.config) if is_moe else check_dense(args.config, enforce_legacy=args.enforce_legacy)
    if args.control_flow and result["passed"]:
        try:
            if is_moe:
                from moe.model import build_model as build_moe
                from moe.policy import verify_moe_control_flow_parity
                from moe.spec import load_config as load_moe_config
                cfg, _ = load_moe_config(args.config)
                dcfg = cfg.debug()
                m = build_moe(dcfg, "cpu").eval()
                x = torch.randint(1, dcfg.vocab_size, (2, 16))
                y = torch.randint(1, dcfg.vocab_size, (2, 16))
                result["control_flow"] = verify_moe_control_flow_parity(m, x, y, dcfg)
            else:
                from nexttransformer.models.config import debug_config
                from nexttransformer.models.lm import build_model as build_dense
                from nexttransformer.protocol.roofline import verify_control_flow_parity
                dcfg = debug_config(result["method"])
                m = build_dense(dcfg, "cpu")
                x = torch.randint(1, dcfg.vocab_size, (2, dcfg.sequence_len))
                y = torch.randint(1, dcfg.vocab_size, (2, dcfg.sequence_len))
                result["control_flow"] = verify_control_flow_parity(m, x, y, dcfg)
        except RuntimeError as exc:
            result["passed"] = False
            result["findings"].append(str(exc))
    result["elapsed_seconds"] = round(time.monotonic() - started, 3)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        status = "PASS" if result["passed"] else "FAIL"
        print(f"[{status}] {result['track']} / {result['method']} ({result['policy_status']}) in {result['elapsed_seconds']:.2f}s")
        for item in result["findings"]:
            print(f"  - {item}")
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
