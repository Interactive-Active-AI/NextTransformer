"""Preflight the d768-240tpp active-edge interval using the official block/head matmul counter."""
import argparse
from dataclasses import replace
import datetime
import json

import torch

from moe import compute
from moe.plugins import config_for
from moe.spec import PROTOCOL, config_path, track, write_config
from .cost import measure


def calibrate(tokens=8):
    c = config_for("mor", "d768-240tpp")
    target = compute.anchor(c.track)
    measured = measure(c, tokens=tokens, seed=0)
    trials = {}

    def interval(result):
        return result["minimum_flops_per_token"], result["flops_per_token"]

    def gap(result):
        return max(abs(f / target - 1) for f in interval(result))

    trials[c.expert_width] = interval(measured)
    if gap(measured) > PROTOCOL.preflight_tolerance:
        # Six training FLOPs per matrix element and three SwiGLU projections.
        slope = 6 * 3 * c.width * c.top_k * c.layers
        ideal = c.expert_width + (target - sum(interval(measured)) / 2) / slope
        step = compute.STEPS["expert_width"]
        candidates = sorted({max(step, int(ideal // step) * step), max(step, (int(ideal // step)+1)*step)})
        for width in candidates:
            if width == c.expert_width:
                continue
            candidate = replace(c, expert_width=width)
            result = measure(candidate, tokens=tokens, seed=0)
            trials[width] = interval(result)
            if gap(result) < gap(measured):
                c, measured = candidate, result
    if gap(measured) > PROTOCOL.preflight_tolerance:
        raise ValueError(f"No width covers the 1% interval: {trials}")
    path = compute.EVIDENCE / c.track / "mor.json"
    record = dict(**measured, formula="moe-active-causal-edges-v1", method=c.method, track=c.track,
                  model_hash=c.fingerprint, torch=torch.__version__.split("+")[0], source=compute.source_digest(c.method),
                  parameters=compute.parameters(c), anchor_flops_per_token=target, knob="expert_width",
                  relative_gap=measured["flops_per_token"]/target-1, admitted=True, measured_width_intervals=trials,
                  training_flops=measured["flops_per_token"]*track(c.track).total_tokens,
                  created=datetime.date.today().isoformat())
    path.write_text(json.dumps(record, indent=2) + "\n")
    write_config(config_path(c.method, c.track), c, dict(status="admitted", cost_record=str(path.relative_to(compute.REPO)),
                 flops_per_token=record["flops_per_token"], relative_gap=record["relative_gap"],
                 source_sha256=record["source"]["sha256"], torch=record["torch"]))
    print(f"Expert width {c.expert_width}, FLOPs/token bounds {interval(measured)}, baseline {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=8)
    calibrate(parser.parse_args().tokens)
