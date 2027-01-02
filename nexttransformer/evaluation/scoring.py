"""Dense 49.152B leaderboard scoring. The trainer and immutable records keep their original aggregate."""
import json
import math
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType

# Discussion #159, λ = 0.50. Percentages already include the blend and the HellaSwag split.
# These are frozen. Adding a record must never recalibrate the weights.
WEIGHT_PCT = MappingProxyType(json.loads(Path(__file__).with_name("core-22-weights.json").read_text()))
if len(WEIGHT_PCT) != 22 or not math.isclose(math.fsum(WEIGHT_PCT.values()), 100, abs_tol=1e-6):
    raise ValueError("Expected 22 CORE task weights totaling 100%")


def weighted_core(centered: Mapping[str, float]) -> float:
    """Score one full taskEvaluations event on the record's fractional scale, including negative scores."""
    if centered.keys() != WEIGHT_PCT.keys():
        raise ValueError("Dense CORE requires exactly the 22 registered tasks")
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
               for v in centered.values()):
        raise ValueError("Dense CORE requires finite centered scores")
    return math.fsum(weight * centered[task] for task, weight in WEIGHT_PCT.items()) / 100
