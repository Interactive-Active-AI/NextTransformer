"""The leaderboard is a view of immutable run records."""
import json
import math

import pytest

from nexttransformer.evaluation.scoring import WEIGHT_PCT, weighted_core
from nexttransformer.export_run import RESULTS, core_baselines, leaderboard_rows, ranked, summary


def test_discussion_159_scoring_and_input_validation():
    assert WEIGHT_PCT.keys() == core_baselines().keys()
    assert math.fsum(WEIGHT_PCT.values()) == pytest.approx(100, abs=1e-7)
    assert WEIGHT_PCT["hellaswag"] == WEIGHT_PCT["hellaswag_zeroshot"]
    scores = dict.fromkeys(WEIGHT_PCT, 0.0)
    scores["boolq"] = -0.5
    assert weighted_core(scores) == pytest.approx(-0.5 * 0.0249290072)
    for bad in [dict(scores, extra=1), dict(scores, piqa=math.nan), dict(scores, piqa=math.inf), {}]:
        with pytest.raises(ValueError):
            weighted_core(bad)


def test_published_final_and_historical_measurements_stay_distinct():
    board = {r["id"]: r for r in leaderboard_rows()}
    dense = board["dense_full"]
    assert dense["bpb"] == pytest.approx(0.66446017756)
    assert dense["core"] == pytest.approx(35.21536726)
    assert dense["equal"] == pytest.approx(33.095153)
    assert board["loomformer_v2"]["core"] == pytest.approx(40.495343)
    assert board["attnres_full_canon_abcd"]["bpb"] is not None
    assert board["attnres_full_canon_abcd"]["rank"] is None
    assert board["sssl"]["bpb"] is None and board["sssl"]["rank"] is None
    assert "hydra" not in board and "canon_depth_lab" not in board
    for key in ("core", "equal"):
        entries = {r["id"]: r for r in leaderboard_rows(metric=key)}
        assert entries["sssl"]["rank"] and entries["attnres_full_canon_abcd"]["rank"]
    for record in board.values():
        run = json.loads((RESULTS / "runs" / (record["id"] + ".json")).read_text())
        assert record["bpb"] == run.get("finalBpb")
        for event in run["taskEvaluations"]:
            assert math.isfinite(weighted_core(event["centered"]))


def test_rank_before_rounding_and_leave_gaps_after_ties():
    rows = [dict(method=k, bpb=v, core=v) for k, v in
            [("missing", None), ("b", 0.663), ("c", 0.6630001), ("a", 0.663)]]
    assert [(r["method"], r["rank"]) for r in ranked(rows, "bpb")] == [
        ("a", 1), ("b", 1), ("c", 3), ("missing", None)]
    assert [r["rank"] for r in ranked(rows, "core")] == [1, 2, 2, None]
    with pytest.raises(ValueError):
        summary(metric="val")


def test_an_unaccepted_repeat_cannot_replace_the_baseline(tmp_path):
    root = tmp_path / "results"
    for folder in ("runs", "methods"):
        (root / folder).mkdir(parents=True)
        path = RESULTS / folder / "dense_full.json"
        (root / folder / path.name).write_bytes(path.read_bytes())
    repeat = json.loads((root / "runs/dense_full.json").read_text())
    repeat.pop("baselineAcceptance")
    repeat.update(id="repeat", lastRecordedAt=repeat["lastRecordedAt"] + 1)
    (root / "runs/repeat.json").write_text(json.dumps(repeat))
    assert [r["id"] for r in leaderboard_rows(root)] == ["dense_full"]
