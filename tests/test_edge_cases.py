"""Boundary cases for model output validation and coordinate inference."""
import math
import json

import pytest

from lab25.geometry import box_errors, prediction_errors, wilson_ci
from lab25.pipeline import enforce_consistency
from lab25.probe import convert_with, infer_convention


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf, True, "10"])
def test_box_rejects_nonfinite_and_nonnumeric_coordinates(value):
    assert box_errors([value, 100, 500, 500])


@pytest.mark.parametrize("box", [[0, 0, 40, 50], [0, 0, 1000, 900]])
def test_area_limits_are_exclusive(box):
    assert box_errors(box)


def test_rounding_cannot_emit_an_invalid_prediction():
    box = [0.01, 0, 40.02, 50]
    assert not box_errors(box)
    out = enforce_consistency({"decision": "APPROVE", "abstain": False}, box)
    assert out["decision"] == "ABSTAIN" and out["box_norm1000"] is None
    assert out["consistency_fix"]


def test_string_false_is_not_used_as_a_boolean():
    out = enforce_consistency({"decision": "APPROVE", "abstain": "false"}, [100, 100, 500, 500])
    assert out["decision"] == "ABSTAIN" and out["consistency_fix"]


def test_invalid_reason_on_abstention_defaults_safely():
    out = enforce_consistency({"decision": "abstain", "abstain_reason": "unknown"}, [100, 100, 500, 500])
    assert out["abstain_reason"] == "MISSING_EVIDENCE" and out["box_norm1000"] is None


@pytest.mark.parametrize("latency", [math.nan, math.inf, True, -1])
def test_prediction_rejects_invalid_latency(latency):
    pred = {"image_id": "x", "category": "damage", "model_name": "test", "latency_ms": latency,
            "decision": "ABSTAIN", "abstain": True, "abstain_reason": "BLURRY", "box_norm1000": None}
    assert prediction_errors(pred)


def test_cannot_infer_convention_without_a_box():
    with pytest.raises(ValueError, match="evidence"):
        infer_convention([{"raw_box": None}])


def test_probe_ties_follow_documented_priority():
    result = infer_convention([{"raw_box": [100, 100, 500, 500],
                               "gold_box_norm1000": [100, 100, 500, 500], "img_w": 1000, "img_h": 1000}])
    assert (result["inferred_scale"], result["inferred_order"]) == ("norm1000", "xyxy")


def test_absolute_coordinates_use_both_processed_dimensions():
    assert convert_with([100, 800, 20, -10], 800, 200, "absolute_pixels", "yxyx") == [0, 100, 1000, 500]


def test_converter_refuses_unmeasured_convention(monkeypatch):
    from pathlib import Path
    from run_lab import load_converter
    conv = load_converter(Path(__file__).resolve().parents[1] / "submission")
    monkeypatch.setattr(conv, "INFERRED_SCALE", None)
    monkeypatch.setattr(conv, "INFERRED_ORDER", None)
    with pytest.raises(ValueError, match="INFERRED_SCALE"):
        conv.to_standard_box([100, 100, 500, 500], 800, 600)


@pytest.mark.parametrize("k,n", [(-1, 3), (4, 3), (True, 3)])
def test_wilson_rejects_invalid_counts(k, n):
    with pytest.raises(ValueError):
        wilson_ci(k, n)


@pytest.mark.parametrize("size,exception,valid", [
    (2, None, False),
    (2, {"approved_by": "coach", "allowed_members": 2}, True),
    (2, {"approved_by": "self", "allowed_members": 2}, False),
    (1, {"approved_by": "coach", "allowed_members": 2}, False),
    (3, None, True),
    (5, {"approved_by": "coach", "allowed_members": 2}, False),
])
def test_team_size_exception_is_explicit(tmp_path, size, exception, valid):
    from lab25.io_utils import group_info_errors
    info = {"group_name": "NoName", "members": [
        {"name": f"Member {i}", "student_id": f"S{i}", "role": "Lab"} for i in range(size)]}
    if exception is not None:
        info["team_size_exception"] = exception
    path = tmp_path / "group_info.json"
    path.write_text(json.dumps(info), encoding="utf-8")
    assert (not group_info_errors(path)) is valid
