"""Local evidence audit; does not replace the TA's private grader."""
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from client import GENESIS, chain_hash
from lab25.geometry import iou, prediction_errors
from lab25.io_utils import load_gold, read_jsonl, sha256_file, sha256_text
from lab25.parsing import extract_fields, extract_raw_box
from lab25.pipeline import enforce_consistency
from run_lab import cmd_check, load_converter


def main():
    sub = ROOT / "submission"
    assert cmd_check(sub), "dataset validation failed"
    expected = {"group_info.json", "images", "gold.jsonl", "convention_probe.json", "converter.py",
                "token_sweep.csv", "predictions_main.jsonl", "predictions_stress.jsonl", "raw_traces.jsonl",
                "overlays", "report.md"}
    assert {p.name for p in sub.iterdir()} == expected, "submission must contain exactly 11 entries"
    gold = load_gold(sub)
    conv = load_converter(sub)
    traces = read_jsonl(sub / "raw_traces.jsonl")
    by_id = {}
    previous = GENESIS
    for trace in traces:
        assert trace["prev_hash"] == previous and trace["hash"] == chain_hash(previous, trace), "broken chain"
        assert trace["trace_id"] not in by_id, "duplicate trace id"
        by_id[trace["trace_id"]] = trace
        previous = trace["hash"]
        assert trace["backend"] == "openai" and "qwen3-vl" in trace["model"].lower(), "not a real endpoint trace"
        assert trace["prompt_sha256"] == sha256_text(trace["system_prompt"] + "\n\n" + trace["user_prompt"])
        assert trace["image_sha256"] == sha256_file(sub / gold[trace["image_id"]]["file"])
        assert trace["latency_ms"] > 0
    preds = read_jsonl(sub / "predictions_main.jsonl") + read_jsonl(sub / "predictions_stress.jsonl")
    assert len(preds) == 15
    for pred in preds:
        assert not prediction_errors(pred), (pred["image_id"], prediction_errors(pred))
        trace = by_id[pred["trace_id"]]
        assert trace["image_id"] == pred["image_id"]
        assert pred["model_name"] == trace["model"]
        for aux in pred.get("aux_trace_ids", []):
            assert by_id[aux]["image_id"] == pred["image_id"]
        fields = extract_fields(trace["raw_response"])
        if trace["stage"] == "injection_check":
            assert fields.get("injection_found") in (True, "true", "True")
            assert pred["abstain_reason"] == "INJECTION_SUSPECTED" and pred["abstain"]
        else:
            raw = extract_raw_box(trace["raw_response"])
            g = gold[pred["image_id"]]
            w, h = trace.get("processed_image_wh") or (g["width"], g["height"])
            box = conv.to_standard_box(raw, w, h) if raw else None
            rebuilt = enforce_consistency(fields, box)
            for field in ("decision", "abstain", "abstain_reason", "box_norm1000", "rationale"):
                assert pred[field] == rebuilt[field], (pred["image_id"], field)
    probe = json.loads((sub / "convention_probe.json").read_text(encoding="utf-8"))
    assert (probe["inferred_scale"], probe["inferred_order"]) == (conv.INFERRED_SCALE, conv.INFERRED_ORDER)
    for row in probe["images"]:
        trace = by_id[row["trace_id"]]
        assert row["raw_box"] == extract_raw_box(trace["raw_response"])
        box = conv.to_standard_box(row["raw_box"], row["img_w"], row["img_h"])
        assert box == row["converted_box_norm1000"]
        assert abs(iou(box, row["gold_box_norm1000"]) - row["iou_with_gold"]) < 0.0001
    with (sub / "token_sweep.csv").open(encoding="utf-8", newline="") as f:
        sweep = list(csv.DictReader(f))
    assert len({r["max_pixels"] for r in sweep}) >= 4
    assert len({by_id[r["trace_id"]]["prompt_sha256"] for r in sweep}) == 1
    for row in sweep:
        trace = by_id[row["trace_id"]]
        assert int(row["max_pixels"]) == trace["request_params"]["max_pixels"]
        assert int(row["visual_tokens"]) == trace["usage"]["visual_tokens"]
        raw = extract_raw_box(trace["raw_response"])
        g = gold[trace["image_id"]]
        w, h = trace.get("processed_image_wh") or (g["width"], g["height"])
        box = [round(v) for v in conv.to_standard_box(raw, w, h)] if raw else None
        assert json.loads(row["pred_box_norm1000"]) == box
        assert abs(float(row["iou_damage"]) - iou(box, g["gold_box_norm1000"])) < 0.0001
    result = {"trace_count": len(traces), "prediction_count": len(preds), "hash_chain_valid": True,
              "all_predictions_reconstructed": True, "real_endpoint_only": True,
              "dataset": "13 AI-generated images under coach exception confirmed by user",
              "private_grader": "not run; this is a local audit"}
    outputs_dir = ROOT / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    (outputs_dir / "submission_audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
