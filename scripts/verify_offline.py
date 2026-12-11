"""Verify required exercises in an isolated copy, using an explicitly measured MOCK convention.

Run: python scripts/verify_offline.py
No model call, mock trace or synthetic image is written into the real submission/.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]


def main():
    outputs = ROOT / "outputs"
    outputs.mkdir(exist_ok=True)
    sandbox = Path(tempfile.mkdtemp(prefix="offline_", dir=outputs))
    for folder in ("src", "tests"):
        shutil.copytree(ROOT / folder, sandbox / folder, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy2(ROOT / "pytest.ini", sandbox / "pytest.ini")
    sub = sandbox / "submission"
    sub.mkdir()
    for filename in ("converter.py", "report.md"):
        shutil.copy2(ROOT / "submission" / filename, sub / filename)

    def run(name, *arguments):
        result = subprocess.run([sys.executable, *arguments], cwd=sandbox,
                                capture_output=True, text=True, encoding="utf-8",
                                errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        (sandbox / f"{name}.log").write_text(result.stdout + result.stderr, encoding="utf-8")
        if result.returncode:
            raise RuntimeError(f"{name} failed: {result.stdout}\n{result.stderr}")
        print(f"{name}: OK", flush=True)
        return result.stdout.strip()

    run("dataset", "src/make_synthetic_dataset.py", "--out", "submission")
    run("probe_mock", "src/run_lab.py", "probe", "--backend", "mock")
    probe = json.loads((sub / "convention_probe.json").read_text(encoding="utf-8"))
    if probe["model"] != "mock-vlm" or not all(row["raw_box"] for row in probe["images"]):
        raise RuntimeError("Expected a complete MOCK probe fixture")
    converter = sub / "converter.py"
    source = converter.read_text(encoding="utf-8")
    for constant, key in (("INFERRED_SCALE", "inferred_scale"), ("INFERRED_ORDER", "inferred_order")):
        original = next(line for line in source.splitlines() if line.startswith(constant + " = "))
        source = source.replace(original, f"{constant} = {probe[key]!r}", 1)
    converter.write_text(source, encoding="utf-8")
    test_output = run("tests", "-m", "pytest", "tests/test_public.py", "tests/test_release_guards.py",
                      "tests/test_edge_cases.py", "-p", "no:cacheprovider")
    run("pipeline_mock", "src/run_lab.py", "all", "--backend", "mock")

    sys.path.insert(0, str(sandbox / "src"))
    from client import GENESIS, chain_hash
    from lab25.geometry import prediction_errors
    traces = [json.loads(line) for line in (sub / "raw_traces.jsonl").read_text(encoding="utf-8").splitlines()]
    previous = GENESIS
    for trace in traces:
        if trace["prev_hash"] != previous or trace["hash"] != chain_hash(previous, trace):
            raise RuntimeError("MOCK trace chain validation failed")
        previous = trace["hash"]
    predictions = []
    for filename in ("predictions_main.jsonl", "predictions_stress.jsonl"):
        predictions.extend(json.loads(line) for line in (sub / filename).read_text(encoding="utf-8").splitlines())
    if len(predictions) != 15 or any(prediction_errors(p) for p in predictions):
        raise RuntimeError("Expected 15 schema-valid MOCK predictions")
    trace_by_id = {t["trace_id"]: t for t in traces}
    if any(p["trace_id"] not in trace_by_id for p in predictions):
        raise RuntimeError("A MOCK prediction references a missing trace")
    if len([p for p in sub.iterdir() if not p.name.startswith(".")]) != 11:
        raise RuntimeError("Expected exactly 11 entries in the isolated submission")
    summary = {"mode": "OFFLINE MOCK ONLY; not a real Qwen3-VL experiment",
               "python": sys.version, "sandbox": str(sandbox), "test_output": test_output,
               "mock_convention": {k: probe[k] for k in ("model", "inferred_scale", "inferred_order")},
               "mock_prediction_count": len(predictions), "mock_trace_count": len(traces),
               "hash_chain_valid": True, "submission_entry_count": 11,
               "real_submission_modified": False}
    (outputs / "offline_validation.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(test_output)
    print(f"Evidence: {outputs / 'offline_validation.json'}")
    print(f"MOCK overlays: {sub / 'overlays'}")
    print("Real endpoint convention and real model metrics are still pending.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
