# Copyright 2026 Alibaba Cloud
# Licensed under the Apache License, Version 2.0.

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "assets/scripts/analyze_solve_rate.py"


def write_evaluation(root: Path, repeat: int, errors: list[str]) -> None:
    host = root / "host1"
    run = host / "out" / f"repeat-{repeat}" / "arm-a" / "run"
    run.mkdir(parents=True)
    selected = ["pass", "fail", "worker", "empty", "timeout"]
    (run.parent / "selection.json").write_text(
        json.dumps({"instance_ids": selected, "attempt_complete": True})
    )
    preds = {
        i: {"instance_id": i, "model_patch": "" if i == "empty" else "patch"}
        for i in selected[:-1]
    }
    path = run / "preds.json"
    path.write_text(json.dumps(preds))
    evaluation = host / "eval" / f"repeat-{repeat}-arm-a"
    out = evaluation / "evaluate"
    out.mkdir(parents=True)
    (evaluation / ".eval-complete").write_text(
        f"{hashlib.sha256(path.read_bytes()).hexdigest()} run-{repeat}\n"
    )
    (out / f"model.run-{repeat}.json").write_text(
        json.dumps(
            {
                "submitted_instances": len(preds),
                "completed_instances": 2 if errors else 3,
                "resolved_ids": ["pass"],
                "unresolved_ids": ["fail"] if errors else ["fail", "worker"],
                "error_ids": errors,
                "incomplete_ids": ["timeout"],
                "empty_patch_ids": ["empty"],
            }
        )
    )


@pytest.mark.parametrize("errored", [True, False])
def test_verified_predictions_require_a_verdict_for_each_submitted_patch(
    tmp_path: Path, errored: bool
) -> None:
    write_evaluation(tmp_path, 1, ["worker"] if errored else [])
    write_evaluation(tmp_path, 2, [])
    output = tmp_path / "summary.json"
    subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--evals",
            str(tmp_path),
            "--runs",
            str(tmp_path),
            "-o",
            str(output),
        ],
        check=True,
    )
    doc = json.loads(output.read_text())
    first = doc["per_repeat_arm"]["repeat1-arma"]
    assert first["selected"] == 5
    assert first["unscored_ids"] == (["worker"] if errored else [])
    assert first["unresolved_ids"] == (
        ["empty", "fail", "timeout"]
        if errored
        else ["empty", "fail", "timeout", "worker"]
    )
    assert first["evaluation_complete"] is (not errored)
    assert first["solve_rate_pct"] == (None if errored else 20)
    assert doc["per_repeat_arm"]["repeat2-arma"]["solve_rate_pct"] == 20
    assert doc["pooled_by_arm_over_repeats"]["a"]["solve_rate_pct"] == (
        None if errored else 20
    )
    counts = {
        r["instance_id"]: r["failed_cells"] for r in doc["instances_failing_most_often"]
    }
    assert counts["worker"] == (1 if errored else 2)
    assert counts["fail"] == counts["timeout"] == 2
