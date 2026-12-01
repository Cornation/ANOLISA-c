# Copyright 2026 Alibaba Cloud
# Licensed under the Apache License, Version 2.0.

import json
import subprocess
import sys
from pathlib import Path

SCRIPT = (
    Path(__file__).resolve().parents[1] / "assets/scripts/analyze_reproducibility.py"
)


def write_repeat(root: Path, host: str, repeat: int, cases: dict) -> None:
    sweep = root / host / "out" / f"repeat-{repeat}"
    arm = sweep / "arm-a"
    results = arm / "run/results"
    results.mkdir(parents=True)
    (sweep / "sweep-summary.txt").write_text(
        f"sweep repeat={repeat} arms=a start\nall arms produced evidence-backed results\n"
    )
    stats = {}
    for iid, (tokens, ok, agrees) in cases.items():
        stats[iid] = {
            "prompt_tokens": tokens,
            "requests": 1,
            "aggregate_agrees": agrees,
        }
        (results / f"{iid}.json").write_text(
            json.dumps(
                {
                    "instance_id": iid,
                    "success": ok,
                    "patch_produced": ok,
                    "duration_seconds": 2,
                }
            )
        )
    (arm / "report.json").write_text(json.dumps({"instances": stats}))


def test_compare_each_instance_across_its_valid_repeats(tmp_path: Path) -> None:
    stable = (100, True, True)
    write_repeat(
        tmp_path, "host1", 1, {"stable": stable, "flips": stable, "once": stable}
    )
    write_repeat(tmp_path, "host1", 2, {"stable": stable, "flips": (200, False, True)})
    # One corrupt billing observation must not erase two already measured verdicts.
    write_repeat(tmp_path, "host1", 3, {"stable": stable, "flips": (9000, True, False)})
    # The same ID on a different host cannot become a second local observation.
    write_repeat(tmp_path, "host2", 2, {"once": stable})
    output = tmp_path / "report.json"
    subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--runs",
            str(tmp_path),
            "--repeats",
            "3,2,1,1",
            "-o",
            str(output),
        ],
        check=True,
    )
    report = json.loads(output.read_text())
    assert report["repeats_present_by_arm_host"]["a"] == {
        "host1": [1, 2, 3],
        "host2": [2],
    }
    arm = report["by_arm"]["a"]
    assert arm["instances_compared"] == 2
    assert arm["verdict_flips"] == 1
    assert arm["instances_bit_identical_prompt_tokens"] == 1
    assert arm["prompt_tokens_cv_pct"]["max"] == 33.33


def test_empty_repeat_does_not_create_or_discard_pairs(tmp_path: Path) -> None:
    write_repeat(tmp_path, "host1", 1, {"a": (10, True, True), "b": (20, True, True)})
    write_repeat(tmp_path, "host1", 2, {"a": (10, True, True)})
    write_repeat(tmp_path, "host1", 3, {})
    output = tmp_path / "report.json"
    subprocess.run(
        [sys.executable, str(SCRIPT), "--runs", str(tmp_path), "-o", str(output)],
        check=True,
    )
    arm = json.loads(output.read_text())["by_arm"]["a"]
    assert (arm["instances_compared"], arm["verdict_flips"]) == (1, 0)
