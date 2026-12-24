# Copyright 2026 Alibaba Cloud
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Trace archives can name the same execution more than once."""

import csv
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from swe_runner.trace_extraction.analysis import analyze_trace_files
from swe_runner.trace_extraction.export import write_trace_analysis_csvs
from swe_runner.trace_extraction.helpers import ExtractionError


def trace(root: Path, case: str, index: int, inputs: int) -> Path:
    path = root / case / f"trace{index}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "session_id": f"trial-{index}",
                "models": ["agent"],
                "total_input_tokens": inputs,
                "total_output_tokens": 5,
                "total_steps": index,
                "tool_call_count": index,
                "tool_call_counts": {"read": index},
            }
        ),
        encoding="utf-8",
    )
    return path


def link(source: Path, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        dest.hardlink_to(source)
    except OSError as error:
        pytest.skip(f"hard links unavailable: {error}")
    return dest


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_cli_exports_one_execution_per_file_to_all_reports(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from swe_runner.cli import app

    root, output = tmp_path / "archive", tmp_path / "output"
    first = trace(root, "case", 1, 100)
    trace(root, "case", 2, 300)
    link(first, first.with_name("trace-saved.json"))
    result = CliRunner().invoke(app, ["analyze-traces", "--trace-root", str(root), "--output", str(output)])
    assert result.exit_code == 0, result.output
    reports = output / "analyze-traces"
    (summary,) = rows(reports / "trace_summary.csv")
    assert summary["执行次数"] == "2"
    assert summary["平均输入Token数"] == "200.00"
    assert summary["平均总Token数"] == "205.00"
    (model,) = rows(reports / "trace_model_summary.csv")
    assert model["总输入Token数"] == "400"
    assert model["总输出Token数"] == "10"
    assert len(rows(reports / "trace_details" / "case.csv")) == 2
    assert len(rows(reports / "trace_metrics" / "trace_metrics.csv")) == 2


@pytest.mark.parametrize("selected", [False, True])
def test_deduplication_is_per_case_and_keeps_distinct_copies(tmp_path: Path, selected: bool) -> None:
    root = tmp_path / "traces"
    first = trace(root, "a", 1, 40)
    same = link(first, first.with_name("trace2.json"))
    other = link(first, root / "b" / "trace1.json")
    copy = first.with_name("trace3.json")
    shutil.copyfile(first, copy)
    files = [other, first, same, first, copy] if selected else None
    details, summary = analyze_trace_files(root, trace_files=files, include_metrics=True)
    assert [(r["instance_id"], r["execution_count"]) for r in summary] == [("a", 2), ("b", 1)]
    assert [r["task_id"] for r in details] == ["trial-1"] * 3
    write_trace_analysis_csvs(root, tmp_path / "report", trace_files=files)
    (model,) = rows(tmp_path / "report" / "trace_model_summary.csv")
    assert model["用例数"] == "2"
    assert model["执行次数"] == "3"
    assert model["总输入Token数"] == "120"


def test_missing_file_numbers_use_resolved_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    first = trace(tmp_path, "case", 1, 10)
    second = trace(tmp_path, "case", 2, 30)
    alias = first.with_name("trace-alias.json")
    try:
        alias.symlink_to(first)
    except OSError as error:
        pytest.skip(f"symlinks unavailable: {error}")
    stat = Path.stat

    def no_file_number(self: Path, *, follow_symlinks: bool = True) -> os.stat_result | SimpleNamespace:
        info = stat(self, follow_symlinks=follow_symlinks)
        if self in (first, second, alias):
            return SimpleNamespace(st_dev=info.st_dev, st_ino=0, st_mode=info.st_mode)
        return info

    monkeypatch.setattr(Path, "stat", no_file_number)
    details, summary = analyze_trace_files(tmp_path, trace_files=[first, second, alias])
    assert len(details) == 2
    assert summary[0]["avg_input_tokens"] == "20.00"


def test_selected_links_are_counted_again_after_replacement(tmp_path: Path) -> None:
    path = trace(tmp_path, "case", 1, 25)
    alias = link(path, path.with_name("trace2.json"))
    selected = [path, alias]
    details, summary = analyze_trace_files(tmp_path, trace_files=selected, include_metrics=True)
    assert len(details) == 1
    assert json.loads(str(summary[0]["tool_call_counts"])) == {"read": 1}
    alias.unlink()
    trace(tmp_path, "case", 2, 75)
    details, summary = analyze_trace_files(tmp_path, trace_files=selected, include_metrics=True)
    assert [row["total_input_tokens"] for row in details] == [25, 75]
    assert summary[0]["avg_input_tokens"] == "50.00"
    assert summary[0]["avg_tool_call_count"] == "1.50"
    assert json.loads(str(summary[0]["tool_call_counts"])) == {"read": 3}


@pytest.mark.parametrize("selected", [False, True])
def test_identity_lookup_failure_preserves_published_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, selected: bool
) -> None:
    root, output = tmp_path / "traces", tmp_path / "reports"
    first = trace(root, "case", 1, 10)
    write_trace_analysis_csvs(root, output)
    files = {file: file.read_bytes() for file in output.rglob("*.csv")}
    second = trace(root, "case", 2, 20)
    stat = Path.stat

    def unavailable(self: Path, *, follow_symlinks: bool = True) -> os.stat_result:
        if self == second:
            raise PermissionError("archived file offline")
        return stat(self, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(Path, "stat", unavailable)
    with pytest.raises(ExtractionError) as exc:
        write_trace_analysis_csvs(root, output, trace_files=[first, second] if selected else None)
    assert str(second) in str(exc.value)
    assert isinstance(exc.value.__cause__, PermissionError)
    assert files == {file: file.read_bytes() for file in output.rglob("*.csv")}
