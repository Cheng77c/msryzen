"""Tests for extended declarative progress.patterns[] fields and real-hook equivalence."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
import yaml

from topdown_agent.service import checks, packs
from topdown_agent.service.models import ToolProgress
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service.toolpacks import ToolpackError


def _load_progress_synth(
    tmp_path: Path,
    *,
    tool_id: str,
    patterns: list[dict[str, Any]],
) -> Any:
    suite = {
        "pack_schema": 1,
        "id": "progress-suite",
        "version": "1.0.0",
        "pack_rev": 1,
        "license": {"spdx": "MIT", "redistributable": True},
        "platforms": {"linux-64": {"source": "link"}, "win-64": {"source": "link"}},
        "requires_types": ["_formats>=1"],
    }
    suite_dir = tmp_path / suite["id"] / suite["version"]
    tdir = suite_dir / "tools" / tool_id
    tdir.mkdir(parents=True, exist_ok=True)
    (suite_dir / "suite.yml").write_text(yaml.safe_dump(suite, sort_keys=False), encoding="utf-8")
    meta: dict[str, Any] = {
        "id": tool_id,
        "label": "Demo Progress Tool",
        "summary": "Synthetic pack for progress.patterns tests",
        "family": ["top-down", "convert"],
        "binary": {"program": "demo-progress-bin"},
        "supported_input_extensions": [".mzML"],
        "inputs": [{"role": "spectra", "type": "mzml", "extensions": [".mzML"]}],
        "outputs": [{"pattern": "out.tsv", "type": "file", "required": True}],
        "params": [{"name": "threads", "type": "int", "default": 1, "core": True}],
        "run": {
            "form": "command",
            "kind": "argv",
            "argv": {
                "param_style": "gnu",
                "inputs": [{"role": "spectra", "extensions": [".mzML"]}],
                "output": {"name": "out.tsv"},
            },
        },
        "resources": {"progress": {"patterns": patterns}},
    }
    (tdir / "meta.yml").write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")
    return packs.load_builtin(tmp_path, platform="linux-64")[tool_id]


def _assert_progress_matches_hook(actual: Any, expected: Any) -> None:
    """Compare ToolProgress fields strictly while validating UTC timestamp separately."""
    if expected is None:
        assert actual is None
        return
    assert actual is not None
    assert actual.timestamp, "Declarative progress must carry a non-empty UTC timestamp"
    parsed_ts = datetime.fromisoformat(actual.timestamp)
    assert parsed_ts.tzinfo is not None
    assert actual.status == expected.status
    assert actual.message == expected.message
    assert actual.elapsed_seconds == round(expected.elapsed_seconds, 3)
    assert actual.current == expected.current
    assert actual.total == expected.total
    assert actual.percent == expected.percent
    assert actual.last_log_line == expected.last_log_line


def test_progress_patterns_all_extended_features(tmp_path: Path) -> None:
    """Extended patterns support status, message group/template, percent/total, cap, ignore_case, truncation."""
    spec = _load_progress_synth(
        tmp_path,
        tool_id="demo-prog",
        patterns=[
            {
                "regex": r"^step (?P<current>\d+): (?P<message>.+)$",
                "total": 4,
                "max_percent": 100.0,
                "message": "Step {current}/{total}: {message}",
                "max_message_len": 30,
                "max_log_line": 40,
            },
            {
                "regex": r"finished all work",
                "ignore_case": True,
                "status": "completed",
                "percent": 100.0,
                "max_message_len": 25,
                "max_log_line": 30,
            },
            {
                "regex": r"fatal error",
                "ignore_case": True,
                "status": "failed",
            },
        ],
    )

    p1 = checks.parse_progress(spec, "step 2: loading spectra", {}, "", 3.25)
    assert p1 is not None
    assert p1.status == "running"
    assert p1.current == 2 and p1.total == 4 and p1.percent == 50.0
    assert p1.message == "Step 2/4: loading spectra"

    # Clamped percent + message/log truncation.
    long_line = "step 6: " + "x" * 80
    p2 = checks.parse_progress(spec, long_line, {}, "", 4.0)
    assert p2 is not None
    assert p2.current == 6 and p2.total == 4 and p2.percent == 100.0
    assert len(p2.message) == 30
    assert p2.last_log_line is not None and len(p2.last_log_line) == 40

    # ignore_case + fixed status + fixed percent.
    p3 = checks.parse_progress(spec, "  FINISHED ALL WORK successfully now  ", {}, "", 5.5)
    assert p3 is not None
    assert p3.status == "completed"
    assert p3.percent == 100.0
    assert p3.message == "FINISHED ALL WORK success"
    assert p3.last_log_line == "FINISHED ALL WORK successfully"

    p4 = checks.parse_progress(spec, "FATAL ERROR encountered", {}, "", 6.0)
    assert p4 is not None and p4.status == "failed"

    assert checks.parse_progress(spec, "unrelated chatter", {}, "", 7.0) is None


@pytest.mark.parametrize(
    ("bad_patterns", "match"),
    [
        ([{"regex": "ok", "unknown_key": 1}], "unknown_key"),
        ([{"regex": "[unclosed"}], "regular expression"),
        ([{"regex": r"(?P<bogus>\d+)"}], "bogus"),
        ([{"regex": "ok", "status": "paused"}], "paused"),
        ([{"regex": "ok", "percent": 150}], "100"),
        ([{"regex": "ok", "total": 0}], "1"),
        ([{"regex": "ok", "message": "bad {unknown_placeholder}"}], "unknown_placeholder"),
    ],
)
def test_invalid_progress_patterns_rejected_at_load_time(
    tmp_path: Path,
    bad_patterns: list[dict[str, Any]],
    match: str,
) -> None:
    """Malformed progress.patterns entries fail closed at pack load time."""
    with pytest.raises(ToolpackError, match=match):
        _load_progress_synth(tmp_path, tool_id="demo-bad-prog", patterns=bad_patterns)


# ── Real-hook equivalence tests (from P4 gap reports) ────────────────────────


def test_equivalence_philosopher_database_parse_progress(tmp_path: Path) -> None:
    """(?P<message>...) + status: completed + max_log_line matches philosopher-database hooks.py."""
    spec = _load_progress_synth(
        tmp_path,
        tool_id="synth-phildb",
        patterns=[
            {
                "regex": r'level=info msg="(?P<message>[^"]*Done[^"]*)"',
                "status": "completed",
                "max_log_line": 200,
            },
            {
                "regex": (
                    r'level=info msg="(?P<message>[^"]*'
                    r'(?:Creating workspace|Generating the target-decoy|Creating file)[^"]*)"'
                ),
                "max_log_line": 200,
            },
        ],
    )
    from topdown_agent.service.specs import TOOL_SPECS

    real_spec = TOOL_SPECS["philosopher-database"]
    lines = [
        'time="2026-01-01" level=info msg="Creating workspace"',
        'time="2026-01-01" level=info msg="Generating the target-decoy database"',
        'time="2026-01-01" level=info msg="Done"',
        'time="2026-01-01" level=info msg="Unrelated debug line"',
        '  time="2026-01-01" level=info msg="Creating file ' + ("a" * 240) + '"  ',
    ]
    for line in lines:
        _assert_progress_matches_hook(
            checks.parse_progress(spec, line, {}, "", 12.5),
            checks.parse_progress(real_spec, line, {}, "", 12.5),
        )


def test_equivalence_percolator_parse_progress(tmp_path: Path) -> None:
    """Fixed total + max_percent + message template + max_log_line matches percolator hooks.py."""
    spec = _load_progress_synth(
        tmp_path,
        tool_id="synth-perc-prog",
        patterns=[
            {
                "regex": r"^Iteration\s+(?P<current>\d+)\s*:",
                "total": 10,
                "max_percent": 100.0,
                "message": "SVM iteration {current}",
                "max_log_line": 200,
            },
        ],
    )
    perc_spec = TOOL_SPECS["percolator"]
    lines = [
        "Iteration 1: estimated 1200 target PSMs",
        "Iteration 5: estimated 1450 target PSMs",
        "Iteration 15: " + ("x" * 250),
        "Reading tab-delimited input",
    ]
    for line in lines:
        _assert_progress_matches_hook(
            checks.parse_progress(spec, line, {}, "", 9.25),
            checks.parse_progress(perc_spec, line, {}, "", 9.25),
        )


def test_equivalence_maxquant_parse_progress(tmp_path: Path) -> None:
    """ignore_case + fixed percent + completed status + line truncation matches maxquant hooks.py."""
    def _mq(regex: str, pct: float, status: str | None = None) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "regex": regex,
            "ignore_case": True,
            "percent": pct,
            "max_message_len": 120,
            "max_log_line": 200,
        }
        if status is not None:
            entry["status"] = status
        return entry

    spec = _load_progress_synth(
        tmp_path,
        tool_id="synth-mq-prog",
        patterns=[
            _mq("Testing fasta", 5.0),
            _mq("Feature detect", 25.0),
            _mq("Calculating peak", 40.0),
            _mq("Andromeda", 55.0),
            _mq("Matching between runs", 75.0),
            _mq("Label-free", 85.0),
            _mq("Finish writing tables", 98.0, status="completed"),
        ],
    )
    # Frozen outputs of the former maxquant hooks.py parse_progress (the pack now declares the patterns).
    andromeda = "Andromeda search " + ("z" * 240)

    def _hook(message: str, pct: float, status: str = "running", last: str | None = None) -> ToolProgress:
        return ToolProgress(tool="maxquant", status=status, message=message, timestamp="", elapsed_seconds=4.5,
                            percent=pct, last_log_line=message if last is None else last)

    expected = {
        "  testing FASTA files now  ": _hook("testing FASTA files now", 5.0),
        andromeda: _hook(andromeda[:120], 55.0, last=andromeda[:200]),
        "Finish writing tables 100%": _hook("Finish writing tables 100%", 98.0, "completed"),
        "random stderr line": None,
    }
    for line, hook_out in expected.items():
        _assert_progress_matches_hook(checks.parse_progress(spec, line, {}, "", 4.5), hook_out)
        _assert_progress_matches_hook(checks.parse_progress(TOOL_SPECS["maxquant"], line, {}, "", 4.5), hook_out)


def test_equivalence_diann_parse_progress(tmp_path: Path) -> None:
    """status: completed + truncation matches diann hooks.py."""
    spec = _load_progress_synth(
        tmp_path,
        tool_id="synth-diann-prog",
        patterns=[
            {"regex": "Done", "status": "completed", "max_message_len": 120, "max_log_line": 200},
            {
                "regex": r"Loading|Processing|Identif|Quantify|Writing|Cross-run|report\.tsv",
                "max_message_len": 120,
                "max_log_line": 200,
            },
        ],
    )
    diann_spec = TOOL_SPECS["diann"]
    lines = [
        "[0:10] Loading spectral library " + ("y" * 220),
        "[2:12] Done",
        "[0:01] DIA-NN 1.8.2 beta 8",
    ]
    for line in lines:
        _assert_progress_matches_hook(
            checks.parse_progress(spec, line, {}, "", 12.5),
            checks.parse_progress(diann_spec, line, {}, "", 12.5),
        )
