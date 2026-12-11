"""Fix 3 red/green tests: output_file:<pattern> pieces in steps executor."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from topdown_agent.service.declarative import DeclarationError
from topdown_agent.service.executors import steps
from topdown_agent.service.models import ParamDef


def _spec() -> SimpleNamespace:
    return SimpleNamespace(
        default_binary="/opt/tool/bin",
        param_defs={"threads": ParamDef("threads", "int", default=2)},
        expected_output_patterns=("*.out",),
    )


def test_output_file_stem_and_fixed_name_expand_under_output_dir(tmp_path: Path) -> None:
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    out_dir.mkdir()
    raw = in_dir / "sampleA.dat"
    raw.write_text("data\n", encoding="utf-8")

    cb = steps.build_callbacks(
        None,
        "pipe-tool",
        {
            "kind": "steps",
            "inputs": {"raw": {"suffixes": [".dat"]}},
            "steps": [{"args": [
                "binary",
                "const:-i", "input:raw",
                "const:-o", "output_file:{stem}.out",
                "const:--log", "output_file:fixed.txt",
            ]}],
        },
        _spec,
    )
    argv = cb["build_command"]({}, (raw,), out_dir)
    assert argv == [
        "/opt/tool/bin",
        "-i", str(raw),
        "-o", str(out_dir / "sampleA.out"),
        "--log", str(out_dir / "fixed.txt"),
    ]


def test_output_file_explicit_group_picks_target_stem_and_marks_referenced(tmp_path: Path) -> None:
    db = tmp_path / "database.fasta"
    sample = tmp_path / "sampleB.dat"
    db.write_text(">P\nAAA\n", encoding="utf-8")
    sample.write_text("data\n", encoding="utf-8")
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    adapter = {
        "kind": "steps",
        "inputs": {
            "db": {"suffixes": [".fasta"]},
            "raw": {"suffixes": [".dat"]},
        },
        "steps": [{"args": [
            "binary",
            "input:db",
            "input:raw",
            "const:-o",
            "output_file:raw:{stem}.tsv",
        ]}],
    }
    cb = steps.build_callbacks(None, "pipe-tool", adapter, _spec)
    argv = cb["build_command"]({}, (db, sample), out_dir)
    assert argv[-2:] == ["-o", str(out_dir / "sampleB.tsv")]

    adapter_only_group_ref = {
        "kind": "steps",
        "inputs": {"raw": {"suffixes": [".dat"]}},
        "steps": [{"args": ["binary", "output_file:raw:{stem}.tsv"]}],
    }
    _, used_inputs = steps.referenced_declarations(adapter_only_group_ref)
    assert "raw" in used_inputs


@pytest.mark.parametrize("bad_piece", [
    "output_file:",
    "output_file:   ",
    "output_file:raw:",
    "output_file:missing:{stem}.out",
    "output_file:../escape.out",
    r"output_file:..\escape.out",
    "output_file:/abs.out",
    r"output_file:\\host\share\out.txt",
    r"output_file:C:\bad.txt",
    "output_file:raw:../escape.out",
])
def test_output_file_rejects_invalid_or_escaping_patterns(bad_piece: str) -> None:
    with pytest.raises(DeclarationError) as exc_info:
        steps.build_callbacks(
            None,
            "pipe-tool",
            {
                "kind": "steps",
                "inputs": {"raw": {"suffixes": [".dat"]}},
                "steps": [{"args": ["binary", "input:raw", bad_piece]}],
            },
            _spec,
        )
    assert "unknown piece" not in str(exc_info.value)


def test_output_file_rejects_symlink_escape_at_render_time(tmp_path: Path) -> None:
    in_dir = tmp_path / "in"
    in_dir.mkdir()
    raw = in_dir / "s.dat"
    raw.write_text("x\n", encoding="utf-8")

    outside = tmp_path / "outside"
    outside.mkdir()
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "sub").symlink_to(outside)

    cb = steps.build_callbacks(
        None,
        "pipe-tool",
        {
            "kind": "steps",
            "inputs": {"raw": {"suffixes": [".dat"]}},
            "steps": [{"args": ["binary", "input:raw", "output_file:sub/{stem}.out"]}],
        },
        _spec,
    )
    with pytest.raises(DeclarationError, match="resolves outside"):
        cb["build_command"]({}, (raw,), out_dir)


def test_output_file_handles_windows_backslash_input_path(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    cb = steps.build_callbacks(
        None,
        "pipe-tool",
        {
            "kind": "steps",
            "inputs": {"raw": {"suffixes": [".dat"]}},
            "steps": [{"args": ["binary", "input:raw", "output_file:{stem}.out"]}],
        },
        _spec,
    )
    win_input = Path(r"C:\runs\nested\sampleW.dat")
    argv = cb["build_command"]({}, (win_input,), out_dir)
    assert argv[-1] == str(out_dir / "sampleW.out")


def test_skill_card_documents_output_file_piece() -> None:
    skill_dir = Path(__file__).resolve().parents[2] / "topdown_agent" / "skills" / "tool-integration"
    body = (skill_dir / "SUBAGENT.md").read_text(encoding="utf-8")
    assert "字段、`steps.args`（含 `output_file`/`output_dir`）与 `type:` 全看 `scaffold` 骨架与 `check` 报错" in body
    assert "output_file" in steps._HEADS and "output_dir" in steps._BARE


@pytest.mark.parametrize("grp", ["s", "i", "a", "r", "C"])
def test_output_file_allows_single_letter_input_group_names(tmp_path: Path, grp: str) -> None:
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    out_dir.mkdir()
    sample = in_dir / f"sample_{grp}.dat"
    sample.write_text("x\n", encoding="utf-8")

    adapter = {
        "kind": "steps",
        "inputs": {grp: {"suffixes": [".dat"]}},
        "steps": [{"args": ["binary", f"input:{grp}", f"output_file:{grp}:{{stem}}.out"]}],
    }
    cb = steps.build_callbacks(None, "single-letter-grp", adapter, _spec)
    argv = cb["build_command"]({}, (sample,), out_dir)
    assert argv[-1] == str(out_dir / f"sample_{grp}.out")
    assert grp in steps.referenced_declarations(adapter)[1]


def test_output_file_still_refuses_windows_drive_paths(tmp_path: Path) -> None:
    del tmp_path
    for grp_decl, bad_piece in [
        ({"raw": {"suffixes": [".dat"]}}, "output_file:C:\\bad.out"),
        ({"raw": {"suffixes": [".dat"]}}, "output_file:C:/bad.out"),
        ({"raw": {"suffixes": [".dat"]}}, "output_file:D:bad.out"),
        ({"s": {"suffixes": [".dat"]}}, "output_file:s:\\bad.out"),
        ({"s": {"suffixes": [".dat"]}}, "output_file:s:/bad.out"),
    ]:
        with pytest.raises(DeclarationError):
            steps.build_callbacks(
                None,
                "drive-bad",
                {
                    "kind": "steps",
                    "inputs": grp_decl,
                    "steps": [{"args": ["binary", bad_piece]}],
                },
                _spec,
            )


@pytest.mark.parametrize("bad_pattern", ["output_file:*.tsv", "output_file:sub/hits_?.tsv"])
def test_output_file_rejects_glob_wildcards(bad_pattern: str) -> None:
    with pytest.raises(DeclarationError, match="wildcard|glob|pattern"):
        steps.build_callbacks(
            None,
            "glob-bad",
            {
                "kind": "steps",
                "inputs": {"raw": {"suffixes": [".dat"]}},
                "steps": [{"args": ["binary", "input:raw", bad_pattern]}],
            },
            _spec,
        )
