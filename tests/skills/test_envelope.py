"""Unit tests for ``topdown_agent/skills/_scriptkit/envelope.py``."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from tests.skills.conftest import SKILLS_ROOT, run_python_script
from topdown_agent.skills._scriptkit.envelope import (
    EXIT_ERROR,
    EXIT_OK,
    EXIT_USAGE,
    OutPathError,
    emit_error,
    emit_ok,
    error_envelope,
    ok_envelope,
    resolve_out_dir,
)


def test_exit_constants_match_script_contract() -> None:
    assert EXIT_OK == 0
    assert EXIT_ERROR == 1
    assert EXIT_USAGE == 2


def test_emit_ok_writes_single_json_object_and_returns_zero(capsys) -> None:
    code = emit_ok({"count": 3, "label": "蛋白"}, next="run next step")
    captured = capsys.readouterr()
    assert code == 0
    assert captured.err == ""
    lines = captured.out.strip().splitlines()
    assert len(lines) == 1
    assert "蛋白" in lines[0]
    assert json.loads(lines[0]) == {
        "ok": True,
        "data": {"count": 3, "label": "蛋白"},
        "next": "run next step",
    }


def test_ok_envelope_defaults_next_to_empty_string() -> None:
    assert ok_envelope({"items": []}) == {"ok": True, "data": {"items": []}, "next": ""}


def test_emit_error_writes_required_and_optional_fields(capsys) -> None:
    code = emit_error(
        "SPEC_INVALID",
        "bad field",
        "fix the field and retry",
        field="inputs",
        example={"role": "mzml"},
        needs_human=True,
        data={"hint_class": "argv"},
    )
    captured = capsys.readouterr()
    assert code == 1
    assert captured.err == ""
    lines = captured.out.strip().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0]) == {
        "ok": False,
        "error_code": "SPEC_INVALID",
        "message": "bad field",
        "next_step": "fix the field and retry",
        "field": "inputs",
        "example": {"role": "mzml"},
        "needs_human": True,
        "data": {"hint_class": "argv"},
    }


def test_error_envelope_omits_optional_fields_when_unset() -> None:
    env = error_envelope("PROGRAM_NOT_FOUND", "missing tool", "install tool", needs_human=False)
    assert env == {
        "ok": False,
        "error_code": "PROGRAM_NOT_FOUND",
        "message": "missing tool",
        "next_step": "install tool",
    }


@pytest.mark.parametrize(
    "kwargs",
    [
        {"error_code": "", "message": "m", "next_step": "n"},
        {"error_code": "not_upper", "message": "m", "next_step": "n"},
        {"error_code": "BAD-CODE", "message": "m", "next_step": "n"},
        {"error_code": "OK_CODE", "message": "", "next_step": "n"},
        {"error_code": "OK_CODE", "message": "m", "next_step": ""},
    ],
)
def test_error_envelope_rejects_malformed_required_fields(kwargs: dict[str, str]) -> None:
    with pytest.raises(ValueError):
        error_envelope(**kwargs)


def test_error_envelope_rejects_unknown_extra_or_non_bool_needs_human() -> None:
    with pytest.raises(TypeError):
        error_envelope("OK_CODE", "m", "n", unexpected="x")
    with pytest.raises(TypeError):
        error_envelope("OK_CODE", "m", "n", needs_human="yes")


def test_resolve_out_dir_accepts_tmp_and_workspace_paths(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    fake_tmp = tmp_path / "sandbox_tmp"
    fake_tmp.mkdir()

    assert resolve_out_dir("analysis/out", workspace=ws, tmp_root=fake_tmp) == (ws / "analysis" / "out").resolve()
    assert resolve_out_dir(ws / "abs_out", workspace=ws, tmp_root=fake_tmp) == (ws / "abs_out").resolve()
    assert resolve_out_dir(fake_tmp / "card", workspace=ws, tmp_root=fake_tmp) == (fake_tmp / "card").resolve()


@pytest.mark.parametrize(
    "bad_raw",
    [
        "",
        "  ",
        "bad\x00path",
        "../outside",
        "../../etc",
        "/etc/passwd",
    ],
)
def test_resolve_out_dir_rejects_paths_outside_workspace_and_tmp(tmp_path: Path, bad_raw: str) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    fake_tmp = tmp_path / "sandbox_tmp"
    fake_tmp.mkdir()
    with pytest.raises(OutPathError):
        resolve_out_dir(bad_raw, workspace=ws, tmp_root=fake_tmp)


def test_resolve_out_dir_rejects_prefix_lookalike_and_symlink_escape(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "ws_sibling"
    outside.mkdir()
    fake_tmp = tmp_path / "sandbox_tmp"
    fake_tmp.mkdir()

    with pytest.raises(OutPathError):
        resolve_out_dir(str(outside / "out"), workspace=ws, tmp_root=fake_tmp)

    escape_link = ws / "link_out"
    escape_link.symlink_to(outside, target_is_directory=True)
    with pytest.raises(OutPathError):
        resolve_out_dir("link_out/sub", workspace=ws, tmp_root=fake_tmp)

    tmp_escape = fake_tmp / "escape"
    tmp_escape.symlink_to(outside, target_is_directory=True)
    with pytest.raises(OutPathError):
        resolve_out_dir(tmp_escape / "sub", workspace=ws, tmp_root=fake_tmp)


def test_sandbox_style_sys_path_import_without_topdown_agent(tmp_path: Path) -> None:
    script = tmp_path / "probe_demo.py"
    script.write_text(
        f"import sys\n"
        f"sys.path.insert(0, {str(SKILLS_ROOT)!r})\n"
        f"from _scriptkit.envelope import emit_ok\n"
        f"raise SystemExit(emit_ok({{'cwd_ok': True}}, next='done'))\n",
        encoding="utf-8",
    )
    proc = run_python_script(script, [], cwd=tmp_path, pythonpath="")
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout) == {"ok": True, "data": {"cwd_ok": True}, "next": "done"}
    assert sys.version_info >= (3, 12)
