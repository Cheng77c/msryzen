"""Security and hygiene red tests for MB r1 review findings."""
from __future__ import annotations

import os
import signal
from pathlib import Path
from typing import Any

import pytest

from tests.service.packs.test_input_rules import load_synth, unwrap_body
from topdown_agent.service import checks, input_rules_refs
from topdown_agent.service.models import InputError, ParamError


def _param_content_spec(tmp_path: Path, mode_kind: str) -> tuple[Any, type[Exception], str]:
    slug = mode_kind.replace("_", "-")
    tool_id = f"demo-mb-sec-{slug}"
    db_slot: dict[str, Any] = {
        "role": "database",
        "type": "fasta",
        "extensions": [],
        "as": "param:database_path",
        "checks": [
            {
                "id": "fasta.has_decoys",
                "prefix_param": "decoy_prefix",
                "message": "database '{name}' lacks decoys",
            },
        ],
    }
    extra: dict[str, Any] = {}
    exc_cls: type[Exception]
    if mode_kind == "path_params_path":
        extra["input_rules"] = {"path_params": [{"param": "database_path", "mode": "path"}]}
        exc_cls = ParamError
    else:
        db_slot["exists"] = "none"
        exc_cls = InputError
    spec = load_synth(
        tmp_path / f"pack-{slug}",
        tool_id=tool_id,
        inputs=[
            {"role": "spectra", "type": "mzml", "extensions": [".mzML"], "exists": "none"},
            db_slot,
        ],
        params=[
            {"name": "database_path", "type": "str", "default": "", "core": True},
            {"name": "decoy_prefix", "type": "str", "default": "rev_", "core": True},
        ],
        extra=extra,
    )
    return spec, exc_cls, tool_id


@pytest.mark.parametrize("mode_kind", ["path_params_path", "slot_exists_none"])
@pytest.mark.skipif(not hasattr(os, "mkfifo") or not hasattr(signal, "SIGALRM"), reason="POSIX FIFO/SIGALRM only")
def test_r1_param_slot_content_check_refuses_fifo_without_blocking(tmp_path: Path, mode_kind: str) -> None:
    """Param-backed slots with content checks must refuse FIFOs without blocking before reading."""
    spec, exc_cls, tool_id = _param_content_spec(tmp_path, mode_kind)
    ws = tmp_path / "ws"
    ws.mkdir()
    fifo = ws / "pipe.fasta"
    os.mkfifo(fifo)
    mz = ws / "s.mzML"

    def _timeout(_signum: int, _frame: object) -> None:
        raise TimeoutError("param content check blocked on FIFO")

    prev = signal.signal(signal.SIGALRM, _timeout)
    signal.alarm(2)
    try:
        with pytest.raises(exc_cls) as exc_info:
            checks.validate_inputs(spec, (mz,), {"database_path": str(fifo), "_workspace_root": str(ws)})
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, prev)

    body = unwrap_body(str(exc_info.value), tool_id)
    assert "not a regular file" in body
    assert "pipe.fasta" in body


@pytest.mark.parametrize("mode_kind", ["path_params_path", "slot_exists_none"])
def test_r1_param_slot_content_check_refuses_dir_and_outside_symlink(tmp_path: Path, mode_kind: str) -> None:
    """Param-backed slots with content checks refuse directories and symlinks escaping workspace."""
    spec, exc_cls, tool_id = _param_content_spec(tmp_path, mode_kind)
    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    good_inside = ws / "valid.fasta"
    good_inside.write_text(">sp|P1\nACDE\n>rev_sp|P1\nEDCA\n", encoding="utf-8")
    secret_outside = outside / "secret.fasta"
    secret_outside.write_text(">sp|P1\nACDE\n>rev_sp|P1\nEDCA\n", encoding="utf-8")
    dir_target = ws / "subdir.fasta"
    dir_target.mkdir()
    link_outside = ws / "escape.fasta"
    link_outside.symlink_to(secret_outside)
    dir_link = ws / "escape_dir"
    dir_link.symlink_to(outside)
    mz = ws / "s.mzML"

    # Regular file inside workspace still passes.
    checks.validate_inputs(spec, (mz,), {"database_path": str(good_inside), "_workspace_root": str(ws)})

    # Directory is refused before content reader runs.
    with pytest.raises(exc_cls) as exc_dir:
        checks.validate_inputs(spec, (mz,), {"database_path": str(dir_target), "_workspace_root": str(ws)})
    assert "not a regular file" in unwrap_body(str(exc_dir.value), tool_id)

    # Leaf symlink and parent-dir symlink pointing outside workspace fail closed (no content oracle).
    for escaped in (link_outside, dir_link / "secret.fasta", secret_outside):
        with pytest.raises(exc_cls) as exc_esc:
            checks.validate_inputs(spec, (mz,), {"database_path": str(escaped), "_workspace_root": str(ws)})
        assert "outside workspace" in unwrap_body(str(exc_esc.value), tool_id)


def test_r1_workspace_path_dangling_symlink_does_not_leak_outside_existence(tmp_path: Path) -> None:
    """Dangling and live symlinks escaping workspace return the same outside-workspace refusal (scalar & keyed)."""
    spec = load_synth(
        tmp_path / "pack-r1-oracle",
        tool_id="demo-r1-oracle",
        inputs=[{"role": "spectra", "type": "mzml", "extensions": [".mzML"], "exists": "none"}],
        params=[
            {"name": "single_path", "type": "str", "default": "", "core": True},
            {"name": "keyed_paths", "type": "str_list", "default": [], "core": True},
        ],
        extra={
            "input_rules": {
                "path_params": [
                    {"param": "single_path", "mode": "path", "base": "workspace"},
                    {"param": "keyed_paths", "keyed": True, "mode": "path", "base": "workspace"},
                ],
            },
        },
    )
    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    existing_out = outside / "exists.txt"
    existing_out.write_text("secret\n", encoding="utf-8")
    missing_out = outside / "missing.txt"

    (ws / "link_exists.txt").symlink_to(existing_out)
    (ws / "link_missing.txt").symlink_to(missing_out)
    (ws / "dir_link").symlink_to(outside)
    mz = ws / "s.mzML"

    # Scalar path_params: dangling and live outside symlinks both report "outside the workspace".
    for rel in ("link_exists.txt", "link_missing.txt", "dir_link/exists.txt", "dir_link/missing.txt"):
        with pytest.raises(ParamError) as exc_scalar:
            checks.validate_inputs(spec, (mz,), {"single_path": rel, "_workspace_root": str(ws)})
        assert "outside the workspace" in unwrap_body(str(exc_scalar.value), "demo-r1-oracle")

    # Keyed B7 path_params: same uniform refusal for live and dangling outside targets.
    for rel in ("link_exists.txt", "link_missing.txt", "dir_link/exists.txt", "dir_link/missing.txt"):
        with pytest.raises(ParamError) as exc_keyed:
            checks.validate_inputs(spec, (mz,), {"keyed_paths": [f"g1={rel}"], "_workspace_root": str(ws)})
        assert "outside the workspace" in unwrap_body(str(exc_keyed.value), "demo-r1-oracle")


def test_r1_dead_check_path_params_helper_is_removed() -> None:
    """Unused legacy check_path_params wrapper must not remain in input_rules_refs (D12/G6)."""
    assert not hasattr(input_rules_refs, "check_path_params")
