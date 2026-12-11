"""Security red tests for head.contains_any (FIFO non-blocking + symlink/workspace confinement)."""
from __future__ import annotations

import os
import signal
from pathlib import Path

import pytest

from tests.service.packs.test_input_rules import load_synth, unwrap_body
from topdown_agent.service import checks, input_rules_checks
from topdown_agent.service.models import InputError


def _head_spec(tmp_path: Path, tool_id: str) -> object:
    return load_synth(
        tmp_path / f"pack-{tool_id}",
        tool_id=tool_id,
        inputs=[
            {
                "role": "cfg",
                "type": "file",
                "extensions": [".params"],
                "exists": {"mode": "path", "message": "input does not exist: {path}"},
                "checks": [
                    {
                        "id": "head.contains_any",
                        "markers": ["database_name", "precursor_mass_"],
                        "max_bytes": 256,
                        "message": "'{name}' missing markers",
                    },
                ],
            },
        ],
    )


@pytest.mark.skipif(not hasattr(os, "mkfifo") or not hasattr(signal, "SIGALRM"), reason="POSIX FIFO/SIGALRM only")
def test_head_contains_any_refuses_fifo_without_blocking(tmp_path: Path) -> None:
    """Opening a FIFO must not hang; head.contains_any fails closed with an actionable non-regular-file message."""
    ws = tmp_path / "ws"
    ws.mkdir()
    fifo = ws / "pipe.params"
    os.mkfifo(fifo)
    spec = _head_spec(tmp_path, "demo-head-fifo")

    def _timeout(_signum: int, _frame: object) -> None:
        raise TimeoutError("head.contains_any blocked on FIFO")

    prev = signal.signal(signal.SIGALRM, _timeout)
    signal.alarm(2)
    try:
        with pytest.raises(InputError) as exc_info:
            checks.validate_inputs(spec, (fifo,), {"_workspace_root": str(ws)})
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, prev)

    body = unwrap_body(str(exc_info.value), "demo-head-fifo")
    assert "not a regular file" in body
    assert "pipe.params" in body


def test_head_contains_any_refuses_symlink_outside_workspace_as_oracle(tmp_path: Path) -> None:
    """A workspace symlink pointing outside workspace is refused even when the target carries the marker."""
    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "secret.params"
    secret.write_text("database_name = leaked.fasta\n", encoding="utf-8")

    link = ws / "escape.params"
    link.symlink_to(secret)
    dir_link = ws / "escape_dir"
    dir_link.symlink_to(outside)

    spec = _head_spec(tmp_path, "demo-head-symlink")

    # Leaf symlink inside workspace pointing outside workspace must fail closed (not act as an oracle).
    with pytest.raises(InputError) as exc_leaf:
        checks.validate_inputs(spec, (link,), {"_workspace_root": str(ws)})
    assert "outside workspace" in unwrap_body(str(exc_leaf.value), "demo-head-symlink")

    # Parent-directory symlink inside workspace pointing outside workspace must fail closed.
    with pytest.raises(InputError) as exc_dir:
        checks.validate_inputs(spec, (dir_link / "secret.params",), {"_workspace_root": str(ws)})
    assert "outside workspace" in unwrap_body(str(exc_dir.value), "demo-head-symlink")

    # Direct file outside workspace when _workspace_root is set must fail closed.
    with pytest.raises(InputError) as exc_outside:
        checks.validate_inputs(spec, (secret,), {"_workspace_root": str(ws)})
    assert "outside workspace" in unwrap_body(str(exc_outside.value), "demo-head-symlink")

    # Helper returns False on symlink escape as well.
    assert input_rules_checks.head_contains_any_bytes(link, ("database_name",), workspace_root=ws) is False


def test_head_contains_any_without_workspace_blocks_parent_symlink_dotdot_leaf_and_fifo(tmp_path: Path) -> None:
    """When _workspace_root is None, parent symlinks, '..', leaf symlinks, and FIFOs all fail closed."""
    ws = tmp_path / "ws"
    sub = ws / "sub"
    sub.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "secret.params"
    secret.write_text("database_name = leaked.fasta\n", encoding="utf-8")
    good = ws / "valid.params"
    good.write_text("database_name = ok.fasta\n", encoding="utf-8")

    dir_link = ws / "escape_dir"
    dir_link.symlink_to(outside)
    leaf_link = ws / "leaf.params"
    leaf_link.symlink_to(secret)
    dotdot_path = sub / ".." / "valid.params"

    spec = _head_spec(tmp_path, "demo-head-nows")

    # Legitimate regular file passes without _workspace_root.
    checks.validate_inputs(spec, (good,), {})

    # Parent directory symlink pointing outside must fail closed (no oracle).
    with pytest.raises(InputError) as exc_dir:
        checks.validate_inputs(spec, (dir_link / "secret.params",), {})
    assert "symlink" in unwrap_body(str(exc_dir.value), "demo-head-nows")

    # Path containing '..' must fail closed.
    with pytest.raises(InputError) as exc_dotdot:
        checks.validate_inputs(spec, (dotdot_path,), {})
    assert ".." in unwrap_body(str(exc_dotdot.value), "demo-head-nows")

    # Leaf symlink must fail closed.
    with pytest.raises(InputError) as exc_leaf:
        checks.validate_inputs(spec, (leaf_link,), {})
    assert "symlink" in unwrap_body(str(exc_leaf.value), "demo-head-nows")

    # FIFO without _workspace_root must fail closed without blocking.
    if hasattr(os, "mkfifo") and hasattr(signal, "SIGALRM"):
        fifo = ws / "pipe_nows.params"
        os.mkfifo(fifo)

        def _timeout(_signum: int, _frame: object) -> None:
            raise TimeoutError("head.contains_any blocked on FIFO")

        prev = signal.signal(signal.SIGALRM, _timeout)
        signal.alarm(2)
        try:
            with pytest.raises(InputError) as exc_fifo:
                checks.validate_inputs(spec, (fifo,), {})
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, prev)
        assert "not a regular file" in unwrap_body(str(exc_fifo.value), "demo-head-nows")


def test_head_contains_any_accepts_regular_file_in_symlinked_workspace(tmp_path: Path) -> None:
    """A regular file strictly inside a (possibly symlinked) workspace passes head.contains_any."""
    real_ws = tmp_path / "real_ws"
    real_ws.mkdir()
    alias_ws = tmp_path / "alias_ws"
    alias_ws.symlink_to(real_ws)

    good = real_ws / "search.params"
    good.write_text("database_name = target_decoy.fasta\n", encoding="utf-8")
    spec = _head_spec(tmp_path, "demo-head-ok")

    checks.validate_inputs(spec, (alias_ws / "search.params",), {"_workspace_root": str(alias_ws)})
