"""Security regression tests for single-workspace root handling in toolsandbox."""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

from topdown_agent.db import bootstrap
from topdown_agent.service import sandbox, toolsandbox_mounts
from topdown_agent.service import toolsandbox as T

_NEEDS_BWRAP = pytest.mark.skipif(not T.available(), reason="bwrap sandbox unavailable")


def _make_single_ws(root: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, Path, dict[str, Path]]:
    ws = root / "ws"
    raw = ws / "raw" / "s1.dat"
    raw.parent.mkdir(parents=True)
    raw.write_text("DATA\n", encoding="utf-8")
    out = ws / ".msryzen" / "runs" / "n1"
    out.mkdir(parents=True)
    db_dir = bootstrap.data_dir_of(ws)
    state_files = {
        "secret_key": ws / "secrets" / "models" / "api.key",
        "config": ws / "config" / "models.yaml",
        "backup": ws / "backups" / "snap.db",
        "jobs_db": db_dir / "jobs.db",
    }
    for name, path in state_files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"SENSITIVE_{name}\n", encoding="utf-8")
    monkeypatch.setenv("STUDIO_WORKSPACE", str(ws))
    monkeypatch.delenv("STUDIO_THREAD_WORKSPACE_ROOT", raising=False)
    monkeypatch.delenv("STUDIO_STATE_DIR", raising=False)
    monkeypatch.delenv("STUDIO_SANDBOX_DENY_READ_EXTRA", raising=False)
    monkeypatch.delenv("SECRETS_ENV_FILE", raising=False)
    return ws, raw, out, state_files


def test_single_ws_guards_refuse_nested_state_extra_deny_default_deny_and_secrets_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Co-location bypass must stay closed for nested state, extra/default deny, and SECRETS_ENV_FILE."""
    ws, raw, out, _ = _make_single_ws(tmp_path, monkeypatch)
    assert T.resolve_mountable_input(raw, workspace_root=ws, output_root=out) == raw.resolve()

    # Nested STUDIO_STATE_DIR inside ws must be refused.
    nested_state = ws / "state"
    nested_state.mkdir()
    monkeypatch.setenv("STUDIO_STATE_DIR", str(nested_state))
    assert T.resolve_mountable_input(raw, workspace_root=ws, output_root=out) is None
    monkeypatch.delenv("STUDIO_STATE_DIR", raising=False)

    # STUDIO_SANDBOX_DENY_READ_EXTRA inside ws (both arbitrary path and default-named subdir) must be refused.
    for extra in (ws / "extra_secret", ws / "secrets"):
        extra.mkdir(exist_ok=True)
        monkeypatch.setenv("STUDIO_SANDBOX_DENY_READ_EXTRA", json.dumps([str(extra)]))
        assert T.resolve_mountable_input(raw, workspace_root=ws, output_root=out) is None
    monkeypatch.delenv("STUDIO_SANDBOX_DENY_READ_EXTRA", raising=False)

    # DEFAULT_DENY_READ entries inside ws (e.g. repo checkout used as STUDIO_WORKSPACE) must be refused.
    for entry in (ws / "repo_src", ws / "secrets" / "models"):
        with monkeypatch.context() as mp:
            mp.setattr(sandbox, "DEFAULT_DENY_READ", (*sandbox.DEFAULT_DENY_READ, str(entry)))
            assert T.resolve_mountable_input(raw, workspace_root=ws, output_root=out) is None

    # SECRETS_ENV_FILE inside ws must be refused whether regular or symlinked outside.
    outside_env = tmp_path / "ext.env"
    outside_env.write_text("API_KEY=secret\n", encoding="utf-8")
    real_env = ws / "creds" / "runtime.keys"
    real_env.parent.mkdir(parents=True)
    real_env.write_text("API_KEY=secret\n", encoding="utf-8")
    link_creds = ws / "creds" / "link.env"
    link_creds.symlink_to(outside_env)
    link_secrets = ws / "secrets" / "link.env"
    link_secrets.symlink_to(outside_env)
    for env_path in (real_env, link_creds, link_secrets):
        monkeypatch.setenv("SECRETS_ENV_FILE", str(env_path))
        assert T.resolve_mountable_input(raw, workspace_root=ws, output_root=out) is None


def test_single_ws_refuses_symlink_state_dir_workspace_root_state_entries_and_custom_protected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Symlinked state/workspace/state-entries and custom protected paths inside ws fail closed."""
    ws, raw, out, _ = _make_single_ws(tmp_path, monkeypatch)
    outside = tmp_path / "outside"
    outside.mkdir()

    # Symlinked workspace_root is refused.
    ws_link = tmp_path / "ws_link"
    ws_link.symlink_to(ws)
    assert T.resolve_mountable_input(raw, workspace_root=ws_link, output_root=out) is None

    # Symlinked STUDIO_STATE_DIR pointing to ws must not qualify as co-located default state.
    state_link = tmp_path / "state_link"
    state_link.symlink_to(ws)
    monkeypatch.setenv("STUDIO_STATE_DIR", str(state_link))
    assert T.resolve_mountable_input(raw, workspace_root=ws, output_root=out) is None
    monkeypatch.delenv("STUDIO_STATE_DIR", raising=False)

    # Custom protected path passed directly to build_exec_policy inside ws must be refused.
    custom = ws / "custom_secret"
    custom.write_text("CUSTOM\n", encoding="utf-8")
    with pytest.raises(T.ProgramLocationRefused):
        toolsandbox_mounts.build_exec_policy(
            None, protected=(str(custom),), home=None, workspace_root=ws, output_root=out,
        )

    # Any symlinked default state subdir or leaf inside ws fails closed.
    db_name = bootstrap.data_dir_of(ws).name
    for rel in ("secrets", "secrets/models", "backups", db_name, "config/models.yaml"):
        target = ws / rel
        if target.is_dir():
            shutil.rmtree(target)
        elif target.exists():
            target.unlink()
        target.symlink_to(outside)
        assert T.resolve_mountable_input(raw, workspace_root=ws, output_root=out) is None
        target.unlink()
        if rel in ("secrets", "secrets/models", "backups", db_name):
            target.mkdir(parents=True, exist_ok=True)
        else:
            target.write_text("ok\n", encoding="utf-8")


def test_single_ws_blocks_all_default_state_targets_and_enforces_subsession_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default state targets stay refused and multi-session subdirs under STUDIO_WORKSPACE stay isolated."""
    ws, raw, out, state_files = _make_single_ws(tmp_path, monkeypatch)

    # Every co-located default state path is refused as an input and appears in sandbox deny-read.
    deny_set = set(sandbox.default_deny_read())
    for p in state_files.values():
        assert str(p) in deny_set or str(p.parent) in deny_set
    for blocked in (*state_files.values(), ws / "secrets", ws / "config", ws / "backups", ws / "db-v2"):
        assert T.resolve_mountable_input(blocked, workspace_root=ws, output_root=out) is None
        if T.available():
            with pytest.raises(T.ProgramLocationRefused):
                T.build_argv(["/bin/true"], output_root=out, workspace_root=ws, inputs=(blocked,))

    # Sub-session isolation: STUDIO_WORKSPACE=sessions (without THREAD_WORKSPACE_ROOT) keeps t1 != t2.
    sessions = tmp_path / "sessions"
    t1_raw = sessions / "t1" / "in" / "a.dat"
    t2_sec = sessions / "t2" / "in" / "b.dat"
    t1_out = sessions / "t1" / ".msryzen" / "runs" / "r1"
    for f in (t1_raw, t2_sec):
        f.parent.mkdir(parents=True)
        f.write_text("X\n", encoding="utf-8")
    t1_out.mkdir(parents=True)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(sessions))
    monkeypatch.delenv("STUDIO_THREAD_WORKSPACE_ROOT", raising=False)
    monkeypatch.setenv("STUDIO_STATE_DIR", str(tmp_path / "sep_state"))

    assert T.resolve_mountable_input(t1_raw, workspace_root=sessions / "t1", output_root=t1_out) == t1_raw.resolve()
    assert T.resolve_mountable_input(t2_sec, workspace_root=sessions / "t1", output_root=t1_out) is None
    if T.available():
        with pytest.raises(T.ProgramLocationRefused):
            T.build_argv(["/bin/true"], output_root=t1_out, workspace_root=sessions / "t1", inputs=(t2_sec,))


@_NEEDS_BWRAP
def test_single_ws_bwrap_live_process_reads_input_and_cannot_open_colocated_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live bwrap sandbox in single-workspace mode reads declared input and blocks all co-located state opens."""
    root = Path(tempfile.mkdtemp(dir="/var/tmp", prefix="td-sws-bwrap-"))
    try:
        ws, raw, out, state_files = _make_single_ws(root, monkeypatch)
        unmounted = ws / "raw" / "other.dat"
        unmounted.write_text("UNMOUNTED\n", encoding="utf-8")
        probe_targets = [str(p) for p in (*state_files.values(), ws / "secrets", unmounted)]
        script = (
            "import json, pathlib, sys\n"
            "res = {'raw': pathlib.Path(sys.argv[1]).read_text('utf-8'), 'blocked': {}}\n"
            "for p in sys.argv[2:]:\n"
            "    try:\n"
            "        open(p, 'rb').read(1)\n"
            "        res['blocked'][p] = 'OPENED'\n"
            "    except OSError as exc:\n"
            "        res['blocked'][p] = type(exc).__name__\n"
            "print(json.dumps(res))\n"
        )
        argv = T.build_argv(
            ["/usr/bin/python3", "-c", script, str(raw), *probe_targets],
            output_root=out,
            workspace_root=ws,
            inputs=(raw,),
            binary="/usr/bin/python3",
        )
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=60, check=True)
        payload = json.loads(proc.stdout)
        assert payload["raw"] == "DATA\n"
        assert all(status != "OPENED" for status in payload["blocked"].values()), payload["blocked"]
        for blocked in (*state_files.values(), ws):
            with pytest.raises(T.ProgramLocationRefused):
                T.build_argv(["/bin/true"], output_root=out, workspace_root=ws, extra_ro=(str(blocked),))
    finally:
        shutil.rmtree(root, ignore_errors=True)
