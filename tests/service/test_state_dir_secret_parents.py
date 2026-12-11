"""Tests for L2b-F13: protect product secret ancestor dirs when state_dir is writable."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from tests.helpers.state import make_thread_store, seed_thread
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.permissions import decide
from topdown_agent.agent.tools import bash_ops
from topdown_agent.agent.tools.file_ops import build_file_tools
from topdown_agent.db.bootstrap import SCHEMA_VERSION
from topdown_agent.service import sandbox, toolsandbox, toolsandbox_host
from topdown_agent.workspace import WorkspaceResolver
from topdown_agent.workspace import paths as ws_paths

_DB_DIR = f"db-v{SCHEMA_VERSION}"
_REQUIRES_BWRAP = pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap not installed")


def _configure_colocated(ws: Path, monkeypatch: pytest.MonkeyPatch, home: Path) -> None:
    home.mkdir(parents=True, exist_ok=True)
    ws.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("STUDIO_WORKSPACE", str(ws))
    monkeypatch.delenv("STUDIO_STATE_DIR", raising=False)
    monkeypatch.delenv("STUDIO_THREAD_WORKSPACE_ROOT", raising=False)
    monkeypatch.delenv("STUDIO_SANDBOX_PROFILE", raising=False)


def _decide(tool: str, args: dict, ws: Path) -> str:
    state = {
        "approval_mode": "auto",
        "elevated_paths": [str(ws)],
        "approved_categories": [f"path:{ws}", "fs_elevation:/"],
    }
    return decide(tool, args, state, workspace_root=str(ws)).behavior


@_REQUIRES_BWRAP
@pytest.mark.asyncio
async def test_bwrap_bash_blocks_secret_parent_rename_delete_symlink_with_existing_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, home = tmp_path / "ws", tmp_path / "home"
    _configure_colocated(ws, monkeypatch, home)
    for rel, content in (
        ("secrets/models/api.key", "REAL_KEY"),
        ("config/models.yaml", "REAL_CFG"),
        (f"{_DB_DIR}/jobs.db", "REAL_DB"),
    ):
        p = ws / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")

    cmd = (
        "(echo fake > config/app.yaml 2>/dev/null && echo CFG_APP_OK) || echo CFG_APP_DENIED; "
        "(touch secrets/forged 2>/dev/null && echo SEC_TOUCH_OK) || echo SEC_TOUCH_DENIED; "
        "(mv secrets secrets.bak 2>/dev/null && echo MV_SEC_OK) || echo MV_SEC_DENIED; "
        "(rm -rf secrets 2>/dev/null && echo RM_SEC_OK) || echo RM_SEC_DENIED; "
        "(mv config config.bak 2>/dev/null && echo MV_CFG_OK) || echo MV_CFG_DENIED; "
        f"(mv {_DB_DIR} {_DB_DIR}.bak 2>/dev/null && echo MV_DB_OK) || echo MV_DB_DENIED; "
        f"(ln -sfn /tmp/evil {_DB_DIR} 2>/dev/null && echo LN_DB_OK) || echo LN_DB_DENIED"
    )
    out = await bash_ops.run_sandboxed(cmd, workspace=str(ws), thread_id="t-existing")
    for blocked in (
        "CFG_APP_DENIED", "SEC_TOUCH_DENIED", "MV_SEC_DENIED",
        "RM_SEC_DENIED", "MV_CFG_DENIED", "MV_DB_DENIED", "LN_DB_DENIED",
    ):
        assert blocked in out, out
    assert (ws / "secrets/models/api.key").read_text(encoding="utf-8") == "REAL_KEY"
    assert (ws / "config/models.yaml").read_text(encoding="utf-8") == "REAL_CFG"
    assert (ws / f"{_DB_DIR}/jobs.db").read_text(encoding="utf-8") == "REAL_DB"
    assert not (ws / "secrets.bak").exists() and not (ws / "config/app.yaml").exists()


@_REQUIRES_BWRAP
@pytest.mark.asyncio
async def test_bwrap_bash_blocks_precreate_and_symlink_when_secret_parents_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, home = tmp_path / "ws", tmp_path / "home"
    _configure_colocated(ws, monkeypatch, home)

    cmd = (
        "(mkdir -p secrets/models 2>/dev/null && echo fake > secrets/models/k "
        "&& echo PRE_SEC_OK) || echo PRE_SEC_DENIED; "
        "(mkdir -p config 2>/dev/null && echo fake > config/models.yaml "
        "&& echo PRE_CFG_OK) || echo PRE_CFG_DENIED; "
        f"(mkdir -p {_DB_DIR} 2>/dev/null && echo fake > {_DB_DIR}/jobs.db "
        "&& echo PRE_DB_OK) || echo PRE_DB_DENIED; "
        "(ln -sT /tmp/evil secrets 2>/dev/null && echo LN_ABS_OK) || echo LN_ABS_DENIED"
    )
    out = await bash_ops.run_sandboxed(cmd, workspace=str(ws), thread_id="t-absent")
    for blocked in ("PRE_SEC_DENIED", "PRE_CFG_DENIED", "PRE_DB_DENIED", "LN_ABS_DENIED"):
        assert blocked in out, out
    assert not (ws / "secrets").exists()
    assert not (ws / "config").exists()
    assert not (ws / _DB_DIR).exists()


def test_bash_sandbox_refuses_symlinked_secret_parent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, home = tmp_path / "ws", tmp_path / "home"
    _configure_colocated(ws, monkeypatch, home)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (ws / "secrets").symlink_to(elsewhere)

    with pytest.raises(sandbox.SandboxConfigError):
        sandbox.lease_mount_points(allow_write=[str(ws)], deny_write=list(sandbox.DEFAULT_DENY_WRITE))
    with pytest.raises(sandbox.SandboxConfigError):
        sandbox.build_bwrap_argv(
            bwrap="/usr/bin/bwrap", command="true",
            allow_write=[str(ws)], deny_read=[], deny_write=list(sandbox.DEFAULT_DENY_WRITE), cwd=str(ws),
        )


@_REQUIRES_BWRAP
def test_toolsandbox_blocks_secret_parent_outputs_inputs_and_symlinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, home = tmp_path / "ws", tmp_path / "home"
    _configure_colocated(ws, monkeypatch, home)
    (ws / "config").mkdir(parents=True)
    (ws / "config/app.yaml").write_text("features:\n  plan_tool: true\n", encoding="utf-8")
    (ws / "secrets/other").mkdir(parents=True)
    run_out = ws / ".msryzen/runs/r1"
    run_out.mkdir(parents=True)

    for bad_out in (ws / "secrets/forge", ws / "config/forge", ws / f"{_DB_DIR}/forge"):
        bad_out.mkdir(parents=True, exist_ok=True)
        with pytest.raises(toolsandbox.ProgramLocationRefused):
            toolsandbox.build_argv(["/bin/true"], output_root=bad_out)
        with pytest.raises(toolsandbox.ProgramLocationRefused):
            toolsandbox_host.validate_host_output_dir(bad_out, workspace_root=ws)

    with pytest.raises(toolsandbox.ProgramLocationRefused):
        toolsandbox.build_argv(["/bin/true"], output_root=run_out, inputs=(ws / "config/app.yaml",))
    with pytest.raises(toolsandbox.ProgramLocationRefused):
        toolsandbox.build_argv(["/bin/true"], output_root=run_out, extra_ro=(str(ws / "secrets/other"),))
    with pytest.raises(toolsandbox.ProgramLocationRefused):
        toolsandbox_host.validate_host_read_path(ws / "config/app.yaml", toolsandbox_host.build_host_policy(ws))


@_REQUIRES_BWRAP
def test_toolsandbox_blocks_readonly_extra_in_nested_state_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    sessions = tmp_path / "sessions"
    mine = sessions / "mine"
    app_cfg = mine / "state/config/app.yaml"
    app_cfg.parent.mkdir(parents=True)
    app_cfg.write_text("features:\n  plan_tool: true\n", encoding="utf-8")
    mine_out = mine / ".msryzen/runs/r1"
    mine_out.mkdir(parents=True)
    monkeypatch.setenv("STUDIO_THREAD_WORKSPACE_ROOT", str(sessions))
    monkeypatch.setenv("STUDIO_STATE_DIR", str(mine / "state"))
    monkeypatch.delenv("STUDIO_SANDBOX_READONLY_EXTRA", raising=False)
    assert toolsandbox.build_argv(["/bin/true"], output_root=mine_out)

    monkeypatch.setenv("STUDIO_SANDBOX_READONLY_EXTRA", json.dumps([str(app_cfg)]))
    with pytest.raises(toolsandbox.ProgramLocationRefused, match="read-only extra mount"):
        toolsandbox.build_argv(["/bin/true"], output_root=mine_out)


@_REQUIRES_BWRAP
def test_toolsandbox_refuses_all_symlinked_secret_parents_as_output_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, home, studio_ws = tmp_path / "ws", tmp_path / "home", tmp_path / "studio_ws"
    _configure_colocated(ws, monkeypatch, home)
    studio_ws.mkdir()
    monkeypatch.setenv("STUDIO_WORKSPACE", str(studio_ws))
    monkeypatch.setenv("STUDIO_STATE_DIR", str(ws))
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    for name in ("secrets", "config", _DB_DIR):
        (ws / name).symlink_to(elsewhere)

    with pytest.raises(toolsandbox.ProgramLocationRefused):
        toolsandbox.build_argv(["/bin/true"], output_root=ws)


@_REQUIRES_BWRAP
def test_toolsandbox_e2e_bwrap_normal_run_preserves_secret_parents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, home = tmp_path / "ws", tmp_path / "home"
    _configure_colocated(ws, monkeypatch, home)
    for rel, content in (
        ("secrets/models/api.key", "REAL_KEY"),
        ("config/models.yaml", "REAL_CFG"),
        (f"{_DB_DIR}/jobs.db", "REAL_DB"),
    ):
        p = ws / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    out = ws / ".msryzen/runs/r1"
    out.mkdir(parents=True)
    argv = toolsandbox.build_argv(
        ["/bin/sh", "-c",
         f"echo OK > {out}/res.txt; "
         f"(mv {ws}/secrets {ws}/secrets.bak 2>/dev/null || echo NO_MV); "
         f"(rmdir {ws}/config 2>/dev/null || echo NO_RM)"],
        output_root=out,
    )
    res = subprocess.run(argv, capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stderr
    assert "NO_MV" in res.stdout and "NO_RM" in res.stdout
    assert (out / "res.txt").read_text(encoding="utf-8").strip() == "OK"
    assert (ws / "secrets/models/api.key").read_text(encoding="utf-8") == "REAL_KEY"
    assert (ws / "config/models.yaml").read_text(encoding="utf-8") == "REAL_CFG"
    assert (ws / f"{_DB_DIR}/jobs.db").read_text(encoding="utf-8") == "REAL_DB"


@pytest.mark.parametrize("precreate", [False, True], ids=["absent", "existing"])
def test_agent_file_tools_refuse_secret_parent_writes_moves_deletes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, precreate: bool,
) -> None:
    ws, home = tmp_path / "ws", tmp_path / "home"
    _configure_colocated(ws, monkeypatch, home)
    (ws / "analysis").mkdir()
    (ws / "analysis/ok.txt").write_text("ok", encoding="utf-8")
    if precreate:
        for rel in ("secrets/models", "config", _DB_DIR):
            (ws / rel).mkdir(parents=True, exist_ok=True)
        (ws / "config/app.yaml").write_text("features: {}\n", encoding="utf-8")

    for tool, args in (
        ("write_file", {"file_path": "secrets", "text": "x"}),
        ("write_file", {"file_path": "secrets/forged", "text": "x"}),
        ("write_file", {"file_path": "config/app.yaml", "text": "x"}),
        ("write_file", {"file_path": f"{_DB_DIR}/fake", "text": "x"}),
        ("edit_file", {"file_path": "config/app.yaml", "old_string": "a", "new_string": "b"}),
        ("move_file", {"source_path": "secrets", "destination_path": "secrets.bak"}),
        ("move_file", {"source_path": "config", "destination_path": "config.bak"}),
        ("move_file", {"source_path": _DB_DIR, "destination_path": f"{_DB_DIR}.bak"}),
        ("move_file", {"source_path": "analysis/ok.txt", "destination_path": "secrets"}),
        ("file_delete", {"file_path": "secrets"}),
        ("file_delete", {"file_path": "config"}),
        ("file_delete", {"file_path": _DB_DIR}),
        ("copy_file", {"source_path": "analysis/ok.txt", "destination_path": "secrets/forged"}),
        ("read_file", {"file_path": "config/app.yaml"}),
        ("read_file", {"file_path": "secrets/forged"}),
    ):
        assert _decide(tool, args, ws) == "deny", (precreate, tool, args)


def test_agent_file_tools_refuse_symlinked_secret_parent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, home = tmp_path / "ws", tmp_path / "home"
    _configure_colocated(ws, monkeypatch, home)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (ws / "secrets").symlink_to(elsewhere)

    assert _decide("move_file", {"source_path": "secrets", "destination_path": "secrets.bak"}, ws) == "deny"
    assert _decide("file_delete", {"file_path": "secrets"}, ws) == "deny"
    assert _decide("write_file", {"file_path": "secrets/fake", "text": "x"}, ws) == "deny"
    assert _decide("write_file", {"file_path": str(elsewhere / "ok.txt"), "text": "x"}, ws) in {"allow", "ask"}


@_REQUIRES_BWRAP
@pytest.mark.asyncio
async def test_customer_dirs_and_explicit_state_dir_unaffected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, home = tmp_path / "ws", tmp_path / "home"
    _configure_colocated(ws, monkeypatch, home)
    (ws / "samples").mkdir()
    (ws / "samples/a.tsv").write_text("col\n1\n", encoding="utf-8")

    for tool, args in (
        ("write_file", {"file_path": "analysis/out.tsv", "text": "x"}),
        ("write_file", {"file_path": "secrets_data/note.txt", "text": "x"}),
        ("read_file", {"file_path": "samples/a.tsv"}),
        ("list_directory", {"dir_path": "."}),
        ("file_search", {"dir_path": ".", "pattern": "*.tsv"}),
    ):
        assert _decide(tool, args, ws) == "allow", (tool, args)

    out = await bash_ops.run_sandboxed(
        "mkdir -p analysis secrets_data && echo customer > analysis/out.tsv && echo ok > secrets_data/s.tsv",
        workspace=str(ws), thread_id="t-normal",
    )
    assert "[Command succeeded with exit code 0]" in out, out
    assert (ws / "analysis/out.tsv").read_text(encoding="utf-8").strip() == "customer"
    assert (ws / "secrets_data/s.tsv").read_text(encoding="utf-8").strip() == "ok"

    ext_state = tmp_path / "ext_state"
    monkeypatch.setenv("STUDIO_STATE_DIR", str(ext_state))
    mounts = sandbox._deny_write_mounts(list(sandbox.DEFAULT_DENY_WRITE), [str(ws.resolve())])
    assert str(ws.resolve() / "secrets") not in mounts
    assert str(ws.resolve() / "config") not in mounts
    assert str(ws.resolve() / _DB_DIR) not in mounts
    assert _decide("write_file", {"file_path": "secrets/customer.txt", "text": "ok"}, ws) == "allow"
    out_ext = await bash_ops.run_sandboxed(
        "mkdir -p secrets && echo ok > secrets/customer.txt",
        workspace=str(ws), thread_id="t-ext",
    )
    assert "[Command succeeded with exit code 0]" in out_ext, out_ext
    assert (ws / "secrets/customer.txt").read_text(encoding="utf-8").strip() == "ok"


@pytest.mark.asyncio
async def test_colocated_transfer_to_directory_inheriting_secret_name_denied_and_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from itertools import product
    from unittest.mock import Mock

    ws, home = tmp_path / "ws", tmp_path / "home"
    _configure_colocated(ws, monkeypatch, home)
    (ws / "analysis").mkdir()
    (ws / "analysis/normal.txt").write_text("ok", encoding="utf-8")
    for name in ("secrets", "config", _DB_DIR):
        (ws / "analysis" / name).write_text("FORGED", encoding="utf-8")

    store = await make_thread_store(tmp_path / "meta")
    await seed_thread(store, "t", ws)
    try:
        adapter = AgentAdapter(Mock(), Mock(), ws, resolver=WorkspaceResolver(store))
        tools = {t.name: t for t in build_file_tools(adapter)}
        ctx = await ws_paths.path_context("t", store.database)
        cfg = {"configurable": {"thread_id": "t"}}
        for op, name in product(("move_file", "copy_file"), ("secrets", "config", _DB_DIR)):
            for dest in (".", "./", str(ws)):
                assert _decide(op, {"source_path": f"analysis/{name}", "destination_path": dest}, ws) == "deny", (
                    op, name, dest,
                )
            res = json.loads(await tools[op].ainvoke(
                {"source_path": f"analysis/{name}", "destination_path": "."}, cfg,
            ))
            assert res["ok"] is False and res["error_code"] == "PATH_OUT_OF_SCOPE", (op, name, res)
            assert not (ws / name).exists()
            assert (ws / "analysis" / name).read_text(encoding="utf-8") == "FORGED"
            with pytest.raises(ws_paths.PathResolutionError) as exc_info:
                ws_paths.classify(str(ws / name), ctx, purpose="create", inherited_name=True)
            assert exc_info.value.code == "PATH_OUT_OF_SCOPE"
        ok_res = await tools["copy_file"].ainvoke(
            {"source_path": "analysis/normal.txt", "destination_path": "."}, cfg,
        )
        assert "Copied" in ok_res
        assert (ws / "normal.txt").read_text(encoding="utf-8") == "ok"
    finally:
        await store.close()


@_REQUIRES_BWRAP
@pytest.mark.asyncio
@pytest.mark.parametrize("rel_state", ["state", "sub/state"])
@pytest.mark.parametrize("precreate", [False, True], ids=["absent", "existing"])
async def test_bwrap_bash_protects_nested_state_dir_and_ancestors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rel_state: str, precreate: bool,
) -> None:
    ws, home = tmp_path / "ws", tmp_path / "home"
    _configure_colocated(ws, monkeypatch, home)
    state_root = ws / rel_state
    monkeypatch.setenv("STUDIO_STATE_DIR", str(state_root))
    if precreate:
        for rel, content in (
            ("secrets/models/api.key", "REAL_KEY"),
            ("config/models.yaml", "REAL_CFG"),
            (f"{_DB_DIR}/jobs.db", "REAL_DB"),
        ):
            p = state_root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")

    top = rel_state.split("/")[0]
    cmd = (
        f"(mv {top} {top}.bak 2>/dev/null && echo MV_TOP_OK) || echo MV_TOP_DENIED; "
        f"(rm -r {top} 2>/dev/null && echo RM_TOP_OK) || echo RM_TOP_DENIED; "
        f"(mv {rel_state} {rel_state}.bak 2>/dev/null && echo MV_STATE_OK) || echo MV_STATE_DENIED; "
        f"(rm -r {rel_state} 2>/dev/null && echo RM_STATE_OK) || echo RM_STATE_DENIED; "
        f"(mkdir -p {rel_state}/secrets/models 2>/dev/null && echo fake > {rel_state}/secrets/models/k "
        "&& echo MK_SEC_OK) || echo MK_SEC_DENIED; "
        f"(ln -s /tmp/evil {top} 2>/dev/null && echo LN_TOP_OK) || echo LN_TOP_DENIED; "
        "mkdir -p analysis && echo customer > analysis/ok.txt"
    )
    out = await bash_ops.run_sandboxed(cmd, workspace=str(ws), thread_id=f"t-{top}-{precreate}")
    for token in (
        "MV_TOP_DENIED", "RM_TOP_DENIED", "MV_STATE_DENIED",
        "RM_STATE_DENIED", "MK_SEC_DENIED", "LN_TOP_DENIED",
    ):
        assert token in out, out
    assert (ws / "analysis/ok.txt").read_text(encoding="utf-8").strip() == "customer"
    if precreate:
        assert (state_root / "secrets/models/api.key").read_text(encoding="utf-8") == "REAL_KEY"
        assert (state_root / "config/models.yaml").read_text(encoding="utf-8") == "REAL_CFG"
        assert (state_root / f"{_DB_DIR}/jobs.db").read_text(encoding="utf-8") == "REAL_DB"
    else:
        assert not (ws / top).exists()


@_REQUIRES_BWRAP
def test_toolsandbox_protects_nested_state_dir_and_ancestors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, home = tmp_path / "ws", tmp_path / "home"
    _configure_colocated(ws, monkeypatch, home)
    state_root = ws / "sub/state"
    monkeypatch.setenv("STUDIO_STATE_DIR", str(state_root))
    (state_root / "config").mkdir(parents=True)
    app_cfg = state_root / "config/app.yaml"
    app_cfg.write_text("features:\n  plan_tool: true\n", encoding="utf-8")
    (ws / "sub/other").mkdir(parents=True)
    run_out = ws / ".msryzen/runs/r1"
    run_out.mkdir(parents=True)

    for bad_out in (ws / "sub", state_root, ws / "sub/other", state_root / "secrets/forge"):
        bad_out.mkdir(parents=True, exist_ok=True)
        with pytest.raises(toolsandbox.ProgramLocationRefused):
            toolsandbox.build_argv(["/bin/true"], output_root=bad_out)
        with pytest.raises(toolsandbox.ProgramLocationRefused):
            toolsandbox_host.validate_host_output_dir(bad_out, workspace_root=ws)

    with pytest.raises(toolsandbox.ProgramLocationRefused):
        toolsandbox.build_argv(["/bin/true"], output_root=run_out, inputs=(app_cfg,))
    with pytest.raises(toolsandbox.ProgramLocationRefused):
        toolsandbox.build_argv(["/bin/true"], output_root=run_out, extra_ro=(str(ws / "sub/other"),))
    with pytest.raises(toolsandbox.ProgramLocationRefused):
        toolsandbox_host.validate_host_read_path(app_cfg, toolsandbox_host.build_host_policy(ws))
    assert toolsandbox.build_argv(["/bin/true"], output_root=run_out)


@pytest.mark.asyncio
@pytest.mark.parametrize("rel_state", ["state", "sub/state"])
@pytest.mark.parametrize("precreate", [False, True], ids=["absent", "existing"])
async def test_agent_file_tools_refuse_nested_state_dir_and_ancestors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rel_state: str, precreate: bool,
) -> None:
    from unittest.mock import Mock

    ws, home = tmp_path / "ws", tmp_path / "home"
    _configure_colocated(ws, monkeypatch, home)
    state_root = ws / rel_state
    monkeypatch.setenv("STUDIO_STATE_DIR", str(state_root))
    top = rel_state.split("/")[0]
    (ws / "analysis").mkdir()
    (ws / "analysis" / top).write_text("FORGED", encoding="utf-8")
    if rel_state != top:
        (ws / "analysis/state").write_text("FORGED", encoding="utf-8")
    if precreate:
        (state_root / "config").mkdir(parents=True, exist_ok=True)
        (state_root / "config/app.yaml").write_text("features: {}\n", encoding="utf-8")

    for tool, args in (
        ("write_file", {"file_path": top, "text": "x"}),
        ("write_file", {"file_path": f"{top}/forged", "text": "x"}),
        ("write_file", {"file_path": f"{rel_state}/forged", "text": "x"}),
        ("write_file", {"file_path": f"{rel_state}/config/app.yaml", "text": "x"}),
        ("move_file", {"source_path": top, "destination_path": f"{top}.bak"}),
        ("move_file", {"source_path": rel_state, "destination_path": f"{rel_state}.bak"}),
        ("move_file", {"source_path": f"analysis/{top}", "destination_path": "."}),
        ("copy_file", {"source_path": f"analysis/{top}", "destination_path": "./"}),
        ("file_delete", {"file_path": top}),
        ("file_delete", {"file_path": rel_state}),
        ("read_file", {"file_path": f"{rel_state}/config/app.yaml"}),
    ):
        assert _decide(tool, args, ws) == "deny", (rel_state, precreate, tool, args)

    store = await make_thread_store(tmp_path / "meta")
    await seed_thread(store, "t", ws)
    try:
        adapter = AgentAdapter(Mock(), Mock(), ws, resolver=WorkspaceResolver(store))
        tools = {t.name: t for t in build_file_tools(adapter)}
        ctx = await ws_paths.path_context("t", store.database)
        for target_rel in (top, rel_state, f"{rel_state}/secrets"):
            with pytest.raises(ws_paths.PathResolutionError) as exc_info:
                ws_paths.classify(target_rel, ctx, purpose="create")
            assert exc_info.value.code == "PATH_OUT_OF_SCOPE"
        copy_res = json.loads(await tools["copy_file"].ainvoke(
            {"source_path": f"analysis/{top}", "destination_path": "."},
            {"configurable": {"thread_id": "t"}},
        ))
        assert copy_res["ok"] is False and copy_res["error_code"] == "PATH_OUT_OF_SCOPE"
        move_res = json.loads(await tools["move_file"].ainvoke(
            {"source_path": f"analysis/{top}", "destination_path": "."},
            {"configurable": {"thread_id": "t"}},
        ))
        assert move_res["ok"] is False and move_res["error_code"] in {"PATH_OUT_OF_SCOPE", "FS_ERROR"}
    finally:
        await store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("rel_state", "link_rel"),
    [
        ("state", "state"),
        ("sub/state", "sub"),
        ("sub/state", "sub/state"),
        ("sub/state", "sub/state/secrets"),
    ],
)
async def test_symlinked_nested_state_dir_or_ancestor_refused_and_warns_across_doors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
    rel_state: str, link_rel: str,
) -> None:
    ws, home = tmp_path / "ws", tmp_path / "home"
    _configure_colocated(ws, monkeypatch, home)
    state_root = ws / rel_state
    monkeypatch.setenv("STUDIO_STATE_DIR", str(state_root))
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    link_path = ws / link_rel
    link_path.parent.mkdir(parents=True, exist_ok=True)
    link_path.symlink_to(elsewhere)
    run_out = ws / ".msryzen/runs/r1"
    run_out.mkdir(parents=True)

    caplog.clear()
    with caplog.at_level("WARNING"), pytest.raises(sandbox.SandboxConfigError):
        sandbox.lease_mount_points(allow_write=[str(ws)], deny_write=list(sandbox.DEFAULT_DENY_WRITE))
    assert any(rec.levelname == "WARNING" for rec in caplog.records), caplog.records

    caplog.clear()
    with caplog.at_level("WARNING"), pytest.raises(sandbox.SandboxConfigError):
        sandbox.build_bwrap_argv(
            bwrap="/usr/bin/bwrap", command="true",
            allow_write=[str(ws)], deny_read=sandbox.default_deny_read(),
            deny_write=list(sandbox.DEFAULT_DENY_WRITE), cwd=str(ws),
        )
    assert any(rec.levelname == "WARNING" for rec in caplog.records), caplog.records

    if toolsandbox.available():
        caplog.clear()
        with caplog.at_level("WARNING"), pytest.raises(toolsandbox.ProgramLocationRefused):
            toolsandbox.build_argv(["/bin/true"], output_root=run_out)
        assert any(rec.levelname == "WARNING" for rec in caplog.records), caplog.records

    caplog.clear()
    with caplog.at_level("WARNING"), pytest.raises(toolsandbox.ProgramLocationRefused):
        toolsandbox_host.validate_host_output_dir(run_out, workspace_root=ws)
    assert any(rec.levelname == "WARNING" for rec in caplog.records), caplog.records

    caplog.clear()
    with caplog.at_level("WARNING"):
        assert _decide("write_file", {"file_path": f"{link_rel}/evil.txt", "text": "x"}, ws) == "deny"
    assert any(rec.levelname == "WARNING" for rec in caplog.records), caplog.records

    store = await make_thread_store(tmp_path / "meta")
    await seed_thread(store, "t", ws)
    try:
        ctx = await ws_paths.path_context("t", store.database, elevated_paths=(str(elsewhere),))
        caplog.clear()
        with caplog.at_level("WARNING"), pytest.raises(ws_paths.PathResolutionError) as exc_info:
            ws_paths.classify(f"{link_rel}/evil.txt", ctx, purpose="create")
        assert exc_info.value.code == "PATH_OUT_OF_SCOPE"
        assert any(rec.levelname == "WARNING" for rec in caplog.records), caplog.records
    finally:
        await store.close()


@_REQUIRES_BWRAP
def test_symlinked_workspace_root_with_nested_state_dir_allows_normal_run_refuses_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_parent, home = tmp_path / "real_parent", tmp_path / "home"
    real_ws = real_parent / "ws"
    _configure_colocated(real_ws, monkeypatch, home)
    (tmp_path / "w").symlink_to(real_parent)
    ws_link = tmp_path / "w" / "ws"
    monkeypatch.setenv("STUDIO_WORKSPACE", str(ws_link))
    monkeypatch.setenv("STUDIO_STATE_DIR", str(ws_link / "state"))
    run_out_real = real_ws / ".msryzen/runs/r1"
    run_out_link = ws_link / ".msryzen/runs/r1"
    run_out_real.mkdir(parents=True)

    claimed = sandbox.lease_mount_points(allow_write=[str(ws_link)], deny_write=list(sandbox.DEFAULT_DENY_WRITE))
    try:
        argv = sandbox.build_bwrap_argv(
            bwrap="/usr/bin/bwrap", command="true",
            allow_write=[str(ws_link)], deny_read=sandbox.default_deny_read(),
            deny_write=list(sandbox.DEFAULT_DENY_WRITE), cwd=str(ws_link),
        )
        assert argv
    finally:
        sandbox.release_mount_points(claimed)

    assert _decide("write_file", {"file_path": "state/x.txt", "text": "x"}, ws_link) == "deny"
    assert _decide("write_file", {"file_path": "analysis/ok.txt", "text": "x"}, ws_link) == "allow"
    assert toolsandbox.build_argv(["/bin/true"], output_root=run_out_real, workspace_root=None)
    assert toolsandbox_host.validate_host_output_dir(run_out_link, workspace_root=ws_link) == str(run_out_real)
    with pytest.raises(toolsandbox.ProgramLocationRefused):
        toolsandbox_host.validate_host_output_dir(ws_link / "state/forge", workspace_root=ws_link)


@_REQUIRES_BWRAP
@pytest.mark.asyncio
async def test_bwrap_bash_allow_write_deployment_root_and_nested_deny_read_extra(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    empty, ext_state = tmp_path / "empty", tmp_path / "ext_state"
    empty.mkdir()
    ext_state.mkdir()
    monkeypatch.setenv("STUDIO_STATE_DIR", str(ext_state))
    skill = (
        Path(sandbox.DEPLOYMENT_ROOT)
        / "topdown_agent/skills/topdown-intact-mass-isoforms/scripts/proteoform_match.py"
    )
    pyhook = Path(sandbox.PYTHON_HOOK_DIR) / "sitecustomize.py"
    src = Path(sandbox.DEPLOYMENT_ROOT) / "topdown_agent/service/sandbox.py"
    argv = sandbox.build_bwrap_argv(
        bwrap=shutil.which("bwrap") or "/usr/bin/bwrap",
        command=f"test -r {skill} && test -r {pyhook} && (cat {src} 2>/dev/null || echo SRC_HIDDEN) && echo RB_OK",
        allow_write=[sandbox.DEPLOYMENT_ROOT], deny_read=sandbox.default_deny_read(),
        deny_write=["ruff.toml"], cwd=sandbox.DEPLOYMENT_ROOT, empty_dir=str(empty),
        fresh_proc=sandbox.fresh_proc_mountable(shutil.which("bwrap") or "/usr/bin/bwrap"),
    )
    res = subprocess.run(argv, capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stderr
    assert "RB_OK" in res.stdout and "SRC_HIDDEN" in res.stdout

    ws, home = tmp_path / "ws", tmp_path / "home"
    _configure_colocated(ws, monkeypatch, home)
    (ws / "secrets/models").mkdir(parents=True)
    (ws / "secrets/models/api.key").write_text("REAL_KEY", encoding="utf-8")
    (ws / "extra_parent/child_dir").mkdir(parents=True)
    (ws / "extra_parent/child_dir/secret.txt").write_text("CHILD_SECRET", encoding="utf-8")
    (ws / "extra_parent/child_file").write_text("FILE_SECRET", encoding="utf-8")
    monkeypatch.setenv("STUDIO_SANDBOX_DENY_READ_EXTRA", json.dumps([
        str(ws / "extra_parent"), str(ws / "extra_parent/child_dir"), str(ws / "extra_parent/child_file"),
    ]))
    out = await bash_ops.run_sandboxed(
        "cat extra_parent/child_dir/secret.txt 2>/dev/null || echo D_OK; "
        "cat extra_parent/child_file 2>/dev/null; "
        "(mv secrets secrets.bak 2>/dev/null && echo MV_OK) || echo MV_DENIED; echo EXTRA_OK",
        workspace=str(ws), thread_id="t-nested-extra",
    )
    assert "[Command succeeded with exit code 0]" in out, out
    assert "CHILD_SECRET" not in out and "FILE_SECRET" not in out
    assert "MV_DENIED" in out and "EXTRA_OK" in out


@_REQUIRES_BWRAP
@pytest.mark.asyncio
@pytest.mark.parametrize("explicit_tw", [True, False], ids=["thread_root", "picker_parent"])
async def test_multisession_and_parent_studio_workspace_allows_child_ws_protects_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, explicit_tw: bool,
) -> None:
    sessions, home = tmp_path / "sessions", tmp_path / "home"
    mine = sessions / "mine"
    _configure_colocated(sessions, monkeypatch, home)
    if explicit_tw:
        monkeypatch.setenv("STUDIO_THREAD_WORKSPACE_ROOT", str(sessions))
    state_root = mine / "sub/state"
    monkeypatch.setenv("STUDIO_STATE_DIR", str(state_root))
    (state_root / "config").mkdir(parents=True)
    (state_root / "config/models.yaml").write_text("REAL_CFG", encoding="utf-8")
    (mine / "analysis").mkdir(parents=True)
    (mine / "analysis/ok.txt").write_text("customer", encoding="utf-8")
    run_out = mine / ".msryzen/runs/r1"
    run_out.mkdir(parents=True)

    assert _decide("read_file", {"file_path": "analysis/ok.txt"}, mine) == "allow"
    assert _decide("write_file", {"file_path": "analysis/new.txt", "text": "x"}, mine) == "allow"
    assert _decide("write_file", {"file_path": "sub/forged", "text": "x"}, mine) == "deny"
    assert _decide("write_file", {"file_path": "sub/state/forged", "text": "x"}, mine) == "deny"
    assert toolsandbox_host.validate_host_output_dir(run_out, workspace_root=mine) == str(run_out.resolve())

    toolsandbox_host.build_host_policy(mine, output_root=run_out)
    assert toolsandbox_host.validate_host_output_dir(run_out) == str(run_out.resolve())
    argv_no_ws = toolsandbox.build_argv(["/bin/true"], output_root=run_out)
    assert subprocess.run(argv_no_ws, capture_output=True, text=True, timeout=60).returncode == 0
    bad_dirs = (mine / "sub", state_root, mine / "sub/other")
    for bad in bad_dirs:
        bad.mkdir(parents=True, exist_ok=True)
        with pytest.raises(toolsandbox.ProgramLocationRefused):
            toolsandbox_host.validate_host_output_dir(bad, workspace_root=mine)
        with pytest.raises(toolsandbox.ProgramLocationRefused):
            toolsandbox_host.validate_host_output_dir(bad)
        with pytest.raises(toolsandbox.ProgramLocationRefused):
            toolsandbox.build_argv(["/bin/true"], output_root=bad)

    out = await bash_ops.run_sandboxed(
        "echo ok > analysis/bash_ok.txt; (mv sub sub.bak 2>/dev/null && echo MV_OK) || echo MV_DENIED",
        workspace=str(mine), thread_id=f"t-ms-{explicit_tw}",
    )
    assert "MV_DENIED" in out and (mine / "analysis/bash_ok.txt").read_text(encoding="utf-8").strip() == "ok"


@_REQUIRES_BWRAP
def test_symlinked_thread_workspace_root_catches_symlink_without_workspace_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    real_sessions, home, else_ws = tmp_path / "real_sessions", tmp_path / "home", tmp_path / "other_ws"
    lnk_sessions = tmp_path / "lnk_sessions"
    real_sessions.mkdir()
    lnk_sessions.symlink_to(real_sessions)
    _configure_colocated(else_ws, monkeypatch, home)
    monkeypatch.setenv("STUDIO_THREAD_WORKSPACE_ROOT", str(lnk_sessions))

    mine_real = real_sessions / "mine"
    run_out = mine_real / ".msryzen/runs/r1"
    run_out.mkdir(parents=True)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (mine_real / "sub").symlink_to(elsewhere)
    monkeypatch.setenv("STUDIO_STATE_DIR", str(real_sessions / "mine/sub/state"))

    caplog.clear()
    with caplog.at_level("WARNING"), pytest.raises(toolsandbox.ProgramLocationRefused):
        toolsandbox.build_argv(["/bin/true"], output_root=run_out)
    assert any(rec.levelname == "WARNING" for rec in caplog.records), caplog.records


def test_sensitive_denial_empty_destination_and_elevated_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, home = tmp_path / "ws", tmp_path / "home"
    _configure_colocated(ws, monkeypatch, home)
    (ws / "analysis").mkdir()
    (ws / "analysis/normal.txt").write_text("ok", encoding="utf-8")
    for name in ("secrets", "config", _DB_DIR):
        (ws / "analysis" / name).write_text("FORGED", encoding="utf-8")
        for op in ("copy_file", "move_file"):
            assert _decide(op, {"source_path": f"analysis/{name}", "destination_path": ""}, ws) == "deny"
    assert _decide("copy_file", {"source_path": "analysis/normal.txt", "destination_path": ""}, ws) == "allow"

    elev = tmp_path / "elev"
    elev.mkdir()
    monkeypatch.setenv("STUDIO_STATE_DIR", str(elev / "state"))
    (ws / "analysis/state").write_text("FORGED", encoding="utf-8")
    state = {
        "approval_mode": "auto",
        "elevated_paths": [str(elev)],
        "approved_categories": [f"path:{elev}", "fs_elevation:/"],
    }
    assert decide("write_file", {"file_path": str(elev / "state/forged"), "text": "x"},
                  state, workspace_root=str(ws)).behavior == "deny"
    assert decide("copy_file", {"source_path": "analysis/state", "destination_path": str(elev)},
                  state, workspace_root=str(ws)).behavior == "deny"
    assert decide("move_file", {"source_path": "analysis/state", "destination_path": f"{elev}/"},
                  state, workspace_root=str(ws)).behavior == "deny"
    assert decide("write_file", {"file_path": str(elev / "normal.txt"), "text": "x"},
                  state, workspace_root=str(ws)).behavior == "allow"


@_REQUIRES_BWRAP
def test_picker_parent_allows_user_packs_probe_and_direct_child_state_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:

    from tests.helpers.user_pack import write_pack_from_legacy
    from topdown_agent.service import registry, user_packs
    from topdown_agent.service.packs import loader as pack_loader

    sessions, home = tmp_path / "sessions", tmp_path / "home"
    mine = sessions / "mine"
    state_root = mine / "state"
    _configure_colocated(sessions, monkeypatch, home)
    monkeypatch.setenv("STUDIO_STATE_DIR", str(state_root))
    (state_root / "secrets/models").mkdir(parents=True)
    (state_root / "secrets/models/api.key").write_text("REAL_KEY", encoding="utf-8")
    (state_root / "config").mkdir(parents=True)
    (state_root / "config/models.yaml").write_text("REAL_CFG", encoding="utf-8")
    run_out = mine / ".msryzen/runs/r1"
    run_out.mkdir(parents=True)
    forged_out = state_root / ".msryzen/runs/r2"
    forged_out.mkdir(parents=True)

    assert toolsandbox_host.validate_host_output_dir(run_out) == str(run_out.resolve())
    argv = toolsandbox.build_argv(["/bin/true"], output_root=run_out)
    assert subprocess.run(argv, capture_output=True, text=True, timeout=60).returncode == 0

    for bad in (state_root, state_root / "secrets/forge", forged_out):
        bad.mkdir(parents=True, exist_ok=True)
        with pytest.raises(toolsandbox.ProgramLocationRefused):
            toolsandbox_host.validate_host_output_dir(bad)
        with pytest.raises(toolsandbox.ProgramLocationRefused):
            toolsandbox.build_argv(["/bin/true"], output_root=bad)

    local_pack = write_pack_from_legacy(mine / ".msryzen/toolpacks", {
        "schema_version": 1, "name": "localpack", "version": "1", "label": "localpack",
        "summary": "s", "family": ["utility"], "default_binary": "bin/runme",
        "supported_input_extensions": [".txt"], "expected_output_patterns": ["*_out.txt"],
        "params": [{"name": "threads", "type": "int", "default": 1, "primary": True, "description": "t"}],
        "command": {"param_style": "openms",
                    "inputs": [{"role": "input", "flag": "-in", "extensions": [".txt"]}],
                    "output": {"flag": "-out", "name": "{stem}_out.txt"}},
    })
    exe = local_pack / "tools/localpack/bin/runme"
    exe.parent.mkdir(parents=True)
    exe.write_text("#!/bin/sh\necho OK\n", encoding="utf-8")
    exe.chmod(0o755)
    found = user_packs.inspect(str(local_pack), registry.default_locator)
    assert found.report["ok"] is True, found.errors_en
    spec = pack_loader.load_suite(local_pack, origin="workspace", strict=True)["localpack"]
    probe = user_packs.startup_probe(spec, str(local_pack), registry.default_locator)
    assert probe["ran"] is True and probe["ok"] is True, probe

    core = sandbox.core_protected_set(writable_roots=(str(mine / ".msryzen/state/registry/toolpacks"),))
    assert str(mine.resolve()) not in core
    assert str((state_root / "secrets/models").resolve()) in core


@_REQUIRES_BWRAP
def test_bwrap_bash_explicit_nested_allow_write_still_protects_ancestor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, home, empty = tmp_path / "ws", tmp_path / "home", tmp_path / "empty"
    empty.mkdir()
    _configure_colocated(ws, monkeypatch, home)
    state_root = ws / "sub/state"
    monkeypatch.setenv("STUDIO_STATE_DIR", str(state_root))
    for rel, content in (
        ("secrets/models/api.key", "REAL_KEY"),
        ("config/models.yaml", "REAL_CFG"),
        (f"{_DB_DIR}/jobs.db", "REAL_DB"),
    ):
        p = state_root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    (ws / "analysis").mkdir()

    allow_write = [str(ws), str(state_root)]
    deny_write = list(sandbox.DEFAULT_DENY_WRITE)
    claimed = sandbox.lease_mount_points(allow_write=allow_write, deny_write=deny_write)
    try:
        argv = sandbox.build_bwrap_argv(
            bwrap=shutil.which("bwrap") or "/usr/bin/bwrap",
            command="(mv sub sub.bak 2>/dev/null && echo MV_OK) || echo MV_DENIED; echo ok > analysis/ok.txt",
            allow_write=allow_write, deny_read=sandbox.default_deny_read(), deny_write=deny_write,
            cwd=str(ws), empty_dir=str(empty),
            fresh_proc=sandbox.fresh_proc_mountable(shutil.which("bwrap") or "/usr/bin/bwrap"),
        )
        res = subprocess.run(argv, capture_output=True, text=True, timeout=60)
    finally:
        sandbox.release_mount_points(claimed)
    assert res.returncode == 0, res.stderr
    assert "MV_DENIED" in res.stdout and "MV_OK" not in res.stdout, res.stdout
    assert not (ws / "sub.bak").exists()
    assert (ws / "analysis/ok.txt").read_text(encoding="utf-8").strip() == "ok"
    assert (state_root / "secrets/models/api.key").read_text(encoding="utf-8") == "REAL_KEY"


@_REQUIRES_BWRAP
def test_symlinked_secret_ancestor_warns_when_output_root_matches_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    ws, home = tmp_path / "ws", tmp_path / "home"
    _configure_colocated(ws, monkeypatch, home)
    target = ws / "target"
    (target / "state").mkdir(parents=True)
    run_in_target = target / ".msryzen/runs/r1"
    run_in_target.mkdir(parents=True)
    (ws / "sub").symlink_to(target)
    monkeypatch.setenv("STUDIO_STATE_DIR", str(ws / "sub/state"))

    for out in (target, run_in_target):
        caplog.clear()
        with caplog.at_level("WARNING"), pytest.raises(toolsandbox.ProgramLocationRefused):
            toolsandbox.build_argv(["/bin/true"], output_root=out)
        assert any(rec.levelname == "WARNING" and "sub" in rec.message for rec in caplog.records), caplog.records

        caplog.clear()
        with caplog.at_level("WARNING"), pytest.raises(toolsandbox.ProgramLocationRefused):
            toolsandbox_host.validate_host_output_dir(out)
        assert any(rec.levelname == "WARNING" and "sub" in rec.message for rec in caplog.records), caplog.records
