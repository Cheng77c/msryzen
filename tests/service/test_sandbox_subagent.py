"""Tests for narrowed sub-agent sandbox mounts in service.sandbox_subagent."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from tests.helpers.state import make_job_store, seed_thread, state_env
from topdown_agent.runtime.thread_store import ThreadStore
from topdown_agent.service import sandbox, sandbox_subagent
from topdown_agent.service import seccomp as seccomp_mod
from topdown_agent.workspace import layout


def _bwrap_path() -> str | None:
    return shutil.which("bwrap")


def _bwrap_can_run() -> bool:
    bwrap = _bwrap_path()
    if not bwrap:
        return False
    proc = subprocess.run(
        [bwrap, "--unshare-user", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "true"],
        capture_output=True,
        check=False,
    )
    return proc.returncode == 0


_BWRAP_WORKS = _bwrap_can_run()


def _triples(argv: list[str]) -> set[tuple[str, str, str]]:
    return {(argv[i], argv[i + 1], argv[i + 2]) for i in range(max(0, len(argv) - 2))}


def _make_ws(tmp_path: Path, name: str = "ws") -> Path:
    ws = tmp_path / name
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "customer.txt").write_text("customer-data\n", encoding="utf-8")
    (ws / "subdir").mkdir(exist_ok=True)
    (ws / "subdir" / "note.txt").write_text("sub-note\n", encoding="utf-8")
    (ws / layout.TOOLPACK_DRAFTS_DIR / "other-tool").mkdir(parents=True, exist_ok=True)
    (ws / layout.INTEGRATIONS_DIR / "other-tool").mkdir(parents=True, exist_ok=True)
    return ws


def _run_narrowed_bwrap(
    ws: Path,
    script: str,
    *,
    cwd: Path | None = None,
    thread_root: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    bwrap = _bwrap_path()
    assert bwrap is not None
    tmp_dir = sandbox.session_tmp_dir(str(ws), "t-sub")
    assert tmp_dir is not None
    allow = [str(ws)]
    deny = list(sandbox.DEFAULT_DENY_WRITE)
    claimed = sandbox.lease_mount_points(
        allow_write=allow, deny_write=deny, package_dir=None, tmp_dir=tmp_dir,
    )
    try:
        argv = sandbox.build_bwrap_argv(
            bwrap=bwrap,
            command=script,
            allow_write=allow,
            deny_read=[],
            deny_write=deny,
            cwd=str(cwd or ws),
            package_dir=None,
            tmp_dir=tmp_dir,
            thread_workspace_root=str(thread_root) if thread_root else None,
        )
        sandbox.lease_tmp_mount_points(
            claimed, argv, tmp_dir=tmp_dir, allow_write=allow, package_dir=None,
        )
        return subprocess.run(argv, capture_output=True, text=True, check=False, timeout=20)
    finally:
        sandbox.release_mount_points(claimed)


def test_shell_writable_mounts_narrowed_omits_package_dir(tmp_path: Path) -> None:
    ws = _make_ws(tmp_path)
    other_ws = _make_ws(tmp_path, "other-ws")
    shared = str(tmp_path / "shared-pkg")

    normal_allow, normal_tmp, normal_pkg = sandbox.shell_writable_mounts(
        str(ws), shared, thread_id="t1",
    )
    assert normal_allow == [str(ws)]
    assert normal_tmp is not None
    assert normal_pkg == shared

    with sandbox_subagent.narrowed_scope(str(ws), "demo-tool"):
        assert sandbox_subagent.current_scope() is not None
        sub_allow, sub_tmp, sub_pkg = sandbox.shell_writable_mounts(
            str(ws), shared, thread_id="t1",
        )
        assert sub_allow == [str(ws)]
        assert sub_tmp is not None
        assert sub_pkg is None

        with pytest.raises(sandbox.SandboxConfigError):
            sandbox.shell_writable_mounts(str(other_ws), None, thread_id="t1")

    assert sandbox_subagent.current_scope() is None


def test_build_bwrap_argv_mounts_only_target_subdirs_and_tmp_cache(tmp_path: Path) -> None:
    ws = _make_ws(tmp_path)
    tmp_dir = sandbox.session_tmp_dir(str(ws), "t2")
    ws_real = os.path.realpath(ws)
    draft_dir = os.path.join(ws_real, layout.TOOLPACK_DRAFTS_DIR, "demo-tool")
    integ_dir = os.path.join(ws_real, layout.INTEGRATIONS_DIR, "demo-tool")

    with sandbox_subagent.narrowed_scope(str(ws), "demo-tool"):
        argv = sandbox.build_bwrap_argv(
            bwrap="/usr/bin/bwrap",
            command="echo ok",
            allow_write=[str(ws)],
            deny_read=[],
            deny_write=list(sandbox.DEFAULT_DENY_WRITE),
            cwd=str(ws),
            package_dir="/should/be/dropped",
            tmp_dir=tmp_dir,
        )

    pairs = _triples(argv)
    assert ("--ro-bind", ws_real, ws_real) in pairs
    assert ("--bind", ws_real, ws_real) not in pairs
    assert ("--bind", draft_dir, draft_dir) in pairs
    assert ("--bind", integ_dir, integ_dir) in pairs

    toolpacks_parent = os.path.join(ws_real, layout.TOOLPACK_DRAFTS_DIR)
    integ_parent = os.path.join(ws_real, layout.INTEGRATIONS_DIR)
    runs_parent = os.path.join(ws_real, layout.PRODUCT_RUNS_DIR)
    assert ("--bind", toolpacks_parent, toolpacks_parent) not in pairs
    assert ("--bind", integ_parent, integ_parent) not in pairs
    assert ("--bind", runs_parent, runs_parent) not in pairs

    assert argv[argv.index("MPLCONFIGDIR") + 1] == "/tmp/.mplconfig"
    assert argv[argv.index("XDG_CACHE_HOME") + 1] == "/tmp/.cache"
    assert "PYTHONUSERBASE" not in argv
    assert "PIP_USER" not in argv
    assert "R_LIBS_USER" not in argv


def test_build_bwrap_argv_uses_ro_bind_fd_for_bind_fds(tmp_path: Path) -> None:
    ws = _make_ws(tmp_path)
    ws_real = os.path.realpath(ws)
    tmp_dir = sandbox.session_tmp_dir(str(ws), "t-fd")
    assert tmp_dir is not None

    with sandbox_subagent.narrowed_scope(str(ws), "demo-tool"):
        argv = sandbox.build_bwrap_argv(
            bwrap="/usr/bin/bwrap",
            command="echo ok",
            allow_write=[str(ws)],
            deny_read=[],
            deny_write=list(sandbox.DEFAULT_DENY_WRITE),
            cwd=str(ws),
            package_dir=None,
            tmp_dir=tmp_dir,
            bind_fds={ws_real: 77, os.path.realpath(tmp_dir): 88},
        )

    triples = _triples(argv)
    assert ("--ro-bind-fd", "77", ws_real) in triples
    assert ("--bind-fd", "77", ws_real) not in triples


def test_lease_mount_points_does_not_nest_msryzen_in_draft(tmp_path: Path) -> None:
    ws = _make_ws(tmp_path)
    tmp_dir = sandbox.session_tmp_dir(str(ws), "t3")

    with sandbox_subagent.narrowed_scope(str(ws), "demo-tool"):
        claimed = sandbox.lease_mount_points(
            allow_write=[str(ws)],
            deny_write=list(sandbox.DEFAULT_DENY_WRITE),
            package_dir=None,
            tmp_dir=tmp_dir,
        )
        sandbox.release_mount_points(claimed)

    draft_dir = ws / layout.TOOLPACK_DRAFTS_DIR / "demo-tool"
    integ_dir = ws / layout.INTEGRATIONS_DIR / "demo-tool"
    assert draft_dir.is_dir()
    assert integ_dir.is_dir()
    assert not (draft_dir / layout.PRODUCT_DIR).exists()
    assert not (integ_dir / layout.PRODUCT_DIR).exists()


@pytest.mark.parametrize("bad_name", ["", "../escape", "BadName", "a/b", "demo tool", "-dash"])
def test_rejects_invalid_tool_name(tmp_path: Path, bad_name: str) -> None:
    ws = _make_ws(tmp_path)
    with pytest.raises(sandbox.SandboxConfigError), sandbox_subagent.narrowed_scope(
        str(ws), bad_name,
    ):
        pass


def test_rejects_symlink_components_outside_or_inside_ws(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()

    ws1 = _make_ws(tmp_path, "ws1")
    internal_target = ws1 / "customer_dir"
    internal_target.mkdir()
    tp_parent = ws1 / layout.TOOLPACK_DRAFTS_DIR
    tp_parent.mkdir(parents=True, exist_ok=True)
    os.symlink(internal_target, tp_parent / "demo-tool")
    with sandbox_subagent.narrowed_scope(str(ws1), "demo-tool"):
        with pytest.raises(sandbox.SandboxConfigError):
            sandbox.lease_mount_points(allow_write=[str(ws1)], deny_write=[])
        with pytest.raises(sandbox.SandboxConfigError):
            sandbox.build_bwrap_argv(
                bwrap="/usr/bin/bwrap",
                command="true",
                allow_write=[str(ws1)],
                deny_read=[],
                deny_write=[],
                cwd=str(ws1),
            )

    ws2 = tmp_path / "ws2"
    ws2.mkdir()
    os.symlink(outside, ws2 / layout.PRODUCT_DIR)
    with (
        sandbox_subagent.narrowed_scope(str(ws2), "demo-tool"),
        pytest.raises(sandbox.SandboxConfigError),
    ):
        sandbox.build_bwrap_argv(
            bwrap="/usr/bin/bwrap",
            command="true",
            allow_write=[str(ws2)],
            deny_read=[],
            deny_write=[],
            cwd=str(ws2),
        )

    ws3 = _make_ws(tmp_path, "ws3")
    ip_parent = ws3 / layout.INTEGRATIONS_DIR
    ip_parent.mkdir(parents=True, exist_ok=True)
    os.symlink(outside, ip_parent / "demo-tool")
    with (
        sandbox_subagent.narrowed_scope(str(ws3), "demo-tool"),
        pytest.raises(sandbox.SandboxConfigError),
    ):
        sandbox.lease_mount_points(allow_write=[str(ws3)], deny_write=[])


@pytest.mark.skipif(not _BWRAP_WORKS, reason="bwrap user namespaces unavailable in container")
def test_bwrap_real_enforces_narrowed_writes_and_unmasked_cwd(tmp_path: Path) -> None:
    ws = _make_ws(tmp_path)
    ws_real = os.path.realpath(ws)
    draft_file = f"{ws_real}/{layout.TOOLPACK_DRAFTS_DIR}/demo-tool/toolpack.yaml"
    integ_file = f"{ws_real}/{layout.INTEGRATIONS_DIR}/demo-tool/probe.json"
    ok_cmd = (
        f"cat note.txt && cat ../customer.txt && printf ok > {draft_file} && "
        f"printf ok > {integ_file} && printf tmp > /tmp/scratch.txt && pwd"
    )

    with sandbox_subagent.narrowed_scope(str(ws), "demo-tool"):
        ok_proc = _run_narrowed_bwrap(
            ws, ok_cmd, cwd=ws / "subdir", thread_root=tmp_path,
        )
        assert ok_proc.returncode == 0, ok_proc.stderr
        assert Path(draft_file).read_text(encoding="utf-8") == "ok"
        assert Path(integ_file).read_text(encoding="utf-8") == "ok"
        assert ok_proc.stdout.strip().endswith("/subdir")

        for forbidden in (
            f"{ws_real}/customer.txt",
            f"{ws_real}/new_file.txt",
            f"{ws_real}/{layout.TOOLPACK_DRAFTS_DIR}/other-tool/pwn.txt",
            f"{ws_real}/{layout.INTEGRATIONS_DIR}/other-tool/pwn.txt",
            f"{ws_real}/{layout.PRODUCT_RUNS_DIR}/pwn.txt",
            f"{ws_real}/.msryzen/state/registry/pwn.txt",
        ):
            fail_proc = _run_narrowed_bwrap(ws, f"touch {forbidden}")
            assert fail_proc.returncode != 0, f"expected write failure for {forbidden}"
            assert not Path(forbidden).exists() or forbidden.endswith("customer.txt")


def _extract_bind_fd_triples(argv: list[str]) -> list[tuple[str, int, str]]:
    inner = seccomp_mod.detach(argv)
    return [
        (inner[i], int(inner[i + 1]), inner[i + 2])
        for i in range(max(0, len(inner) - 2))
        if inner[i] in ("--bind-fd", "--ro-bind-fd")
    ]


def test_demo_narrowed_scope_uses_distinct_bind_fds_for_tmp_and_scratch(tmp_path: Path) -> None:
    ws = _make_ws(tmp_path)
    ws_real = os.path.realpath(ws)
    deny = list(sandbox.DEFAULT_DENY_WRITE)
    with sandbox_subagent.narrowed_scope(str(ws), "demo-tool"):
        plan = sandbox.demo_writable_mount_plan(str(ws), None, thread_id="t-sub")
        mp = sandbox.pin_demo_mounts(plan, sandbox.lease_demo_mount_points(plan, deny))
        try:
            argv = sandbox.build_bwrap_argv(
                bwrap="/usr/bin/bwrap",
                command="echo ok",
                allow_write=plan["allow_write"],
                deny_read=[],
                deny_write=deny,
                cwd=ws_real,
                package_dir=None,
                tmp_dir=plan["tmp_dir"],
                bind_fds=mp.fds,
            )
            fd_triples = _extract_bind_fd_triples(argv)
            fds = [fd for _, fd, _ in fd_triples]
            assert len(fds) == len(set(fds)), f"reused bind fd in {fd_triples}"
            assert all(fd > seccomp_mod.SECCOMP_FD for fd in fds)
            assert set(fds) <= set(mp.fds.values())

            by_target = {(flag, target): fd for flag, fd, target in fd_triples}
            assert ("--ro-bind-fd", ws_real) in by_target
            tmp_fd = by_target[("--bind-fd", "/tmp")]
            scratch_fd = by_target[("--bind-fd", plan["tmp_dir"])]
            assert tmp_fd != scratch_fd
            st_tmp, st_scratch = os.fstat(tmp_fd), os.fstat(scratch_fd)
            assert (st_tmp.st_dev, st_tmp.st_ino) == (st_scratch.st_dev, st_scratch.st_ino)
        finally:
            sandbox.release_mount_points(mp)
    assert mp.fds == {}


def test_build_bwrap_argv_refuses_duplicate_or_missing_rebind_fd(tmp_path: Path) -> None:
    ws = _make_ws(tmp_path)
    layout.ensure_layout(ws)
    ws_real = os.path.realpath(ws)
    tmp_dir = sandbox.session_tmp_dir(ws_real, "t-dup")
    assert tmp_dir is not None
    os.makedirs(tmp_dir, exist_ok=True)
    deny = list(sandbox.DEFAULT_DENY_WRITE)

    with (
        sandbox_subagent.narrowed_scope(str(ws), "demo-tool"),
        pytest.raises(sandbox.SandboxConfigError),
    ):
        sandbox.build_bwrap_argv(
            bwrap="/usr/bin/bwrap",
            command="true",
            allow_write=[ws_real],
            deny_read=[],
            deny_write=deny,
            cwd=ws_real,
            tmp_dir=tmp_dir,
            bind_fds={ws_real: 77, tmp_dir: 88},
        )

    with pytest.raises(sandbox.SandboxConfigError):
        sandbox.build_bwrap_argv(
            bwrap="/usr/bin/bwrap",
            command="true",
            allow_write=[ws_real],
            deny_read=[],
            deny_write=deny,
            cwd=ws_real,
            tmp_dir=tmp_dir,
            bind_fds={ws_real: 77, tmp_dir: 77},
        )


@pytest.mark.asyncio
async def test_demo_writable_mount_plan_drops_package_dir_under_narrowed_scope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    try:
        ws = _make_ws(tmp_path)
        await seed_thread(store, "t-demo-scope", ws)
        await ThreadStore(store.database).mark_demo("t-demo-scope", str(ws))
        shared = tmp_path / "shared-pkg"
        shared.mkdir()

        parent_plan = sandbox.demo_writable_mount_plan(str(ws), str(shared), thread_id="t-demo-scope")
        assert parent_plan["package_dir"] is not None

        with sandbox_subagent.narrowed_scope(str(ws), "demo-tool"):
            sub_plan = sandbox.demo_writable_mount_plan(str(ws), str(shared), thread_id="t-demo-scope")
            assert sub_plan["package_dir"] is None
            sandbox.validate_demo_mount_plan(sub_plan, str(ws), str(shared), thread_id="t-demo-scope")
            with pytest.raises(sandbox.SandboxConfigError, match="writable mounts changed"):
                sandbox.validate_demo_mount_plan(parent_plan, str(ws), str(shared), thread_id="t-demo-scope")
    finally:
        await store.close()
