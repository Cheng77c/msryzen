"""Only owned sandbox mount points are cleaned, after the last live lease."""
from __future__ import annotations

import asyncio
import io
import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest


from topdown_agent.service import kernel_host
from topdown_agent.service import sandbox as sandbox_mod
from topdown_agent.service.sandbox import (
    DEFAULT_DENY_WRITE,
    build_bwrap_argv,
    lease_mount_points,
    lease_tmp_mount_points,
    mounted_paths,
    release_mount_points,
)

requires_bwrap = pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap not installed")

STUBS = [".claude", ".git", ".idea", ".mcp.json", ".vscode"]


def _ws(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    ws.mkdir()
    return ws


def _lease(ws: Path) -> list[str]:
    return lease_mount_points(allow_write=[str(ws)], deny_write=list(DEFAULT_DENY_WRITE),
                              tmp_dir=str(ws / ".msryzen/scratch/t1"))


def _stub_file(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    path.chmod(0o444)


# ── bookkeeping, no bwrap ────────────────────────────────────────────────────

def test_a_shared_stub_survives_until_the_last_lease_is_released(tmp_path):
    ws = _ws(tmp_path)
    first = _lease(ws)
    assert (ws / ".msryzen/scratch/t1").is_dir()
    assert (ws / ".mcp.json").is_file()
    second = _lease(ws)
    assert str(ws / ".mcp.json") in second and str(ws / ".msryzen/scratch/t1") in second
    release_mount_points(first)
    assert (ws / ".mcp.json").exists() and (ws / ".msryzen/scratch/t1").exists()
    release_mount_points(second)
    assert [p.name for p in ws.iterdir() if p.name != ".msryzen"] == []
    assert not (ws / ".msryzen/scratch/t1").exists()


def test_preexisting_empty_names_are_not_claimed_or_removed(tmp_path):
    ws = _ws(tmp_path)
    for name in (".mcp.json", ".idea", ".vscode"):
        _stub_file(ws / name)
    for name in (".git", ".claude", ".msryzen/scratch/t1"):
        (ws / name).mkdir(parents=True, exist_ok=True)
    before = {p.name: p.stat().st_ino for p in ws.iterdir()}
    points = _lease(ws)
    assert not ({str(ws / name) for name in STUBS} & set(points))
    release_mount_points(points)
    assert {p.name: p.stat().st_ino for p in ws.iterdir()} == before


def test_user_content_under_a_denied_name_is_never_claimed(tmp_path):
    ws = _ws(tmp_path)
    (ws / ".vscode").mkdir()
    (ws / ".vscode" / "settings.json").write_text("{}")
    (ws / ".mcp.json").write_text('{"servers": {}}')
    (ws / ".idea").write_text("")                 # empty but writable: not bwrap's
    (ws / ".msryzen/scratch/t1").mkdir(parents=True)
    (ws / ".msryzen/scratch/t1/scratch.txt").write_text("keep")
    points = _lease(ws)
    for name in (".vscode", ".mcp.json", ".idea", ".msryzen/scratch/t1"):
        assert str(ws / name) not in points
    release_mount_points(points)
    assert sorted(p.name for p in ws.iterdir()) == [".idea", ".mcp.json", ".msryzen", ".vscode"]
    assert (ws / ".msryzen/scratch/t1/scratch.txt").read_text() == "keep"


def test_a_stub_still_mounted_elsewhere_is_left_alone(tmp_path, monkeypatch):
    ws = _ws(tmp_path)
    _stub_file(ws / ".mcp.json")
    monkeypatch.setattr(sandbox_mod, "mounted_paths", lambda: {str(ws / ".mcp.json")})
    points = _lease(ws)
    assert str(ws / ".mcp.json") not in points
    release_mount_points(points)
    assert (ws / ".mcp.json").exists()


# ── real bwrap ───────────────────────────────────────────────────────────────

def _argv(ws: Path, command: str, *, points=None, **extra) -> list[str]:
    tmpdir = ws / ".msryzen/scratch/t1"
    tmpdir.mkdir(parents=True, exist_ok=True)
    argv = build_bwrap_argv(bwrap=shutil.which("bwrap"), command=command,
                            allow_write=[str(ws)], deny_read=extra.pop("deny_read", []),
                            deny_write=list(DEFAULT_DENY_WRITE), cwd=str(ws),
                            tmp_dir=str(tmpdir), **extra)
    if points is not None:
        lease_tmp_mount_points(points, argv, tmp_dir=str(tmpdir), allow_write=[str(ws)])
    return argv


_PROBE_WRITES = (
    "for p in .mcp.json .vscode .idea .msryzen/state/registry .msryzen/memory "
    ".msryzen/state/threads .msryzen/artifacts .claude/commands .claude/agents "
    ".git/config .git/hooks; do (echo x > $p) 2>/dev/null && echo WROTE:$p; done; "
    "mkdir -p .claude/commands .git/hooks 2>/dev/null && echo WROTE:mkdir; "
    "echo ok > result.txt"
)


@requires_bwrap
def test_denied_names_stay_unwritable_and_nothing_is_left_behind(tmp_path):
    ws = _ws(tmp_path)
    secret = tmp_path / "secret.env"
    secret.write_text("TOKEN=abc")
    points = _lease(ws)
    try:
        done = subprocess.run(_argv(ws, _PROBE_WRITES + f"; cat {secret}",
                                    points=points, deny_read=[str(secret)]),
                              capture_output=True, text=True, timeout=60)
    finally:
        release_mount_points(points)
    assert "WROTE" not in done.stdout, done.stdout
    assert "TOKEN" not in done.stdout
    assert (ws / "result.txt").read_text() == "ok\n"          # the workspace is still writable
    assert [p.name for p in ws.iterdir() if p.name != ".msryzen"] == ["result.txt"]


@requires_bwrap
def test_a_sandbox_ending_does_not_unmask_one_still_running(tmp_path):
    """The old cleanup removed what its own sandbox had created, even while a
    second sandbox had mounted over the same stub — which detaches that mount
    and lets the second sandbox write the denied name."""
    ws = _ws(tmp_path)
    short_points = _lease(ws)
    short = subprocess.Popen(_argv(ws, "sleep 1", points=short_points))
    time.sleep(0.5)                                    # its stubs now exist on the host
    long_points = _lease(ws)
    long = subprocess.Popen(_argv(ws, "sleep 2.5; (echo x > .mcp.json) 2>/dev/null && echo WROTE",
                                  points=long_points),
                            stdout=subprocess.PIPE, text=True)
    short.wait(timeout=30)
    release_mount_points(short_points)
    assert (ws / ".mcp.json").exists()
    out, _ = long.communicate(timeout=30)
    release_mount_points(long_points)
    assert "WROTE" not in out
    assert [p.name for p in ws.iterdir() if p.name != ".msryzen"] == []


@requires_bwrap
def test_a_live_sandbox_of_another_process_is_seen_through_mountinfo(tmp_path):
    ws = _ws(tmp_path)
    other = subprocess.Popen(
        _argv(ws, "echo READY; exec cat"),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert other.stdout is not None
        assert other.stdout.readline().strip() == "READY"
        assert str(ws / ".mcp.json") in mounted_paths()
        points = _lease(ws)
        assert str(ws / ".mcp.json") not in points
        release_mount_points(points)
        assert (ws / ".mcp.json").exists()
    finally:
        if other.stdin is not None:
            other.stdin.close()
        other.wait(timeout=30)
    # An unowned stub and an empty user file cannot be distinguished later.
    release_mount_points(_lease(ws))
    assert (ws / ".mcp.json").exists()


@requires_bwrap
@pytest.mark.asyncio
async def test_bash_leaves_the_workspace_as_it_found_it(tmp_path):
    from topdown_agent.agent.tools.bash_ops import run_sandboxed
    ws = _ws(tmp_path)
    out = await run_sandboxed("echo hi > made.txt; ls -a", workspace=str(ws))
    assert "exit code 0" in out, out
    assert [p.name for p in ws.iterdir() if p.name != ".msryzen"] == ["made.txt"]


@requires_bwrap
@pytest.mark.asyncio
async def test_a_kernel_leaves_nothing_once_closed_and_bash_meanwhile_does_not_unmask_it(tmp_path):
    from topdown_agent.agent.tools.bash_ops import run_sandboxed
    ws = _ws(tmp_path)
    kernel = kernel_host.PythonKernel(str(ws))
    try:
        first = await kernel.execute("open('from_kernel.txt', 'w').write('x')")
        assert first.ok, first.error
        await run_sandboxed("true", workspace=str(ws))          # finishes first
        probe = await kernel.execute(
            "import os\n"
            "try:\n    open('.mcp.json', 'w').write('x'); r = 'WROTE'\n"
            "except OSError as e:\n    r = type(e).__name__\n"
            "r")
        assert "WROTE" not in (probe.value or ""), probe
    finally:
        await kernel.close()
        await kernel_host.shutdown_all()
    assert [p.name for p in ws.iterdir() if p.name != ".msryzen"] == ["from_kernel.txt"]


@requires_bwrap
@pytest.mark.asyncio
async def test_the_drafting_script_writes_a_draft_from_bash_in_a_fresh_workspace(tmp_path):
    """No .msryzen yet: the read-only stub for the registry must not cover the drafts folder (D-079)."""
    import shlex
    import sys

    from topdown_agent.agent.tools.bash_ops import run_sandboxed
    from topdown_agent.service import toolpacks
    repo = Path(__file__).resolve().parents[2]
    script = repo / "topdown_agent/skills/tool-integration/scripts/scaffold_manifest.py"
    ini = repo / "tests/skills/tool_integration/fixtures/DecoyDemo.ini"
    ws = _ws(tmp_path)
    shutil.copyfile(ini, ws / "DecoyDemo.ini")   # the deployment tree is masked inside the sandbox
    assert not (ws / ".msryzen").exists()
    out = await run_sandboxed(
        f"{shlex.quote(sys.executable)} {shlex.quote(str(script))} --openms-ini DecoyDemo.ini "
        "--binary /usr/bin/DecoyDemo", workspace=str(ws))
    assert "exit code 0" in out, out
    spec = toolpacks.load_workspace_pack(ws, "decoy-demo")
    assert spec is not None and spec.name == "decoy-demo"


# ── D-079 review (P0): the drafts folder is the only writable part of a created .msryzen ──

def test_a_msryzen_link_out_of_the_workspace_is_refused_and_nothing_is_made_there(tmp_path):
    ws, outside = _ws(tmp_path), tmp_path / "outside"
    outside.mkdir()
    (ws / ".msryzen").symlink_to(outside, target_is_directory=True)
    with pytest.raises(sandbox_mod.SandboxConfigError, match=".msryzen"):
        _lease(ws)
    assert list(outside.iterdir()) == []
    assert sorted(p.name for p in ws.iterdir()) == [".msryzen"]


def test_a_toolpacks_link_is_refused(tmp_path):
    ws, outside = _ws(tmp_path), tmp_path / "outside"
    outside.mkdir()
    (ws / ".msryzen").mkdir()
    (ws / ".msryzen" / "toolpacks").symlink_to(outside, target_is_directory=True)
    with pytest.raises(sandbox_mod.SandboxConfigError, match="toolpacks"):
        _lease(ws)
    assert list(outside.iterdir()) == []


def test_a_failure_while_mounting_leaves_nothing_behind(tmp_path, monkeypatch):
    ws = _ws(tmp_path)
    real = sandbox_mod._claim_mount_point

    def claim(path, *args, **kwargs):
        if path.endswith(os.sep + ".mcp.json"):
            raise OSError("injected")
        return real(path, *args, **kwargs)

    monkeypatch.setattr(sandbox_mod, "_claim_mount_point", claim)
    with pytest.raises(OSError, match="injected"):
        _lease(ws)
    assert [p.name for p in ws.iterdir() if p.name != ".msryzen"] == []
    assert not (ws / ".msryzen/scratch/t1").exists()


@requires_bwrap
@pytest.mark.asyncio
async def test_only_the_drafts_folder_is_writable_in_a_created_msryzen(tmp_path):
    from topdown_agent.agent.tools.bash_ops import run_sandboxed
    ws = _ws(tmp_path)
    out = await run_sandboxed(
        "touch .msryzen/memory/x && echo MEMORY_MADE; rmdir .msryzen/toolpacks && echo DRAFTS_GONE; "
        "mv .msryzen/toolpacks .msryzen/moved && echo MOVED; ln -s /tmp .msryzen/link && echo LINKED; "
        "mkdir .msryzen/toolpacks/x && echo DRAFT_MADE",
        workspace=str(ws))
    assert not {"MEMORY_MADE", "DRAFTS_GONE", "MOVED", "LINKED"} & set(out.split()), out
    assert "DRAFT_MADE" in out, out
    assert list((ws / ".msryzen" / "memory").iterdir()) == []
    assert (ws / ".msryzen" / "toolpacks" / "x").is_dir()


def test_mounted_paths_skips_vanished_pid_without_poisoning_namespace(monkeypatch):
    real_listdir = os.listdir
    real_readlink = os.readlink
    real_open = open

    monkeypatch.setattr(os, "listdir", lambda p: ["100", "101"] if p == "/proc" else real_listdir(p))
    monkeypatch.setattr(
        os,
        "readlink",
        lambda p: "mnt:[999]" if p in ("/proc/100/ns/mnt", "/proc/101/ns/mnt") else real_readlink(p),
    )

    def fake_open(path, *args, **kwargs):
        if path == "/proc/100/mountinfo":
            raise FileNotFoundError(path)
        if path == "/proc/101/mountinfo":
            return io.StringIO("1 1 0:1 / /ws/.mcp.json ro - tmpfs tmpfs rw\n")
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr("builtins.open", fake_open)
    assert "/ws/.mcp.json" in mounted_paths()


def test_release_mount_points_is_idempotent_without_releasing_concurrent_lease(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    first = _lease(ws)
    second = _lease(ws)
    mcp = str(ws / ".mcp.json")
    try:
        release_mount_points(first)
        release_mount_points(first)
        assert (ws / ".mcp.json").exists()
        assert sandbox_mod._leases.get(mcp) == 1
    finally:
        release_mount_points(second)
    assert not (ws / ".mcp.json").exists()
    assert mcp not in sandbox_mod._leases


@requires_bwrap
@pytest.mark.asyncio
async def test_run_sandboxed_releases_mount_leases_and_status_fds_when_execute_does_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.agent.tools import bash_ops

    ws = _ws(tmp_path)
    monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "sandbox")
    seen_fds: list[int] = []
    seen_mounts: list[str] = []

    async def fake_execute(argv, mount_points, *, workspace, timeout_s, outcome=None):
        seen_mounts.extend(mount_points)
        if outcome:
            seen_fds.extend(outcome[k] for k in ("status_r", "status_w") if k in outcome)
        return "[Command succeeded with exit code 0]"

    monkeypatch.setattr(bash_ops, "_execute", fake_execute)
    out = await bash_ops.run_sandboxed("echo hi", workspace=str(ws), timeout_s=10)
    assert "exit code 0" in out
    assert seen_mounts and seen_fds
    assert not any(p in sandbox_mod._leases for p in seen_mounts)
    assert [p.name for p in ws.iterdir() if p.name != ".msryzen"] == []
    for fd in seen_fds:
        with pytest.raises(OSError):
            os.fstat(fd)
