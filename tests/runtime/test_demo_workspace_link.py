"""Session workspaces copy preset files via reflink/copy2 as writable files."""
from __future__ import annotations

import json
import os
import shutil
import stat
from pathlib import Path
from uuid import uuid4

import pytest

from topdown_agent.agent.tools import file_ops
from topdown_agent.platform_layer import fs
from topdown_agent.runtime import demo_presets as dp

SAMPLE_BYTES = b"x" * 4096


def _setup(tmp_path: Path):
    source = tmp_path / "src"
    (source / "data").mkdir(parents=True)
    (source / "data" / "big.bin").write_bytes(SAMPLE_BYTES)
    (source / "data" / "small.txt").write_text("small", encoding="utf-8")
    (source / "data" / "empty.txt").write_bytes(b"")
    root = tmp_path / "root"
    config = dp.DemoConfig(workspace_root=root, max_concurrent=None, presets=())
    return config, {"workspace": str(source)}, source, root


def test_preset_files_are_cloned_and_never_hardlinked(tmp_path: Path, monkeypatch):
    config, preset, source, _ = _setup(tmp_path)
    seen: list[tuple[Path, Path]] = []
    real_clone = fs.clone_file

    def spy_clone(src: Path, dst: Path) -> bool:
        seen.append((src, dst))
        return real_clone(src, dst)

    monkeypatch.setattr(dp.fs, "clone_file", spy_clone)
    monkeypatch.setattr(os, "link", lambda *_a, **_kw: pytest.fail("os.link must not be used"))

    dest = dp.copy_workspace(config, preset, str(uuid4()))

    for obsolete in ("LINK_MIN_BYTES", "_mount_limit", "_lock_copied_entries", "PRESET_READONLY_MANIFEST"):
        assert not hasattr(dp, obsolete)
    assert len(seen) == 3
    for rel in ("data/big.bin", "data/small.txt", "data/empty.txt"):
        assert (dest / rel).stat().st_ino != (source / rel).stat().st_ino
        assert (dest / rel).stat().st_nlink == 1
        assert (dest / rel).read_bytes() == (source / rel).read_bytes()


def test_falls_back_to_copy2_when_clone_file_returns_false(tmp_path: Path, monkeypatch):
    config, preset, source, _ = _setup(tmp_path)
    monkeypatch.setattr(dp.fs, "clone_file", lambda _src, _dst: False)

    dest = dp.copy_workspace(config, preset, str(uuid4()))

    assert (dest / "data" / "big.bin").read_bytes() == SAMPLE_BYTES
    assert (dest / "data" / "small.txt").read_text(encoding="utf-8") == "small"
    assert (dest / "data" / "big.bin").stat().st_mode & stat.S_IWUSR
    assert (dest / "data" / "big.bin").stat().st_ino != (source / "data" / "big.bin").stat().st_ino


def test_copied_preset_files_are_writable_and_deleting_keeps_source(tmp_path: Path):
    config, preset, source, _ = _setup(tmp_path)
    os.chmod(source / "data" / "small.txt", 0o444)
    os.chmod(source / "data" / "big.bin", 0o444)
    try:
        dest = dp.copy_workspace(config, preset, str(uuid4()))
        copied_big = dest / "data" / "big.bin"
        copied_small = dest / "data" / "small.txt"
        assert copied_big.stat().st_mode & stat.S_IWUSR
        assert copied_small.stat().st_mode & stat.S_IWUSR
        copied_small.write_text("edited-in-session", encoding="utf-8")
        assert (source / "data" / "small.txt").read_text(encoding="utf-8") == "small"

        mode_before = (source / "data" / "big.bin").stat().st_mode
        shutil.rmtree(dest)
        assert (source / "data" / "big.bin").read_bytes() == SAMPLE_BYTES
        assert (source / "data" / "big.bin").stat().st_mode == mode_before
    finally:
        os.chmod(source / "data" / "small.txt", 0o644)
        os.chmod(source / "data" / "big.bin", 0o644)


# ── hardening: a session must not be able to reach a hard-linked file via file tools ──


def test_copy_over_a_hard_linked_file_lands_in_a_new_file(tmp_path: Path):
    shared = tmp_path / "shared.bin"
    shared.write_bytes(b"original")
    name = tmp_path / "ws" / "linked.bin"
    name.parent.mkdir()
    os.link(shared, name)
    other = tmp_path / "new-content.bin"
    other.write_bytes(b"replacement")
    file_ops._break_hard_link(other, name)
    shutil.copy2(other, name)
    assert shared.read_bytes() == b"original" and shared.stat().st_nlink == 1
    assert name.read_bytes() == b"replacement"


def test_copy_to_itself_or_a_plain_file_is_untouched(tmp_path: Path):
    a = tmp_path / "a"
    a.write_bytes(b"x")
    b = tmp_path / "b"
    os.link(a, b)
    file_ops._break_hard_link(a, b)       # same inode: leave it to copy2 (SameFileError)
    assert a.exists() and b.exists() and a.stat().st_nlink == 2
    c = tmp_path / "c"
    c.write_bytes(b"y")
    file_ops._break_hard_link(a, c)
    assert c.read_bytes() == b"y"


@pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap not installed")
async def test_bash_sandbox_writes_to_cloned_file_without_mutating_source(tmp_path: Path):
    from topdown_agent.agent.tools.bash_ops import run_sandboxed

    config, preset, source, _ = _setup(tmp_path)
    dest = dp.copy_workspace(config, preset, str(uuid4()))
    before = (source / "data" / "big.bin").stat()
    out = await run_sandboxed("echo x >> data/big.bin && echo rc=$?", workspace=str(dest), timeout_s=30)
    assert "rc=0" in out, out
    after = (source / "data" / "big.bin").stat()
    assert (after.st_ino, after.st_size, after.st_mtime_ns) == (before.st_ino, before.st_size, before.st_mtime_ns)
    assert (source / "data" / "big.bin").read_bytes() == SAMPLE_BYTES
    assert (dest / "data" / "big.bin").read_bytes() == SAMPLE_BYTES + b"x\n"


@pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap not installed")
async def test_legacy_hardlinked_chmod444_demo_session_is_unlinked_before_bwrap(tmp_path: Path):
    from topdown_agent.agent.tools.bash_ops import run_sandboxed

    _, _, source, root = _setup(tmp_path)
    src_bin = source / "data" / "big.bin"
    dest = root / dp.MANAGED_DIRECTORY / str(uuid4())
    (dest / "data").mkdir(parents=True)
    dst_bin = dest / "data" / "big.bin"
    os.chmod(src_bin, 0o444)
    os.link(src_bin, dst_bin)
    os.chmod(dst_bin, 0o444)
    os.chmod(dest / "data", 0o555)
    before = src_bin.stat()
    try:
        out = await run_sandboxed("chmod u+w data/big.bin && echo x >> data/big.bin && echo rc=$?",
                                  workspace=str(dest), timeout_s=30)
        assert "rc=0" in out, out
        after = src_bin.stat()
        assert (after.st_ino, after.st_size, after.st_mtime_ns) == (before.st_ino, before.st_size, before.st_mtime_ns)
        assert stat.S_IMODE(after.st_mode) == 0o444
        assert after.st_nlink == 1
        assert src_bin.read_bytes() == SAMPLE_BYTES
        assert dst_bin.stat().st_ino != before.st_ino
        assert dst_bin.stat().st_nlink == 1
        assert dst_bin.read_bytes() == SAMPLE_BYTES + b"x\n"
    finally:
        for p, mode in ((dest / "data", 0o755), (dst_bin, 0o644), (src_bin, 0o644)):
            if p.exists():
                os.chmod(p, mode)


async def test_opening_legacy_demo_workspace_unlinks_hardlinks_with_copy_fallback(tmp_path: Path, monkeypatch):
    from tests.helpers.state import make_thread_store, state_env
    from topdown_agent.service import sandbox
    from topdown_agent.workspace import WorkspaceResolver

    source = tmp_path / "preset"
    source.mkdir()
    src_file = source / "data.bin"
    src_file.write_bytes(SAMPLE_BYTES)
    os.chmod(src_file, 0o444)

    demo_ws = tmp_path / "plain-location-demo"
    (demo_ws / "sub").mkdir(parents=True)
    demo_file = demo_ws / "sub" / "data.bin"
    os.link(src_file, demo_file)
    os.chmod(demo_file, 0o444)
    os.chmod(demo_ws / "sub", 0o555)

    confined_ws = tmp_path / "confined-demo"
    confined_ws.mkdir()
    confined_file = confined_ws / "linked.bin"
    os.link(src_file, confined_file)
    os.chmod(confined_file, 0o444)

    ordinary_src = tmp_path / "ordinary-shared.bin"
    ordinary_src.write_bytes(b"shared")
    ordinary_ws = tmp_path / "ordinary-ws"
    ordinary_ws.mkdir()
    ordinary_link = ordinary_ws / "keep-link.bin"
    os.link(ordinary_src, ordinary_link)

    state_env(monkeypatch, tmp_path)
    monkeypatch.setattr(dp.fs, "clone_file", lambda _src, _dst: False)
    store = await make_thread_store(tmp_path)
    try:
        await store.set_workspace("demo-t", str(demo_ws))
        await store.mark_demo("demo-t", str(demo_ws))
        await store.set_workspace("ord-t", str(ordinary_ws))

        resolver = WorkspaceResolver(store)
        await resolver.for_thread("demo-t")
        await resolver.for_thread("ord-t")

        assert demo_file.stat().st_ino != src_file.stat().st_ino
        assert demo_file.stat().st_nlink == 1
        assert demo_file.stat().st_mode & stat.S_IWUSR
        assert demo_file.read_bytes() == SAMPLE_BYTES
        assert ordinary_link.stat().st_nlink == 2

        plan = sandbox.demo_writable_mount_plan(str(confined_ws), None)
        points = sandbox.lease_demo_mount_points(plan, list(sandbox.DEFAULT_DENY_WRITE))
        sandbox.release_mount_points(points)
        assert confined_file.stat().st_ino != src_file.stat().st_ino
        assert confined_file.stat().st_nlink == 1
        assert confined_file.stat().st_mode & stat.S_IWUSR
        assert confined_file.read_bytes() == SAMPLE_BYTES
        assert src_file.stat().st_nlink == 1
        assert stat.S_IMODE(src_file.stat().st_mode) == 0o444
    finally:
        await store.close()
        for p, mode in ((demo_ws / "sub", 0o755), (demo_file, 0o644), (confined_file, 0o644), (src_file, 0o644)):
            if p.exists():
                os.chmod(p, mode)


def test_demo_config_drops_integrity_manifest(tmp_path: Path, monkeypatch):
    from dataclasses import fields

    assert not hasattr(dp, "load_integrity_manifest")
    assert "integrity_manifest" not in {field.name for field in fields(dp.DemoConfig)}
    cfg_file = tmp_path / "c.json"
    cfg_file.write_text(json.dumps({
        "workspace_root": str(tmp_path / "r"),
        "presets": [],
        "integrity_manifest": "unused/manifest.tsv",
    }), encoding="utf-8")
    monkeypatch.setenv("STUDIO_DEMO_PRESETS", str(cfg_file))
    cfg = dp.load_config()
    assert cfg is not None and not hasattr(cfg, "integrity_manifest")
