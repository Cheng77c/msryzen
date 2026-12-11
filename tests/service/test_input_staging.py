"""Input staging placement (link / copy / path) by declaration and CoW.

Default placement is symlink (or CoW clone where supported); tools declaring
copy_reason in ("modifies_inputs", "resolves_links") copy with a disk check
that never falls back to linking.
"""
from __future__ import annotations

import asyncio
import dataclasses
import errno
import json
import os
import stat
import sys
from collections import namedtuple
from pathlib import Path

import pytest

from topdown_agent.runtime import run_records
from topdown_agent.runtime.models import InputSpec, InputType
from topdown_agent.service import staging, tool_settings
from topdown_agent.service.execution import staging_io
from topdown_agent.service.execution.staging_io import _prepare_inputs
from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.runner import run_tool_process
from topdown_agent.service.specs import ToolSpec


def _spec(*, origin: str = "user", **kw) -> ToolSpec:
    return ToolSpec(
        name="msconvert",  # type: ignore[arg-type]
        default_binary="python", version="t", supported_input_extensions=(),
        param_defs={}, expected_output_patterns=(),
        build_command=lambda *a: [],
        staged_input_indexes=(0,), origin=origin, **kw,
    )


def _inp(path: Path, staged_as: str | None = None) -> InputSpec:
    return InputSpec(path=str(path), input_type=InputType.PRIMARY, name=path.name, staged_as=staged_as)


def _file(path: Path, text: str = "spectra") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


@pytest.fixture
def ws(tmp_path, monkeypatch):
    """An empty workspace: the settings file under it is the one `_prepare_inputs` reads."""
    root = tmp_path / "ws"
    root.mkdir()
    monkeypatch.setenv("STUDIO_WORKSPACE", str(root))
    return root


def _settings(ws: Path, **kw) -> None:
    d = ws / tool_settings.REGISTRY_DIRNAME
    d.mkdir(parents=True, exist_ok=True)
    (d / tool_settings.SETTINGS_FILE).write_text(json.dumps(kw))


def _is_real_copy(src: Path, staged: Path) -> bool:
    s, t = src.stat(), staged.lstat()
    return stat.S_ISREG(t.st_mode) and t.st_ino != s.st_ino and t.st_nlink == 1


def _stage(spec, src, tmp_path, ispec=None):
    out = tmp_path / "node"
    out.mkdir(exist_ok=True)
    prepared, _ = _prepare_inputs(spec, (ispec or _inp(src),), out)
    return prepared[0]


# ---- A: the default is a link ------------------------------------------------------

def test_a_unverified_tool_gets_a_real_copy(tmp_path, ws):
    src = _file(tmp_path / "data" / "s.mzML")
    staged = _stage(_spec(), src, tmp_path)
    assert staged.is_symlink() and staged.samefile(src)
    c_dir = tmp_path / "c"
    c_dir.mkdir()
    copied = _stage(_spec(copy_reason="modifies_inputs"), src, c_dir)
    assert _is_real_copy(src, copied)
    copied.write_text("changed by the tool")
    assert src.read_text() == "spectra"


# ---- B: all origins default to symlink ---------------------------------------------

def test_b_all_origins_default_to_symlink(tmp_path, ws):
    src = _file(tmp_path / "data" / "s.mzML")
    for origin in ("builtin", "user", "workspace"):
        out = tmp_path / origin
        out.mkdir()
        staged = _prepare_inputs(_spec(origin=origin), (_inp(src),), out)[0][0]
        assert staged.samefile(src) and not _is_real_copy(src, staged), origin


# ---- C: copy reasons that isolate --------------------------------------------------

@pytest.mark.parametrize("case", ["modifies_inputs", "copy_reason_modifies", "copy_reason_resolves"])
def test_c_each_reason_copies(tmp_path, ws, case):
    src = _file(tmp_path / "data" / "s.mzML")
    if case == "modifies_inputs":
        spec = _spec(modifies_inputs=True)
    elif case == "copy_reason_modifies":
        spec = _spec(copy_reason="modifies_inputs")
    else:
        spec = _spec(copy_reason="resolves_links")
    assert _is_real_copy(src, _stage(spec, src, tmp_path))


# ---- D: staged_as (rename) obeys the same decision --------------------------------

def test_d_staged_as_copies_for_copy_reason_and_links_by_default(tmp_path, ws):
    src = _file(tmp_path / "data" / "orig.feature")
    copy_spec = dataclasses.replace(_spec(copy_reason="modifies_inputs"), staged_input_indexes=())
    staged = _stage(copy_spec, src, tmp_path, _inp(src, "renamed.feature"))
    assert staged.name == "renamed.feature" and _is_real_copy(src, staged)
    out = tmp_path / "node2"
    out.mkdir()
    ok = dataclasses.replace(_spec(origin="builtin"), staged_input_indexes=())
    linked = _prepare_inputs(ok, (_inp(src, "renamed.feature"),), out)[0][0]
    assert linked.samefile(src) and not _is_real_copy(src, linked)


def test_d_staged_as_copies_a_directory(tmp_path, ws):
    d = tmp_path / "data" / "run.d"
    _file(d / "analysis.tdf", "x")
    copy_spec = dataclasses.replace(_spec(copy_reason="modifies_inputs"), staged_input_indexes=())
    staged = _stage(copy_spec, d, tmp_path, _inp(d, "r.d"))
    assert (staged / "analysis.tdf").stat().st_ino != (d / "analysis.tdf").stat().st_ino


# ---- I / J: the disk check ---------------------------------------------------------

_Usage = namedtuple("usage", "total used free")


def test_i_no_space_refuses_and_never_falls_back_to_a_link(tmp_path, ws, monkeypatch):
    src = _file(tmp_path / "data" / "s.mzML", "x" * 4096)
    monkeypatch.setattr(staging.shutil, "disk_usage", lambda p: _Usage(10**9, 10**9, 1024))
    made = []
    for name in ("symlink", "link"):
        monkeypatch.setattr(os, name, lambda *a, _n=name, **k: made.append(_n))
    out = tmp_path / "node"
    out.mkdir()
    with pytest.raises(staging.StagingNoSpace) as ei:
        _prepare_inputs(_spec(copy_reason="modifies_inputs"), (_inp(src),), out)
    msg = str(ei.value)
    assert "需要" in msg and "可用" in msg
    assert msg.count("（1）") + msg.count("（2）") + msg.count("（3）") == 3, msg
    assert [p for p in out.iterdir() if p.name != ".run"] == []
    assert made == []


def test_i_no_space_is_a_failed_result_with_a_code(tmp_path, ws, monkeypatch):
    src = _file(tmp_path / "data" / "s.mzML", "x" * 4096)
    monkeypatch.setattr(staging.shutil, "disk_usage", lambda p: _Usage(10**9, 10**9, 1024))
    spec = dataclasses.replace(
        _spec(copy_reason="modifies_inputs"),
        build_command=lambda *x: [sys.executable, "-c", "pass"],
    )
    res = asyncio.run(run_tool_process(
        spec, (_inp(src),), tmp_path / "node", {"binary_path": sys.executable, "run_id": "t"},
        ToolServiceConfig(heartbeat_interval=0.05, log_flush_interval=0.05, kill_grace_seconds=1.0)))
    assert res.status == "failed" and res.error_code == "STAGING_NO_SPACE"


def test_i_link_staging_does_not_need_disk_space(tmp_path, ws, monkeypatch):
    src = _file(tmp_path / "data" / "s.mzML", "x" * 4096)
    monkeypatch.setattr(staging.shutil, "disk_usage", lambda p: _Usage(10**9, 10**9, 0))
    assert _stage(_spec(), src, tmp_path).samefile(src)


def test_j_space_that_vanishes_mid_way_removes_the_copies_made_so_far(tmp_path, ws, monkeypatch):
    a = _file(tmp_path / "data" / "a.mzML", "a" * 1000)
    b = _file(tmp_path / "data" / "b.mzML", "b" * 1000)
    calls = {"n": 0}

    def usage(p):
        calls["n"] += 1
        return _Usage(10**12, 0, 10**12 if calls["n"] <= 1 else 10)      # fine at the start, gone later
    monkeypatch.setattr(staging.shutil, "disk_usage", usage)
    out = tmp_path / "node"
    out.mkdir()
    spec = dataclasses.replace(_spec(copy_reason="modifies_inputs"), staged_input_indexes=(0, 1))
    with pytest.raises(staging.StagingNoSpace):
        _prepare_inputs(spec, (_inp(a), _inp(b)), out)
    assert [p for p in out.iterdir() if p.name != ".run"] == []
    assert a.read_text() == "a" * 1000 and b.exists()


def test_j_enospc_while_copying_removes_the_part_and_is_no_space(tmp_path, ws, monkeypatch):
    src = _file(tmp_path / "data" / "s.mzML")

    def boom(s, t, cancel):
        Path(t).write_text("half")
        raise OSError(errno.ENOSPC, "No space left on device")
    monkeypatch.setattr(staging_io, "_copy_file_in_chunks", boom)
    out = tmp_path / "node"
    out.mkdir()
    with pytest.raises(staging.StagingNoSpace):
        _prepare_inputs(_spec(copy_reason="modifies_inputs"), (_inp(src),), out)
    assert [p for p in out.iterdir() if p.name != ".run"] == []


# ---- K: reflink ---------------------------------------------------------------------

def test_k_clone_unsupported_falls_back_to_the_chunked_copy(tmp_path, ws, monkeypatch):
    import fcntl
    seen = []

    def no_clone(fd, req, arg):
        seen.append(req)
        raise OSError(errno.EOPNOTSUPP, "not supported")
    monkeypatch.setattr(fcntl, "ioctl", no_clone)
    src = _file(tmp_path / "data" / "s.mzML", "y" * 5000)
    staged = _stage(_spec(copy_reason="modifies_inputs"), src, tmp_path)
    assert seen, "the clone was never tried"
    assert staged.read_text() == "y" * 5000 and _is_real_copy(src, staged)


def test_k_a_failed_clone_leaves_nothing_behind(tmp_path, monkeypatch):
    import fcntl

    from topdown_agent.platform_layer import fs
    monkeypatch.setattr(fcntl, "ioctl", lambda *a: (_ for _ in ()).throw(OSError(errno.EXDEV, "x")))
    src = _file(tmp_path / "data" / "s.mzML", "z" * 100)
    assert fs.clone_file(src, tmp_path / "out.mzML") is False
    assert not (tmp_path / "out.mzML").exists()


def test_k_a_real_clone_shares_the_content(tmp_path):
    from topdown_agent.platform_layer import fs
    src = _file(tmp_path / "data" / "s.bin", "q" * 1_000_000)
    if not fs.clone_file(src, tmp_path / "probe"):
        pytest.skip("this volume cannot reflink")
    assert (tmp_path / "probe").read_bytes() == src.read_bytes()


# ---- W4 / R1 -----------------------------------------------------------------------

def test_w4_no_reflink_chinese_and_long_paths_still_copy(tmp_path, ws, monkeypatch):
    from topdown_agent.platform_layer import fs
    monkeypatch.setattr(fs, "clone_file", lambda s, d: False)
    deep = tmp_path / "数据" / ("长目录名" * 20) / ("子" * 30)
    src = _file(deep / "样品一.mzML", "谱图")
    staged = _stage(_spec(copy_reason="modifies_inputs"), src, tmp_path)
    assert staged.read_text() == "谱图" and _is_real_copy(src, staged)


def test_r1_a_read_only_source_is_copied_under_root_too(tmp_path, ws):
    src = _file(tmp_path / "data" / "s.mzML")
    os.chmod(src, 0o444)
    staged = _stage(_spec(copy_reason="modifies_inputs"), src, tmp_path)
    assert _is_real_copy(src, staged)


# ---- X: staging boundary AST guard ---------------------------------------------------

def test_x_no_module_outside_staging_links_inputs_by_itself():
    """Guard 17 by AST: every call that links inputs uses staging.py (or script_io.py for
    sandboxed pack wrappers), plus builder-inlined hardlink helpers in service/specs.py
    and api/uploads.py."""
    import ast

    from tests.helpers.tool_dirs import REPO_ROOT

    root = Path(staging.__file__).parent.parent
    packs_root = REPO_ROOT / "packs"
    names = {"link_or_copy", "symlink", "link", "hardlink_to", "symlink_to",
             "pipeline_link_or_copy"}
    ok_calls = {
        "staging.link_or_copy",
        "_staging.link_or_copy",
        "staging.pipeline_link_or_copy",
        "script_io.link_or_copy",
    }
    whole_file_ok = {"service/staging.py", "platform_layer/fs.py", "service/executors/script_io.py"}
    offenders = []
    targets = [(path.relative_to(root).as_posix(), path) for path in root.rglob("*.py")]
    if packs_root.is_dir():
        targets.extend((path.relative_to(REPO_ROOT).as_posix(), path) for path in packs_root.rglob("*.py"))
    for rel, path in targets:
        if rel in whole_file_ok:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call):
                continue
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)
            if name in names and ast.unparse(f) not in ok_calls and not (
                rel in ("service/specs.py", "api/uploads.py")
                and ast.unparse(f) == "os.link"
            ) and not (
                rel == "launcher/config_gen.py" and ast.unparse(f) == "os.symlink"
            ):
                offenders.append(f"{rel}:{node.lineno} {ast.unparse(f)}")
    assert offenders == [], offenders


# ---- M: deleting a session clears read-only bits first -------------------------------

def test_m_clear_readonly_only_inside_the_roots_and_never_on_shared_files(tmp_path):
    from topdown_agent import path_bounds
    root = tmp_path / "artifacts"
    ro_dir = root / "node" / "sub"
    f = _file(ro_dir / "out.tsv")
    user = _file(tmp_path / "userdata" / "raw.mzML")
    os.link(user, ro_dir / "raw.mzML")
    outside = _file(tmp_path / "elsewhere" / "keep.txt")
    for p in (f, user, outside):
        os.chmod(p, 0o444)
    os.chmod(ro_dir, 0o555)
    user_mode = stat.S_IMODE(user.stat().st_mode)
    path_bounds.clear_readonly_tree(root / "node", [root])
    assert stat.S_IMODE(ro_dir.stat().st_mode) & 0o200
    assert stat.S_IMODE(f.stat().st_mode) & 0o200
    assert stat.S_IMODE(user.stat().st_mode) == user_mode, "the user's file keeps its attributes"
    path_bounds.clear_readonly_tree(outside.parent, [root])     # outside the roots: nothing happens
    assert not stat.S_IMODE(outside.stat().st_mode) & 0o200


def test_m_session_delete_clears_before_it_deletes_and_spares_the_original(tmp_path, monkeypatch):
    from topdown_agent import path_bounds
    from topdown_agent.runtime import session_delete
    root = tmp_path / "root"
    node = root / "node"
    f = _file(node / "out.tsv")
    user = _file(tmp_path / "userdata" / "raw.mzML")
    os.link(user, node / "raw.mzML")
    os.chmod(f, 0o444)
    os.chmod(node, 0o555)
    seen = {}
    real = path_bounds.safe_rmtree

    def spy(path, roots, **kw):
        seen["dir_writable"] = bool(stat.S_IMODE(os.stat(node).st_mode) & 0o200)
        seen["file_writable"] = bool(stat.S_IMODE(os.stat(f).st_mode) & 0o200)
        return real(path, roots, **kw)
    monkeypatch.setattr(path_bounds, "safe_rmtree", spy)
    sv = namedtuple("SV", "retries retry_delay sleep")(1, 0, lambda s: None)
    monkeypatch.setattr(session_delete, "_root_shape_ok", lambda *a: True)
    out = session_delete._remove_row({"path": str(node), "root": str(root), "root_kind": "artifact_snapshots",
                                      "thread_id": "t"}, sv)
    assert out == "done", out
    assert seen == {"dir_writable": True, "file_writable": True}
    assert not node.exists()
    assert user.read_text() == "spectra" and user.stat().st_nlink == 1


# ---- CoW first (DEC-128 addendum) ----------------------------------------------------

def _fake_cow(monkeypatch):
    """A volume that clones: an independent file with the same bytes. (No XFS/btrfs image
    can be mounted here without privileges, so FICLONE itself is replaced; the real
    ioctl path is covered by the K tests above.)"""
    import shutil

    from topdown_agent.platform_layer import fs

    def clone(src, dst):
        if os.path.isdir(src):
            return False
        shutil.copyfile(src, dst)
        return True
    monkeypatch.setattr(fs, "clone_file", clone)


def _method(out: Path, run_id: str) -> str:
    return json.loads((run_records.run_dir(out) / f"staged-{run_id}.json").read_text())["entries"][0]["method"]


def test_cow_a_linked_tool_gets_an_independent_copy_on_a_cloning_volume(tmp_path, ws, monkeypatch):
    _fake_cow(monkeypatch)
    src = _file(tmp_path / "data" / "s.mzML")
    out = tmp_path / "node"
    out.mkdir()
    staged = _prepare_inputs(_spec(), (_inp(src),), out, run_id="r1")[0][0]
    assert _is_real_copy(src, staged) and not staged.is_symlink()
    staged.write_text("rewritten by the tool")
    assert src.read_text() == "spectra"
    assert _method(out, "r1") == "cow"


def test_cow_staged_as_and_bypass_sites_use_it_too(tmp_path, ws, monkeypatch):
    from topdown_agent.service import stepplan
    _fake_cow(monkeypatch)
    src = _file(tmp_path / "data" / "orig.feature")
    plain = dataclasses.replace(_spec(), staged_input_indexes=())
    assert _is_real_copy(src, _stage(plain, src, tmp_path, _inp(src, "r.feature")))
    stepplan.do_link(stepplan.Link(str(src), str(tmp_path / "n.feature")))
    assert _is_real_copy(src, tmp_path / "n.feature")


@pytest.mark.parametrize("err", [errno.EOPNOTSUPP, errno.EXDEV, errno.ENOTTY, errno.EINVAL])
@pytest.mark.parametrize("copy_mode", [False, True])
def test_cow_unsupported_goes_on_to_link_or_copy_without_an_error(tmp_path, ws, monkeypatch, err, copy_mode):
    import fcntl

    def refuse(*a):
        raise OSError(err, "no clone here")
    monkeypatch.setattr(fcntl, "ioctl", refuse)
    src = _file(tmp_path / "data" / "s.mzML")
    out = tmp_path / "node"
    out.mkdir()
    spec = _spec(copy_reason="modifies_inputs") if copy_mode else _spec()
    staged = _prepare_inputs(spec, (_inp(src),), out, run_id="r1")[0][0]
    if not copy_mode:
        assert staged.samefile(src) and not _is_real_copy(src, staged)
        assert _method(out, "r1") == "symlink"
    else:
        assert _is_real_copy(src, staged)
        assert _method(out, "r1") == "copy"
    assert list(out.glob(".clone-probe*")) == []


def test_cow_lets_a_copy_through_when_the_disk_is_short_but_cloning_works(tmp_path, ws, monkeypatch):
    _fake_cow(monkeypatch)
    src = _file(tmp_path / "data" / "s.mzML", "x" * 4096)
    monkeypatch.setattr(staging.shutil, "disk_usage", lambda p: _Usage(10**12, 0, 512 * 1024 * 1024))
    assert _is_real_copy(src, _stage(_spec(copy_reason="modifies_inputs"), src, tmp_path))


# ---- review round 1 -----------------------------------------------------------------------

def test_b3_staged_as_replaces_an_earlier_link_when_copy_is_required(tmp_path, ws):
    src = _file(tmp_path / "data" / "orig.feature")
    out = tmp_path / "node"
    out.mkdir()
    plain = dataclasses.replace(_spec(), staged_input_indexes=())
    first = _prepare_inputs(plain, (_inp(src, "r.feature"),), out)[0][0]
    assert first.samefile(src) and not _is_real_copy(src, first)
    copy_spec = dataclasses.replace(plain, copy_reason="modifies_inputs")
    again = _prepare_inputs(copy_spec, (_inp(src, "r.feature"),), out)[0][0]
    assert _is_real_copy(src, again)
    again.write_text("tool wrote here")
    assert src.read_text() == "spectra"


def test_b4_a_failing_d_copy_leaves_nothing_and_a_full_disk_is_no_space(tmp_path, ws, monkeypatch):
    import shutil as sh
    d = tmp_path / "data" / "run.d"
    _file(d / "a.bin", "a")
    _file(d / "b.bin", "b")
    out = tmp_path / "node"
    out.mkdir()
    calls = {"n": 0}
    real = staging_io._copy_file_in_chunks

    def flaky(s, t, cancel):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError(errno.ENOSPC, "No space left on device")
        real(s, t, cancel)
    monkeypatch.setattr(staging_io, "_copy_file_in_chunks", flaky)
    plain = dataclasses.replace(_spec(copy_reason="modifies_inputs"), staged_input_indexes=(0, 1))
    other = _file(tmp_path / "data" / "x.mzML")
    with pytest.raises(staging.StagingNoSpace):
        _prepare_inputs(plain, (_inp(other), _inp(d)), out)
    assert [p for p in out.iterdir() if p.name != ".run"] == [], "the .d half and the earlier copy are both gone"
    assert isinstance(sh.Error(), Exception)


def test_b4_eio_cleans_up_too_and_is_not_called_no_space(tmp_path, ws, monkeypatch):
    src = _file(tmp_path / "data" / "s.mzML")

    def eio(s, t, cancel):
        Path(t).write_text("half")
        raise OSError(errno.EIO, "I/O error")
    monkeypatch.setattr(staging_io, "_copy_file_in_chunks", eio)
    out = tmp_path / "node"
    out.mkdir()
    with pytest.raises(OSError) as ei:
        _prepare_inputs(_spec(copy_reason="modifies_inputs"), (_inp(src),), out)
    assert not isinstance(ei.value, staging.StagingNoSpace) and ei.value.errno == errno.EIO
    assert [p for p in out.iterdir() if p.name != ".run"] == []


def test_b5_readonly_fallback_copy_asks_the_disk(tmp_path, ws, monkeypatch):
    src = _file(tmp_path / "data" / "s.mzML", "x" * 100)
    monkeypatch.setattr(staging.shutil, "disk_usage", lambda p: _Usage(10**9, 10**9, 10))
    real = os.access
    monkeypatch.setattr(staging_io.os, "access", lambda p, m, **k: False if m == os.W_OK and
                        os.fspath(p) == str(src.parent) else real(p, m, **k))
    spec = _spec()
    out = tmp_path / "node"
    out.mkdir()
    with pytest.raises(staging.StagingNoSpace):
        _prepare_inputs(spec, (_inp(src),), out)
    assert [p for p in out.iterdir() if p.name != ".run"] == []


def test_b6_the_estimate_follows_links_like_copytree(tmp_path):
    real = _file(tmp_path / "big" / "payload.bin", "x" * 5000)
    d = tmp_path / "run.d"
    d.mkdir()
    os.symlink(real, d / "analysis.tdf_bin")
    os.symlink(real.parent, d / "dirlink")
    assert staging.tree_bytes(d) >= 10000
    assert staging.tree_bytes(d / "analysis.tdf_bin") == 5000


def test_small_space_errors_from_builders_are_no_space_not_execution_error(tmp_path, ws, monkeypatch):
    src = _file(tmp_path / "in" / "s.mzML")

    def build(p, ins, output_root):
        raise staging.StagingNoSpace("builder copy did not fit")
    spec = dataclasses.replace(_spec(), build_command=build)
    res = asyncio.run(run_tool_process(spec, (_inp(src),), tmp_path / "out",
                                       {"binary_path": sys.executable, "run_id": "t"},
                                       ToolServiceConfig(heartbeat_interval=0.05, log_flush_interval=0.05,
                                                         kill_grace_seconds=1.0)))
    assert res.error_code == "STAGING_NO_SPACE"
