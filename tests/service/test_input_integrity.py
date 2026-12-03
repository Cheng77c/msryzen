"""P5-S2: every run's inputs are compared before and after (DEC-127 §2, DESIGN §3).

One case per cell of /share/jubao/c2-logs/exec/phase5/s2/TABLE.txt (the numbers in the
names). The fake tools run for real through `run_tool_process`; the machine runs the tests
as root, so read-only bits stop nothing and the comparison is the only defence (R2).
"""
from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import signal
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest

from topdown_agent.runtime.models import InputSpec, InputType
from topdown_agent.service import input_integrity, tool_settings
from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.runner import run_tool_process
from topdown_agent.service.specs import ToolSpec

_CFG = ToolServiceConfig(heartbeat_interval=0.05, log_flush_interval=0.05, kill_grace_seconds=1.0)


def _spec(code: str = "pass", *, origin: str = "builtin", **kw) -> ToolSpec:
    """A tool that runs ``code`` with its (staged) inputs as sys.argv[1:]. In-tree: the link tier."""
    def build(p, ins, output_root):
        return [sys.executable, "-c", code, *map(str, ins)]
    return ToolSpec(
        name="msconvert",  # type: ignore[arg-type]
        default_binary="python", version="t", supported_input_extensions=(),
        param_defs={}, expected_output_patterns=(),
        build_command=build,
            hooks={"parse_progress": lambda *a, **k: None, "validate_inputs": lambda *a: None},
            staged_input_indexes=(0,), origin=origin, **kw,
    )


def _inp(path: Path) -> InputSpec:
    return InputSpec(path=str(path), input_type=InputType.PRIMARY, name=path.name)


def _file(path: Path, text: str = "spectra") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


@pytest.fixture
def ws(tmp_path, monkeypatch):
    root = tmp_path / "ws"
    root.mkdir()
    monkeypatch.setenv("STUDIO_WORKSPACE", str(root))
    return root


def _run(spec, inputs, out: Path, run_id: str = "r1", cancel=None):
    return asyncio.run(run_tool_process(
        spec, tuple(_inp(p) for p in inputs), out,
        {"binary_path": sys.executable, "run_id": run_id}, _CFG, cancel_requested=cancel))


def _ident(p: Path):
    st = p.stat()
    return (p.read_bytes(), st.st_ino, st.st_mtime_ns, stat.S_IMODE(st.st_mode))


def _node_dir(base: Path, product: str = "a.pepXML") -> Path:
    """An upstream node's directory: a finished run left its result record in .run/."""
    d = base / "group" / "search"
    _file(d / product, "products")
    (d / ".run").mkdir(parents=True, exist_ok=True)
    (d / ".run" / "result-up1.json").write_text("{}")
    return d


_APPEND = "import sys; open(sys.argv[1], 'a').write('X')"


# ---- 1: an untouched input leaves no trace -------------------------------------------

def test_1_untouched_inputs_complete_and_compare_ok(tmp_path, ws):
    src = _file(tmp_path / "data" / "s1.mzML")
    before = _ident(src)
    r = _run(_spec("import sys; open(sys.argv[1]).read()"), [src], tmp_path / "out")
    assert r.status == "completed", r.error_message
    assert r.metadata["input_integrity"]["compare"] == "ok"
    assert _ident(src) == before


# ---- 2-4, 13: the user's data rewritten through a link -------------------------------

def test_2_rewriting_user_data_fails_names_the_file(tmp_path, ws):
    src = _file(tmp_path / "data" / "s1.mzML")
    spec = _spec(_APPEND)
    r = _run(spec, [src], tmp_path / "out")
    assert (r.status, r.error_code) == ("failed", "INPUT_MODIFIED_USER")
    assert "s1.mzML" in r.error_message and "建议从备份恢复" in r.error_message
    assert "7 字节" in r.error_message and "8 字节" in r.error_message, r.error_message
    (change,) = r.metadata["input_integrity"]["changed"]
    assert change["origin"] == "user" and change["before"]["size"] == 7 and change["after"]["size"] == 8


def test_3_same_size_new_content_is_caught(tmp_path, ws):
    src = _file(tmp_path / "data" / "s1.mzML", "aaaa")
    code = "import sys; f=open(sys.argv[1], 'r+'); f.write('bbbb'); f.close()"
    r = _run(_spec(code), [src], tmp_path / "out")
    assert r.error_code == "INPUT_MODIFIED_USER"
    assert src.read_text() == "bbbb"     # a link cannot undo it (DEC-127 residual risk)


def test_4_replaced_by_rename_with_size_and_mtime_restored_is_caught_by_the_file_id(tmp_path, ws):
    src = _file(tmp_path / "data" / "s1.mzML", "aaaa")
    code = ("import os, sys; p = os.path.realpath(sys.argv[1]); st = os.stat(p); "
            "open(p + '.new', 'w').write('bbbb'); os.utime(p + '.new', ns=(st.st_atime_ns, st.st_mtime_ns)); "
            "os.replace(p + '.new', p)")
    r = _run(_spec(code), [src], tmp_path / "out")
    assert r.error_code == "INPUT_MODIFIED_USER", r.error_message
    (change,) = r.metadata["input_integrity"]["changed"]
    assert change["before"]["size"] == change["after"]["size"]
    assert change["before"]["mtime_ns"] == change["after"]["mtime_ns"]
    assert change["before"]["file_id"] != change["after"]["file_id"]


def test_6_a_file_added_inside_an_input_directory_is_caught(tmp_path, ws):
    d = tmp_path / "data" / "run.d"
    _file(d / "analysis.tdf")
    code = "import os, sys; open(os.path.join(sys.argv[1], 'extra.idx'), 'w').write('i')"
    r = _run(_spec(code), [d], tmp_path / "out")
    assert r.error_code == "INPUT_MODIFIED_USER", r.error_message
    assert "run.d" in r.error_message


def test_13_a_bundled_tool_is_compared_too(tmp_path, ws):
    src = _file(tmp_path / "data" / "s1.mzML")
    r = _run(_spec(_APPEND), [src], tmp_path / "out")
    assert r.error_code == "INPUT_MODIFIED_USER"


def test_2_an_input_given_through_a_symlink_compares_the_real_file(tmp_path, ws):
    real = _file(tmp_path / "data" / "s1.mzML")
    exposed = tmp_path / "workspace" / "s1.mzML"
    exposed.parent.mkdir()
    exposed.symlink_to(real)
    r = _run(_spec(_APPEND), [exposed], tmp_path / "out")
    assert r.error_code == "INPUT_MODIFIED_USER"


def test_2_an_input_left_at_its_original_path_is_compared_too(tmp_path, ws):
    """Link tier: only staged_input_indexes are staged, the rest go to the tool as given."""
    first = _file(tmp_path / "data" / "s1.mzML")
    second = _file(tmp_path / "data" / "db.fasta", ">p\nPEPTIDE\n")
    code = "import sys; open(sys.argv[2], 'a').write('X')"
    r = asyncio.run(run_tool_process(
        _spec(code), (_inp(first), _inp(second)), tmp_path / "out",
        {"binary_path": sys.executable, "run_id": "r1"}, _CFG))
    assert r.error_code == "INPUT_MODIFIED_USER"
    assert "db.fasta" in r.error_message


# ---- 7: an upstream product rewritten -------------------------------------------------

def test_7_rewriting_an_upstream_product_is_input_modified_with_its_node_dir(tmp_path, ws):
    up = _node_dir(tmp_path)
    product = up / "a.pepXML"
    r = _run(_spec(_APPEND), [product], tmp_path / "group" / "validate")
    assert (r.status, r.error_code) == ("failed", "INPUT_MODIFIED")
    (change,) = r.metadata["input_integrity"]["changed"]
    assert change["origin"] == "upstream"
    assert change["node_dir"] == os.path.realpath(up)


def test_7_a_product_directory_is_upstream_too(tmp_path, ws):
    up = _node_dir(tmp_path)
    pd = up / "html"
    _file(pd / "index.html")
    code = "import os, sys; open(os.path.join(sys.argv[1], 'x.js'), 'w').write('j')"
    r = _run(_spec(code), [pd], tmp_path / "group" / "next")
    assert r.error_code == "INPUT_MODIFIED"


def test_i_source_node_id_alone_does_not_make_user_data_upstream(tmp_path, ws):
    """dag_runner tags every input of a step that has a parent with source_node_id."""
    src = _file(tmp_path / "data" / "s1.mzML")
    spec_in = InputSpec(path=str(src), input_type=InputType.PRIMARY, name="s1.mzML",
                        source_node_id="node-parent")
    r = asyncio.run(run_tool_process(_spec(_APPEND), (spec_in,), tmp_path / "out",
                                     {"binary_path": sys.executable, "run_id": "r1"}, _CFG))
    assert r.error_code == "INPUT_MODIFIED_USER"


# ---- 8, 9: what cannot be confirmed fails ---------------------------------------------

def test_8_a_source_deleted_during_the_run_is_unconfirmed(tmp_path, ws):
    up = _node_dir(tmp_path)
    code = "import os, sys; os.unlink(os.path.realpath(sys.argv[1]))"
    r = _run(_spec(code), [up / "a.pepXML"], tmp_path / "group" / "next")
    assert (r.status, r.error_code) == ("failed", "INPUT_UNCONFIRMED"), r.error_message
    (item,) = r.metadata["input_integrity"]["unconfirmed"]
    assert item["origin"] == "upstream" and item["node_dir"] == os.path.realpath(up)


def test_9_a_source_that_can_no_longer_be_read_is_unconfirmed(tmp_path, ws, monkeypatch):
    src = _file(tmp_path / "data" / "s1.mzML")
    flag = tmp_path / "ran"
    real_stat = input_integrity._stat

    def stat_(p, *a, **k):
        if flag.exists() and os.path.realpath(p) == os.path.realpath(src):
            raise PermissionError(13, "Permission denied", str(p))
        return real_stat(p, *a, **k)
    monkeypatch.setattr(input_integrity, "_stat", stat_)
    code = f"open({str(flag)!r}, 'w').write('1')"
    r = _run(_spec(code), [src], tmp_path / "out")
    assert r.error_code == "INPUT_UNCONFIRMED", r.error_message
    assert "s1.mzML" in r.error_message


def test_17_an_input_that_never_existed_is_not_compared(tmp_path, ws):
    first = _file(tmp_path / "data" / "s1.mzML")
    ghost = tmp_path / "data" / "never.txt"
    r = asyncio.run(run_tool_process(
        _spec("pass"), (_inp(first), _inp(ghost)), tmp_path / "out",
        {"binary_path": sys.executable, "run_id": "r1"}, _CFG))
    assert r.status == "completed", r.error_message


# ---- 10, 11: failed and cancelled runs are compared too --------------------------------

def test_10_a_failing_tool_that_rewrote_its_input_reports_the_rewrite_first(tmp_path, ws):
    src = _file(tmp_path / "data" / "s1.mzML")
    code = _APPEND + "; sys.exit(3)"
    r = _run(_spec(code), [src], tmp_path / "out")
    assert (r.status, r.error_code) == ("failed", "INPUT_MODIFIED_USER")
    assert "3" in r.error_message            # the tool's own failure is still said


def test_11_a_cancelled_run_keeps_its_status_and_reports_changes(tmp_path, ws):
    src = _file(tmp_path / "data" / "s1.mzML")
    flag = tmp_path / "wrote"
    code = _APPEND + f"; open({str(flag)!r}, 'w').write('1'); import time; time.sleep(30)"

    async def go():
        cancel = asyncio.Event()

        async def trip():
            while not flag.exists():
                await asyncio.sleep(0.05)
            cancel.set()
        t = asyncio.create_task(trip())
        r = await run_tool_process(_spec(code), (_inp(src),), tmp_path / "out",
                                   {"binary_path": sys.executable, "run_id": "r1"}, _CFG,
                                   cancel_requested=cancel)
        await t
        return r
    r = asyncio.run(go())
    assert r.status == "cancelled"
    assert r.metadata["input_integrity"]["changed"]


# ---- 12: the copy mode: a rewritten copy completes and is recorded ----------------------

def test_12_a_tool_that_rewrites_its_copy_completes_and_reports_copies_changed(tmp_path, ws):
    src = _file(tmp_path / "data" / "s1.mzML")
    spec = _spec(_APPEND, copy_reason="modifies_inputs")
    before = _ident(src)
    r = _run(spec, [src], tmp_path / "out")
    assert r.status == "completed", r.error_message
    assert _ident(src) == before
    assert r.metadata["input_integrity"]["compare"] == "ok"
    assert r.metadata["input_integrity"]["copies_changed"] == ["s1.mzML"]


# ---- 16: a runner killed half-way leaves the sources as they were ---------------------

_CHILD = r"""
import asyncio, sys
from pathlib import Path
from topdown_agent.runtime.models import InputSpec, InputType
from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.runner import run_tool_process
from topdown_agent.service.specs import ToolSpec
src, out, flag = map(Path, sys.argv[1:4])
code = "import sys, time; open(%r, 'w').write('1'); time.sleep(5)" % str(flag)
spec = ToolSpec(name="msconvert", default_binary="python", version="t", supported_input_extensions=(),
    param_defs={}, expected_output_patterns=(), build_command=lambda p, i, o: [sys.executable, "-c", code],
    hooks={"parse_progress": lambda *a, **k: None, "validate_inputs": lambda *a: None}, staged_input_indexes=(0,),
    origin="builtin", copy_reason=sys.argv[4] or None)
asyncio.run(run_tool_process(spec, (InputSpec(path=str(src), input_type=InputType.PRIMARY, name=src.name),),
    out, {"binary_path": sys.executable, "run_id": "crash"},
    ToolServiceConfig(heartbeat_interval=0.05, log_flush_interval=0.05, kill_grace_seconds=1.0)))
"""


@pytest.mark.parametrize("tier", ["", "modifies_inputs"])
def test_16_a_runner_killed_mid_run_leaves_the_sources_untouched(tmp_path, ws, tier):
    up = _node_dir(tmp_path)
    sources = [up / "a.pepXML"]
    before = [_ident(p) for p in sources]
    flag = tmp_path / "started"
    child = subprocess.Popen(
        [sys.executable, "-c", _CHILD, str(sources[0]), str(tmp_path / "group" / "next"), str(flag), tier],
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2])},
        start_new_session=True)
    try:
        deadline = time.monotonic() + 60
        while not flag.exists() and child.poll() is None and time.monotonic() < deadline:
            time.sleep(0.05)
        assert flag.exists(), "the tool never started"
        # Only our own child, never anything else (CONSTRAINTS §5).
        assert child.pid > 1 and child.pid != os.getpid() and os.getpgid(child.pid) != os.getpgrp()
        os.kill(child.pid, signal.SIGKILL)
        child.wait(10)
    finally:
        if child.poll() is None:
            os.kill(child.pid, signal.SIGKILL)
            child.wait(10)
    time.sleep(5.5)          # the orphaned tool ends by itself
    assert [_ident(p) for p in sources] == before


# ---- read-only hardening (DEC-128 supplement two; switch off by default) -------------

def _settings(ws: Path, **kw) -> None:
    d = ws / tool_settings.REGISTRY_DIRNAME
    d.mkdir(parents=True, exist_ok=True)
    (d / tool_settings.SETTINGS_FILE).write_text(json.dumps(kw))


def _producer(**kw) -> ToolSpec:
    def build(p, ins, output_root):
        return [sys.executable, "-c", f"open({str(output_root / 'out.tsv')!r}, 'w').write('r')"]
    return dataclasses.replace(_spec(**kw), build_command=build, expected_output_patterns=("*.tsv",))


def test_r1_switch_off_leaves_products_writable(tmp_path, ws, monkeypatch):
    monkeypatch.setattr(input_integrity, "_is_root", lambda: False)
    src = _file(tmp_path / "data" / "s1.mzML")
    r = _run(_producer(), [src], tmp_path / "out")
    assert r.status == "completed", r.error_message
    assert os.stat(tmp_path / "out" / "out.tsv").st_mode & stat.S_IWUSR
    assert r.metadata["execution"].get("readonly") is None


def test_r2_switch_on_makes_products_read_only_and_a_rerun_releases_them(tmp_path, ws, monkeypatch):
    monkeypatch.setattr(input_integrity, "_is_root", lambda: False)
    _settings(ws, readonly_products=True)
    src = _file(tmp_path / "data" / "s1.mzML")
    src_mode = stat.S_IMODE(src.stat().st_mode)
    out = tmp_path / "out"
    r = _run(_producer(), [src], out)
    assert r.status == "completed", r.error_message
    product = out / "out.tsv"
    assert not os.stat(product).st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)
    assert r.metadata["execution"]["readonly"] is True
    assert stat.S_IMODE(src.stat().st_mode) == src_mode          # R-6: never the user's data
    # R-5: the same node directory runs again: what was made read-only is released first
    seen = []

    def build(p, ins, output_root):
        seen.append(bool(os.stat(output_root / "out.tsv").st_mode & stat.S_IWUSR))
        return [sys.executable, "-c", f"open({str(output_root / 'out.tsv')!r}, 'w').write('r2')"]
    r2 = _run(dataclasses.replace(_producer(), build_command=build), [src], out, run_id="r2")
    assert seen == [True]
    assert r2.status == "completed", r2.error_message
    assert not os.stat(product).st_mode & stat.S_IWUSR


def test_r3_under_root_hardening_is_skipped_and_recorded(tmp_path, ws, monkeypatch):
    monkeypatch.setattr(input_integrity, "_is_root", lambda: True)
    _settings(ws, readonly_products=True)
    src = _file(tmp_path / "data" / "s1.mzML")
    r = _run(_producer(), [src], tmp_path / "out")
    assert r.status == "completed", r.error_message
    assert r.metadata["execution"]["readonly"] is False
    assert os.stat(tmp_path / "out" / "out.tsv").st_mode & stat.S_IWUSR


def test_r2b_local_registry_root_readonly_products_hardens_products(tmp_path, ws, monkeypatch):
    monkeypatch.setattr(input_integrity, "_is_root", lambda: False)
    local_root = tmp_path / "local_ws" / tool_settings.REGISTRY_DIRNAME
    local_root.mkdir(parents=True)
    (local_root / tool_settings.SETTINGS_FILE).write_text(
        json.dumps({"schema_version": 1, "readonly_products": True}), encoding="utf-8",
    )
    src = _file(tmp_path / "data" / "s1.mzML")
    out = tmp_path / "out"
    spec = dataclasses.replace(_producer(), registry_root=str(local_root))
    r = _run(spec, [src], out)
    assert r.status == "completed", r.error_message
    assert r.metadata["execution"].get("readonly") is True
    assert not (os.stat(out / "out.tsv").st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def test_r4_shared_inodes_and_links_are_never_made_read_only(tmp_path, monkeypatch):
    monkeypatch.setattr(input_integrity, "_is_root", lambda: False)
    out = tmp_path / "out"
    user = _file(tmp_path / "data" / "raw.mzML")
    out.mkdir()
    os.link(user, out / "raw.mzML")
    (out / "link.tsv").symlink_to(_file(tmp_path / "data" / "other.tsv"))
    mine = _file(out / "mine.tsv")
    modes = {p: stat.S_IMODE(os.lstat(p).st_mode) for p in (user, tmp_path / "data" / "other.tsv")}
    done = input_integrity.harden_products(out, [out / "raw.mzML", out / "link.tsv", mine, user], "r1")
    assert done is True
    assert {p: stat.S_IMODE(os.lstat(p).st_mode) for p in modes} == modes
    assert not mine.stat().st_mode & stat.S_IWUSR


def test_settings_readonly_products_must_be_a_boolean(ws):
    _settings(ws, readonly_products="yes")
    assert tool_settings.problem() is not None


def test_an_input_directory_holding_the_runs_own_output_directory_is_not_a_false_alarm(tmp_path, ws):
    """The products land under the input directory: that part is the run's own, not a change."""
    d = tmp_path / "project"
    _file(d / "raw" / "s1.mzML")
    r = _run(_producer(), [d], d / "jobs" / "node1")
    assert r.status == "completed", r.error_message
    assert r.metadata["input_integrity"]["compare"] == "ok"


def test_a_source_inside_the_runs_own_directory_is_the_tools_to_write(tmp_path, ws):
    out = tmp_path / "out"
    own = _file(out / "previous.tsv")
    r = asyncio.run(run_tool_process(
        dataclasses.replace(_spec(_APPEND), staged_input_indexes=()), (_inp(own),), out,
        {"binary_path": sys.executable, "run_id": "r1"}, _CFG))
    assert r.status == "completed", r.error_message


# ---- review fix 2 (REVIEW-A/B P2): a copy of a read-only product is writable ----------

@pytest.mark.parametrize("cow", [False, True])
def test_the_copy_of_a_read_only_upstream_product_is_writable(tmp_path, ws, monkeypatch, cow):
    """The read-only layer hardens products (0444); copystat must not carry that onto the copy a
    copy-tier tool gets, or the tool cannot write it. Checked by mode: root writes regardless."""
    if cow:
        from topdown_agent.platform_layer import fs

        def fake_clone(src, dst):
            with open(src, "rb") as a, open(dst, "xb") as b:
                b.write(a.read())
            return True
        monkeypatch.setattr(fs, "clone_file", fake_clone)
    up = _node_dir(tmp_path)
    product = up / "a.pepXML"
    os.chmod(product, 0o444)
    seen = tmp_path / "mode"
    code = f"import os, sys; open({str(seen)!r}, 'w').write(str(os.stat(sys.argv[1]).st_mode))"
    r = _run(_spec(code, copy_reason="modifies_inputs"), [product], tmp_path / "group" / "next")
    assert r.status == "completed", r.error_message
    assert int(seen.read_text()) & stat.S_IWUSR, oct(int(seen.read_text()))
    assert stat.S_IMODE(product.stat().st_mode) == 0o444           # the product itself stays read-only
