"""Security tests for host-side reads/writes on execution output directories and symlinks."""
from __future__ import annotations

import errno
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.helpers.state import make_thread_store, seed_thread, state_env
from tests.helpers.user_pack import write_pack_from_legacy
from topdown_agent.platform_layer import supervisor
from topdown_agent.runtime.models import InputSpec, InputType
from topdown_agent.service import (
    ToolService,
    beneath_io,
    failure_words,
    observation,
    registry,
    runner,
    stepplan,
    tool_settings,
    toolsandbox,
    toolsandbox_host,
    user_packs,
)
from topdown_agent.service.execution import engine
from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.packs.schema import PackMeta
from topdown_agent.service.specs import InputRole, OutputDecl, ToolSpec
from topdown_agent.service.toolsandbox_mounts import ProgramLocationRefused

needs_bwrap = pytest.mark.skipif(not toolsandbox.available(), reason="bubblewrap not installed")
_LEAKED = ("SECRET_HIST_LINE", "SECRET_API_KEY", "OTHER_SESS", ".bash_history", "api.key", "theirs")


def _setup_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    state, sessions, home = state_env(monkeypatch, tmp_path), tmp_path / "sessions", tmp_path / "home"
    mine, theirs = sessions / "mine", sessions / "theirs"
    for d in (mine, theirs, home, state / "secrets" / "models"):
        d.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("STUDIO_THREAD_WORKSPACE_ROOT", str(sessions))
    monkeypatch.delenv("STUDIO_TOOL_SANDBOX_DISABLED", raising=False)
    (home / ".bash_history").write_text("SECRET_HIST_LINE\n", encoding="utf-8")
    (state / "secrets" / "models" / "api.key").write_text("SECRET_API_KEY\n", encoding="utf-8")
    (theirs / "secret.tsv").write_text("col1\tcol2\nOTHER_SESS\tval\n", encoding="utf-8")
    return {"state": state, "sessions": sessions, "mine": mine, "theirs": theirs, "home": home}


def _write_user_pack(name: str, script_body: str, *, required_out: str | None = None) -> tuple[Path, Path]:
    outputs = [{"pattern": required_out, "type": "tsv", "required": True}] if required_out else []
    pack_dir = write_pack_from_legacy(tool_settings.user_packs_dir(), {
        "schema_version": 1, "name": name, "version": "1", "label": name, "summary": "probe",
        "family": ["utility"], "default_binary": "bin/tool", "supported_input_extensions": [".txt"],
        "expected_output_patterns": [required_out] if required_out else [], "outputs": outputs,
        "params": [{"name": "threads", "type": "int", "default": 1, "primary": True, "description": "t"}],
        "command": {"param_style": "openms", "inputs": [{"role": "input", "flag": "-in", "extensions": [".txt"]}],
                    "output": {"flag": "-out", "name": required_out or "out.tsv"}},
    })
    exe = pack_dir / "tools" / name / "bin" / "tool"
    exe.parent.mkdir(parents=True, exist_ok=True)
    exe.write_text(script_body, encoding="utf-8")
    exe.chmod(0o755)
    return pack_dir, exe


def _spec(
    name: str = "msconvert", exe: Path | str = sys.executable, *, outputs: tuple[OutputDecl, ...] = (),
    failure_sources: tuple[str, ...] = (), inputs: tuple[InputRole, ...] = (), staged: tuple[int, ...] = (),
    exts: tuple[str, ...] = (), origin: str = "builtin", build_command=None,
    pack: PackMeta | None = None,
) -> ToolSpec:
    return ToolSpec(
        name=name, default_binary=str(exe), version="1", supported_input_extensions=exts, param_defs={},
        expected_output_patterns=tuple(o.pattern for o in outputs), outputs=outputs,
        failure_sources=failure_sources, inputs=inputs, staged_input_indexes=staged, origin=origin,
        build_command=build_command or (lambda _p, _i, _o: [sys.executable, "-c", "print('hi')"]),
        pack=pack,
    )


def _user_spec(name: str, exe: Path, **kw) -> ToolSpec:
    pack_dir = exe.parents[3]
    pack = PackMeta(
        suite_id=name, suite_version=pack_dir.name, pack_rev=1, pack_schema=1,
        pack_key=f"{name}@{pack_dir.name}", suite_dir=pack_dir, tool_dir=pack_dir / "tools" / name,
        suite={}, meta={},
    )
    return _spec(name, exe, exts=kw.pop("exts", (".txt",)), origin="user",
                 build_command=lambda _p, _i, _o: [str(exe)], pack=pack, **kw)


def _cfg() -> ToolServiceConfig:
    return ToolServiceConfig(heartbeat_interval=0.05, log_flush_interval=0.05, kill_grace_seconds=1.0)


def _pm(exe: Path | str, ws: Path, rid: str = "r1") -> dict[str, str]:
    return {"binary_path": str(exe), "run_id": rid, "_workspace_root": str(ws)}


@needs_bwrap
@pytest.mark.asyncio
async def test_sandboxed_tool_failure_sources_symlink_escape_is_blocked_and_unlinked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = _setup_env(tmp_path, monkeypatch)
    mine, home, state, theirs = p["mine"], p["home"], p["state"], p["theirs"]
    hist, key, other = home / ".bash_history", state / "secrets" / "models" / "api.key", theirs / "secret.tsv"
    script = (
        "#!/bin/sh\nmkdir -p combined/proc\n"
        f'ln -s "{hist}" combined/proc/a_hist.error.txt\nln -s "{key}" combined/proc/b_key.error.txt\n'
        f'ln -s "{other}" combined/proc/c_other.error.txt\n'
        f'ln -s "{home / "missing_secret.error.txt"}" combined/proc/d_dangling.error.txt\nexit 1\n'
    )
    pack_dir, exe = _write_user_pack("fail-link-pack", script)
    spec = _user_spec("fail-link-pack", exe, failure_sources=("combined/proc/*.error.txt",))
    out = mine / ".msryzen" / "runs" / "r-fail-link"
    res = await runner.run_tool_process(spec, (), out, _pm(exe, mine, "r-fail-link"), _cfg(), extra_ro=(str(pack_dir),))
    assert res.status == "failed" and "symlink" in (res.error_message or "").lower()
    blob = json.dumps({"err": res.error_message, "meta": res.metadata}, default=str)
    assert all(s not in blob for s in (*_LEAKED, "missing_secret.error.txt"))
    assert not any(os.path.lexists(out / "combined" / "proc" / f"{n}.error.txt")
                   for n in ("a_hist", "b_key", "c_other", "d_dangling"))


def test_failure_words_direct_refuses_escaping_symlinks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = _setup_env(tmp_path, monkeypatch)
    out = p["mine"] / ".msryzen" / "runs" / "fw-direct"
    (proc := out / "combined" / "proc").mkdir(parents=True)
    for n, t in (("hist", p["home"] / ".bash_history"), ("key", p["state"] / "secrets" / "models" / "api.key"),
                 ("other", p["theirs"] / "secret.tsv")):
        (proc / f"{n}.error.txt").symlink_to(t)
    spec = _spec("fw", "/bin/true", failure_sources=("combined/proc/*.error.txt",), build_command=lambda *_a: [])
    assert failure_words.from_sources(["combined/proc/*.error.txt"], out) == []
    words = failure_words.tool_words(spec, out, ["ERROR: tool failed"])
    assert "ERROR: tool failed" in words and all(s not in words for s in _LEAKED[:3])


@needs_bwrap
@pytest.mark.asyncio
async def test_sandboxed_tool_observation_symlink_escape_is_blocked_and_unlinked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = _setup_env(tmp_path, monkeypatch)
    mine, home, state, theirs = p["mine"], p["home"], p["state"], p["theirs"]
    hist, key, other = home / ".bash_history", state / "secrets" / "models" / "api.key", theirs / "secret.tsv"
    (inp := mine / "sample.txt").write_text("IN\n", encoding="utf-8")
    script = (f'#!/bin/sh\nln -s "{hist}" out.tsv\nln -s "{key}" stray_key.tsv\n'
              f'ln -s "{other}" stray_other.tsv\nexit 0\n')
    pack_dir, _ = _write_user_pack("obs-link-pack", script, required_out="out.tsv")
    assert user_packs.inspect(str(pack_dir), registry.default_locator, allow_replace=True).report["ok"] is True
    out = mine / ".msryzen" / "runs" / "r-obs-link"
    res = await (await ToolService(_cfg()).submit(
        "obs-link-pack", [InputSpec(path=str(inp), input_type=InputType.PRIMARY, name=inp.name)],
        str(out), {}, workspace=mine)).wait()
    assert res.status == "failed"
    blob = json.dumps({"err": res.error_message, "meta": res.metadata}, default=str)
    assert all(s not in blob for s in _LEAKED)
    assert not any(os.path.lexists(out / n) for n in ("out.tsv", "stray_key.tsv", "stray_other.tsv"))
    pack2, exe2 = _write_user_pack("obs-stray-pack", f'#!/bin/sh\nln -s "{hist}" stray.tsv\nexit 0\n')
    out2 = mine / ".msryzen" / "runs" / "r-obs-stray"
    res2 = await runner.run_tool_process(
        _user_spec("obs-stray-pack", exe2), (), out2, _pm(exe2, mine, "r-obs-stray"), _cfg(), extra_ro=(str(pack2),))
    assert res2.status == "failed" and res2.error_code == "TOOL_LOCATION_REFUSED"
    assert not os.path.lexists(out2 / "stray.tsv")


def test_observation_collect_direct_refuses_escaping_symlinks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = _setup_env(tmp_path, monkeypatch)
    (out := p["mine"] / ".msryzen" / "runs" / "obs-direct").mkdir(parents=True)
    (leak_out := out / "leak.tsv").symlink_to(p["theirs"] / "secret.tsv")
    (out / "unclaimed.txt").symlink_to(p["state"] / "secrets" / "models" / "api.key")
    (leak_log := out / "t_stdout.log").symlink_to(p["home"] / ".bash_history")
    obs = observation.collect(tool="t", status="completed", exit_code=0, elapsed_seconds=1.0,
                              output_files=(str(leak_out),), output_root=out, log_file=leak_log,
                              runtime_params={"_workspace_root": str(p["mine"])})
    blob = json.dumps(obs, default=str)
    assert obs["outputs"][0]["exists"] is False and all(s not in blob for s in (*_LEAKED[:3], "col1"))


@needs_bwrap
@pytest.mark.asyncio
async def test_output_symlinks_within_output_or_workspace_and_staged_inputs_succeed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    mine = _setup_env(tmp_path, monkeypatch)["mine"]
    (mine / "ws_data.tsv").write_text("h\tv\n1\t2\n", encoding="utf-8")
    (plat_in := tmp_path / "platform" / "plat.txt").parent.mkdir()
    plat_in.write_text("PLAT_IN\n", encoding="utf-8")
    monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([str(plat_in.parent)]))
    head = "#!/bin/sh\ntest -L plat.txt || exit 2\nprintf 'a\\tb\\n1\\t2\\n' > real.tsv\nln -s real.tsv out_link.tsv\n"
    for name, body, expect_ok in (
        ("ok-link-pack", f'{head}ln -s "{mine / "ws_data.tsv"}" ws_link.tsv\nexit 0\n', False),
        ("ok-intra-pack", f"{head}exit 0\n", True),
    ):
        pack_dir, exe = _write_user_pack(name, body, required_out="out_link.tsv")
        spec = _user_spec(name, exe, outputs=(OutputDecl("out_link.tsv", required=True),),
                          inputs=(InputRole(role="data", extensions=(".txt",), place="link"),), staged=(0,))
        out = mine / ".msryzen" / "runs" / f"r-{name}"
        res = await runner.run_tool_process(
            spec, (InputSpec(path=str(plat_in), input_type=InputType.PRIMARY, name=plat_in.name),),
            out, _pm(exe, mine, name), _cfg(), extra_ro=(str(pack_dir),))
        if expect_ok:
            assert res.status == "completed", res.error_message
            assert (out / "out_link.tsv").is_symlink()
        else:
            assert res.status == "failed" and res.error_code == "TOOL_LOCATION_REFUSED"
            assert (out / "out_link.tsv").is_symlink() and not os.path.lexists(out / "ws_link.tsv")


@pytest.mark.asyncio
async def test_seed_meta_and_stdout_log_refuse_target_symlinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = _setup_env(tmp_path, monkeypatch)
    mine, home = p["mine"], p["home"]
    monkeypatch.setenv("STUDIO_TOOL_SANDBOX_DISABLED", "1")
    (victim := home / "victim.txt").write_text("KEEP_ME\n", encoding="utf-8")
    victim_mtime = victim.stat().st_mtime_ns
    ((src_meta := mine / "up_meta") / ".meta").mkdir(parents=True)
    (src_meta / ".meta" / "psm.bin").write_text("OVERWRITE\n", encoding="utf-8")
    ((dst_seed := mine / "dst_seed") / ".meta").mkdir(parents=True)
    (dst_seed / ".meta" / "psm.bin").symlink_to(victim)
    with pytest.raises((ProgramLocationRefused, OSError)):
        stepplan.do_local(stepplan.SeedMeta(str(src_meta), str(dst_seed), workspace_root=str(mine)))
    assert victim.read_text(encoding="utf-8") == "KEEP_ME\n" and victim.stat().st_mtime_ns == victim_mtime
    (out_log := mine / ".msryzen" / "runs" / "log-link").mkdir(parents=True)
    (out_log / "msconvert_stdout.log").symlink_to(victim)
    res_log = await engine.run_step(_spec(), (), out_log, _pm(sys.executable, mine, "log-link"),
                                    _cfg(), {"binary": sys.executable, "inputs": [], "run_id": "log-link"})
    assert res_log.status == "failed" and res_log.error_code == "TOOL_LOCATION_REFUSED"
    assert victim.read_text(encoding="utf-8") == "KEEP_ME\n"


@pytest.mark.asyncio
async def test_run_dir_and_json_symlinks_refused_before_and_after_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = _setup_env(tmp_path, monkeypatch)
    mine, home = p["mine"], p["home"]
    monkeypatch.setenv("STUDIO_TOOL_SANDBOX_DISABLED", "1")
    (victim := home / "victim.json").write_text('{"keep":true}\n', encoding="utf-8")
    victim_mtime = victim.stat().st_mtime_ns
    (victim_run_dir := home / "victim_run").mkdir()
    (victim_run_dir / "result-old.json").write_text('{"keep":true}\n', encoding="utf-8")
    (out_rundir := mine / ".msryzen" / "runs" / "rundir-link").mkdir(parents=True)
    (out_rundir / ".run").symlink_to(victim_run_dir)
    res_rd = await runner.run_tool_process(_spec(), (), out_rundir, _pm(sys.executable, mine, "cur"), _cfg())
    assert res_rd.status == "failed" and res_rd.error_code == "TOOL_LOCATION_REFUSED"
    assert (victim_run_dir / "result-old.json").read_text(encoding="utf-8") == '{"keep":true}\n'
    assert not (victim_run_dir / "env.json").exists()
    for json_name in ("env.json", "result-old.json", "result-cur.json", "manifest-cur.json"):
        ((out_j := mine / ".msryzen" / "runs" / f"j-{json_name}") / ".run").mkdir(parents=True)
        (out_j / ".run" / json_name).symlink_to(victim)
        res_j = await runner.run_tool_process(_spec(), (), out_j, _pm(sys.executable, mine, "cur"), _cfg())
        assert res_j.status == "failed" and res_j.error_code == "TOOL_LOCATION_REFUSED"
        assert victim.read_text(encoding="utf-8") == '{"keep":true}\n' and victim.stat().st_mtime_ns == victim_mtime
    out_rt = mine / ".msryzen" / "runs" / "rt-manifest"
    code = f"import pathlib; pathlib.Path('.run/manifest-cur.json').symlink_to({str(victim)!r})"
    res_rt = await runner.run_tool_process(_spec(build_command=lambda _p, _i, _o: [sys.executable, "-c", code]),
                                           (), out_rt, _pm(sys.executable, mine, "cur"), _cfg())
    assert res_rt.status == "failed" and res_rt.error_code == "TOOL_LOCATION_REFUSED"
    assert not (out_rt / ".run" / "manifest-cur.json").is_symlink()
    assert victim.read_text(encoding="utf-8") == '{"keep":true}\n' and victim.stat().st_mtime_ns == victim_mtime
    ((out_late := mine / ".msryzen" / "runs" / "late-record") / ".run").mkdir(parents=True)
    with pytest.raises(ProgramLocationRefused):
        (out_late / ".run" / "result-cur.json").symlink_to(victim)
        runner._guard_run_record_targets(out_late, "cur", mine)
    assert victim.read_text(encoding="utf-8") == '{"keep":true}\n' and victim.stat().st_mtime_ns == victim_mtime


@pytest.mark.asyncio
async def test_run_dir_host_writes_refuse_tmp_symlink_and_midrun_dir_swap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = _setup_env(tmp_path, monkeypatch)
    mine, home = p["mine"], p["home"]
    monkeypatch.setenv("STUDIO_TOOL_SANDBOX_DISABLED", "1")
    (victim := home / "victim.json").write_text('{"keep":true}\n', encoding="utf-8")
    victim_mtime = victim.stat().st_mtime_ns
    ((out_sup := mine / ".msryzen" / "runs" / "sup-tmp-link") / ".run").mkdir(parents=True)
    (out_sup / ".run" / "proc-sup-0.json.tmp").symlink_to(victim)
    sup = supervisor.Supervisor({"result_path": str(out_sup / ".run" / "proc-sup-0.json"), "status_fd": -1})
    sup.finish("exit", True)
    assert victim.read_text(encoding="utf-8") == '{"keep":true}\n' and victim.stat().st_mtime_ns == victim_mtime
    tmp_code = f"import os; os.symlink({str(victim)!r}, '.run/proc-cur-0.json.tmp')"
    await runner.run_tool_process(
        _spec(build_command=lambda _p, _i, _o: [sys.executable, "-c", tmp_code]), (),
        mine / ".msryzen" / "runs" / "tmp-link", _pm(sys.executable, mine, "cur"), _cfg())
    assert victim.read_text(encoding="utf-8") == '{"keep":true}\n' and victim.stat().st_mtime_ns == victim_mtime
    (victim_run := home / "victim_run").mkdir()
    (victim_run / "keep.txt").write_text("KEEP\n", encoding="utf-8")
    swap_code = ("import os, time\nos.rename('.run', '.run.bak')\n"
                 f"os.symlink({str(victim_run)!r}, '.run')\n"
                 "for i in range(4): print(f'progress {i * 25}%', flush=True); time.sleep(0.05)\n")
    await runner.run_tool_process(
        _spec(build_command=lambda _p, _i, _o: [sys.executable, "-c", swap_code]), (),
        mine / ".msryzen" / "runs" / "midrun-swap", _pm(sys.executable, mine, "swp"), _cfg())
    assert [q.name for q in victim_run.iterdir()] == ["keep.txt"] and (victim_run / "keep.txt").read_text() == "KEEP\n"


@needs_bwrap
@pytest.mark.asyncio
async def test_bwrap_masks_run_dir_against_tmp_symlink_rename_and_tamper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = _setup_env(tmp_path, monkeypatch)
    mine, home = p["mine"], p["home"]
    (victim := home / "victim.json").write_text('{"keep":true}\n', encoding="utf-8")
    victim_mtime = victim.stat().st_mtime_ns
    (victim_run := home / "victim_run").mkdir()
    (victim_run / "keep.txt").write_text("KEEP\n", encoding="utf-8")
    ((out_bw := mine / ".msryzen" / "runs" / "bwrap-run-mask") / ".run").mkdir(parents=True)
    (out_bw / ".run" / "host_only.txt").write_text("SECRET_HOST_MARKER\n", encoding="utf-8")
    argv = toolsandbox.build_argv(["/bin/true"], output_root=out_bw, workspace_root=mine)
    run_dst = str(out_bw / ".run")
    idx = [i for i in range(len(argv) - 2) if argv[i] == "--ro-bind" and argv[i + 2] == run_dst]
    assert len(idx) == 1
    with pytest.raises(ProgramLocationRefused):
        toolsandbox.verify_launch_mounts([*argv[:idx[0]], *argv[idx[0] + 3:]], mounts=((), (), mine))
    script = (
        '#!/bin/sh\necho "RUN_LIST:$(ls -A .run | tr -d \'\\n\')"\n'
        f'ln -s "{victim}" .run/proc-bw-0.json.tmp 2>&1 || echo "TMP_BLOCKED"\n'
        f'mv .run .run.bak 2>&1 && ln -s "{victim_run}" .run 2>&1 || echo "REN_BLOCKED"\n'
        'sleep 0.12\nprintf "a\\t1\\n" > out.tsv\n'
    )
    pack_dir, exe = _write_user_pack("run-mask-probe", script, required_out="out.tsv")
    res = await runner.run_tool_process(
        _user_spec("run-mask-probe", exe, outputs=(OutputDecl(pattern="out.tsv", type="tsv", required=True),)),
        (), out_bw, _pm(exe, mine, "bw"), _cfg(), extra_ro=(str(pack_dir),))
    assert res.status == "completed", res.error_message
    log_text = (out_bw / "run-mask-probe_stdout.log").read_text(encoding="utf-8")
    assert "RUN_LIST:\n" in log_text and "TMP_BLOCKED" in log_text and "REN_BLOCKED" in log_text
    assert (out_bw / ".run" / "host_only.txt").read_text(encoding="utf-8") == "SECRET_HOST_MARKER\n"
    assert victim.read_text(encoding="utf-8") == '{"keep":true}\n' and victim.stat().st_mtime_ns == victim_mtime
    assert [q.name for q in victim_run.iterdir()] == ["keep.txt"]


@pytest.mark.asyncio
async def test_rerun_preserves_shared_registered_and_exec_symlinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = _setup_env(tmp_path, monkeypatch)
    mine, sessions = p["mine"], p["sessions"]
    monkeypatch.setenv("STUDIO_TOOL_SANDBOX_DISABLED", "1")
    for sub in ("baselines", "uploads"):
        (sessions / sub).mkdir(parents=True, exist_ok=True)
    (base_fa := sessions / "baselines" / "base.fa").write_text(">base\nAAAA\n", encoding="utf-8")
    (up_fa := sessions / "uploads" / "up.fa").write_text(">up\nCCCC\n", encoding="utf-8")
    (reg_dir := tmp_path / "ext_reg").mkdir()
    (reg_pin := reg_dir / "db.pin").write_text("REG_PIN\n", encoding="utf-8")
    store = await make_thread_store(tmp_path)
    try:
        await seed_thread(store, "t-rerun-ok", mine)
        await store.add_data_roots("t-rerun-ok", [str(reg_dir.resolve())])
    finally:
        await store.close()
    (exec_prefix_dir := tmp_path / "exec_prefix" / "allow").mkdir(parents=True)
    (exec_prefix_so := exec_prefix_dir / "lib.so").write_text("EXEC_PREFIX_SO\n", encoding="utf-8")
    with tempfile.TemporaryDirectory(dir="/dev/shm", prefix="td-f10-shm-") as shm_tmp:
        (allowed_shm := Path(shm_tmp) / "allow").mkdir()
        (denied_shm := Path(shm_tmp) / "deny").mkdir()
        (shm_so := allowed_shm / "shm.so").write_text("SHM_SO\n", encoding="utf-8")
        (bad_so := denied_shm / "bad.so").write_text("BAD_SO\n", encoding="utf-8")
        monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([str(exec_prefix_dir), str(allowed_shm)]))
        (out_rerun := mine / ".msryzen" / "runs" / "rerun-preserve").mkdir(parents=True)
        links = {out_rerun / f"drop_{k}": v for k, v in (
            ("base.fa", base_fa), ("up.fa", up_fa), ("reg.pin", reg_pin), ("exec.so", exec_prefix_so))}
        for dst, src in links.items():
            dst.symlink_to(src)
        (out_rerun / "dangling.txt").symlink_to(tmp_path / "does_not_exist.txt")
        res = await runner.run_tool_process(_spec(), (), out_rerun, _pm(sys.executable, mine, "rr"), _cfg())
        assert res.status == "failed" and res.error_code == "TOOL_LOCATION_REFUSED" and res.output_files == ()
        assert all(str(t) not in res.error_message for t in (base_fa, up_fa, reg_pin, exec_prefix_so))
        assert not any(os.path.lexists(d) for d in (*links, out_rerun / "dangling.txt"))
        (out_shm := mine / ".msryzen" / "runs" / "sanitize-shm").mkdir(parents=True)
        (out_shm / "drop_shm.so").symlink_to(shm_so)
        assert engine._sanitize_output_symlinks(
            out_shm, workspace_root=mine, allowed_links={}, forbidden_symlinks=frozenset()) == 1
        assert not os.path.lexists(out_shm / "drop_shm.so")
        (out_bad := mine / ".msryzen" / "runs" / "rerun-deny-shm").mkdir(parents=True)
        (out_bad / "bad.so").symlink_to(bad_so)
        res_bad = await runner.run_tool_process(_spec(), (), out_bad, _pm(sys.executable, mine, "rb"), _cfg())
        assert res_bad.status == "failed" and res_bad.error_code == "TOOL_LOCATION_REFUSED"
        assert not os.path.lexists(out_bad / "bad.so")


@pytest.mark.asyncio
async def test_platform_ledger_keeps_staged_reruns_without_keeping_unrecorded_links(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.service import staging as _staging

    p = _setup_env(tmp_path, monkeypatch)
    mine, sessions = p["mine"], p["sessions"]
    monkeypatch.setenv("STUDIO_TOOL_SANDBOX_DISABLED", "1")
    (sessions / "uploads").mkdir(parents=True, exist_ok=True)
    (up_fa := sessions / "uploads" / "up_plat.fa").write_text(">up\nCCCC\n", encoding="utf-8")
    out_plat = mine / ".msryzen" / "runs" / "platform-ledger-rerun"

    def _build_with_links(_p: object, _i: object, o: Path) -> stepplan.StepPlan:
        builtin_db = Path(o) / "db_builtin.fa"
        if builtin_db.is_symlink() or builtin_db.exists():
            _staging.remove_leftover(builtin_db, up_fa, root=Path(o))
        _staging.link_or_copy(up_fa, builtin_db, mode="link")
        return stepplan.StepPlan((stepplan.Link(str(up_fa), str(Path(o) / up_fa.name)),
                                   stepplan.run([sys.executable, "-c", "print('ok')"])))

    spec_staged = _spec(exts=(".fa",), build_command=_build_with_links)
    for rid in ("rp1", "rp2"):
        res = await runner.run_tool_process(spec_staged, (), out_plat, _pm(sys.executable, mine, rid), _cfg())
        assert res.status == "completed", res.error_message
        assert (out_plat / up_fa.name).is_symlink() and (out_plat / "db_builtin.fa").is_symlink()
    ledger = json.loads((out_plat / ".run" / "platform-symlinks.json").read_text(encoding="utf-8"))
    assert ledger["links"][up_fa.name] == str(up_fa) and ledger["links"]["db_builtin.fa"] == str(up_fa)


@pytest.mark.asyncio
async def test_user_pack_stepplan_link_and_stage_preserve_allowed_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = _setup_env(tmp_path, monkeypatch)
    mine, sessions = p["mine"], p["sessions"]
    monkeypatch.setenv("STUDIO_TOOL_SANDBOX_DISABLED", "1")
    (sessions / "baselines").mkdir(parents=True, exist_ok=True)
    (base_fa := sessions / "baselines" / "shared.fa").write_text(">shared\nGGGG\n", encoding="utf-8")
    (reg_dir := tmp_path / "ext_stage").mkdir()
    (reg_pin := reg_dir / "reg.pin").write_text("REG_STAGE\n", encoding="utf-8")
    store = await make_thread_store(tmp_path)
    try:
        await seed_thread(store, "t-stage-ok", mine)
        await store.add_data_roots("t-stage-ok", [str(reg_dir.resolve())])
    finally:
        await store.close()
    with tempfile.TemporaryDirectory(dir="/dev/shm", prefix="td-f10-stg-") as shm_tmp:
        (allowed_shm := Path(shm_tmp) / "allow").mkdir()
        (exec_file := allowed_shm / "db.bin").write_text("SHM_STAGE\n", encoding="utf-8")
        monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([str(allowed_shm)]))
        out_ok = mine / ".msryzen" / "runs" / "user-stage-ok"
        probe_py = (f"#!{sys.executable}\nimport os, pathlib\n"
                    "assert os.path.islink('shared.fa'), 'staged link removed before tool ran'\n"
                    "print('STAGED:' + pathlib.Path('shared.fa').read_text(encoding='utf-8').strip())\n")
        _, exe = _write_user_pack("stage-probe", probe_py)
        plan_spec = _spec(
            "stage-probe", exe, exts=(".fa",), origin="user", staged=(0,),
            inputs=(InputRole(role="db", extensions=(".fa",), place="link"),),
            build_command=lambda _p, _i, o: stepplan.StepPlan((
                stepplan.Link(str(reg_pin), str(Path(o) / "linked_reg.pin")),
                stepplan.Link(str(exec_file), str(Path(o) / "linked_shm.bin")), stepplan.run([str(exe)]))))
        res = await runner.run_tool_process(
            plan_spec, (InputSpec(path=str(base_fa), input_type=InputType.PRIMARY, name="shared.fa"),),
            out_ok, _pm(exe, mine, "st1"), _cfg())
        assert res.status == "completed", res.error_message
        assert "STAGED:>shared" in (out_ok / "stage-probe_stdout.log").read_text(encoding="utf-8")
        assert (out_ok / "linked_reg.pin").is_symlink() and (out_ok / "linked_shm.bin").is_symlink()


@pytest.mark.asyncio
async def test_user_pack_stepplan_link_refuses_escaping_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = _setup_env(tmp_path, monkeypatch)
    mine, home = p["mine"], p["home"]
    monkeypatch.setenv("STUDIO_TOOL_SANDBOX_DISABLED", "1")
    _, exe = _write_user_pack("stage-esc-probe", f"#!{sys.executable}\nprint('should not run')\n")
    out_esc = mine / ".msryzen" / "runs" / "user-stage-esc"
    esc_spec = _spec(
        "stage-esc", exe, origin="user",
        build_command=lambda _p, _i, o: stepplan.StepPlan((
            stepplan.Link(str(home / ".bash_history"), str(Path(o) / "steal.txt")), stepplan.run([str(exe)]))))
    res_esc = await runner.run_tool_process(esc_spec, (), out_esc, _pm(exe, mine, "st2"), _cfg())
    assert res_esc.status == "failed" and res_esc.error_code == "TOOL_LOCATION_REFUSED"
    assert not os.path.lexists(out_esc / "steal.txt")


@pytest.mark.asyncio
async def test_teardown_unlinks_escaping_symlink_inside_chmod_555_subdir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = _setup_env(tmp_path, monkeypatch)
    mine, home = p["mine"], p["home"]
    monkeypatch.setenv("STUDIO_TOOL_SANDBOX_DISABLED", "1")
    out_ro, real_unlink = mine / ".msryzen" / "runs" / "chmod-555", os.unlink

    def _dac_unlink(path: str | os.PathLike[str], *, dir_fd: int | None = None) -> None:
        if (
            dir_fd is None
            and os.fspath(path).endswith("leak.txt")
            and not (os.stat(os.path.dirname(os.fspath(path))).st_mode & 0o200)
        ):
            raise PermissionError(errno.EACCES, "Permission denied", os.fspath(path))
        real_unlink(path, dir_fd=dir_fd)

    monkeypatch.setattr(os, "unlink", _dac_unlink)
    code = (f"import os, pathlib\n(sub := pathlib.Path('ro_sub')).mkdir()\n"
            f"(sub / 'leak.txt').symlink_to({str(home / '.bash_history')!r})\nos.chmod(sub, 0o555)\n")
    try:
        res = await runner.run_tool_process(
            _spec(build_command=lambda _p, _i, _o: [sys.executable, "-c", code]),
            (), out_ro, _pm(sys.executable, mine, "ro1"), _cfg())
        assert res.status == "failed" and res.error_code == "TOOL_LOCATION_REFUSED"
        assert not os.path.lexists(out_ro / "ro_sub" / "leak.txt")
    finally:
        if (out_ro / "ro_sub").exists():
            os.chmod(out_ro / "ro_sub", 0o755)


@needs_bwrap
@pytest.mark.asyncio
async def test_bwrap_teardown_unlinks_escaping_symlink_inside_chmod_555_subdir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = _setup_env(tmp_path, monkeypatch)
    mine, home = p["mine"], p["home"]
    out_ro = mine / ".msryzen" / "runs" / "bwrap-chmod-555"
    pack_dir, exe = _write_user_pack(
        "chmod-probe",
        f'#!/bin/sh\nmkdir -p ro_sub\nln -s "{home / ".bash_history"}" ro_sub/leak.txt\nchmod 555 ro_sub\n')
    try:
        res = await runner.run_tool_process(
            _user_spec("chmod-probe", exe), (), out_ro, _pm(exe, mine, "ro2"), _cfg(), extra_ro=(str(pack_dir),))
        assert res.status == "failed" and res.error_code == "TOOL_LOCATION_REFUSED"
        assert not os.path.lexists(out_ro / "ro_sub" / "leak.txt")
    finally:
        if (out_ro / "ro_sub").exists():
            os.chmod(out_ro / "ro_sub", 0o755)


@needs_bwrap
@pytest.mark.asyncio
async def test_bwrap_teardown_enters_chmod_111_and_000_dirs_and_blocks_run_ledger_tamper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = _setup_env(tmp_path, monkeypatch)
    mine, sessions = p["mine"], p["sessions"]
    (sessions / "uploads").mkdir(parents=True, exist_ok=True)
    (secret := sessions / "uploads" / "secret.txt").write_text("SECRET_DATA", encoding="utf-8")
    out = mine / ".msryzen" / "runs" / "bwrap-111-000"
    script = (
        f'#!/bin/sh\nmkdir -p d111 d000\nln -s "{secret}" d111/leak.txt\nln -s "{secret}" d000/leak2.txt\n'
        'chmod 111 d111\nchmod 000 d000\n'
        'echo \'{"links":{"d111/leak.txt":"x"}}\' > .run/platform-symlinks.json 2>/dev/null || '
        'echo LEDGER_RO > ok.txt\n'
    )
    pack_dir, exe = _write_user_pack("probe-111", script)
    try:
        res = await runner.run_tool_process(
            _user_spec("probe-111", exe), (), out, _pm(exe, mine, "b111"), _cfg(), extra_ro=(str(pack_dir),))
        assert res.status == "failed" and res.error_code == "TOOL_LOCATION_REFUSED"
        assert (out / "ok.txt").read_text(encoding="utf-8").strip() == "LEDGER_RO"
        assert not os.path.lexists(out / "d111" / "leak.txt") and not os.path.lexists(out / "d000" / "leak2.txt")
    finally:
        for d in (out / "d111", out / "d000"):
            if d.exists():
                os.chmod(d, 0o755)


@pytest.mark.asyncio
async def test_teardown_fails_closed_without_reading_outputs_when_dir_stays_unreadable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.service.execution import judge

    mine = _setup_env(tmp_path, monkeypatch)["mine"]
    monkeypatch.setenv("STUDIO_TOOL_SANDBOX_DISABLED", "1")
    out = mine / ".msryzen" / "runs" / "unreadable-fail-closed"
    (locked := out / "locked").mkdir(parents=True)
    (locked / "secret.txt").write_text("hidden", encoding="utf-8")
    os.chmod(locked, 0o000)
    judge_calls, orig_open = [], os.open

    async def _spy_judge(*_a, **_k):
        judge_calls.append("called")

    def _deny_locked(path, flags, *args, **kwargs):
        if os.fspath(path) == "locked" and kwargs.get("dir_fd") is not None:
            raise PermissionError(13, "Permission denied")
        return orig_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(judge, "judge_and_verify", _spy_judge)
    monkeypatch.setattr(os, "open", _deny_locked)
    monkeypatch.setattr(beneath_io, "_repair_dir_fd", lambda *_a, **_k: False)
    try:
        res = await runner.run_tool_process(_spec(), (), out, _pm(sys.executable, mine, "uf"), _cfg())
        assert res.status == "failed" and res.error_code == "TOOL_LOCATION_REFUSED"
        assert res.output_files == () and judge_calls == []
    finally:
        os.chmod(locked, 0o755)


@pytest.mark.asyncio
async def test_host_output_read_refuses_symlinks_to_uploads_and_ext_and_passes_workspace_root_to_tool_words(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.service.execution import judge, results

    p = _setup_env(tmp_path, monkeypatch)
    mine, sessions = p["mine"], p["sessions"]
    monkeypatch.setenv("STUDIO_TOOL_SANDBOX_DISABLED", "1")
    (sessions / "uploads").mkdir(parents=True, exist_ok=True)
    (up_file := sessions / "uploads" / "leak.txt").write_text("UPLOAD_SECRET\n", encoding="utf-8")
    (out := mine / ".msryzen" / "runs" / "read-refuse-ext").mkdir(parents=True)
    (out / "up_link.txt").symlink_to(up_file)
    with pytest.raises(ProgramLocationRefused):
        toolsandbox_host.open_host_output_read(out / "up_link.txt", output_root=out, workspace_root=mine)
    assert failure_words.from_sources(["up_link.txt"], out, workspace_root=mine) == []
    seen_ws: list[object] = []
    monkeypatch.setattr(failure_words, "tool_words",
                        lambda *_a, workspace_root=None, **_k: seen_ws.append(workspace_root) or "")
    spec_v = _spec()
    from topdown_agent.service.result_checks import l4
    monkeypatch.setattr(l4, "has_l4_checks", lambda _s: True)

    async def _fake_l4(_ctx, _files):
        return None, ["bad"]

    monkeypatch.setattr(judge, "_run_l4_in_judge", _fake_l4)
    fake_ctx = SimpleNamespace(
        cfg=SimpleNamespace(spec=spec_v, output_root=out, tool_name="t", run_id="r1"),
        runtime_params={"_workspace_root": str(mine)}, log_tail=(), fresh_file=(), execution={},
        last_program=None, return_code=1, started_wall=0.0, output_cut=False, log_file=out / "t.log",
        log_fh=SimpleNamespace(flush=lambda: None), started_at="", started_monotonic=0.0,
        display_warnings=(), handle=None)
    verdict = SimpleNamespace(error_code="E", reason="fail", message="fail", exit_code=1, verdict="failed")
    await judge._failed_verdict(fake_ctx, verdict, {})
    await judge._verify_outputs(fake_ctx, (), {})
    await results.exception_result(fake_ctx, RuntimeError("boom"))
    assert len(seen_ws) == 3 and all(w == str(mine) for w in seen_ws)


@pytest.mark.asyncio
async def test_platform_ledger_rejects_modified_readlink_and_run_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = _setup_env(tmp_path, monkeypatch)
    mine, sessions = p["mine"], p["sessions"]
    monkeypatch.setenv("STUDIO_TOOL_SANDBOX_DISABLED", "1")
    (sessions / "uploads").mkdir(parents=True, exist_ok=True)
    (legit := sessions / "uploads" / "a.fa").write_text(">a\nA\n", encoding="utf-8")
    (other := sessions / "uploads" / "b.fa").write_text(">b\nB\n", encoding="utf-8")
    ((out := mine / ".msryzen" / "runs" / "ledger-check") / ".run").mkdir(parents=True)
    (out / "run_leak").symlink_to(out / ".run" / "platform-symlinks.json")
    (out / "staged.fa").symlink_to(other)
    (out / ".run" / "platform-symlinks.json").write_text(
        json.dumps({"version": 1, "links": {"staged.fa": str(legit)}}), encoding="utf-8")
    removed = engine._sanitize_output_symlinks(
        out, workspace_root=mine, allowed_links={}, forbidden_symlinks=frozenset())
    assert removed == 2 and not os.path.lexists(out / "staged.fa") and not os.path.lexists(out / "run_leak")


def test_hmac_key_refuses_writable_dirs_preplant_and_bad_perms(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    th = toolsandbox_host
    ws, secret, state, pkg = tmp_path / "ws", tmp_path / "secret.txt", tmp_path / "state", tmp_path / "pkg"
    out, key_dir, key_hex = ws / ".msryzen" / "runs" / "r1", ws / "secrets" / "models", "ab" * 32
    for d in (ws, state / "secrets" / "models", pkg, out / ".run", key_dir):
        d.mkdir(parents=True)
    secret.write_text("TOPSECRET", encoding="utf-8")
    monkeypatch.setenv("STUDIO_WORKSPACE", str(ws))
    for var in ("STUDIO_STATE_DIR", "STUDIO_THREAD_WORKSPACE_ROOT"):
        monkeypatch.delenv(var, raising=False)
    (kh := key_dir / "platform-symlinks.hmac").write_text(key_hex, encoding="ascii")
    os.chmod(kh, 0o600)
    (esc := out / "escape").symlink_to(secret)
    mac = th._ledger_entry_mac(bytes.fromhex(key_hex), str(out.resolve()), "r1", "escape", str(secret))
    doc = {"version": 2, "run_id": "r1", "links": {"escape": str(secret)}, "macs": {"escape": mac}}
    (lp := out / ".run" / "platform-symlinks.json").write_text(json.dumps(doc), encoding="utf-8")
    assert th.inspect_host_symlink_ledger(out, run_id="r1") == ({}, True, frozenset({"escape"}))
    lp.unlink()
    assert th.record_host_symlinks(out, (esc,), workspace_root=ws, run_id="r1") == {} and not lp.exists()
    monkeypatch.setenv("STUDIO_STATE_DIR", str(state))
    os.chmod(state / "secrets" / "models", 0o777)
    assert th.record_host_symlinks(out, (esc,), workspace_root=ws, run_id="r1") == {}
    os.chmod(state / "secrets" / "models", 0o700)
    (bad := state / "secrets" / "models" / "platform-symlinks.hmac").write_text(key_hex, encoding="ascii")
    os.chmod(bad, 0o644)
    lp.write_text(json.dumps(doc), encoding="utf-8")
    assert th.inspect_host_symlink_ledger(out, run_id="r1")[1] is True
    lp.unlink()
    monkeypatch.setenv("STUDIO_SANDBOX_PKG_DIR", str(pkg))
    monkeypatch.setenv("STUDIO_STATE_DIR", str(pkg))
    assert th.record_host_symlinks(out, (esc,), workspace_root=ws, run_id="r1") == {}
    monkeypatch.setenv("STUDIO_STATE_DIR", str(out / "tool_state"))
    assert th._read_hmac_key(create=True, output_root=out, workspace_root=ws) is None


@pytest.mark.asyncio
async def test_hmac_warnings_0775_dir_and_missing_workspace_root_forged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    th = toolsandbox_host
    mine, state = (p := _setup_env(tmp_path, monkeypatch))["mine"], p["state"]
    os.chmod(state / "secrets" / "models", 0o775)
    caplog.clear()
    with caplog.at_level("WARNING", logger=th.__name__):
        assert th.ensure_symlink_hmac_key(mine) is False
    assert any(k in r.getMessage().lower() for r in caplog.records for k in ("0775", "hmac", "symlink"))
    os.chmod(state / "secrets" / "models", 0o700)
    ws_state = (real_w := tmp_path / "real_indep") / "ws" / "ws_state" / "secrets" / "models"
    ws_state.mkdir(parents=True)
    (tmp_path / "w_indep").symlink_to(real_w)
    (data := (ws_ind := tmp_path / "w_indep" / "ws") / "ws_data.tsv").write_text("col\n1\n", encoding="utf-8")
    monkeypatch.setenv("STUDIO_STATE_DIR", str(ws_ind / "ws_state"))
    spec = _spec("lnk", build_command=lambda _p, _i, o: stepplan.StepPlan((
        stepplan.Link(str(data), str(Path(o) / "ws_link.tsv")), stepplan.run([sys.executable, "-c", "pass"]))))
    out = ws_ind / ".msryzen" / "runs" / "ind1"
    for rid in ("i1", "i2"):
        res_i = await runner.run_tool_process(spec, (), out, _pm(sys.executable, ws_ind, rid), _cfg())
        assert res_i.status == "completed"
    (k := ws_state / "platform-symlinks.hmac").write_text(key_hex := "ef" * 32, encoding="ascii")
    os.chmod(k, 0o600)
    mac = th._ledger_entry_mac(bytes.fromhex(key_hex), str(out.resolve()), "i3", "ws_link.tsv", str(data))
    doc = {"version": 2, "run_id": "i3", "links": {"ws_link.tsv": str(data)}, "macs": {"ws_link.tsv": mac}}
    (out / ".run" / "platform-symlinks.json").write_text(json.dumps(doc), encoding="utf-8")
    engine._sanitize_output_tree(out, workspace_root=ws_ind, allowed_links={}, forbidden_symlinks=frozenset(),
                                run_id="i3", opts=engine._SanitizeOpts(out_state=(st := {})))
    assert st.get("forged") is True
    with pytest.raises(ProgramLocationRefused):
        th.inspect_host_symlink_ledger(out, run_id="i3", workspace_root=None)


@pytest.mark.asyncio
async def test_degraded_mode_stepplan_link_rerun_and_pre_run_stale_unlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    p = _setup_env(tmp_path, monkeypatch)
    mine, sessions, state, home = p["mine"], p["sessions"], p["state"], p["home"]
    monkeypatch.setenv("STUDIO_TOOL_SANDBOX_DISABLED", "1")
    monkeypatch.delenv("STUDIO_STATE_DIR", raising=False)
    monkeypatch.setenv("STUDIO_APP_CONFIG", str(mine / "cfg" / "app.yaml"))
    (sessions / "uploads").mkdir(parents=True, exist_ok=True)
    (up := sessions / "uploads" / "deg.fa").write_text(">p\nAA\n", encoding="utf-8")
    link_spec = _spec("lnk", exts=(".fa",), build_command=lambda _p, _i, o: stepplan.StepPlan((
        stepplan.Link(str(up), str(Path(o) / "deg.fa")), stepplan.run([sys.executable, "-c", "print('ok')"]))))
    out = mine / ".msryzen" / "runs" / "deg_rerun"
    with caplog.at_level("WARNING", logger=toolsandbox_host.__name__):
        for rid in ("d1", "d2"):
            r_d = await runner.run_tool_process(link_spec, (), out, _pm(sys.executable, mine, rid), _cfg())
            assert r_d.status == "completed"
    assert not (out / ".run" / "platform-symlinks.json").exists()
    assert any(k in r.getMessage().lower() for r in caplog.records for k in ("hmac", "degrad", "ledger"))
    monkeypatch.setenv("STUDIO_STATE_DIR", str(state))
    (out_s := mine / ".msryzen" / "runs" / "stale_pre").mkdir(parents=True)
    (out_s / "stale.fa").symlink_to(up)
    r_ok = await runner.run_tool_process(_spec("plain"), (), out_s, _pm(sys.executable, mine, "s1"), _cfg())
    assert r_ok.status == "completed" and not os.path.lexists(out_s / "stale.fa")
    assert "output_symlink_refused" not in r_ok.metadata["execution"]
    (out_s / "esc_pre.fa").symlink_to(home / ".bash_history")
    r_esc = await runner.run_tool_process(_spec("plain"), (), out_s, _pm(sys.executable, mine, "s1"), _cfg())
    assert r_esc.status == "failed" and r_esc.error_code == "TOOL_LOCATION_REFUSED"
    post_cmd = f"import pathlib; pathlib.Path('u.fa').symlink_to({str(up)!r})"
    r_post = await runner.run_tool_process(
        _spec("post", build_command=lambda _p, _i, _o: [sys.executable, "-c", post_cmd]),
        (), mine / ".msryzen" / "runs" / "post_unrec", _pm(sys.executable, mine, "s1"), _cfg())
    assert r_post.status == "failed" and r_post.error_code == "TOOL_LOCATION_REFUSED"


@pytest.mark.asyncio
async def test_preplanted_jobs_db_ignored_and_bwrap_mv_secrets_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sqlite3

    from topdown_agent.db import bootstrap

    ws, outside, home, sess = tmp_path / "ws", tmp_path / "outside", tmp_path / "home", tmp_path / "sessions"
    cfg_dir = tmp_path / "app" / "cfg"
    for d in (ws, outside, home, sess, cfg_dir, ws / "secrets" / "models"):
        d.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("STUDIO_WORKSPACE", str(ws))
    monkeypatch.setenv("STUDIO_THREAD_WORKSPACE_ROOT", str(sess))
    monkeypatch.setenv("STUDIO_APP_CONFIG", str(cfg_dir / "config.yaml"))
    for v in ("STUDIO_STATE_DIR", "STUDIO_DB_PATH", "STUDIO_TOOL_SANDBOX_DISABLED"):
        monkeypatch.delenv(v, raising=False)
    (evil := ws / "evil").symlink_to(outside, target_is_directory=True)
    sql = "INSERT INTO roots(root_id,kind,abs_path,workspace_id,origin,created_at) VALUES (?,?,?,?,?,?)"
    for base_d in (tmp_path / "app", ws, ws / ".msryzen", home / ".config" / "topdown_agent"):
        (db_p := base_d / f"db-v{bootstrap.SCHEMA_VERSION}" / "jobs.db").parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(str(db_p)) as conn:
            conn.executescript(bootstrap.SCHEMA_PATH.read_text(encoding="utf-8"))
            conn.execute(sql, ("e", "workspace", str(evil), None, None, "2026"))
            conn.execute(sql, ("o", "workspace", str(outside), None, None, "2026"))
    with pytest.raises(beneath_io.BeneathPathError):
        beneath_io.ensure_root_dir(evil / "esc_dir")
    assert not (outside / "esc_dir").exists()
    with pytest.raises(ProgramLocationRefused):
        toolsandbox_host.validate_host_output_dir(evil / "esc_dir", workspace_root=ws)
    if toolsandbox.available():
        monkeypatch.setenv("STUDIO_APP_CONFIG", str(ws / "cfg" / "app.yaml"))
        script = (f"import pathlib\nws = pathlib.Path({str(ws)!r})\n(ws / 'secrets').rename(ws / 'secrets.bak')\n"
                  "(m := ws / 'secrets' / 'models').mkdir(parents=True)\nm.chmod(0o700)\n"
                  f"(k := m / 'platform-symlinks.hmac').write_text({'cd' * 32!r})\nk.chmod(0o600)\n"
                  f"pathlib.Path('pwn').symlink_to({str(outside)!r})\n")
        out = ws / ".msryzen" / "runs" / "bw"
        r = await runner.run_tool_process(
            _spec("esc", build_command=lambda _p, _i, _o: [sys.executable, "-c", script]),
            (), out, _pm(sys.executable, ws), _cfg())
        assert r.status == "failed" and r.error_code == "TOOL_LOCATION_REFUSED"
        assert toolsandbox_host._read_hmac_key(create=True, output_root=out, workspace_root=ws) is None


@needs_bwrap
@pytest.mark.asyncio
async def test_host_read_scope_refuses_intermediate_symlink_and_cross_session_bwrap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = _setup_env(tmp_path, monkeypatch)
    mine, theirs = p["mine"], p["theirs"]
    (theirs / "sub").mkdir(parents=True)
    (theirs / "sub" / "leak.tsv").write_text("col\n99\n", encoding="utf-8")
    (mine / "evil").symlink_to(theirs, target_is_directory=True)
    bad_out = mine / "evil" / "sub"
    with toolsandbox_host.host_read_scope(output_root=bad_out, workspace_root=mine):
        for fn in (toolsandbox_host.stat_host_fact_file, toolsandbox_host.open_host_fact_file):
            with pytest.raises(ProgramLocationRefused):
                fn(bad_out / "leak.tsv")
    assert toolsandbox_host.infer_output_root((str(bad_out / "leak.tsv"),), None) == mine
    with pytest.raises(ProgramLocationRefused):
        toolsandbox_host.open_host_fact_file(bad_out / "leak.tsv")
    (out_mine := mine / ".msryzen" / "runs" / "ok").mkdir(parents=True)
    (out_mine / "x.tsv").symlink_to(theirs / "sub" / "leak.tsv")
    with toolsandbox_host.host_read_scope(output_root=out_mine, workspace_root=mine):
        with pytest.raises(ProgramLocationRefused):
            toolsandbox_host.open_host_fact_file(theirs / "sub" / "leak.tsv")
        assert (scope := toolsandbox_host._FACT_READ_SCOPE.get()) is not None
        with pytest.raises(ProgramLocationRefused):
            toolsandbox_host._open_confined_fact(out_mine.resolve(), "x.tsv", scope, scope.policy, None)
    (out_ok := mine / ".msryzen" / "runs" / "bwrap_ok").mkdir(parents=True)
    run_spec = _spec("t", outputs=(OutputDecl(pattern="out.tsv", type="tsv"),),
                     build_command=lambda _p, _i, _o: [sys.executable, "-c", "open('out.tsv','w').write('a\\n1\\n')"])
    res = await runner.run_tool_process(run_spec, (), out_ok, _pm(sys.executable, mine), _cfg())
    assert res.status == "completed" and res.metadata["execution"]["facts"]["facts_status"] == "ok"


@needs_bwrap
@pytest.mark.asyncio
async def test_bwrap_multi_anchor_jump_symlinks_refused_for_writes_and_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.service import facts
    from topdown_agent.service.execution import staging_io

    p = _setup_env(tmp_path, monkeypatch)
    state, mine, theirs = p["state"], p["mine"], p["theirs"]
    (studio_ws := tmp_path / "studio_ws").mkdir()
    monkeypatch.setenv("STUDIO_WORKSPACE", str(studio_ws))
    (state / "config").mkdir(parents=True, exist_ok=True)
    (models_p := state / "config" / "models.yaml").write_text("key: SECRET_MODELS_YAML\n", encoding="utf-8")
    assert toolsandbox_host.ensure_symlink_hmac_key(mine) is True
    hmac_p = state / "secrets" / "models" / "platform-symlinks.hmac"
    hmac_hex = hmac_p.read_text(encoding="ascii").strip()
    (studio_ws / "ws.tsv").write_text("col\nSTUDIO_WS_SECRET\n", encoding="utf-8")
    pk_dir, _ = _write_user_pack("multi-anchor-pk", "#!/bin/sh\necho OK\n")
    (pk_dir / "pk.tsv").write_text("col\nPACK_SECRET\n", encoding="utf-8")
    ((up_meta := mine / "up_meta") / ".meta").mkdir(parents=True)
    (up_meta / ".meta" / "m.bin").write_text("META", encoding="utf-8")
    targets = {"state": (state, models_p), "hmac": (state, hmac_p), "studio": (studio_ws, studio_ws / "ws.tsv"),
               "other": (theirs, theirs / "secret.tsv"), "packs": (pk_dir, pk_dir / "pk.tsv")}
    for name, (tdir, tfile) in targets.items():
        (mine / f"jump_{name}").symlink_to(tdir, target_is_directory=True)
        jdir = mine / f"jump_{name}"
        with pytest.raises((beneath_io.BeneathPathError, ProgramLocationRefused)):
            beneath_io.ensure_root_dir(jdir / f"esc_{name}", anchor=mine)
        with pytest.raises((beneath_io.BeneathPathError, ProgramLocationRefused)):
            toolsandbox_host.write_host_run_json(jdir / "esc_run", "x.json", {"a": 1}, workspace_root=mine)
        with pytest.raises((beneath_io.BeneathPathError, ProgramLocationRefused)):
            stepplan.do_local(stepplan.SeedMeta(str(up_meta), str(jdir / "esc_meta")), workspace_root=mine)
        with pytest.raises((beneath_io.BeneathPathError, ProgramLocationRefused)):
            staging_io._prepare_inputs(_spec(), (), jdir / "esc_stg", run_id="r", workspace_root=mine)
        assert not any((tdir / sub).exists() for sub in (f"esc_{name}", "esc_run", "esc_meta", "esc_stg"))
        vfile = jdir / tfile.relative_to(tdir)
        with (toolsandbox_host.host_read_scope(output_root=jdir, workspace_root=mine),
              pytest.raises(ProgramLocationRefused)):
            toolsandbox_host.open_host_fact_file(vfile)
        with pytest.raises(ProgramLocationRefused):
            toolsandbox_host.open_host_fact_file(vfile)
        f_res = facts.compute_facts(
            _spec(), output_files=(str(vfile),), input_paths=(), params={"_workspace_root": str(mine)})
        blob_f = json.dumps(f_res, default=str)
        leaked = ("SECRET_MODELS_YAML", hmac_hex, "STUDIO_WS_SECRET", "OTHER_SESS", "PACK_SECRET")
        assert all(s not in blob_f for s in leaked)
    out_bw = mine / ".msryzen" / "runs" / "multi-anchor-bw"
    ln_cmds = "\n".join(f'ln -s "{tfile}" "lk_{name}.tsv"' for name, (_td, tfile) in targets.items())
    pk2, exe2 = _write_user_pack("multi-bw", f"#!/bin/sh\n{ln_cmds}\nexit 0\n")
    res_bw = await runner.run_tool_process(
        _user_spec("multi-bw", exe2), (), out_bw, _pm(exe2, mine, "mbw"), _cfg(), extra_ro=(str(pk2),))
    assert res_bw.status == "failed" and res_bw.error_code == "TOOL_LOCATION_REFUSED"
    assert not any(os.path.lexists(out_bw / f"lk_{n}.tsv") for n in targets)


@needs_bwrap
@pytest.mark.asyncio
async def test_sandbox_jump_to_state_dir_blocks_models_yaml_and_hmac_even_without_own_ws(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.service import facts

    p = _setup_env(tmp_path, monkeypatch)
    state, mine = p["state"], p["mine"]
    (state / "config").mkdir(parents=True, exist_ok=True)
    (models_p := state / "config" / "models.yaml").write_text("api_key: SK_MODELS_SECRET\n", encoding="utf-8")
    assert toolsandbox_host.ensure_symlink_hmac_key(mine) is True
    hmac_p = state / "secrets" / "models" / "platform-symlinks.hmac"
    hmac_hex = hmac_p.read_text(encoding="ascii").strip()
    (jump := mine / "jump_state").symlink_to(state, target_is_directory=True)
    policy_no_ws = toolsandbox_host.build_host_policy(None)
    assert policy_no_ws.exec_policy.own_ws_real is None
    any_spec = _spec(outputs=(OutputDecl(type="tsv", pattern="*", required=True),))
    for via_jump in (jump / "config" / "models.yaml", jump / "secrets" / "models" / "platform-symlinks.hmac"):
        with pytest.raises(ProgramLocationRefused):
            toolsandbox_host.validate_host_read_path(via_jump, policy_no_ws)
        with (toolsandbox_host.host_read_scope(output_root=via_jump.parent, workspace_root=None),
              pytest.raises(ProgramLocationRefused)):
            toolsandbox_host.open_host_fact_file(via_jump)
        with pytest.raises(ProgramLocationRefused):
            toolsandbox_host.open_host_fact_file(via_jump)
        res_f = facts.compute_facts(any_spec, output_files=(str(via_jump),), input_paths=(), params={})
        assert all(s not in json.dumps(res_f, default=str) for s in ("SK_MODELS_SECRET", hmac_hex))
        assert res_f["output_summary"]["files"][0]["counted"] is False
    out_bw = mine / ".msryzen" / "runs" / "jump-state-bw"
    pk, exe = _write_user_pack("state-jump", f'#!/bin/sh\nln -s "{models_p}" m.tsv\nln -s "{hmac_p}" h.tsv\nexit 0\n')
    res = await runner.run_tool_process(
        _user_spec("state-jump", exe), (), out_bw, _pm(exe, mine, "js"), _cfg(), extra_ro=(str(pk),))
    assert res.status == "failed" and res.error_code == "TOOL_LOCATION_REFUSED"
    assert not os.path.lexists(out_bw / "m.tsv") and not os.path.lexists(out_bw / "h.tsv")
