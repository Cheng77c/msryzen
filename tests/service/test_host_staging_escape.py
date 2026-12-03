"""Security tests for host-side staging, seed_from, and output_dir symlink escape prevention."""
from __future__ import annotations

import asyncio
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import pytest

from tests.helpers.state import make_thread_store, seed_thread, state_env
from topdown_agent.runtime.models import InputSpec, InputType
from topdown_agent.service import failure_words, hookkit, observation, runner, stepplan, toolsandbox
from topdown_agent.service.execution import engine, staging_io
from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.specs import InputRole, ToolSpec
from topdown_agent.service.toolsandbox_mounts import (
    ProgramLocationRefused,
    build_host_policy,
    validate_host_output_read,
    validate_host_read_path,
)


def _spec(
    *,
    copy_reason: str | None = None,
    modifies_inputs: bool = False,
    place: str = "link",
    plan_for: Any = None,
) -> ToolSpec:
    slots = (InputRole(role="spectrum", extensions=(".mzML", ".d"), place=place, copy_reason=copy_reason),)
    return ToolSpec(
        name="msconvert",
        default_binary=sys.executable,
        version="0",
        supported_input_extensions=(".mzML", ".d"),
        param_defs={},
        expected_output_patterns=(),
        build_command=plan_for or (lambda _p, _i, _o: [sys.executable, "-c", "print('ok')"]),
        hooks={"parse_progress": lambda *_a: None, "validate_inputs": lambda _i, _p: None},
        staged_input_indexes=(0,),
        copy_reason=copy_reason,
        modifies_inputs=modifies_inputs,
        inputs=slots,
    )


def _inp(path: Path) -> InputSpec:
    return InputSpec(path=str(path), input_type=InputType.PRIMARY, name=path.name)


def _setup_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    state = state_env(monkeypatch, tmp_path)
    sessions = tmp_path / "sessions"
    mine = sessions / "mine"
    theirs = sessions / "theirs"
    home = tmp_path / "home"
    exec_dir = tmp_path / "exec_ref"
    for d in (
        mine,
        theirs,
        sessions / "baselines",
        sessions / "uploads",
        home / "victim_out",
        exec_dir,
        state / "secrets" / "models",
    ):
        d.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("STUDIO_THREAD_WORKSPACE_ROOT", str(sessions))
    monkeypatch.setenv("STUDIO_TOOL_SANDBOX_DISABLED", "1")
    (home / ".bash_history").write_text("SECRET_HIST\n", encoding="utf-8")
    (state / "secrets" / "models" / "api.key").write_text("SECRET_KEY\n", encoding="utf-8")
    (theirs / "secret.txt").write_text("OTHER_SESS\n", encoding="utf-8")
    (sessions / "uploads" / "up.mzML").write_text("UPLOAD_DATA\n", encoding="utf-8")
    (sessions / "baselines" / "base.bin").write_text("BASE_DATA\n", encoding="utf-8")
    (exec_dir / "ref.mzML").write_text("EXEC_DATA\n", encoding="utf-8")
    return {"state": state, "sessions": sessions, "mine": mine, "theirs": theirs, "home": home, "exec_dir": exec_dir}


def test_seed_meta_refuses_escaping_meta_and_file_symlinks_without_reading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = _setup_env(tmp_path, monkeypatch)
    mine, home, state, theirs = paths["mine"], paths["home"], paths["state"], paths["theirs"]
    hist, key, other = home / ".bash_history", state / "secrets" / "models" / "api.key", theirs / "secret.txt"
    before_mtime = {p: p.stat().st_mtime_ns for p in (hist, key, other)}

    # 1. File symlinks inside .meta (including alongside a benign sibling)
    src_a = mine / "up_a"
    (src_a / ".meta").mkdir(parents=True)
    (src_a / ".meta" / "good.bin").write_text("OK", encoding="utf-8")
    (src_a / ".meta" / "hist.bin").symlink_to(hist)
    out_a = mine / "out_a"
    out_a.mkdir()
    with pytest.raises((ProgramLocationRefused, OSError)) as exc_a:
        stepplan.do_local(stepplan.SeedMeta(str(src_a), str(out_a), workspace_root=str(mine)))
    assert not (out_a / ".meta").exists()
    assert ".bash_history" not in str(exc_a.value)

    # 2. Directory symlink .meta -> secret/other session
    src_b = mine / "up_b"
    src_b.mkdir()
    (src_b / ".meta").symlink_to(key.parent)
    out_b = mine / "out_b"
    out_b.mkdir()
    with pytest.raises((ProgramLocationRefused, OSError)) as exc_b:
        stepplan.do_local(stepplan.SeedMeta(str(src_b), str(out_b), workspace_root=str(mine)))
    assert not (out_b / ".meta").exists()
    assert "api.key" not in str(exc_b.value) and "secrets" not in str(exc_b.value)

    # 3. Upstream dir symlink into another session
    (theirs / "up" / ".meta").mkdir(parents=True)
    (theirs / "up" / ".meta" / "psm.bin").write_text("THEIR_PSM", encoding="utf-8")
    (mine / "linked_up").symlink_to(theirs / "up")
    out_c = mine / "out_c"
    out_c.mkdir()
    with pytest.raises((ProgramLocationRefused, OSError)) as exc_c:
        stepplan.do_local(stepplan.SeedMeta(str(mine / "linked_up"), str(out_c), workspace_root=str(mine)))
    assert not (out_c / ".meta").exists()
    assert "theirs" not in str(exc_c.value)

    # 4. Destination .meta is an escaping symlink -> must not write outside
    src_ok = mine / "up_ok"
    (src_ok / ".meta").mkdir(parents=True)
    (src_ok / ".meta" / "psm.bin").write_text("SAFE", encoding="utf-8")
    out_d = mine / "out_d"
    out_d.mkdir()
    (out_d / ".meta").symlink_to(home / "victim_out")
    with pytest.raises((ProgramLocationRefused, OSError)):
        stepplan.do_local(stepplan.SeedMeta(str(src_ok), str(out_d), workspace_root=str(mine)))
    assert list((home / "victim_out").iterdir()) == []
    assert {p: p.stat().st_mtime_ns for p in (hist, key, other)} == before_mtime


@pytest.mark.asyncio
async def test_seed_meta_via_engine_and_hookkit_blocks_escape_and_allows_valid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = _setup_env(tmp_path, monkeypatch)
    mine, sessions, home = paths["mine"], paths["sessions"], paths["home"]
    src_bad = mine / "bad_up"
    (src_bad / ".meta").mkdir(parents=True)
    (src_bad / ".meta" / "leak.bin").symlink_to(home / ".bash_history")
    out_bad = mine / ".msryzen" / "runs" / "r_bad"
    res = await engine.run_step(
        _spec(plan_for=lambda _p, _i, out: stepplan.StepPlan((
            *hookkit.philosopher_seed_steps("/bin/true", src_bad, out),
            stepplan.run([sys.executable, "-c", "print('done')"]),
        ))),
        (),
        out_bad,
        {"binary_path": sys.executable, "run_id": "seed-bad", "_workspace_root": str(mine)},
        ToolServiceConfig(),
        {"binary": sys.executable, "inputs": [], "run_id": "seed-bad"},
    )
    assert res.status == "failed"
    assert ".bash_history" not in (res.error_message or "")
    assert "SECRET_HIST" not in (out_bad / f"{_spec().name}_stdout.log").read_text(encoding="utf-8")
    assert not (out_bad / ".meta" / "leak.bin").exists()

    # In-workspace & shared workspace .meta links still succeed
    src_good = mine / "good_up"
    (src_good / ".meta").mkdir(parents=True)
    (src_good / ".meta" / "local.bin").write_text("LOCAL", encoding="utf-8")
    (src_good / ".meta" / "in_ws.bin").symlink_to(mine / "good_up" / ".meta" / "local.bin")
    (src_good / ".meta" / "shared.bin").symlink_to(sessions / "baselines" / "base.bin")
    out_good = mine / "out_good"
    out_good.mkdir()
    stepplan.do_local(stepplan.SeedMeta(str(src_good), str(out_good), workspace_root=str(mine)))
    assert (out_good / ".meta" / "shared.bin").read_text(encoding="utf-8") == "BASE_DATA\n"


def test_direct_seed_meta_and_prepare_inputs_keep_legacy_behavior_without_workspace_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("STUDIO_THREAD_WORKSPACE_ROOT", raising=False)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    upstream = tmp_path / "node_up"
    (upstream / ".meta").mkdir(parents=True)
    target = tmp_path / "shared_ref" / "psm.bin"
    target.parent.mkdir()
    target.write_text("UPSTREAM", encoding="utf-8")
    (upstream / ".meta" / "psm.bin").symlink_to(target)
    out = tmp_path / "node_down"
    out.mkdir()
    stepplan.do_local(stepplan.SeedMeta(str(upstream), str(out)))
    assert (out / ".meta" / "psm.bin").read_text(encoding="utf-8") == "UPSTREAM"

    in_link = tmp_path / "node_a" / "link.mzML"
    in_link.parent.mkdir()
    in_link.symlink_to(target)
    node_b = tmp_path / "node_b"
    node_b.mkdir()
    prepared, _ = staging_io._prepare_inputs(
        _spec(copy_reason="modifies_inputs", modifies_inputs=True),
        (_inp(in_link),),
        node_b,
    )
    assert prepared[0].read_text(encoding="utf-8") == "UPSTREAM"


def test_prepare_inputs_copy_refuses_symlinks_trees_and_ro_fallback_inside_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = _setup_env(tmp_path, monkeypatch)
    mine, home, state, theirs = paths["mine"], paths["home"], paths["state"], paths["theirs"]
    out = mine / ".msryzen" / "runs" / "stage_bad"
    out.mkdir(parents=True)
    hist, key, other = home / ".bash_history", state / "secrets" / "models" / "api.key", theirs / "secret.txt"
    (mine / "hist.mzML").symlink_to(hist)
    (mine / "key.mzML").symlink_to(key)
    (mine / "other.mzML").symlink_to(other)
    bad_dir = mine / "bad.d"
    bad_dir.mkdir()
    (bad_dir / "payload.bin").symlink_to(hist)
    ro_dir = mine / "ro_sub"
    ro_dir.mkdir()
    (ro_dir / "ro_leak.mzML").symlink_to(hist)
    ro_dir.chmod(0o555)
    try:
        for bad, spec in [
            (mine / "hist.mzML", _spec(copy_reason="modifies_inputs", modifies_inputs=True)),
            (mine / "key.mzML", _spec(copy_reason="modifies_inputs", modifies_inputs=True)),
            (mine / "other.mzML", _spec(copy_reason="modifies_inputs", modifies_inputs=True)),
            (bad_dir, _spec(copy_reason="modifies_inputs", modifies_inputs=True)),
            (ro_dir / "ro_leak.mzML", _spec()),
        ]:
            with pytest.raises((ProgramLocationRefused, OSError)) as exc:
                staging_io._prepare_inputs(spec, (_inp(bad),), out, workspace_root=mine)
            assert ".bash_history" not in str(exc.value)
            assert "api.key" not in str(exc.value)
            assert "theirs" not in str(exc.value)
            assert [p for p in out.iterdir() if p.name != ".run"] == []
    finally:
        ro_dir.chmod(0o755)

    # End-to-end through runner -> engine -> stage.prepare_step_inputs
    run_out = mine / ".msryzen" / "runs" / "runner_stage_bad"
    res = asyncio.run(runner.run_tool_process(
        _spec(copy_reason="modifies_inputs", modifies_inputs=True),
        (_inp(mine / "hist.mzML"),),
        run_out,
        {"binary_path": sys.executable, "run_id": "stg-bad", "_workspace_root": str(mine)},
        ToolServiceConfig(),
    ))
    assert res.status == "failed" and res.error_code == "STAGING_FAILED"
    assert ".bash_history" not in (res.error_message or "")
    assert not (run_out / "hist.mzML").exists()
    assert not (run_out / ".staging-inputs").exists()


@pytest.mark.asyncio
async def test_prepare_inputs_allows_in_workspace_registered_shared_and_exec_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = _setup_env(tmp_path, monkeypatch)
    mine, sessions, exec_dir = paths["mine"], paths["sessions"], paths["exec_dir"]
    store = await make_thread_store(tmp_path)
    try:
        await seed_thread(store, "t-host-ok", mine)
        reg_dir = tmp_path / "reg_data"
        reg_dir.mkdir()
        (reg_dir / "reg.mzML").write_text("REG_DATA\n", encoding="utf-8")
        await store.add_data_roots("t-host-ok", [str(reg_dir.resolve())])
    finally:
        await store.close()

    monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([str(exec_dir)]))
    (mine / "real.mzML").write_text("IN_WS\n", encoding="utf-8")
    (mine / "in_ws.mzML").symlink_to(mine / "real.mzML")
    (mine / "reg.mzML").symlink_to(tmp_path / "reg_data" / "reg.mzML")
    (mine / "shared.mzML").symlink_to(sessions / "uploads" / "up.mzML")
    (mine / "exec.mzML").symlink_to(exec_dir / "ref.mzML")
    ext_plat = tmp_path / "platform" / "plat.mzML"
    ext_plat.parent.mkdir()
    ext_plat.write_text("PLAT\n", encoding="utf-8")

    spec = _spec(copy_reason="modifies_inputs", modifies_inputs=True)
    for src in (mine / "in_ws.mzML", mine / "reg.mzML", mine / "shared.mzML", mine / "exec.mzML", ext_plat):
        out = mine / ".msryzen" / "runs" / f"ok-{src.stem}"
        out.mkdir(parents=True, exist_ok=True)
        prepared, _ = staging_io._prepare_inputs(spec, (_inp(src),), out, workspace_root=mine)
        assert prepared[0].is_relative_to(out) and prepared[0].exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ["runner", "engine"])
async def test_output_dir_symlink_escape_refused_before_any_mkdir_log_or_run_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, entry: str,
) -> None:
    paths = _setup_env(tmp_path, monkeypatch)
    mine, home, theirs = paths["mine"], paths["home"], paths["theirs"]
    victim_home = home / "victim_out"
    victim_other = theirs / "victim_other"
    victim_other.mkdir()
    (mine / "out_home").symlink_to(victim_home)
    (mine / "out_other").symlink_to(victim_other)

    for bad_out, target_dir in [
        (mine / "out_home", victim_home),
        (mine / "out_home" / "nested", victim_home),
        (mine / "out_other", victim_other),
    ]:
        params = {"binary_path": sys.executable, "run_id": "esc-run", "_workspace_root": str(mine)}
        if entry == "runner":
            res = await runner.run_tool_process(_spec(), (), bad_out, params, ToolServiceConfig())
        else:
            res = await engine.run_step(
                _spec(), (), bad_out, params, ToolServiceConfig(),
                {"binary": sys.executable, "inputs": [], "run_id": "esc-run"},
            )
        await asyncio.sleep(0.05)
        assert res.status == "failed" and res.error_code == "TOOL_LOCATION_REFUSED"
        assert "victim_out" not in (res.error_message or "")
        assert "victim_other" not in (res.error_message or "")
        assert list(target_dir.iterdir()) == []


@pytest.mark.asyncio
async def test_output_dir_allows_normal_workspace_run_and_external_temp_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = _setup_env(tmp_path, monkeypatch)
    mine, home = paths["mine"], paths["home"]
    cfg = ToolServiceConfig(heartbeat_interval=0.05, log_flush_interval=0.05, kill_grace_seconds=1.0)
    with tempfile.TemporaryDirectory(prefix="goal_replay_") as replay_dir:
        for out_dir in (mine / ".msryzen" / "runs" / "ok", home / "victim_out" / "sub", Path(replay_dir)):
            res = await runner.run_tool_process(
                _spec(), (), out_dir,
                {"binary_path": sys.executable, "run_id": "ok-run", "_workspace_root": str(mine)},
                cfg,
            )
            assert res.status == "completed", res.error_message


@pytest.mark.asyncio
async def test_prepare_inputs_and_seed_meta_refuse_nested_directory_symlink_escape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = _setup_env(tmp_path, monkeypatch)
    mine, home, state, theirs = paths["mine"], paths["home"], paths["state"], paths["theirs"]
    store = await make_thread_store(tmp_path)
    try:
        await seed_thread(store, "t-nested-dir", mine)
        reg_dir = tmp_path / "reg_tree"
        (reg_dir / "sub").mkdir(parents=True)
        (reg_dir / "sub" / "leak.bin").symlink_to(home / ".bash_history")
        await store.add_data_roots("t-nested-dir", [str(reg_dir.resolve())])
    finally:
        await store.close()

    evil_dir = mine / "evil_dir"
    evil_dir.mkdir()
    (evil_dir / "leak_hist.bin").symlink_to(home / ".bash_history")
    (evil_dir / "leak_key.bin").symlink_to(state / "secrets" / "models" / "api.key")
    (evil_dir / "leak_other.bin").symlink_to(theirs / "secret.txt")

    nested_d = mine / "nested.d"
    nested_d.mkdir()
    (nested_d / "sub").symlink_to(evil_dir)
    reg_d = mine / "reg_nested.d"
    reg_d.mkdir()
    (reg_d / "sub").symlink_to(reg_dir / "sub")

    for bad_dir in (nested_d, reg_d):
        out = mine / ".msryzen" / "runs" / f"out-{bad_dir.stem}"
        out.mkdir(parents=True)
        with pytest.raises((ProgramLocationRefused, OSError)):
            staging_io._prepare_inputs(
                _spec(copy_reason="modifies_inputs", modifies_inputs=True),
                (_inp(bad_dir),), out, workspace_root=mine,
            )
        assert [p for p in out.iterdir() if p.name != ".run"] == []

    # SeedMeta .meta/sub -> evil_dir must also be refused.
    up_meta = mine / "up_nested"
    (up_meta / ".meta").mkdir(parents=True)
    (up_meta / ".meta" / "sub").symlink_to(evil_dir)
    out_seed = mine / "out_seed_nested"
    out_seed.mkdir()
    with pytest.raises((ProgramLocationRefused, OSError)):
        stepplan.do_local(stepplan.SeedMeta(str(up_meta), str(out_seed), workspace_root=str(mine)))
    assert not (out_seed / ".meta").exists()

    # Valid directory symlink + self-cycle inside workspace must still succeed safely.
    good_sub = mine / "good_sub"
    good_sub.mkdir()
    (good_sub / "ok.bin").write_text("VALID_SUB\n", encoding="utf-8")
    good_d = mine / "good.d"
    good_d.mkdir()
    (good_d / "sub").symlink_to(good_sub)
    (good_d / "loop").symlink_to(good_d)
    policy = build_host_policy(mine)
    from topdown_agent.service.toolsandbox_mounts import validate_host_tree_reads

    validate_host_tree_reads(good_d, policy)


def test_host_input_allows_dev_shm_exec_prefix_while_refusing_other_dev_shm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = _setup_env(tmp_path, monkeypatch)
    mine = paths["mine"]
    with tempfile.TemporaryDirectory(dir="/dev/shm", prefix="td-shm-host-") as shm_tmp:
        shm_root = Path(shm_tmp)
        allowed = shm_root / "allowed_ref"
        denied = shm_root / "other_ref"
        allowed.mkdir()
        denied.mkdir()
        good_file = allowed / "good.mzML"
        bad_file = denied / "bad.mzML"
        good_file.write_text("SHM_GOOD\n", encoding="utf-8")
        bad_file.write_text("SHM_BAD\n", encoding="utf-8")
        (mine / "shm_ok.mzML").symlink_to(good_file)
        (mine / "shm_bad.mzML").symlink_to(bad_file)
        monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([str(allowed)]))

        policy = build_host_policy(mine)
        assert validate_host_read_path(good_file, policy) == str(good_file.resolve())
        assert validate_host_read_path(mine / "shm_ok.mzML", policy) == str(good_file.resolve())
        out = mine / ".msryzen" / "runs" / "shm-ok"
        out.mkdir(parents=True)
        prepared, _ = staging_io._prepare_inputs(
            _spec(copy_reason="modifies_inputs", modifies_inputs=True),
            (_inp(mine / "shm_ok.mzML"),), out, workspace_root=mine,
        )
        assert prepared[0].read_text(encoding="utf-8") == "SHM_GOOD\n"
        argv = toolsandbox.build_argv(["/bin/true"], output_root=out, workspace_root=mine, inputs=(good_file,))
        assert str(good_file.resolve()) in argv

        for bad_target in (bad_file, mine / "shm_bad.mzML", Path("/dev/shm")):
            with pytest.raises(ProgramLocationRefused):
                validate_host_read_path(bad_target, policy)


def test_host_read_policy_can_disable_cross_session_block_without_relaxing_escapes_or_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = _setup_env(tmp_path, monkeypatch)
    mine, sessions, home, state = paths["mine"], paths["sessions"], paths["home"], paths["state"]
    sibling_raw = sessions / "external" / "ok.mzML"
    sibling_raw.parent.mkdir()
    sibling_raw.write_text("SIBLING\n", encoding="utf-8")
    (mine / "sib_link.mzML").symlink_to(sibling_raw)
    (mine / "hist_link.mzML").symlink_to(home / ".bash_history")
    (mine / "key_link.mzML").symlink_to(state / "secrets" / "models" / "api.key")

    isolated = build_host_policy(mine)
    with pytest.raises(ProgramLocationRefused, match="cross-session workspace path"):
        validate_host_read_path(sibling_raw, isolated, base_dir=mine)

    desktop_like = build_host_policy(mine, isolate_sessions=False)
    assert validate_host_read_path(sibling_raw, desktop_like, base_dir=mine) == str(sibling_raw.resolve())
    bad_paths = (
        mine / "sib_link.mzML", mine / "hist_link.mzML",
        mine / "key_link.mzML", state / "secrets" / "models" / "api.key",
    )
    for bad in bad_paths:
        with pytest.raises(ProgramLocationRefused):
            validate_host_read_path(bad, desktop_like, base_dir=mine)


@pytest.mark.asyncio
async def test_host_policy_and_output_read_follow_desktop_profile_with_sandbox_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = _setup_env(tmp_path, monkeypatch)
    mine, sessions, home, state = paths["mine"], paths["sessions"], paths["home"], paths["state"]
    reg_sib = sessions / "external_reg"
    unreg_sib = sessions / "external_unreg"
    reg_sib.mkdir()
    unreg_sib.mkdir()
    reg_raw = reg_sib / "ok.mzML"
    reg_err = reg_sib / "tool.error.txt"
    unreg_raw = unreg_sib / "other.mzML"
    reg_raw.write_text("REG_SIB\n", encoding="utf-8")
    reg_err.write_text("ERROR: sample warning\n", encoding="utf-8")
    unreg_raw.write_text("UNREG_SIB\n", encoding="utf-8")
    store = await make_thread_store(tmp_path)
    try:
        await seed_thread(store, "t-desktop-host", mine)
        await store.add_data_roots("t-desktop-host", [str(reg_sib.resolve())])
    finally:
        await store.close()

    out = mine / ".msryzen" / "runs" / "desktop-out"
    out.mkdir(parents=True)
    (out / "reg_link.mzML").symlink_to(reg_raw)
    (out / "err.txt").symlink_to(reg_err)
    (out / "unreg_link.mzML").symlink_to(unreg_raw)
    (out / "hist_link.tsv").symlink_to(home / ".bash_history")
    (mine / "sib_link.mzML").symlink_to(unreg_raw)
    (mine / "hist_link.mzML").symlink_to(home / ".bash_history")
    out_ok = mine / ".msryzen" / "runs" / "desktop-clean"
    out_ok.mkdir(parents=True)
    (out_ok / "reg_link.mzML").symlink_to(reg_raw)

    monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "desktop")
    desktop_policy = build_host_policy(mine, output_root=out_ok)
    assert desktop_policy.isolate_sessions is False
    assert validate_host_output_read(out_ok / "reg_link.mzML", output_root=out_ok, workspace_root=mine) == str(
        reg_raw.resolve()
    )
    assert engine._sanitize_output_symlinks(
        out_ok, workspace_root=mine, allowed_links={}, forbidden_symlinks=frozenset(),
    ) == 0
    assert (out_ok / "reg_link.mzML").is_symlink()
    assert failure_words.from_sources(["err.txt"], out, workspace_root=mine) == ["[err.txt] ERROR: sample warning"]
    obs = observation.collect(
        tool="t", status="completed", exit_code=0, elapsed_seconds=0.1,
        output_files=(str(out_ok / "reg_link.mzML"),), output_root=out_ok,
        log_file=out_ok / "t_stdout.log", runtime_params={"_workspace_root": str(mine)},
    )
    assert obs["outputs"][0]["exists"] is True
    for bad in (mine / "sib_link.mzML", mine / "hist_link.mzML", state / "secrets" / "models" / "api.key"):
        with pytest.raises(ProgramLocationRefused):
            validate_host_read_path(bad, desktop_policy, base_dir=mine)
    for bad_out in (out / "unreg_link.mzML", out / "hist_link.tsv"):
        with pytest.raises(ProgramLocationRefused):
            validate_host_output_read(bad_out, output_root=out, workspace_root=mine)

    monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "sandbox")
    sandbox_policy = build_host_policy(mine, output_root=out_ok)
    assert sandbox_policy.isolate_sessions is True
    with pytest.raises(ProgramLocationRefused):
        validate_host_read_path(reg_raw, sandbox_policy, base_dir=mine)
    with pytest.raises(ProgramLocationRefused):
        validate_host_output_read(out_ok / "reg_link.mzML", output_root=out_ok, workspace_root=mine)
    assert failure_words.from_sources(["err.txt"], out, workspace_root=mine) == []
    obs_sbx = observation.collect(
        tool="t", status="completed", exit_code=0, elapsed_seconds=0.1,
        output_files=(str(out_ok / "reg_link.mzML"),), output_root=out_ok,
        log_file=out_ok / "t_stdout.log", runtime_params={"_workspace_root": str(mine)},
    )
    assert obs_sbx["outputs"][0]["exists"] is False
    assert engine._sanitize_output_symlinks(
        out_ok, workspace_root=mine, allowed_links={}, forbidden_symlinks=frozenset(),
    ) == 1
    assert not (out_ok / "reg_link.mzML").exists()


