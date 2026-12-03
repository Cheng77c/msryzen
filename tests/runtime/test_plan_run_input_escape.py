"""Security tests for workspace symlink escape prevention during ``plan_run`` input resolution."""
from __future__ import annotations

import json
import os
import sys
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio

from tests.helpers.state import make_job_store, seed_thread, state_env
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.models import InputSpec, InputType
from topdown_agent.runtime.plan_run import RunRequest, plan_run
from topdown_agent.runtime.thread_store import ThreadStore
from topdown_agent.service import failure_words, observation, runner, staging, stepplan
from topdown_agent.service.execution import engine, staging_io
from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.specs import InputRole, ToolSpec
from topdown_agent.service.toolsandbox_mounts import ProgramLocationRefused
from topdown_agent.workspace import WorkspaceResolver

TID = "t-plan-escape"
MZML_STUB = (
    b'<?xml version="1.0"?>\n<mzML><run id="r"><spectrumList count="1">'
    b'<spectrum index="0" id="scan=1"><binary>AAAA</binary></spectrum>'
    b"</spectrumList></run></mzML>\n"
)


class _FakeService:
    def list_tools(self) -> list[str]:
        return []

    def locate(self, spec: Any) -> tuple[str, str | None]:
        return "/bin/true", None


def _setup_escape_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    state = state_env(monkeypatch, tmp_path)
    sessions = tmp_path / "sessions"
    mine = sessions / "mine"
    theirs = sessions / "theirs"
    home = tmp_path / "home"
    host_dir = tmp_path / "host_only"
    exec_dir = tmp_path / "exec_ref"
    for d in (
        mine / "sub",
        theirs,
        sessions / "baselines",
        sessions / "uploads",
        home / "nested",
        host_dir,
        exec_dir,
        state / "secrets" / "models",
    ):
        d.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("STUDIO_THREAD_WORKSPACE_ROOT", str(sessions))

    (mine / "valid.mzML").write_bytes(MZML_STUB)
    (mine / "in_link.mzML").symlink_to(mine / "valid.mzML")
    (home / ".bash_history").write_text("SECRET_HIST_LINE\n", encoding="utf-8")
    (host_dir / "host.mzML").write_bytes(MZML_STUB)
    (host_dir / "secret.fasta").write_text(">sec\nMAAA\n", encoding="utf-8")
    (host_dir / "mods.txt").write_text("OXIDATION,15.9949,M,0,variable\n", encoding="utf-8")
    (host_dir / "ann.tsv").write_text("channel\tsample\n126\ts1\n", encoding="utf-8")
    (theirs / "other.mzML").write_bytes(MZML_STUB)
    (state / "secrets" / "models" / "api.key").write_text("MODEL_KEY_SECRET\n", encoding="utf-8")
    (sessions / "baselines" / "shared.fasta").write_text(">target1\nACDE\n", encoding="utf-8")
    (sessions / "uploads" / "up.mzML").write_bytes(MZML_STUB)
    (exec_dir / "exec.fasta").write_text(">target2\nFGHI\n", encoding="utf-8")
    return {
        "state": state, "sessions": sessions, "mine": mine, "theirs": theirs,
        "home": home, "host_dir": host_dir, "exec_dir": exec_dir,
    }


@pytest_asyncio.fixture
async def escape_ctx(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[tuple[AgentAdapter, ThreadStore, dict[str, Path]]]:
    paths = _setup_escape_env(tmp_path, monkeypatch)
    store = await make_job_store(tmp_path)
    threads = ThreadStore(store.database)
    await seed_thread(store, TID, paths["mine"])
    jm = JobManager(service=_FakeService(), workspace_root=paths["mine"], store=store, lineage_store=LineageStore())
    adapter = AgentAdapter(jm, _FakeService(), paths["mine"], resolver=WorkspaceResolver(threads))
    yield adapter, threads, paths
    await store.close()


def _err_text(plan: Any) -> str:
    return " | ".join(str(e.get("message") or "") for e in plan.errors)


@pytest.mark.asyncio
@pytest.mark.parametrize("as_abs", [False, True], ids=["rel", "abs"])
async def test_plan_run_refuses_raw_path_workspace_symlink_escape(escape_ctx, as_abs: bool) -> None:
    adapter, _, paths = escape_ctx
    mine = paths["mine"]
    hist = paths["home"] / ".bash_history"
    link = mine / "hist.mzML"
    link.symlink_to(hist)
    (mine / "host_alias.mzML").symlink_to(paths["host_dir"] / "host.mzML")
    (mine / "dir_link").symlink_to(paths["home"])
    (mine / "dotdot_link").symlink_to(paths["home"] / "nested")
    (mine / "dangling.mzML").symlink_to(paths["host_dir"] / "missing_secret.mzML")
    ext_hop = paths["sessions"].parent / "ext_hop.mzML"
    ext_hop.symlink_to(link)

    before_roots = dict((await adapter.path_context(TID)).roots)
    candidates = [
        mine / "host_alias.mzML",
        link,
        mine / "dir_link" / ".bash_history",
        mine / "dotdot_link" / ".." / ".bash_history",
        mine / "dangling.mzML",
    ]
    for raw_target in [*candidates, ext_hop]:
        arg = str(raw_target) if (as_abs or raw_target is ext_hop) else str(raw_target.relative_to(mine))
        plan = await plan_run(
            adapter,
            RunRequest(
                thread_id=TID,
                steps=[{"step_id": "s1", "tool": "msconvert"}],
                raw_paths=[arg],
                by_user=True,
            ),
            submitting=True,
        )
        assert not plan.valid, f"expected refusal for {arg}, got graph={plan.graph}"
        assert "INPUT_REFUSED" in plan.codes(), plan.errors
        assert plan.graph is None
        msg = _err_text(plan)
        assert "host_only" not in msg and "missing_secret" not in msg
        if raw_target is link or raw_target is ext_hop:
            assert ".bash_history" not in msg
        assert (await adapter.path_context(TID)).roots == before_roots


@pytest.mark.asyncio
async def test_plan_run_refuses_symlink_escapes_in_fasta_annotation_file_param_and_draft(
    escape_ctx, monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter, _, paths = escape_ctx
    mine, host_dir = paths["mine"], paths["host_dir"]
    (mine / "evil.fasta").symlink_to(host_dir / "secret.fasta")
    (mine / "evil_ann.tsv").symlink_to(host_dir / "ann.tsv")
    (mine / "evil_mods.txt").symlink_to(host_dir / "mods.txt")

    from topdown_agent.runtime import plan_run as plan_run_mod

    seen_checks: list[Path] = []
    monkeypatch.setattr(
        plan_run_mod.resource_check, "check_fasta",
        lambda path, *a, **kw: seen_checks.append(Path(path)) or [],
    )
    monkeypatch.setattr(
        plan_run_mod.resource_check, "check_ptm_file",
        lambda path: seen_checks.append(Path(path)) or [],
    )

    p_fasta = await plan_run(
        adapter,
        RunRequest(
            thread_id=TID,
            steps=[{"step_id": "dd", "tool": "decoy-database"}],
            raw_paths=["valid.mzML"],
            fasta_path="evil.fasta",
            by_user=True,
        ),
        submitting=True,
    )
    assert not p_fasta.valid and "INPUT_REFUSED" in p_fasta.codes()
    assert "host_only" not in _err_text(p_fasta) and "secret.fasta" not in _err_text(p_fasta)

    p_ann = await plan_run(
        adapter,
        RunRequest(
            thread_id=TID,
            steps=[{"step_id": "s1", "tool": "msconvert"}],
            raw_paths=["valid.mzML"],
            annotation_path="evil_ann.tsv",
            by_user=True,
        ),
        submitting=True,
    )
    assert not p_ann.valid and "INPUT_REFUSED" in p_ann.codes()
    assert "host_only" not in _err_text(p_ann) and "ann.tsv" not in _err_text(p_ann)

    p_param = await plan_run(
        adapter,
        RunRequest(
            thread_id=TID,
            steps=[{"step_id": "tp", "tool": "toppic", "params": {"variable_ptm_file_name": "evil_mods.txt"}}],
            raw_paths=["valid.mzML"],
            by_user=True,
        ),
        submitting=True,
    )
    assert not p_param.valid and "INPUT_REFUSED" in p_param.codes()
    assert "host_only" not in _err_text(p_param) and "mods.txt" not in _err_text(p_param)

    p_draft = await plan_run(
        adapter,
        RunRequest(
            thread_id=TID,
            steps=[{"step_id": "dd", "tool": "decoy-database"}],
            raw_paths=["valid.mzML"],
            fasta_path="evil.fasta",
        ),
        submitting=False,
    )
    assert p_draft is not None
    assert seen_checks == []


@pytest.mark.asyncio
async def test_plan_run_refuses_secret_and_cross_session_workspace_symlinks(escape_ctx) -> None:
    adapter, _, paths = escape_ctx
    mine = paths["mine"]
    (mine / "key.mzML").symlink_to(paths["state"] / "secrets" / "models" / "api.key")
    (mine / "other.mzML").symlink_to(paths["theirs"] / "other.mzML")
    for link_name in ("key.mzML", "other.mzML"):
        plan = await plan_run(
            adapter,
            RunRequest(
                thread_id=TID,
                steps=[{"step_id": "s1", "tool": "msconvert"}],
                raw_paths=[link_name],
                by_user=True,
            ),
            submitting=True,
        )
        assert not plan.valid and "INPUT_REFUSED" in plan.codes()
        assert "api.key" not in _err_text(plan) and "theirs" not in _err_text(plan)


@pytest.mark.asyncio
async def test_plan_run_allows_in_workspace_registered_shared_exec_prefix_and_external_inputs(
    escape_ctx, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    adapter, threads, paths = escape_ctx
    mine, sessions = paths["mine"], paths["sessions"]
    reg_dir = tmp_path / "registered_data"
    reg_dir.mkdir()
    reg_raw = reg_dir / "reg.mzML"
    reg_raw.write_bytes(MZML_STUB)
    await threads.add_data_roots(TID, [str(reg_dir.resolve())])

    (mine / "reg_alias.mzML").symlink_to(reg_raw)
    (mine / "shared_up.mzML").symlink_to(sessions / "uploads" / "up.mzML")
    (mine / "shared.fasta").symlink_to(sessions / "baselines" / "shared.fasta")
    (mine / "exec_alias.fasta").symlink_to(paths["exec_dir"] / "exec.fasta")
    monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([str(paths["exec_dir"])]))

    direct_plat = tmp_path / "platform_dir" / "direct.mzML"
    direct_plat.parent.mkdir()
    direct_plat.write_bytes(MZML_STUB)

    for raw_arg, fasta_arg in [
        ("in_link.mzML", "shared.fasta"),
        ("reg_alias.mzML", "exec_alias.fasta"),
        ("shared_up.mzML", "shared.fasta"),
        (str(direct_plat), "shared.fasta"),
    ]:
        plan = await plan_run(
            adapter,
            RunRequest(
                thread_id=TID,
                steps=[{"step_id": "s1", "tool": "msconvert"}],
                raw_paths=[raw_arg],
                fasta_path=fasta_arg,
                by_user=True,
            ),
            submitting=True,
        )
        assert plan.valid, f"expected valid plan for {raw_arg}/{fasta_arg}: {plan.errors}"


@pytest.mark.asyncio
async def test_plan_run_desktop_allows_external_sibling_while_keeping_escape_and_secret_blocks(
    escape_ctx, monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter, _, paths = escape_ctx
    mine, sessions, host_dir, state = paths["mine"], paths["sessions"], paths["host_dir"], paths["state"]
    sibling = sessions / "external"
    sibling.mkdir()
    sib_raw = sibling / "ok.mzML"
    sib_raw.write_bytes(MZML_STUB)
    (mine / "esc_host.mzML").symlink_to(host_dir / "host.mzML")

    monkeypatch.delenv("STUDIO_THREAD_WORKSPACE_ROOT", raising=False)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(sessions))
    monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "desktop")

    before_roots = dict((await adapter.path_context(TID)).roots)
    req_ok = RunRequest(
        thread_id=TID, steps=[{"step_id": "s1", "tool": "msconvert"}],
        raw_paths=[str(sib_raw)], by_user=True, read_only=True,
    )
    preflight = await plan_run(adapter, req_ok, submitting=True)
    assert preflight.valid, preflight.errors
    assert (await adapter.path_context(TID)).roots == before_roots

    submitted = await plan_run(
        adapter,
        RunRequest(
            thread_id=TID, steps=[{"step_id": "s1", "tool": "msconvert"}],
            raw_paths=[str(sib_raw)], by_user=True,
        ),
        submitting=True,
    )
    assert submitted.valid, submitted.errors
    assert set((await adapter.path_context(TID)).roots.values()) == {mine, sibling}

    for bad_arg in ("esc_host.mzML", str(state / "secrets" / "models" / "api.key")):
        blocked = await plan_run(
            adapter,
            RunRequest(
                thread_id=TID, steps=[{"step_id": "s1", "tool": "msconvert"}],
                raw_paths=[bad_arg], by_user=True, read_only=True,
            ),
            submitting=True,
        )
        assert not blocked.valid and "INPUT_REFUSED" in blocked.codes(), (bad_arg, blocked.errors)

    monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "sandbox")
    sandbox_blocked = await plan_run(adapter, req_ok, submitting=True)
    assert not sandbox_blocked.valid and "INPUT_REFUSED" in sandbox_blocked.codes()


def _sibling_chain_spec(sib_raw: Path, sib_meta_src: Path, sib_err: Path) -> ToolSpec:
    code = (
        "import os, pathlib\n"
        "assert pathlib.Path('ok.mzML').exists()\n"
        "assert pathlib.Path('linked.mzML').is_symlink()\n"
        "assert pathlib.Path('.meta/psm.bin').read_text(encoding='utf-8') == 'SIB_META\\n'\n"
        "pathlib.Path('result.tsv').write_text('col\\n1\\n', encoding='utf-8')\n"
        "if not os.path.lexists('out_alias.mzML'):\n"
        f"    os.symlink({str(sib_raw)!r}, 'out_alias.mzML')\n"
        "if not os.path.lexists('tool.error.txt'):\n"
        f"    os.symlink({str(sib_err)!r}, 'tool.error.txt')\n"
    )
    return ToolSpec(
        name="msconvert", default_binary=sys.executable, version="1",
        supported_input_extensions=(".mzML",), param_defs={}, expected_output_patterns=("result.tsv", "out_alias.mzML"),
        staged_input_indexes=(0,), inputs=(InputRole(role="spectrum", extensions=(".mzML",), place="link"),),
        hooks={
            "parse_progress": lambda *_a: None, "validate_inputs": lambda *_a: None,
            "validate_outputs": lambda o, _p=None: [
                str(Path(o) / n) for n in ("result.tsv", "out_alias.mzML") if (Path(o) / n).exists()
            ],
        },
        build_command=lambda _p, _i, o: stepplan.StepPlan((
            stepplan.SeedMeta(str(sib_meta_src), str(o)),
            stepplan.Link(str(sib_raw), str(Path(o) / "linked.mzML")),
            stepplan.run([sys.executable, "-c", code]),
        )),
    )


@pytest.mark.asyncio
async def test_desktop_external_sibling_full_chain_passes_and_sandbox_refuses_all_stages(
    escape_ctx, monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter, _, paths = escape_ctx
    mine, sessions, host_dir, state = paths["mine"], paths["sessions"], paths["host_dir"], paths["state"]
    sibling = sessions / "external_full"
    (sibling / "up" / ".meta").mkdir(parents=True)
    (sibling / "up" / ".meta" / "psm.bin").write_text("SIB_META\n", encoding="utf-8")
    sib_raw, sib_err = sibling / "ok.mzML", sibling / "sib.error.txt"
    sib_raw.write_bytes(MZML_STUB)
    sib_err.write_text("ERROR: sibling diagnostic\n", encoding="utf-8")
    (mine / "esc_host.mzML").symlink_to(host_dir / "host.mzML")

    monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "desktop")
    monkeypatch.setenv("STUDIO_TOOL_SANDBOX_DISABLED", "1")
    req_pre = RunRequest(
        thread_id=TID, steps=[{"step_id": "s1", "tool": "msconvert"}],
        raw_paths=[str(sib_raw)], by_user=True, read_only=True,
    )
    assert (await plan_run(adapter, req_pre, submitting=True)).valid
    assert (await plan_run(adapter, RunRequest(
        thread_id=TID, steps=[{"step_id": "s1", "tool": "msconvert"}], raw_paths=[str(sib_raw)], by_user=True,
    ), submitting=True)).valid

    out = mine / ".msryzen" / "runs" / "desktop-chain"
    spec = _sibling_chain_spec(sib_raw, sibling / "up", sib_err)
    cfg = ToolServiceConfig(heartbeat_interval=0.05, log_flush_interval=0.05, kill_grace_seconds=1.0)
    res = await runner.run_tool_process(
        spec, (InputSpec(path=str(sib_raw), input_type=InputType.PRIMARY, name=sib_raw.name),),
        out, {"binary_path": sys.executable, "run_id": "full-1", "_workspace_root": str(mine)}, cfg,
    )
    assert res.status == "completed", res.error_message
    assert (out / "linked.mzML").is_symlink() and (out / "out_alias.mzML").is_symlink()
    assert engine._sanitize_output_symlinks(
        out, workspace_root=mine, allowed_links={}, forbidden_symlinks=frozenset(),
    ) == 0
    obs_outs = {o["path"]: o for o in res.metadata["execution"]["observation"]["outputs"]}
    assert obs_outs[str(out / "result.tsv")]["exists"] and obs_outs[str(out / "out_alias.mzML")]["exists"]
    assert failure_words.from_sources(["tool.error.txt"], out, workspace_root=mine) == [
        "[tool.error.txt] ERROR: sibling diagnostic"
    ]
    for bad in ("esc_host.mzML", str(state / "secrets" / "models" / "api.key")):
        assert "INPUT_REFUSED" in (await plan_run(adapter, RunRequest(
            thread_id=TID, steps=[{"step_id": "s1", "tool": "msconvert"}],
            raw_paths=[bad], by_user=True, read_only=True,
        ), submitting=True)).codes()

    monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "sandbox")
    assert "INPUT_REFUSED" in (await plan_run(adapter, req_pre, submitting=True)).codes()
    with pytest.raises(staging.RemovalRefused, match="cross-session workspace path"):
        staging_io._prepare_inputs(
            spec, (InputSpec(path=str(sib_raw), input_type=InputType.PRIMARY, name=sib_raw.name),),
            out, workspace_root=mine,
        )
    with pytest.raises(ProgramLocationRefused, match="cross-session workspace path"):
        stepplan.do_local(stepplan.SeedMeta(str(sibling / "up"), str(out), workspace_root=str(mine)))
    res_sbx = await runner.run_tool_process(
        _sibling_chain_spec(sib_raw, sibling / "up", sib_err), (),
        mine / ".msryzen" / "runs" / "sbx-chain",
        {"binary_path": sys.executable, "run_id": "sbx-1", "_workspace_root": str(mine)}, cfg,
    )
    assert res_sbx.status == "failed" and res_sbx.error_code == "TOOL_LOCATION_REFUSED"
    assert observation.collect(
        tool="msconvert", status="completed", exit_code=0, elapsed_seconds=0.1,
        output_files=(str(out / "out_alias.mzML"),), output_root=out,
        log_file=out / "msconvert_stdout.log", runtime_params={"_workspace_root": str(mine)},
    )["outputs"][0]["exists"] is False
    assert failure_words.from_sources(["tool.error.txt"], out, workspace_root=mine) == []
    assert engine._sanitize_output_symlinks(
        out, workspace_root=mine, allowed_links={}, forbidden_symlinks=frozenset(),
    ) >= 1
    assert not os.path.lexists(out / "out_alias.mzML")

