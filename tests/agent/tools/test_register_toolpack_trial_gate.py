"""Red/green and equivalence tests for draft trial-run gating at register_toolpack."""
from __future__ import annotations

import json
import shutil
import stat
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
import yaml
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from tests import _trust_doubles
from tests.helpers.state import seed_thread, state_env
from topdown_agent.agent import approval, continuation
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools import build_agent_tools
from topdown_agent.agent.tools.toolpack import build_toolpack_tools
from topdown_agent.runtime import state_db
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.thread_store import ThreadStore
from topdown_agent.service import pack_verification, tool_settings
from topdown_agent.service.service import ToolService
from topdown_agent.workspace import Workspace, WorkspaceResolver

_FIXTURES = Path(__file__).resolve().parents[2] / "data" / "toolpack_trial_gate"
_TID = "thr-trial-gate"
_CFG = {"configurable": {"thread_id": _TID}}
_STEPS_DRAFT = ".msryzen/toolpacks/trial-steps-engine"


def _resolver_for(ws_obj: Workspace, data_roots: list[str] | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        for_thread=AsyncMock(return_value=ws_obj),
        root_for_thread=AsyncMock(return_value=Path(ws_obj.root)),
        data_roots=AsyncMock(return_value=list(data_roots or [])),
    )


def _copy_fixture_pack(
    ws: Path,
    pack_name: str,
    *,
    name_override: str | None = None,
    version_override: str | None = None,
    manifest_mutator=None,
) -> Path:
    src_suite = _FIXTURES / pack_name / "1.0"
    suite_doc = yaml.safe_load((src_suite / "suite.yml").read_text(encoding="utf-8"))
    meta_doc = yaml.safe_load((src_suite / "tools" / pack_name / "meta.yml").read_text(encoding="utf-8"))
    if manifest_mutator is not None:
        manifest_mutator(meta_doc)
    target_name = name_override or str(meta_doc["id"])
    ver = version_override or str(suite_doc.get("version", "1.0"))
    suite_doc["id"] = target_name
    suite_doc["version"] = ver
    meta_doc["id"] = target_name
    suite_dir = ws / ".msryzen" / "toolpacks" / target_name / ver
    tool_dir = suite_dir / "tools" / target_name
    if suite_dir.exists():
        shutil.rmtree(suite_dir)
    shutil.copytree(src_suite / "tools" / pack_name, tool_dir)
    (suite_dir / "suite.yml").write_text(yaml.safe_dump(suite_doc, sort_keys=False), encoding="utf-8")
    (tool_dir / "meta.yml").write_text(yaml.safe_dump(meta_doc, sort_keys=False), encoding="utf-8")
    for exe in (tool_dir / "bin").glob("*") if (tool_dir / "bin").is_dir() else ():
        if exe.is_file():
            exe.chmod(exe.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return suite_dir


def _copy_sample_inputs(dest_dir: Path) -> tuple[Path, Path]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    mzml = dest_dir / "sample_a.mzML"
    fasta = dest_dir / "db.fasta"
    shutil.copy2(_FIXTURES / "inputs" / "sample_a.mzml.txt", mzml)
    shutil.copy2(_FIXTURES / "inputs" / "db.fasta", fasta)
    return mzml, fasta


@pytest_asyncio.fixture
async def real_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ws = tmp_path / "ws"
    ws.mkdir()
    studio = tmp_path / "studio"
    studio.mkdir()
    state_env(monkeypatch, tmp_path)        # JobManager.create opens the process state directory
    monkeypatch.setenv("STUDIO_WORKSPACE", str(studio))
    monkeypatch.delenv("STUDIO_DEMO_PRESETS", raising=False)
    _trust_doubles.confirm(monkeypatch, tmp_path / "trust", "python3")
    await state_db.aclose_stores()

    svc = ToolService()
    jm = JobManager.create(svc, ws)
    await jm._store.initialize()
    await seed_thread(jm._store, _TID, ws)
    adapter = AgentAdapter(jm, svc, ws, resolver=WorkspaceResolver(ThreadStore(jm._store.database)))
    try:
        yield ws, studio, svc, jm, adapter
    finally:
        await state_db.aclose_stores()


def _tools_by_name(adapter: AgentAdapter) -> dict[str, object]:
    out = {t.name: t for t in build_agent_tools(adapter)}
    for t in build_toolpack_tools(adapter):
        out[t.name] = t
    return out


async def _run_single_draft_workflow(
    adapter: AgentAdapter,
    tool_name: str,
    datasets: list[str],
    *,
    tab_id: str | None = None,
) -> tuple[dict, str]:
    tools = _tools_by_name(adapter)
    edit_tool = tools["edit_workflow"]
    run_tool = tools["run_workflow"]
    if tab_id is None:
        edited = json.loads(await edit_tool.ainvoke({
            "new_tab": True,
            "ops": [{"op": "add_step", "step_id": "search_one", "tool": tool_name}],
        }, _CFG))
        assert edited["ok"] is True, edited
        tab_id = edited["data"]["tab_id"]
    run_env = json.loads(await run_tool.ainvoke({
        "action": "start",
        "tab_id": tab_id,
        "scope": "all",
        "datasets": datasets,
        "wait": True,
    }, _CFG))
    return run_env, tab_id


@pytest.mark.asyncio
async def test_premature_registration_refused_at_approval_and_execution_when_inputs_exist(
    real_env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """runCases6 trajectory: draft without example/ cannot register before a trial run when workspace has inputs."""
    ws, studio, _svc, _jm, adapter = real_env
    draft = _copy_fixture_pack(ws, "trial-steps-engine")
    _copy_sample_inputs(ws / "data")

    tools = _tools_by_name(adapter)
    reg_tool = tools["register_toolpack"]

    # 1. Approval card builder must refuse before creating any card
    card, err = await approval.build_register_toolpack_approval(
        adapter, {"path": ".msryzen/toolpacks/trial-steps-engine"}, _TID, "tc-premature-1",
    )
    assert card is None
    assert isinstance(err, dict) and err["ok"] is False
    msg_l = err["message"].lower()
    assert "run_workflow" in err["next_step"]
    assert "trial" in msg_l or "试跑" in err["message"]
    assert draft.is_dir()
    assert not (tool_settings.user_packs_dir() / "trial-steps-engine").exists()

    # 2. Direct tool invocation and replace=True must also refuse identically
    for replace_flag in (False, True):
        res = json.loads(await reg_tool.ainvoke(
            {"path": ".msryzen/toolpacks/trial-steps-engine", **({"replace": True} if replace_flag else {})},
            _CFG,
        ))
        assert res["ok"] is False, res
        assert "run_workflow" in res["next_step"]
        assert draft.is_dir()

    # 3. Inputs in a data directory the user added outside ws.root must also activate the gate
    ws_exposed = tmp_path / "ws_ro"
    ws_exposed.mkdir()
    _copy_fixture_pack(ws_exposed, "trial-steps-engine")
    ro_dir = tmp_path / "readonly_inputs"
    _copy_sample_inputs(ro_dir)
    ro_ws = Workspace(str(ws_exposed))
    adapter_ro = AgentAdapter(
        adapter._jm, adapter._svc, ws_exposed,
        resolver=_resolver_for(ro_ws, [str(ro_dir.resolve())]),
    )
    card_ro, err_ro = await approval.build_register_toolpack_approval(
        adapter_ro, {"path": ".msryzen/toolpacks/trial-steps-engine"}, _TID, "tc-ro-1",
    )
    assert card_ro is None and err_ro is not None and err_ro["ok"] is False
    assert "run_workflow" in err_ro["next_step"]


@pytest.mark.asyncio
async def test_failed_and_zero_record_trial_runs_do_not_unlock_registration(
    real_env,
) -> None:
    """Failed run or COMPLETED run with zero records on required output must still refuse registration."""
    ws, _studio, _svc, _jm, adapter = real_env
    draft = _copy_fixture_pack(ws, "trial-steps-engine")
    mzml, fasta = _copy_sample_inputs(ws / "data")
    tools = _tools_by_name(adapter)
    reg_tool = tools["register_toolpack"]

    # 1. Failing draft script -> FAILED workflow run -> registration still refused
    search_py = draft / "tools" / "trial-steps-engine" / "scripts" / "search.py"
    orig_script = search_py.read_text(encoding="utf-8")
    search_py.write_text("import sys\nraise SystemExit(1)\n", encoding="utf-8")
    fail_env, tab_id = await _run_single_draft_workflow(
        adapter, "trial-steps-engine", [str(mzml), str(fasta)],
    )
    assert fail_env["ok"] is False
    assert fail_env["status"] == "FAILED"
    res_after_fail = json.loads(await reg_tool.ainvoke({"path": ".msryzen/toolpacks/trial-steps-engine"}, _CFG))
    assert res_after_fail["ok"] is False

    # 2. COMPLETED exit 0 but writes header-only 0-record required TSV -> still refused
    search_py.write_text(
        "import pathlib, sys\n"
        "out = pathlib.Path(sys.argv[-1])\n"
        "out.parent.mkdir(parents=True, exist_ok=True)\n"
        "out.write_text('id\\tscore\\n', encoding='utf-8')\n",
        encoding="utf-8",
    )
    zero_env, _ = await _run_single_draft_workflow(
        adapter, "trial-steps-engine", [str(mzml), str(fasta)], tab_id=tab_id,
    )
    assert zero_env["ok"] is True and zero_env["status"] == "COMPLETED"
    assert zero_env["data"]["output_summary"]["has_zero_records"] is True
    res_after_zero = json.loads(await reg_tool.ainvoke({"path": ".msryzen/toolpacks/trial-steps-engine"}, _CFG))
    assert res_after_zero["ok"] is False

    # Restore valid script, verify still blocked until re-run on current content
    search_py.write_text(orig_script, encoding="utf-8")
    assert json.loads(await reg_tool.ainvoke({"path": ".msryzen/toolpacks/trial-steps-engine"}, _CFG))["ok"] is False


async def _bind_demo_session(store, thread_id: str, ws: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Mark the conversation's workspace a managed demo workspace in the backend's own database."""
    monkeypatch.setenv("STUDIO_DEMO_PRESETS", "1")
    await ThreadStore(store.database).mark_demo(thread_id, str(ws))


@pytest.mark.asyncio
async def test_real_trial_run_unlocks_registration_and_claims_evidence_and_session_mode(
    real_env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """runCases7 #82-85 trajectory: real trial run unlocks register_toolpack and claims evidence."""
    ws, _studio, _svc, jm, adapter = real_env
    await _bind_demo_session(jm._store, _TID, ws, monkeypatch)
    draft = _copy_fixture_pack(ws, "trial-steps-engine")
    mzml, fasta = _copy_sample_inputs(ws / "data")
    tools = _tools_by_name(adapter)
    reg_tool = tools["register_toolpack"]

    run_env, _tab_id = await _run_single_draft_workflow(
        adapter, "trial-steps-engine", [str(mzml), str(fasta)],
    )
    assert run_env["ok"] is True and run_env["status"] == "COMPLETED", run_env

    # Approval card succeeds now
    card, err = await approval.build_register_toolpack_approval(
        adapter, {"path": ".msryzen/toolpacks/trial-steps-engine"}, _TID, "tc-ok-1",
    )
    assert err is None and card is not None

    # Execution succeeds and claims trial verification evidence instead of saying "unverified"
    reg_env = json.loads(await reg_tool.ainvoke({"path": ".msryzen/toolpacks/trial-steps-engine"}, _CFG))
    assert reg_env["ok"] is True and reg_env["kind"] == "toolpack_registered", reg_env
    assert not draft.exists()
    assert "nothing about it has been verified by a run yet" not in reg_env["message"]
    assert "still unverified" not in reg_env["message"].lower()
    assert "trial" in reg_env["message"].lower()
    assert run_env["data"]["job_group_id"] in reg_env["message"] or run_env["data"]["job_group_id"] in json.dumps(reg_env["data"])

    sess_root = tool_settings.session_registry_root(ws)
    assert sess_root is not None
    installed_dir = tool_settings.user_packs_dir(sess_root) / "trial-steps-engine" / "1.0"
    assert installed_dir.is_dir()
    assert pack_verification.state_of("trial-steps-engine", installed_dir, root=sess_root) == "passed"
    assessed = pack_verification.assess("trial-steps-engine", installed_dir, root=sess_root)
    assert assessed["state"] == "passed"
    assert assessed["basis"]["recorded_digest"] == pack_verification.digest_tree(installed_dir)


@pytest.mark.asyncio
async def test_editing_draft_after_trial_run_invalidates_by_content_hash_on_xml_config_pack(
    real_env,
) -> None:
    """runCases7 #258-277 trajectory: editing XML template/manifest without touching binary invalidates prior trial."""
    ws, studio, _svc, _jm, adapter = real_env
    draft = _copy_fixture_pack(ws, "trial-config-engine")
    mzml, fasta = _copy_sample_inputs(ws / "data")
    tools = _tools_by_name(adapter)
    reg_tool = tools["register_toolpack"]

    # Non-tabular XML output tool (required *.xml -> uncounted_files) must pass trial gate
    run_env, tab_id = await _run_single_draft_workflow(
        adapter, "trial-config-engine", [str(mzml), str(fasta)],
    )
    assert run_env["ok"] is True and run_env["status"] == "COMPLETED", run_env

    card_ok, err_ok = await approval.build_register_toolpack_approval(
        adapter, {"path": ".msryzen/toolpacks/trial-config-engine"}, _TID, "tc-cfg-1",
    )
    assert err_ok is None and card_ok is not None

    # Edit only sub-template.xml (bin/run_stub unchanged!) -> old trial digest is stale -> must refuse
    sub_tpl = draft / "tools" / "trial-config-engine" / "sub-template.xml"
    sub_tpl.write_text(
        '<defaults db="{{database}}" threads="{{threads}}" mode="edited" />\n',
        encoding="utf-8",
    )
    card_stale, err_stale = await approval.build_register_toolpack_approval(
        adapter, {"path": ".msryzen/toolpacks/trial-config-engine"}, _TID, "tc-cfg-2",
    )
    assert card_stale is None and err_stale is not None and err_stale["ok"] is False
    assert "run_workflow" in err_stale["next_step"]
    res_stale = json.loads(await reg_tool.ainvoke({"path": ".msryzen/toolpacks/trial-config-engine"}, _CFG))
    assert res_stale["ok"] is False
    assert not (tool_settings.user_packs_dir() / "trial-config-engine").exists()

    # Re-run workflow on the edited draft -> unlocks registration again
    rerun_env, _ = await _run_single_draft_workflow(
        adapter, "trial-config-engine", [str(mzml), str(fasta)], tab_id=tab_id,
    )
    assert rerun_env["ok"] is True and rerun_env["status"] == "COMPLETED"
    res_final = json.loads(await reg_tool.ainvoke({"path": ".msryzen/toolpacks/trial-config-engine"}, _CFG))
    assert res_final["ok"] is True and res_final["kind"] == "toolpack_registered"
    installed_dir = tool_settings.user_packs_dir() / "trial-config-engine" / "1.0"
    assert pack_verification.state_of("trial-config-engine", installed_dir) == "passed"


@pytest.mark.asyncio
async def test_reopen_and_replace_paths_cannot_bypass_trial_gate(
    real_env,
) -> None:
    """Both reopen->edit->register and direct replace=True must enforce the current-digest trial gate."""
    ws, studio, _svc, _jm, adapter = real_env
    draft = _copy_fixture_pack(ws, "trial-steps-engine")
    mzml, fasta = _copy_sample_inputs(ws / "data")
    tools = _tools_by_name(adapter)
    reg_tool = tools["register_toolpack"]

    # Initial valid trial & registration
    run_env, tab_id = await _run_single_draft_workflow(
        adapter, "trial-steps-engine", [str(mzml), str(fasta)],
    )
    assert run_env["ok"] is True
    first_reg = json.loads(await reg_tool.ainvoke({"path": ".msryzen/toolpacks/trial-steps-engine"}, _CFG))
    assert first_reg["ok"] is True

    # Reopen moves installed pack back to workspace draft
    reopen_card, reopen_err = await approval.build_register_toolpack_approval(
        adapter, {"action": "reopen", "path": ".msryzen/toolpacks/trial-steps-engine"}, _TID, "tc-reopen",
    )
    assert reopen_err is None and reopen_card is not None
    reopen_res = json.loads(await reg_tool.ainvoke(
        {"action": "reopen", "path": ".msryzen/toolpacks/trial-steps-engine"}, _CFG,
    ))
    assert reopen_res["ok"] is True and reopen_res["kind"] == "toolpack_reopened"
    assert draft.is_dir()

    # Edit draft content after reopen -> must NOT bypass gate
    shutil.rmtree(ws / ".msryzen" / "toolpacks" / "trial-steps-engine")
    _copy_fixture_pack(ws, "trial-steps-engine", version_override="1.1")
    for args in (
        {"path": ".msryzen/toolpacks/trial-steps-engine"},
        {"path": ".msryzen/toolpacks/trial-steps-engine", "replace": True},
    ):
        card, err = await approval.build_register_toolpack_approval(adapter, args, _TID, "tc-reopen-reg")
        assert card is None and err is not None and err["ok"] is False
        exec_res = json.loads(await reg_tool.ainvoke(args, _CFG))
        assert exec_res["ok"] is False

    # Re-trial v1.1, register, then overwrite via direct replace=True with un-trialed v1.2 draft
    rerun, _ = await _run_single_draft_workflow(
        adapter, "trial-steps-engine", [str(mzml), str(fasta)], tab_id=tab_id,
    )
    assert rerun["ok"] is True
    assert json.loads(await reg_tool.ainvoke({"path": ".msryzen/toolpacks/trial-steps-engine"}, _CFG))["ok"] is True

    # Now write an altered v1.2 draft directly and try replace=True without running v1.2
    _copy_fixture_pack(ws, "trial-steps-engine", version_override="1.2")
    card_rep, err_rep = await approval.build_register_toolpack_approval(
        adapter, {"path": ".msryzen/toolpacks/trial-steps-engine", "replace": True}, _TID, "tc-rep-unrun",
    )
    assert card_rep is None and err_rep is not None and err_rep["ok"] is False
    exec_rep = json.loads(await reg_tool.ainvoke(
        {"path": ".msryzen/toolpacks/trial-steps-engine", "replace": True}, _CFG,
    ))
    assert exec_rep["ok"] is False
    # Existing v1.1 installation must stay intact
    installed_suite = yaml.safe_load(
        (tool_settings.user_packs_dir() / "trial-steps-engine" / "1.1" / "suite.yml").read_text(encoding="utf-8")
    )
    assert installed_suite["version"] == "1.1"


@pytest.mark.asyncio
async def test_equivalence_when_no_trial_inputs_or_bundled_example_or_ignored_dirs(
    real_env,
) -> None:
    """Unaffected scenarios match 698dab4f behavior verbatim (no inputs, internal dirs, or bundled example)."""
    ws, studio, _svc, _jm, adapter = real_env
    tools = _tools_by_name(adapter)
    reg_tool = tools["register_toolpack"]

    # 1. No inputs anywhere in workspace (+ unrelated notes.md + internal .msryzen/state/registry/other files)
    _copy_fixture_pack(ws, "trial-steps-engine")
    (ws / "README.md").write_text("just notes\n", encoding="utf-8")
    (ws / ".run").mkdir(parents=True, exist_ok=True)
    (ws / ".run" / "ignored.mzML").write_text("x", encoding="utf-8")
    (ws / ".run" / "ignored.fasta").write_text(">x\nM\n", encoding="utf-8")
    # Also another pack under toolpacks/ containing matching files must be ignored
    other = ws / ".msryzen" / "toolpacks" / "other-pack"
    other.mkdir(parents=True)
    (other / "sample.mzML").write_text("x", encoding="utf-8")
    (other / "db.fasta").write_text(">x\nM\n", encoding="utf-8")

    card_noin, err_noin = await approval.build_register_toolpack_approval(
        adapter, {"path": ".msryzen/toolpacks/trial-steps-engine"}, _TID, "tc-eq-1",
    )
    assert err_noin is None and card_noin is not None
    reg_noin = json.loads(await reg_tool.ainvoke({"path": ".msryzen/toolpacks/trial-steps-engine"}, _CFG))
    assert reg_noin["ok"] is True
    assert set(reg_noin["data"].keys()) == {"tool", "enabled", "smoke", "draft_path", "draft_removed"}
    assert "nothing about it has been verified by a run yet" in reg_noin["message"]
    assert pack_verification.presence_of("trial-steps-engine") == "absent"

    # Clean up installed pack before testing bundled example equivalence
    assert json.loads(await reg_tool.ainvoke(
        {"action": "reopen", "path": ".msryzen/toolpacks/trial-steps-engine"}, _CFG,
    ))["ok"] is True
    shutil.rmtree(ws / ".msryzen" / "toolpacks" / "trial-steps-engine")

    # 2. Bundled example/example.yaml bypasses trial gate even when workspace has .mzML/.fasta inputs
    draft_ex = _copy_fixture_pack(ws, "trial-steps-engine")
    ex_dir = draft_ex / "tools" / "trial-steps-engine" / "example"
    ex_mzml, ex_fasta = _copy_sample_inputs(ex_dir)
    (ex_dir / "example.yaml").write_text(yaml.safe_dump({
        "inputs": [ex_mzml.name, ex_fasta.name],
        "params": {"threads": 1},
    }, sort_keys=False), encoding="utf-8")
    _copy_sample_inputs(ws / "data")

    card_ex, err_ex = await approval.build_register_toolpack_approval(
        adapter, {"path": ".msryzen/toolpacks/trial-steps-engine"}, _TID, "tc-eq-2",
    )
    assert err_ex is None and card_ex is not None and card_ex["toolpack"]["has_example"] is True
    reg_ex = json.loads(await reg_tool.ainvoke({"path": ".msryzen/toolpacks/trial-steps-engine"}, _CFG))
    assert reg_ex["ok"] is True
    assert set(reg_ex["data"].keys()) == {"tool", "enabled", "smoke", "draft_path", "draft_removed"}
    assert reg_ex["data"]["smoke"]["ran"] is True and reg_ex["data"]["smoke"]["ok"] is True
    assert "The example run passed." in reg_ex["message"]
    assert (tool_settings.user_packs_dir() / "trial-steps-engine").is_dir()


@pytest.mark.asyncio
async def test_windows_case_and_all_builtin_specs_zero_false_positives(
    real_env, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Windows-style mixed-case input suffixes trigger gate; empty workspaces never false-positive."""
    from topdown_agent.agent.tools.toolpack import _usable_workspace_inputs
    from topdown_agent.service.specs import TOOL_SPECS

    ws, _studio, _svc, _jm, adapter = real_env
    _copy_fixture_pack(ws, "trial-steps-engine")
    # Every existing TOOL_SPECS entry in an empty workspace (only draft dir inside ws) returns False.
    ws_obj = Workspace(str(ws))
    for spec in TOOL_SPECS.values():
        assert _usable_workspace_inputs(ws_obj, spec) is False, spec.name

    # Mixed-case extensions (.mzml / .FASTA) + backslash Windows path argument still gate cleanly.
    data = ws / "data"
    data.mkdir(parents=True, exist_ok=True)
    (data / "SAMPLE_UPPER.MZML").write_text("<mzML/>", encoding="utf-8")
    (data / "DB_LOWER.fasta").write_text(">p\nM\n", encoding="utf-8")
    monkeypatch.setattr("topdown_agent.agent.tools.toolpack.locate_draft", lambda root, raw: Path(root) / raw.replace("\\", "/"))
    card, err = await approval.build_register_toolpack_approval(
        adapter, {"path": r".msryzen\toolpacks\trial-steps-engine"}, _TID, "tc-win",
    )
    assert card is None and err is not None and err["ok"] is False
    assert err["error_code"] == "TRIAL_RUN_REQUIRED"


async def _run_replace_v1_to_v2_loop(
    adapter: AgentAdapter,
    ws: Path,
    svc: ToolService,
    installed_root: Path | None,
) -> None:
    """Shared end-to-end check for v1 registered -> v2 draft -> draft_tools trial -> replace=True."""
    tools = _tools_by_name(adapter)
    edit_tool = tools["edit_workflow"]
    run_tool = tools["run_workflow"]
    reg_tool = tools["register_toolpack"]
    mzml, fasta = _copy_sample_inputs(ws / "data")

    # Install v1 first via clean trial run + register
    draft_v1 = _copy_fixture_pack(ws, "trial-steps-engine")
    v1_run, tab_id = await _run_single_draft_workflow(
        adapter, "trial-steps-engine", [str(mzml), str(fasta)],
    )
    assert v1_run["ok"] is True and v1_run["status"] == "COMPLETED", v1_run
    reg_v1 = json.loads(await reg_tool.ainvoke({"path": ".msryzen/toolpacks/trial-steps-engine"}, _CFG))
    assert reg_v1["ok"] is True, reg_v1

    installed_dir = tool_settings.user_packs_dir(installed_root) / "trial-steps-engine" / "1.0"
    assert installed_dir.is_dir()
    v1_digest = pack_verification.digest_tree(installed_dir)

    # Create v2 draft in workspace: adds a new parameter and produces a distinct v2 marker output
    def _mutate_v2(manifest_data: dict) -> None:
        manifest_data.setdefault("params", []).append({
            "name": "v2_tag",
            "type": "str",
            "default": "default_tag",
            "description": "v2 custom tag",
        })
        manifest_data["run"]["steps"]["steps"][0]["args"] = [
            "binary", "script:scripts/search.py",
            "const:--threads", "param:threads",
            "const:--tag", "param:v2_tag",
            "input:spectra", "input:database", "output_file:{stem}.tsv",
        ]

    draft_v2 = _copy_fixture_pack(ws, "trial-steps-engine", version_override="2.0", manifest_mutator=_mutate_v2)
    (draft_v2 / "tools" / "trial-steps-engine" / "scripts" / "search.py").write_text(
        "import pathlib, sys\n"
        "if len(sys.argv) >= 2 and sys.argv[1] in {'--version', '-v'}:\n"
        "    print('trial-steps-engine 2.0')\n"
        "    raise SystemExit(0)\n"
        "args = list(sys.argv[1:])\n"
        "tag = 'default'\n"
        "while len(args) >= 2 and args[0].startswith('--'):\n"
        "    if args[0] == '--tag':\n"
        "        tag = args[1]\n"
        "    args = args[2:]\n"
        "out = pathlib.Path(args[2])\n"
        "out.parent.mkdir(parents=True, exist_ok=True)\n"
        "out.write_text(f'id\\tscore\\nv2_{tag}\\t1.0\\n', encoding='utf-8')\n",
        encoding="utf-8",
    )
    v2_digest = pack_verification.digest_tree(draft_v2)
    assert v2_digest != v1_digest

    # 0. reopen while draft exists refuses with TOOLPACK_DRAFT_EXISTS pointing to draft_tools + replace=True
    reopen_block = json.loads(await reg_tool.ainvoke(
        {"path": ".msryzen/toolpacks/trial-steps-engine", "action": "reopen"}, _CFG,
    ))
    assert reopen_block["ok"] is False and reopen_block["error_code"] == "TOOLPACK_DRAFT_EXISTS"
    assert "draft_tools" in reopen_block["next_step"]

    # 1. replace=True before v2 trial must refuse AND explicitly point to draft_tools=['trial-steps-engine']
    card_block, err_block = await approval.build_register_toolpack_approval(
        adapter, {"path": ".msryzen/toolpacks/trial-steps-engine", "replace": True}, _TID, "tc-v2-refuse",
    )
    assert card_block is None and err_block is not None and err_block["ok"] is False
    assert err_block["error_code"] == "TRIAL_RUN_REQUIRED"
    assert "draft_tools" in err_block["next_step"]
    assert "replace=True" in err_block["next_step"]

    # 2. Normal workflow run WITHOUT draft_tools still refuses shadowing and preserves installed v1
    shadow_fail = json.loads(await run_tool.ainvoke({
        "action": "start",
        "tab_id": tab_id,
        "scope": "all",
        "datasets": [str(mzml), str(fasta)],
        "wait": True,
    }, _CFG))
    assert shadow_fail["ok"] is False
    assert "shadow" in shadow_fail["message"].lower()
    assert "draft_tools" in shadow_fail["message"]
    assert pack_verification.digest_tree(installed_dir) == v1_digest

    # 3. Edit params on v2 schema + run trial with draft_tools=['trial-steps-engine']
    edit_v2 = json.loads(await edit_tool.ainvoke({
        "tab_id": tab_id,
        "draft_tools": ["trial-steps-engine"],
        "ops": [{"op": "set_params", "step_id": "search_one", "params": {"v2_tag": "custom_v2"}}],
    }, _CFG))
    assert edit_v2["ok"] is True, edit_v2
    assert not any("unknown" in str(w).lower() for e in edit_v2["data"]["applied"] for w in e.get("warnings", [])), edit_v2

    # Approval builder & fingerprint work cleanly with draft_tools
    run_args = {
        "action": "start",
        "tab_id": tab_id,
        "scope": "all",
        "datasets": [str(mzml), str(fasta)],
        "draft_tools": ["trial-steps-engine"],
        "wait": True,
    }
    run_card, run_err = await approval.build_run_workflow_approval(adapter, run_args, _TID, "tc-v2-run")
    assert run_err is None and run_card is not None

    trial_v2 = json.loads(await run_tool.ainvoke(run_args, _CFG))
    assert trial_v2["ok"] is True and trial_v2["status"] == "COMPLETED", trial_v2
    # Confirm v2 actually ran (not v1 / not reused v1): v2 wrote v2_custom_v2 into its output TSV
    trial_tsv = next((ws / trial_v2["data"]["output_dir"]).rglob("*.tsv"))
    assert "v2_custom_v2" in trial_tsv.read_text(encoding="utf-8")
    # Installed v1 was not mutated during trial run
    assert pack_verification.digest_tree(installed_dir) == v1_digest

    # 4. Now register_toolpack(..., replace=True) succeeds and installs v2 with trial verification
    reg_v2 = json.loads(await reg_tool.ainvoke({"path": _STEPS_DRAFT, "replace": True}, _CFG))
    assert reg_v2["ok"] is True and reg_v2["kind"] == "toolpack_registered", reg_v2
    assert not draft_v2.exists()
    installed_v2 = tool_settings.user_packs_dir(installed_root) / "trial-steps-engine" / "2.0"
    assert pack_verification.digest_tree(installed_v2) == v2_digest
    assert pack_verification.state_of("trial-steps-engine", installed_v2, root=installed_root) == "passed"
    assert "trial" in reg_v2["message"].lower()


@pytest.mark.asyncio
async def test_replace_update_via_draft_tools_succeeds_in_global_and_demo_session(
    real_env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-1: updating an already-registered pack completes draft_tools trial -> replace=True in global mode."""
    ws, _studio, svc, _jm, adapter = real_env
    await _run_replace_v1_to_v2_loop(adapter, ws, svc, installed_root=None)


@pytest.mark.asyncio
async def test_replace_update_via_draft_tools_succeeds_in_demo_session(
    real_env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-1: same replace=True draft_tools trial path works under Demo session registry."""
    ws, _studio, svc, jm, adapter = real_env
    await _bind_demo_session(jm._store, _TID, ws, monkeypatch)
    sess_root = tool_settings.session_registry_root(ws)
    assert sess_root is not None
    await _run_replace_v1_to_v2_loop(adapter, ws, svc, installed_root=sess_root)


@pytest.mark.asyncio
async def test_draft_tools_cannot_bypass_disabled_pack_or_shadow_builtin(
    real_env,
) -> None:
    """P1-1 security: draft_tools never runs a disabled user pack or shadows a built-in tool."""
    from topdown_agent.runtime.models import InputSpec, InputType
    from topdown_agent.service.models import InputError

    ws, _studio, svc, _jm, adapter = real_env
    mzml, fasta = _copy_sample_inputs(ws / "data")
    tools = _tools_by_name(adapter)
    reg_tool = tools["register_toolpack"]
    run_tool = tools["run_workflow"]
    edit_tool = tools["edit_workflow"]

    # Install v1 then disable it in settings; then place v2 draft in workspace
    _copy_fixture_pack(ws, "trial-steps-engine")
    v1_run, tab_id = await _run_single_draft_workflow(adapter, "trial-steps-engine", [str(mzml), str(fasta)])
    assert v1_run["ok"] is True
    assert json.loads(await reg_tool.ainvoke({"path": ".msryzen/toolpacks/trial-steps-engine"}, _CFG))["ok"] is True
    tool_settings.set_enabled("trial-steps-engine", False)

    dis_draft = _copy_fixture_pack(ws, "trial-steps-engine")
    dis_search = dis_draft / "tools" / "trial-steps-engine" / "scripts" / "search.py"
    dis_search.write_text(
        dis_search.read_text(encoding="utf-8") + "\n# modified disabled v2\n",
        encoding="utf-8",
    )
    # 0. Gate refusal when installed pack is disabled must NOT direct user to run_workflow
    dis_reg = json.loads(await reg_tool.ainvoke({"path": _STEPS_DRAFT, "replace": True}, _CFG))
    assert dis_reg["ok"] is False and dis_reg["error_code"] == "TRIAL_RUN_REQUIRED"
    assert "disabled" in dis_reg["message"].lower()

    # 1. Service._resolve_tool / submit must still refuse with TOOL_DISABLED even with draft_tools
    with pytest.raises(InputError) as exc_info:
        await svc.submit(
            "trial-steps-engine",
            [InputSpec(path=str(mzml), input_type=InputType.PRIMARY, name="spectra")],
            str(ws / "out_disabled"),
            workspace=str(ws),
            draft_tools=["trial-steps-engine"],
        )
    assert any(getattr(e, "code", None) == "TOOL_DISABLED" for e in getattr(exc_info.value, "errors", ()))

    # 2. run_workflow with draft_tools must also refuse a disabled pack
    dis_res = json.loads(await run_tool.ainvoke({
        "action": "start",
        "tab_id": tab_id,
        "scope": "all",
        "datasets": [str(mzml), str(fasta)],
        "draft_tools": ["trial-steps-engine"],
        "wait": True,
    }, _CFG))
    assert dis_res["ok"] is False

    # 3. Attempting to shadow a built-in tool via draft_tools must always fail
    _copy_fixture_pack(ws, "trial-steps-engine", name_override="toppic")

    # Built-in spec is never overwritten by a workspace draft, and shadow is refused
    from topdown_agent.service import registry as _reg
    v_shadow = _reg.view(ws, draft_tools=["toppic"])
    assert v_shadow.tools["toppic"].origin != "workspace"
    assert "shadow" in v_shadow.invalid.get("toppic", "").lower()

    bad_edit = json.loads(await edit_tool.ainvoke({
        "new_tab": True,
        "draft_tools": ["toppic"],
        "ops": [{"op": "add_step", "step_id": "s1", "tool": "toppic"}],
    }, _CFG))
    if bad_edit["ok"]:
        bad_run = json.loads(await run_tool.ainvoke({
            "action": "start",
            "tab_id": bad_edit["data"]["tab_id"],
            "scope": "all",
            "datasets": [str(mzml), str(fasta)],
            "draft_tools": ["toppic"],
            "wait": True,
        }, _CFG))
        assert bad_run["ok"] is False and "shadow" in bad_run["message"].lower()

    # 4. Baseline equivalence: run_core_fingerprint is unchanged when draft_tools is empty
    fp_default = approval.run_core_fingerprint(
        {"tab_id": tab_id, "steps": [], "edges": []},
        raw_paths=[], fasta_path=None, scope="forward",
        target_step_id=None, annotation_path=None, dataset_context={}, reused={},
    )
    fp_empty = approval.run_core_fingerprint(
        {"tab_id": tab_id, "steps": [], "edges": []},
        raw_paths=[], fasta_path=None, scope="forward",
        target_step_id=None, annotation_path=None, dataset_context={}, reused={},
        draft_tools=[],
    )
    fp_with = approval.run_core_fingerprint(
        {"tab_id": tab_id, "steps": [], "edges": []},
        raw_paths=[], fasta_path=None, scope="forward",
        target_step_id=None, annotation_path=None, dataset_context={}, reused={},
        draft_tools=["trial-steps-engine"],
    )
    assert fp_default == fp_empty
    assert fp_with != fp_default


@pytest.mark.asyncio
async def test_all_zero_records_without_required_true_cannot_satisfy_trial_gate(
    real_env,
) -> None:
    """P2-1: optional/unmarked structured output with all_zero_records=True must not unlock registration."""
    ws, _studio, _svc, _jm, adapter = real_env
    draft = _copy_fixture_pack(
        ws,
        "trial-steps-engine",
        manifest_mutator=lambda d: d.update(outputs=[{"pattern": "*.tsv", "type": "tsv"}]),
    )
    mzml, fasta = _copy_sample_inputs(ws / "data")
    tools = _tools_by_name(adapter)
    reg_tool = tools["register_toolpack"]

    # 1. Exit 0 writing a 0-byte TSV (outputs omits required: true -> has_zero_records=False, all_zero_records=True)
    search_py = draft / "tools" / "trial-steps-engine" / "scripts" / "search.py"
    orig_script = search_py.read_text(encoding="utf-8")
    search_py.write_text(
        "import pathlib, sys\n"
        "if len(sys.argv) >= 2 and sys.argv[1] in {'--version', '-v'}:\n"
        "    print('trial-steps-engine 1.0')\n"
        "    raise SystemExit(0)\n"
        "out = pathlib.Path(sys.argv[-1])\n"
        "out.parent.mkdir(parents=True, exist_ok=True)\n"
        "out.write_text('', encoding='utf-8')\n",
        encoding="utf-8",
    )
    empty_env, tab_id = await _run_single_draft_workflow(
        adapter, "trial-steps-engine", [str(mzml), str(fasta)],
    )
    assert empty_env["ok"] is True and empty_env["status"] == "COMPLETED"
    summary = empty_env["data"]["output_summary"]
    assert summary["has_zero_records"] is False
    assert summary["all_zero_records"] is True
    assert "Draft registration notice" not in empty_env["message"]

    card_empty, err_empty = await approval.build_register_toolpack_approval(
        adapter, {"path": ".msryzen/toolpacks/trial-steps-engine"}, _TID, "tc-allzero-0",
    )
    assert card_empty is None and err_empty is not None and err_empty["error_code"] == "TRIAL_RUN_REQUIRED"
    res_empty = json.loads(await reg_tool.ainvoke({"path": ".msryzen/toolpacks/trial-steps-engine"}, _CFG))
    assert res_empty["ok"] is False and res_empty["error_code"] == "TRIAL_RUN_REQUIRED"
    assert pack_verification.presence_of("trial-steps-engine") == "absent"

    # 2. Header-only TSV without required: true -> also all_zero_records=True -> must refuse
    search_py.write_text(
        "import pathlib, sys\n"
        "if len(sys.argv) >= 2 and sys.argv[1] in {'--version', '-v'}:\n"
        "    print('trial-steps-engine 1.0')\n"
        "    raise SystemExit(0)\n"
        "out = pathlib.Path(sys.argv[-1])\n"
        "out.parent.mkdir(parents=True, exist_ok=True)\n"
        "out.write_text('id\\tscore\\n', encoding='utf-8')\n",
        encoding="utf-8",
    )
    hdr_env, _ = await _run_single_draft_workflow(
        adapter, "trial-steps-engine", [str(mzml), str(fasta)], tab_id=tab_id,
    )
    assert hdr_env["ok"] is True and hdr_env["data"]["output_summary"]["all_zero_records"] is True
    assert "Draft registration notice" not in hdr_env["message"]
    res_hdr = json.loads(await reg_tool.ainvoke({"path": ".msryzen/toolpacks/trial-steps-engine"}, _CFG))
    assert res_hdr["ok"] is False and res_hdr["error_code"] == "TRIAL_RUN_REQUIRED"

    # 3. Real non-empty TSV record -> unlocks registration
    search_py.write_text(orig_script, encoding="utf-8")
    ok_env, _ = await _run_single_draft_workflow(
        adapter, "trial-steps-engine", [str(mzml), str(fasta)], tab_id=tab_id,
    )
    assert ok_env["ok"] is True and ok_env["data"]["output_summary"]["all_zero_records"] is False
    assert "Draft registration notice" in ok_env["message"]
    res_ok = json.loads(await reg_tool.ainvoke({"path": ".msryzen/toolpacks/trial-steps-engine"}, _CFG))
    assert res_ok["ok"] is True and res_ok["kind"] == "toolpack_registered"
    installed_dir = tool_settings.user_packs_dir() / "trial-steps-engine" / "1.0"
    assert pack_verification.state_of("trial-steps-engine", installed_dir) == "passed"


@pytest.mark.asyncio
async def test_bruker_dot_d_units_and_bfs_large_workspace_and_symlink_safety(
    real_env, tmp_path: Path,
) -> None:
    """P2-2: .d directory units (root, data directories) & BFS scan in large workspaces."""
    from topdown_agent.agent.tools.toolpack import _usable_workspace_inputs
    from topdown_agent.service import registry

    ws, _studio, _svc, _jm, adapter = real_env

    def _mutate_dot_d(manifest_data: dict) -> None:
        manifest_data["supported_input_extensions"] = [".d", ".fasta"]
        manifest_data["run"]["steps"]["inputs"]["spectra"]["suffixes"] = [".d"]
        manifest_data["inputs"][0] = {"role": "spectra", "type": "bruker_d", "extensions": [".d"]}

    _copy_fixture_pack(ws, "trial-steps-engine", manifest_mutator=_mutate_dot_d)

    view = registry.draft_view(ws)
    d_spec = view.tools["trial-steps-engine"]

    # Outside symlinked .d + db.fasta must NOT satisfy or escape containment
    outside = tmp_path / "outside_d_dir"
    (outside / "real.d").mkdir(parents=True)
    (outside / "real.d" / "analysis.tdf").write_text("binary", encoding="utf-8")
    data_dir = ws / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "db.fasta").write_text(">p\nM\n", encoding="utf-8")
    (data_dir / "link.d").symlink_to(outside / "real.d")
    assert _usable_workspace_inputs(Workspace(str(ws)), d_spec) is False
    (data_dir / "link.d").unlink()

    # 1. Real .d directory under ws.root triggers the gate
    sample_d = data_dir / "sample.d"
    sample_d.mkdir()
    (sample_d / "analysis.tdf").write_text("tdf-header", encoding="utf-8")
    assert _usable_workspace_inputs(Workspace(str(ws)), d_spec) is True

    tools = _tools_by_name(adapter)
    reg_tool = tools["register_toolpack"]
    refusal_d = json.loads(await reg_tool.ainvoke({"path": ".msryzen/toolpacks/trial-steps-engine"}, _CFG))
    assert refusal_d["ok"] is False and refusal_d["error_code"] == "TRIAL_RUN_REQUIRED"

    # 2. a .d inside a data directory the user added (outside ws.root) is also detected
    shutil.rmtree(sample_d)
    assert _usable_workspace_inputs(Workspace(str(ws)), d_spec) is False
    assert _usable_workspace_inputs(Workspace(str(ws)), d_spec, [str(outside.resolve())]) is True
    assert _usable_workspace_inputs(Workspace(str(ws)), d_spec,
                                    [str((outside / "real.d").resolve())]) is True

    # 3. Large workspace (>20k files in z_archive/ after a_data/) must not starve via LIFO DFS
    draft_mzml = _copy_fixture_pack(ws, "trial-config-engine")
    assert draft_mzml.is_dir()
    mzml_spec = registry.draft_view(ws).tools["trial-config-engine"]
    z_arch = ws / "z_archive"
    z_arch.mkdir()
    for i in range(21_500):
        (z_arch / f"noise_{i:05d}.txt").write_bytes(b"")
    a_data = ws / "a_data"
    a_data.mkdir()
    _copy_sample_inputs(a_data)
    assert _usable_workspace_inputs(Workspace(str(ws)), mzml_spec) is True

    refusal_bfs = json.loads(await reg_tool.ainvoke({"path": ".msryzen/toolpacks/trial-config-engine"}, _CFG))
    assert refusal_bfs["ok"] is False and refusal_bfs["error_code"] == "TRIAL_RUN_REQUIRED"
