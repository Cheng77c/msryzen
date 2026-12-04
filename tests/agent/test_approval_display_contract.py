"""Display contract tests for every build_*_approval builder in agent/approval.py."""
from __future__ import annotations

import inspect
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio
import yaml

from tests.agent.test_run_workflow import TID, _FakeService, _tab
from tests.helpers.state import make_job_store, seed_thread
from tests.service._toolyaml import write_tool_yaml
from topdown_agent.agent import approval
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore

EXPECTED_BUILDERS = {
    "build_edit_workflow_approval",
    "build_run_workflow_approval",
    "build_register_toolpack_approval",
    "build_generic_approval",
}


@pytest_asyncio.fixture(name="workflow_adapter")
async def _workflow_adapter(tmp_path: Path) -> AsyncIterator[AgentAdapter]:
    store = await make_job_store(tmp_path)
    await seed_thread(store, TID, tmp_path)
    jm = JobManager(
        service=_FakeService(),
        workspace_root=tmp_path,
        store=store,
        lineage_store=LineageStore(),
    )
    yield AgentAdapter(jm, _FakeService(), tmp_path)
    await store.close()


def _has_readable_display_info(pending: dict[str, Any]) -> bool:
    """Return True when the pending approval carries non-empty display content."""
    if str(pending.get("rationale") or "").strip():
        return True
    toolpack = pending.get("toolpack")
    if isinstance(toolpack, dict) and str(toolpack.get("name") or "").strip():
        return True
    runner = pending.get("runner")
    if isinstance(runner, dict) and bool(runner.get("steps") or runner.get("plans")):
        return True
    edit = pending.get("workflow_edit")
    if isinstance(edit, dict) and bool(edit.get("ops") or edit.get("preset_issuance")):
        return True
    cancel = pending.get("cancel_target")
    return isinstance(cancel, dict) and any(str(v or "").strip() for v in cancel.values())


def test_all_build_approval_functions_are_enumerated() -> None:
    """Every build_*_approval function in approval.py must be covered by this contract suite."""
    actual = {
        name
        for name, _ in inspect.getmembers(approval, inspect.isfunction)
        if name.startswith("build_") and name.endswith("_approval")
    }
    assert actual == EXPECTED_BUILDERS


@pytest.mark.asyncio
async def test_edit_workflow_approval_carries_nonempty_rationale_and_structured_summary(
    workflow_adapter: AgentAdapter,
) -> None:
    """Ordinary and new-tab edit_workflow approvals never produce an empty rationale."""
    tab_id = await _tab(workflow_adapter)
    existing, err = await approval.build_edit_workflow_approval(
        workflow_adapter,
        {"tab_id": tab_id, "ops": [{"op": "remove_step", "step_id": "convert"}]},
        TID,
        "tc-edit-existing",
    )
    assert err is None and existing is not None
    assert existing["action"] == "edit_workflow"
    assert str(existing["rationale"]).strip() != ""
    assert _has_readable_display_info(existing)
    assert existing["workflow_edit"]["tab_id"] == tab_id
    assert existing["workflow_edit"]["new_tab"] is False

    opened, err_new = await approval.build_edit_workflow_approval(
        workflow_adapter,
        {
            "new_tab": True,
            "ops": [{"op": "add_step", "step_id": "conv", "tool": "msconvert"}],
        },
        TID,
        "tc-edit-new",
    )
    assert err_new is None and opened is not None
    assert str(opened["rationale"]).strip() != ""
    assert _has_readable_display_info(opened)
    assert opened["workflow_edit"]["new_tab"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tc_args",
    [
        {"action": "cancel"},
        {"action": "cancel", "target": "job_group", "id": "grp-7"},
        {"action": "cancel", "target": "node", "id": "step-1"},
        {"action": "exclude_and_continue", "id": "grp-7", "exclude": ["s1"]},
        {"action": "resume", "id": "grp-7"},
    ],
)
async def test_run_workflow_control_approvals_carry_nonempty_rationale(
    workflow_adapter: AgentAdapter,
    tc_args: dict[str, Any],
) -> None:
    """Cancel, exclude_and_continue, and resume approvals always carry readable text."""
    pending, err = await approval.build_run_workflow_approval(
        workflow_adapter, tc_args, TID, "tc-rw-ctrl",
    )
    assert err is None and pending is not None
    assert str(pending["rationale"]).strip() != ""
    assert _has_readable_display_info(pending)


@pytest.mark.asyncio
async def test_run_workflow_start_approval_carries_nonempty_rationale_and_steps(
    workflow_adapter: AgentAdapter, tmp_path: Path,
) -> None:
    """Start approvals include both runner steps and a non-empty summary rationale."""
    raw = tmp_path / "sample.raw"
    fasta = tmp_path / "db.fasta"
    raw.write_text("raw\n", encoding="utf-8")
    fasta.write_text(">p\nPEPTIDE\n", encoding="utf-8")
    tab_id = await _tab(workflow_adapter)
    pending, err = await approval.build_run_workflow_approval(
        workflow_adapter,
        {"action": "start", "tab_id": tab_id, "datasets": [str(raw), str(fasta)]},
        TID,
        "tc-rw-start",
    )
    assert err is None and pending is not None
    assert pending["action"] == "run_workflow"
    assert str(pending["rationale"]).strip() != ""
    assert len(pending["runner"]["steps"]) > 0
    assert _has_readable_display_info(pending)


@pytest.mark.asyncio
async def test_register_toolpack_approval_carries_structured_display_fields(
    workflow_adapter: AgentAdapter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """register_toolpack keeps rationale empty by design while providing structured toolpack fields."""
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "studio"))
    draft_dir = tmp_path / ".msryzen" / "toolpacks" / "demo-pack"
    draft_dir.mkdir(parents=True)
    pack = {
        "schema_version": 1,
        "name": "demo-pack",
        "version": "0.3",
        "label": "Demo Pack",
        "summary": "a declarative demo pack",
        "family": ["utility"],
        "default_binary": "/bin/true",
        "supported_input_extensions": [".fasta"],
        "expected_output_patterns": ["*_out.fasta"],
        "params": [{"name": "threads", "type": "int", "default": 1, "primary": True, "description": "threads"}],
        "command": {
            "param_style": "openms",
            "inputs": [{"role": "database", "flag": "-in", "extensions": [".fasta"]}],
            "output": {"flag": "-out", "name": "{stem}_out.fasta"},
        },
    }
    write_tool_yaml(draft_dir, yaml.safe_dump(pack, sort_keys=False))
    pending, err = await approval.build_register_toolpack_approval(
        workflow_adapter,
        {"action": "register", "path": ".msryzen/toolpacks/demo-pack"},
        TID,
        "tc-tp",
    )
    assert err is None and pending is not None
    assert pending["action"] == "register_toolpack"
    assert pending["rationale"] == ""
    assert pending["toolpack"]["name"] == "demo-pack"
    assert _has_readable_display_info(pending)


def test_generic_approval_never_emits_empty_rationale_and_attaches_bash_breakdown(
    tmp_path: Path,
) -> None:
    """Generic approvals guarantee a non-empty rationale and include bash sub-command details."""
    blank_card, err = approval.build_generic_approval(
        "write_file",
        {"path": "out.txt"},
        TID,
        "tc-gen-blank",
        category="op:write_file",
        reason="   ",
    )
    assert err is None
    assert str(blank_card["rationale"]).strip() != ""
    assert str(blank_card["permission"]["reason"]).strip() != ""
    assert _has_readable_display_info(blank_card)

    bash_card, bash_err = approval.build_generic_approval(
        "bash",
        {"commands": "ls -la && rm -rf build"},
        TID,
        "tc-gen-bash",
        category="bash:rm:rm",
        reason="`rm -rf build` needs confirmation",
        workspace_root=str(tmp_path),
    )
    assert bash_err is None
    assert str(bash_card["rationale"]).strip() != ""
    assert "bash" in bash_card
    flagged = [c for c in bash_card["bash"]["commands"] if c["decision"] != "allow"]
    assert any("rm -rf build" in c["text"] for c in flagged)
