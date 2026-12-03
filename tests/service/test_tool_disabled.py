"""A tool switched off in settings cannot run, whichever way it is submitted.

Tool management design §2.3: the view hides a disabled tool, but more than ten
call sites read TOOL_SPECS directly, so the refusal lives at the one point every
run passes — ToolService._resolve_tool.
"""
from __future__ import annotations


from pathlib import Path

import pytest
import pytest_asyncio
import yaml

from tests import _trust_doubles
from topdown_agent.runtime.dag_runner import submit_workflow
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.models import InputSpec, InputType
from topdown_agent.runtime.store import JobStore
from topdown_agent.service import service as service_module
from topdown_agent.service import tool_settings
from topdown_agent.service.models import ValidationError
from topdown_agent.service.service import ToolService
from topdown_agent.templates.loader import validate
from tests.helpers.state import make_job_store, seed_thread
from tests.service._toolyaml import write_tool_yaml

TH = "t-test"

DISABLED = "工具「MSBooster」已在设置中停用，启用后才能运行"

USER_PACK = {
    "schema_version": 1,
    "name": "user-demo",
    "version": "1.0",
    "default_binary": _trust_doubles.STAND_IN,
    "supported_input_extensions": [".fasta"],
    "expected_output_patterns": ["*_out.fasta"],
    "params": [{"name": "threads", "type": "int", "default": 1, "primary": True,
                "description": "threads"}],
    "command": {
        "param_style": "openms",
        "inputs": [{"role": "database", "flag": "-in", "extensions": [".fasta"]}],
        "output": {"flag": "-out", "name": "{stem}_out.fasta"},
    },
}


@pytest.fixture(autouse=True)
def _confirmed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The pack's program exists and is confirmed, as on a user's Windows machine
    (§5.1 rule 1; tests/_trust_doubles.py). The matrix itself stays on there."""
    _trust_doubles.confirm(monkeypatch, tmp_path / "trust-records", _trust_doubles.STAND_IN)


@pytest.fixture
def studio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    return tmp_path


@pytest_asyncio.fixture
async def store(tmp_path: Path):
    s = await make_job_store(tmp_path)
    await seed_thread(s, TH)
    yield s
    await s.close()


def _files(tmp_path: Path) -> tuple[Path, Path]:
    pin, mzml = tmp_path / "a.pin", tmp_path / "a.mzML"
    pin.write_text("SpecId\tLabel\n")
    mzml.write_text("<mzML/>")
    return pin, mzml


def test_the_label_is_what_the_message_names() -> None:
    from topdown_agent.service.specs import TOOL_SPECS
    assert tool_settings.disabled_message(TOOL_SPECS["msbooster"]) == DISABLED


async def test_single_step_submit_of_a_disabled_tool_is_refused(
        studio: Path, repo_tool_service: ToolService) -> None:
    """Acceptance 2, single-step path."""
    tool_settings.set_enabled("msbooster", False)
    pin, mzml = _files(studio)
    specs = [InputSpec(path=str(p), input_type=InputType.PRIMARY, name=p.stem) for p in (pin, mzml)]
    with pytest.raises(ValidationError) as caught:
        await repo_tool_service.submit("msbooster", specs, str(studio / "out"), {})
    assert DISABLED in str(caught.value)


async def test_a_dag_step_on_a_disabled_tool_fails_with_the_reason(
        studio: Path, store: JobStore, repo_tool_service: ToolService) -> None:
    """Acceptance 2, DAG path: dag_runner -> JobManager.submit_step -> ToolService.submit."""
    tool_settings.set_enabled("msbooster", False)
    pin, mzml = _files(studio)
    template = validate({
        "id": "t", "label": "t", "description": "t", "schema_version": 1,
        "steps": [{"step_id": "search", "tool": "msfragger-closed", "params": {}},
                  {"step_id": "s1", "tool": "msbooster", "params": {}}],
        "edges": [{"from": "search", "to": "s1"}],
    }, origin="user")
    jm = JobManager(service=repo_tool_service, workspace_root=studio, store=store,
                    lineage_store=LineageStore())
    ref = await submit_workflow(
        jm, template=template, raw_files=[str(mzml)], fasta_path=None,
        output_root=studio / "out",
        reused={"search": {"node_id": None, "source": "pinned",
                           "output_files": [str(pin)]}}, thread_id=TH
    )
    assert not ref.ok
    assert DISABLED in (ref.steps[-1].error or ""), ref.steps


def test_switching_off_a_tool_the_service_preresolves_does_not_break_startup(
        studio: Path, repo_tool_service: ToolService) -> None:
    tool_settings.set_enabled("msconvert", False)
    assert repo_tool_service.introspect("msconvert").name == "msconvert"


def test_a_leftover_workspace_draft_does_not_revive_a_disabled_user_pack(studio: Path) -> None:
    """The agent drafts a pack in its workspace, a person registers that folder in
    settings and later switches it off. The draft left behind must not keep the
    tool listed or runnable in the thread that wrote it."""
    from topdown_agent.service import registry
    from topdown_agent.service.toolpacks import ToolpackError

    for root in (studio / ".msryzen/state/registry", studio / "ws" / ".msryzen"):
        d = root / "toolpacks" / "user-demo"
        d.mkdir(parents=True)
        write_tool_yaml(d, yaml.safe_dump(USER_PACK, sort_keys=False))
    tool_settings.set_enabled("user-demo", False)

    view = registry.view(studio / "ws")
    assert "user-demo" not in view.tools
    assert "user-demo" in view.disabled
    assert "shadow" in view.invalid["user-demo"]
    with pytest.raises(ToolpackError, match="shadow"):
        ToolService()._resolve_tool("user-demo", workspace=studio / "ws")


async def test_a_user_pack_runs_with_its_directory_mounted_read_only(
        studio: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    d = studio / ".msryzen/state/registry" / "toolpacks" / "user-demo"
    d.mkdir(parents=True)
    write_tool_yaml(d, yaml.safe_dump(USER_PACK, sort_keys=False))
    fasta = studio / "db.fasta"
    fasta.write_text(">p\nPEPTIDE\n")
    seen: dict = {}

    async def fake_run(spec, inputs, out, params, config, **kw):
        seen["origin"], seen["extra_ro"] = spec.origin, kw["extra_ro"]

    monkeypatch.setattr(service_module, "run_tool_process", fake_run)
    handle = await ToolService().submit(
        "user-demo", [InputSpec(path=str(fasta), input_type=InputType.PRIMARY, name="db")],
        str(studio / "out"), {})
    await handle._task
    assert seen == {"origin": "user", "extra_ro": (str(d.resolve()),)}

    tool_settings.set_enabled("user-demo", False)
    with pytest.raises(ValidationError, match="已在设置中停用"):
        await ToolService().submit(
            "user-demo", [InputSpec(path=str(fasta), input_type=InputType.PRIMARY, name="db")],
            str(studio / "out2"), {})
