"""S13 verify F1: the draft run path refuses a tool that is there but cannot be used.

`ToolService.validate` already refuses a broken tool, so nothing showed that the guard in
`JobManager._refuse_unready_draft` (which runs first, before a run row exists) does too.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.runtime.draft_manager import DraftManager
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.models import InputSpec, InputType
from topdown_agent.service import tool_settings, tool_status, tool_supply
from topdown_agent.service.models import InputError, ToolBinaryConfig, ToolServiceConfig
from topdown_agent.service.service import ToolService

TH = "t-test"

pytestmark = pytest.mark.asyncio


async def test_a_broken_program_leaves_the_draft_untouched(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "studio"))
    tool_supply._reset_for_tests()
    tool_status.invalidate()
    program = tmp_path / "msconvert-3.0.exe"
    program.write_text("#!/bin/sh\nexit 0\n")
    program.chmod(0o755)
    tool_settings.set_path("msconvert", str(program))          # the user's own program, version 3.0
    svc = ToolService(ToolServiceConfig(
        binaries={"msconvert": ToolBinaryConfig(
            binary="/nonexistent", launcher="", supported_versions=(">=9.0",))},
        bundled_tools=frozenset()))
    # a status query never reads the program (DEC-073): the first answer is "unverified" while the
    # background version read runs. Wait for that read (the explicit sync point), then ask again.
    tool_status.status(svc_spec(), svc)
    tool_supply.flush_versions()
    assert tool_status.status(svc_spec(), svc).state == "broken"

    store = await make_job_store(tmp_path)
    await seed_thread(store, TH)
    try:
        jm = JobManager(service=svc, workspace_root=tmp_path, store=store, lineage_store=LineageStore())
        dm = DraftManager(store=store, job_manager=jm)
        raw = tmp_path / "ok.mzML"
        raw.write_bytes(b"<mzML><run></run></mzML>\n")
        out = tmp_path / "jobs/t/td/run-1"
        out.mkdir(parents=True)
        node = await dm.create_draft(
            parent_node_id="", tool="msconvert", dataset_path=str(raw), output_dir=str(out),
            input_specs=[InputSpec(path=str(raw), input_type=InputType.PRIMARY, name="spectra")],
            params={}, thread_id=TH)
        with pytest.raises(InputError) as caught:
            await jm.submit_from_draft(node.node_id)
        assert [e.code for e in caught.value.errors] == ["TOOL_UNAVAILABLE"]
        assert "版本" in str(caught.value)
        assert (await store.get_node(node.node_id)).status == "DRAFT"
        tool_supply._reset_for_tests()
    finally:
        await store.close()


def svc_spec():
    from topdown_agent.service.specs import TOOL_SPECS
    return TOOL_SPECS["msconvert"]
