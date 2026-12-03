"""Every run leaves an execution record: what was run, with what, and what it left."""
from __future__ import annotations


from dataclasses import replace
from pathlib import Path

import pytest

from tests.service._toolyaml import write_tool_yaml
from topdown_agent.runtime.models import InputSpec, InputType
from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.runner import run_tool_process
from topdown_agent.service.specs import ToolSpec

_WRITE = "open('result.txt','w').write('ok'); open('scratch.tmp','w').write('x')"


def _spec(exit_code: int = 0) -> ToolSpec:
    return ToolSpec(
        name="exectest",
        default_binary="/usr/bin/python3",
        version="0",
        supported_input_extensions=(),
        param_defs={},
        expected_output_patterns=("result.txt",),
        build_command=lambda params, inputs, out: [
            "python3", "-c", _WRITE + f"; raise SystemExit({exit_code})"],
        hooks={"parse_progress": lambda *a: None, "validate_inputs": lambda inputs, params: None},
    )


@pytest.mark.asyncio
async def test_a_completed_run_carries_its_execution_record(tmp_path: Path) -> None:
    result = await run_tool_process(
        _spec(), (), tmp_path, {"binary_path": "/usr/bin/python3", "threads": 2},
        ToolServiceConfig())
    assert result.status == "completed"
    ex = result.metadata["execution"]
    assert ex["argv"][:2] == ["python3", "-c"]
    assert ex["sandbox"] == "none" and ex["network"] == "host"
    assert ex["params_effective"]["threads"] == 2
    unclaimed = [u["path"] for u in ex["observation"]["unregistered_outputs"]]
    assert unclaimed == [str(tmp_path / "scratch.tmp")]
    assert ex["facts"]["facts_status"] == "ok"


@pytest.mark.asyncio
async def test_the_record_names_the_program_and_the_inputs_as_given(tmp_path: Path) -> None:
    src = tmp_path / "data" / "sample.txt"
    src.parent.mkdir()
    src.write_text("x")
    spec = replace(
        _spec(), staged_input_indexes=(0,),
        build_command=lambda params, inputs, out: ["python3", "-c", _WRITE, *map(str, inputs)])
    result = await run_tool_process(
        spec, (InputSpec(path=str(src), input_type=InputType.PRIMARY, name="sample"),),
        tmp_path / "out", {"binary_path": "/usr/bin/python3"}, ToolServiceConfig())
    ex = result.metadata["execution"]
    assert ex["binary"] == "/usr/bin/python3"
    assert ex["inputs"] == [str(src)]
    # The tool itself ran on the staged copy, which the runner has since removed.
    assert ex["argv"][-1] == str(tmp_path / "out" / "sample.txt")


@pytest.mark.asyncio
async def test_a_failed_run_still_records_what_was_run(tmp_path: Path) -> None:
    result = await run_tool_process(
        _spec(exit_code=3), (), tmp_path, {"binary_path": "/usr/bin/python3"},
        ToolServiceConfig())
    assert result.status == "failed" and result.error_code == "NON_ZERO_EXIT"
    ex = result.metadata["execution"]
    assert ex["argv"][:2] == ["python3", "-c"]
    assert ex["observation"]["status"] == "failed"
    assert ex["facts"]["facts_status"] == "ok"


@pytest.mark.parametrize("origin", ["workspace", "user"])
@pytest.mark.asyncio
async def test_execution_records_the_selected_tool_origin_and_run_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, origin: str,
) -> None:
    from topdown_agent.service import toolsandbox

    monkeypatch.setattr(toolsandbox, "should_sandbox", lambda _: (False, "test"))
    spec = replace(_spec(exit_code=3), origin=origin)
    result = await run_tool_process(
        spec, (), tmp_path, {"binary_path": "/usr/bin/python3", "run_id": "run-42"},
        ToolServiceConfig())
    assert result.status == "failed"
    assert result.metadata["execution"]["tool_origin"] == origin
    assert result.metadata["execution"]["run_id"] == "run-42"


@pytest.mark.parametrize("origin", ["workspace", "user"])
@pytest.mark.asyncio
async def test_service_keeps_selected_origin_when_registry_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, origin: str,
) -> None:
    import json
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from topdown_agent.service import registry, toolsandbox
    from topdown_agent.service.service import ToolService

    workspace, registry_root = tmp_path / "session", tmp_path / "registry"
    name = "local-search"
    monkeypatch.setattr(registry.tool_settings, "registry_root", lambda: registry_root)
    monkeypatch.setattr(registry.tool_settings, "session_registry_root", lambda _: None)
    monkeypatch.setattr(toolsandbox, "should_sandbox", lambda _: (False, "test"))

    def write_pack(root: Path) -> Path:
        pack = root / "toolpacks" / name
        pack.mkdir(parents=True)
        manifest = write_tool_yaml(pack, json.dumps({
            "schema_version": 1, "name": name, "version": "1.0",
            "default_binary": "/bin/false", "supported_input_extensions": [".fasta"],
            "expected_output_patterns": ["*_out.fasta"],
            "params": [{"name": "threads", "type": "int", "default": 1,
                        "primary": True, "description": "threads"}],
            "command": {"param_style": "openms",
                        "inputs": [{"role": "database", "flag": "-in", "extensions": [".fasta"]}],
                        "output": {"flag": "-out", "name": "{stem}_out.fasta"}},
        }))
        return manifest

    manifest = write_pack(workspace / ".msryzen" if origin == "workspace" else registry_root)
    workspace.mkdir(exist_ok=True)
    sample = workspace / "sample.fasta"
    sample.write_text(">sample\nABC\n")
    assert registry.view(workspace).tools[name].origin == origin
    service = ToolService()
    monkeypatch.setattr(service, "validate", AsyncMock(return_value=SimpleNamespace(
        valid=True, normalized_params={})))
    handle = await service.submit(
        name, [InputSpec(path=str(sample), input_type=InputType.PRIMARY, name="database")],
        str(workspace / "jobs" / "node"), workspace=workspace)

    if origin == "workspace":
        manifest.write_text("name: incomplete\n")
        assert name in registry.view(workspace).invalid
    else:
        manifest.parent.rename(tmp_path / "retired-pack")
        write_pack(workspace / ".msryzen")
        assert registry.view(workspace).tools[name].origin == "workspace"

    result = await handle.wait()
    assert result.status == "failed"
    assert result.metadata["execution"]["tool_origin"] == origin
    assert result.metadata["execution"]["run_id"] == handle.run_id
