"""R1-PROD round 2: the workspace the service tells a spec is an internal parameter. It
reaches validation and command building, and never a tool's command line, a config file,
or the parameters shown to the user."""
from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from topdown_agent.service import executors
from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.runner import run_tool_process
from topdown_agent.service.service import ToolService
from topdown_agent.service.specs import TOOL_SPECS, ToolSpec
from topdown_agent.service.tooldefs import BUILTIN_DIR as TOOLPACKS_DIR
from topdown_agent.service.tooldefs import executor_view


def _internal_keys(params: dict) -> set[str]:
    return {k for k in params if "workspace" in k}


def test_the_service_hands_specs_the_workspace_under_an_internal_name(
        tmp_path: Path, monkeypatch, repo_tool_service: ToolService) -> None:
    seen: dict = {}

    def capture(inputs, params):
        seen.update(params)

    monkeypatch.setitem(TOOL_SPECS, "ionquant", replace(
        TOOL_SPECS["ionquant"], hooks={**TOOL_SPECS["ionquant"].hooks, "validate_inputs": capture}))
    mz = tmp_path / "a.mzML"
    mz.write_text("<mzML/>")
    psm = tmp_path / "psm.tsv"
    psm.write_text("x\n")
    asyncio.run(repo_tool_service.validate("ionquant", [str(mz), str(psm)], {},
                                           workspace=str(tmp_path)))
    keys = _internal_keys(seen)
    assert keys and all(k.startswith("_") for k in keys), keys


def _cmd(pack: str) -> dict:
    return executor_view(yaml.safe_load((TOOLPACKS_DIR / pack / "tool.yaml").read_text()))["command"]


def _internal(tmp_path: Path) -> dict:
    return {"_workspace_root": str(tmp_path), "binary_path": "/opt/x/tool"}


def test_an_argv_tool_without_a_param_list_gets_no_internal_option(tmp_path: Path) -> None:
    """decoy-database declares no argv_params: every param goes to argv, so a leak shows."""
    cmd = _cmd("decoy-database")
    assert "argv_params" not in cmd and "config" not in cmd
    cbs = executors.build_callbacks("argv", TOOLPACKS_DIR / "decoy-database", "decoy-database", cmd)
    fasta = tmp_path / "db.fasta"
    fasta.write_text(">a\nPEPTIDE\n")
    out = tmp_path / "out"
    out.mkdir()
    argv = cbs["build_command"](_internal(tmp_path), (fasta,), out)
    assert not [a for a in argv if "workspace" in a], argv


def test_a_config_file_tool_gets_no_internal_option_or_config_line(tmp_path: Path) -> None:
    cmd = _cmd("sage")
    cbs = executors.build_callbacks("config_file", TOOLPACKS_DIR / "sage", "sage", cmd)
    fasta, mz = tmp_path / "db.fasta", tmp_path / "run.mzML"
    fasta.write_text(">a\nPEPTIDE\n")
    mz.write_text("<mzML/>")
    out = tmp_path / "out"
    out.mkdir()
    argv = cbs["build_command"](_internal(tmp_path), (fasta, mz), out)
    assert not [a for a in argv if "workspace" in a], argv
    assert not [p for p in out.iterdir() if "workspace" in p.read_text(errors="ignore")]


@pytest.mark.asyncio
async def test_internal_params_are_not_in_the_record_shown_to_the_user(tmp_path: Path) -> None:
    spec = ToolSpec(
        name="exectest", default_binary="/usr/bin/python3", version="0",
        supported_input_extensions=(), param_defs={},
        expected_output_patterns=("result.txt",),
        build_command=lambda p, i, o: ["python3", "-c", "open('result.txt','w').write('ok')"],
        hooks={"parse_progress": lambda *a: None, "validate_inputs": lambda i, p: None})
    result = await run_tool_process(
        spec, (), tmp_path,
        {"binary_path": "/usr/bin/python3", "threads": 2, "_workspace_root": "/ws"},
        ToolServiceConfig())
    assert result.status == "completed"
    assert result.params_used == {"threads": 2}
    assert result.metadata["execution"]["params_effective"] == {"threads": 2}
