"""MaxQuant runs with invariant globalization, whatever the machine's locale (D153).

Second Windows machine (zh-CN user, MaxQuant 2.8.1, PXD066687 iTRAQ): the run took
9385 s, Linux 1820 s, with identical tables. The worker processes were CPU-bound at
100 %; "Preparing searches" alone went from 1713 s to 512 s once the same run had
DOTNET_SYSTEM_GLOBALIZATION_INVARIANT=1, and the full run from 9385 s to 2710 s, with
proteinGroups/peptides/evidence/msms byte-identical to the zh-CN run. Linux runs
under C.UTF-8, i.e. the invariant culture, already.
"""
from __future__ import annotations

import sys

from topdown_agent.service.execution import launch
from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.runner import run_tool_process
from topdown_agent.service.specs import TOOL_SPECS, ToolSpec

VAR = "DOTNET_SYSTEM_GLOBALIZATION_INVARIANT"


def _spec(invariant: bool) -> ToolSpec:
    return ToolSpec(
        name="envprobe",
        default_binary=sys.executable,
        version="0",
        supported_input_extensions=(),
        param_defs={},
        expected_output_patterns=(),
        build_command=lambda params, inputs, out: [
            sys.executable, "-u", "-c", f"import os; print('VAR=' + str(os.environ.get('{VAR}')))"],
        hooks={"parse_progress": lambda *a: None, "validate_inputs": lambda inputs, params: None},
        invariant_globalization=invariant,
    )


def test_maxquant_and_opair_ask_for_it_and_no_other_in_tree_tool_does():
    # opair (desk-S7, winpc zh-CN): `dotnet CMD.dll -b 20.0 -c 20.0` took
    # 2058 ms culture-aware vs 89 ms invariant — same stdout and exit code
    # either way. The only other .NET-launched in-tree tool.
    assert TOOL_SPECS["maxquant"].invariant_globalization is True
    assert TOOL_SPECS["opair"].invariant_globalization is True
    others = [n for n, s in TOOL_SPECS.items()
              if n not in ("maxquant", "opair") and s.origin == "builtin" and s.invariant_globalization]
    assert others == []


def test_the_environment_carries_it_only_for_a_spec_that_asks(monkeypatch):
    monkeypatch.delenv(VAR, raising=False)
    assert launch._tool_env(ToolServiceConfig(), TOOL_SPECS["maxquant"])[VAR] == "1"
    assert VAR not in launch._tool_env(ToolServiceConfig(), _spec(False))
    assert VAR not in launch._tool_env(ToolServiceConfig())


async def test_the_started_program_sees_it(tmp_path, monkeypatch):
    monkeypatch.delenv(VAR, raising=False)
    config = ToolServiceConfig(heartbeat_interval=0.2)
    on = await run_tool_process(_spec(True), (), tmp_path / "on",
                                {"binary_path": sys.executable}, config)
    off = await run_tool_process(_spec(False), (), tmp_path / "off",
                                 {"binary_path": sys.executable}, config)
    assert on.status == "completed" and off.status == "completed", (on.error_message, off.error_message)
    assert "VAR=1" in on.log_tail
    assert "VAR=None" in off.log_tail

