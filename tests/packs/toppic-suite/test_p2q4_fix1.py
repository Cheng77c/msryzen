"""Per-suite tests split from tests/runtime/test_p2q4_fix1.py."""
from __future__ import annotations

from pathlib import Path

from topdown_agent.runtime import param_record as pr
from topdown_agent.service.specs import TOOL_SPECS


def test_the_topfd_command_line_carries_the_capped_thread_count() -> None:
    spec = TOOL_SPECS["topfd"]
    eff = pr.effective(spec, graph={"threads": 99}, params={"threads": 99}, total=8)
    from topdown_agent.service import hookkit
    run = {**eff.run_params, "binary_path": "topfd", "run_id": "x"}
    with hookkit.preview():
        argv = spec.build_command(run, (Path("/in/a.mzML"),), Path("/__out__"))
    assert argv[argv.index("-u") + 1] == "8" == str(eff.values["threads"])
