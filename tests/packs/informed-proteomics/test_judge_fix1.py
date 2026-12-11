"""Per-suite tests split from tests/service/test_judge_fix1.py."""
from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from tests.service.test_judge_fix1 import CFG, _inputs, _stub
from topdown_agent.service import specs as S
from topdown_agent.service.runner import run_tool_process

_SKIPPER = (
    "import sys, pathlib;"
    "p = pathlib.Path(sys.argv[1]);"
    "ow = any(a.lower() == '-overwrite:true' for a in sys.argv[2:]);"
    "e = p.exists() and not ow;"
    "print(f\"Target results file '{p}' exists; skipping target search.\" if e else 'Running target search');"
    "e or p.write_text('Scan\\n1\\n')"
)

@pytest.mark.asyncio
async def test_mspathfindert_rerun_in_the_same_directory_searches_again(tmp_path: Path) -> None:
    """The stub skips unless `-overwrite:true` is on its command line, as the real
    program does; the REAL builder decides whether the flag is there."""
    from tests.service.test_mspathfindert import _defaults as mspf_defaults
    from tests.service.test_mspathfindert import _seed_inputs
    base = S.TOOL_SPECS["mspathfindert"]
    spec_in, fas, ft = _seed_inputs(tmp_path)
    out = tmp_path / "mspf_out"
    orig = base.build_command

    def build(p, i, o):
        real = orig(p, i, o)
        argv = [a for st in real.steps if hasattr(st, "argv") and not getattr(st, "prepare", False)
                for a in st.argv] if hasattr(real, "steps") else list(real)
        return _stub(_SKIPPER, str(Path(o) / "sample_IcTarget.tsv"), *argv)

    spec = dataclasses.replace(base, build_command=build)
    for k in (1, 2):
        r = await run_tool_process(spec, _inputs(spec_in, fas, ft), out,
                                   {**mspf_defaults(), "run_id": f"m{k}"}, CFG)
        assert r.status == "completed", (k, r.error_code, r.error_message)

def test_overwrite_defaults_to_true_p04() -> None:
    assert S.TOOL_SPECS["mspathfindert"].param_defs["overwrite"].default is True

@pytest.mark.asyncio
async def test_a_cache_the_tool_will_not_regenerate_is_a_product_when_declared_reusable(tmp_path: Path) -> None:
    """PbfGen: 'already exists; will not re-generate', exit 0, nothing written."""
    out = tmp_path / "pbf_out"
    code = ("import pathlib; p = pathlib.Path(r'%s'); e = p.exists();"
            "print(f'{p} already exists; will not re-generate' if e else 'converting');"
            "e or p.write_bytes(b'pbf-bytes')" % (out / "s.pbf"))

    def build(p, i, o):
        return _stub(code)

    def spec_for(reuse_ok: bool):
        return dataclasses.replace(
            S.TOOL_SPECS["pbfgen"], build_command=build,
            outputs=(S.OutputDecl("*.pbf", "pbf", required=True, reuse_ok=reuse_ok),))

    first = await run_tool_process(spec_for(True), (), out, {"binary_path": "x", "run_id": "p1"}, CFG)
    assert first.status == "completed"
    second = await run_tool_process(spec_for(True), (), out, {"binary_path": "x", "run_id": "p2"}, CFG)
    assert second.status == "completed", second.error_message
    assert second.output_files == (str(out / "s.pbf"),)
    assert any("already existing" in w or "reused" in w for w in second.warnings)
    assert second.metadata["judgement"]["reused_outputs"] == ["s.pbf"]
    # Without the declaration the same rerun is the refusal it was: no silent staleness.
    third = await run_tool_process(spec_for(False), (), out, {"binary_path": "x", "run_id": "p3"}, CFG)
    assert third.status == "failed"
    # An existing but EMPTY cache is not accepted even when reuse is declared.
    (out / "s.pbf").write_bytes(b"")
    fourth = await run_tool_process(spec_for(True), (), out, {"binary_path": "x", "run_id": "p4"}, CFG)
    assert fourth.status == "failed"

def test_pbfgen_declares_its_cache_reusable() -> None:
    assert [o.reuse_ok for o in S.TOOL_SPECS["pbfgen"].outputs if o.pattern == "*.pbf"] == [True]
