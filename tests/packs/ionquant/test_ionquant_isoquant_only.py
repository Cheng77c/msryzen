"""WIN-IONQ: an isoquant-only IonQuant pass (--perform-ms1quant 0 --perform-isoquant 1)
writes no ion table and no peptide.tsv, only rewrites psm.tsv in place.

Evidence: Windows clone, fp-itraq4-phospho quant step (pkg-1/quantdbg), and the same
argv re-run on Linux (phase1/win-ionq/linux/after.txt): psm.tsv rewritten, peptide.tsv
and protein.tsv untouched. The run was failed as OUTPUT_VALIDATION_FAILED.

psm.tsv is a product only for that pass, and only when its content changed."""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.service.test_judge_fix1 import (
    CFG,
    _defaults,
    _inputs,
    _mzml,
    _real_builder_then,
    _report_dir,
)
from topdown_agent.service import specs as S
from topdown_agent.service.runner import run_tool_process

ISO = {"perform_ms1quant": False, "perform_isoquant": True}
MS1 = {"perform_ms1quant": True, "perform_isoquant": False}
REWRITE = "import time; time.sleep(0.02); open(r'OUT/psm.tsv','a').write('quantified\\t1\\n')"
TOUCH = "import os, time; time.sleep(0.02); os.utime(r'OUT/psm.tsv')"
SAME = ("import time; time.sleep(0.02); p=r'OUT/psm.tsv'; "
        "d=open(p,'rb').read(); open(p,'wb').write(d)")


async def _run(tmp_path: Path, program: str, mode: dict, base=S.TOOL_SPECS["ionquant"]):
    rep = _report_dir(tmp_path)
    mz = _mzml(tmp_path)
    out = tmp_path / "out"
    spec = _real_builder_then(base, program.replace("OUT", str(out)))
    return out, await run_tool_process(
        spec, _inputs(mz, rep / "psm.tsv"), out,
        {**_defaults(base), **mode, "binary_path": "x", "run_id": "iso"}, CFG)


@pytest.mark.asyncio
async def test_isoquant_only_pass_that_changes_psm_tsv_is_a_product(tmp_path: Path) -> None:
    out, r = await _run(tmp_path, REWRITE, ISO)
    assert r.status == "completed", (r.error_code, r.error_message)
    assert str(out / "psm.tsv") in r.output_files


@pytest.mark.asyncio
@pytest.mark.parametrize("program", ["print('did nothing')", TOUCH, SAME],
                         ids=["nothing", "touch", "rewrite-same-bytes"])
async def test_isoquant_only_pass_without_a_content_change_fails(tmp_path: Path, program: str) -> None:
    _, r = await _run(tmp_path, program, ISO)
    assert r.status == "failed" and r.error_code == "OUTPUT_VALIDATION_FAILED", (r.status, r.error_message)


@pytest.mark.asyncio
async def test_ms1_only_run_that_only_changes_psm_tsv_fails(tmp_path: Path) -> None:
    _, r = await _run(tmp_path, REWRITE, MS1)
    assert r.status == "failed" and r.error_code == "OUTPUT_VALIDATION_FAILED", (r.status, r.error_message)
