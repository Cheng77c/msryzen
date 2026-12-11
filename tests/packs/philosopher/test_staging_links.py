"""Per-suite tests split from tests/service/test_staging_links.py."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

from tests.service.test_staging_links import (
    _inp,
    _isolated_workspace,  # noqa: F401  reason: pytest autouse fixture
)
from topdown_agent.service.execution import staging_io
from topdown_agent.service.specs import TOOL_SPECS

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX symlinks and /bin/sh stubs")


@pytest.mark.parametrize("tool", ["freequant", "labelquant"])
def test_freequant_labelquant_keep_input_directories(tmp_path: Path, tool: str) -> None:
    """freequant and labelquant declare keeps_input_directories and receive original paths."""
    spec = TOOL_SPECS[tool]
    assert spec.keeps_input_directories is True
    rep = tmp_path / "rep"
    rep.mkdir()
    (rep / ".meta").mkdir()
    psm = rep / "psm.tsv"
    psm.write_text("Spectrum\tPeptide\ns1\tPEP\n", encoding="utf-8")
    mz = tmp_path / "spec" / "a.mzML"
    mz.parent.mkdir()
    mz.write_text("<mzML/>\n", encoding="utf-8")

    out = tmp_path / "out"
    out.mkdir()
    inputs = (_inp(psm), _inp(mz))
    prepared, staged = staging_io._prepare_inputs(spec, inputs, out, run_id=tool)
    assert list(prepared) == [psm, mz]
    assert staged == []
    assert list(staging_io.preview_inputs(spec, inputs, out)) == [psm, mz]
