"""Connection hints and complete preflight agree on selected samples."""
from __future__ import annotations

import pytest

from tests.agent.test_edit_workflow import _edit, adapter  # noqa: F401
from tests.agent.test_edit_workflow_map_over_samples import _manifest
from tests.runtime.test_samples_pairing import _files


@pytest.mark.parametrize("right_key,overlaps", [("a", True), ("b", False)])
async def test_connect_with_sample_selection_keeps_nonblocking_hints(
    adapter, tmp_path, right_key, overlaps,
):
    files = _files(tmp_path, {"a.mzML": "a", "b.mzML": "b"})
    rec = await _manifest(adapter, {k: files[k+".mzML"] for k in ("a", "b")}, confirm=True)
    fasta = tmp_path / "target.fasta"
    fasta.write_text(">sp|P1|protein\nPEPTIDEK\n>rev_sp|P1|protein\nKEDITPEP\n")
    ops = [{"op": "set_samples", "manifest_id": rec["manifest_id"], "version": rec["version"]}]
    for sid, key in (("left", "a"), ("right", right_key)):
        ops.extend([
            {"op": "add_step", "step_id": sid, "tool": "msfragger-closed",
             "params": {"database_path": str(fasta)}},
            {"op": "bind_input", "step_id": sid, "role": "spectra",
             "source": "workflow.raw", "sample_keys": [key]},
        ])
    ops.extend([
        {"op": "add_step", "step_id": "merged", "tool": "peptideprophet"},
        {"op": "connect", "from": "left", "to": "merged"},
        {"op": "connect", "from": "right", "to": "merged"},
    ])
    env = await _edit(adapter, ops)
    assert env["ok"], env
    report = env["data"]["preflight"]
    assert report["valid"], report["errors"]
    found = [w for w in report["warnings"] if w["code"] == "OVERLAPPING_SEARCH_RESULTS"]
    applied = [w for op in env["data"]["applied"] for w in op.get("warnings", [])
               if w["code"] == "OVERLAPPING_SEARCH_RESULTS"]
    assert len(found) == int(overlaps)
    assert applied == found
