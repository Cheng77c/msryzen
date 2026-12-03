"""Sample selection is an atomic bind_input operation and survives a cloned tab."""
from __future__ import annotations

import pytest

from tests.agent.test_edit_workflow import _edit, _tab, adapter  # noqa: F401
from tests.agent.test_edit_workflow_map_over_samples import _tab_with_list
from tests.runtime.test_samples_pairing import _files


async def test_bind_selection_returns_actual_keys_and_clone_keeps_them(adapter, tmp_path):
    files = _files(tmp_path, {"a.raw": "a", "b.raw": "b"})
    tab_id, rec = await _tab_with_list(adapter, {"a": files["a.raw"], "b": files["b.raw"]})
    op = {"op": "bind_input", "step_id": "convert", "role": "spectra",
          "source": "workflow.raw", "sample_keys": ["b"]}
    env = await _edit(adapter, [op], tab_id)
    assert env["ok"], env
    tab = await _tab(adapter, tab_id)
    assert tab["steps"][0]["inputs"]["spectra"] == {"from": "workflow.raw", "sample_keys": ["b"]}
    binding = next(b for b in env["data"]["preflight"]["bindings"] if b["step_id"] == "convert")
    assert (binding["sample_keys"], binding["file_count"], binding["manifest_version"]) == (["b"], 1, 1)
    assert binding["manifest_id"] == rec["manifest_id"]
    assert env["data"]["applied"][0]["sample_keys"] == ["b"]
    cloned = await _edit(adapter, [{"op": "clone_tab", "source_tab_id": tab_id}])
    assert cloned["ok"], cloned
    clone = await _tab(adapter, cloned["data"]["tab_id"])
    assert clone["steps"][0]["inputs"] == tab["steps"][0]["inputs"]
    assert clone["samples"] == tab["samples"]


@pytest.mark.parametrize("keys", [[], ["missing"], ["a"], ["/tmp/arbitrary.raw"], "b", None])
async def test_illegal_or_disabled_selection_is_refused_atomically(adapter, tmp_path, keys):
    files = _files(tmp_path, {"a.raw": "a", "b.raw": "b"})
    tab_id, _ = await _tab_with_list(adapter, {"a": files["a.raw"], "b": files["b.raw"]}, excluded=["a"])
    before = await _tab(adapter, tab_id)
    env = await _edit(adapter, [{"op": "bind_input", "step_id": "convert", "role": "spectra",
                                "source": "workflow.raw", "sample_keys": keys}], tab_id)
    assert not env["ok"] and env["error_code"] == "INVALID_OP", env
    assert await _tab(adapter, tab_id) == before


async def test_selection_does_not_retarget_an_incompatible_slot(adapter, tmp_path):
    files = _files(tmp_path, {"a.raw": "a"})
    tab_id, _ = await _tab_with_list(adapter, {"a": files["a.raw"]})
    env = await _edit(adapter, [{"op": "bind_input", "step_id": "convert", "role": "spectra_mzml",
                                "source": "workflow.raw", "sample_keys": ["a"]}], tab_id)
    assert not env["ok"] and "slot type" in env["message"], env


async def test_selection_needs_a_confirmed_list_on_this_tab(adapter, tmp_path):
    files = _files(tmp_path, {"a.raw": "a"})
    tab_id, _ = await _tab_with_list(adapter, {"a": files["a.raw"]}, confirm=False)
    env = await _edit(adapter, [{"op": "bind_input", "step_id": "convert", "role": "spectra",
                                "source": "workflow.raw", "sample_keys": ["a"]}], tab_id)
    assert not env["ok"] and "确认" in env["message"], env


async def test_selected_search_keeps_the_database_injection_preview(adapter, tmp_path):
    files = _files(tmp_path, {"a.mzML": "a", "b.mzML": "b"})
    tab_id, _ = await _tab_with_list(adapter, {"a": files["a.mzML"], "b": files["b.mzML"]})
    env = await _edit(adapter, [
        {"op": "add_step", "step_id": "db", "tool": "philosopher-database"},
        {"op": "set_params", "step_id": "search", "params": {"database_path": "/plain/target.fasta"}},
        {"op": "bind_input", "step_id": "search", "role": "spectra",
         "source": "workflow.raw", "sample_keys": ["b"]},
    ], tab_id)
    assert env["ok"], env
    preview = env["data"]["preflight"]
    override = next((o for o in preview["overrides"]
                     if o["step_id"] == "search" and o["param"] == "database_path"), None)
    assert override is not None, preview
    assert override["requested"] == "/plain/target.fasta"
    assert override["effective"] == "<injected at run time>"
    assert any(d["from"] == "db" and d["to"] == "search"
               for d in preview["execution_plan"]["implicit_dependencies"])
