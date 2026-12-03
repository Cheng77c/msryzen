"""One test per exposed tool, driven through the MCP server object.

Through `FastMCP.call_tool`, not the plain Python function: the schema derived
from the signature is part of what is being shipped, and a function that works
while its tool refuses the arguments is not a working tool.

The numeric tools are checked against the library called directly — the
criterion in design §5.3 — rather than against a number pasted into the test.
A pasted number is a record of what this code did once, and it agrees with
itself after a regression.
"""
from __future__ import annotations

from pathlib import Path

import pytest
from mcp.server.fastmcp.exceptions import ToolError

from topdown_mcp.server import TOOL_NAMES, build_server

from .conftest import SPEC_A, SPEC_B, import_pyopenms

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def server(workspace):
    return build_server(workspace)


async def call(server, tool_name: str, /, **kwargs):
    """`tool_name` is positional-only: `describe_tool` takes an argument called
    `name`, and a keyword collision here is a test that fails for the wrong reason."""
    _content, structured = await server.call_tool(tool_name, kwargs)
    return structured


# ── 1-4: the catalogue ──────────────────────────────────────────────────────

async def test_list_tools_matches_the_registry_and_filters(server, workspace):
    from topdown_agent.service import registry

    view = registry.view(workspace.root)
    everything = await call(server, "list_tools")
    assert everything["count"] == len(view.tools) + len(view.disabled)
    assert everything["rev"] == registry.revision(view)

    narrowed = await call(server, "list_tools", family="bottom-up")
    assert 0 < narrowed["count"] < everything["count"]
    assert all("bottom-up" in row["family"] for row in narrowed["tools"])

    by_extension = await call(server, "list_tools", input_extension="fasta")
    assert 0 < by_extension["count"] < everything["count"]


async def test_describe_tool_carries_the_parameter_schema(server, workspace):
    listing = await call(server, "list_tools")
    name = listing["tools"][0]["name"]
    detail = await call(server, "describe_tool", name=name)
    assert detail["name"] == name
    assert "params_schema" in detail and "core_params" in detail
    with pytest.raises(ToolError, match="unknown tool"):
        await call(server, "describe_tool", name="no_such_tool_at_all")


async def test_list_artifact_types_matches_the_table(server):
    from topdown_agent.service import artifact_types

    result = await call(server, "list_artifact_types")
    assert {t["id"] for t in result["types"]} == set(artifact_types.load())


async def test_list_workflow_templates_filters_and_excludes_unsupported(server):
    from topdown_agent.templates.policy import unsupported_reason

    everything = await call(server, "list_workflow_templates")
    assert everything["count"] > 0
    assert not any(unsupported_reason(t["id"]) for t in everything["templates"])
    assert all(t["steps"] for t in everything["templates"])

    narrowed = await call(server, "list_workflow_templates", raw_type="mzML")
    assert 0 < narrowed["count"] <= everything["count"]
    assert (await call(server, "list_workflow_templates",
                       name_contains="zzz-no-such-template"))["count"] == 0


# ── 5-7: pyOpenMS ───────────────────────────────────────────────────────────

async def test_ms_theoretical_masses_equals_pyopenms(server):
    pyopenms = import_pyopenms()
    reference = pyopenms.AASequence.fromString("PEPS(Phospho)IDER")

    result = await call(server, "ms_theoretical_masses",
                        sequence="PEPS(Phospho)IDER", charges=[1, 2])
    assert result["monoisotopic_mass"] == reference.getMonoWeight()
    assert result["average_mass"] == reference.getAverageWeight()
    assert result["formula"] == reference.getFormula().toString()
    assert [row["mz"] for row in result["mz"]] == [reference.getMZ(1), reference.getMZ(2)]

    with pytest.raises(ToolError):
        await call(server, "ms_theoretical_masses", sequence="not a peptide!!")


async def test_ms_isotope_pattern_equals_pyopenms(server):
    pyopenms = import_pyopenms()
    reference = pyopenms.CoarseIsotopePatternGenerator(4).run(
        pyopenms.EmpiricalFormula("C6H12O6"))

    result = await call(server, "ms_isotope_pattern", formula="C6H12O6", max_peaks=4)
    assert [p["mz"] for p in result["peaks"]] == [p.getMZ() for p in reference.getContainer()]
    assert [p["intensity"] for p in result["peaks"]] == [
        p.getIntensity() for p in reference.getContainer()]

    with pytest.raises(ToolError):
        await call(server, "ms_isotope_pattern", formula="C6H12O6", max_peaks=0)


async def test_ms_peak_pick_centroids_the_workspace_file(server):
    import_pyopenms()
    result = await call(server, "ms_peak_pick", mzml_path="profile.mzML")
    assert result["path"] == "profile.mzML"
    assert result["spectra_in_file"] == 3
    assert result["spectra_picked"] == 3
    # The fixture puts three gaussians in every spectrum; picking has to find
    # them. Asserting only "the call returned" passes on an empty peak list,
    # which is what a centroided input silently produces.
    assert result["peaks_after_total"] == 9
    assert all(row["peaks_after"] < row["peaks_before"] for row in result["spectra"])

    only_ms2 = await call(server, "ms_peak_pick", mzml_path="profile.mzML", ms_level=2)
    assert only_ms2["spectra_picked"] == 2


# ── 8-10: matchms ───────────────────────────────────────────────────────────

async def test_ms_cosine_similarity_equals_matchms(server):
    matchms = pytest.importorskip("matchms")
    from matchms.similarity import CosineGreedy

    import numpy as np
    reference = CosineGreedy(tolerance=0.1).pair(
        matchms.Spectrum(mz=np.array(SPEC_A["mz"]), intensities=np.array(SPEC_A["intensities"]),
                         metadata={"precursor_mz": SPEC_A["precursor_mz"]},
                         metadata_harmonization=False),
        matchms.Spectrum(mz=np.array(SPEC_B["mz"]), intensities=np.array(SPEC_B["intensities"]),
                         metadata={"precursor_mz": SPEC_B["precursor_mz"]},
                         metadata_harmonization=False))

    result = await call(server, "ms_cosine_similarity", spec_a=SPEC_A, spec_b=SPEC_B,
                        tolerance=0.1)
    assert result["score"] == float(reference["score"])
    assert result["matches"] == int(reference["matches"])

    with pytest.raises(ToolError, match="sorted ascending"):
        await call(server, "ms_cosine_similarity",
                   spec_a={"mz": [200.0, 100.0], "intensities": [1.0, 1.0]},
                   spec_b=SPEC_B)


async def test_ms_modified_cosine_equals_matchms_and_needs_precursors(server):
    matchms = pytest.importorskip("matchms")
    from matchms.similarity import ModifiedCosine

    import numpy as np
    reference = ModifiedCosine(tolerance=0.1).pair(
        matchms.Spectrum(mz=np.array(SPEC_A["mz"]), intensities=np.array(SPEC_A["intensities"]),
                         metadata={"precursor_mz": SPEC_A["precursor_mz"]},
                         metadata_harmonization=False),
        matchms.Spectrum(mz=np.array(SPEC_B["mz"]), intensities=np.array(SPEC_B["intensities"]),
                         metadata={"precursor_mz": SPEC_B["precursor_mz"]},
                         metadata_harmonization=False))

    result = await call(server, "ms_modified_cosine", spec_a=SPEC_A, spec_b=SPEC_B,
                        tolerance=0.1)
    assert result["score"] == float(reference["score"])
    assert result["matches"] == int(reference["matches"])
    # A modified cosine without precursors is not a weaker answer, it is a
    # different measure; it has to be refused rather than silently downgraded.
    with pytest.raises(ToolError, match="precursor_mz"):
        await call(server, "ms_modified_cosine",
                   spec_a={"mz": SPEC_A["mz"], "intensities": SPEC_A["intensities"]},
                   spec_b=SPEC_B)


async def test_ms_load_mgf_summarises_the_workspace_file(server):
    pytest.importorskip("matchms")
    result = await call(server, "ms_load_mgf", path="spectra.mgf")
    assert result["path"] == "spectra.mgf"
    assert result["count"] == 2 and result["truncated"] is False
    assert [s["title"] for s in result["spectra"]] == ["first", "second"]
    assert [s["n_peaks"] for s in result["spectra"]] == [3, 3]
    # PEPMASS -> precursor_mz only happens with matchms' metadata
    # harmonisation on; without it this is None and the tool silently reports
    # a file full of spectra with no precursors.
    assert [s["precursor_mz"] for s in result["spectra"]] == [300.5, 310.5]

    capped = await call(server, "ms_load_mgf", path="spectra.mgf", limit=1)
    assert capped["count"] == 1 and capped["truncated"] is True


# ── the workspace boundary ──────────────────────────────────────────────────

@pytest.mark.parametrize("tool,argument", [("ms_peak_pick", "mzml_path"),
                                           ("ms_load_mgf", "path")])
@pytest.mark.parametrize("bad_path", [
    "/etc/passwd",              # absolute, outside
    "../outside.mzML",          # walks out with ..
    "link-out.mzML",            # a symlink inside pointing out
    "",                         # empty
    "no-such-file.mzML",        # inside but absent
])
async def test_every_file_argument_refuses_a_path_outside_the_workspace(
        server, tool, argument, bad_path):
    if tool == "ms_load_mgf":
        pytest.importorskip("matchms")
    else:
        import_pyopenms()
    with pytest.raises(ToolError):
        await call(server, tool, **{argument: bad_path})


async def test_a_readable_file_inside_the_workspace_is_accepted(workspace):
    """The mirror of the test above: the guard has to let the legitimate path
    through, or "everything is refused" would read as "the guard works"."""
    import_pyopenms()
    assert workspace.resolve_file("profile.mzML").is_file()
    assert workspace.resolve_file(str(workspace.root / "profile.mzML")).is_file()


def test_the_exposed_surface_is_exactly_the_ten_read_only_tools(server):
    """No run / submit / edit, now or by accident later (§5.2)."""
    import asyncio

    names = {tool.name for tool in asyncio.run(server.list_tools())}
    assert names == set(TOOL_NAMES)
    assert not any(bad in name for name in names
                   for bad in ("run", "submit", "edit", "write", "delete"))


def test_importing_pyopenms_through_the_module_leaves_the_locale_alone():
    """The guard in `ms._pyopenms`, with the negative it exists for.

    Two fresh interpreters, because the import and its side effect happen once
    per process. Without both halves this assertion would pass against a guard
    that does nothing — the whole point is that raw and guarded differ.
    """
    import subprocess
    import sys

    probe = ("import locale;"
             "before = locale.setlocale(locale.LC_CTYPE);"
             "{import_stmt};"
             "print(before == locale.setlocale(locale.LC_CTYPE))")
    raw = subprocess.run(
        [sys.executable, "-c", probe.format(import_stmt="import pyopenms")],
        capture_output=True, text=True, cwd=str(REPO_ROOT), timeout=120)
    guarded = subprocess.run(
        [sys.executable, "-c",
         probe.format(import_stmt="from topdown_mcp.ms import _pyopenms; _pyopenms()")],
        capture_output=True, text=True, cwd=str(REPO_ROOT), timeout=120)

    assert raw.stdout.strip().endswith("False"), raw.stdout + raw.stderr
    assert guarded.stdout.strip().endswith("True"), guarded.stdout + guarded.stderr
