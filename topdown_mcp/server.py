"""The ten tools, wired onto a FastMCP server.

``FastMCP`` here is the one bundled with the ``mcp`` SDK
(`mcp.server.fastmcp`), not the standalone ``fastmcp`` distribution: the SDK is
already a direct dependency (m6-a, `requirements.txt:39`) and the repository's
own MCP fixture already builds servers this way
(`tests/agent/fixtures/mcp_echo_server.py:2`). Adding a second MCP
implementation to the lock to gain a decorator would be a poor trade.

Every tool is registered unconditionally, including the three that need
matchms. A tool that vanishes when its library is missing turns "this
deployment has no matchms" into "this server has no such tool", and the second
sends the caller looking for a different server. The library is imported inside
the call, and its absence comes back as an error naming the package.
"""
from __future__ import annotations

from typing import Any

from mcp.server.fastmcp import FastMCP

from . import SERVER_NAME, catalog, ms
from .workspace import Workspace

INSTRUCTIONS = """\
Read-only query surface over a Topdown Agent deployment.

Two halves: the catalogue (which analysis tools this deployment has, their
parameters, the artifact types, the workflow templates) and mass-spectrometry
computation (peptide masses, isotope patterns, peak picking, spectral
similarity). File arguments are resolved inside the server's --workspace and
refused anywhere else.

This server starts nothing and writes nothing. Submitting a run, editing a
workflow and touching files are deliberately not exposed.
"""


def build_server(workspace: Workspace, **kwargs: Any) -> FastMCP:
    """A FastMCP server bound read-only to *workspace*."""
    mcp = FastMCP(SERVER_NAME, instructions=INSTRUCTIONS, **kwargs)

    @mcp.tool()
    def list_tools(family: str = "", input_extension: str = "") -> dict[str, Any]:
        """List the analysis tools this deployment has, and whether each can run here.

        family: e.g. "bottom-up", "top-down", "report".
        input_extension: e.g. ".mzML", ".fasta" — only tools that read it.
        """
        return catalog.list_tools(workspace, family=family, input_extension=input_extension)

    @mcp.tool()
    def describe_tool(name: str) -> dict[str, Any]:
        """One analysis tool in full: parameter schema, core parameters, inputs and outputs."""
        return catalog.describe_tool(workspace, name)

    @mcp.tool()
    def list_artifact_types() -> dict[str, Any]:
        """The artifact type table: which file kinds exist and which extensions carry them."""
        return catalog.list_artifact_types()

    @mcp.tool()
    def list_workflow_templates(raw_type: str = "", name_contains: str = "") -> dict[str, Any]:
        """The ready-made workflow templates, with their steps and edges.

        raw_type: filter by the raw data type a template starts from, e.g. "mzML".
        name_contains: case-insensitive substring over id, label and description.
        """
        return catalog.list_workflow_templates(workspace, raw_type=raw_type,
                                               name_contains=name_contains)

    @mcp.tool()
    def ms_theoretical_masses(sequence: str, charges: list[int] | None = None) -> dict[str, Any]:
        """Monoisotopic and average mass, formula and m/z of a peptide sequence.

        Modifications are written inline in OpenMS notation, e.g.
        "PEPS(Phospho)IDER" or ".(Acetyl)PEPTIDE".
        """
        return ms.theoretical_masses(sequence, charges or (1, 2, 3))

    @mcp.tool()
    def ms_isotope_pattern(formula: str, max_peaks: int = 5) -> dict[str, Any]:
        """Coarse isotope distribution of an empirical formula, e.g. "C6H12O6"."""
        return ms.isotope_pattern(formula, max_peaks)

    @mcp.tool()
    def ms_peak_pick(mzml_path: str, ms_level: int = 0, max_spectra: int = 20) -> dict[str, Any]:
        """Centroid the first spectra of an mzML inside the workspace and summarise them.

        mzml_path: relative to the workspace root; a path outside it is refused.
        ms_level: 0 for every level, or 1 / 2 to keep only that one.
        """
        return ms.peak_pick(workspace, mzml_path, ms_level=ms_level, max_spectra=max_spectra)

    @mcp.tool()
    def ms_cosine_similarity(spec_a: dict[str, Any], spec_b: dict[str, Any],
                             tolerance: float = 0.1) -> dict[str, Any]:
        """Cosine similarity (matchms CosineGreedy) between two spectra given inline.

        Each spectrum is {"mz": [...ascending...], "intensities": [...],
        "precursor_mz": <optional float>}.
        """
        return ms.cosine_similarity(spec_a, spec_b, tolerance)

    @mcp.tool()
    def ms_modified_cosine(spec_a: dict[str, Any], spec_b: dict[str, Any],
                           tolerance: float = 0.1) -> dict[str, Any]:
        """Modified cosine (matchms ModifiedCosine); both spectra need precursor_mz."""
        return ms.modified_cosine(spec_a, spec_b, tolerance)

    @mcp.tool()
    def ms_load_mgf(path: str, limit: int = 20) -> dict[str, Any]:
        """Summarise the first spectra of an MGF file inside the workspace."""
        return ms.load_mgf(workspace, path, limit)

    return mcp


#: The contract `tests/mcp` and the acceptance script check against.
TOOL_NAMES = (
    "list_tools",
    "describe_tool",
    "list_artifact_types",
    "list_workflow_templates",
    "ms_theoretical_masses",
    "ms_isotope_pattern",
    "ms_peak_pick",
    "ms_cosine_similarity",
    "ms_modified_cosine",
    "ms_load_mgf",
)
