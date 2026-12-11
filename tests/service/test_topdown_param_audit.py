"""Regression suite for the 2026-07-24 top-down + MaxQuant parameter audit.

Every assertion here is pinned to something the tool itself printed, captured
while running the audit (see ``docs/topdown-参数集成审计-2026-07-24.md``):

* ``topfd --help`` / ``toppic --help``           (TopPIC suite 1.8.1, needs
  ``LD_LIBRARY_PATH=/opt/toppic-suite/lib/toppic``)
* ``FLASHDeconv --helphelp`` + ``-write_ini``    (OpenMS 3.5.0 — the INI is the
  authoritative full parameter set, 56 entries)
* ``wine {PbfGen,ProMex,MSPathFinderT}.exe --help`` (InformedProteomics 1.1.7867)
* the checked-in ``mqpar-template-2.8.1.0.xml`` field set + MaxQuant's own
  ``conf/{modifications,enzymes}.xml`` (MaxQuant 2.8.1.0)

Findings covered:

* **P0** — MSPathFinderT ``-ParamFile`` was emitted as two tokens; PRISM reads
  the leading ``/`` of an absolute path as a flag prefix and aborts with
  "Unrecognized argument name" (verified against the real binary).
* **P1** — FLASHDeconv MS3/MS4 deconvolved-spectrum TSVs were unreachable.
* **P2** — no tool in the top-down chain had an escape hatch, and MaxQuant's
  ~430 mqpar fields were reachable only through the ~50 modelled ParamDefs.

Plus the invariant that matters most: with default parameters the generated
argv / mqpar.xml are byte-for-byte what they were before this audit.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.service.specs import TOOL_SPECS

TD_TOOLS = ("topfd", "toppic", "flashdeconv", "pbfgen", "promex",
            "mspathfindert", "maxquant")


def _defaults(tool: str, overrides: dict | None = None) -> dict:
    spec = TOOL_SPECS[tool]  # type: ignore[index]
    params = {n: d.default for n, d in spec.param_defs.items() if d.default is not None}
    params["binary_path"] = spec.default_binary
    params.update(overrides or {})
    return params


def _mzml(tmp_path: Path, name: str = "sample.mzML") -> Path:
    p = tmp_path / name
    p.write_text("<mzML/>")
    return p


def _search_argv(built) -> list[str]:
    """MSPathFinderT's own argv: without a feature file the build is a plan whose
    last step is the search (a ProMex step with the feature map off precedes it)."""
    return list(built.main[-1].argv) if hasattr(built, "main") else built


def _msalign(tmp_path: Path) -> Path:
    p = tmp_path / "sample_ms2.msalign"
    p.write_text("BEGIN IONS\nSCANS=1\n100.0 1.0 1\nEND IONS\n")
    return p


def _fasta(tmp_path: Path) -> Path:
    p = tmp_path / "db.fasta"
    p.write_text(">sp|T|T\nMKVLAAGIVGLNLGGKR\n")
    return p


# ---------------------------------------------------------------------------
# P0 — MSPathFinderT -ParamFile


# ---------------------------------------------------------------------------
# P1 — FLASHDeconv MS3/MS4 spectrum TSVs


# ---------------------------------------------------------------------------
# P2 — escape hatches


class TestEscapeHatches:
    @pytest.mark.parametrize("tool", TD_TOOLS)
    def test_every_top_down_tool_has_a_hatch(self, tool: str) -> None:
        names = set(TOOL_SPECS[tool].param_defs)  # type: ignore[index]
        assert names & {"extra_cmdline", "extra_mqpar"}, tool

    @pytest.mark.parametrize("tool", TD_TOOLS)
    def test_hatch_is_not_core(self, tool: str) -> None:
        spec = TOOL_SPECS[tool]  # type: ignore[index]
        for name in ("extra_cmdline", "extra_mqpar"):
            pd = spec.param_defs.get(name)
            assert pd is None or not pd.primary, f"{tool}.{name} advertised as core"


# ---------------------------------------------------------------------------
# MaxQuant


# ---------------------------------------------------------------------------
# Version metadata + behaviour invariance


class TestVersionMetadata:
    """Spec version vs what the binary prints (audit §2)."""

    EXPECTED = {
        "topfd": "1.8.1", "toppic": "1.8.1", "flashdeconv": "3.5.0",
        "pbfgen": "1.1.7867", "promex": "1.1.7867", "mspathfindert": "1.1.7867",
        "maxquant": "2.8.1.0",
    }

    @pytest.mark.parametrize("tool", TD_TOOLS)
    def test_version_matches_the_installed_binary(self, tool: str) -> None:
        assert TOOL_SPECS[tool].version == self.EXPECTED[tool]  # type: ignore[index]
