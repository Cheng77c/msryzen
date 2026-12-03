"""Data-dependency invariants every official template must satisfy.

The dry-run fidelity tests only cover templates FragPipe can plan for us.
Hand-written ones (`source: custom …`) and any template whose workflow we
can't dry-run never see those checks — which is how `fp-tmt18-phospho` kept
both a missing `convert → localize` and a missing `quant → tmtquant` edge
long after the generated templates were fixed.

These rules are about *which artifact a step is fed*, not about topology
aesthetics: each one, when violated, makes the tool fail or silently quantify
the wrong file at run time.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

TEMPLATES = sorted(
    (Path(__file__).resolve().parent.parent.parent / "templates" / "official")
    .rglob("*.yaml")
)


def _load(path: Path) -> tuple[dict[str, str], set[tuple[str, str]]]:
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    tools = {s["step_id"]: s.get("tool") for s in doc.get("steps", [])}
    edges = {(e["from"], e["to"]) for e in doc.get("edges", [])}
    return tools, edges


def _ids(tools: dict[str, str], tool: str) -> list[str]:
    return [sid for sid, t in tools.items() if t == tool]


@pytest.mark.parametrize("path", TEMPLATES, ids=lambda p: p.stem)
def test_tmt_integrator_is_fed_the_isoquant_psm(path: Path):
    """TMT-Integrator needs the psm.tsv that carries reporter-ion columns.

    IonQuant's isobaric pass writes those columns into its own psm.tsv; the
    philosopher report's copy has none, and TMT-Integrator dies looking for
    the reference channel.
    """
    tools, edges = _load(path)
    for tmt in _ids(tools, "tmtintegrator"):
        for iq in _ids(tools, "ionquant"):
            assert (iq, tmt) in edges, (
                f"{path.stem}: {tmt} has no edge from {iq} — a step is handed "
                f"its direct predecessors' outputs only, so it would be fed a "
                f"psm.tsv without reporter-ion columns"
            )


@pytest.mark.parametrize("path", TEMPLATES, ids=lambda p: p.stem)
def test_ptmprophet_can_see_the_spectra(path: Path):
    """PTMProphet re-reads scans, so the mzML producer must be upstream."""
    tools, edges = _load(path)
    for loc in _ids(tools, "ptmprophet"):
        for conv in _ids(tools, "msconvert"):
            assert (conv, loc) in edges, (
                f"{path.stem}: {loc} has no edge from {conv} — PTMProphet only "
                f"gets the mzML symlinked next to its pepXML when the spectra "
                f"arrive as a direct input, else it dies on 'cannot read scan'"
            )
