"""PTMProphet at top-N>1: the rank axis is a fan-out, not a fan-in.

This is the fourth site of the same defect class as
`test_multirank_pepxml_fanin.py`. MSFragger with `output_report_topN: 5`
writes `<run>_rank1..rank5.pepXML`, Percolator's converter turns each into
`interact-<run>_rank<N>.pep.xml`, and three places downstream used to keep
only the first (fixed in `cbb21c7` / `8edc1d4`). PTMProphet is the fourth,
and it sits *upstream* of two of them — so on the phospho/ubiq DIA templates
those fixes could not pay off no matter what: `localize` fed them one file.

But the shape of the fix is the opposite one. PTMProphet's CLI takes exactly
one input pepXML and one output pepXML per invocation; there is no multi-file
form to collapse the rank axis into. FragPipe therefore *repeats the call*.
Ground truth is FragPipe 24.0's own run logs (method:
docs/fragpipe/GROUND-TRUTH-METHOD.md), /share/jubao/fp-dryrun/real:

    DIA_SpecLib_Quant_Phospho/run.log   5 calls, rank1..rank5
    DIA_SpecLib_Quant_Ubiq/run.log      5 calls, rank1..rank5
    LFQ-phospho, LFQ-ubiquitin, iTRAQ4-phospho, Labile_phospho,
    Labile_ADP-ribosylation, Nonspecific-HLA-phospho   1 call each

verbatim, e.g.

    …/PTMProphetParser-6.3.2 NOSTACK KEEPOLD STATIC FRAGPPMTOL=10 EM=1 NIONS=b \
      M:15.9949,n:42.0106,STY:79.96633 MINPROB=0.5 MAXTHREADS=1 \
      interact-itraq_1_rank4.pep.xml interact-itraq_1_rank4.mod.pep.xml

Same flags every time; only the two trailing paths move.

Three things had to change together, and each alone was inert:

  _validate_ptmprophet_inputs  demanded exactly 1 pepXML → after the upstream
                               validator fix started registering all five, the
                               step failed outright with InputError
  _build_ptmprophet_command    localized inputs[0] only
  _validate_ptmprophet_output  registered `<stem>.mod.pep.xml` for inputs[0]
                               only — the *gate*: the DAG runner hands children
                               exactly what a step registers, so ranks 2..N
                               would have sat localized on disk and invisible.

Affected templates (the full set: `tool: ptmprophet` AND an upstream
`output_report_topN` > 1) are exactly two —
`fp-dia-speclib-quant-phospho` and `fp-dia-speclib-quant-ubiq`. The other 17
ptmprophet templates run at the default topN=1 and must keep a byte-identical
argv; `TestSingleRankArgvUnchanged` pins that.
"""
from __future__ import annotations

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
TEMPLATE_DIR = REPO_ROOT / "templates" / "official" / "migrated"


# ── helpers ────────────────────────────────────────────────────────────────


# ── the fan-out itself ─────────────────────────────────────────────────────


# ── the gate: what the step registers is what children receive ─────────────


# ── the DDA templates must not churn ───────────────────────────────────────


# ── which templates this actually reaches ──────────────────────────────────


class TestAffectedTemplateSet:
    """Pins the blast radius, so a template that gains topN>1 shows up here."""

    @staticmethod
    def _topn(doc: dict) -> int:
        top = 1
        for step in doc.get("steps") or []:
            if str(step.get("tool", "")).startswith("msfragger"):
                params = step.get("params") or {}
                top = max(top, int(params.get("output_report_topN", 1)))
        return top

    def _scan(self) -> dict[str, int]:
        found: dict[str, int] = {}
        for path in sorted(TEMPLATE_DIR.glob("*.yaml")):
            doc = yaml.safe_load(path.read_text())
            tools = {s.get("tool") for s in (doc.get("steps") or [])}
            if "ptmprophet" not in tools:
                continue
            found[path.stem] = self._topn(doc)
        return found

    def test_multirank_localization_templates_are_exactly_these_two(self) -> None:
        multi = {name for name, top in self._scan().items() if top > 1}
        assert multi == {
            "fp-dia-speclib-quant-phospho",
            "fp-dia-speclib-quant-ubiq",
        }

    def test_every_other_ptmprophet_template_is_single_rank(self) -> None:
        scanned = self._scan()
        assert len(scanned) >= 19, "template scan found suspiciously few"
        single = {name for name, top in scanned.items() if top == 1}
        assert len(single) == len(scanned) - 2
