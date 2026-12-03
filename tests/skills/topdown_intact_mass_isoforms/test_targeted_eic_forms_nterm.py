"""--forms nterm column accepts the same words as --nterm and never falls back silently."""
from __future__ import annotations

import importlib.util
import random
from pathlib import Path

import pytest

SCRIPT = (Path(__file__).resolve().parents[3] / "topdown_agent" / "skills"
          / "topdown-intact-mass-isoforms" / "scripts" / "targeted_eic.py")
_spec = importlib.util.spec_from_file_location("targeted_eic_forms_nterm", SCRIPT)
te = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(te)

_rng = random.Random(11)
SEQ = "M" + "".join(_rng.choice("ADEGKLSTVQRNIFP") for _ in range(120)) + "S"
FASTA = f">sp|P1|A_HUMAN A GN=GENA\n{SEQ}\n"


def _targets(tmp_path, nterm: str, nph: int = 0):
    fasta = tmp_path / "db.fasta"
    fasta.write_text(FASTA)
    forms = tmp_path / "forms.tsv"
    forms.write_text(f"label\taccession\tnterm\tn_phospho\nrow\tP1\t{nterm}\t{nph}\n")
    return te.build_targets(str(fasta), [], str(forms), 0, 0, list(te.NTERM_TOKENS))


def _mass(tmp_path, nterm: str, nph: int = 0):
    (t,) = _targets(tmp_path, nterm, nph)
    return t["mono"], t["form"]


@pytest.mark.parametrize("word", ["acetyl", "met-off", "met-off-acetyl", "none"])
def test_forms_word_matches_nterm_option_word(tmp_path, word):
    """Every word --nterm accepts gives the same modification set in --forms."""
    mods = te.NTERM_TOKENS[word]
    want = ",".join(mods) or "unmodified"
    assert _mass(tmp_path, word)[1] == want


def test_forms_acetyl_differs_from_unmodified(tmp_path):
    """The reported defect: 'acetyl' used to collapse into 'unmodified' (identical rows)."""
    assert _mass(tmp_path, "acetyl")[0] != _mass(tmp_path, "none")[0]


@pytest.mark.parametrize("bad", ["acetil", "Nterm-Ac", "-Met,bogus"])
def test_forms_unknown_word_is_an_error_listing_accepted_values(tmp_path, bad):
    with pytest.raises(te.FormsInvalidError) as exc:
        _targets(tmp_path, bad)
    assert exc.value.field == "nterm"
    msg = str(exc.value)
    assert "--forms" in msg and bad.split(",")[-1] in msg
    for accepted in ("met-off-acetyl", "met-off", "acetyl", "none", "-Met", "N-acetyl"):
        assert accepted in msg


@pytest.mark.parametrize("legacy,want", [
    ("-Met,N-acetyl", "-Met,N-acetyl"), ("-Met+N-acetyl", "-Met,N-acetyl"),
    ("n-acetyl", "N-acetyl"), ("-met", "-Met"), ("none", "unmodified"), ("", "unmodified"),
    ("-Met, none", "-Met"),
])
def test_forms_legacy_spellings_unchanged(tmp_path, legacy, want):
    assert _mass(tmp_path, legacy)[1] == want


def test_forms_legacy_input_gives_bitwise_same_result_as_before(tmp_path):
    """Valid legacy rows: result equals the enumerated target of the same form."""
    fasta = tmp_path / "db.fasta"
    fasta.write_text(FASTA)
    enum = {t["form"]: t["mono"] for t in te._both_kinds("P1", "GENA", SEQ, 1, 0)}
    for nterm, nph, form in (("-Met,N-acetyl", 1, "-Met,N-acetyl,1xPhospho"), ("-Met", 0, "-Met"), ("", 0, "unmodified")):
        mono, got = _mass(tmp_path, nterm, nph)
        assert got == form and mono == enum[form]
