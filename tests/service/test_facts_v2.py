"""Facts v2 core (P4-A1, DEC-100): what a fact read, how files are de-duplicated, which rows are
decoys, and that the v1 keys did not move.

Every case runs the real extractor (``compute_facts``) over real tool output: the sage example
table the repo ships (a stratified sample of a real run), TopPIC's real PrSM table, philosopher's
real ``psm.tsv`` micro fixture. Where a table is made bigger it is the real one repeated
whole, and the true row count comes from an independent ``wc -l``, never from the code under test.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from tests.helpers.tool_dirs import tool_dir
from topdown_agent.service import declarative
from topdown_agent.service.specs import TOOL_SPECS

#: The tools whose facts are configured beside a Python builder (not by a declared command line).
TOOL_FACTS = {n: s.facts for n, s in TOOL_SPECS.items() if s.facts and s.invocation == ()}

from .test_facts import REPO, _case_facts

SAGE = tool_dir("sage") / "example/results.sage.tsv"
PRSM = REPO / "tests/fixtures/seed_cases/toppic-index-race/reference/healthy_prsm.tsv"
PHILO_PSM = REPO / "tests/data/micro/bu-dda/psm.tsv"
GOLDEN = REPO / "tests/fixtures/facts_v1/baseline_e7087c53.json"

#: Real sage rows, 631 of them; repeated whole this many times they exceed 250 000.
COPIES = 398


def _wc_l(path: Path) -> int:
    """The line count from the system's `wc -l` — independent of everything under test."""
    return int(subprocess.run(["wc", "-l", str(path)], capture_output=True, text=True,
                              check=True).stdout.split()[0])


@pytest.fixture(scope="module")
def big_sage(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The real sage table, whole, repeated 398 times (key column made unique per copy; every
    other cell untouched): 251 138 data rows."""
    out = tmp_path_factory.mktemp("big_sage") / "results.sage.tsv"
    lines = SAGE.read_text().splitlines(True)
    with out.open("w") as fh:
        fh.write(lines[0])
        for c in range(COPIES):
            for ln in lines[1:]:
                cells = ln.split("\t")
                cells[0] = f"{cells[0]}{c:04d}"
                fh.write("\t".join(cells))
    return out


# ── G4-1: how much of a 250 000-row table was read ──────────────────────────────


def test_the_same_table_through_the_contract_checks_says_it_was_cut(big_sage: Path) -> None:
    rows = _wc_l(big_sage) - 1
    _, got, meta = declarative._read_table_meta(big_sage)
    # The bound is not widened; the reader says it stopped. (Measured on this table: the header
    # line and 200 000 data lines are read, the 0-based line counter stops at the next one.)
    assert meta == {"rows_read": 200_000, "truncated": True, "limit": 200_000}
    assert len(got) == 200_000 < rows
    failure, notes = declarative.run_check("table.has_data_rows", big_sage, {}, {})
    assert failure is None and notes == [f"{big_sage.name}: 只检查了前 200000 行"]
    failure, notes = declarative.run_check("psm.target_decoy_both_present", big_sage,
                               {"label_column": "label", "decoy_values": ["-1"]}, {})
    assert failure is None and "只检查了前 200000 行" in notes[0]


def test_a_failure_on_a_cut_table_is_not_softened_by_the_note(big_sage: Path) -> None:
    failure, notes = declarative.run_check("table.values_in_range", big_sage,
                               {"column": "spectrum_q", "min": 0, "max": 0.0001}, {})
    assert failure and "outside" in failure and notes == []


def test_a_table_that_fits_is_not_marked_cut() -> None:
    _, rows, meta = declarative._read_table_meta(SAGE)
    assert meta == {"rows_read": 631, "truncated": False, "limit": 200_000} and len(rows) == 631
    assert declarative.run_check("table.has_data_rows", SAGE, {}, {}) == (None, [])


def test_read_table_is_unchanged_for_its_callers() -> None:
    header, rows = declarative._read_table(SAGE)
    h2, r2, _ = declarative._read_table_meta(SAGE)
    assert (header, rows) == (h2, r2)


# ── decoys: declared, never guessed ─────────────────────────────────────────────


def test_decoy_rule_is_one_function_for_facts_and_checks() -> None:
    rule = declarative.decoy_rule({"decoy": {"by": "prefix", "column": "p", "tag": "rev_"}}, {})
    assert declarative.is_decoy(rule, "rev_A") and declarative.is_decoy(rule, "rev_A,rev_B")
    assert not declarative.is_decoy(rule, "A_rev_B") and not declarative.is_decoy(rule, "rev_A,B") and not declarative.is_decoy(rule, "")
    assert declarative.decoy_rule({}, {}) is None and declarative.decoy_rule({"decoy": {"by": "none"}}, {}).by == "none"
    with pytest.raises(ValueError):
        declarative.decoy_rule({"decoy": {"by": "guess"}}, {})
    with pytest.raises(ValueError):
        declarative.decoy_rule({"decoy": {"by": "column"}}, {})


def test_a_toolpack_may_declare_decoy_and_pattern() -> None:
    conf = {"output_type": "psm_tsv", "q_column": "q", "pattern": "*.tsv",
            "decoy": {"by": "column", "column": "label", "values": ["-1"]}}
    got = declarative.contract_facts({"contract": {"facts": {"psm": conf}}})
    assert got == {"psm": conf}
    with pytest.raises(declarative.DeclarationError):
        declarative.contract_facts({"contract": {"facts": {"psm": {**conf, "guess": 1}}}})


def test_the_contract_check_no_longer_matches_a_tag_in_the_middle(tmp_path: Path) -> None:
    """declarative's `psm.target_decoy_both_present` used `tag in cell`: a table whose only 'decoys'
    are targets with `rev_` in the middle passed. It now says there are no decoys."""
    t = tmp_path / "t.tsv"
    t.write_text("proteins\tq\nprotein_rev_domain\t0.1\nsp|P1|rev_kinase_HUMAN\t0.1\nP3\t0.1\n")
    failure, _ = declarative.run_check("psm.target_decoy_both_present", t,
                           {"protein_column": "proteins", "tag": "rev_"}, {})
    assert failure and "no protein accession carrying the decoy tag" in failure
    t.write_text("proteins\tq\nrev_P1\t0.1\nP3\t0.1\n")
    assert declarative.run_check("psm.target_decoy_both_present", t,
                     {"protein_column": "proteins", "tag": "rev_"}, {})[0] is None


# ── de-duplication and several files ────────────────────────────────────────────

PEPXML = "<x>\n" + "<spectrum_query/>\n" * 3 + "</x>\n"


# ── v1 keys did not move ────────────────────────────────────────────────────────

#: Deliberate changes to v1 keys, each with its reason (DEC-100). Anything else must be equal.
_EXPECTED_V1_DELTA = {
    # target_psms.tsv holds no decoy rows: `decoy: 0` / `target: N` are no longer reported (§2.5).
    "percolator": {"psm_fdr": {"decoy", "target"}},
}


def _norm(v, base: str):
    if isinstance(v, dict):
        return {_norm(k, base): _norm(x, base) for k, x in v.items()}
    if isinstance(v, list):
        return [_norm(x, base) for x in v]
    return v.replace(base, "<T>") if isinstance(v, str) else v


def test_v1_keys_of_every_tool_equal_the_baseline(tmp_path: Path) -> None:
    """Facts computed on the pre-v2 code (commit e7087c53, same per-tool healthy output builders)
    are the reference. Every v1 key keeps its value (a v1 `basis` too); v2 only adds keys."""
    golden = json.loads(GOLDEN.read_text())
    assert set(golden) == set(TOOL_FACTS)
    for tool, want in golden.items():
        d = tmp_path / tool
        d.mkdir()
        got = _norm(_case_facts(tool, d, {"only_psms": True} if tool == "percolator" else None), str(d))
        assert got.pop("schema") == 2
        for key, drop in _EXPECTED_V1_DELTA.get(tool, {}).items():
            for k in drop:
                want[key].pop(k)
        for key, v1 in want.items():
            if isinstance(v1, dict):
                assert {k: got[key][k] for k in v1} == v1, (tool, key)
            else:
                assert got[key] == v1, (tool, key)
        # and the v1 keys that were *not* there stay out of the way: nothing v1 vanished
        assert set(want) <= set(got), tool


# ── fix round 1 (FABLE-1) ───────────────────────────────────────────────────────

TMTI = REPO / "tests/fixtures/tmti_three_norm"


def test_a_malformed_decoy_block_fails_at_load() -> None:
    base = {"output_type": "psm_tsv", "q_column": "q"}
    for bad in ({"by": "guess"}, {"by": "column"}, "nope"):
        with pytest.raises(declarative.DeclarationError, match="decoy"):
            declarative.contract_facts({"contract": {"facts": {"psm": {**base, "decoy": bad}}}})
    declarative.contract_facts({"contract": {"facts": {"psm": {**base, "decoy": {"by": "none"}}}}})
