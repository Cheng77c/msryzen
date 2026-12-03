"""Facts v2 core (P4-A1, DEC-100): what a fact read, how files are de-duplicated, which rows are
decoys, and that the v1 keys did not move.

Every case runs the real extractor (``compute_facts``) over real tool output: the sage example
table the repo ships (a stratified sample of a real run), TopPIC's real PrSM table, philosopher's
real ``psm.tsv`` micro fixture. Where a table is made bigger it is the real one repeated
whole, and the true row count comes from an independent ``wc -l``, never from the code under test.
"""
from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from topdown_agent.service import declarative
from topdown_agent.service.facts import compute_facts
from topdown_agent.service.specs import TOOL_SPECS

#: The tools whose facts are configured beside a Python builder (not by a declared command line).
TOOL_FACTS = {n: s.facts for n, s in TOOL_SPECS.items() if s.facts and s.invocation == ()}

from .test_facts import REPO, _case_facts, _outputs

SAGE = REPO / "topdown_agent/service/tooldefs/sage/example/results.sage.tsv"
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

def test_a_table_of_over_250k_rows_reports_every_row_read(big_sage: Path) -> None:
    rows = _wc_l(big_sage) - 1            # minus the header; true value, independent of the code
    assert rows == COPIES * 631 and rows >= 250_000
    f = compute_facts(TOOL_SPECS["sage"], output_files=(str(big_sage),), input_paths=(), params={})
    assert f["facts_status"] == "ok" and f["schema"] == 2
    psm = f["psm"]
    assert psm["rows"] == rows
    assert psm["coverage"]["rows_read"] == rows == psm["coverage"]["rows_total"]
    assert psm["coverage"]["complete"] is True and psm["coverage"]["why"] is None
    assert psm["coverage"]["files_read"] == 1 and psm["coverage"]["mode"] == "stream"
    assert psm["target_at_q"] == COPIES * 300 and psm["target"] == COPIES * 300
    assert psm["decoy"] == COPIES * 331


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

def _truth_sage() -> tuple[int, int, int]:
    """(targets, decoys, decoys within q<=0.01), straight from the table with the csv module."""
    with SAGE.open() as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    return (sum(r["label"] != "-1" for r in rows), sum(r["label"] == "-1" for r in rows),
            sum(r["label"] == "-1" and float(r["spectrum_q"]) <= 0.01 for r in rows))


def test_label_column_table_gives_decoys_and_an_fdr_estimate() -> None:
    targets, decoys, decoys_at_q = _truth_sage()
    f = compute_facts(TOOL_SPECS["sage"], output_files=(str(SAGE),), input_paths=(), params={})
    p = f["psm"]
    assert (p["target"], p["decoy"]) == (targets, decoys) == (300, 331)
    assert p["decoy_status"] == "present" and p["decoy_at_q"] == decoys_at_q == 21
    assert p["fdr_estimate"] == decoys_at_q / p["target_at_q"]
    assert "decoy" in p["basis"] and p["source"]["files"][0]["size"] == SAGE.stat().st_size


def _perc(tmp_path: Path, rows: list[tuple[float, str]], decoy: dict | None = None) -> dict:
    head = "PSMId\tscore\tq-value\tposterior_error_prob\tpeptide\tproteinIds\n"
    (tmp_path / "target_psms.tsv").write_text(head + "".join(
        f"s.{i}\t0\t{q}\t0.03\tK.PEP{i}.R\t{prot}\n" for i, (q, prot) in enumerate(rows)))
    conf = {"kind": "psm", "output_type": "percolator_tsv", "pattern": "target_psms.tsv",
            "q_column": "q-value", "protein_column": "proteinIds", "q_threshold": 0.01}
    if decoy is not None:
        conf["decoy"] = decoy
    spec = replace(TOOL_SPECS["percolator"], facts={"psm_fdr": conf})
    return compute_facts(spec, output_files=_outputs("percolator", tmp_path), input_paths=(),
                         params={})["psm_fdr"]


def test_a_target_with_the_tag_in_the_middle_is_not_a_decoy_under_any_declaration(tmp_path: Path) -> None:
    rows = [(0.005, "protein_rev_domain"), (0.005, "sp|P1|rev_kinase_HUMAN"), (0.005, "rev_P1")]
    p = _perc(tmp_path, rows, {"by": "prefix", "column": "proteinIds", "tag": "rev_"})
    assert (p["target"], p["decoy"], p["target_at_q"]) == (2, 1, 2)
    assert p["decoy_status"] == "present" and p["decoy_tag_source"] == "declaration"
    p = _perc(tmp_path, rows, {"by": "prefix", "column": "proteinIds", "tag": "_rev", "position": "suffix"})
    assert p["decoy"] == 0 and p["decoy_status"] == "none_found" and "fdr_estimate" not in p


def test_a_suffix_tag_is_honoured(tmp_path: Path) -> None:
    p = _perc(tmp_path, [(0.005, "P1_decoy"), (0.005, "P2"), (0.9, "P3_decoy")],
              {"by": "prefix", "column": "proteinIds", "tag": "_decoy", "position": "suffix"})
    assert (p["target"], p["decoy"], p["target_at_q"], p["decoy_at_q"]) == (1, 2, 1, 1)
    assert p["fdr_estimate"] == 1.0


def test_no_declared_tag_falls_back_to_rev_and_says_so(tmp_path: Path) -> None:
    p = _perc(tmp_path, [(0.005, "rev_P1"), (0.005, "P2")],
              {"by": "prefix", "column": "proteinIds"})
    assert p["decoy"] == 1 and p["decoy_tag_source"] == "default"


def test_undeclared_gives_no_decoy_numbers(tmp_path: Path) -> None:
    head = "PSMId\tscore\tq-value\tpeptide\tproteinIds\n"
    (tmp_path / "target_psms.tsv").write_text(head + "s.0\t0\t0.005\tK.A.R\trev_P1\n")
    spec = replace(TOOL_SPECS["percolator"], facts={"psm_fdr": {
        "kind": "psm", "output_type": "percolator_tsv", "pattern": "target_psms.tsv",
        "q_column": "q-value"}})
    p = compute_facts(spec, output_files=_outputs("percolator", tmp_path), input_paths=(),
                      params={})["psm_fdr"]
    assert p["decoy_status"] == "undeclared" and p["target_at_q"] == 1
    assert not {"decoy", "target", "fdr_estimate"} & set(p)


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


def test_a_product_without_decoy_rows_gets_no_fdr_estimate() -> None:
    """Philosopher's real psm.tsv holds no decoy rows. Even when a configuration declares a
    prefix rule over it, nothing is estimated: `none_found`, no `decoy`-based numbers."""
    spec = replace(TOOL_SPECS["philosopher-report"], facts={
        "psm": {"kind": "psm", "output_type": "psm_tsv", "q_column": "PeptideProphet Probability",
                "decoy": {"by": "prefix", "column": "Protein", "tag": "rev_"}}})
    f = compute_facts(spec, output_files=(str(PHILO_PSM),), input_paths=(), params={})
    p = f["psm"]
    assert f["facts_status"] == "ok" and p["decoy_status"] == "none_found" and p["decoy"] == 0
    assert "fdr_estimate" not in p and "decoy_at_q" not in p
    assert p["rows"] == _wc_l(PHILO_PSM) - 1


def test_philosopher_report_facts_carry_no_decoy_keys(tmp_path: Path) -> None:
    f = _case_facts("philosopher-report", tmp_path)
    for k, v in f.items():
        if isinstance(v, dict):
            assert not {"decoy", "fdr_estimate", "target"} & set(v), k


# ── de-duplication and several files ────────────────────────────────────────────

PEPXML = "<x>\n" + "<spectrum_query/>\n" * 3 + "</x>\n"


def _msfragger(tmp_path: Path) -> dict:
    return compute_facts(TOOL_SPECS["msfragger-closed"],
                         output_files=_outputs("msfragger-closed", tmp_path), input_paths=(), params={})


def test_a_hard_link_is_one_file(tmp_path: Path) -> None:
    (tmp_path / "s_rank1.pepXML").write_text(PEPXML)
    os.link(tmp_path / "s_rank1.pepXML", tmp_path / "t_rank1.pepXML")
    psm = _msfragger(tmp_path)["psm"]
    assert psm["count"] == 3 and len(psm["files"]) == 1
    (drop,) = psm["dedupe"]["dropped"]
    assert drop["by"] == "inode" and drop["same_as"].endswith("s_rank1.pepXML")
    assert psm["coverage"]["files_considered"] == psm["coverage"]["files_read"] == 1


def test_a_symlink_to_a_file_is_one_file(tmp_path: Path) -> None:
    (tmp_path / "s_rank1.pepXML").write_text(PEPXML)
    os.symlink(tmp_path / "s_rank1.pepXML", tmp_path / "t_rank1.pepXML")
    assert _msfragger(tmp_path)["psm"]["count"] == 3


def test_two_different_samples_with_the_same_bytes_are_two_files(tmp_path: Path) -> None:
    """De-duplication is by file identity, not by content: a copied sample is another sample."""
    (tmp_path / "s_rank1.pepXML").write_text(PEPXML)
    shutil.copy(tmp_path / "s_rank1.pepXML", tmp_path / "t_rank1.pepXML")
    psm = _msfragger(tmp_path)["psm"]
    assert psm["count"] == 6 and len(psm["files"]) == 2 and "dedupe" not in psm


def test_rank_files_of_different_content_are_summed(tmp_path: Path) -> None:
    (tmp_path / "s_rank1.pepXML").write_text(PEPXML)
    (tmp_path / "s_rank2.pepXML").write_text("<x>\n<spectrum_query/>\n</x>\n")
    psm = _msfragger(tmp_path)["psm"]
    assert psm["count"] == 4 and psm["coverage"]["files_read"] == 2


def test_toppic_counts_the_main_table_not_the_single_variant(tmp_path: Path) -> None:
    # The real PrSM table (14 PrSMs, 4 proteins) written as the main table and again as _single.
    for name in ("a_toppic_prsm.tsv", "a_toppic_prsm_single.tsv"):
        shutil.copy(PRSM, tmp_path / name)
    f = compute_facts(TOOL_SPECS["toppic"], output_files=_outputs("toppic", tmp_path),
                      input_paths=(), params={})
    ident = f["identifications"]
    assert (ident["count"], ident["proteins"]) == (14, 4)
    assert ident["file"].endswith("a_toppic_prsm.tsv") and "files" not in ident
    assert ident["coverage"]["files_read"] == 1 and ident["coverage"]["rows_read"] == 14


def test_toppic_main_table_is_found_even_when_the_single_one_sorts_first(tmp_path: Path) -> None:
    for name in ("a_toppic_prsm_single.tsv", "b_toppic_prsm.tsv"):
        shutil.copy(PRSM, tmp_path / name)
    out = _outputs("toppic", tmp_path)
    assert out[0].endswith("a_toppic_prsm_single.tsv")        # the order the tool left them in
    ident = compute_facts(TOOL_SPECS["toppic"], output_files=out, input_paths=(),
                          params={})["identifications"]
    assert ident["file"].endswith("b_toppic_prsm.tsv") and ident["count"] == 14


def test_toppic_two_samples_are_summed_and_proteins_are_a_union(tmp_path: Path) -> None:
    for name in ("a_toppic_prsm.tsv", "b_toppic_prsm.tsv"):
        shutil.copy(PRSM, tmp_path / name)
    ident = compute_facts(TOOL_SPECS["toppic"], output_files=_outputs("toppic", tmp_path),
                          input_paths=(), params={})["identifications"]
    assert ident["count"] == 28 and ident["proteins"] == 4          # same 4 proteins in both
    assert {v["count"] for v in ident["per_file"].values()} == {14}
    assert ident["coverage"]["files_read"] == 2 and ident["coverage"]["rows_read"] == 28


def test_ionquant_roles_are_not_added_up(tmp_path: Path) -> None:
    (tmp_path / "combined_ion.tsv").write_text("Ion\n" + "x\n" * 7)
    for exp, n in (("e1", 4), ("e2", 6)):
        (tmp_path / exp).mkdir()
        (tmp_path / exp / "ion.tsv").write_text("Ion\n" + "y\n" * n)
    ions = compute_facts(TOOL_SPECS["ionquant"], output_files=_outputs("ionquant", tmp_path),
                         input_paths=(), params={})["ions"]
    assert ions["count"] == 7 and ions["by_role"] == {"combined_ion.tsv": 7, "ion.tsv": 10}
    assert ions["coverage"]["rows_read"] == 17 and ions["coverage"]["files_read"] == 3


def test_one_unreadable_file_does_not_take_the_others_numbers(tmp_path: Path) -> None:
    (tmp_path / "s_rank1.pepXML").write_text(PEPXML)
    (tmp_path / "s_rank2.pepXML").write_text(PEPXML)
    out = _outputs("msfragger-closed", tmp_path)
    (tmp_path / "s_rank2.pepXML").unlink()
    (tmp_path / "s_rank2.pepXML").mkdir()                          # present, but not a file
    psm = compute_facts(TOOL_SPECS["msfragger-closed"], output_files=out, input_paths=(),
                        params={})["psm"]
    assert psm["count"] == 3
    cov = psm["coverage"]
    assert cov["complete"] is False and cov["files_considered"] == 2 and cov["files_read"] == 1
    assert cov["why"].startswith("unreadable:") and cov["rows_total"] is None


def test_all_files_unreadable_is_an_error_fact_not_a_zero(tmp_path: Path) -> None:
    (tmp_path / "s.pepXML").write_text(PEPXML)
    out = _outputs("msfragger-closed", tmp_path)
    (tmp_path / "s.pepXML").unlink()
    (tmp_path / "s.pepXML").mkdir()
    f = compute_facts(TOOL_SPECS["msfragger-closed"], output_files=out, input_paths=(), params={})
    assert "psm" not in f and f["facts_status"].startswith("error:")


def test_a_truncated_mzml_says_the_input_was_cut(tmp_path: Path) -> None:
    f = tmp_path / "a.mzML"
    f.write_text('<mzML><run><spectrumList count="9"><spectrum index="0"></spectrum></spectrumList>')
    spectra = compute_facts(TOOL_SPECS["msconvert"], output_files=_outputs("msconvert", tmp_path),
                            input_paths=(), params={})["spectra"]
    assert spectra["coverage"]["complete"] is False and spectra["coverage"]["why"] == "truncated_input"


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


def _tmti(tmp_path: Path, names: list[str]) -> dict:
    for n in names:
        shutil.copy(TMTI / f"abundance_protein_{n}.tsv", tmp_path / f"abundance_protein_{n}.tsv")
    return compute_facts(TOOL_SPECS["tmtintegrator"], output_files=_outputs("tmtintegrator", tmp_path),
                         input_paths=(), params={})["channels"]


def _truth_channels(path: Path) -> tuple[int, dict[str, int]]:
    """Rows and non-missing cells per channel column, by the csv module."""
    with path.open() as fh:
        rd = csv.reader(fh, delimiter="\t")
        head = next(rd)
        first = head.index("ReferenceIntensity") + 1
        rows = [r for r in rd if r]
    miss = {"", "NA", "nan", "NaN", "null", "None"}
    return len(rows), {h: sum(r[first + i].strip() not in miss for r in rows)
                       for i, h in enumerate(head[first:])}


def test_three_normalisations_of_a_real_tmt_report_keep_the_v1_keys(tmp_path: Path) -> None:
    """TMT-Integrator writes abundance_protein_{MD,GN,None}.tsv of the same proteins. The v1 keys
    (`file`, `rows`, `nonmissing`) are the first file's, exactly as with one file; nothing is added."""
    n, want = _truth_channels(TMTI / "abundance_protein_GN.tsv")        # sorted first
    assert n == 30
    ch = _tmti(tmp_path, ["MD", "GN", "None"])
    assert ch["rows"] == n and ch["nonmissing"] == want and ch["file"].endswith("_GN.tsv")
    assert sorted(Path(p).name for p in ch["per_file"]) == [
        "abundance_protein_GN.tsv", "abundance_protein_MD.tsv", "abundance_protein_None.tsv"]
    assert ch["coverage"]["files_read"] == 3 and ch["coverage"]["complete"] is True
    one = _tmti(tmp_path / "x" if (tmp_path / "x").mkdir() is None else tmp_path, ["MD"])
    assert one["rows"] == 30 and "per_file" not in one


def test_a_file_without_the_anchor_column_is_reported_in_coverage(tmp_path: Path) -> None:
    (tmp_path / "abundance_protein_ZZ.tsv").write_text("Index\tNumberPSM\nP1\t1\n")
    ch = _tmti(tmp_path, ["MD"])
    cov = ch["coverage"]
    assert cov["files_considered"] == 2 and cov["files_read"] == 1
    assert cov["complete"] is False and cov["why"] == "missing_column:ReferenceIntensity"
    assert cov["rows_total"] is None and ch["rows"] == 30


def test_a_combined_table_without_sample_columns_is_reported_in_coverage(tmp_path: Path) -> None:
    out = tmp_path / "out"
    (out / "e1").mkdir(parents=True)
    (out / "combined_protein.tsv").write_text(
        "Protein\tProtein ID\ta MaxLFQ Intensity\nP1\ti1\t5\n")
    (out / "e1" / "combined_protein.tsv").write_text("Protein\tProtein ID\nP1\ti1\n")
    prot = compute_facts(TOOL_SPECS["ionquant"],
                         output_files=(str(out / "combined_protein.tsv"),
                                       str(out / "e1" / "combined_protein.tsv")),
                         input_paths=(), params={})["proteins"]
    cov = prot["coverage"]
    assert cov["files_considered"] == 2 and cov["files_read"] == 1 and cov["complete"] is False
    assert cov["why"] == "missing_column:sample_suffix" and prot["proteins"] == 1


def test_features_no_longer_count_blank_lines(tmp_path: Path) -> None:
    """v1 changed deliberately (design 2.9): `lines - 1` counted blank lines; now data rows only."""
    (tmp_path / "s_ms1.feature").write_text("ID\tMass\n1\t1000\n\n2\t2000\n\n")
    f = compute_facts(TOOL_SPECS["topfd"], output_files=_outputs("topfd", tmp_path),
                      input_paths=(), params={})
    assert "features" in f and f["features"]["count"] == 2


def test_spectra_of_several_inputs_are_summed(tmp_path: Path) -> None:
    """v1 changed deliberately (G4-1 de-dup basis): the first msalign file only -> all of them."""
    (tmp_path / "a_ms2.msalign").write_text("BEGIN IONS\nEND IONS\n" * 3)
    (tmp_path / "b_ms2.msalign").write_text("BEGIN IONS\nEND IONS\n" * 2)
    sp = compute_facts(TOOL_SPECS["topfd"], output_files=_outputs("topfd", tmp_path),
                       input_paths=(), params={})["spectra"]
    assert sp["count"] == 5 and sorted(sp["files"].values()) == [2, 3]


def test_identifications_of_several_samples_are_summed(tmp_path: Path) -> None:
    for n in ("a_toppic_prsm.tsv", "b_toppic_prsm.tsv", "c_toppic_prsm.tsv"):
        shutil.copy(PRSM, tmp_path / n)
    ident = compute_facts(TOOL_SPECS["toppic"], output_files=_outputs("toppic", tmp_path),
                          input_paths=(), params={})["identifications"]
    assert ident["count"] == 42 and ident["proteins"] == 4


def test_a_malformed_decoy_block_fails_at_load() -> None:
    base = {"output_type": "psm_tsv", "q_column": "q"}
    for bad in ({"by": "guess"}, {"by": "column"}, "nope"):
        with pytest.raises(declarative.DeclarationError, match="decoy"):
            declarative.contract_facts({"contract": {"facts": {"psm": {**base, "decoy": bad}}}})
    declarative.contract_facts({"contract": {"facts": {"psm": {**base, "decoy": {"by": "none"}}}}})
