"""R1-AGENT3：TopPIC 事实层的口径。

R1d 依据：tpl-td 三次都把「E 值 ≤ 0.01 的 53 个谱图匹配」说成「53 个蛋白形式」（实为蛋白形式 23、
蛋白 9）；self-td-two #2 把 proteoform 表里 Q 值列的「-」当成「0 个通过」。事实里要写明
蛋白形式表自己的截断口径、比率块要写明分子是谱图匹配；知识卡里的读表办法要真能算出共有数。
"""
from __future__ import annotations

import json
from pathlib import Path

from tests.skills.conftest import run_python_script
from topdown_agent.service import facts as F
from topdown_agent.service.facts import compute_facts
from topdown_agent.service.specs import TOOL_SPECS

from .test_facts import _outputs

REPO = Path(__file__).resolve().parents[2]
_PRSM = REPO / "tests/fixtures/seed_cases/toppic-index-race/reference/healthy_prsm.tsv"
CARD = REPO / "packs/toppic-suite/1.8.1/skills/toppic/SKILL.md"
_SCRIPT = REPO / "packs/toppic-suite/1.8.1/skills/toppic/scripts/count_proteoforms.py"
_BLOCK = "BEGIN IONS\nID=0\nEND IONS\n"
_PF_CUT = "Proteoform-level cutoff type:                 \tEVALUE"


def _toppic_run(tmp_path: Path, *, spectra: int = 2000, pf_cut: tuple[str, str] | None = None,
                search: str | None = None) -> dict:
    """healthy_prsm.tsv serves as both TopPIC tables (same preamble); ``pf_cut`` rewrites
    only the proteoform-level cutoff lines of the proteoform table."""
    out = tmp_path / "out"
    out.mkdir(parents=True)
    text = _PRSM.read_text(encoding="utf-8")
    assert _PF_CUT in text                                     # the fixture's own words
    pf = text
    if pf_cut:
        pf = pf.replace(_PF_CUT, f"Proteoform-level cutoff type:                 \t{pf_cut[0]}")
        pf = pf.replace("Proteoform-level cutoff value:                \t0.01",
                        f"Proteoform-level cutoff value:                \t{pf_cut[1]}")
    if search:
        pf = pf.replace("Search type:                                  \tTARGET+DECOY",
                        f"Search type:                                  \t{search}")
    (out / "x_toppic_prsm.tsv").write_text(text, encoding="utf-8")
    (out / "x_toppic_proteoform.tsv").write_text(
        pf + pf.splitlines()[-1] + "\n", encoding="utf-8")
    (out / "x_toppic_proteoform_single.tsv").write_text(pf, encoding="utf-8")
    ms2 = tmp_path / "x_ms2.msalign"
    ms2.write_text(_BLOCK * spectra)
    return compute_facts(TOOL_SPECS["toppic"], output_files=_outputs("toppic", out),
                         input_paths=(str(ms2),), params={})


# ── the proteoform count says which cut it was made under ───────────────────

def test_proteoform_count_carries_the_cut_its_table_declares(tmp_path: Path) -> None:
    f = _toppic_run(tmp_path)
    pf = f["proteoforms"]
    assert pf["count"] == 14 and pf["proteins"] == 4          # rows of the fixture table
    assert pf["scope"] == "evalue_cutoff" and pf["evalue"] == 0.01
    assert "fdr" not in pf


def test_proteoform_cut_is_read_from_the_proteoform_level_lines_not_the_spectrum_ones(tmp_path: Path) -> None:
    f = _toppic_run(tmp_path, pf_cut=("FDR", "0.05"))          # spectrum level stays EVALUE 0.01
    assert f["identifications"]["scope"] == "evalue_cutoff"
    assert f["proteoforms"]["scope"] == "fdr_filtered" and f["proteoforms"]["fdr"] == 0.05


def test_proteoform_fdr_without_a_decoy_search_gets_no_scope(tmp_path: Path) -> None:
    f = _toppic_run(tmp_path, pf_cut=("FDR", "0.01"), search="TARGET")
    assert "scope" not in f["proteoforms"] and f["proteoforms"]["count"] == 14


# ── the rate block names what its numerator counts ──────────────────────────

def test_rate_block_says_its_numerator_is_spectrum_matches_not_proteoforms(tmp_path: Path) -> None:
    r = _toppic_run(tmp_path, spectra=100)["identification_rate"]     # 14 PrSMs of 100 spectra
    assert r["identified"] == 14
    assert "谱图匹配" in r["unit"]
    for words in ("蛋白形式", "蛋白"):
        assert words in r["unit"]                                     # "…不是蛋白形式数、蛋白数"
    assert "谱图匹配" in r["basis"] and "鉴定数" not in r["basis"]


def test_the_per_sample_rows_keep_the_unit_too() -> None:
    steps = [{"input_spectra": {"files": {"/w/a.msalign": 1000}, "count": 1000, "ms_level": 2},
              "identifications": {"count": 400, "scope": "evalue_cutoff", "evalue": 0.01}},
             {"input_spectra": {"files": {"/w/b.msalign": 1000}, "count": 1000, "ms_level": 2},
              "identifications": {"count": 3, "scope": "evalue_cutoff", "evalue": 0.01}}]
    r = F.identification_rate(steps)
    assert r["low"] is True and "谱图匹配" in r["unit"] and "谱图匹配" in r["note"]


# ── the card's table script really computes the overlap (R1d td-two #1 gave up) ──

def _section(heading: str) -> str:
    text = CARD.read_text(encoding="utf-8")
    marker = f"## {heading}"
    assert marker in text, f"Missing heading: {marker}"
    return text.split(marker, 1)[1].split("\n## ", 1)[0]


def _count_proteoforms(tables: list[Path], *, cwd: Path) -> tuple[int, dict]:
    proc = run_python_script(_SCRIPT, ["--tables", *(str(p) for p in tables)], cwd=cwd)
    assert proc.stderr == "", proc.stderr
    return proc.returncode, json.loads(proc.stdout)


def _table(path: Path, rows: list[tuple[str, str, str]]) -> None:
    """A TopPIC proteoform table: a parameter preamble, then the header at 'Data file name'."""
    cols = ["Data file name", "Prsm ID", "Proteoform ID", "Protein accession", "Proteoform",
            "E-value", "Spectrum-level Q-value", "Proteoform-level Q-value"]
    lines = ["********************** Parameters **********************",
             "Protein database file:                        \tdb.fasta",
             "Spectrum-level cutoff type:                   \tEVALUE",
             "********************** Parameters **********************", "",
             "Number of identified proteoforms: %d" % len(rows), "", "\t".join(cols)]
    for i, (pid, acc, form) in enumerate(rows):
        lines.append("\t".join([path.name, str(i), pid, acc, form, "1e-5", "-", "-"]))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_card_recipe_counts_proteoforms_proteins_and_the_shared_ones(tmp_path: Path) -> None:
    a = tmp_path / "st_1_toppic_proteoform_single.tsv"
    b = tmp_path / "st_2_toppic_proteoform_single.tsv"
    # Proteoform IDs 0..2 occur in both files but name different proteoforms; only one pair is the same
    _table(a, [("0", "P1", "AAAA"), ("1", "P2", "BBBB"), ("2", "P3", "CCCC")])
    _table(b, [("0", "P1", "AAAA"), ("1", "P2", "BBXB"), ("2", "P4", "DDDD"), ("3", "P3", "CCCC(+14)")])
    rc, env = _count_proteoforms([a, b], cwd=tmp_path)
    assert rc == 0 and env["ok"] is True
    data = env["data"]
    assert [s["proteoforms"] for s in data["samples"]] == [3, 4]
    assert [s["proteins"] for s in data["samples"]] == [3, 4]
    assert [s["scope"] for s in data["samples"]] == ["evalue_cutoff", "evalue_cutoff"]
    assert data["shared_proteoforms"] == 1 and data["shared_proteins"] == 3
    # the trap the card warns about: the per-file Proteoform ID overlaps in 3 of 3 places
    ids = [{ln.split("\t")[2] for ln in p.read_text().splitlines()[8:]} for p in (a, b)]
    assert len(ids[0] & ids[1]) == 3 != data["shared_proteoforms"]


def test_card_says_a_dash_in_the_q_value_columns_is_not_zero_passing() -> None:
    interp = _section("结果怎么解读")
    assert "Q 值列均为 `-`" in interp
    assert "evalue_cutoff" in interp and "不能解读为 0 个通过" in interp
    assert "Proteoform ID" in interp and "只在文件内有效" in interp


def test_card_names_proteoform_single_table_for_proteoforms_count() -> None:
    scripts = _section("调用哪个脚本")
    assert "scripts/count_proteoforms.py" in scripts
    assert "*_toppic_proteoform_single.tsv" in scripts


def test_a_proteoform_table_without_a_readable_preamble_keeps_its_count_and_gets_no_scope(tmp_path: Path) -> None:
    for name, text in (("noparam", "Data file name\tProteoform ID\tProtein accession\nx\t1\tP1\n"),
                       ("garbage", "Proteoform-level cutoff type:  \nProteoform-level cutoff value: abc\n"
                                   "Data file name\tProteoform ID\tProtein accession\nx\t1\tP1\n")):
        out = tmp_path / name
        out.mkdir()
        (out / "x_toppic_proteoform_single.tsv").write_text(text, encoding="utf-8")
        f = compute_facts(TOOL_SPECS["toppic"], output_files=_outputs("toppic", out),
                          input_paths=(), params={})
        assert f["facts_status"] == "ok", (name, f["facts_status"])
        assert f["proteoforms"]["count"] == 1 and "scope" not in f["proteoforms"], name


# ── fix1：卡里脚本的单样品数、缺表头、路径写法 ─────────────────────────────

def test_card_recipe_single_sample_count_is_rows_like_facts_not_a_set_size(tmp_path: Path) -> None:
    a, b = tmp_path / "a_toppic_proteoform_single.tsv", tmp_path / "b_toppic_proteoform_single.tsv"
    _table(a, [("0", "P1", "AAAA"), ("1", "P1", "AAAA"), ("2", "P2", "BBBB")])   # same key twice
    _table(b, [("0", "P1", "AAAA")])
    rc, env = _count_proteoforms([a, b], cwd=tmp_path)
    assert rc == 0 and env["ok"] is True
    data = env["data"]
    assert [s["proteoforms"] for s in data["samples"]] == [3, 1]     # rows, as proteoforms.count says
    assert data["shared_proteoforms"] == 1                           # the overlap is a set


def test_card_recipe_names_a_missing_header_instead_of_stopiteration(tmp_path: Path) -> None:
    empty = tmp_path / "e_toppic_proteoform_single.tsv"
    empty.write_text("", encoding="utf-8")
    rc, err = _count_proteoforms([empty], cwd=tmp_path)
    assert rc == 1 and err["ok"] is False
    assert err["error_code"] == "HEADER_NOT_FOUND"
    assert "Data file name" in err["next_step"]
    # a header with zero rows fails cleanly with EMPTY_TABLE per L5S spec
    z = tmp_path / "z_toppic_proteoform_single.tsv"
    _table(z, [])
    rc_z, err_z = _count_proteoforms([z], cwd=tmp_path)
    assert rc_z == 1 and err_z["ok"] is False
    assert err_z["error_code"] == "EMPTY_TABLE"


def test_card_recipe_reads_chinese_space_and_backslash_paths(tmp_path: Path) -> None:
    cn = tmp_path / "样品 一"
    cn.mkdir()
    p1 = cn / "x y_toppic_proteoform_single.tsv"
    p2 = tmp_path / "dir\\back_toppic_proteoform_single.tsv"     # a literal backslash in the file name
    for p in (p1, p2):
        _table(p, [("0", "P1", "AAAA"), ("1", "P2", "BBBB")])
    rc1, env1 = _count_proteoforms([p1], cwd=tmp_path)
    rc2, env2 = _count_proteoforms([p2], cwd=tmp_path)
    rc_both, env_both = _count_proteoforms(
        [p1.relative_to(tmp_path), p2.relative_to(tmp_path)],
        cwd=tmp_path,
    )
    assert rc1 == 0 and [s["proteoforms"] for s in env1["data"]["samples"]] == [2]
    assert rc2 == 0 and [s["proteoforms"] for s in env2["data"]["samples"]] == [2]
    assert rc_both == 0 and env_both["data"]["shared_proteins"] == 2


# ── fix1：不合口径的截断值不赋 scope ───────────────────────────────────────

import pytest


@pytest.mark.parametrize("kind,value", [
    ("EVALUE", "nan"), ("EVALUE", "inf"), ("EVALUE", "-inf"), ("EVALUE", "-0.01"),
    ("FDR", "nan"), ("FDR", "inf"), ("FDR", "-0.01"), ("FDR", "1.5"),
])
def test_a_cutoff_that_is_not_a_proper_number_gets_no_scope(tmp_path: Path, kind: str, value: str) -> None:
    f = _toppic_run(tmp_path, pf_cut=(kind, value))
    assert f["facts_status"] == "ok" and f["proteoforms"]["count"] == 14
    assert "scope" not in f["proteoforms"], f["proteoforms"]
    assert "fdr" not in f["proteoforms"] and "evalue" not in f["proteoforms"]


@pytest.mark.parametrize("kind,value,scope", [
    ("EVALUE", "10", "evalue_cutoff"), ("EVALUE", "0", "evalue_cutoff"),
    ("FDR", "0.05", "fdr_filtered"),
])
def test_a_proper_cutoff_still_gets_its_scope(tmp_path: Path, kind: str, value: str, scope: str) -> None:
    assert _toppic_run(tmp_path, pf_cut=(kind, value))["proteoforms"]["scope"] == scope


@pytest.mark.parametrize("value", ["0", "1"])
def test_an_fdr_cut_at_the_ends_of_the_range_gets_no_scope(tmp_path: Path, value: str) -> None:
    # 1 is 100% FDR (nothing filtered) and 0 is no usable cut: neither is "fdr_filtered" (L2b-F4).
    f = _toppic_run(tmp_path, pf_cut=("FDR", value))
    assert "scope" not in f["proteoforms"] and "fdr" not in f["proteoforms"]
