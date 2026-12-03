"""R1-AGENT2 AB-2：库与样品不匹配时，工具返回里要有「鉴定率」和一条书面诊断。

依据 R1-DEV：d2-erwinia-with-human-db 两次、d2-td-wrong-species 两次都只报了一个很小的命中数，
没有分母，也没有人提醒「率低先核对蛋白库」。
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from topdown_agent.service import facts as F
from topdown_agent.service.facts import compute_facts
from topdown_agent.service.specs import TOOL_SPECS

from .test_facts import _outputs

REPO = Path(__file__).resolve().parents[2]
_PRSM = REPO / "tests/fixtures/seed_cases/toppic-index-race/reference/healthy_prsm.tsv"
_BLOCK = "BEGIN IONS\nID=0\nEND IONS\n"


def _toppic(tmp_path: Path, spectra: int, cut: tuple[str, str] | None = None,
            params: dict | None = None, search: str | None = None) -> dict:
    """healthy_prsm.tsv (14 PrSMs); its preamble says EVALUE 0.01. ``cut`` rewrites it."""
    out = tmp_path / "out"
    out.mkdir()
    text = _PRSM.read_text(encoding="utf-8")
    assert "Spectrum-level cutoff type:                   \tEVALUE" in text   # the fixture's own words
    if cut:
        text = text.replace("Spectrum-level cutoff type:                   \tEVALUE",
                            f"Spectrum-level cutoff type:                   \t{cut[0]}")
        text = text.replace("Spectrum-level cutoff value:                  \t0.01",
                            f"Spectrum-level cutoff value:                  \t{cut[1]}")
    if search:
        text = text.replace("Search type:                                  \tTARGET+DECOY",
                            f"Search type:                                  \t{search}")
    (out / "x_toppic_prsm.tsv").write_text(text, encoding="utf-8")
    ms2 = tmp_path / "x_ms2.msalign"
    ms2.write_text(_BLOCK * spectra)
    return compute_facts(TOOL_SPECS["toppic"], output_files=_outputs("toppic", out),
                         input_paths=(str(ms2),), params=params or {})


def test_toppic_default_run_is_an_evalue_cut_and_never_called_fdr(tmp_path: Path) -> None:
    f = _toppic(tmp_path, spectra=2000)                      # fixture: EVALUE 0.01; 14 / 2000 = 0.7 %
    assert f["identifications"]["scope"] == "evalue_cutoff" and f["identifications"]["evalue"] == 0.01
    r = f["identification_rate"]
    assert (r["identified"], r["searched"], r["evalue"]) == (14, 2000, 0.01)
    assert "fdr" not in r and r["low"] is True
    assert "E 值 ≤ 0.01" in r["note"] and "FDR" not in r["note"] and "FDR" not in r["basis"]
    for words in ("鉴定率异常低", "蛋白库与样品物种不符", "质量误差或酶切设置", "核对蛋白库来源",
                  "富集样品、开放搜索或 labile 修饰搜索"):
        assert words in r["note"]


def test_toppic_fdr_cut_with_decoys_is_an_fdr_rate(tmp_path: Path) -> None:
    f = _toppic(tmp_path, spectra=2000, cut=("FDR", "0.05"))
    assert f["identifications"]["scope"] == "fdr_filtered" and f["identifications"]["fdr"] == 0.05
    r = f["identification_rate"]
    assert r["fdr"] == 0.05 and "5% FDR 下" in r["note"]


def test_toppic_fdr_without_a_decoy_search_is_no_rate(tmp_path: Path) -> None:
    f = _toppic(tmp_path, spectra=2000, cut=("FDR", "0.01"), search="TARGET")
    assert "scope" not in f["identifications"] and "identification_rate" not in f


def test_the_preamble_decides_not_the_params(tmp_path: Path) -> None:
    f = _toppic(tmp_path, spectra=2000, params={"spectrum_cutoff_type": "FDR"})
    assert f["identifications"]["scope"] == "evalue_cutoff"


def test_toppic_ordinary_rate_carries_no_note(tmp_path: Path) -> None:
    r = _toppic(tmp_path, spectra=100)["identification_rate"]  # 14 %
    assert r["low"] is False and "note" not in r


def _fx(**kw) -> dict:
    return {"facts_status": "ok", **kw}


_SEARCH = _fx(input_spectra={"files": {"a.mzML": 919}, "count": 919, "ms_level": 2})
_REPORT = lambda n: _fx(psm={"count": n, "scope": "fdr_filtered", "fdr": 0.01})  # noqa: E731


def _sample(name: str, n: int) -> dict:
    return _fx(input_spectra={"files": {f"/w/{name}.mzML": n}, "count": n, "ms_level": 2})


def _tag(f: dict, node: str) -> dict:
    return {**f, "_node": node}


#: two samples: search -> report per sample; ids are what the run's DAG calls the nodes
_LINEAGE = {"rA": ["pA"], "pA": ["sA"], "rB": ["pB"], "pB": ["sB"], "rC": ["pC"], "pC": ["sC"]}


def _pipeline(order: list[str], ids: dict[str, int]) -> list[dict]:
    search = {k: _tag(_sample(f"samp{k}", 1000), f"s{k}") for k in "ABC"}
    report = {k: _tag(_REPORT(ids[k]), f"r{k}") for k in "ABC"}
    return [search[k] for k in "ABC"] + [report[k] for k in order]


def test_each_sample_is_judged_and_the_bad_one_is_named() -> None:
    r = F.identification_rate(_pipeline("ABC", {"A": 400, "B": 3, "C": 500}), _LINEAGE)
    assert [x["sample"] for x in r["per_sample"]] == ["sampA", "sampB", "sampC"]
    assert r["low"] is True and "样品 sampB" in r["note"]
    assert "sampA" not in r["note"] and "sampC" not in r["note"]
    assert r["rate"] > F.MIN_IDENTIFICATION_RATE            # the total alone would have hidden it


def test_report_order_does_not_decide_which_sample_is_which() -> None:
    """cx 复查的错配：报告步按提交时间排成 B、A、C，按顺序 zip 会把 B 的 3 条算给 A。"""
    r = F.identification_rate(_pipeline("BAC", {"A": 400, "B": 3, "C": 500}), _LINEAGE)
    low = [x["sample"] for x in r["per_sample"] if x["low"]]
    assert low == ["sampB"] and "样品 sampB" in r["note"] and "sampA" not in r["note"]


def test_without_the_dag_there_is_only_the_total() -> None:
    steps = _pipeline("BAC", {"A": 400, "B": 3, "C": 500})
    for lineage in (None, {}, {"rA": ["sA"], "rB": ["sA"], "rC": ["sC"]}):   # none / two reports on one search
        r = F.identification_rate(steps, lineage)
        assert "per_sample" not in r and r["searched"] == 3000 and r["low"] is False


def test_good_samples_only_give_no_note_but_keep_the_per_sample_list() -> None:
    r = F.identification_rate(_pipeline("BAC", {"A": 300, "B": 200, "C": 250}), _LINEAGE)
    assert r["low"] is False and "note" not in r and len(r["per_sample"]) == 3


def test_unpairable_steps_fall_back_to_the_total() -> None:
    r = F.identification_rate([_sample("a", 1000), _sample("b", 1000), _sample("c", 1000), _REPORT(5)])
    assert "per_sample" not in r and r["searched"] == 3000 and r["low"] is True


def test_dia_gets_no_rate(tmp_path: Path) -> None:
    mz = tmp_path / "a.mzML"
    mz.write_text('<spectrum><cvParam name="ms level" value="2"/></spectrum>' * 200)
    for dt, expect_dia in ((0, False), (3, False), (1, True), (2, True)):
        f = compute_facts(TOOL_SPECS["msfragger-closed"], output_files=(), input_paths=(str(mz),),
                          params={"data_type": dt})
        assert bool(f["input_spectra"].get("dia")) is expect_dia, dt
    # below 1, so only the DIA skip can keep it out (the rate itself would be 3 %, then flagged normal)
    assert F.identification_rate([_fx(input_spectra={"count": 500, "dia": True}), _REPORT(15)]) is None
    assert F.identification_rate([_fx(input_spectra={"count": 500}), _REPORT(15)])["rate"] == 0.03
    assert F.identification_rate([_fx(input_spectra={"count": 500, "dia": True}), _REPORT(1500)]) is None


def test_a_rate_above_one_is_not_reported() -> None:
    assert F.identification_rate([_fx(input_spectra={"count": 500}), _REPORT(1500)]) is None


def test_search_then_filter_chain_gets_a_rate_across_steps() -> None:
    r = F.identification_rate([_SEARCH, _REPORT(3)])
    assert (r["identified"], r["searched"]) == (3, 919) and r["low"] is True


def test_percolator_and_sage_style_psm_q_counts_are_numerators() -> None:
    perc = _fx(psm={"count": 91, "scope": "all_hits"},
               psm_fdr={"target_at_q": 0, "q_threshold": 0.01})
    r = F.identification_rate([_SEARCH, perc])
    assert r["identified"] == 0 and r["low"] is True
    sage = _fx(psm={"rows": 631, "target_at_q": 300, "q_threshold": 0.01},
               input_spectra={"count": 900})
    assert F.identification_rate([sage])["low"] is False


def test_philosopher_report_wins_over_percolator_so_nothing_is_counted_twice() -> None:
    perc = _fx(psm_fdr={"target_at_q": 500, "q_threshold": 0.01})
    r = F.identification_rate([_SEARCH, perc, _REPORT(400)])
    assert r["identified"] == 400


def test_per_sample_steps_are_summed_on_both_sides() -> None:
    r = F.identification_rate([_SEARCH, _SEARCH, _REPORT(10), _REPORT(20)])
    assert (r["identified"], r["searched"]) == (30, 1838)


@pytest.mark.parametrize("steps", [
    [_SEARCH],                                              # nothing identified-at-FDR to divide
    [_REPORT(5)],                                           # no denominator
    [_fx(input_spectra={"count": 0}), _REPORT(0)],          # empty input
    [_fx(psm={"count": 7, "scope": "all_hits"}), _SEARCH],  # an all-hits count is not an FDR count
])
def test_no_rate_without_both_an_fdr_count_and_a_spectrum_count(steps) -> None:
    assert F.identification_rate(steps) is None


def test_a_tiny_input_is_not_called_abnormal() -> None:
    r = F.identification_rate([_fx(input_spectra={"count": F.MIN_SEARCHED_SPECTRA - 1}), _REPORT(0)])
    assert r["low"] is False


def test_the_threshold_is_the_documented_constant() -> None:
    n = F.MIN_SEARCHED_SPECTRA * 10
    at = int(n * F.MIN_IDENTIFICATION_RATE)
    below = F.identification_rate([_fx(input_spectra={"count": n}), _REPORT(at - 1)])
    edge = F.identification_rate([_fx(input_spectra={"count": n}), _REPORT(at)])
    assert below["low"] is True and edge["low"] is False


def test_msalign_inputs_are_counted_as_spectra(tmp_path: Path) -> None:
    ms2 = tmp_path / "x_ms2.msalign"
    ms2.write_text(_BLOCK * 7)
    assert F._input_spectra((str(ms2),))["count"] == 7


def test_sage_manifest_declares_the_denominator() -> None:
    assert TOOL_SPECS["sage"].facts["input_spectra"] == {"kind": "input_spectra"}


# ── 读 facts.json、进工具返回与运行完成通知 ───────────────────────────────────

def _node(tmp_path: Path, name: str, tool: str, facts: dict | None, status="COMPLETED"):
    d = tmp_path / name
    (d / ".run").mkdir(parents=True)
    if facts is not None:
        (d / ".run" / "facts.json").write_text(json.dumps(facts))
    return SimpleNamespace(node_id=name, tool=tool, status=status, output_dir=str(d),
                           error_message=None, error_code=None, log_tail="", output_files=())


def _nodes(tmp_path: Path, n_ids: int):
    return [_node(tmp_path, "s", "msfragger-closed", _SEARCH),
            _node(tmp_path, "r", "philosopher-report", _REPORT(n_ids)),
            _node(tmp_path, "gone", "msconvert", None),
            _node(tmp_path, "bad", "ionquant", {"x": 1}, status="FAILED")]


@pytest.mark.asyncio
async def test_the_diagnosis_reads_the_step_facts_of_a_group(tmp_path: Path) -> None:
    from topdown_agent.agent.tools._shared import identification_diagnosis
    r = await identification_diagnosis(_nodes(tmp_path, 3))
    assert r["low"] is True and "核对蛋白库来源" in r["note"]
    # a normal run's rate stays in its facts.json: in the report it is a lone count (R1-AGENT3)
    assert await identification_diagnosis(_nodes(tmp_path / "ok", 300)) is None


@pytest.mark.asyncio
async def test_a_bad_facts_file_never_breaks_the_report(tmp_path: Path) -> None:
    from topdown_agent.agent.tools._shared import identification_diagnosis
    n = _node(tmp_path, "s", "msfragger-closed", None)
    (Path(n.output_dir) / ".run" / "facts.json").write_text("{not json")
    assert await identification_diagnosis([n, SimpleNamespace(output_dir=None, status="COMPLETED")]) is None


@pytest.mark.asyncio
async def test_the_restart_notice_carries_the_diagnosis(tmp_path: Path) -> None:
    from topdown_agent.agent import run_wake
    nodes = _nodes(tmp_path, 3)[:2]

    class _Store:
        async def list_nodes_by_job_group(self, _):
            return nodes
    env = await run_wake._envelope_from_store(lambda: _Store(), {"job_id": "g", "submitted": "S"})
    assert env["status"] == "COMPLETED"
    assert "核对蛋白库来源" in env["message"]
    assert env["data"]["identification_rate"]["low"] is True


@pytest.mark.asyncio
async def test_the_group_report_pairs_samples_by_the_dag_not_by_the_order(tmp_path: Path) -> None:
    from topdown_agent.agent.tools._shared import identification_diagnosis
    nodes = []
    for k in "AB":                                           # searches first, as submitted
        n = _node(tmp_path, f"s{k}", "msfragger-closed", _sample(f"samp{k}", 1000))
        n.parent_node_ids = []
        nodes.append(n)
    for k, ids in (("B", 3), ("A", 400)):                    # reports finish in the other order
        n = _node(tmp_path, f"r{k}", "philosopher-report", _REPORT(ids))
        n.parent_node_ids = [f"s{k}"]
        nodes.append(n)
    r = await identification_diagnosis(nodes)
    assert [x["sample"] for x in r["per_sample"] if x["low"]] == ["sampB"]
    assert "样品 sampB" in r["note"] and "sampA" not in r["note"]
