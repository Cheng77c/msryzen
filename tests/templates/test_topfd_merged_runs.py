"""WINFIX-G3A: TopFD cannot read several raw files merged into one mzML (G3-WINPC F7, DEC-117).

Two ways to see it before the run: the DAG merges (msconvert merge=true over >= 2 raw files) and
feeds TopFD, or the mzML the user supplies already lists raw source files of >= 2 different runs in its header."""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.runtime import plan_run
from topdown_agent.service import resource_check as rc
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.templates.loader import validate
from topdown_agent.templates.semantic_preflight import preflight_template

RAWS = ("/data/a.raw", "/data/b.raw")


def _tpl(merge, chain=("convert", "deconv"), tools=("msconvert", "topfd")):
    steps = [{"step_id": sid, "tool": tool} for sid, tool in zip(chain, tools)]
    if merge is not None:
        steps[0]["params"] = {"output_format": "mzML", "merge": merge}
    edges = [{"from": a, "to": b} for a, b in zip(chain, chain[1:])]
    return validate({"id": "t", "label": "t", "description": "t", "steps": steps, "edges": edges}, origin="user")


def _codes(report):
    return {i.code for i in report.errors}


@pytest.mark.parametrize("merge", [True, "true", "True", 1])
def test_merge_over_several_raws_into_topfd_is_refused(merge):
    report = preflight_template(_tpl(merge), raw_paths=RAWS)
    assert "TOPFD_MERGED_RUNS" in _codes(report)
    issue = next(i for i in report.errors if i.code == "TOPFD_MERGED_RUNS")
    assert "TopFD" in issue.message and "分别" in issue.message and issue.field == "steps.convert.params.merge"


@pytest.mark.parametrize("merge,raws", [
    (False, RAWS), (None, RAWS), ("false", RAWS),      # no merge
    (True, ("/data/a.raw",)),                             # one file: merging changes nothing
    (True, ()),                                           # file count unknown: not refused here
])
def test_other_shapes_are_not_refused(merge, raws):
    assert "TOPFD_MERGED_RUNS" not in _codes(preflight_template(_tpl(merge), raw_paths=raws))


def test_merge_that_does_not_feed_topfd_is_not_refused():
    tpl = _tpl(True, tools=("msconvert", "msfragger-closed"))
    assert "TOPFD_MERGED_RUNS" not in _codes(preflight_template(tpl, raw_paths=RAWS))


def _mzml(tmp_path: Path, sources, name="m.mzML", lead="") -> Path:
    """An mzML whose header lists `sources`: (name, location) pairs, or None for no list at all."""
    head = f"<?xml version='1.0'?>\n<indexedmzML>\n<mzML>\n{lead}<fileDescription>\n"
    if sources is not None:
        head += f'<sourceFileList count="{len(sources)}">\n'
        for i, (n, loc) in enumerate(sources):
            head += f'<sourceFile id="RAW{i}" name="{n}" location="{loc}"/>\n'
        head += "</sourceFileList>\n"
    p = tmp_path / name
    p.write_text(head + "</fileDescription>\n<run/>\n</mzML>\n</indexedmzML>\n")
    return p


D = "file:///data"
#: the reviewer's two real msconvert outputs (FABLE-G3AB B1): a second conversion of one run (count=2),
#: and a real --merge of two runs (count=4)
RECONVERTED = [("st_1.raw", D), ("st_1.mzML", D)]
MERGED = [("st_1.raw", D), ("st_1.mzML", D), ("st_2.raw", D), ("st_2.mzML", D)]
#: single runs whose vendor format spans several source files
WIFF = [("s1.wiff", D), ("s1.wiff.scan", D)]
WATERS = [("_FUNC001.DAT", D + "/w1.raw"), ("_FUNC002.DAT", D + "/w1.raw"), ("_HEADER.TXT", D + "/w1.raw")]
BRUKER = [("analysis.baf", D + "/b1.d"), ("analysis.sqlite", D + "/b1.d")]
BRUKER_BAF_U2 = [
    ("Analysis.baf", D + "/run_autoMSMS_2_2-B,7_01.d"),
    ("run_autoMSMS_2_2-B,7_01.u2", D),
]
BRUKER_BAF_U2_WIN = [
    ("Analysis.baf", r"file:///D:\raw\plate 1\run_2.D"),
    ("run_2.U2", r"file:///D:\raw\plate 1"),
]
BRUKER_TDF_PAIR = [("analysis.tdf", D), ("analysis.tdf_bin", D)]
BRUKER_TSF_DIR = [("analysis.tsf", D + "/t1.d"), ("analysis.tsf_bin", D + "/t1.d")]
BRUKER_YEP_DIR = [("Analysis.yep", D + "/y1.d")]
SHIMADZU_RECONV = [("s1.lcd", D), ("s1.mz5", D)]
URI_SPACES = [
    ("Analysis.baf", D + "/my%20run%2C1.d"),
    ("my run,1.u2", D),
]

BRUKER_U2_FIXTURE = Path(__file__).resolve().parents[1] / "data" / "bruker_baf_u2_single_run.mzml.xml"


@pytest.mark.parametrize("sources,n", [
    (MERGED, 2),
    ([("a.raw", D), ("b.raw", D)], 2),
    ([("a.wiff", D), ("a.wiff.scan", D), ("b.wiff", D), ("b.wiff.scan", D)], 2),
    ([("_FUNC001.DAT", D + "/w1.raw"), ("_FUNC001.DAT", D + "/w2.raw")], 2),
    ([("analysis.baf", D + "/b1.d"), ("analysis.baf", D + "/b2.d")], 2),
    ([("Analysis.baf", D + "/b1.d"), ("b1.u2", D), ("Analysis.baf", D + "/b2.d"), ("b2.u2", D)], 2),
    ([("Analysis.baf", D + "/b1.d"), ("b2.u2", D)], 2),
    ([("r1.u2", D), ("r2.u2", D)], 2),
    ([("r1.raw", D), ("r2.u2", D)], 2),
])
def test_merged_mzml_header_is_refused(tmp_path, sources, n):
    found = rc.check_mzml_not_merged(_mzml(tmp_path, sources))
    assert [f.code for f in found] == ["MZML_MERGED_RUNS"] and found[0].blocking
    assert "m.mzML" in found[0].message and f"{n} 个" in found[0].message


@pytest.mark.parametrize("sources", [
    RECONVERTED,
    WIFF,
    WATERS,
    BRUKER,
    BRUKER_BAF_U2,
    BRUKER_BAF_U2_WIN,
    BRUKER_TDF_PAIR,
    BRUKER_TSF_DIR,
    BRUKER_YEP_DIR,
    SHIMADZU_RECONV,
    URI_SPACES,
    [("a.raw", D)],
    [],
    None,
], ids=[
    "reconverted",
    "wiff",
    "waters",
    "bruker",
    "bruker-baf-u2",
    "bruker-baf-u2-win",
    "bruker-tdf-pair",
    "bruker-tsf-dir",
    "bruker-yep-dir",
    "shimadzu-lcd-mz5",
    "uri-spaces",
    "one-raw",
    "empty",
    "no-list",
])
def test_single_run_passes(tmp_path, sources):
    assert rc.check_mzml_not_merged(_mzml(tmp_path, sources)) == []


def test_real_bruker_baf_u2_fixture_passes_preflight_and_resource_check(tmp_path):
    mzml = tmp_path / "bruker_baf_u2_single_run.mzML"
    mzml.write_text(BRUKER_U2_FIXTURE.read_text(encoding="utf-8"), encoding="utf-8")
    assert rc.check_mzml_not_merged(mzml) == []
    jobs = plan_run._resource_jobs([{"step_id": "d", "tool": "topfd"}], {}, TOOL_SPECS, None, None, (str(mzml),))
    assert jobs == [{"kind": "mzml", "field": "raw_paths", "path": str(mzml)}]
    assert plan_run._run_resource_checks(jobs) == []


def test_unreadable_and_binary_files_pass(tmp_path):
    assert rc.check_mzml_not_merged(tmp_path / "missing.mzML") == []
    gz = tmp_path / "x.mzML"
    gz.write_bytes(b"\x1f\x8b\x08\x00" + bytes(range(256)) * 8)
    assert rc.check_mzml_not_merged(gz) == []


def test_header_read_is_bounded(tmp_path):
    late = _mzml(tmp_path, MERGED, lead="<!--" + "x" * rc.MZML_HEAD_BYTES + "-->")
    assert rc.check_mzml_not_merged(late) == []      # past the head: listed as unrecognised in the report


def test_plan_run_reads_mzml_headers_only_when_a_topfd_step_exists(tmp_path):
    merged = str(_mzml(tmp_path, MERGED))
    plain = str(tmp_path / "a.raw")
    with_topfd = plan_run._resource_jobs([{"step_id": "d", "tool": "topfd"}], {}, TOOL_SPECS, None, None,
                                         (merged, plain))
    assert [j["kind"] for j in with_topfd] == ["mzml"] and with_topfd[0]["path"] == merged
    assert plan_run._resource_jobs([{"step_id": "s", "tool": "toppic"}], {}, TOOL_SPECS, None, None, (merged,)) == []
    out = plan_run._run_resource_checks(with_topfd)
    assert [(j["field"], f.code, f.blocking) for j, f in out] == [("raw_paths", "MZML_MERGED_RUNS", True)]


# ── review P1-7: no tool's param name or tool-name prefix is written into a generic rule ─────

def test_a_converter_merging_through_its_own_blocking_param_is_refused_too():
    """TopFD asks the upstream converter's fanout.blocked_by_params, not a param named merge."""
    from dataclasses import replace

    from topdown_agent.service.models import ParamDef

    pack = replace(TOOL_SPECS["msconvert"], name="my-converter", origin="user",
                   param_defs={**TOOL_SPECS["msconvert"].param_defs,
                               "combine_runs": ParamDef(name="combine_runs", type="bool", default=False)},
                   fanout_blocked_by_params=("combine_runs",))
    specs = {**TOOL_SPECS, pack.name: pack}
    tpl = validate({"id": "t", "label": "t", "description": "t",
                    "steps": [{"step_id": "convert", "tool": pack.name, "params": {"combine_runs": True}},
                              {"step_id": "deconv", "tool": "topfd"}],
                    "edges": [{"from": "convert", "to": "deconv"}]}, origin="user", specs=specs)
    assert "TOPFD_MERGED_RUNS" in _codes(preflight_template(tpl, raw_paths=RAWS, specs=specs))


def test_an_unregistered_name_is_not_taken_for_top_down_by_its_prefix():
    from topdown_agent.service.viewer_client import infer_adaptation_data_type

    assert infer_adaptation_data_type("toppic") == "TOP_DOWN"
    assert infer_adaptation_data_type("toppic-x") == "BOTTOM_UP"
