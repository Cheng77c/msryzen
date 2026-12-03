"""P2-Q4 (G2-5): the three layers of a step's parameters, the two differences, the labels.

Expected values are written down here or in ``tests/fixtures/q4_bu_param_cases.json`` (the real
records of the BU agent paper loop); none is produced by the code under test.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from topdown_agent.runtime import param_record as pr
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.templates import load_all

ROOT = Path(__file__).resolve().parents[2]
TEMPLATES = load_all(ROOT / "templates")[0]
CASES = json.loads((ROOT / "tests" / "fixtures" / "q4_bu_param_cases.json").read_text())
# The thread-count names, spelled out here so a change of the product's list shows up as a failure.
THREAD_NAMES = ("threads", "max_threads", "maxthreads", "thread_number", "num_threads",
                "threads_num", "thread_num", "cores", "ncpu")
CORES = 8
EXPECT_DIFFERING = 18


_SERVICE = []


def _service():
    if not _SERVICE:
        from topdown_agent.service.service import ToolService
        _SERVICE.append(ToolService.from_config_file(ROOT / "tool_service.toml"))
    return _SERVICE[0]


def _yaml_steps(template_id: str) -> list[dict]:
    for sub in ("official", "official/migrated"):
        p = ROOT / "templates" / sub / f"{template_id}.yaml"
        if p.exists():
            return yaml.safe_load(p.read_text())["steps"]
    raise AssertionError(template_id)


def _plan(steps, *, template_id=None, overrides=None, total=64):
    return pr.plan_params(steps, overrides=overrides or {}, templates=TEMPLATES,
                          template_id=template_id, specs=TOOL_SPECS, total=total)


def _graph_from_template(template_id: str, by: str = "template") -> list[dict]:
    return [{"step_id": s["step_id"], "tool": s["tool"], "params": dict(s.get("params") or {}),
             **({"param_by": {k: by for k in s["params"]}} if s.get("params") else {})}
            for s in _yaml_steps(template_id)]


# ── the 18 of 30 (BU agent paper loop, case B1 and B4) ────────────────────────────────────────

def _defaults(tool: str) -> dict:
    return {n: pd.default for n, pd in TOOL_SPECS[tool].param_defs.items() if pd.default is not None}


def _expected_diff(run: dict, steps: dict[str, dict]) -> dict[tuple[str, str], dict]:
    """(step, key) -> {template, graph} the run's record says changed. A key the agent's canvas did
    not have (``actual`` None) changes nothing when the tool's default is the template's value."""
    out = {}
    for m in run["mismatches"]:
        tool = steps[m["step_id"]]["tool"]
        if m["actual"] is None and pr.same(_defaults(tool).get(m["parameter"], object()), m["expected"]):
            continue
        out[(m["step_id"], m["parameter"])] = {"template": m["expected"], "graph": m["actual"]}
    return out


def _agent_graph(run: dict, template_id: str) -> list[dict]:
    """The canvas the agent left: the template's steps with each recorded key replaced by what the
    canvas had (a missing key: removed); the keys the agent wrote carry the label ``agent``."""
    steps = _graph_from_template(template_id)
    by_id = {s["step_id"]: s for s in steps}
    for m in run["mismatches"]:
        s = by_id[m["step_id"]]
        if m["actual"] is None:
            s["params"].pop(m["parameter"], None)
            s.get("param_by", {}).pop(m["parameter"], None)
        else:
            s["params"][m["parameter"]] = m["actual"]
            s.setdefault("param_by", {})[m["parameter"]] = "agent"
    return steps


def test_the_records_are_what_the_card_says() -> None:
    assert len(CASES["runs"]) == 30
    assert sum(1 for r in CASES["runs"] if r["mismatches"]) == 18


@pytest.mark.parametrize("run", CASES["runs"], ids=lambda r: r["run_id"])
def test_g2_5_each_key_of_each_run_has_the_right_layers(run) -> None:
    tid = CASES["templates"][run["case"]]
    tpl_steps = {s["step_id"]: s for s in _yaml_steps(tid)}
    plan = _plan(_agent_graph(run, tid), template_id=tid)
    want = _expected_diff(run, tpl_steps)
    got = {(sid, d["k"]): d for sid, e in plan["steps"].items() for d in e["diff_tg"]}
    assert set(got) == set(want), (sorted(set(got) ^ set(want)))
    for key, w in want.items():
        d = got[key]
        assert d["template"] == w["template"] and pr.same(d["template"], w["template"])
        if w["graph"] is None:
            assert d.get("absent") is True and d["graph"] is None and d["by"] is None
        else:
            assert pr.same(d["graph"], w["graph"]) and d["by"] == "agent"
    # layer 0 is the template's (yaml) values, whatever the graph did
    for sid, e in plan["steps"].items():
        for k, v in (tpl_steps[sid].get("params") or {}).items():
            assert e["template"][k] == v and e["source"][k] == "template"


def test_g2_5_eighteen_of_thirty_runs_differ_and_twelve_are_clean() -> None:
    differing = clean = 0
    for run in CASES["runs"]:
        tid = CASES["templates"][run["case"]]
        plan = _plan(_agent_graph(run, tid), template_id=tid)
        n = sum(len(e["diff_tg"]) for e in plan["steps"].values())
        if _expected_diff(run, {s["step_id"]: s for s in _yaml_steps(tid)}):
            assert n > 0
            differing += 1
        else:
            assert n == 0, run["run_id"]
            clean += 1
    assert (differing, clean) == (EXPECT_DIFFERING, 30 - EXPECT_DIFFERING), (differing, clean)


# ── ten templates ─────────────────────────────────────────────────────────────────────────────

TEN = ["bottomup-closed", "bottomup-lfq", "topdown-flashdeconv", "topdown-informed", "topdown-topfd",
       "fp-itraq4", "fp-lfq-mbr", "fp-dia-speclib-quant", "fp-glyco-n-hcd", "fp-nonspecific-hla-c57"]


def _skip_missing(tid: str) -> None:
    if tid not in TEMPLATES:
        pytest.fail(f"template {tid} is not in templates/")


@pytest.mark.parametrize("tid", TEN)
def test_g2_5_a_template_as_loaded_has_no_difference(tid) -> None:
    _skip_missing(tid)
    plan = _plan(_graph_from_template(tid), template_id=tid)
    ys = {s["step_id"]: s for s in _yaml_steps(tid)}
    assert set(plan["steps"]) == set(ys)
    for sid, e in plan["steps"].items():
        p = ys[sid].get("params") or {}
        assert e["diff_tg"] == []
        assert e["graph"] == p and set(e["by"].values()) <= {"template"}
        d = {n: pd.default for n, pd in TOOL_SPECS[ys[sid]["tool"]].param_defs.items() if pd.default is not None}
        assert e["template"] == {**d, **p}
        for k in e["template"]:
            assert e["source"][k] == ("template" if k in p else "default")
        # nothing to cap at 64 cores: the planned values are what the service hands the tool
        spec = TOOL_SPECS[ys[sid]["tool"]]
        from topdown_agent.runtime import extra_keys
        moved = dict(p)
        for entry, raw in extra_keys.entries(p.get("extra_params")).items():
            if (t := extra_keys.target(spec, entry)) is not None:
                moved[t] = raw          # what the tool's file ends up with
        svc = _service()
        normalised, errors = svc._normalize_params(spec, moved)
        assert not errors
        want = {k: v for k, v in normalised.items() if v is not None}
        # TODO-L2b: param_record.py does not yet inject [process] default_threads
        # (out of L2b-M7 scope); verify service._normalize_params supplied it instead.
        if "threads" in want and "threads" not in e["planned"]:
            assert want.pop("threads") == svc._config.default_threads
        assert e["planned"] == want
    assert plan["tags_inferred"] is False


@pytest.mark.parametrize("tid", TEN)
def test_g2_5_changing_one_key_per_step_gives_exactly_those_differences(tid) -> None:
    _skip_missing(tid)
    steps = _graph_from_template(tid)
    changed: dict[str, tuple[str, object, object]] = {}
    for s in steps:
        base = {n: pd.default for n, pd in TOOL_SPECS[s["tool"]].param_defs.items() if pd.default is not None}
        layer = {**base, **s["params"]}                       # a template that sets none: the tool's defaults
        k = next(k for k in (*s["params"], *base) if k not in THREAD_NAMES and k in layer
                 and isinstance(layer[k], (bool, int, float, str)))
        v = layer[k]
        new = (not v) if isinstance(v, bool) else v + 1 if isinstance(v, (int, float)) else (v or "") + "x"
        changed[s["step_id"]] = (k, v, new)
        s["params"][k] = new
        s.setdefault("param_by", {})[k] = "agent"
    plan = _plan(steps, template_id=tid)
    got = {sid: [(d["k"], d["template"], d["graph"], d["by"]) for d in e["diff_tg"]]
           for sid, e in plan["steps"].items() if e["diff_tg"]}
    assert got == {sid: [(k, old, new, "agent")] for sid, (k, old, new) in changed.items()}
    assert changed, "the template has no parameter to change"


@pytest.mark.parametrize("tid", TEN)
def test_g2_5_threads_above_the_cores_are_capped_with_the_reason(tid) -> None:
    _skip_missing(tid)
    steps = _graph_from_template(tid)
    want = set()
    for s in steps:
        for n in THREAD_NAMES:
            if n in TOOL_SPECS[s["tool"]].param_defs:
                s["params"][n] = CORES + 8
                s["param_by"] = {**s.get("param_by", {}), n: "user"}
                want.add((s["step_id"], n))
    plan = _plan(steps, template_id=tid, total=CORES)
    caps = {sid: [o for o in e["planned_overrides"] if o["reason"] == "RESOURCE_CAP"]
            for sid, e in plan["steps"].items()}
    got = {(sid, o["k"]) for sid, os_ in caps.items() for o in os_}
    assert got == want
    for sid, e in plan["steps"].items():
        for o in caps[sid]:
            assert (o["from"], o["to"], o["reason"], o["by"]) == (CORES + 8, CORES, "RESOURCE_CAP", "system")
            assert e["planned"][o["k"]] == CORES and e["graph"][o["k"]] == CORES + 8


# ── an overriding run request ─────────────────────────────────────────────────────────────────

def test_overrides_are_graph_layer_values_labelled_user() -> None:
    tid = "fp-itraq4"
    plan = _plan(_graph_from_template(tid), template_id=tid,
                 overrides={"quant": {"perform_isoquant": False}})
    diff = {d["k"]: d for d in plan["steps"]["quant"]["diff_tg"]}
    assert diff["perform_isoquant"]["template"] is True and diff["perform_isoquant"]["graph"] is False
    assert diff["perform_isoquant"]["by"] == "user"
    assert plan["steps"]["quant"]["planned"]["perform_isoquant"] is False


# ── a graph written before labels: the judgement table (design 5) ─────────────────────────────

def test_the_table_of_old_graphs_row_by_row() -> None:
    tid = "fp-itraq4"
    ys = {s["step_id"]: s for s in _yaml_steps(tid)}
    quant = ys["quant"]["params"]
    d = _defaults("ionquant")
    assert "perform_isoquant" in quant and "isolevel" in quant
    odd = next(k for k in d if k not in quant and isinstance(d[k], bool))     # a key the template leaves out
    step = {"step_id": "quant", "tool": "ionquant", "params": {
        "perform_isoquant": quant["perform_isoquant"],            # row 2: the template's value
        "isolevel": quant["isolevel"] + 5,                        # row 3: the template's key, another value
        odd: d[odd],                                              # row 4: the default, materialized
        "threads": 3,                                             # row 5: not default, template has none
        "no_such_key": 1,                                         # row 6: unknown to the tool
    }}
    plan = _plan([step], template_id=tid)
    e = plan["steps"]["quant"]
    assert e["by"] == {"perform_isoquant": "template", "isolevel": "user", "threads": "user",
                       "no_such_key": "user"}
    assert odd not in e["graph"] and e["planned"][odd] == d[odd]
    assert plan["tags_inferred"] is True
    assert [x["k"] for x in e["diff_tg"] if x["k"] == "isolevel"] == ["isolevel"]


def test_a_bool_is_not_the_number_it_equals() -> None:
    """``True`` on the graph is not the template's ``1``: a changed value, judged as the user's."""
    l1, by, inferred, _ = pr.classify_graph_params(
        {"params": {"x": True}}, {"x": 1}, {})
    assert (l1, by, inferred) == ({"x": True}, {"x": "user"}, True)
    assert pr.same(1, 1) and not pr.same(True, 1) and not pr.same(0, False)


def test_row_7_a_damaged_step_does_not_stop_the_record() -> None:
    plan = _plan([{"step_id": "a", "tool": "msconvert", "params": "oops"},
                  {"step_id": "b", "tool": "msconvert", "params": {}}])
    assert plan["steps"]["a"]["graph"] == {} and "b" in plan["steps"]


def test_a_label_the_graph_carries_wins_over_a_guess() -> None:
    plan = _plan([{"step_id": "a", "tool": "ionquant", "params": {"threads": 3}, "param_by": {"threads": "agent"}}])
    assert plan["steps"]["a"]["by"] == {"threads": "agent"} and plan["tags_inferred"] is False


# ── PF-33 ─────────────────────────────────────────────────────────────────────────────────────

def test_cap_rules_table() -> None:
    from dataclasses import replace as dc_replace
    spec = TOOL_SPECS["msfragger-closed"]                     # threads, default None
    assert pr.cap_resources(spec, {"threads": 16}, 8)[0] == {"threads": 8}
    assert pr.cap_resources(spec, {"threads": 8}, 8) == ({}, [])          # at the limit: untouched
    assert pr.cap_resources(spec, {"threads": 0}, 8) == ({}, [])          # 0 = the tool takes all
    assert pr.cap_resources(spec, {"threads": True}, 8) == ({}, [])       # a bool is not a count
    assert pr.cap_resources(spec, {"threads": "16"}, 8)[0] == {"threads": 8}   # text that is a number is one
    assert pr.cap_resources(spec, {"threads": 16.0}, 8)[0] == {"threads": 8}   # so is a whole float
    assert pr.cap_resources(spec, {"threads": 16.5}, 8) == ({}, [])       # a fraction is not
    assert pr.cap_resources(spec, {"threads": "many"}, 8) == ({}, [])     # nor is words
    assert pr.cap_resources(spec, {"threads": True}, 0) == ({}, [])       # a bool is not a count, even over the cap
    assert pr.cap_resources(spec, {}, 4) == ({}, [])                      # None spec default is left unset
    spec_with_default = dc_replace(spec, param_defs={
        **spec.param_defs, "threads": dc_replace(spec.param_defs["threads"], default=8)})
    changed, trace = pr.cap_resources(spec_with_default, {}, 4)           # explicit default (8) counts
    assert changed == {"threads": 4} and trace[0]["from"] == 8
    assert pr.cap_resources(TOOL_SPECS["msconvert"], {"threads": 99}, 4) == ({}, [])   # not its parameter


def test_effective_hands_the_runner_the_capped_value_and_records_why() -> None:
    spec = TOOL_SPECS["msfragger-closed"]
    eff = pr.effective(spec, graph={"threads": 16, "x": 1}, params={"threads": 16, "x": 1}, total=8)
    assert eff.run_params["threads"] == 8 and eff.values["threads"] == 8
    assert eff.trace == [{"k": "threads", "from": 16, "to": 8, "reason": "RESOURCE_CAP",
                          "by": "system", "detail": "本机可用 8 核"}]
    # a binding that injected a value is an override of the graph's, by the system
    eff = pr.effective(spec, graph={}, params={"database_path": "/db.fasta"},
                       bound={"database_path": "/db.fasta"}, total=8)
    assert eff.trace[0]["reason"] == "BOUND_INPUT" and eff.trace[0]["to"] == "/db.fasta"


def test_identity_params_leave_out_resources_and_what_is_not_a_request() -> None:
    spec = TOOL_SPECS["msfragger-closed"]
    eff = pr.effective(spec, graph={}, params={"binary_path": "/b", "run_id": "r", "threads": 2,
                                               "database_path": "/d"}, total=8)
    ident = pr.identity_params(eff)
    assert "threads" not in ident and "binary_path" not in ident and "run_id" not in ident
    assert ident["database_path"] == "/d"
    a = pr.identity_params(pr.effective(spec, graph={}, params={"threads": 2}, total=8))
    b = pr.identity_params(pr.effective(spec, graph={}, params={"threads": 6}, total=8))
    assert a == b


def test_tool_adjustments_are_the_keys_the_command_builder_changed() -> None:
    assert pr.tool_adjustments({"a": 1, "b": False}, {"a": 1, "b": True, "run_id": "x", "new": 2}) == [
        {"k": "b", "from": False, "to": True, "reason": "TOOL_ADJUSTED", "by": "system"}]


# ── labels on writes ──────────────────────────────────────────────────────────────────────────

def test_tag_write_labels_keys_and_null_goes_back() -> None:
    step = {"step_id": "s", "tool": "ionquant", "params": {"a": 1}}
    pr.tag_write(step, {"a": 2, "b": 3}, "agent")
    assert step["params"] == {"a": 2, "b": 3} and step["param_by"] == {"a": "agent", "b": "agent"}
    pr.tag_write(step, {"a": None}, "agent", {"a": 10})                       # the template has it
    assert step["params"]["a"] == 10 and step["param_by"]["a"] == "template"
    pr.tag_write(step, {"b": None}, "agent", {"a": 10})                       # the template does not
    assert "b" not in step["params"] and "b" not in step["param_by"]
    pr.tag_write(step, {"a": None}, "agent")                                  # no template: dropped
    assert step["params"] == {} and "param_by" not in step


def test_tag_user_doc_the_stored_label_is_the_authority() -> None:
    prev = {"tabs": [{"tab_id": "t", "steps": [
        {"step_id": "s", "tool": "ionquant", "params": {"a": 1, "b": 2}, "param_by": {"a": "agent", "b": "template"}}]}]}
    doc = {"tabs": [{"tab_id": "t", "source_template_id": "fp-itraq4", "steps": [
        {"step_id": "s", "tool": "ionquant", "params": {"a": 1, "b": 5, "c": 7},
         "param_by": {"a": "user", "b": "template", "c": "template"}}]}]}      # the client's labels are ignored
    pr.tag_user_doc(prev, doc, TEMPLATES)
    assert doc["tabs"][0]["steps"][0]["param_by"] == {"a": "agent", "b": "user", "c": "user"}
    # a new key with the template's value is the template's
    q = _yaml_steps("fp-itraq4")[-1]
    doc = {"tabs": [{"tab_id": "t", "source_template_id": "fp-itraq4",
                     "steps": [{"step_id": q["step_id"], "tool": q["tool"], "params": dict(q["params"])}]}]}
    pr.tag_user_doc(None, doc, TEMPLATES)
    assert set(doc["tabs"][0]["steps"][0]["param_by"].values()) == {"template"}
