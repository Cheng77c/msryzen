"""P2-Q4 fix round 1: what the record says is what the tool is handed; labels by last writer; the
agent sees the effective values; nothing writes a step's parameters but ``tag_write``."""
from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from topdown_agent.runtime import param_record as pr
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service.tooldefs import hooks_module
from topdown_agent.templates import load_all

ROOT = Path(__file__).resolve().parents[2]
TEMPLATES = load_all(ROOT / "templates")[0]


# ── 2. the effective value is the one the tool is handed ───────────────────────────────────────

def _fragger_file(params: dict) -> dict[str, str]:
    """What MSFragger's parameter file says, as the product renders it."""
    pass
    text = hooks_module("msfragger-closed")._render_msfragger_closed_params(params, "/db.fasta",
                                                                            int(params.get("threads", 8)))
    return {k.strip(): v.strip() for k, v in (l.split("=", 1) for l in text.splitlines() if "=" in l)}


def test_extra_params_cannot_raise_a_thread_count_above_the_cap_behind_the_records_back() -> None:
    spec = TOOL_SPECS["msfragger-closed"]
    graph = {"threads": 4, "extra_params": "num_threads = 99"}
    eff = pr.effective(spec, graph=graph, params=dict(graph), total=8)
    assert eff.values["threads"] == 8
    assert _fragger_file(eff.run_params)["num_threads"] == "8"             # the file agrees
    caps = [o for o in eff.trace if o["reason"] == "RESOURCE_CAP"]
    assert [(o["k"], o["from"], o["to"]) for o in caps] == [("threads", 99, 8)]


def test_extra_params_that_rewrite_a_declared_parameter_are_the_effective_value_with_their_reason() -> None:
    spec = TOOL_SPECS["msfragger-closed"]
    graph = {"calibrate_mass": 2, "extra_params": "calibrate_mass = 0"}
    eff = pr.effective(spec, graph=graph, params=dict(graph), total=8)
    assert eff.values["calibrate_mass"] == 0
    assert _fragger_file(eff.run_params)["calibrate_mass"] == "0"
    o = next(o for o in eff.trace if o["k"] == "calibrate_mass")
    assert (o["from"], o["to"], o["reason"], o["by"]) == (2, 0, "EXTRA_PARAMS", "user")


def test_the_dia_rewrite_of_isotope_error_reaches_params_used_so_the_record_can_say_it() -> None:
    """The renderer forces isotope_error to 0 for DIA; the dict it was given must show it, as
    TopPIC's does, or the record keeps the value the tool never saw."""
    params = {"data_type": 1, "isotope_error": "0/1/2"}
    _fragger_file(params)
    assert params["isotope_error"] == "0"


def test_the_effective_values_are_normalised_the_way_the_service_does_it() -> None:
    spec = TOOL_SPECS["msfragger-closed"]
    eff = pr.effective(spec, graph={"threads": "4"}, params={"threads": "4"}, total=8)
    assert eff.values["threads"] == 4 and isinstance(eff.values["threads"], int)


# ── 3. thread values are numbers before they are capped ────────────────────────────────────────

@pytest.mark.parametrize("raw", ["16", 16.0, " 16 ", "16.0"])
def test_a_thread_count_given_as_text_or_float_is_capped_and_recorded(raw) -> None:
    spec = TOOL_SPECS["msfragger-closed"]
    changed, trace = pr.cap_resources(spec, {"threads": raw}, 8)
    assert changed == {"threads": 8}
    assert [(o["from"], o["to"], o["reason"]) for o in trace] == [(16, 8, "RESOURCE_CAP")]


@pytest.mark.parametrize("raw", [True, "many", 16.5, "0", 0, -1, None])
def test_a_value_that_is_not_a_count_over_the_cap_is_left_alone(raw) -> None:
    changed, trace = pr.cap_resources(TOOL_SPECS["msfragger-closed"], {"threads": raw}, 8)
    assert (changed, trace) == ({}, [])


# ── 2/8. the record against what the tool really gets, key by key ──────────────────────────────

TEN = ["bottomup-closed", "bottomup-lfq", "topdown-flashdeconv", "topdown-informed", "topdown-topfd",
       "fp-itraq4", "fp-lfq-mbr", "fp-dia-speclib-quant", "fp-glyco-n-hcd", "fp-nonspecific-hla-c57"]


def _extras_moved(spec, p: dict) -> dict:
    """``p`` with every ``extra_params`` entry that stands for a declared parameter written as that
    parameter: the value the tool's file ends up with, which the service's own normalisation
    cannot see inside a text block."""
    from topdown_agent.runtime import extra_keys
    out = dict(p)
    for entry, raw in extra_keys.entries(p.get("extra_params")).items():
        if (t := extra_keys.target(spec, entry)) is not None:
            out[t] = raw
    return out


@pytest.fixture(scope="module")
def service():
    from topdown_agent.service.service import ToolService
    return ToolService.from_config_file(ROOT / "tool_service.toml")


@pytest.mark.parametrize("tid", TEN)
@pytest.mark.parametrize("total,over", [(64, 0), (8, 8)])
def test_effective_values_equal_what_the_service_hands_the_tool_for_every_key(service, tid, total, over) -> None:
    """The real ``ToolService._normalize_params`` is the reference: its output (with the thread
    cap applied the way the runner applies it) is what ``params_used`` will be made of."""
    tpl = TEMPLATES[tid]
    checked = 0
    for s in tpl.steps:
        spec = TOOL_SPECS[s.tool]
        raw = dict(s.params or {})
        for n in pr.RESOURCE_PARAMS:                              # a graph that asks for too much
            if over and n in spec.param_defs:
                raw[n] = total + over
        eff = pr.effective(spec, graph=raw, params=dict(raw), total=total)
        normalised, errors = service._normalize_params(spec, _extras_moved(spec, dict(eff.run_params)))
        assert not [e for e in errors if e.code != "UNKNOWN_PARAM"], (s.step_id, errors)
        for k, v in normalised.items():
            if v is None:
                continue
            # TODO-L2b: param_record.py does not yet inject [process] default_threads
            # (out of L2b-M7 scope); verify service._normalize_params supplied it instead.
            if k == "threads" and k not in eff.values:
                assert v == service._config.default_threads, (tid, s.step_id, v)
                continue
            assert k in eff.values and pr.same(eff.values[k], v), (tid, s.step_id, k, eff.values.get(k), v)
            checked += 1
        for n in pr.RESOURCE_PARAMS:
            if n in eff.values and isinstance(eff.values[n], int) and eff.values[n] > 0:
                assert eff.values[n] <= total, (tid, s.step_id, n)
    assert checked


def test_the_topfd_command_line_carries_the_capped_thread_count() -> None:
    spec = TOOL_SPECS["topfd"]
    eff = pr.effective(spec, graph={"threads": 99}, params={"threads": 99}, total=8)
    from topdown_agent.service import hookkit
    run = {**eff.run_params, "binary_path": "topfd", "run_id": "x"}
    with hookkit.preview():
        argv = spec.build_command(run, (Path("/in/a.mzML"),), Path("/__out__"))
    assert argv[argv.index("-u") + 1] == "8" == str(eff.values["threads"])


# ── 5. last writer ─────────────────────────────────────────────────────────────────────────────

def test_a_browser_write_of_the_templates_value_over_another_is_the_users() -> None:
    prev = {"tabs": [{"tab_id": "t", "steps": [
        {"step_id": "quant", "tool": "ionquant", "params": {"perform_isoquant": False},
         "param_by": {"perform_isoquant": "agent"}}]}]}
    doc = {"tabs": [{"tab_id": "t", "source_template_id": "fp-itraq4", "steps": [
        {"step_id": "quant", "tool": "ionquant", "params": {"perform_isoquant": True}}]}]}   # the template's
    pr.tag_user_doc(prev, doc, TEMPLATES)
    assert doc["tabs"][0]["steps"][0]["param_by"] == {"perform_isoquant": "user"}


def test_a_key_added_in_the_browser_to_an_existing_step_is_the_users_even_with_the_templates_value() -> None:
    tpl = TEMPLATES["fp-itraq4"]
    st = next(s for s in tpl.steps if s.params)
    k, v = next(iter(st.params.items()))
    prev = {"tabs": [{"tab_id": "t", "steps": [{"step_id": st.step_id, "tool": st.tool, "params": {}}]}]}
    doc = {"tabs": [{"tab_id": "t", "source_template_id": "fp-itraq4", "steps": [
        {"step_id": st.step_id, "tool": st.tool, "params": {k: v}}]}]}
    pr.tag_user_doc(prev, doc, TEMPLATES)
    assert doc["tabs"][0]["steps"][0]["param_by"] == {k: "user"}


def test_deleting_a_key_in_the_browser_goes_back_to_the_templates_value_like_null_does() -> None:
    tpl = TEMPLATES["fp-itraq4"]
    st = next(s for s in tpl.steps if s.params)
    k, v = next(iter(st.params.items()))
    prev = {"tabs": [{"tab_id": "t", "steps": [{"step_id": st.step_id, "tool": st.tool,
                                                "params": {k: "changed"}, "param_by": {k: "user"}}]}]}
    doc = {"tabs": [{"tab_id": "t", "source_template_id": "fp-itraq4", "steps": [
        {"step_id": st.step_id, "tool": st.tool, "params": {}}]}]}                       # the key deleted
    pr.tag_user_doc(prev, doc, TEMPLATES)
    step = doc["tabs"][0]["steps"][0]
    assert step["params"] == {k: v} and step["param_by"] == {k: "template"}
    # and the agent's null gives the same
    twin = {"step_id": st.step_id, "tool": st.tool, "params": {k: "changed"}, "param_by": {k: "agent"}}
    pr.tag_write(twin, {k: None}, "agent", dict(st.params))
    assert (twin["params"], twin["param_by"]) == (step["params"], step["param_by"])


def test_deleting_a_key_listed_in_edited_keys_is_the_templates_like_null_does() -> None:
    # "Restore default" in the browser deletes the key and lists it as edited; the key the
    # template gave back is not something the client had, so the edited pass must not claim it.
    tpl = TEMPLATES["fp-itraq4"]
    st = next(s for s in tpl.steps if s.params)
    k, v = next(iter(st.params.items()))
    prev = {"tabs": [{"tab_id": "t", "steps": [{"step_id": st.step_id, "tool": st.tool,
                                                "params": {k: "changed"}, "param_by": {k: "user"}}]}]}
    doc = {"tabs": [{"tab_id": "t", "source_template_id": "fp-itraq4", "steps": [
        {"step_id": st.step_id, "tool": st.tool, "params": {}}]}]}
    pr.tag_user_doc(prev, doc, TEMPLATES, {"t": {st.step_id: [k]}})
    step = doc["tabs"][0]["steps"][0]
    assert step["params"] == {k: v} and step["param_by"] == {k: "template"}


def test_deleting_a_key_with_no_template_value_leaves_it_to_the_tools_default() -> None:
    prev = {"tabs": [{"tab_id": "t", "steps": [{"step_id": "s", "tool": "topfd", "params": {"max_charge": 9},
                                                "param_by": {"max_charge": "user"}}]}]}
    doc = {"tabs": [{"tab_id": "t", "steps": [{"step_id": "s", "tool": "topfd", "params": {}}]}]}
    pr.tag_user_doc(prev, doc, TEMPLATES)
    assert doc["tabs"][0]["steps"][0]["params"] == {} and "param_by" not in doc["tabs"][0]["steps"][0]


def test_a_template_loaded_through_the_browser_is_still_the_templates() -> None:
    tpl = TEMPLATES["fp-itraq4"]
    steps = [{"step_id": s.step_id, "tool": s.tool, "params": dict(s.params)} for s in tpl.steps]
    doc = {"tabs": [{"tab_id": "t", "source_template_id": "fp-itraq4", "steps": steps}]}
    pr.tag_user_doc({"tabs": []}, doc, TEMPLATES)
    assert all(set(s["param_by"].values()) == {"template"} for s in doc["tabs"][0]["steps"] if s["params"])


# the scan: nothing writes a step's parameters except tag_write ---------------------------------

def _writes_to_params(src: str, filename: str = "<x>") -> list[tuple[int, str]]:
    """Statements that write a graph step's ``params``: assignment, deletion or mutation through
    ``x["params"]``, through ``x.get("params")`` / ``x.setdefault("params", ..)``, or through a
    name bound from one of those; and, in graph-writing modules, a dict literal with a ``params``
    key."""
    tree = ast.parse(src)
    hits: list[tuple[int, str]] = []

    def is_params_ref(n: ast.AST, alias: set[str]) -> bool:
        if isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Constant) and n.slice.value == "params":
            return True
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in ("get", "setdefault") \
                and n.args and isinstance(n.args[0], ast.Constant) and n.args[0].value == "params":
            return True
        return isinstance(n, ast.Name) and n.id in alias

    for fn in [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Module))]:
        alias: set[str] = set()
        for node in ast.walk(fn):
            if isinstance(node, ast.Assign) and is_params_ref(node.value, set()):
                alias |= {t.id for t in node.targets if isinstance(t, ast.Name)}
        for node in ast.walk(fn):
            targets: list[ast.AST] = []
            if isinstance(node, ast.Assign):
                targets = list(node.targets)
            elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
                targets = [node.target]
            elif isinstance(node, ast.Delete):
                targets = list(node.targets)
            for t in targets:
                if isinstance(t, ast.Subscript) and (is_params_ref(t, alias) or is_params_ref(t.value, alias)):
                    hits.append((node.lineno, "assign"))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                    and node.func.attr in ("update", "pop", "setdefault", "clear", "popitem") \
                    and is_params_ref(node.func.value, alias):
                hits.append((node.lineno, node.func.attr))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "setdefault" \
                    and node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value == "params":
                hits.append((node.lineno, "setdefault"))
    if filename.endswith(GRAPH_WRITERS):
        for node in ast.walk(tree):
            if isinstance(node, ast.Dict) and any(isinstance(k, ast.Constant) and k.value == "params"
                                                   for k in node.keys):
                hits.append((node.lineno, "literal"))
    return sorted(set(hits))


GRAPH_WRITERS = ("agent/tools/edit_workflow.py",)
#: Writes that are not a graph step's parameters. Each is named; a new one is a decision.
ALLOWED = {
    "topdown_agent/runtime/param_record.py": "the one writer",
    "topdown_agent/runtime/templates_user.py": "builds a template's file, not a graph step",
}


def test_scan_finds_the_writes_it_is_for() -> None:
    cases = {
        "assign": 'def f(step):\n    step["params"] = {}\n',
        "nested": 'def f(step, k, v):\n    step["params"][k] = v\n',
        "setdefault": 'def f(step):\n    step.setdefault("params", {})["a"] = 1\n',
        "update": 'def f(step):\n    step["params"].update({"a": 1})\n',
        "alias": 'def f(step, k):\n    p = step.get("params")\n    p[k] = 1\n',
        "alias-setdefault": 'def f(step):\n    p = step.setdefault("params", {})\n    p.update(a=1)\n',
        "delete": 'def f(step):\n    del step["params"]["a"]\n',
        "pop": 'def f(step):\n    step.get("params").pop("a")\n',
    }
    for name, src in cases.items():
        assert _writes_to_params(src), name
    assert _writes_to_params('def f(step):\n    return dict(step.get("params") or {})\n') == []
    assert _writes_to_params('def f(step):\n    return {"params": 1}\n', "agent/tools/edit_workflow.py")
    assert _writes_to_params('def f(step):\n    return {"params": 1}\n', "other.py") == []


def test_only_tag_write_writes_a_steps_parameters() -> None:
    offenders = []
    for path in sorted((ROOT / "topdown_agent").rglob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        if rel in ALLOWED:
            continue
        for line, kind in _writes_to_params(path.read_text(encoding="utf-8"), rel):
            offenders.append(f"{rel}:{line} ({kind})")
    assert offenders == []


# ── old graphs, the plan's hash ────────────────────────────────────────────────────────────────

def test_an_old_value_equal_to_the_tools_default_makes_the_inferred_flag_true() -> None:
    d = {n: pd.default for n, pd in TOOL_SPECS["topfd"].param_defs.items() if pd.default is not None}
    k, v = next(iter(d.items()))
    plan = pr.plan_params([{"step_id": "a", "tool": "topfd", "params": {k: v}}], overrides={},
                          templates=None, template_id=None, specs=TOOL_SPECS, total=64)
    assert plan["tags_inferred"] is True and k not in plan["steps"]["a"]["graph"]


def test_the_snapshot_keeps_a_hash_of_the_effective_parameters() -> None:
    def plan(threads):
        return pr.plan_params([{"step_id": "a", "tool": "topfd", "params": {"threads": threads}}],
                              overrides={}, templates=None, template_id=None, specs=TOOL_SPECS, total=64)
    a, b, c = plan(2), plan(2), plan(3)
    assert a["effective_hash"] == b["effective_hash"] != c["effective_hash"]
    assert re.fullmatch(r"[0-9a-f]{64}", a["effective_hash"])


# ── 7. the agent's view ────────────────────────────────────────────────────────────────────────

def test_effective_view_gives_every_parameter_its_value_and_source() -> None:
    step = {"step_id": "d", "tool": "topfd", "params": {"max_charge": 25, "threads": 99},
            "param_by": {"max_charge": "agent", "threads": "user"}}
    view = pr.effective_view(TOOL_SPECS["topfd"], step, total=8)
    assert view["max_charge"] == {"value": 25, "by": "agent"}
    assert view["threads"] == {"value": 8, "by": "system", "asked": 99}
    default_key = next(k for k, pd in TOOL_SPECS["topfd"].param_defs.items()
                       if pd.default is not None and k not in step["params"])
    assert view[default_key]["by"] == "default"


def test_the_canvas_summary_shows_the_values_the_user_set_and_where_they_came_from() -> None:
    from topdown_agent.agent.canvas_summary import render_canvas_summary
    tab = {"tab_id": "t", "title": "x", "steps": [
        {"step_id": "deconv", "tool": "topfd", "params": {"max_charge": 25}, "param_by": {"max_charge": "user"}}],
        "edges": []}
    out = render_canvas_summary(tab)
    assert "max_charge=25 (user)" in out


# ── 8. the 30 real records, against what the service hands the tool ────────────────────────────

from tests.runtime.test_p2q4_param_record import CASES, _agent_graph, _plan  # noqa: E402


@pytest.mark.parametrize("run", CASES["runs"], ids=lambda r: r["run_id"])
def test_g2_5_the_planned_values_of_each_real_record_are_what_the_service_hands_the_tool(service, run) -> None:
    tid = CASES["templates"][run["case"]]
    graph = _agent_graph(run, tid)
    plan = _plan(graph, template_id=tid, total=8)
    for step in graph:
        spec = TOOL_SPECS[step["tool"]]
        raw = {n: (8 if n in pr.RESOURCE_PARAMS and (as_n := pr.as_count(v)) and as_n > 8 else v)
               for n, v in step["params"].items()}
        normalised, errors = service._normalize_params(spec, _extras_moved(spec, raw))
        assert not [e for e in errors if e.code != "UNKNOWN_PARAM"], (step["step_id"], errors)
        want = {k: v for k, v in normalised.items() if v is not None}
        planned = plan["steps"][step["step_id"]]["planned"]
        if "threads" in want and "threads" not in planned:
            assert want.pop("threads") == service._config.default_threads
        assert planned == want, (run["run_id"], step["step_id"])


def test_a_declared_parameter_the_record_has_no_value_for_is_adjusted_from_none() -> None:
    """A parameter whose default is none is not in the record; the tool may still set it."""
    got = pr.tool_adjustments({}, {"fd_allowed_isotope_error": 2, "launcher_path": "/x"},
                              {"fd_allowed_isotope_error"})
    assert got == [{"k": "fd_allowed_isotope_error", "from": None, "to": 2,
                    "reason": "TOOL_ADJUSTED", "by": "system"}]
