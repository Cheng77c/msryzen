"""P0-7: five entries, one answer (A2, G1-12).

Each entry is called the way the product does: /api/tools, the template list, /dag/preflight,
ToolService.validate and the agent's catalogue (`find_tools._search`). Rule 17: the same
comparison, with one entry deliberately sent back to `registry.default_locator`, must
report disagreement; otherwise a comparison that can never fail proves nothing.
"""
from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from topdown_agent.service import registry
from topdown_agent.service.models import ToolBinaryConfig, ToolServiceConfig
from topdown_agent.service.service import ToolService
from topdown_agent.service.specs import TOOL_SPECS

# Present here: any real program. The config points every in-tree tool at it, so the
# default binaries (/opt/..., absent on this machine) cannot decide the answer; only
# the toml-style override can. `default_locator` ignores that override.
_THERE = "/bin/true"
_GONE = ("sage", "decoy-database", "msbooster", "ptmprophet")      # "cut" from the package


def _service(gone: tuple[str, ...] = _GONE) -> ToolService:
    binaries = {
        name: ToolBinaryConfig(
            binary=f"/nonexistent/{name}" if name in gone else _THERE,
            launcher="", version=None)        # "" = no launcher, whatever the spec says
        for name in TOOL_SPECS}
    return ToolService(ToolServiceConfig(binaries=binaries))


# ── A2: five entries, one answer ─────────────────────────────────────────────

# What a run entry (preflight, validate, submit) can tell apart: it refuses, with a code and the
# tool's own reason, or it lets the tool through. `unverified` alone is shown but not enforced, so a
# run entry sees it as a pass; the listing entries (tools, templates, catalogue) say it in full.
# An `unverified` tool whose program was never located (only its default name is known) is the
# exception: no run of it can start, so every run entry refuses it, quoting that same reason.
_PASS = ("ok", "unverified")
RUN_ENTRIES = ("/dag/preflight", "ToolService.validate", "ToolService.submit")
#: The reason codes /api/tools gives an `unverified` tool whose program was never located.
UNLOCATED_CODES = ("DETECTION_PENDING", "PROGRAM_NOT_LOCATED")


def _state_from_reason(reason: str, reasons: dict[str, str]) -> str:
    """The state /api/tools gives the tool whose reason this refusal quotes."""
    for text, state in reasons.items():
        if text and text in reason:
            return state
    return f"?{reason[:60]}"


def _preflight_states(client: TestClient, tmp_path: Path, names: list[str], reasons: dict,
                      messages: dict[str, str] | None = None) -> dict[str, str]:
    from tests.api.conftest import select_workspace_for_test

    thread_id = "tool-status-preflight"
    select_workspace_for_test(client, thread_id, tmp_path)
    raw = tmp_path / "tool-status-input.mzML"
    raw.write_text("<mzML></mzML>")
    states = {}
    for name in names:
        r = client.post("/dag/preflight", json={
            "thread_id": thread_id, "steps": [{"step_id": "s", "tool": name}],
            "edges": [], "raw_paths": [str(raw)]})
        refusals = [e for e in r.json().get("errors", ()) if e["code"] == "TOOL_UNAVAILABLE"]
        if refusals and messages is not None:
            messages[name] = refusals[0]["message"]
        states[name] = (
            _state_from_reason(refusals[0]["message"], reasons) if refusals else "ok")
    return states


def _entry_answers(client: TestClient, svc: ToolService, tmp_path: Path,
                   refusals: dict[str, dict[str, str]] | None = None) -> dict[str, dict[str, str]]:
    """{entry: {tool: full state}} as each real entry reports it.

    The submission goes through `ToolService.submit` (the interface a run is accepted by), not
    `validate`; the catalogue is every tool, not the first page of a search. `refusals`, when
    given, receives {run entry: {tool: refusal message}} for the tools a run entry refused.
    """
    import asyncio

    from topdown_agent.agent.tools import find_tools
    from topdown_agent.api.deps import get_job_manager
    from topdown_agent.runtime.models import InputSpec, InputType
    from topdown_agent.service.models import ToolError

    get_job_manager()._service = svc
    out: dict[str, dict[str, str]] = {}

    listed = client.get("/api/tools").json()["tools"]
    out["/api/tools"] = {t["name"]: t["state"] for t in listed if t["name"] in TOOL_SPECS}
    reasons = {t["unavailable_reason"]: t["state"] for t in listed
               if t["name"] in TOOL_SPECS and t.get("unavailable_reason")}

    templates = client.get("/api/templates").json()["templates"]
    seen: dict[str, str] = {}
    from topdown_agent.templates import load_all
    from topdown_agent.api.templates import _resolve_root
    index, _ = load_all(_resolve_root())
    for t in templates:
        for step in index[t["id"]].steps:
            seen.setdefault(step.tool, "ok")
        for u in t.get("unavailable_tools", ()):
            seen[u["tool"]] = u["state"]
    used = {s.tool for tpl in index.values() for s in tpl.steps}
    out["/api/templates"] = {t: seen[t] for t in used if t in out["/api/tools"]}

    said: dict[str, dict[str, str]] = {} if refusals is None else refusals
    for entry in RUN_ENTRIES:
        said.setdefault(entry, {})
    out["/dag/preflight"] = _preflight_states(client, tmp_path, list(out["/api/tools"]), reasons,
                                              said["/dag/preflight"])

    def refusal_state(errors, entry: str, name: str) -> str:
        for e in errors:
            if e.code == "TOOL_UNAVAILABLE":
                said[entry][name] = e.message
                return _state_from_reason(e.message, reasons)
            if e.code == "TOOL_DISABLED":
                return "disabled"
        return "ok"

    out["ToolService.validate"] = {}
    out["ToolService.submit"] = {}
    for name in out["/api/tools"]:
        res = asyncio.run(svc.validate(name, [str(tmp_path / "a.mzML")], {}))
        out["ToolService.validate"][name] = refusal_state(res.errors, "ToolService.validate", name)

        async def submit(name=name):
            spec = InputSpec(path=str(tmp_path / "a.mzML"), input_type=InputType.PRIMARY, name="spectra")
            run_dir = tmp_path / "submit" / name
            run_dir.mkdir(parents=True, exist_ok=True)
            try:
                handle = await svc.submit(name, [spec], str(run_dir), {}, workspace=str(tmp_path))
            except ToolError as exc:
                return refusal_state(getattr(exc, "errors", ()), "ToolService.submit", name)
            try:
                await asyncio.wait_for(handle.wait(), 15)
            except Exception:  # noqa: BLE001 — accepted is all this entry is asked
                handle.cancel()
            return "ok"

        out["ToolService.submit"][name] = asyncio.run(submit())

    class _Adapter:
        _svc = svc
    view = registry.view(None)
    locate = find_tools._locator(_Adapter())
    saved = find_tools.SEARCH_LIMIT
    find_tools.SEARCH_LIMIT = 10_000
    try:
        hits, total = find_tools._search(view, locate, query="", family="", input_extension="")
    finally:
        find_tools.SEARCH_LIMIT = saved
    assert len(hits) == total >= len(TOOL_SPECS) - 3, (len(hits), total)
    out["agent catalogue"] = {h["name"]: h["state"] for h in hits if h["name"] in TOOL_SPECS}
    return out


def _unlocated_tools(client: TestClient) -> set[str]:
    """The tools /api/tools says are `unverified` with no program located, from its reason code."""
    return {t["name"] for t in client.get("/api/tools").json()["tools"]
            if t["state"] == "unverified" and t.get("reason_code") in UNLOCATED_CODES}


def _disagreements(answers: dict[str, dict[str, str]], unlocated: set[str] | frozenset[str] = frozenset()) -> list[str]:
    """Each entry against /api/tools; `unlocated` (see `_unlocated_tools`) are refused at the run entries."""
    base = answers["/api/tools"]
    bad = []
    for entry, got in answers.items():
        missing_tools = sorted(set(base) - set(got)) if entry in ("/dag/preflight", "ToolService.validate",
                                                                   "ToolService.submit",
                                                                   "agent catalogue") else []
        if missing_tools:
            bad.append(f"{entry}: no answer for {missing_tools[:3]}")
        for tool, state in got.items():
            want = base.get(tool)
            if entry in RUN_ENTRIES and want in _PASS and tool not in unlocated:
                want = "ok"
            if want != state:
                bad.append(f"{entry}: {tool} is {state}, /api/tools says {base.get(tool)}")
    return bad


def test_every_entry_gives_the_same_answer_for_every_tool(api_client: TestClient, tmp_path: Path) -> None:
    (tmp_path / "a.mzML").write_bytes(b"<mzML></mzML>")
    for gone in ((), _GONE, _GONE[:3] + ("msconvert", "topfd")):
        answers = _entry_answers(api_client, _service(gone), tmp_path)
        assert _disagreements(answers) == [], gone
        base = answers["/api/tools"]
        assert len(base) >= 32
        assert {t for t, s in base.items() if s == "missing"} == set(gone)
        for entry, got in answers.items():
            assert got, f"{entry} reported nothing"


def test_the_comparison_catches_an_entry_that_uses_the_default_locator(
        api_client: TestClient, tmp_path: Path, monkeypatch) -> None:
    """Rule 17: sabotage one entry, the comparison above must go red."""
    from topdown_agent.agent.tools import find_tools
    (tmp_path / "a.mzML").write_bytes(b"<mzML></mzML>")
    monkeypatch.setattr(find_tools, "_locator", lambda adapter: registry.default_locator)
    answers = _entry_answers(api_client, _service(), tmp_path)
    assert any(line.startswith("agent catalogue") for line in _disagreements(answers))


def test_the_tool_list_has_no_default_locator_fallback(api_client: TestClient) -> None:
    """DEC-028 §1: with no ToolService wired /api/tools is a 503, not a guess."""
    from topdown_agent.api.deps import clear_job_manager
    clear_job_manager()
    r = api_client.get("/api/tools")
    assert r.status_code == 503, r.text[:200]
    assert api_client.get("/api/tools/msconvert").status_code == 503
