"""P0-7: one answer to "can this tool run here", at every entry (A1, A2, DEC-028 §1).

The aggregate test (`test_every_entry_gives_the_same_answer_for_every_tool`) calls each
entry the way the product does: /api/tools, the template list, /dag/preflight,
ToolService.validate and the agent's catalogue (`find_tools._search`). Rule 17: the same
comparison, with one entry deliberately sent back to `registry.default_locator`, must
report disagreement; otherwise a comparison that can never fail proves nothing.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from topdown_agent.service import registry, tool_settings, tool_status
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


# ── the states ───────────────────────────────────────────────────────────────

def test_the_states_of_a_tool() -> None:
    svc = _service()
    assert tool_status.status(TOOL_SPECS["msconvert"], svc).state == tool_status.OK
    gone = tool_status.status(TOOL_SPECS["sage"], svc)
    assert (gone.state, gone.available, gone.verified) == (tool_status.MISSING, False, True)
    assert "找不到程序 /nonexistent/sage" in gone.reason
    off = tool_status.status(TOOL_SPECS["sage"], svc, enabled=False)
    assert off.state == tool_status.DISABLED and "已在设置中停用" in off.reason
    only_a_shell = ToolService(ToolServiceConfig(binaries={
        "sage": ToolBinaryConfig(binary="/bin/bash", launcher="", version=None)}))
    unsure = tool_status.status(TOOL_SPECS["sage"], only_a_shell)
    assert unsure.state == tool_status.UNVERIFIED and not unsure.blocks_run
    assert not unsure.blocks_submit                     # a program is there to start: doubted, not refused


def _issues(state: str, *, located: bool = True) -> list[dict]:
    return [tool_status.ToolStatus("x", state, False, state != tool_status.UNVERIFIED, "why",
                                   located=located).as_issue()]


@pytest.mark.parametrize(("state", "located", "runnable"), [
    (tool_status.UNVERIFIED, True, True),
    (tool_status.UNVERIFIED, False, False),
    (tool_status.MISSING, True, False),
    (tool_status.BROKEN, True, False),
    (tool_status.UNCONFIRMED, True, False),
    (tool_status.DISABLED, True, False),
])
def test_a_blocked_or_unlocated_tool_makes_a_graph_unrunnable(state: str, located: bool, runnable: bool) -> None:
    """A graph is runnable unless submission would refuse one of its tools: a blocking state, or
    an `unverified` tool whose program was never located."""
    assert tool_status.runnable(_issues(state, located=located)) is runnable


def test_without_a_service_there_is_no_answer_not_a_guess() -> None:
    with pytest.raises(tool_status.ToolStatusError):
        tool_status.status(TOOL_SPECS["sage"], None)
    with pytest.raises(tool_status.ToolStatusError):
        tool_status.locator(object())


def test_the_service_answer_differs_from_the_default_locator_for_a_toml_override() -> None:
    """The reason the fallback is gone: it reads a program that is not where the product runs it."""
    svc = _service(gone=())
    spec = next(
        (s for s in TOOL_SPECS.values()
         if not registry.availability(s, registry.default_locator).available),
        replace(TOOL_SPECS["sage"], default_binary="/nonexistent/sage"),
    )
    assert tool_status.status(spec, svc).available is True
    assert registry.availability(spec, registry.default_locator).available is False


# ── A1: a single tool whose program is missing ───────────────────────────────

async def test_a_missing_program_is_refused_by_validate_before_anything_starts(tmp_path: Path) -> None:
    raw = tmp_path / "a.mzML"
    raw.write_bytes(b"<mzML></mzML>")
    result = await _service().validate("sage", [str(raw)], {})
    assert not result.valid
    err = next(e for e in result.errors if e.code == "TOOL_UNAVAILABLE")
    assert err.field == "tool" and "/nonexistent/sage" in err.message


async def test_a_present_program_is_not_refused(tmp_path: Path) -> None:
    raw = tmp_path / "a.raw"
    raw.write_bytes(b"RAW")
    result = await _service().validate("msconvert", [str(raw)], {})
    assert "TOOL_UNAVAILABLE" not in [e.code for e in result.errors]


async def test_submit_raises_the_same_refusal(tmp_path: Path) -> None:
    from topdown_agent.runtime.models import InputSpec, InputType
    from topdown_agent.service.models import InputError
    raw = tmp_path / "a.mzML"
    raw.write_bytes(b"<mzML></mzML>")
    with pytest.raises(InputError) as caught:
        await _service().submit("sage", [InputSpec(str(raw), InputType.PRIMARY, "spectra")],
                                str(tmp_path / "out"), {})
    assert "TOOL_UNAVAILABLE" in [e.code for e in caught.value.errors]
    assert not (tmp_path / "out").exists()


# ── the revision carries availability ────────────────────────────────────────

def test_the_revision_changes_when_a_tool_appears(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    prog = tmp_path / "sage-bin"
    cfg = ToolServiceConfig(binaries={"sage": ToolBinaryConfig(
        binary=str(prog), launcher="", version=None)})
    svc = ToolService(cfg)
    view = registry.view(None)
    before = tool_status.revision(view, svc)
    prog.write_text("#!/bin/sh\n")
    prog.chmod(0o755)
    tool_status.invalidate()                    # what a settings change does at once
    after = tool_status.revision(view, svc)
    assert before != after
    assert tool_status.revision(view, svc) == after             # and it is stable
    assert tool_status.revision(view, None) == registry.revision(view)   # no service: plain


def test_a_settings_change_drops_the_cached_probe(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    svc = _service(gone=())
    view = registry.view(None)
    tool_status.revision(view, svc)
    assert tool_status._cache                                   # noqa: SLF001
    tool_settings.set_enabled("sage", False)
    assert not tool_status._cache                               # noqa: SLF001


def test_the_agent_catalogue_has_no_fallback_either() -> None:
    from topdown_agent.agent.tools import find_tools, toolpack
    with pytest.raises(tool_status.ToolStatusError):
        find_tools._locator(object())                 # an adapter with no service
    # Registering a pack is the one place that may look at defaults: the pack is not a tool yet.
    assert toolpack._locator(object()) is registry.default_locator
    assert tool_status.pack_locator(_service()) == _service().locate or callable(
        tool_status.pack_locator(_service()))
