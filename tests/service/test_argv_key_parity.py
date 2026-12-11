"""The two declarative carriers check their declarations with equal strength.

`steps.py` checks every level it parses — `:191` on the adapter mapping, `:199`
on each input group. `argv.py` checked exactly one: the `command.inputs` slot.
`command` itself, `command.output` and `command.config` had no key set at all,
so a key the platform never reads was accepted in silence and the run behaved
as if it had never been written. That is the shape both D96 and D99 have, and
it is why the two symptoms could be repaired one at a time forever.

What is asserted here is the parity, not one message: an invented key must be
refused at each of the three levels, and the refusal must name the keys that
are available — a pack author has no other way to find them.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.helpers.tool_dirs import tool_decl, tool_dir
from topdown_agent.service import checks, executors
from topdown_agent.service.declarative import DeclarationError
from topdown_agent.service.executors import argv, steps
from topdown_agent.service.models import InputError
from topdown_agent.service.packs import executor_view
from topdown_agent.service.specs import ToolSpec

MANIFEST_DIR = Path("/packs/demo")

BASE = {
    "param_style": "gnu",
    "inputs": [{"role": "spectra", "extensions": [".mgf"], "flag": "-s"}],
    "output": {"name": "{stem}.pep.xml", "flag": "-N"},
}
CONFIG = {
    "filename": "comet.params",
    "flag": "-P",
    "attached": True,
    "fields": [{"key": "database.name", "from": "input:spectra"}],
}
GOOD_CHECK = {"id": "file.non_empty", "args": {}}


def _build(cmd: dict) -> dict:
    kind = "config_file" if cmd.get("config") is not None else "argv"
    return executors.build_callbacks(kind, MANIFEST_DIR, "demo", cmd)


def _invented(level: str) -> dict:
    """The same declaration, with one key that does not exist, at one level."""
    if level == "command":
        return {**BASE, "working_dir": "results"}
    if level == "command.output":
        return {**BASE, "output": {**BASE["output"], "flags": "-O"}}
    if level == "command.config":
        return {**BASE, "config": {**CONFIG, "encoding": "utf-8"}}
    if level == "command.contract":
        # One letter decides whether the section is read at all.
        return {**BASE, "contract": {"check": [GOOD_CHECK]}}
    if level == "command.contract.checks[0]":
        return {**BASE, "contract": {"checks": [{"id": "file.non_empty",
                                                 "arguments": {"min": 1}}]}}
    return {**BASE, "config": {**CONFIG, "fields": [
        {"key": "database.name", "source": "input:spectra"}]}}


LEVELS = ["command", "command.output", "command.config", "command.contract",
          "command.contract.checks[0]", "command.config.fields[0]"]


@pytest.mark.parametrize("level", LEVELS)
def test_an_invented_key_is_refused_at_every_level(level: str) -> None:
    with pytest.raises(DeclarationError) as got:
        _build(_invented(level))
    assert f"unknown {level} key(s)" in str(got.value)


@pytest.mark.parametrize("level,available", [
    ("command", argv.COMMAND_KEYS),
    ("command.output", argv.OUTPUT_KEYS),
    ("command.config", argv.CONFIG_KEYS),
    ("command.contract", argv.CONTRACT_KEYS),
    ("command.contract.checks[0]", argv.CHECK_KEYS),
    ("command.config.fields[0]", argv.FIELD_KEYS),
])
def test_the_refusal_names_every_available_key(level: str, available) -> None:
    with pytest.raises(DeclarationError) as got:
        _build(_invented(level))
    message = str(got.value)
    assert "Available:" in message
    for key in available:
        assert repr(key) in message


@pytest.mark.parametrize("cmd", [
    pytest.param(BASE, id="command"),
    pytest.param({**BASE, "param_flags": {"threads": "--threads"}, "argv_params": ["threads"],
                  "contract": {"checks": [{"id": "file.non_empty"}]}}, id="command-full"),
    pytest.param({**BASE, "output": {"name": "{stem}.pep.xml", "flag": "-N", "attached": True,
                                     "stem_from": "spectra", "tool_appends_suffix": ".pep.xml"}},
                 id="output-full"),
    pytest.param({**BASE, "config": CONFIG}, id="config"),
    pytest.param({**BASE, "config": {**CONFIG, "format": "keyvalue"}}, id="config-format"),
    pytest.param({**BASE, "contract": {"checks": [GOOD_CHECK]}}, id="contract-checks"),
    pytest.param({**BASE, "contract": {
        "checks": [GOOD_CHECK],
        "facts": {"psm": {"output_type": "psm_tsv.sage", "q_column": "spectrum_q"}},
    }}, id="contract-both-halves"),
])
def test_every_key_the_carrier_reads_is_still_accepted(cmd: dict, tmp_path: Path) -> None:
    # The whitelist and the reads must not drift apart: a key the executor
    # honours but the guard rejects would be worse than the silence it replaces.
    built = _build(cmd)
    assert set(built) == {"build_command"}
    assert callable(built["build_command"])
    spec = ToolSpec(
        name="demo",  # type: ignore[arg-type]  # reason: synthetic test tool id
        default_binary="/opt/demo",
        version="1.0",
        supported_input_extensions=(".mgf",),
        param_defs={},
        expected_output_patterns=("*.pep.xml",),
        build_command=built["build_command"],
        input_roles=argv.input_roles(cmd),
    )
    good = tmp_path / "run.mgf"
    good.write_text("BEGIN IONS\nEND IONS\n", encoding="utf-8")
    wrong = tmp_path / "other.txt"
    wrong.write_text("x\n", encoding="utf-8")
    checks.validate_inputs(spec, (good,), {})
    with pytest.raises(InputError, match="spectra"):
        checks.validate_inputs(spec, (wrong,), {})
    snap = checks.parse_progress(spec, "  running step  ", {}, "", 1.0)
    assert snap is not None and snap.tool == "demo" and snap.message == "running step"
    assert checks.parse_progress(spec, "   ", {}, "", 1.0) is None


def test_a_field_written_source_is_told_about_the_key_not_the_empty_from() -> None:
    """The key set has to be checked BEFORE the `from` prefix, not after.

    A field written `source: "input:spectra"` carries no `from` at all, so the
    prefix check reports ``has `from: ` `` — which sends the author to fix a key
    they never wrote, while the one they did write goes unmentioned. Measured
    before this guard existed: that was the only thing the declaration said.
    """
    with pytest.raises(DeclarationError) as got:
        _build(_invented("command.config.fields[0]"))
    message = str(got.value)
    assert "'source'" in message and "'from', 'key'" in message
    assert "must start with one of" not in message


def test_a_dormant_section_still_loads() -> None:
    """`contract.checks` is validated and never executed (C11 retired it).

    `toolpacks/sage` ships five of them, all carrying `args`. Rejecting `args`
    because nothing reads it would stop a pack that works today, so the guard
    accepts it; that the section is dormant is recorded in the report, not
    repaired here.
    """
    _build({**BASE, "contract": {"checks": [GOOD_CHECK]}})


def test_an_adapter_may_still_name_its_kind() -> None:
    # `adapter: {kind: argv, ...}` hands the executor the mapping WITH the key
    # that selected it (toolpacks.py passes `data["adapter"]` whole), exactly as
    # a steps adapter does. Refusing `kind` would retire that carrier.
    assert "kind" in argv.COMMAND_KEYS and "kind" in steps._KEYS
    _build({**BASE, "kind": "argv"})


@pytest.mark.parametrize("pack,kind", [("decoy-database", "argv"), ("sage", "config_file")])
def test_the_shipped_packs_still_load(pack: str, kind: str) -> None:
    # The guard is only safe if it accepts what already ships.
    data = tool_decl(pack)
    assert data is not None
    executors.build_callbacks(kind, tool_dir(pack), pack, executor_view(data)["command"])


def _as_command(cmd: dict) -> dict:
    """Build through the `command:` carrier's own entry.

    `_build` above takes the adapter one, and the whole point below is that the
    two carriers are no longer allowed to say the same things — so a test that
    went through `_build` would be asking the wrong door.
    """
    from topdown_agent.service.declarative import build_callbacks as _command_build
    return _command_build(MANIFEST_DIR / "manifest.yaml", "demo", cmd)


def test_a_command_section_may_not_name_its_kind() -> None:
    """The other half of `test_an_adapter_may_still_name_its_kind` above.

    `kind` stays in COMMAND_KEYS because the adapter carrier really does hand
    it over. What it must not do is mean anything in a `command:` section:
    dispatch there reads only whether `config:` is declared
    (`declarative.py:630`), so a `kind:` written beside it was accepted and then
    ignored. Measured before this guard, in both directions — `kind:
    config_file` with no `config:` built an argv, and `kind: argv` with one
    rendered a config. The declaration said one thing and the run did the other,
    and nothing anywhere said so.
    """
    with pytest.raises(DeclarationError) as got:
        _as_command({**BASE, "kind": "config_file"})
    message = str(got.value)
    assert "`command.kind` is not read" in message
    # The refusal has to say where `kind` does belong. Without that it reads as
    # "this key is misspelt", and the author's repair is to delete the one line
    # that honestly described what they wanted.
    assert "adapter:" in message and "config:" in message


def test_argv_params_must_be_a_list_of_names() -> None:
    """A type error that an accepting builtin swallowed.

    `set(argv_params)` (argv.py, in the param loop) takes the keys of a mapping
    as happily as the items of a list, so `argv_params: {config: {...}}` became
    a whitelist naming one parameter called "config": the declaration was
    accepted, the config was never rendered, and nothing said so. The type is
    the only thing separating those two readings, which is why the type is what
    gets checked — the key set cannot help here, `argv_params` is a key the
    carrier really reads.
    """
    with pytest.raises(DeclarationError) as got:
        _build({**BASE, "config": CONFIG, "argv_params": {"config": CONFIG}})
    message = str(got.value)
    assert "must be a list of parameter names" in message
    assert "dict" in message


def test_both_carriers_refuse_an_invented_top_level_key() -> None:
    """The parity itself, stated once: neither carrier drops a key in silence."""
    with pytest.raises(DeclarationError, match="unknown command key"):
        _build(_invented("command"))
    with pytest.raises(DeclarationError, match="unknown keys"):
        steps.build_callbacks(None, "demo", {
            "kind": "steps",
            "inputs": {"psms": {"suffixes": [".pep.xml"]}},
            "steps": [{"args": ["binary", "inputs:psms"]}],
            "working_dir": "results",
        })
