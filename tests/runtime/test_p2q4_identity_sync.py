"""P2-Q4 x P2-M2 sync (DEC-077 item 2): a step's identity takes its parameters from
``param_record.effective`` (through ``identity_params``), not from a second computation."""
from __future__ import annotations

from dataclasses import replace

from topdown_agent.runtime import identity as ident
from topdown_agent.runtime import param_record
from topdown_agent.service.specs import TOOL_SPECS


def _spec(tmp_path, **tweak):
    prog = tmp_path / "topfd-bin"
    prog.write_text("#!/bin/sh\n")
    spec = replace(TOOL_SPECS["topfd"], default_binary=str(prog), launcher=None)
    return replace(spec, **tweak) if tweak else spec


def _key(spec, params):
    doc = ident.build_identity(spec, params, [], ident.Runtime(spec.default_binary))
    assert doc["key"], doc["unknown"]
    return doc["key"]


def test_the_identitys_parameters_are_the_effective_layers_own(tmp_path, monkeypatch):
    spec = _spec(tmp_path)
    calls = []
    real = param_record.effective

    def spy(*a, **k):
        calls.append(1)
        return real(*a, **k)
    monkeypatch.setattr(param_record, "effective", spy)
    got = ident.effective_params(spec, {"max_charge": 17, "threads": 3}, None)
    assert calls, "identity did not go through param_record.effective"
    eff = real(spec, graph={"max_charge": 17, "threads": 3},
               params={"max_charge": 17, "threads": 3}, total=64)
    assert got == param_record.identity_params(eff)


def test_changing_a_parameter_changes_the_identity(tmp_path):
    spec = _spec(tmp_path)
    assert _key(spec, {"max_charge": 17}) != _key(spec, {"max_charge": 18})


def test_changing_only_the_thread_count_keeps_the_identity(tmp_path):
    spec = _spec(tmp_path)
    assert _key(spec, {"max_charge": 17, "threads": 1, "ram_gb": 2}) == \
        _key(spec, {"max_charge": 17, "threads": 6, "ram_gb": 9})


def test_a_changed_spec_default_changes_the_identity(tmp_path):
    spec = _spec(tmp_path)
    name = "max_charge"
    d = spec.param_defs[name]
    moved = _spec(tmp_path, param_defs={**spec.param_defs, name: replace(d, default=(d.default or 0) + 1)})
    assert _key(spec, {}) != _key(moved, {})


def test_an_extra_params_entry_that_sets_a_declared_parameter_is_in_the_identity(tmp_path):
    """Only the effective layer knows this: the identity must carry the value the tool is handed."""
    fragger = TOOL_SPECS["msfragger-closed"]
    spec = _spec(tmp_path, name=fragger.name, param_defs=fragger.param_defs,
                 escape_hatches=fragger.escape_hatches)
    got = ident.effective_params(spec, {"extra_params": "digest_mass_range = 600 4000"}, None)
    assert got["digest_min_mass"] == 600 and got["digest_max_mass"] == 4000, got
    assert _key(spec, {"extra_params": "digest_mass_range = 600 4000"}) != _key(spec, {})


# ── cx review of the sync: the identity is what the renderer writes ───────────────────────────

import asyncio  # noqa: E402

from tests.runtime import _tool_render as TR  # noqa: E402
from topdown_agent.runtime import resource_gate  # noqa: E402
from topdown_agent.service import service as service_mod  # noqa: E402
from topdown_agent.service.models import ToolBinaryConfig, ToolServiceConfig  # noqa: E402
from topdown_agent.service.service import ToolService  # noqa: E402

_FRAGGER_IN = {"database_path": "/x/db.fasta"}


def _file(tmp_path, params):
    lines = TR.render("msfragger-closed", {**_FRAGGER_IN, **params}, tmp_path / "r")
    return sorted(l for l in lines if l.startswith("FILE") and "run_id" not in l)


def test_identity_is_equal_exactly_when_the_rendered_parameter_file_is(tmp_path):
    """Pairs where the renderer derives isotope_error from data_type, with and without an
    `extra_params` entry that overrides data_type."""
    fragger = TOOL_SPECS["msfragger-closed"]
    spec = _spec(tmp_path, name=fragger.name, param_defs=fragger.param_defs,
                 escape_hatches=fragger.escape_hatches)
    over = "data_type = 0"
    pairs = [({"data_type": 0, "extra_params": over}, {"data_type": 1, "extra_params": over}, True),
             ({"data_type": 0}, {"data_type": 1}, False),
             ({"data_type": 1, "extra_params": over}, {"data_type": 1}, False)]
    for a, b, same in pairs:
        files = _file(tmp_path, a) == _file(tmp_path, b)
        keys = _key(spec, a) == _key(spec, b)
        assert files is same and keys is same, (a, b, files, keys)


def test_an_identity_stored_before_the_effective_layer_never_matches(tmp_path):
    spec = _spec(tmp_path)
    cur = ident.build_identity(spec, {"max_charge": 17}, [], ident.Runtime(spec.default_binary))
    old = {**cur, "schema": 3}
    assert ident.same_identity(cur, cur) and not ident.same_identity(old, cur)


def test_a_thread_count_written_inside_a_configured_extra_params_is_capped(tmp_path, monkeypatch):
    monkeypatch.setattr(resource_gate.GATE, "total", 64)
    prog = tmp_path / "fragger"
    prog.write_text("#!/bin/sh\n")
    prog.chmod(0o755)
    seen: dict = {}

    async def fake_run(spec, inputs, out, params, config, **kw):
        seen.update(params)
    monkeypatch.setattr(service_mod, "run_tool_process", fake_run)
    svc = ToolService(ToolServiceConfig(binaries={"msfragger-closed": ToolBinaryConfig(
        binary=str(prog), params={"extra_params": "num_threads = 128"})}))
    from topdown_agent.runtime.models import InputSpec, InputType
    mz = tmp_path / "a.mzML"
    mz.write_text("x")
    db = tmp_path / "db.fasta"
    db.write_text(">p\nAAA\n>rev_p\nAAA\n")

    async def go():
        h = await svc.submit("msfragger-closed", [InputSpec(path=str(mz), input_type=InputType.PRIMARY, name="a.mzML")],
                             str(tmp_path / "out"), {"database_path": str(db)})
        await h._task
    asyncio.run(go())
    assert seen, "the runner was not reached"
    text = _file(tmp_path, {k: v for k, v in seen.items() if k not in ("binary_path", "run_id", "launcher_path")})
    assert [l for l in text if "num_threads" in l] == ["FILE fragger.params: num_threads = 64"], {k: v for k, v in seen.items() if k in ("num_threads", "extra_params")}
