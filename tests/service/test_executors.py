"""Executor registry (design §6.5).

Task 1 of track B3 is a move, not a change: `declarative.build_callbacks` now
forwards to `service/executors`, and what a declaration builds must be byte
for byte what it built before.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from topdown_agent.service import declarative, executors
from topdown_agent.service.tooldefs import BUILTIN_DIR as TOOLPACKS_DIR
from topdown_agent.service.tooldefs import executor_view
from topdown_agent.service.toolpacks import CALLBACKS


def _cmd(pack: str) -> dict:
    data = yaml.safe_load((TOOLPACKS_DIR / pack / "tool.yaml").read_text())
    return executor_view(data)["command"]


def _files(tmp_path: Path, *names: str) -> tuple[Path, ...]:
    out = []
    for n in names:
        p = tmp_path / n
        p.write_text(">a\nPEPTIDE\n")
        out.append(p)
    return tuple(out)


class TestRegistry:
    def test_unknown_kind_is_refused(self):
        with pytest.raises(declarative.DeclarationError, match="unknown executor kind"):
            executors.build_callbacks("shell", Path("."), "x", {})

    @pytest.mark.parametrize("pack,kind", [("decoy-database", "argv"), ("sage", "config_file")])
    def test_the_registry_builds_what_declarative_builds(self, tmp_path, pack, kind):
        cmd = _cmd(pack)
        d = TOOLPACKS_DIR / pack
        old = declarative.build_callbacks(d / "tool.yaml", pack, cmd)
        new = executors.build_callbacks(kind, d, pack, cmd)
        assert set(old) == set(new) == set(CALLBACKS)
        inputs = _files(tmp_path, "db.fasta", "run.mzML")
        params = {"binary_path": "/opt/x/tool", "threads": 2, "decoy_tag": "rev_"}
        out_a, out_b = tmp_path / "a", tmp_path / "b"
        out_a.mkdir()
        out_b.mkdir()
        argv_a = old["build_command"](params, inputs, out_a)
        argv_b = new["build_command"](params, inputs, out_b)
        assert [s.replace(str(out_a), "@") for s in argv_a] == \
               [s.replace(str(out_b), "@") for s in argv_b]


class TestTheSplit:
    def test_declarative_sends_a_config_declaration_to_config_file(self, monkeypatch):
        seen = []
        monkeypatch.setattr(executors.config_file, "callbacks",
                            lambda m, t, c: seen.append("config_file") or {})
        monkeypatch.setattr(executors.argv, "callbacks",
                            lambda m, t, c: seen.append("argv") or {})
        declarative.build_callbacks(Path("m.yaml"), "sage", _cmd("sage"))
        declarative.build_callbacks(Path("m.yaml"), "decoy-database", _cmd("decoy-database"))
        assert seen == ["config_file", "argv"]

    def test_argv_refuses_a_config_section(self):
        with pytest.raises(declarative.DeclarationError, match="config_file"):
            executors.build_callbacks("argv", TOOLPACKS_DIR / "sage", "sage", _cmd("sage"))

    def test_config_file_needs_a_config_section(self):
        with pytest.raises(declarative.DeclarationError, match="config:"):
            executors.build_callbacks("config_file", TOOLPACKS_DIR / "decoy-database",
                                      "decoy-database", _cmd("decoy-database"))


class TestHooks:
    def _all(self):
        return {cb: (lambda *a, _cb=cb: _cb) for cb in CALLBACKS}

    def test_a_module_is_handed_over_as_is(self):
        fns = self._all()
        got = executors.build_callbacks("hooks", None, "t", SimpleNamespace(**fns))
        assert got == fns

    def test_a_mapping_is_handed_over_as_is(self):
        fns = self._all()
        assert executors.build_callbacks("hooks", None, "t", fns) == fns

    def test_a_missing_callback_fails_at_load(self):
        fns = self._all()
        del fns["validate_inputs"]
        with pytest.raises(declarative.DeclarationError, match="validate_inputs"):
            executors.build_callbacks("hooks", None, "t", fns)


class TestSlotKeyValidation:
    """An unknown `command.inputs` key must be named, not dropped in silence.

    Measured on a real integration (D100): a pack wrote `positional: false`
    meaning "keep this input out of argv". Nothing rejected it, nothing
    honoured it, and the tool was handed its own FASTA as a second spectra
    file and exited 1. `config_only: true` — the key it wanted — existed the
    whole time. The error has to name the available keys, because the pack
    author has no other way to discover them.
    """

    def _cmd_with(self, **slot_extra):
        return {
            "inputs": [{"role": "spectra", "extensions": [".mgf"], **slot_extra}],
            "output": {"name": "{stem}.out"},
        }

    def test_an_invented_slot_key_is_refused_by_name(self):
        with pytest.raises(declarative.DeclarationError,
                           match=r"unknown command.inputs key\(s\) \['positional'\]"):
            executors.build_callbacks("argv", Path("."), "t",
                                      self._cmd_with(positional=False))

    def test_the_refusal_lists_what_is_available(self):
        with pytest.raises(declarative.DeclarationError, match="config_only"):
            executors.build_callbacks("argv", Path("."), "t",
                                      self._cmd_with(positional=False))

    def test_every_key_the_executor_reads_is_accepted(self):
        # The whitelist and the reads must not drift apart: a key the executor
        # honours but the guard rejects would be worse than the silence.
        cmd = self._cmd_with(flag="-s", required=True, multiple=False,
                             attached=False, after_config=False, config_only=False)
        executors.build_callbacks("argv", Path("."), "t", cmd)

    def test_shipped_packs_still_load(self):
        # The guard is only safe if it accepts what already ships.
        for pack, kind in (("decoy-database", "argv"), ("sage", "config_file")):
            executors.build_callbacks(kind, TOOLPACKS_DIR / pack, pack, _cmd(pack))
