"""steps executor (design §6.3): every piece, the step plan, the prepare actions.

A declaration can only say where a value comes from. These tests pin each
piece's output and the refusals that keep a declaration from saying more.
"""
from __future__ import annotations


import shlex
from pathlib import Path
from types import SimpleNamespace

import pytest

from topdown_agent.service import checks, executors, hookkit, stepplan
from topdown_agent.service.declarative import DeclarationError
from topdown_agent.service.executors import steps
from topdown_agent.service.models import InputError, ParamDef, ParamError
from topdown_agent.service.specs import ToolSpec

SPEC = SimpleNamespace(
    default_binary="/opt/tool/bin",
    param_defs={
        "n": ParamDef("n", "int", default=3),
        "x": ParamDef("x", "float", default=0.5),
        "s": ParamDef("s", "str", default="abc"),
        "e": ParamDef("e", "str", default=""),
        "z": ParamDef("z", "float", default=0.0),
        "on": ParamDef("on", "bool", default=False),
        "extra_cmdline": ParamDef("extra_cmdline", "str", default=""),
    },
    expected_output_patterns=("*.out",),
)
GROUPS = {"a": {"suffixes": [".pep.xml"], "name_contains": ["filelist"]},
          "b": {"suffixes": [".mzML"], "required": False}}


def _cb(args=None, *, steps_=None, groups=GROUPS, prepare=None, chain=None,
        manifest_dir=None):
    adapter = {"kind": "steps", "inputs": groups, "steps": steps_ or [{"args": args}]}
    if prepare is not None:
        adapter["prepare"] = prepare
    if chain is not None:
        adapter["chain"] = chain
    return steps.build_callbacks(manifest_dir, "demo", adapter, lambda: SPEC)


def _files(d: Path, *names: str) -> tuple[Path, ...]:
    out = []
    for n in names:
        p = d / n
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("x\n")
        out.append(p)
    return tuple(out)


def _cmd(tmp_path, args, params=None, names=("r.pep.xml",)):
    return _cb(args)["build_command"](params or {}, _files(tmp_path, *names), tmp_path)


@pytest.fixture
def calls(monkeypatch):
    got: list[tuple] = []
    monkeypatch.setattr(hookkit, "stage_into_output",
                        lambda p, o: got.append(("stage", p, o)))
    return got


class TestPieces:
    def test_it_is_registered(self):
        assert executors.EXECUTORS["steps"] is steps.build_callbacks

    def test_binary_falls_back_to_the_spec_default(self, tmp_path):
        assert _cmd(tmp_path, ["binary"]) == ["/opt/tool/bin"]
        assert _cmd(tmp_path, ["binary"], {"binary_path": "/x/y"}) == ["/x/y"]

    def test_const_output_dir_and_inputs(self, tmp_path):
        p1, p2 = _files(tmp_path, "1.pep.xml", "2.pep.xml")
        cmd = _cb(["const:run", "output_dir", "input:a", "inputs:a"])["build_command"](
            {}, (p1, p2), tmp_path)
        assert cmd == ["run", str(tmp_path), str(p1), str(p1), str(p2)]

    def test_an_empty_optional_group_emits_nothing(self, tmp_path):
        assert _cmd(tmp_path, ["input:b", "inputs:b"]) == []

    def test_param(self, tmp_path):
        assert _cmd(tmp_path, ["param:s"]) == ["abc"]
        assert _cmd(tmp_path, ["param:s"], {"s": "z"}) == ["z"]

    def test_flag_formats_by_type_and_falls_back_to_the_default(self, tmp_path):
        args = ["flag:--n=int:n", "flag:--x=float:x", "flag:--s=str:s"]
        assert _cmd(tmp_path, args) == ["--n", "3", "--x", "0.5", "--s", "abc"]
        assert _cmd(tmp_path, args, {"n": 7.0, "x": 2, "s": ""}) == \
            ["--n", "7", "--x", "2.0", "--s", ""]

    def test_the_default_applies_only_when_the_key_is_absent(self, tmp_path):
        """Same reading as the hand-written builders: params.get(n, default)."""
        assert _cmd(tmp_path, ["flag:--s=str:s"], {"s": None}) == ["--s", "None"]

    def test_switch(self, tmp_path):
        assert _cmd(tmp_path, ["switch:--on=on"]) == []
        assert _cmd(tmp_path, ["switch:--on=on"], {"on": True}) == ["--on"]

    @pytest.mark.parametrize("unset", ["", "   ", None])
    def test_opt_drops_flag_and_value_when_the_string_is_unset(self, tmp_path, unset):
        assert _cmd(tmp_path, ["opt:--e=str:e"], {"e": unset}) == []

    @pytest.mark.parametrize("zero", [0, 0.0, "0", "", None])
    def test_opt_drops_flag_and_value_when_the_number_is_zero(self, tmp_path, zero):
        assert _cmd(tmp_path, ["opt:--z=float:z"], {"z": zero}) == []

    def test_opt_reads_the_default_too(self, tmp_path):
        """An absent key means the param's default — empty here, so nothing."""
        assert _cmd(tmp_path, ["opt:--e=str:e", "opt:--z=float:z"]) == []

    def test_opt_formats_a_set_value_exactly_like_flag(self, tmp_path):
        for args in (["opt:--n=int:n"], ["opt:--x=float:x"], ["opt:--s=str:s"]):
            flag = [args[0].replace("opt:", "flag:", 1)]
            assert _cmd(tmp_path, args) == _cmd(tmp_path, flag)
        assert _cmd(tmp_path, ["opt:--e=str:e"], {"e": " tmt "}) == ["--e", "tmt"]
        assert _cmd(tmp_path, ["opt:--z=float:z"], {"z": 2}) == ["--z", "2.0"]

    def test_opt_is_neither_flag_nor_switch(self, tmp_path):
        """flag: always emits the pair, switch: emits the flag without a value."""
        assert _cmd(tmp_path, ["flag:--e=str:e"]) == ["--e", ""]
        assert _cmd(tmp_path, ["opt:--e=str:e"]) == []
        assert _cmd(tmp_path, ["switch:--s=s"]) == ["--s"]
        assert _cmd(tmp_path, ["opt:--s=str:s"]) == ["--s", "abc"]

    def test_extra_splits_with_shell_quoting(self, tmp_path):
        args = ["const:x", "extra:extra_cmdline"]
        assert _cmd(tmp_path, args) == ["x"]
        assert _cmd(tmp_path, args, {"extra_cmdline": "--a 'b c'"}) == ["x", "--a", "b c"]
        with pytest.raises(ParamError):
            _cmd(tmp_path, args, {"extra_cmdline": "--a 'b"})


class TestChain:
    def test_several_steps_are_a_plan_of_programs_not_a_shell_script(self, tmp_path):
        """`chain: bash` keeps its name, but no shell runs: each step is one
        argv, word for word — nothing to quote, nothing a shell could split."""
        cb = _cb(steps_=[{"args": ["binary", "const:it's", "const:a b"]},
                         {"args": ["binary", "const:report"]}], chain="bash")
        cmd = cb["build_command"]({"binary_path": "/opt/p p/bin"},
                                  _files(tmp_path, "r.pep.xml"), tmp_path)
        assert isinstance(cmd, stepplan.StepPlan)
        assert cmd.steps == (stepplan.Run(("/opt/p p/bin", "it's", "a b")),
                             stepplan.Run(("/opt/p p/bin", "report")))
        # The line shown to people is the old chain's text, quoted the same way.
        assert cmd.display() == "'/opt/p p/bin' 'it'\"'\"'s' 'a b' && '/opt/p p/bin' report"
        assert [shlex.split(s) for s in cmd.display().split(" && ")] == [
            ["/opt/p p/bin", "it's", "a b"], ["/opt/p p/bin", "report"]]

    def test_several_steps_without_a_chain_are_refused(self):
        with pytest.raises(DeclarationError, match="chain: bash"):
            _cb(steps_=[{"args": ["binary"]}, {"args": ["binary"]}])


class TestInputGroups:
    def test_a_missing_required_group_names_the_tool_and_the_suffix(self, tmp_path):
        with pytest.raises(InputError, match=r"demo requires .*\.pep\.xml"):
            _cmd(tmp_path, ["inputs:a"], names=("x.mzML",))

    def test_matching_is_by_lower_cased_suffix_or_name_fragment(self, tmp_path):
        files = _files(tmp_path, "X.PEP.XML", "my_FileList.txt", "other.tsv")
        cmd = _cb(["inputs:a"])["build_command"]({}, files, tmp_path)
        assert cmd == [str(files[0]), str(files[1])]


class TestPrepare:
    def test_actions_run_in_order_with_their_arguments(self, tmp_path, calls):
        """The actions are the plan's preparation, in order; building runs none."""
        rep = tmp_path / "rep"
        pep, m1, m2 = _files(tmp_path, "rep/r.pep.xml", "s1.mzML", "s2.mzML")
        out = tmp_path / "out"
        cb = _cb(["binary"], prepare=["init_workspace", {"seed_from": "a"}, {"stage": "b"}])
        plan = cb["build_command"]({"binary_path": "/p"}, (m1, pep, m2), out)
        init = stepplan.Run(("/p", "workspace", "--init", "--nocheck"), str(out), prepare=True)
        assert plan.steps == (
            init,                                           # init_workspace
            init, stepplan.SeedMeta(str(rep), str(out)),    # seed_from: a
            stepplan.Link(str(m1), str(out / m1.name)),     # stage: b
            stepplan.Link(str(m2), str(out / m2.name)),
            stepplan.Run(("/p",)),                          # the step
        )
        assert calls == []

    def test_nothing_is_prepared_when_a_required_input_is_missing(self, tmp_path, calls):
        cb = _cb(["binary"], prepare=["init_workspace"])
        with pytest.raises(InputError):
            cb["build_command"]({}, _files(tmp_path, "s.mzML"), tmp_path)
        assert calls == []


class TestLoadTimeRefusals:
    @pytest.mark.parametrize("args,match", [
        (["shell:rm -rf /"], "unknown piece"),
        (["{binary}"], "unknown piece"),
        ([3], "unknown piece"),
        (["input:zzz"], "undeclared input group"),
        (["flag:--n=long:n"], "flag:<flag>"),
        (["flag:--n"], "flag:<flag>"),
        (["opt:--n=long:n"], "opt:<flag>"),
        (["opt:--n"], "opt:<flag>"),
        (["switch:--on"], "switch:<flag>"),
        (["param:"], "names no param"),
        (["script:scripts/x.py"], "in-tree adapter"),
    ])
    def test_bad_pieces(self, args, match):
        with pytest.raises(DeclarationError, match=match):
            _cb(args)

    @pytest.mark.parametrize("kw,match", [
        ({"prepare": ["rm_rf"]}, "unknown prepare action"),
        ({"prepare": [{"stage": "zzz"}]}, "undeclared input group"),
        ({"prepare": [{"seed_from": "b"}]}, "required group"),
        ({"chain": "sh"}, "chain must be"),
        ({"groups": {"a": {"required": True}}}, "suffixes"),
    ])
    def test_bad_sections(self, kw, match):
        with pytest.raises(DeclarationError, match=match):
            _cb(["binary"], **kw)

    def test_unknown_keys(self):
        with pytest.raises(DeclarationError, match="unknown keys"):
            steps.build_callbacks(None, "demo", {"kind": "steps", "template": "x",
                                                 "steps": [{"args": ["binary"]}]})


class TestChecksEntrypoints:
    def _spec(self) -> ToolSpec:
        return ToolSpec(
            name="demo",  # type: ignore[arg-type]  # reason: synthetic test tool id
            default_binary="/opt/tool/bin",
            version="1.0",
            supported_input_extensions=(".pep.xml", ".mzML"),
            param_defs=SPEC.param_defs,
            expected_output_patterns=SPEC.expected_output_patterns,
            build_command=_cb(["binary"])["build_command"],
        )

    def test_validate_inputs(self, tmp_path):
        spec = self._spec()
        checks.validate_inputs(spec, _files(tmp_path, "r.pep.xml"), {})
        with pytest.raises(InputError, match="requires"):
            checks.validate_inputs(spec, _files(tmp_path, "s.mzML"), {})
        empty = tmp_path / "e.pep.xml"
        empty.write_text("")
        with pytest.raises(InputError, match="validation failed"):
            checks.validate_inputs(spec, (empty,), {})

    def test_parse_progress(self):
        spec = self._spec()
        snap = checks.parse_progress(spec, "  working  ", {}, "", 1.0)
        assert snap is not None and snap.message == "working" and snap.tool == "demo"
        assert checks.parse_progress(spec, "   ", {}, "", 1.0) is None
