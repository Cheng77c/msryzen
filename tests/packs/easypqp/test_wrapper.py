"""EasyPQP wrapper, preview, refusal, and no-follow I/O tests.

Ported from tests/service/tooldefs/test_easypqp_hooks.py to exercise the
public wrapper entrypoints (ToolSpec, wrapper dry-run, preview, script_io).
"""
from __future__ import annotations

import copy
import json
import runpy
import sys
from pathlib import Path

import pytest

from topdown_agent.service import hookkit, toolsandbox
from topdown_agent.service.executors import script as wrapper_exec
from topdown_agent.service.executors import script_support
from topdown_agent.service.models import InputError, ParamError
from topdown_agent.service.specs import TOOL_SPECS

_TWO_RUNS = (
    "interact-runA_rank1.pep.xml",
    "interact-runA_rank2.pep.xml",
    "interact-runB.pep.xml",
    "runA.mzML",
    "runB_calibrated.mzML",
    "psm.tsv",
)


def _params(**overrides: object) -> dict[str, object]:
    params = {
        name: pd.default
        for name, pd in TOOL_SPECS["easypqp"].param_defs.items()
        if pd.default is not None
    }
    params.update(overrides)
    return params


def _inputs(src: Path, names: tuple[str, ...]) -> tuple[Path, ...]:
    src.mkdir(exist_ok=True)
    for name in names:
        (src / name).write_text("x\n", encoding="utf-8")
    return tuple(src / name for name in names)


def _tree(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def _value(argv: list[str], flag: str) -> str:
    return argv[argv.index(flag) + 1]


def test_easypqp_is_wrapper_with_declared_programs_and_no_hooks() -> None:
    spec = TOOL_SPECS["easypqp"]
    assert toolsandbox.is_wrapper_pack(spec)
    assert spec.pack is not None
    assert spec.pack.meta["run"]["programs"] == ["convert", "library"]
    assert not spec.pack.meta.get("hooks")
    assert not (spec.pack.tool_dir / "hooks.py").exists()


def test_each_mzml_gets_its_own_convert_step_fed_the_pepxmls_paired_by_run_name(tmp_path: Path) -> None:
    src = tmp_path / "src"
    dry = wrapper_exec.dry_run(TOOL_SPECS["easypqp"], _params(), _inputs(src, _TWO_RUNS), tmp_path / "out")
    assert dry.kind == "plan"
    assert dry.steps[0] == {"mkdir": str(tmp_path / "out" / "pickles")}
    converts = [list(s["run"]) for s in dry.steps[1:] if "run" in s and "convert" in s["run"]]
    assert [_value(a, "--spectra") for a in converts] == [
        str(src / "runA.mzML"),
        str(src / "runB_calibrated.mzML"),
    ]
    rank_family = [str(src / "interact-runA_rank1.pep.xml"), str(src / "interact-runA_rank2.pep.xml")]
    assert _value(converts[0], "--pepxml") == repr(rank_family)
    assert _value(converts[1], "--pepxml") == str(src / "interact-runB.pep.xml")
    assert len(dry.steps) == 1 + len(converts) + 2


def test_mzml_without_a_pepxml_of_its_run_is_refused(tmp_path: Path) -> None:
    names = ("interact-runA.pep.xml", "interact-runB.pep.xml", "runC.mzML", "psm.tsv")
    with pytest.raises(InputError) as exc:
        wrapper_exec.dry_run(TOOL_SPECS["easypqp"], _params(), _inputs(tmp_path / "src", names), tmp_path / "out")
    assert str(exc.value) == (
        "easypqp: no pepXML matches spectra file 'runC.mzML' — got "
        "['interact-runA.pep.xml', 'interact-runB.pep.xml']. "
        "Every mzML needs its own interact-<run>[_rank<N>].pep.xml."
    )


def test_list_params_are_passed_as_python_list_literals(tmp_path: Path) -> None:
    names = ("interact.pep.xml", "run.mzML", "psm.tsv")
    dry = wrapper_exec.dry_run(
        TOOL_SPECS["easypqp"],
        _params(fragment_types=("b", "y", "c"), fragment_charges=("1", "2")),
        _inputs(tmp_path / "src", names),
        tmp_path / "out",
    )
    convert = list(dry.steps[1]["run"])
    assert _value(convert, "--fragment_types") == "['b', 'y', 'c']"
    assert _value(convert, "--fragment_charges") == "[1, 2]"


@pytest.mark.parametrize("with_peptide", [True, False])
def test_peptide_tsv_is_passed_only_when_it_sits_beside_psm_tsv(tmp_path: Path, with_peptide: bool) -> None:
    names = ("interact.pep.xml", "run.mzML", "psm.tsv")
    inputs = _inputs(tmp_path / "src", names)
    if with_peptide:
        (tmp_path / "src" / "peptide.tsv").write_text("x\n", encoding="utf-8")
    dry = wrapper_exec.dry_run(TOOL_SPECS["easypqp"], _params(), inputs, tmp_path / "out")
    library = list(dry.steps[-2]["run"])
    assert ("--peptidetsv" in library) is with_peptide


def test_preview_writes_nothing_and_names_context_file(tmp_path: Path) -> None:
    out = tmp_path / "out"
    with hookkit.preview():
        cmd = TOOL_SPECS["easypqp"].build_command(_params(), _inputs(tmp_path / "src", _TWO_RUNS), out)
    assert cmd[-2:] == ["--context", str(out / ".msryzen-wrapper-context.json")]
    assert not out.exists()


def test_dry_run_leaves_params_untouched_and_writes_nothing_outside_output_dir(tmp_path: Path) -> None:
    params = _params()
    before = copy.deepcopy(params)
    inputs = _inputs(tmp_path / "src", _TWO_RUNS)
    outside = _tree(tmp_path)
    wrapper_exec.dry_run(TOOL_SPECS["easypqp"], params, inputs, tmp_path / "out")
    assert params == before
    assert {k: v for k, v in _tree(tmp_path).items() if not k.startswith("out/")} == outside


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"labile_mods": "xglyc"}, "labile_mods must be one of oglyc/nglyc/nglyc+, got 'xglyc'"),
        ({"pi0_lambda": "0.4 0"}, "pi0_lambda needs three values (<START> <END> <STEPS>), got '0.4 0'"),
    ],
)
def test_wrapper_param_refusals_report_exact_param_error(
    tmp_path: Path,
    overrides: dict[str, object],
    expected: str,
) -> None:
    inputs = _inputs(tmp_path / "src", ("interact.pep.xml", "run.mzML", "psm.tsv"))
    with pytest.raises(ParamError) as exc:
        wrapper_exec.dry_run(TOOL_SPECS["easypqp"], _params(**overrides), inputs, tmp_path / "out")
    assert str(exc.value) == expected


def test_wrapper_refuses_symlinked_pickles_dir_on_real_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(script_support.script_io_dir()))
    inputs = _inputs(tmp_path / "src", ("interact.pep.xml", "run.mzML", "psm.tsv"))
    out = tmp_path / "out"
    out.mkdir()
    victim = tmp_path / "victim"
    victim.mkdir()
    (out / "pickles").symlink_to(victim)
    ctx = tmp_path / "ctx.json"
    ctx.write_text(
        json.dumps({
            "params": _params(),
            "all_inputs": [str(p) for p in inputs],
            "output_dir": str(out),
            "binary": "true",
            "launcher": None,
        }),
        encoding="utf-8",
    )
    script = TOOL_SPECS["easypqp"].pack.tool_dir / "scripts" / "run.py"
    assert script.is_file()
    with pytest.raises(OSError, match="symlink"):
        runpy.run_path(str(script))["main"](["--context", str(ctx)])


def test_wrapper_executes_all_steps_in_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(script_support.script_io_dir()))
    inputs = _inputs(tmp_path / "src", ("interact.pep.xml", "run.mzML", "psm.tsv"))
    out = tmp_path / "out"
    out.mkdir()
    log = tmp_path / "calls.jsonl"
    fake_bin = tmp_path / "fake-easypqp.py"
    fake_bin.write_text(
        f"#!{sys.executable}\n"
        "import json, pathlib, sys\n"
        f"with open({str(log)!r}, 'a', encoding='utf-8') as fh:\n"
        "    fh.write(json.dumps(sys.argv[1:]) + '\\n')\n",
        encoding="utf-8",
    )
    fake_bin.chmod(0o755)
    ctx = tmp_path / "ctx.json"
    ctx.write_text(
        json.dumps({
            "params": _params(),
            "all_inputs": [str(p) for p in inputs],
            "output_dir": str(out),
            "binary": str(fake_bin),
            "launcher": sys.executable,
        }),
        encoding="utf-8",
    )
    script = TOOL_SPECS["easypqp"].pack.tool_dir / "scripts" / "run.py"
    rc = runpy.run_path(str(script))["main"](["--context", str(ctx)])
    # Export step fails cleanly because fake easypqp did not write openswath TSV;
    # convert and library steps must have run after pickles dir was created.
    assert rc != 0
    assert (out / "pickles").is_dir()
    recorded = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert [row[0] for row in recorded] == ["convert", "library"]


@pytest.mark.parametrize(
    "bad_params",
    [
        {"min_peptides": "not-an-int"},
        {"precision_digits": "not-an-int"},
        {"rt_psm_fdr_threshold": "not-a-float"},
        {"fragment_charges": ["bad"]},
    ],
)
def test_invalid_numeric_params_refuse_as_param_error(tmp_path: Path, bad_params: dict[str, object]) -> None:
    spec = TOOL_SPECS["easypqp"]
    inputs = _inputs(tmp_path / "in", ("interact-a.pep.xml", "a.mzML", "psm.tsv"))
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(ParamError):
        wrapper_exec.dry_run(spec, _params(**bad_params), inputs, out)
