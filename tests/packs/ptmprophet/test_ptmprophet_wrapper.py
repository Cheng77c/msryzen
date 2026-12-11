"""ptmprophet wrapper behavior: pepXML base_name localization, spectra linking,
multi-pepXML fan-out, preview purity, and stdlib-only isolation.
"""
from __future__ import annotations

import ast
import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from topdown_agent.service import hookkit
from topdown_agent.service.executors.script import dry_run
from topdown_agent.service.models import InputError, ParamError
from topdown_agent.service.specs import TOOL_SPECS

FORBIDDEN_IMPORTS = (
    "topdown_agent",
)


def _params(**overrides: object) -> dict:
    params = {
        name: pd.default
        for name, pd in TOOL_SPECS["ptmprophet"].param_defs.items()
        if pd.default is not None
    }
    params.update(overrides)
    return params


def _pepxml(path: Path, base_name: str) -> Path:
    path.write_text(
        f'<msms_pipeline_analysis><msms_run_summary base_name="{base_name}">'
        "</msms_run_summary></msms_pipeline_analysis>\n",
        encoding="utf-8",
    )
    return path


def _inputs(src: Path, *names: str) -> tuple[Path, ...]:
    src.mkdir()
    mzml = src / "run1.mzML"
    mzml.write_text("<mzML/>", encoding="utf-8")
    peps = [_pepxml(src / n, "/data/raw/run1") for n in names or ("interact.pep.xml",)]
    return (*peps, mzml)


def _tree(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def _out(tmp_path: Path) -> Path:
    out = tmp_path / "out"
    out.mkdir()
    return out


def test_pepxml_copy_points_base_name_at_the_node_directory(tmp_path: Path) -> None:
    out = _out(tmp_path)
    res = dry_run(TOOL_SPECS["ptmprophet"], _params(), _inputs(tmp_path / "src"), out)
    assert f'base_name="{out / "run1"}"' in (out / "interact.pep.xml").read_text(encoding="utf-8")
    assert 'base_name="/data/raw/run1"' in (tmp_path / "src" / "interact.pep.xml").read_text(encoding="utf-8")
    assert list(res.inner_argv[-2:]) == [str(out / "interact.pep.xml"), str(out / "interact.mod.pep.xml")]


def test_spectra_are_linked_into_the_node_directory(tmp_path: Path) -> None:
    out = _out(tmp_path)
    dry_run(TOOL_SPECS["ptmprophet"], _params(), _inputs(tmp_path / "src"), out)
    assert (out / "run1.mzML").samefile(tmp_path / "src" / "run1.mzML")


def test_a_different_file_under_the_spectrum_name_is_refused(tmp_path: Path) -> None:
    out = _out(tmp_path)
    (out / "run1.mzML").write_text("<other/>", encoding="utf-8")
    with pytest.raises(InputError) as exc:
        dry_run(TOOL_SPECS["ptmprophet"], _params(), _inputs(tmp_path / "src"), out)
    assert type(exc.value) is InputError
    assert str(exc.value) == "ptmprophet: 'run1.mzML' already exists in the step directory and is a different file"


def test_two_pepxmls_with_one_file_name_are_an_input_error(tmp_path: Path) -> None:
    out = _out(tmp_path)
    first = _inputs(tmp_path / "a")
    second = _inputs(tmp_path / "b")
    with pytest.raises(InputError) as exc:
        dry_run(TOOL_SPECS["ptmprophet"], _params(), (first[0], second[0]), out)
    assert type(exc.value) is InputError
    assert str(exc.value) == "ptmprophet got two pepXML inputs with the same file name"


def test_unparsable_extra_cmdline_is_a_param_error(tmp_path: Path) -> None:
    out = _out(tmp_path)
    with pytest.raises(ParamError) as exc:
        dry_run(TOOL_SPECS["ptmprophet"], _params(extra_cmdline="MINO='2"), _inputs(tmp_path / "src"), out)
    assert type(exc.value) is ParamError
    assert str(exc.value) == "extra_cmdline is not shell-parsable: No closing quotation"


@pytest.mark.parametrize(("param", "message"), [
    ("em", "int() argument must be a string, a bytes-like object or a real number, not 'NoneType'"),
    ("minprob", "float() argument must be a string or a real number, not 'NoneType'"),
])
def test_a_null_numeric_param_is_a_param_error(tmp_path: Path, param: str, message: str) -> None:
    out = _out(tmp_path)
    with pytest.raises(ParamError) as exc:
        dry_run(TOOL_SPECS["ptmprophet"], _params(**{param: None}), _inputs(tmp_path / "src"), out)
    assert type(exc.value) is ParamError
    assert str(exc.value) == message


def test_several_pepxmls_fan_out_to_one_step_each(tmp_path: Path) -> None:
    out = _out(tmp_path)
    names = ("interact-run1_rank2.pep.xml", "interact-run1_rank1.pep.xml")
    res = dry_run(TOOL_SPECS["ptmprophet"], _params(), _inputs(tmp_path / "src", *names), out)
    assert res.kind == "plan"
    tails = [list(s["run"][-2:]) for s in res.steps]
    assert tails == [
        [str(out / f"interact-run1_rank{n}.pep.xml"), str(out / f"interact-run1_rank{n}.mod.pep.xml")]
        for n in (1, 2)
    ]
    assert len({tuple(s["run"][:-2]) for s in res.steps}) == 1


def test_preview_writes_nothing(tmp_path: Path) -> None:
    out = _out(tmp_path)
    with hookkit.preview():
        argv = TOOL_SPECS["ptmprophet"].build_command(_params(), _inputs(tmp_path / "src"), out)
    assert list(out.iterdir()) == []
    assert argv[1].endswith("run.py")


def test_build_leaves_params_untouched_and_writes_only_in_output_dir(tmp_path: Path) -> None:
    params = _params()
    before = copy.deepcopy(params)
    out = _out(tmp_path)
    inputs = _inputs(tmp_path / "src")
    outside = _tree(tmp_path)
    dry_run(TOOL_SPECS["ptmprophet"], params, inputs, out)
    assert params == before
    assert {k: v for k, v in _tree(tmp_path).items() if not k.startswith("out/")} == outside


def test_wrapper_script_runs_each_pepxml_and_stops_on_failure(tmp_path: Path) -> None:
    out = _out(tmp_path)
    log = tmp_path / "calls.jsonl"
    fake_bin = tmp_path / "fake_ptmprophet.py"
    fake_bin.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        f"with open({str(log)!r}, 'a', encoding='utf-8') as fh:\n"
        "    fh.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "if 'rank2' in sys.argv[-2]:\n"
        "    sys.exit(7)\n",
        encoding="utf-8",
    )
    fake_bin.chmod(0o755)
    names = ("interact-r1_rank1.pep.xml", "interact-r1_rank2.pep.xml", "interact-r1_rank3.pep.xml")
    import os

    from topdown_agent.service.executors import script_support

    argv = TOOL_SPECS["ptmprophet"].build_command(
        _params(binary_path=str(fake_bin)), _inputs(tmp_path / "src", *names), out,
    )
    proc = subprocess.run(
        argv, cwd=str(out), env=script_support.wrapper_script_env(os.environ),
        check=False, capture_output=True, text=True,
    )
    assert proc.returncode == 7
    recorded = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert [Path(call[-2]).name for call in recorded] == [
        "interact-r1_rank1.pep.xml",
        "interact-r1_rank2.pep.xml",
    ]


def test_wrapper_script_imports_no_platform_modules() -> None:
    pack = TOOL_SPECS["ptmprophet"].pack
    assert pack is not None
    script = pack.tool_dir / "run.py"
    tree = ast.parse(script.read_text(encoding="utf-8"))
    imported = [
        f"{n.module}.{a.name}" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names
    ]
    imported += [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    assert [m for m in imported if m.startswith(FORBIDDEN_IMPORTS)] == []
    assert sys.executable
