"""Parameter echo for declared skill scripts, through the real bwrap execution path."""
import json
import shutil
import textwrap
from pathlib import Path

import pytest

from topdown_agent.agent.tools.bash_ops import run_sandboxed
from topdown_agent.runtime import skills
from topdown_agent.service import param_decls, sandbox

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap not installed"),
]

SEED_SCRIPTS = (Path(sandbox.DEPLOYMENT_ROOT) / "topdown_agent" / "skills"
                / "topdown-intact-mass-isoforms" / "scripts")

_SCRIPT = '''
import argparse
ap = argparse.ArgumentParser()
ap.add_argument("--charges", type=int, default=5)
ap.add_argument("--rt-window", type=float, nargs=2)
ap.add_argument("--jobs", type=int, default=1)
ap.add_argument("--genes", default="")
ap.add_argument("--flag", action="store_true")
a = ap.parse_args()
print("ran", a.charges)
'''


@pytest.fixture
def seed(tmp_path, monkeypatch):
    """Skills are read from the shipped dir only; point it at this test's tree."""
    monkeypatch.setattr(skills, "_DEFAULT_DIR", tmp_path / "skills")
    skills.reset_cache_for_tests()
    yield
    skills.reset_cache_for_tests()


def _skill(ws: Path, *, name="demo-skill", script="tool.py", meta_lines=None, body=_SCRIPT):
    meta_lines = meta_lines if meta_lines is not None else [
        f'  scripts.{script}.result-params: "--charges, --rt-window, --flag"',
        f'  scripts.{script}.context-dependent: "--genes"',
        f'  scripts.{script}.note: "the gene list changes every target"',
    ]
    d = ws / "skills" / name
    (d / "scripts").mkdir(parents=True)
    (d / "scripts" / script).write_text(textwrap.dedent(body))
    meta = "\n".join(meta_lines)
    (d / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: demo\nmetadata:\n  index-line: demo\n{meta}\n---\nbody\n")
    return d / "scripts" / script


async def _run(ws: Path, cmd: str) -> str:
    return await run_sandboxed(cmd, workspace=str(ws), timeout_s=120)


@pytest.mark.asyncio
async def test_non_default_declared_parameters_are_echoed(tmp_path, seed):
    script = _skill(tmp_path)
    out = await _run(tmp_path, f"python3 {script} --charges 3 --rt-window 20 45 --jobs 8")
    assert "[parameter echo] 2 parameters the tool declares as affecting its results differ from the default:" in out
    assert "  --charges = 3 (default: 5)" in out
    assert "  --rt-window = 20.0 45.0 (default: not set)" in out
    assert "--jobs" not in out  # not declared as affecting results
    assert "ran 3" in out and out.index("ran 3") < out.index("[parameter echo]")
    assert "[Command succeeded with exit code 0]" in out


@pytest.mark.asyncio
async def test_all_defaults_and_explicit_default_value_give_no_echo(tmp_path, seed):
    script = _skill(tmp_path)
    for cmd in (f"python3 {script}", f"python3 {script} --charges 5 --jobs 4"):
        out = await _run(tmp_path, cmd)
        assert "parameter echo" not in out
        assert "[Command succeeded with exit code 0]" in out


@pytest.mark.asyncio
async def test_context_dependent_parameter_rides_with_a_deviation_only(tmp_path, seed):
    script = _skill(tmp_path)
    out = await _run(tmp_path, f"python3 {script} --genes G1 --charges 3")
    assert "Also given: --genes (tool note: the gene list changes every target)" in out
    out = await _run(tmp_path, f"python3 {script} --genes G1")
    assert "parameter echo" not in out


@pytest.mark.asyncio
async def test_boolean_flag_and_length_cap(tmp_path, seed):
    script = _skill(tmp_path)
    out = await _run(tmp_path, f"python3 {script} --flag")
    assert "  --flag = true (default: false)" in out
    many = ",".join(f"--p{i}" for i in range(60))
    body = "import argparse\nap = argparse.ArgumentParser()\n" + "".join(
        f'ap.add_argument("--p{i}", type=int, default=0)\n' for i in range(60)) + "ap.parse_args()\n"
    script = _skill(tmp_path, name="wide", script="wide.py", body=body,
                    meta_lines=[f'  scripts.wide.py.result-params: "{many}"'])
    out = await _run(tmp_path, "python3 %s %s" % (script, " ".join(f"--p{i} 99999" for i in range(60))))
    block = out.split("[parameter echo] ", 1)[1].split("\n\n")[0].split("[Command")[0]
    assert len("[parameter echo] " + block.rstrip("\n")) <= 600
    assert " more" in block


@pytest.mark.asyncio
async def test_undeclared_script_output_is_unchanged(tmp_path, seed):
    script = _skill(tmp_path, name="other", script="other.py", meta_lines=[])
    out = await _run(tmp_path, f"python3 {script} --charges 3")
    assert out.startswith("ran 3\n")
    assert "parameter echo" not in out
    plain = tmp_path / "plain.py"
    plain.write_text(_SCRIPT)
    out = await _run(tmp_path, f"python3 {plain} --charges 3")
    assert "parameter echo" not in out


@pytest.mark.asyncio
async def test_failure_inside_the_echo_does_not_break_the_script(tmp_path, seed):
    body = _SCRIPT.replace("a = ap.parse_args()",
                           "ap.get_default = lambda *x: 1 / 0   # the echo asks the parser for defaults\na = ap.parse_args()")
    script = _skill(tmp_path, body=body)
    out = await _run(tmp_path, f"python3 {script} --charges 3")
    assert "ran 3" in out and "parameter echo" not in out
    assert "ZeroDivisionError" not in out
    assert "[Command succeeded with exit code 0]" in out


@pytest.mark.asyncio
async def test_bad_declaration_json_is_ignored_and_exit_code_kept(tmp_path):
    script = tmp_path / "t.py"
    script.write_text(_SCRIPT + "raise SystemExit(3)\n")
    out = await _run(tmp_path, f"TD_PARAM_DECLS='{{not json' python3 {script} --charges 3")
    assert "parameter echo" not in out and "Traceback" not in out
    assert "exit code 3" in out


@pytest.mark.asyncio
async def test_argparse_error_prints_no_echo(tmp_path, seed):
    script = _skill(tmp_path)
    out = await _run(tmp_path, f"python3 {script} --charges 3 --nope")
    assert "unrecognized arguments" in out and "parameter echo" not in out


@pytest.mark.asyncio
async def test_coexists_with_plot_check_and_other_sitecustomize(tmp_path, seed):
    pytest.importorskip("matplotlib")
    body = _SCRIPT + textwrap.dedent('''
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2)
        ax[0].plot([1, 2])
        fig.savefig("o.png")
    ''')
    script = _skill(tmp_path, body=body)
    site = tmp_path / "other"
    site.mkdir()
    (site / "sitecustomize.py").write_text("import builtins; builtins.CHAINED = 1\n")
    out = await _run(tmp_path, f"PYTHONPATH=$PYTHONPATH:{site} python3 {script} --charges 3")
    assert "[parameter echo]" in out and "[plot check]" in out
    assert "[Command succeeded with exit code 0]" in out
    out = await _run(tmp_path, f"PYTHONPATH=$PYTHONPATH:{site} python3 -c \"import builtins; print(builtins.CHAINED)\"")
    assert out.lstrip().startswith("1")


@pytest.mark.asyncio
async def test_shipped_targeted_eic_is_declared_and_echoes(tmp_path):
    """The real shipped script, called as in the failing runs (--charges 3 --rt-window 20 45)."""
    script = SEED_SCRIPTS / "targeted_eic.py"
    out = await _run(tmp_path, f"python3 {script} --mzml a.mzML --out o --summary s "
                               "--charges 3 --rt-window 20 45 --min-scans 2")
    assert "[parameter echo] 3 parameters" in out
    assert "  --charges = 3 (default: 5)" in out
    assert "  --rt-window = 20.0 45.0 (default: not set)" in out
    assert "  --min-scans = 2 (default: 6)" in out
    out = await _run(tmp_path, f"python3 {script} --mzml a.mzML --out o --summary s")
    assert "parameter echo" not in out


# ── declarations are per sandbox and read only (E20) ─────────────────────────

def test_same_script_declared_differently_by_two_skills_is_dropped(tmp_path, seed):
    _skill(tmp_path, name="one", meta_lines=['  scripts.tool.py.result-params: "--a"'])
    _skill(tmp_path, name="two", meta_lines=['  scripts.tool.py.result-params: "--b"'])
    assert "tool.py" not in json.loads(param_decls.declarations_json() or "{}")


@pytest.mark.asyncio
async def test_a_child_cannot_change_the_next_commands_declarations(tmp_path, seed):
    script = _skill(tmp_path)
    await _run(tmp_path, "export TD_PARAM_DECLS='{}'; python3 -c 'pass'")
    out = await _run(tmp_path, f"python3 {script} --charges 3")
    assert "[parameter echo]" in out
