"""Empty-axes notice for matplotlib saves, through the real bwrap execution path."""
import shutil
import subprocess
import sys
import textwrap

import pytest

from topdown_agent.agent.tools.bash_ops import run_sandboxed

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap not installed"),
]

_HEAD = "import matplotlib\nmatplotlib.use('Agg')\nimport matplotlib.pyplot as plt\n"


def _has_matplotlib() -> bool:
    py = shutil.which("python3")
    return bool(py) and subprocess.run([py, "-c", "import matplotlib"],
                                       capture_output=True).returncode == 0


needs_mpl = pytest.mark.skipif(not _has_matplotlib(), reason="matplotlib not installed")


async def _run(tmp_path, body: str, name="s.py") -> str:
    (tmp_path / name).write_text(_HEAD + textwrap.dedent(body))
    return await run_sandboxed(f"python3 {name}", workspace=str(tmp_path), timeout_s=120)


@needs_mpl
@pytest.mark.asyncio
async def test_empty_subplot_is_named(tmp_path):
    out = await _run(tmp_path, """
        fig, ax = plt.subplots(1, 2)
        ax[0].plot([1, 2], [3, 4])
        ax[1].set_title("Charge 21")
        fig.savefig("out.png")
        print("done")
    """)
    assert (tmp_path / "out.png").stat().st_size > 0
    assert "[plot check] out.png: subplot 2 (row 1, col 2) titled \"Charge 21\" drew no data" in out
    assert "subplot 1" not in out
    assert "[Command succeeded with exit code 0]" in out
    # the notice is the last line of the program output, after its own prints
    assert out.index("done") < out.index("[plot check]")


@needs_mpl
@pytest.mark.asyncio
async def test_all_panels_with_data_give_no_notice(tmp_path):
    out = await _run(tmp_path, """
        import numpy as np
        fig, ax = plt.subplots(2, 3)
        ax[0, 0].plot([1, 2]); ax[0, 1].scatter([1], [2]); ax[0, 2].bar([1], [2])
        ax[1, 0].imshow(np.zeros((2, 2))); ax[1, 1].fill_between([0, 1], [0, 1])
        ax[1, 2].vlines([1], 0, 1)
        fig.savefig("ok.png")
    """)
    assert "[plot check]" not in out
    assert "[Command succeeded with exit code 0]" in out


@needs_mpl
@pytest.mark.asyncio
async def test_axis_off_and_text_only_panels_give_no_notice(tmp_path):
    out = await _run(tmp_path, """
        fig, ax = plt.subplots(1, 3)
        ax[0].plot([1, 2]); ax[1].axis("off")
        ax[2].text(0.5, 0.5, "note")
        fig.savefig("t.png")
    """)
    assert "[plot check]" not in out


@needs_mpl
@pytest.mark.asyncio
async def test_a_legend_warning_stays_in_the_output(tmp_path):
    out = await _run(tmp_path, """
        fig, ax = plt.subplots(1, 2)
        ax[0].plot([1, 2])
        ax[1].legend()
        fig.savefig("w.png")
    """)
    assert "No artists with labels found to put in legend" in out


@pytest.mark.asyncio
async def test_script_without_matplotlib_is_untouched(tmp_path):
    (tmp_path / "p.py").write_text("print('hello')\nimport sys; sys.stderr.write('warn\\n')\n")
    out = await run_sandboxed("python3 p.py", workspace=str(tmp_path), timeout_s=60)
    assert "plot check" not in out
    assert out.startswith("hello\nwarn\n") or "hello" in out and "warn" in out
    assert "matplotlib" not in out


@needs_mpl
@pytest.mark.asyncio
async def test_failure_inside_the_check_does_not_break_the_script(tmp_path):
    out = await _run(tmp_path, """
        fig, ax = plt.subplots()
        ax.get_title = lambda *a, **k: 1 / 0   # the check asks an empty axes for its title
        fig.savefig("e.png")
        print("saved")
    """)
    assert (tmp_path / "e.png").stat().st_size > 0
    assert "saved" in out
    assert "[plot check]" not in out
    assert "ZeroDivisionError" not in out
    assert "[Command succeeded with exit code 0]" in out


@pytest.mark.asyncio
async def test_other_sitecustomize_is_still_run(tmp_path):
    """The hook shadows a site-wide sitecustomize on PYTHONPATH order; it must chain."""
    site = tmp_path / "other"
    site.mkdir()
    (site / "sitecustomize.py").write_text("import builtins; builtins.CHAINED = 1\n")
    out = await run_sandboxed(
        f"PYTHONPATH=$PYTHONPATH:{site} python3 -c \"import builtins; print(getattr(builtins, 'CHAINED', 0))\"",
        workspace=str(tmp_path), timeout_s=60)
    assert "\n1\n" in "\n" + out or out.lstrip().startswith("1")
