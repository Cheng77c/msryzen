"""P0-8: easypqp runs from an environment of its own, not the backend's.

easypqp 0.1.59's LowessIsoEstimator has no __sklearn_tags__; scikit-learn 1.9.1 (the backend's) raises on it
in `easypqp library` when rt_lowess_fraction = 0 (G0-3: l5/l5b). The fix is not in the backend's pins."""
from __future__ import annotations

import re
import subprocess
import tomllib
from pathlib import Path

import pytest
from packaging.version import Version

from topdown_agent.service.executors import script as wrapper_exec
from topdown_agent.service.service import ToolService
from topdown_agent.service.specs import TOOL_SPECS

REPO = Path(__file__).resolve().parents[2]
ENV_DIR = REPO / "deploy" / "easypqp-env"


def _lock_pins(text: str) -> dict[str, tuple[str, int]]:
    """name -> (version, number of hashes), from a `uv pip compile --generate-hashes` file."""
    pins: dict[str, tuple[str, int]] = {}
    for block in re.split(r"\n(?=[A-Za-z0-9])", text):
        m = re.match(r"([A-Za-z0-9._-]+)==(\S+)", block)
        if m:
            pins[m[1].lower()] = (m[2], block.count("--hash=sha256:"))
    return pins


def test_the_lock_pins_a_combination_easypqp_runs_on():
    pins = _lock_pins((ENV_DIR / "requirements.lock").read_text(encoding="utf-8"))
    assert pins["easypqp"][0] == "0.1.59"
    assert Version(pins["scikit-learn"][0]) < Version("1.8"), pins["scikit-learn"]
    assert Version(pins["pandas"][0]) < Version("3"), pins["pandas"]
    unhashed = [n for n, (_, h) in pins.items() if h == 0]
    assert not unhashed, f"pins without a hash: {unhashed}"


def test_the_lock_is_what_requirements_in_asks_for():
    asked = {m[1].lower(): m[2] for m in re.finditer(r"^([A-Za-z0-9._-]+)==(\S+)$",
             (ENV_DIR / "requirements.in").read_text(encoding="utf-8"), re.M)}
    pins = _lock_pins((ENV_DIR / "requirements.lock").read_text(encoding="utf-8"))
    assert asked and all(pins[n][0] == v for n, v in asked.items()), (asked, {n: pins.get(n) for n in asked})


def test_the_backend_lock_is_left_alone():
    backend = _lock_pins((REPO / "requirements.lock").read_text(encoding="utf-8"))
    assert backend["scikit-learn"][0] == "1.9.1" and backend["pandas"][0].startswith("3."), (
        "P0-8 must not pin the backend's pandas/scikit-learn back")


def test_linux_tool_service_points_easypqp_at_its_own_environment():
    cfg = tomllib.loads((REPO / "tool_service.toml").read_text(encoding="utf-8"))
    assert cfg["tools"]["easypqp"]["binary"] == "/opt/easypqp-env/bin/easypqp"
    resolved = ToolService.auto()._resolve_tool("easypqp")
    assert resolved.binary == "/opt/easypqp-env/bin/easypqp" and resolved.launcher is None


def _argv0s(tmp_path: Path, launcher: str | None) -> list[list[str]]:
    p = {n: d.default for n, d in TOOL_SPECS["easypqp"].param_defs.items() if d.default is not None}
    p["binary_path"] = "/x/easypqp_cli.py"
    if launcher:
        p["launcher_path"] = launcher
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    dry = wrapper_exec.dry_run(TOOL_SPECS["easypqp"], p, _inputs(tmp_path), out)
    return [list(step["run"]) for step in dry.steps if "run" in step]


def _inputs(tmp_path: Path) -> tuple[Path, ...]:
    src = tmp_path / "in"
    src.mkdir(exist_ok=True)
    paths = (src / "interact-a.pep.xml", src / "a.mzML", src / "psm.tsv")
    for path in paths:
        path.write_text("x\n", encoding="utf-8")
    return paths


def _easypqp_calls(argvs: list[list[str]], launcher: str | None) -> list[list[str]]:
    head = [launcher, "/x/easypqp_cli.py"] if launcher else ["/x/easypqp_cli.py"]
    return [a for a in argvs if a[: len(head)] == head]


@pytest.mark.parametrize("launcher", [None, "C:/b/python/python.exe"])
def test_the_launcher_goes_in_front_of_every_easypqp_call(tmp_path: Path, launcher):
    argvs = _argv0s(tmp_path, launcher)
    calls = _easypqp_calls(argvs, launcher)
    subs = [a[2 if launcher else 1] for a in calls]
    assert {"convert", "library"} <= set(subs), (subs, argvs)


# The real thing: the environment the image carries. Absent outside the image (CI on a laptop).
_ENV_PY = Path("/opt/easypqp-env/bin/python")
_PROBE = (
    "import sklearn, pandas;"
    "from sklearn.base import is_classifier;"
    "from easypqp.library import LowessIsoEstimator;"
    "is_classifier(LowessIsoEstimator(None));"
    "print(sklearn.__version__, pandas.__version__)"
)


@pytest.mark.skipif(not _ENV_PY.exists(), reason="not the image: /opt/easypqp-env is not there")
def test_easypqp_environment_in_the_image_runs_its_lowess_estimator():
    r = subprocess.run([str(_ENV_PY), "-c", _PROBE], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-800:]
    assert r.stdout.split()[0] == "1.7.2" and r.stdout.split()[1] == "2.3.3", r.stdout
