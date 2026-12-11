"""The wine prefix is bound for a pack that runs wine, not only for an argv that names it.

Measured in a real integration round: a pack ran `default_binary: python3`
with a script that called `wine <engine>.exe`. The sandbox bound the wine
prefix only when a wine loader appeared in the argv it was given, which here
was the python one, so the only output was
`wine: chdir to /root/.wine : No such file or directory`. The prefix is now
bound when the pack declares `runtime: wine`, launches through wine, or hands
its program a `.exe`.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.helpers.user_pack import write_pack_from_legacy
from topdown_agent.service import seccomp as seccomp_mod
from topdown_agent.service import toolpacks, toolsandbox

pytestmark = pytest.mark.skipif(not toolsandbox.available(), reason="bubblewrap not installed")


def _binds(argv: list[str]) -> list[str]:
    return [argv[i + 1] for i, a in enumerate(argv) if a == "--ro-bind"]


@pytest.fixture
def prefix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    p = tmp_path / "bottle"
    (p / "drive_c").mkdir(parents=True)
    monkeypatch.setenv("WINEPREFIX", str(p))
    return p


def test_a_python_script_handed_an_exe_gets_the_prefix(tmp_path: Path, prefix: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    argv = toolsandbox.build_argv(
        ["/usr/bin/python3", "/pack/scripts/run.py", "/pack/bin/engine.exe", "in.mzML"],
        output_root=out, binary="/usr/bin/python3")
    assert str(prefix) in _binds(argv)
    assert argv[argv.index("WINEPREFIX") + 1] == str(prefix)


def test_cross_session_wine_prefix_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws_root = tmp_path / "threads"
    other = ws_root / "other-session" / "secret-wine-bottle"
    other.mkdir(parents=True)
    link = tmp_path / "bottle-link"
    link.symlink_to(other)
    monkeypatch.setenv("STUDIO_THREAD_WORKSPACE_ROOT", str(ws_root))
    monkeypatch.setenv("WINEPREFIX", str(link))
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(toolsandbox.ProgramLocationRefused) as exc:
        toolsandbox.build_argv(["wine", "/opt/x/t.exe"], output_root=out)
    assert "跨会话路径" in str(exc.value)
    assert "受保护或过宽" not in str(exc.value)
    assert "secret-wine-bottle" not in str(exc.value)


def test_valid_wine_prefix_outside_allowlist_and_workspace_remains_allowed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws_root = tmp_path / "threads"
    ws_root.mkdir()
    bottle = tmp_path / "shared-wine" / "bottle"
    bottle.mkdir(parents=True)
    monkeypatch.setenv("STUDIO_THREAD_WORKSPACE_ROOT", str(ws_root))
    monkeypatch.setenv("WINEPREFIX", str(bottle))
    out = tmp_path / "out"
    out.mkdir()
    argv = toolsandbox.build_argv(["wine", "/opt/x/t.exe"], output_root=out)
    assert str(bottle) in _binds(argv)


def test_a_declared_wine_runtime_gets_the_prefix(tmp_path: Path, prefix: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    argv = toolsandbox.build_argv(["/usr/bin/python3", "/pack/scripts/run.py"],
                                  output_root=out, binary="/usr/bin/python3", wine=True)
    assert str(prefix) in _binds(argv)


def test_a_plain_program_does_not_get_the_prefix(tmp_path: Path, prefix: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    argv = toolsandbox.build_argv(["/usr/bin/python3", "/pack/scripts/run.py", "x.mzML"],
                                  output_root=out, binary="/usr/bin/python3")
    assert str(prefix) not in _binds(argv)
    assert "WINEPREFIX" not in argv


@pytest.mark.parametrize("fields,expected", [
    ({"runtime": "wine", "default_binary": "python3"}, True),
    ({"launcher": "wine", "default_binary": "/p/bin/engine.exe"}, True),
    ({"launcher": "/usr/bin/wine-stable", "default_binary": "/p/x.exe"}, True),
    ({"default_binary": "wine"}, True),
    ({"default_binary": "/p/bin/Engine.EXE"}, True),
    ({"default_binary": "python3"}, False),
    ({"launcher": "java", "default_binary": "/p/t.jar"}, False),
])
def test_which_specs_run_wine(fields: dict, expected: bool) -> None:
    spec = SimpleNamespace(**{"runtime": "", "launcher": None, **fields})
    assert toolsandbox.wine_runtime(spec) is expected


_RUN_PY = """\
import subprocess, sys
r = subprocess.run(["wine", "cmd.exe", "/c", "echo", "WINE-MARKER"],
                   capture_output=True, text=True)
sys.stdout.write(r.stdout)
sys.stderr.write(r.stderr[-2000:])
open(sys.argv[1] + "/done.out", "w").write(r.stdout)
"""


@pytest.mark.skipif(shutil.which("wine") is None or not os.path.isfile("/usr/bin/python3"),
                    reason="needs wine and /usr/bin/python3 on this host")
def test_a_python_pack_that_calls_wine_runs_in_the_sandbox(tmp_path: Path) -> None:
    home_prefix = os.environ.get("WINEPREFIX") or os.path.join(os.environ.get("HOME", ""), ".wine")
    if not os.path.isdir(os.path.join(home_prefix, "drive_c")):
        pytest.skip("no initialised wine prefix on this host")
    manifest = {
        "schema_version": 1, "name": "py-wine", "version": "1", "label": "py-wine",
        "summary": "s", "family": ["utility"], "default_binary": "/usr/bin/python3",
        "runtime": "wine",
        "supported_input_extensions": [".txt"], "expected_output_patterns": ["*.out"],
        "params": [{"name": "threads", "type": "int", "default": 1, "primary": True,
                    "description": "t"}],
        "adapter": {"kind": "steps", "inputs": {"t": {"suffixes": [".txt"], "required": False}},
                    "steps": [{"args": ["binary", "script:scripts/run.py", "output_dir"]}]},
    }
    packs_root = tmp_path / "ws" / ".msryzen" / "toolpacks"
    d = write_pack_from_legacy(packs_root, manifest)
    tool_dir = d / "tools" / "py-wine"
    (tool_dir / "scripts").mkdir(parents=True)
    (tool_dir / "scripts" / "run.py").write_text(_RUN_PY)
    spec = toolpacks.load_unreviewed_suite(d, root=packs_root, origin="workspace")["py-wine"]
    out = tmp_path / "out"
    out.mkdir()
    cmd = spec.build_command({"binary_path": spec.default_binary}, (), out)
    argv = toolsandbox.build_argv(list(cmd), output_root=out, binary=spec.default_binary,
                                  extra_ro=(str(d),), pack_root=d,
                                  wine=toolsandbox.wine_runtime(spec))
    r = subprocess.run(argv, capture_output=True, text=True, timeout=180, cwd=out)
    assert "chdir to" not in r.stderr, r.stderr[-1500:]
    assert "WINE-MARKER" in r.stdout, (r.returncode, r.stderr[-1500:])
    assert (out / "done.out").read_text().strip() == "WINE-MARKER"


def test_unset_wineprefix_with_symlinked_home_wine_sets_resolved_env_and_binds_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_bottle = tmp_path / "opt" / "wine"
    (real_bottle / "drive_c").mkdir(parents=True)
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    (fake_home / ".wine").symlink_to(real_bottle)
    monkeypatch.delenv("WINEPREFIX", raising=False)
    monkeypatch.setenv("HOME", str(fake_home))
    out = tmp_path / "out"
    out.mkdir()
    argv = toolsandbox.build_argv(["wine", "/opt/x/t.exe"], output_root=out)
    detached = seccomp_mod.detach(argv)
    ro = [(detached[i + 1], detached[i + 2]) for i, tok in enumerate(detached) if tok == "--ro-bind"]
    setenv = {detached[i + 1]: detached[i + 2] for i, tok in enumerate(detached) if tok == "--setenv"}
    assert (str(real_bottle), str(real_bottle)) in ro
    assert setenv.get("WINEPREFIX") == str(real_bottle)


@pytest.mark.skipif(shutil.which("wine") is None, reason="needs wine on this host")
def test_wine_runs_in_sandbox_when_home_wine_is_symlink_and_wineprefix_unset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    host_prefix = os.environ.get("WINEPREFIX") or os.path.join(os.environ.get("HOME", ""), ".wine")
    if not os.path.isdir(os.path.join(host_prefix, "drive_c")):
        pytest.skip("no initialised wine prefix on this host")
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    (fake_home / ".wine").symlink_to(Path(host_prefix).resolve())
    monkeypatch.delenv("WINEPREFIX", raising=False)
    monkeypatch.setenv("HOME", str(fake_home))
    out = tmp_path / "out"
    out.mkdir()
    argv = toolsandbox.build_argv(
        ["wine", "cmd.exe", "/c", "echo", "WINE-SYMLINK-OK"], output_root=out, wine=True,
    )
    r = subprocess.run(argv, capture_output=True, text=True, timeout=180, cwd=out)
    assert "chdir to" not in r.stderr, r.stderr[-1500:]
    assert r.returncode == 0, r.stderr[-1500:]
    assert "WINE-SYMLINK-OK" in r.stdout, r.stdout + r.stderr
