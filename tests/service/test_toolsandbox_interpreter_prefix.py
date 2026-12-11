"""A Python interpreter outside the system paths must find its own standard library.

Measured: a registered pack declared `default_binary: /opt/mamba/bin/python3`.
The sandbox bound only the directory holding that file, so inside it the
interpreter had no `lib/python3.12` and died before running a line:
`Fatal Python error: init_fs_encoding ... No module named 'encodings'`.
The pack had registered as "ok" because it had no example and nothing was run.

The fix binds the interpreter's prefix read-only — and only when the prefix is
an actual Python installation (a standard library or a venv marker), so a
directory that merely has a `bin/` next to a `lib/` is not handed over whole.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.helpers.user_pack import write_user_pack
from topdown_agent.service import seccomp as seccomp_mod
from topdown_agent.service import toolsandbox as T

needs_bwrap = pytest.mark.skipif(not T.available(), reason="bubblewrap not installed")


def _argv(command, out, **kw):
    return seccomp_mod.detach(T.build_argv(command, output_root=out, **kw))


def _ro_binds(argv):
    return [argv[i + 1] for i, a in enumerate(argv) if a == "--ro-bind"]


def _fake_prefix(root: Path, *, stdlib: bool = True, venv: bool = False) -> Path:
    exe = root / "bin" / "python3"
    exe.parent.mkdir(parents=True)
    exe.write_text("#!/bin/sh\n")
    lib = root / "lib" / "python3.12"
    (lib / "site-packages").mkdir(parents=True)
    if stdlib:
        (lib / "os.py").write_text("")
    if venv:
        (root / "pyvenv.cfg").write_text("home = /nowhere\n")
    return exe


def _outside_system(prefix: str) -> bool:
    return not any(prefix == p or prefix.startswith(p.rstrip("/") + "/")
                   for p in T._SYSTEM_RO if p != "/") and prefix != "/"


#: An interpreter whose standard library lives outside the system paths — the
#: shape that failed. The interpreter running these tests is one when it comes
#: from conda/mamba; on a host whose Python is the system one there is nothing
#: to reproduce, and the behavioural tests below say so instead of passing.
_BASE_PY = Path(sys.base_prefix) / "bin" / "python3"
needs_foreign_python = pytest.mark.skipif(
    not (_BASE_PY.exists() and _outside_system(os.path.realpath(sys.base_prefix))),
    reason="the test interpreter's standard library is under the system paths")


class TestWhatIsBound:

    def test_an_interpreter_prefix_with_a_standard_library_is_bound_read_only(self, tmp_path, monkeypatch):
        exe = _fake_prefix(tmp_path / "opt" / "pyenv")
        monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([str(exe.parent.parent)]))
        out = tmp_path / "out"
        out.mkdir()
        argv = _argv(["/usr/bin/prlimit", str(exe), "tool.py"], out, binary=str(exe))
        assert str(tmp_path / "opt" / "pyenv") in _ro_binds(argv)
        assert str(tmp_path / "opt" / "pyenv") not in [
            argv[i + 1] for i, a in enumerate(argv) if a == "--bind"]

    def test_a_venv_is_bound_with_the_installation_it_points_at(self, tmp_path, monkeypatch):
        base = _fake_prefix(tmp_path / "opt" / "base")
        venv_bin = tmp_path / "work" / "venv" / "bin"
        venv_bin.mkdir(parents=True)
        (tmp_path / "work" / "venv" / "pyvenv.cfg").write_text("home = x\n")
        (tmp_path / "work" / "venv" / "lib" / "python3.12" / "site-packages").mkdir(parents=True)
        (venv_bin / "python3").symlink_to(base)
        monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([str(venv_bin.parent), str(base.parent.parent)]))
        out = tmp_path / "out"
        out.mkdir()
        binds = _ro_binds(_argv([str(venv_bin / "python3")], out, binary=str(venv_bin / "python3")))
        assert str(tmp_path / "work" / "venv") in binds
        assert str(tmp_path / "opt" / "base") in binds

    def test_a_bin_lib_pair_without_a_standard_library_is_not_bound(self, tmp_path, monkeypatch):
        """`~/.local` has `bin/` and `lib/python3.X/site-packages` from `pip
        --user`, and other things beside them. That is not an interpreter
        prefix, and binding it would hand over the whole directory."""
        exe = _fake_prefix(tmp_path / "home" / ".local", stdlib=False)
        (tmp_path / "home" / ".local" / "share").mkdir()
        monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([str(tmp_path / "home" / ".local")]))
        out = tmp_path / "out"
        out.mkdir()
        binds = _ro_binds(_argv([str(exe)], out, binary=str(exe)))
        assert str(tmp_path / "home" / ".local") not in binds
        assert str(exe.parent) in binds          # the binary's own directory, as before

    def test_a_binary_not_in_a_bin_directory_binds_only_its_directory(self, tmp_path, monkeypatch):
        tool = tmp_path / "opt" / "tool"
        tool.mkdir(parents=True)
        (tool / "lib" / "python3.12").mkdir(parents=True)
        (tool / "lib" / "python3.12" / "os.py").write_text("")
        exe = tool / "python3"
        exe.write_text("#!/bin/sh\n")
        monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([str(tool)]))
        out = tmp_path / "out"
        out.mkdir()
        binds = _ro_binds(_argv([str(exe)], out, binary=str(exe)))
        assert binds.count(str(tool)) == 1

    def test_a_prefix_that_holds_home_is_not_bound(self, tmp_path, monkeypatch):
        home = tmp_path / "h"
        exe = _fake_prefix(home)
        monkeypatch.setenv("HOME", str(home))
        monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([str(exe.parent)]))
        out = tmp_path / "out"
        out.mkdir()
        assert str(home) not in _ro_binds(_argv([str(exe)], out, binary=str(exe)))

    def test_the_root_and_system_prefixes_add_nothing(self, tmp_path):
        out = tmp_path / "out"
        out.mkdir()
        for exe in ("/usr/bin/python3", "/bin/sh"):
            binds = _ro_binds(_argv([exe], out, binary=exe))
            assert "/" not in binds


@needs_bwrap
@needs_foreign_python
class TestAPythonScriptToolRuns:
    """A script-type pack, self-contained, run the way the runner runs it."""

    @pytest.fixture
    def pack(self, tmp_path):
        pack = write_user_pack(tmp_path / "ws" / ".msryzen" / "toolpacks", "pack", "1.0", tools={"pack": {}})
        (pack / "tool.py").write_text(
            "import encodings, json, sys, csv\n"
            "rows = list(csv.reader(open(sys.argv[1])))\n"
            "json.dump({'rows': len(rows)}, open(sys.argv[2], 'w'))\n"
            "print('TOOL_OK', len(rows))\n")
        data = tmp_path / "in.csv"
        data.write_text("a,b\n1,2\n3,4\n")
        out = tmp_path / "out"
        out.mkdir()
        return pack, data, out

    def _run(self, argv):
        r = subprocess.run(argv, capture_output=True, text=True, timeout=60)
        return r.returncode, r.stdout + r.stderr

    def test_the_script_runs_with_its_standard_library(self, pack):
        pack_dir, data, out = pack
        py = str(_BASE_PY)
        argv = T.build_argv([py, str(pack_dir / "tool.py"), str(data), str(out / "r.json")],
                            output_root=out, inputs=(data,), extra_ro=(str(pack_dir),),
                            binary=py, pack_root=pack_dir)
        rc, text = self._run(argv)
        assert "No module named 'encodings'" not in text, text[-600:]
        assert rc == 0 and "TOOL_OK 3" in text, text[-600:]
        assert (out / "r.json").read_text() == '{"rows": 3}'

    def test_the_prefix_is_read_only(self, pack):
        pack_dir, data, out = pack
        py = str(_BASE_PY)
        target = Path(sys.base_prefix) / "lib" / "sandbox-write-probe"
        rc, text = self._run(T.build_argv(
            [py, "-c", f"open({str(target)!r}, 'w').write('x')"],
            output_root=out, binary=py))
        assert rc != 0 and "Read-only file system" in text, text[-400:]
        assert not target.exists()

    def test_paths_beside_the_prefix_still_do_not_exist(self, pack, tmp_path):
        """The prefix is bound, not its parent, nor home, nor the repository."""
        pack_dir, data, out = pack
        py = str(_BASE_PY)
        beside = tmp_path / "beside.txt"
        beside.write_text("x")
        probes = [str(beside), str(Path(__file__).resolve()), os.path.expanduser("~/.config")]
        rc, text = self._run(T.build_argv(
            [py, "-c", "import json,os,sys; print(json.dumps([os.path.exists(p) for p in sys.argv[1:]]))",
             *probes],
            output_root=out, binary=py))
        assert rc == 0, text[-400:]
        assert json.loads(text.strip().splitlines()[-1]) == [False, False, False], probes


def _bind_sources(argv):
    return [argv[i + 1] for i, a in enumerate(argv) if a in ("--ro-bind", "--bind")]


def _refused():
    """The refusal type; absent before the location check existed (then the test is red)."""
    return T.ProgramLocationRefused


@pytest.fixture
def protected(tmp_path, monkeypatch):
    """A protected directory of our own, named through the deployment's own variable."""
    area = tmp_path / "protected-area"
    area.mkdir()
    (area / "MARK").write_text("V2-PROTECTED-MARK\n")
    monkeypatch.setenv("STUDIO_SANDBOX_DENY_READ_EXTRA", json.dumps([str(area)]))
    return area


def _exe(path: Path, text: str = "#!/bin/sh\necho started\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)
    return path


@pytest.mark.skipif(not Path("/bin").exists(), reason="no /bin")
class TestPathsAreResolvedBeforeAnyDecision:
    """Review rvV2 P0-1: the prefix was decided on the unresolved string while the
    standard-library check followed `..` and links, so `/tmp/../bin/python3` or a
    link to `/` put the host's root into the sandbox."""

    def test_a_dotdot_path_does_not_bind_the_root(self, tmp_path):
        dotdot = "/tmp/../bin/python3"
        if not Path(dotdot).exists():
            pytest.skip("no /bin/python3 on this host")
        out = tmp_path / "out"
        out.mkdir()
        argv = _argv([dotdot], out, binary=dotdot)
        assert all(os.path.realpath(s) != "/" for s in _bind_sources(argv)), _bind_sources(argv)

    def test_a_workspace_link_to_root_does_not_bind_the_root(self, tmp_path):
        ws = tmp_path / "ws"
        ws.mkdir()
        (ws / "r").symlink_to("/")
        binary = str(ws / "r" / "bin" / "python3")
        if not Path(binary).exists():
            pytest.skip("no /bin/python3 on this host")
        out = tmp_path / "out"
        out.mkdir()
        argv = _argv([binary], out, binary=binary)
        assert all(os.path.realpath(s) != "/" for s in _bind_sources(argv)), _bind_sources(argv)

    @needs_bwrap
    @pytest.mark.parametrize("shape", ["dotdot", "link"])
    def test_a_marker_outside_stays_invisible(self, tmp_path, shape):
        """The reviewer's two reproductions, reading only a marker placed here."""
        mark = tmp_path / "secret" / "MARK"
        mark.parent.mkdir()
        mark.write_text("x")
        if shape == "dotdot":
            binary = "/tmp/../bin/python3"
            seen_as = [str(mark)]
        else:
            (tmp_path / "ws").mkdir()
            (tmp_path / "ws" / "r").symlink_to("/")
            binary = str(tmp_path / "ws" / "r" / "bin" / "python3")
            seen_as = [str(mark), str(tmp_path / "ws" / "r") + str(mark)]
        if not Path(binary).exists():
            pytest.skip("no /bin/python3 on this host")
        out = tmp_path / "out"
        out.mkdir()
        argv = T.build_argv(["/bin/sh", "-c", 'for p; do [ -e "$p" ] && echo VISIBLE "$p"; done; echo DONE', "sh",
                             *seen_as], output_root=out, binary=binary)
        r = subprocess.run(argv, capture_output=True, text=True, timeout=60)
        assert "DONE" in r.stdout, r.stdout + r.stderr
        assert "VISIBLE" not in r.stdout, r.stdout


class TestProtectedAndOverlyWideLocations:
    """Review rvV2 P2-5: the binary's directory was bound whatever it was."""

    def test_a_program_inside_a_protected_directory_is_refused(self, tmp_path, protected):
        exe = _exe(protected / "bin" / "tool")
        out = tmp_path / "out"
        out.mkdir()
        with pytest.raises(_refused()) as info:
            T.build_argv([str(exe)], output_root=out, binary=str(exe))
        assert "protected directory" in str(info.value)
        assert "V2-PROTECTED-MARK" not in str(info.value)

    def test_a_directory_that_contains_a_protected_one_is_refused(self, tmp_path, monkeypatch):
        area = tmp_path / "area"
        exe = _exe(area / "bin" / "tool")
        (area / "bin" / "keys").mkdir()
        monkeypatch.setenv("STUDIO_SANDBOX_DENY_READ_EXTRA", json.dumps([str(area / "bin" / "keys")]))
        out = tmp_path / "out"
        out.mkdir()
        with pytest.raises(_refused()):
            T.build_argv([str(exe)], output_root=out, binary=str(exe))

    def test_a_link_into_a_protected_directory_is_refused(self, tmp_path, protected):
        real = _exe(protected / "bin" / "tool")
        link = tmp_path / "pack" / "tool"
        link.parent.mkdir()
        link.symlink_to(real)
        out = tmp_path / "out"
        out.mkdir()
        with pytest.raises(_refused()):
            T.build_argv([str(link)], output_root=out, binary=str(link))

    def test_an_interpreter_prefix_holding_a_protected_directory_is_refused(self, tmp_path, monkeypatch):
        exe = _fake_prefix(tmp_path / "opt" / "pyenv")
        (tmp_path / "opt" / "pyenv" / "secrets").mkdir()
        monkeypatch.setenv("STUDIO_SANDBOX_DENY_READ_EXTRA", json.dumps([str(tmp_path / "opt" / "pyenv" / "secrets")]))
        out = tmp_path / "out"
        out.mkdir()
        with pytest.raises(_refused()):
            T.build_argv([str(exe)], output_root=out, binary=str(exe))

    def test_a_program_directly_in_a_top_level_directory_is_refused(self, tmp_path, monkeypatch):
        # Nothing protected, so only the width rule can refuse it.
        monkeypatch.setattr(T, "_protected", lambda: [])
        exe = _exe(Path(f"/tmp/v2-wide-probe-{os.getpid()}"))
        try:
            out = tmp_path / "out"
            out.mkdir()
            with pytest.raises(_refused()) as info:
                T.build_argv([str(exe)], output_root=out, binary=str(exe))
            assert "too wide" in str(info.value)
        finally:
            exe.unlink()

    def test_ordinary_locations_are_unaffected(self, tmp_path):
        out = tmp_path / "out"
        out.mkdir()
        for exe in ("/usr/bin/java", "/usr/bin/wine", str(_BASE_PY), "/bin/true"):
            if Path(exe).exists():
                T.build_argv([exe], output_root=out, binary=exe)      # does not raise

    def test_venv_with_outside_base_interpreter_is_refused(self, tmp_path, monkeypatch):
        base = _fake_prefix(tmp_path / "outside" / "base")
        venv_bin = tmp_path / "work" / "venv" / "bin"
        venv_bin.mkdir(parents=True)
        (tmp_path / "work" / "venv" / "pyvenv.cfg").write_text("home = x\n")
        (tmp_path / "work" / "venv" / "lib" / "python3.12" / "site-packages").mkdir(parents=True)
        link = venv_bin / "python3"
        link.symlink_to(base)
        monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([str(venv_bin)]))
        out = tmp_path / "out"
        out.mkdir()
        with pytest.raises(_refused()):
            T.build_argv([str(link)], output_root=out, binary=str(link))

    def test_venv_outside_allowlist_even_linking_base_python_is_refused(self, tmp_path):
        if not _BASE_PY.exists():
            pytest.skip("no base python on this host")
        venv_bin = tmp_path / "work" / "venv" / "bin"
        venv_bin.mkdir(parents=True)
        (tmp_path / "work" / "venv" / "pyvenv.cfg").write_text("home = x\n")
        (tmp_path / "work" / "venv" / "lib" / "python3.12" / "site-packages").mkdir(parents=True)
        link = venv_bin / "python3"
        link.symlink_to(_BASE_PY)
        out = tmp_path / "out"
        out.mkdir()
        with pytest.raises(_refused()):
            T.build_argv([str(link)], output_root=out, binary=str(link))

    def test_venv_with_allowed_pack_root_and_backend_base_is_allowed(self, tmp_path):
        if not _BASE_PY.exists():
            pytest.skip("no base python on this host")
        pack = write_user_pack(tmp_path / "ws" / ".msryzen" / "toolpacks", "pack", "1.0", tools={"pack": {}})
        venv_bin = pack / "venv" / "bin"
        venv_bin.mkdir(parents=True)
        (pack / "venv" / "pyvenv.cfg").write_text("home = x\n")
        (pack / "venv" / "lib" / "python3.12" / "site-packages").mkdir(parents=True)
        link = venv_bin / "python3"
        link.symlink_to(_BASE_PY)
        out = tmp_path / "out"
        out.mkdir()
        binds = _ro_binds(T.build_argv([str(link)], output_root=out, binary=str(link), pack_root=pack))
        assert str(pack / "venv") in binds
        assert str(os.path.realpath(sys.base_prefix)) in binds
