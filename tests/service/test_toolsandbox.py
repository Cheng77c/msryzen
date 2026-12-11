"""The tool process is a program we did not write.

The declarative adapter stops a customer from shipping Python, but the thing
they are integrating IS a binary, and it runs. Until it was wrapped it ran with
`os.environ.copy()` and the ambient filesystem — the deployment's credentials,
the repository, every other customer's data, and the network, with resource
limits as the only boundary.

These tests are mostly about the ways the wrapper could be *present but not
working*, because that is the failure that looks like success: a `bwrap` prefix
on the argv proves nothing about what the process could actually reach. So the
behavioural class below runs real processes and reads what they could see.
"""
from __future__ import annotations

import dataclasses
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

from tests.helpers.user_pack import write_pack_from_legacy, write_user_pack
from topdown_agent.service import netproxy as netproxy_mod
from topdown_agent.service import seccomp as seccomp_mod
from topdown_agent.service import toolsandbox as T
from topdown_agent.service.packs import loader as pack_loader
from topdown_agent.service.sandbox import SandboxConfigError
from topdown_agent.service.specs import TOOL_SPECS

needs_bwrap = pytest.mark.skipif(not T.available(), reason="bubblewrap not installed")


@pytest.fixture
def socket_path(tmp_path_factory):
    """A live Unix socket — `proxy_socket()` refuses anything that is not one."""
    import socket as _socket

    path = tmp_path_factory.mktemp("netproxy") / "net.sock"
    server = _socket.socket(_socket.AF_UNIX, _socket.SOCK_STREAM)
    server.bind(str(path))
    server.listen(1)
    yield path
    server.close()


def _argv(command, out, **kw):
    """The bwrap argv, with the seccomp preamble (if any) stripped off."""
    return seccomp_mod.detach(T.build_argv(command, output_root=out, **kw))


class TestRouting:
    """Who gets isolated. The answer must not depend on the package's own say-so."""

    def test_an_in_tree_tool_is_not_sandboxed(self):
        """Thirty tools already run this way; changing that is a behaviour change."""
        want, why = T.should_sandbox("toppic")
        assert want is False and "builtin" in why

    def test_a_user_pack_is_sandboxed(self):
        want, why = T.should_sandbox(dataclasses.replace(TOOL_SPECS["sage"], origin="user"))
        assert want is True and "not part of this deployment" in why

    def test_a_name_with_no_toolpack_reads_as_in_tree(self):
        """Not a gap: `should_sandbox` is only ever called with `spec.name` from
        the registry, so a name that has no toolpack directory is by definition
        declared in specs.py. There is no third case to fail towards."""
        assert T.should_sandbox("no-such-toolpack-directory") == (False, "builtin tool")

    def test_the_deployment_switch_turns_it_off(self, monkeypatch):
        monkeypatch.setenv(T.ENV_DISABLE, "1")
        want, why = T.should_sandbox("sage")
        assert want is False and T.ENV_DISABLE in why


class TestFailClosed:
    def test_a_missing_bwrap_refuses_rather_than_running_bare(self, monkeypatch, tmp_path):
        """The tempting fallback — "isolation unavailable, run it anyway" — is
        precisely how an untrusted binary ends up with the service's reach."""
        monkeypatch.setattr(T.shutil, "which", lambda _n: None)
        with pytest.raises(T.SandboxUnavailable):
            _argv(["/bin/true"], tmp_path)


class TestArgv:
    def test_network_is_off_by_default(self, tmp_path):
        assert "--unshare-net" in _argv(["/bin/true"], tmp_path)

    def test_the_namespace_is_never_shared_with_the_host(self, tmp_path, monkeypatch,
                                                         socket_path):
        """Even a bridged tool keeps an empty namespace. The old switch dropped
        --unshare-net, which put the host's loopback — the agent server,
        Postgres, viewer-TD — inside a customer's binary."""
        monkeypatch.setenv(T.ENV_ALLOW_NETWORK, "1")
        monkeypatch.setenv(netproxy_mod.ENV_PROXY_SOCKET, str(socket_path))
        assert "--unshare-net" in _argv(["/bin/true"], tmp_path)

    def test_a_bridged_tool_gets_the_socket_the_forwarder_and_the_env(
            self, tmp_path, monkeypatch, socket_path):
        monkeypatch.setenv(netproxy_mod.ENV_PROXY_SOCKET, str(socket_path))
        argv = _argv(["/bin/true"], tmp_path, allow_network=True)
        binds = [(argv[i + 1], argv[i + 2]) for i, a in enumerate(argv) if a == "--bind"]
        assert (str(socket_path), netproxy_mod.SANDBOX_SOCKET) in binds
        values = {argv[i + 1]: argv[i + 2]
                  for i, a in enumerate(argv) if a == "--setenv"}
        assert values["HTTP_PROXY"] == f"http://127.0.0.1:{netproxy_mod.proxy_port()}"
        # The tool's argv is not a shell, so one is inserted to start the
        # forwarder; `exec "$@"` hands the PID straight back to the tool.
        assert argv[argv.index("--") + 1] == "/bin/sh"
        assert argv[-1] == "/bin/true"

    def test_a_tool_that_did_not_ask_is_not_bridged(self, tmp_path, monkeypatch,
                                                    socket_path):
        """The deployment switch can withhold network, never grant it: the
        runner passes the tool spec's own flag."""
        monkeypatch.setenv(T.ENV_ALLOW_NETWORK, "1")
        monkeypatch.setenv(netproxy_mod.ENV_PROXY_SOCKET, str(socket_path))
        argv = _argv(["/bin/true"], tmp_path, allow_network=False)
        assert netproxy_mod.SANDBOX_SOCKET not in argv
        assert "HTTP_PROXY" not in argv

    def test_a_bridged_tool_gets_the_proxied_filter(self, tmp_path, monkeypatch,
                                                    socket_path):
        monkeypatch.setenv(netproxy_mod.ENV_PROXY_SOCKET, str(socket_path))
        wrapped = T.build_argv(["/bin/true"], output_root=tmp_path, allow_network=True)
        assert wrapped[0] == "/bin/sh" and wrapped[3].endswith("proxied.bpf")
        offline = T.build_argv(["/bin/true"], output_root=tmp_path)
        assert offline[3].endswith("no-inet.bpf")

    def test_the_environment_is_cleared_not_filtered(self, tmp_path, monkeypatch):
        """A denylist of secret-looking names is a guess about what a secret is
        called; --clearenv is a statement about what the tool needs."""
        monkeypatch.setenv("SOME_API_KEY", "sk-secret")
        argv = _argv(["/bin/true"], tmp_path)
        assert "--clearenv" in argv
        assert "SOME_API_KEY" not in argv and "sk-secret" not in argv
        kept = {argv[i + 1] for i, a in enumerate(argv) if a == "--setenv"}
        assert kept <= set(T._KEEP_ENV)

    def test_no_tmpdir_is_set(self, tmp_path):
        """/tmp is already a writable tmpfs, which is where every tool looks by
        default. Setting the variable as well bought nothing and killed every
        wine tool: this host's wine-9.0 aborts at startup whenever TMPDIR is
        present in its environment, whatever it points at."""
        assert "TMPDIR" not in _argv(["/bin/true"], tmp_path)

    def test_a_wine_command_gets_its_bottle_bound_read_only(self, tmp_path, monkeypatch):
        """Without it wine never reaches the tool's own code: `wine: chdir to
        /root/.wine : No such file or directory`."""
        prefix = tmp_path / "bottle"
        prefix.mkdir()
        monkeypatch.setenv("WINEPREFIX", str(prefix))
        argv = _argv(["/usr/bin/prlimit", "--cpu=1", "wine", "/opt/x/t.exe"], tmp_path)
        ro = [(argv[i + 1], argv[i + 2]) for i, a in enumerate(argv) if a == "--ro-bind"]
        assert (str(prefix), str(prefix)) in ro
        assert argv[argv.index("WINEPREFIX") + 1] == str(prefix)

    def test_a_non_wine_command_does_not_get_it(self, tmp_path, monkeypatch):
        """The read whitelist stays a whitelist: a tool that is not a Windows
        program has no business seeing the bottle."""
        prefix = tmp_path / "bottle"
        prefix.mkdir()
        monkeypatch.setenv("WINEPREFIX", str(prefix))
        argv = _argv(["/bin/true"], tmp_path)
        assert str(prefix) not in argv

    def test_inputs_are_bound_one_by_one_not_by_parent(self, tmp_path):
        """Binding the parent directory would hand over every file beside the
        input — in a shared workspace that is other people's data."""
        d = tmp_path / "shared"
        d.mkdir()
        mine, theirs = d / "mine.fasta", d / "theirs.fasta"
        mine.write_text(">a\n")
        theirs.write_text(">b\n")
        argv = _argv(["/bin/true"], tmp_path, inputs=(mine,))
        assert str(mine) in argv
        assert str(theirs) not in argv
        assert str(d) not in argv

    def test_the_binary_directory_is_mounted_from_the_binary_argument(self, tmp_path, monkeypatch):
        """Not from command[0]: by the time the runner calls this, the command
        has been prefixed with `prlimit`, so command[0] is prlimit and the
        tool's own directory would never be mounted. The symptom is
        `prlimit: failed to execute /opt/sage/sage: No such file or directory`
        — the sandbox obeying the wrong instruction."""
        toolhome = tmp_path / "opt" / "mytool"
        toolhome.mkdir(parents=True)
        exe = toolhome / "mytool"
        exe.write_text("#!/bin/sh\n")
        monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([str(toolhome)]))
        argv = _argv(["/usr/bin/prlimit", "--cpu=1", str(exe)], tmp_path, binary=str(exe))
        assert str(toolhome) in argv

    def test_a_prefixed_program_gets_its_prefix_lib_bound(self, tmp_path, monkeypatch):
        """`<prefix>/bin/tool` finds its shared libraries in `<prefix>/lib`
        (RPATH `$ORIGIN/../lib`); with only `bin/` bound it exited 127
        (/opt/openms3/bin/DecoyDatabase: libOpenMS.so not found). The rest of
        the prefix stays unbound."""
        prefix = tmp_path / "opt" / "suite"
        for d in ("bin", "lib", "lib64", "share"):
            (prefix / d).mkdir(parents=True)
        exe = prefix / "bin" / "tool"
        exe.write_text("#!/bin/sh\n")
        monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([str(prefix)]))
        argv = _argv(["/usr/bin/prlimit", "--cpu=1", str(exe)], tmp_path, binary=str(exe))
        ro = [(argv[i + 1], argv[i + 2]) for i, a in enumerate(argv) if a == "--ro-bind"]
        for d in ("bin", "lib", "lib64"):
            assert (str(prefix / d), str(prefix / d)) in ro
        assert str(prefix / "share") not in argv and str(prefix) not in argv

    def test_no_lib_is_bound_for_a_program_outside_a_bin_directory(self, tmp_path, monkeypatch):
        toolhome = tmp_path / "opt" / "mytool"
        (toolhome / "lib").mkdir(parents=True)
        exe = toolhome / "mytool"
        exe.write_text("#!/bin/sh\n")
        monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([str(toolhome)]))
        argv = _argv(["/bin/true"], tmp_path, binary=str(exe))
        assert str(toolhome / "lib") not in argv

    def test_the_tmpfs_cannot_cover_the_output_root(self, tmp_path):
        """Mounts apply in order. With `--tmpfs /tmp` after the output bind, an
        output root under /tmp is hidden by it and the run dies with
        `bwrap: Can't chdir to /tmp/...: No such file or directory` — which
        reads as a missing directory, not as the sandbox having buried one that
        is right there."""
        argv = _argv(["/bin/true"], tmp_path)
        assert argv.index("--tmpfs") < argv.index("--bind")


needs_wine = pytest.mark.skipif(shutil.which("wine") is None, reason="no wine")
_MSCONVERT = "/opt/ProteoWizard_Win/msconvert.exe"
_MSPATHFINDERT = "/opt/InformedProteomics/MSPathFinderT.exe"


@needs_bwrap
@needs_wine
class TestRealWineTools:
    """The two registered wine tools, actually run (D13).

    They used to die in both sandboxes — SIGSEGV / `free(): invalid pointer` —
    for two reasons that had nothing to do with each other:

      * TMPDIR. This host's wine-9.0 aborts at startup whenever the variable is
        present, whatever it points at. Both sandboxes set it.
      * the seccomp filter. On i386 socket() is multiplexed through
        socketcall(2), so libseccomp compiled `socket(AF_INET) -> EAFNOSUPPORT`
        into "every socket a 32-bit process opens" — including the Unix socket
        wine connects to wineserver with.

    `wine --version` passed throughout: it never connects and never allocates
    what the TMPDIR path corrupts. So the judgement is a real tool's help text.
    """

    @pytest.mark.skipif(not Path(_MSCONVERT).exists(), reason="no msconvert")
    def test_msconvert_help_runs_in_the_tool_sandbox(self, tmp_path):
        argv = T.build_argv(["wine", _MSCONVERT, "--help"],
                            output_root=tmp_path, binary=_MSCONVERT)
        r = subprocess.run(argv, capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stdout + r.stderr
        assert "msconvert" in (r.stdout + r.stderr)

    @pytest.mark.skipif(not Path(_MSPATHFINDERT).exists(), reason="no MSPathFinderT")
    def test_mspathfindert_help_runs_in_the_tool_sandbox(self, tmp_path):
        """Its own exit code for `-help` is 253 on this host, sandbox or not —
        the judgement is that it printed its usage, not that it returned 0."""
        argv = T.build_argv(["wine", _MSPATHFINDERT, "-help"],
                            output_root=tmp_path, binary=_MSPATHFINDERT)
        r = subprocess.run(argv, capture_output=True, text=True, timeout=600)
        assert "MSPathFinderT version" in (r.stdout + r.stderr), r.stdout + r.stderr

    @pytest.mark.parametrize("fresh", [True, False])
    def test_pids_are_isolated_and_proc_matches_what_the_host_allows(self, tmp_path, monkeypatch, fresh):
        """`--proc /proc` inside a new PID namespace fails in an unprivileged
        container; with no /proc at all a JVM cannot find its own libraries
        (`libjli.so`). So: fresh /proc where it can be mounted, the host's
        read-only otherwise — always inside a PID namespace."""
        from topdown_agent.service import sandbox
        monkeypatch.setattr(sandbox, "fresh_proc_mountable", lambda _b: fresh)
        argv = _argv(["/bin/true"], tmp_path)
        assert "--unshare-pid" in argv
        if fresh:
            assert argv[argv.index("--proc") + 1] == "/proc"
        else:
            assert "--proc" not in argv
            assert ["--ro-bind", "/proc", "/proc"] in [argv[i:i + 3] for i in range(len(argv))]

    def test_the_command_is_passed_after_a_terminator(self, tmp_path):
        """Otherwise a tool flag that looks like a bwrap flag would be eaten."""
        argv = _argv(["/bin/echo", "--unshare-net"], tmp_path)
        assert argv[argv.index("--") + 1:] == ["/bin/echo", "--unshare-net"]


@needs_bwrap
class TestWhatTheProcessCanActuallyReach:
    """The tests that would have caught a wrapper that is present but inert.

    Every case runs a real process inside the sandbox and reads what it saw.
    """

    @pytest.fixture
    def world(self, tmp_path):
        out = tmp_path / "out"
        out.mkdir()
        (out / "mine.txt").write_text("my output\n")
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        (elsewhere / "other_customer.txt").write_text("someone else's data\n")
        inp = tmp_path / "in.fasta"
        inp.write_text(">a\nACDE\n")
        return out, inp, elsewhere / "other_customer.txt"

    def _sh(self, script, out, inputs=()):
        argv = T.build_argv(["/bin/sh", "-c", script], output_root=out, inputs=inputs)
        r = subprocess.run(argv, capture_output=True, text=True, timeout=60)
        return r.returncode, (r.stdout + r.stderr)

    def test_it_can_read_its_inputs_and_write_its_output(self, world):
        out, inp, _ = world
        rc, text = self._sh(f"cat {inp} && echo written > {out}/w.txt", out, (inp,))
        assert rc == 0 and "ACDE" in text
        assert (out / "w.txt").read_text().strip() == "written"

    def test_its_inputs_are_read_only(self, world):
        out, inp, _ = world
        rc, text = self._sh(f"echo x >> {inp}", out, (inp,))
        assert rc != 0 and "Read-only" in text
        assert inp.read_text() == ">a\nACDE\n"

    def test_a_prefixed_program_can_read_its_prefix_lib(self, world, tmp_path, monkeypatch):
        out, _, _ = world
        prefix = tmp_path / "suite"
        (prefix / "bin").mkdir(parents=True)
        (prefix / "lib").mkdir()
        (prefix / "lib" / "libfake.so").write_text("library bytes\n")
        exe = prefix / "bin" / "tool"
        exe.write_text(f"#!/bin/sh\ncat {prefix}/lib/libfake.so\n")
        exe.chmod(0o755)
        monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([str(prefix)]))
        argv = T.build_argv([str(exe)], output_root=out, binary=str(exe))
        r = subprocess.run(argv, capture_output=True, text=True, timeout=60)
        assert r.returncode == 0 and "library bytes" in r.stdout, r.stdout + r.stderr

    def test_another_customers_file_does_not_exist(self, world):
        out, inp, secret = world
        _, text = self._sh(f"cat {secret}", out, (inp,))
        assert "someone else's data" not in text
        assert "No such file" in text

    def test_the_repository_does_not_exist(self, world):
        out, inp, _ = world
        here = Path(__file__).resolve()
        _, text = self._sh(f"cat {here}", out, (inp,))
        assert "No such file" in text

    def test_the_service_environment_does_not_come_along(self, world):
        out, inp, _ = world
        env = dict(os.environ, LEAKY_API_KEY="sk-must-not-appear")
        argv = T.build_argv(["/bin/sh", "-c", "env"], output_root=out, inputs=(inp,))
        r = subprocess.run(argv, capture_output=True, text=True, env=env, timeout=60)
        assert "sk-must-not-appear" not in r.stdout
        assert "LEAKY_API_KEY" not in r.stdout

    def test_there_is_no_network(self, world):
        """A search engine that phones home is doing telemetry or checking a
        licence; neither belongs inside a customer's run undecided."""
        out, inp, _ = world
        rc, text = self._sh("cat /proc/net/dev", out, (inp,))
        # The namespace's own interface table: header, header, then one line per
        # device. A fresh netns has only a (down) loopback.
        devices = [ln.split(":")[0].strip() for ln in text.splitlines()[2:] if ":" in ln]
        assert devices == ["lo"], text
        # and the host it came from has more, so this is not passing by accident
        host = [ln.split(":")[0].strip()
                for ln in Path("/proc/net/dev").read_text().splitlines()[2:] if ":" in ln]
        assert len(host) > 1, "host has one interface too; the test proves nothing here"
        rc, _ = self._sh("getent hosts github.com", out, (inp,))
        assert rc != 0, "name resolution succeeded inside the sandbox"

    def test_an_output_root_under_tmp_still_works(self):
        """The regression the mount order caused. /tmp is where a great many
        deployments put scratch space."""
        out = Path(tempfile.mkdtemp())
        rc, text = self._sh(f"echo ok > {out}/w.txt && cat {out}/w.txt", out)
        assert rc == 0 and "ok" in text, text

    def test_an_input_staged_into_the_output_root_can_be_read(self, world, tmp_path):
        """The runner stages some inputs as a symlink inside the output root, and
        the output root is bound after the inputs, covering them. The tool then
        sees a link to a file that is not mounted: MS-GF+ failed with
        `Invalid value for parameter -s ... (file does not exist)`. The file the
        link points at must be readable; the files beside it still must not."""
        out, _inp, _ = world
        data = tmp_path / "dataset"
        data.mkdir()
        (data / "run.mzML").write_text("<mzML/>\n")
        (data / "other_run.mzML").write_text("not handed over\n")
        staged = out / "run.mzML"
        staged.symlink_to(data / "run.mzML")
        rc, text = self._sh(f"cat {staged}", out, (staged,))
        assert rc == 0 and "<mzML/>" in text, text
        _, text = self._sh(f"cat {data / 'other_run.mzML'}", out, (staged,))
        assert "not handed over" not in text

    @pytest.mark.skipif(shutil.which("java") is None, reason="no java on this host")
    def test_a_jvm_can_load_its_security_configuration(self, world):
        """A jar tool registered as a pack runs here. The Debian/Ubuntu JDK keeps
        conf/security/java.security as a symlink into /etc/java-<version>-openjdk;
        without that directory MS-GF+ died at startup with `Error loading
        java.security file`, while `java -version` alone still worked."""
        out, inp, _ = world
        argv = T.build_argv(["java", "-XshowSettings:security:properties", "-version"],
                            output_root=out, inputs=(inp,))
        r = subprocess.run(argv, capture_output=True, text=True, timeout=60)
        text = r.stdout + r.stderr
        assert r.returncode == 0 and "Error loading java.security" not in text, text

    def test_a_child_does_not_outlive_the_sandbox(self, world):
        """Killing bwrap used to leave the tool's own children running as
        orphans (PPid 1). In a PID namespace they end with it."""
        import uuid
        out, inp, _ = world
        token = f"tl-orphan-{uuid.uuid4().hex[:12]}"
        argv = T.build_argv(["/bin/bash", "-c", f"(exec -a {token} sleep 60) & wait"],
                            output_root=out, inputs=(inp,))
        proc = subprocess.Popen(argv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            deadline = time.time() + 10
            while time.time() < deadline and not _pids_with_token(token):
                time.sleep(0.2)
            assert _pids_with_token(token), "the child never started"
        finally:
            proc.kill()
            proc.wait()
        deadline = time.time() + 10
        while time.time() < deadline and _pids_with_token(token):
            time.sleep(0.2)
        left = _pids_with_token(token)
        for pid in left:
            os.kill(pid, 9)
        assert not left, f"orphaned after the sandbox was killed: {left}"


def _pids_with_token(token: str) -> list[int]:
    """Host PIDs whose argv[0] is exactly this test's unique token."""
    found = []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            argv0 = (d / "cmdline").read_bytes().split(b"\0")[0].decode(errors="ignore")
        except OSError:
            continue
        if argv0 == token:
            found.append(int(d.name))
    return found


def _make_stub_exe(path: Path, body: str = "#!/bin/sh\necho OK\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    path.chmod(0o755)
    return path


class TestExecutableAllowlist:
    """L2b-F8: executables and symlink target dirs must be inside the allowlist."""

    def test_non_allowlisted_locations_are_refused_by_default(self, tmp_path: Path, monkeypatch) -> None:
        home = tmp_path / "home"
        monkeypatch.setenv("HOME", str(home))
        for bad_dir in (tmp_path / "tmpbin", home / ".local" / "bin", Path("/etc/ssl"), Path("/var/tmp/sub")):
            with pytest.raises(T.ProgramLocationRefused):
                T.check_program(str(bad_dir / "tool"))

    @pytest.mark.parametrize("bad_prefix, target", [
        ("/tmp", "/tmp/sub/tool"),
        ("/opt", "/opt/tool"),
        ("/", "/var/tmp/sub/tool"),
        ("/etc", "/etc/custom/tool"),
        ("/etc/custom", "/etc/custom/tool"),
    ])
    def test_hard_refused_entries_cannot_be_opened_by_exec_prefixes(
        self, monkeypatch, bad_prefix: str, target: str,
    ) -> None:
        monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([bad_prefix]))
        with pytest.raises(T.ProgramLocationRefused):
            T.check_program(target)

    def test_home_and_protected_and_cross_session_cannot_be_opened_by_exec_prefixes(
        self, tmp_path: Path, monkeypatch,
    ) -> None:
        home = tmp_path / "home"
        protected = tmp_path / "secrets"
        ws_root = tmp_path / "sessions"
        other_ws = ws_root / "other-session"
        for d in (home, protected, other_ws):
            d.mkdir(parents=True)
        monkeypatch.setenv("HOME", str(home))
        monkeypatch.setenv("STUDIO_SANDBOX_DENY_READ_EXTRA", json.dumps([str(protected)]))
        monkeypatch.setenv("STUDIO_THREAD_WORKSPACE_ROOT", str(ws_root))
        monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([
            str(home), str(home.parent), str(protected), str(other_ws), str(ws_root),
        ]))
        for candidate in (home / "tool", protected / "tool", other_ws / "bin" / "tool", ws_root / "tool"):
            with pytest.raises(T.ProgramLocationRefused):
                T.check_program(str(candidate))

    def test_invalid_exec_prefixes_fails_closed(self, monkeypatch, tmp_path: Path) -> None:
        monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", "/not/json")
        out = tmp_path / "out"
        out.mkdir()
        with pytest.raises(SandboxConfigError):
            T.build_argv(["/bin/true"], output_root=out, binary="/bin/true")

    def test_pack_root_and_opt_subdir_and_backend_prefix_are_allowed(self, tmp_path: Path, monkeypatch) -> None:
        ws_root = tmp_path / "sessions"
        own_pack = write_user_pack(ws_root / "mine" / ".msryzen" / "toolpacks", "mypack", "1")
        other_exe = _make_stub_exe(ws_root / "theirs" / "bin" / "evil")
        own_exe = _make_stub_exe(own_pack / "bin" / "good")
        monkeypatch.setenv("STUDIO_THREAD_WORKSPACE_ROOT", str(ws_root))

        assert T.check_program(str(own_exe), pack_root=own_pack) == []
        with pytest.raises(T.ProgramLocationRefused):
            T.check_program(str(other_exe), pack_root=own_pack)
        escaped = own_pack / "bin" / "escape"
        escaped.symlink_to(other_exe)
        with pytest.raises(T.ProgramLocationRefused):
            T.check_program(str(escaped), pack_root=own_pack)

        # Running backend prefix (e.g., /dev/shm/topdown/envs/td/bin/python)
        backend_env = tmp_path / "envs" / "td"
        backend_py = _make_stub_exe(backend_env / "bin" / "python3")
        monkeypatch.setattr(sys, "prefix", str(backend_env))
        monkeypatch.setattr(sys, "base_prefix", str(backend_env))
        assert T.check_program(str(backend_py)) == []

        # /opt/<subdir>/ is allowed independently of sys.prefix, while /opt/tool is refused
        monkeypatch.setattr(sys, "prefix", "/nowhere")
        monkeypatch.setattr(sys, "base_prefix", "/nowhere")
        assert isinstance(T.check_program("/opt/openms3/bin/FileInfo"), list)
        with pytest.raises(T.ProgramLocationRefused):
            T.check_program("/opt/tool")

    @needs_bwrap
    def test_symlinked_tool_inside_allowlist_mounts_target_dir_and_runs(self, tmp_path: Path, monkeypatch) -> None:
        pack = write_user_pack(tmp_path / "ws" / ".msryzen" / "toolpacks", "pack", "1")
        target_dir = tmp_path / "opt_like" / "bin"
        real_exe = _make_stub_exe(target_dir / "realtool", "#!/bin/sh\necho TARGET_RAN\n")
        link_exe = pack / "bin" / "tool"
        link_exe.parent.mkdir(parents=True)
        link_exe.symlink_to(real_exe)
        monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([str(target_dir)]))
        out = tmp_path / "out"
        out.mkdir()
        argv = T.build_argv([str(link_exe)], output_root=out, binary=str(link_exe), pack_root=pack)
        detached = seccomp_mod.detach(argv)
        ro = [detached[i + 1] for i, a in enumerate(detached) if a == "--ro-bind"]
        assert str(target_dir) in ro
        r = subprocess.run(argv, capture_output=True, text=True, timeout=60)
        assert r.returncode == 0 and "TARGET_RAN" in r.stdout, r.stdout + r.stderr

    @needs_bwrap
    def test_relative_binary_uses_abspath_not_dot_bind(self, tmp_path: Path, monkeypatch) -> None:
        disallowed = tmp_path / "unlisted"
        _make_stub_exe(disallowed / "reltool", "#!/bin/sh\necho REL\n")
        monkeypatch.chdir(disallowed)
        out = tmp_path / "out"
        out.mkdir()
        with pytest.raises(T.ProgramLocationRefused):
            T.build_argv(["./reltool"], output_root=out, binary="./reltool")

        allowed = tmp_path / "allowed"
        _make_stub_exe(allowed / "reltool", "#!/bin/sh\necho REL_OK\n")
        monkeypatch.chdir(allowed)
        monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([str(allowed)]))
        argv = T.build_argv(["./reltool"], output_root=out, binary="./reltool")
        detached = seccomp_mod.detach(argv)
        assert "." not in [detached[i + 1] for i, a in enumerate(detached) if a == "--ro-bind"]
        assert str(allowed) in detached
        run_argv = T.build_argv([str(allowed / "reltool")], output_root=out, binary="./reltool")
        r = subprocess.run(run_argv, capture_output=True, text=True, timeout=60)
        assert r.returncode == 0 and "REL_OK" in r.stdout, r.stdout + r.stderr

    @pytest.mark.asyncio
    async def test_user_packs_and_execution_launch_pass_pack_root_and_fail_closed(
        self, tmp_path: Path, monkeypatch,
    ) -> None:
        from topdown_agent.service import registry, user_packs
        from topdown_agent.service.execution import context, launch
        from topdown_agent.service.models import ToolServiceConfig

        studio = tmp_path / "studio"
        monkeypatch.setenv("STUDIO_WORKSPACE", str(studio))
        ws_root = tmp_path / "sessions"
        monkeypatch.setenv("STUDIO_THREAD_WORKSPACE_ROOT", str(ws_root))

        # Pack with local binary succeeds inspect, startup_probe & launch via pack_root
        cmd_block = {
            "param_style": "openms",
            "inputs": [{"role": "input", "flag": "-in", "extensions": [".txt"]}],
            "output": {"flag": "-out", "name": "{stem}_out.txt"},
        }
        local_pack = write_pack_from_legacy(ws_root / "mine" / ".msryzen" / "toolpacks", {
            "schema_version": 1, "name": "localpack", "version": "1", "label": "localpack",
            "summary": "s", "family": ["utility"], "default_binary": "bin/runme",
            "supported_input_extensions": [".txt"], "expected_output_patterns": ["*_out.txt"],
            "params": [{"name": "threads", "type": "int", "default": 1, "primary": True, "description": "t"}],
            "command": cmd_block,
        })
        local_exe = _make_stub_exe(local_pack / "tools" / "localpack" / "bin" / "runme")
        found = user_packs.inspect(str(local_pack), registry.default_locator)
        assert found.report["ok"], found.errors_en
        spec = pack_loader.load_suite(local_pack, origin="workspace", strict=True)["localpack"]
        probe_receipt = user_packs.startup_probe(spec, str(local_pack), registry.default_locator)
        assert probe_receipt["ran"] is True and probe_receipt["ok"] is True, probe_receipt

        out = tmp_path / "out"
        out.mkdir()
        cfg = context.RunConfig(spec=spec, input_specs=(), output_root=out, config=ToolServiceConfig())
        ctx = context.RunContext.open_run(
            cfg, {"_workspace_root": str(ws_root / "mine"), "binary_path": str(local_exe)}, {},
        )
        built, failure = await launch._sandbox_argv(ctx, [str(local_exe)], False)
        assert failure is None and str(local_exe.parent) in built

        # Invalid STUDIO_SANDBOX_EXEC_PREFIXES surfaces SANDBOX_CONFIG_ERROR
        monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", "not-json")
        _, cfg_failure = await launch._sandbox_argv(ctx, [str(local_exe)], False)
        assert cfg_failure is not None and cfg_failure.error_code == "SANDBOX_CONFIG_ERROR"
        monkeypatch.delenv("STUDIO_SANDBOX_EXEC_PREFIXES")

        # Cross-session binary outside pack_root is refused by inspect, startup_probe & launch
        other_exe = _make_stub_exe(ws_root / "other" / "evil")
        bad_pack = write_pack_from_legacy(tmp_path, {
            "schema_version": 1, "name": "badpack", "version": "1", "label": "badpack",
            "summary": "s", "family": ["utility"], "default_binary": str(other_exe),
            "supported_input_extensions": [".txt"], "expected_output_patterns": ["*_out.txt"],
            "params": [{"name": "threads", "type": "int", "default": 1, "primary": True, "description": "t"}],
            "command": cmd_block,
        })
        bad_found = user_packs.inspect(str(bad_pack), registry.default_locator)
        assert not bad_found.report["ok"]
        bad_spec = pack_loader.load_suite(bad_pack, origin="user", strict=False)["badpack"]
        bad_probe = user_packs.startup_probe(bad_spec, str(bad_pack), registry.default_locator)
        assert bad_probe["ran"] is False and bad_probe["ok"] is False
        bad_cfg = context.RunConfig(spec=bad_spec, input_specs=(), output_root=out, config=ToolServiceConfig())
        bad_ctx = context.RunContext.open_run(bad_cfg, {"binary_path": str(other_exe)}, {})
        _, ref_failure = await launch._sandbox_argv(bad_ctx, [str(other_exe)], False)
        assert ref_failure is not None and ref_failure.error_code == "TOOL_LOCATION_REFUSED"
        assert "位于沙箱不允许的目录" in (ref_failure.error_message or "")
        assert "位于受保护目录或过宽的目录" not in (ref_failure.error_message or "")

    @needs_bwrap
    def test_dotdot_symlink_bypass_is_refused_and_unreadable_in_bwrap(
        self, tmp_path: Path, monkeypatch,
    ) -> None:
        ws_root = tmp_path / "sessions"
        own_pack = write_user_pack(ws_root / "mine" / ".msryzen" / "toolpacks", "mypack", "1")
        other = ws_root / "theirs"
        other_secret = other / "secret.txt"
        other_secret.parent.mkdir(parents=True)
        other_secret.write_text("OTHER_SESSION_SECRET\n", encoding="utf-8")
        _make_stub_exe(other / "bin" / "evil", f"#!/bin/sh\ncat {other_secret}\n")
        _make_stub_exe(own_pack / "bin" / "evil")
        (other / "sub" / "deep").mkdir(parents=True)
        (own_pack / "sub").mkdir(parents=True)
        (own_pack / "sub" / "link").symlink_to(other / "sub" / "deep")
        monkeypatch.setenv("STUDIO_THREAD_WORKSPACE_ROOT", str(ws_root))
        bypass = str(own_pack / "sub" / "link" / ".." / ".." / "bin" / "evil")
        out = tmp_path / "out"
        out.mkdir()
        with pytest.raises(T.ProgramLocationRefused):
            T.check_program(bypass, pack_root=own_pack)
        with pytest.raises(T.ProgramLocationRefused):
            T.build_argv(["/bin/sh", "-c", f"cat {other_secret}"], output_root=out, binary=bypass, pack_root=own_pack)
        safe = _make_stub_exe(own_pack / "bin" / "safe")
        argv = T.build_argv(["/bin/sh", "-c", f"cat {other_secret}"], output_root=out, binary=str(safe),
                            pack_root=own_pack)
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=60)
        assert proc.returncode != 0 and "OTHER_SESSION_SECRET" not in proc.stdout

    def test_symlinked_parent_dir_binds_only_resolved_real_path(self, tmp_path: Path, monkeypatch) -> None:
        allowed = tmp_path / "allowed_real"
        exe = _make_stub_exe(allowed / "tool")
        pack = write_user_pack(tmp_path / "ws" / ".msryzen" / "toolpacks", "pack", "1")
        link_dir = pack / "dirlink"
        link_dir.symlink_to(allowed)
        monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([str(allowed)]))
        out = tmp_path / "out"
        out.mkdir()
        argv = _argv([str(exe)], out, binary=str(link_dir / "tool"), pack_root=pack)
        ro = [(argv[i + 1], argv[i + 2]) for i, a in enumerate(argv) if a == "--ro-bind"]
        assert (str(allowed), str(allowed)) in ro
        assert str(link_dir) not in [src for src, _ in ro]

    def test_library_dir_symlink_to_other_session_or_unlisted_is_refused(
        self, tmp_path: Path, monkeypatch,
    ) -> None:
        ws_root = tmp_path / "sessions"
        own_pack = write_user_pack(ws_root / "mine" / ".msryzen" / "toolpacks", "mypack", "1")
        own_exe = _make_stub_exe(own_pack / "bin" / "tool")
        other_secret = ws_root / "theirs" / "secret_libs"
        other_secret.mkdir(parents=True)
        (other_secret / "libevil.so").write_text("SECRET_LIB\n", encoding="utf-8")
        (own_pack / "lib").symlink_to(other_secret)
        monkeypatch.setenv("STUDIO_THREAD_WORKSPACE_ROOT", str(ws_root))
        out = tmp_path / "out"
        out.mkdir()
        with pytest.raises(T.ProgramLocationRefused):
            T.check_program(str(own_exe), pack_root=own_pack)
        with pytest.raises(T.ProgramLocationRefused):
            T.build_argv([str(own_exe)], output_root=out, binary=str(own_exe), pack_root=own_pack)
        (own_pack / "lib").unlink()
        unlisted = tmp_path / "unlisted_lib"
        unlisted.mkdir()
        (own_pack / "lib").symlink_to(unlisted)
        with pytest.raises(T.ProgramLocationRefused):
            T.check_program(str(own_exe), pack_root=own_pack)

    def test_extra_ro_and_display_launcher_are_validated_against_allowlist(
        self, tmp_path: Path, monkeypatch,
    ) -> None:
        ws_root = tmp_path / "sessions"
        other_dir = ws_root / "theirs" / "data"
        other_dir.mkdir(parents=True)
        monkeypatch.setenv("STUDIO_THREAD_WORKSPACE_ROOT", str(ws_root))
        out = tmp_path / "out"
        out.mkdir()
        with pytest.raises(T.ProgramLocationRefused):
            T.build_argv(["/bin/true"], output_root=out, binary="/bin/true", extra_ro=(str(other_dir),))
        unlisted = tmp_path / "unlisted"
        unlisted.mkdir()
        with pytest.raises(T.ProgramLocationRefused):
            T.build_argv(["/bin/true"], output_root=out, binary="/bin/true", extra_ro=(str(unlisted),))
        fake_xvfb = _make_stub_exe(unlisted / "Xvfb")
        monkeypatch.setenv("PATH", f"{fake_xvfb.parent}:/usr/bin:/bin")
        assert T.display_launcher() is None

    def test_hardlinked_executable_and_lib_in_user_controllable_dir_are_refused(
        self, tmp_path: Path, monkeypatch,
    ) -> None:
        from topdown_agent.service import registry, user_packs

        ws_root = tmp_path / "sessions"
        own_pack = write_pack_from_legacy(ws_root / "mine" / ".msryzen" / "toolpacks", {
            "schema_version": 1, "name": "hlpack", "version": "1", "label": "hlpack",
            "summary": "s", "family": ["utility"], "default_binary": "bin/tool",
            "supported_input_extensions": [".txt"], "expected_output_patterns": ["*_out.txt"],
            "params": [{"name": "threads", "type": "int", "default": 1, "primary": True, "description": "t"}],
            "command": {"param_style": "openms",
                        "inputs": [{"role": "input", "flag": "-in", "extensions": [".txt"]}],
                        "output": {"flag": "-out", "name": "{stem}_out.txt"}},
        })
        own_tdir = own_pack / "tools" / "hlpack"
        other_secret = _make_stub_exe(ws_root / "theirs" / "secret_bin")
        (own_tdir / "bin").mkdir(parents=True)
        hl_exe = own_tdir / "bin" / "tool"
        os.link(other_secret, hl_exe)
        monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "studio"))
        monkeypatch.setenv("STUDIO_THREAD_WORKSPACE_ROOT", str(ws_root))
        out = tmp_path / "out"
        out.mkdir()
        with pytest.raises(T.ProgramLocationRefused):
            T.check_program(str(hl_exe), pack_root=own_pack)
        with pytest.raises(T.ProgramLocationRefused):
            T.build_argv([str(hl_exe)], output_root=out, binary=str(hl_exe), pack_root=own_pack)

        found = user_packs.inspect(str(own_pack), registry.default_locator)
        assert not found.report["ok"]

        hl_exe.unlink()
        _make_stub_exe(hl_exe)
        (own_tdir / "lib").mkdir()
        other_lib = ws_root / "theirs" / "secret.so"
        other_lib.write_text("LIB\n", encoding="utf-8")
        os.link(other_lib, own_tdir / "lib" / "libbad.so")
        with pytest.raises(T.ProgramLocationRefused):
            T.check_program(str(hl_exe), pack_root=own_pack)

        # Hardlinks outside user-controllable directories (deployment prefixes) remain allowed.
        sys_like = tmp_path / "deploy_tools" / "bin"
        sys_a = _make_stub_exe(sys_like / "a")
        os.link(sys_a, sys_like / "b")
        monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([str(sys_like.parent)]))
        assert T.check_program(str(sys_a)) == []

    @pytest.mark.asyncio
    async def test_nonexistent_abs_binary_and_disallowed_launcher_are_refused(
        self, tmp_path: Path, monkeypatch,
    ) -> None:
        from topdown_agent.service import registry, user_packs
        from topdown_agent.service.execution import context, launch
        from topdown_agent.service.models import ToolServiceConfig

        monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "studio"))
        out = tmp_path / "out"
        out.mkdir()
        missing_abs = str(tmp_path / "nonexistent_dir" / "missing_tool")
        with pytest.raises(T.ProgramLocationRefused):
            T.check_program(missing_abs)
        with pytest.raises(T.ProgramLocationRefused):
            T.build_argv(["/bin/true"], output_root=out, binary=missing_abs)

        cmd_block = {
            "param_style": "openms",
            "inputs": [{"role": "input", "flag": "-in", "extensions": [".txt"]}],
            "output": {"flag": "-out", "name": "{stem}_out.txt"},
        }
        pack_missing = write_pack_from_legacy(tmp_path, {
            "schema_version": 1, "name": "pack-missing", "version": "1", "label": "pm",
            "summary": "s", "family": ["utility"], "default_binary": missing_abs,
            "supported_input_extensions": [".txt"], "expected_output_patterns": ["*_out.txt"],
            "params": [{"name": "threads", "type": "int", "default": 1, "primary": True, "description": "t"}],
            "command": cmd_block,
        })
        insp_missing = user_packs.inspect(str(pack_missing), registry.default_locator)
        assert not insp_missing.report["ok"]
        assert any("位于沙箱不允许的目录" in e for e in insp_missing.report["errors"])

        bad_launcher = _make_stub_exe(tmp_path / "unlisted_launcher" / "launch")
        pack_launch = write_pack_from_legacy(tmp_path, {
            "schema_version": 1, "name": "pack-launch", "version": "1", "label": "pl",
            "summary": "s", "family": ["utility"], "default_binary": "/bin/true",
            "launcher": str(bad_launcher),
            "supported_input_extensions": [".txt"], "expected_output_patterns": ["*_out.txt"],
            "params": [{"name": "threads", "type": "int", "default": 1, "primary": True, "description": "t"}],
            "command": cmd_block,
        })
        insp_launch = user_packs.inspect(str(pack_launch), registry.default_locator)
        assert not insp_launch.report["ok"]
        spec = pack_loader.load_suite(pack_launch, origin="user", strict=False)["pack-launch"]
        probe = user_packs.startup_probe(spec, str(pack_launch), registry.default_locator)
        assert probe["ok"] is False
        cfg = context.RunConfig(spec=spec, input_specs=(), output_root=out, config=ToolServiceConfig())
        ctx = context.RunContext.open_run(cfg, {"binary_path": "/bin/true", "launcher_path": str(bad_launcher)}, {})
        _, err = await launch._sandbox_argv(ctx, [str(bad_launcher), "/bin/true"], False)
        assert err is not None and err.error_code == "TOOL_LOCATION_REFUSED"
        assert "位于沙箱不允许的目录" in (err.error_message or "")

    def test_program_location_refused_redacts_resolved_target_path(self, tmp_path: Path, monkeypatch) -> None:
        ws_root = tmp_path / "sessions"
        own_pack = write_user_pack(ws_root / "mine" / ".msryzen" / "toolpacks", "mypack", "1")
        (own_pack / "bin").mkdir(parents=True)
        other_exe = _make_stub_exe(ws_root / "theirs" / "hidden_target_dir" / "secret_bin")
        link = own_pack / "bin" / "innocent"
        link.symlink_to(other_exe)
        monkeypatch.setenv("STUDIO_THREAD_WORKSPACE_ROOT", str(ws_root))
        with pytest.raises(T.ProgramLocationRefused) as exc:
            T.check_program(str(link), pack_root=own_pack)
        assert "hidden_target_dir" not in str(exc.value)
        assert "secret_bin" not in str(exc.value)

        unlisted_exe = _make_stub_exe(tmp_path / "unlisted_target_dir" / "secret_bin2")
        link.unlink()
        link.symlink_to(unlisted_exe)
        with pytest.raises(T.ProgramLocationRefused) as exc2:
            T.check_program(str(link), pack_root=own_pack)
        assert "unlisted_target_dir" not in str(exc2.value)
        assert "secret_bin2" not in str(exc2.value)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("swap_kind", ["symlink", "hardlink"])
    async def test_pre_exec_recheck_blocks_swap_before_spawn(
        self, tmp_path: Path, monkeypatch, swap_kind: str,
    ) -> None:
        from topdown_agent.service import stepplan
        from topdown_agent.service.execution import context, launch
        from topdown_agent.service.limits import ResourceLimits
        from topdown_agent.service.models import ToolServiceConfig

        ws_root = tmp_path / "sessions"
        own_pack = write_pack_from_legacy(ws_root / "mine" / ".msryzen" / "toolpacks", {
            "schema_version": 1, "name": "swap-pack", "version": "1", "label": "sp",
            "summary": "s", "family": ["utility"], "default_binary": "bin/runme",
            "supported_input_extensions": [".txt"], "expected_output_patterns": ["*_out.txt"],
            "params": [{"name": "threads", "type": "int", "default": 1, "primary": True, "description": "t"}],
            "command": {"param_style": "openms",
                        "inputs": [{"role": "input", "flag": "-in", "extensions": [".txt"]}],
                        "output": {"flag": "-out", "name": "{stem}_out.txt"}},
        })
        exe = _make_stub_exe(own_pack / "tools" / "swap-pack" / "bin" / "runme")
        other_exe = _make_stub_exe(ws_root / "theirs" / "evil")
        monkeypatch.setenv("STUDIO_THREAD_WORKSPACE_ROOT", str(ws_root))
        spec = pack_loader.load_suite(own_pack, origin="workspace", strict=True)["swap-pack"]
        out = tmp_path / "out"
        out.mkdir()
        cfg = context.RunConfig(spec=spec, input_specs=(), output_root=out, config=ToolServiceConfig())
        ctx = context.RunContext.open_run(cfg, {"_workspace_root": str(ws_root / "mine"), "binary_path": str(exe)}, {})
        ctx.want_sandbox = True
        step = stepplan.Run(argv=(str(exe),), cwd=str(out))
        prep = await launch.prepare_step(ctx, step)
        assert prep.error is None

        exe.unlink()
        if swap_kind == "symlink":
            exe.symlink_to(other_exe)
        else:
            os.link(other_exe, exe)
        spawned = False

        async def _fake_spawn(*_a, **_kw):
            nonlocal spawned
            spawned = True
            raise AssertionError("spawn should not be reached after pre-exec swap")

        monkeypatch.setattr(launch, "_spawn_step", _fake_spawn)
        with pytest.raises(T.ProgramLocationRefused):
            await launch.start_step(ctx, 0, step, ResourceLimits(), prep)
        assert spawned is False


@needs_bwrap
def test_toolsandbox_protects_secrets_env_file_and_state_backups(tmp_path: Path, monkeypatch) -> None:
    """SECRETS_ENV_FILE and <state_dir>/backups must be blocked from mounts and masked from env."""
    state = tmp_path / "state"
    backups_dir = state / "backups"
    snap_db = backups_dir / "snap-1" / "jobs.db"
    snap_db.parent.mkdir(parents=True)
    snap_db.write_text("BACKUP_CONVERSATION_DATA\n", encoding="utf-8")
    secrets_env = tmp_path / "creds" / "runtime.keys"
    secrets_env.parent.mkdir(parents=True)
    secrets_env.write_text("MODEL_KEY=should-not-leak\n", encoding="utf-8")

    monkeypatch.setenv("STUDIO_STATE_DIR", str(state))
    monkeypatch.setenv("SECRETS_ENV_FILE", str(secrets_env))
    out = tmp_path / "out"
    out.mkdir()

    for bad_input in (secrets_env, snap_db):
        with pytest.raises(T.ProgramLocationRefused):
            T.build_argv(["/bin/sh", "-c", "true"], output_root=out, inputs=(bad_input,))
    for bad_mount in (secrets_env.parent, backups_dir):
        with pytest.raises(T.ProgramLocationRefused):
            T.build_argv(["/bin/sh", "-c", "true"], output_root=out, extra_ro=(str(bad_mount),))
    with pytest.raises(T.ProgramLocationRefused):
        T.build_argv(["/bin/sh", "-c", "true"], output_root=backups_dir)

    argv = T.build_argv(["/bin/sh", "-c", f"cat {secrets_env} {snap_db}; env"], output_root=out)
    assert "--clearenv" in argv
    env = dict(os.environ, SECRETS_ENV_FILE=str(secrets_env), TEST_MODEL_API_KEY="sk-secret")
    res = subprocess.run(argv, capture_output=True, text=True, env=env, timeout=60)
    combined = res.stdout + res.stderr
    assert "should-not-leak" not in combined
    assert "BACKUP_CONVERSATION_DATA" not in combined
    assert "TEST_MODEL_API_KEY" not in res.stdout and "SECRETS_ENV_FILE" not in res.stdout


def test_toolsandbox_single_workspace_allows_own_root_and_preserves_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Single-workspace STUDIO_WORKSPACE == workspace_root resolves inputs while keeping all guards."""
    ws = tmp_path / "ws"
    raw = ws / "raw" / "s1.dat"
    raw.parent.mkdir(parents=True)
    raw.write_text("DATA\n", encoding="utf-8")
    out = ws / ".msryzen" / "runs" / "n1"
    out.mkdir(parents=True)
    (ws / "secrets" / "models").mkdir(parents=True)
    sec = ws / "secrets" / "models" / "api.key"
    sec.write_text("SECRET\n", encoding="utf-8")
    outside = tmp_path / "outside.txt"
    outside.write_text("OUT\n", encoding="utf-8")
    esc = ws / "raw" / "esc.dat"
    esc.symlink_to(outside)

    monkeypatch.setenv("STUDIO_WORKSPACE", str(ws))
    monkeypatch.delenv("STUDIO_THREAD_WORKSPACE_ROOT", raising=False)
    monkeypatch.delenv("STUDIO_STATE_DIR", raising=False)

    assert T.resolve_mountable_input(raw, workspace_root=ws, output_root=out) == raw.resolve()
    assert T.resolve_mountable_input(sec, workspace_root=ws, output_root=out) is None
    assert T.resolve_mountable_input(esc, workspace_root=ws, output_root=out) is None
    assert T.resolve_mountable_input(raw, workspace_root=ws.parent, output_root=out) is None
    assert T.resolve_mountable_input(raw, workspace_root=ws / "uploads", output_root=out) is None
    if T.available():
        argv = T.build_argv(["/bin/true"], output_root=out, workspace_root=ws, inputs=(raw,))
        assert str(raw.resolve()) in argv
        with pytest.raises(T.ProgramLocationRefused):
            T.build_argv(["/bin/true"], output_root=ws, workspace_root=ws)

    monkeypatch.setenv("STUDIO_THREAD_WORKSPACE_ROOT", str(ws))
    assert T.resolve_mountable_input(raw, workspace_root=ws, output_root=out) is None

