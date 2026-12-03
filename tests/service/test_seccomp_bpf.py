"""The syscall filters: that they are current, and that they filter.

Two failure modes, both quiet. A filter can go **stale** — the generator is
edited, the committed bytes are not, and the sandbox keeps loading last
month's rules — so the products are compared against a fresh generation. And a
filter can be **too strong**: seccomp's default for an architecture it was not
built for is KILL, so a single-architecture filter takes down wine, and with it
msconvert / pbfgen / promex / mspathfindert. That one is measured by building
the broken filter on purpose and watching wine die under it.
"""
from __future__ import annotations

import ctypes
import functools
import shutil
import subprocess
from pathlib import Path

import pytest


from topdown_agent.service import seccomp

import sys

sys.path.insert(0, str(Path(seccomp.__file__).resolve().parents[3] / "scripts"))

needs_bwrap = pytest.mark.skipif(shutil.which("bwrap") is None,
                                 reason="bubblewrap not installed")


def _has_libseccomp() -> bool:
    try:
        ctypes.CDLL("libseccomp.so.2")
    except OSError:
        return False
    return True


@functools.lru_cache(maxsize=1)
def _wine_is_64bit_only() -> bool:
    """True when this host's wine has no 32-bit side (it says "wine32 is missing")."""
    if shutil.which("wine") is None:
        return False
    try:
        r = subprocess.run(["wine", "--version"], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return False
    return "wine32 is missing" in r.stderr


needs_libseccomp = pytest.mark.skipif(
    not _has_libseccomp(),
    reason="libseccomp.so.2 is a build-time dependency; the products are committed")


def _run(profile: str | None, command: list[str], *, extra: list[str] = ()) -> subprocess.CompletedProcess:
    argv = [shutil.which("bwrap") or "bwrap",
            "--unshare-user", "--unshare-pid", "--unshare-net", "--new-session",
            "--die-with-parent", "--ro-bind", "/", "/", "--dev", "/dev", *extra]
    path = None
    if profile is not None:
        path = profile if profile.endswith(".bpf") else seccomp.profile_path(profile)
        assert path is not None, f"filter {profile} is missing"
        argv += seccomp.bwrap_args(path)
    argv += ["--", *command]
    return subprocess.run(seccomp.attach(argv, path), capture_output=True,
                          text=True, timeout=180)


_PROBE = """
import socket
def probe(name, *args):
    try:
        socket.socket(*args)
        print(name, "allowed")
    except OSError as exc:
        print(name, "denied", exc.errno)
probe("AF_INET", socket.AF_INET, socket.SOCK_STREAM)
probe("AF_UNIX", socket.AF_UNIX, socket.SOCK_STREAM)
probe("SOCK_RAW", socket.AF_INET, socket.SOCK_RAW)
probe("AF_NETLINK", socket.AF_NETLINK, socket.SOCK_RAW)
"""


class TestProducts:
    @needs_libseccomp
    @pytest.mark.parametrize("profile", ["no-inet", "proxied"])
    def test_the_committed_filter_matches_the_generator(self, profile):
        """Hand-editing a .bpf, or editing the generator and forgetting to
        regenerate, would leave the sandbox enforcing rules nobody can read."""
        import gen_seccomp_bpf

        committed = Path(seccomp.profile_path(profile)).read_bytes()
        assert committed == gen_seccomp_bpf.generate(profile)

    def test_both_filters_are_committed_and_non_empty(self):
        for profile in (seccomp.PROFILE_NO_INET, seccomp.PROFILE_PROXIED):
            path = seccomp.profile_path(profile)
            assert path is not None and Path(path).stat().st_size > 0

    def test_the_profile_follows_the_network_decision(self):
        assert seccomp.profile_for(network=False) == seccomp.PROFILE_NO_INET
        assert seccomp.profile_for(network=True) == seccomp.PROFILE_PROXIED


class TestAttach:
    def test_attach_puts_the_filter_on_the_descriptor_bwrap_reads(self):
        argv = seccomp.attach(["bwrap", "--seccomp", "9", "--", "true"], "/x.bpf")
        assert argv[:4] == ["/bin/sh", "-c", 'exec "$@" 9<"$0"', "/x.bpf"]
        assert seccomp.detach(argv) == ["bwrap", "--seccomp", "9", "--", "true"]

    def test_attach_is_a_no_op_without_a_filter(self):
        argv = ["bwrap", "--", "true"]
        assert seccomp.attach(argv, None) == argv
        assert seccomp.bwrap_args(None) == []

    def test_detach_leaves_an_unwrapped_argv_alone(self):
        assert seccomp.detach(["bwrap", "--", "true"]) == ["bwrap", "--", "true"]

    def test_the_off_switch_drops_the_filter(self, monkeypatch):
        monkeypatch.setenv(seccomp.ENV_DISABLE, "off")
        assert seccomp.profile_path(seccomp.PROFILE_NO_INET) is None
        monkeypatch.setenv(seccomp.ENV_DISABLE, "1")
        assert seccomp.profile_path(seccomp.PROFILE_NO_INET) is not None


@needs_bwrap
class TestEnforcement:
    def test_no_inet_refuses_internet_sockets_and_keeps_unix_ones(self):
        """AF_UNIX must stay allowed: bwrap applies --seccomp before exec, so a
        filter cannot tell our own forwarder from the command it wraps, and the
        forwarder reaches the proxy over a Unix socket."""
        out = _run("no-inet", ["python3", "-c", _PROBE]).stdout
        assert "AF_INET denied 97" in out       # EAFNOSUPPORT
        assert "AF_UNIX allowed" in out
        assert "SOCK_RAW denied 1" in out       # EPERM
        assert "AF_NETLINK denied 1" in out

    def test_proxied_allows_inet_for_the_forwarder_but_not_raw_packets(self):
        out = _run("proxied", ["python3", "-c", _PROBE]).stdout
        assert "AF_INET allowed" in out
        assert "SOCK_RAW denied 1" in out
        assert "AF_NETLINK denied 1" in out

    @pytest.mark.parametrize("profile", ["no-inet", "proxied"])
    def test_namespace_and_tracing_syscalls_are_refused(self, profile):
        out = _run(profile, ["python3", "-c", """
import ctypes, os
try:
    os.unshare(os.CLONE_NEWNS)
    print("unshare allowed")
except OSError as exc:
    print("unshare denied", exc.errno)
libc = ctypes.CDLL(None, use_errno=True)
ctypes.set_errno(0)
rc = libc.ptrace(0, 0, 0, 0)   # PTRACE_TRACEME
print("ptrace", "denied" if rc == -1 else "allowed", ctypes.get_errno())
"""]).stdout
        assert "unshare denied 1" in out
        assert "ptrace denied 1" in out

    def test_ordinary_commands_still_run(self):
        r = _run("no-inet", ["/bin/echo", "hello"])
        assert r.returncode == 0 and r.stdout.strip() == "hello"

    def test_no_new_privs_is_already_set_without_any_filter(self):
        """The handoff listed seccomp and no_new_privs together as "neither is
        done". Half of that was wrong: bwrap sets NoNewPrivs on its own, so
        this needed an assertion, not an implementation."""
        out = _run(None, ["grep", "^NoNewPrivs:", "/proc/self/status"]).stdout
        assert out.split()[1] == "1"

    def test_the_filter_is_actually_loaded(self):
        out = _run("no-inet", ["grep", "-E", "^(Seccomp|Seccomp_filters):",
                               "/proc/self/status"]).stdout
        assert "Seccomp:\t2" in out            # 2 = SECCOMP_MODE_FILTER
        assert "Seccomp_filters:\t1" in out


@needs_bwrap
class TestRuntimes:
    @pytest.mark.skipif(shutil.which("java") is None, reason="no JVM")
    @pytest.mark.parametrize("profile", ["no-inet", "proxied"])
    def test_jvm_starts_under_filter(self, profile):
        """Necessary, not sufficient — `java -version` has passed while MS-GF+
        died on java.security. The real judgement is a search that runs."""
        r = _run(profile, ["java", "-version"])
        assert r.returncode == 0, r.stderr

    @pytest.mark.skipif(shutil.which("wine") is None, reason="no wine")
    @pytest.mark.parametrize("profile", ["no-inet", "proxied"])
    def test_wine_runs_under_the_committed_filters(self, profile):
        r = _run(profile, ["wine", "--version"])
        assert r.returncode == 0, r.stderr
        assert "wine" in r.stdout.lower()

    @needs_libseccomp
    @pytest.mark.skipif(shutil.which("wine") is None, reason="no wine")
    def test_wine_needs_multiarch_filter(self, tmp_path, monkeypatch):
        """The measurement behind `seccomp_arch_add`, kept as a test.

        libseccomp emits rules for the calling architecture only, and seccomp
        KILLs anything from another one. wine's 32-bit thunks are another one:
        under a native-only filter `wine --version` dies with SIGSYS and prints
        nothing, which would have taken four registered tools down silently.
        """
        if _wine_is_64bit_only():       # probed here, not at collection
            pytest.skip("wine32 is not installed: wine issues no 32-bit system calls here, so a "
                        "native-only filter cannot make it die (a host difference, not a filter result)")
        import gen_seccomp_bpf

        monkeypatch.setattr(gen_seccomp_bpf, "EXTRA_ARCHES", ())
        native_only = tmp_path / "native-only.bpf"
        native_only.write_bytes(gen_seccomp_bpf.generate("no-inet"))

        broken = _run(str(native_only), ["wine", "--version"])
        assert broken.returncode == -31 or broken.returncode == 159, (
            f"expected SIGSYS, got rc={broken.returncode}: {broken.stdout!r}")
        assert "wine" not in broken.stdout.lower()

        # ...and the committed filter, which has the architectures, does not.
        assert _run("no-inet", ["wine", "--version"]).returncode == 0
