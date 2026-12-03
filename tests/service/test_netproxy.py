"""The sandbox's only way out, and everything it must refuse.

The claim under test is not "there is a proxy" — it is that the six things the
spike measured stay true once the spike is production code (design §6.4):

  1. an allowlisted host tunnels
  2. a host that is not on the list is refused
  3. a host that *is* on the list but resolves to 127.0.0.1 is refused anyway
  4. an IP literal is refused
  5. inside the sandbox, a direct connection to the host's loopback has no route
  6. inside the sandbox, a direct connection to the internet cannot even resolve

The first case cannot use a real origin server without putting the internet in
the test suite, and it cannot use a local one either, because a local one is
exactly what case 3 exists to refuse. So it patches the one predicate that
separates them — `is_public_address` — and case 3 tests that predicate for real.
"""
from __future__ import annotations

import asyncio
import os
import shutil
import socket
import subprocess
import time
from pathlib import Path

import pytest


from topdown_agent.service import netproxy
from topdown_agent.service import sandbox as sandbox_mod

needs_bwrap = pytest.mark.skipif(shutil.which("bwrap") is None,
                                 reason="bubblewrap not installed")


def _policy_file(tmp_path: Path, body: str) -> netproxy.PolicyFile:
    path = tmp_path / "tool_service.toml"
    path.write_text(body, encoding="utf-8")
    return netproxy.PolicyFile(path)


# ── policy ──────────────────────────────────────────────────────────────────

class TestPolicy:
    def test_an_exact_host_matches_only_itself(self):
        p = netproxy.NetworkPolicy(enabled=True, allow=("pypi.org",))
        assert p.decide("pypi.org")[0] is True
        assert p.decide("PyPI.org.")[0] is True          # case and trailing dot
        assert p.decide("files.pypi.org")[0] is False

    def test_a_wildcard_matches_subdomains_and_not_the_apex(self):
        """Folding the apex in is how an allowlist for a CDN quietly covers the
        site that owns it. A deployment that wants both lists both."""
        p = netproxy.NetworkPolicy(enabled=True, allow=("*.pythonhosted.org",))
        assert p.decide("files.pythonhosted.org")[0] is True
        assert p.decide("a.b.pythonhosted.org")[0] is True
        assert p.decide("pythonhosted.org")[0] is False

    def test_deny_beats_allow(self):
        p = netproxy.NetworkPolicy(enabled=True, allow=("*.example.com",),
                                   deny=("evil.example.com",))
        assert p.decide("ok.example.com")[0] is True
        assert p.decide("evil.example.com")[0] is False

    def test_a_bare_star_is_not_an_accepted_pattern(self):
        """An allowlist that allows everything is a disabled allowlist wearing
        the word `allow`, and nothing in the UI would say so."""
        p = netproxy.NetworkPolicy.from_toml(
            {"network": {"enabled": True, "allow": ["*", "pypi.org"]}})
        assert p.allow == ("pypi.org",)
        assert p.decide("example.com")[0] is False

    def test_a_disabled_policy_allows_nothing(self):
        p = netproxy.NetworkPolicy(enabled=False, allow=("pypi.org",))
        allowed, reason = p.decide("pypi.org")
        assert allowed is False and "disabled" in reason

    def test_an_ip_literal_never_matches(self):
        """A literal is how a command asks to skip the name check — including
        for the interesting names, 127.0.0.1 and 10.x."""
        p = netproxy.NetworkPolicy(enabled=True, allow=("127.0.0.1", "10.0.0.1"))
        for literal in ("127.0.0.1", "10.0.0.1", "::1"):
            allowed, reason = p.decide(literal)
            assert allowed is False and "IP literal" in reason


@pytest.mark.parametrize("ip,public", [
    ("8.8.8.8", True), ("151.101.0.223", True), ("2606:4700::1", True),
    ("127.0.0.1", False), ("::1", False),
    ("10.1.2.3", False), ("192.168.0.1", False), ("172.16.5.5", False),
    ("169.254.1.1", False), ("0.0.0.0", False), ("224.0.0.1", False),
    ("fc00::1", False), ("not-an-ip", False),
])
def test_is_public_address(ip, public):
    assert netproxy.is_public_address(ip) is public


class TestHotReload:
    def test_a_widened_allowlist_takes_effect_without_a_restart(self, tmp_path):
        """A long run holds open tunnels; restarting to widen the list would
        drop them."""
        pf = _policy_file(tmp_path, '[network]\nenabled = true\nallow = ["a.com"]\n')
        assert pf.current().decide("b.com")[0] is False
        time.sleep(0.01)
        pf.path.write_text('[network]\nenabled = true\nallow = ["a.com", "b.com"]\n',
                           encoding="utf-8")
        os.utime(pf.path, (time.time() + 1, time.time() + 1))
        assert pf.current().decide("b.com")[0] is True

    def test_a_broken_edit_keeps_the_last_good_policy(self, tmp_path):
        """A half-saved TOML must neither widen anything nor break the runs
        already in flight."""
        pf = _policy_file(tmp_path, '[network]\nenabled = true\nallow = ["a.com"]\n')
        assert pf.current().decide("a.com")[0] is True
        pf.path.write_text("[network\nenabled = true", encoding="utf-8")
        os.utime(pf.path, (time.time() + 1, time.time() + 1))
        assert pf.current().decide("a.com")[0] is True

    def test_the_shipped_config_parses(self):
        """tool_service.toml is the file operators edit; a typo there is silent."""
        root = Path(sandbox_mod.DEPLOYMENT_ROOT) / "tool_service.toml"
        policy = netproxy.PolicyFile(root).current()
        assert policy.enabled is False, "egress must be opt-in per deployment"
        assert "pypi.org" in policy.allow


# ── the proxy, over a real Unix socket ──────────────────────────────────────

async def _connect_via(sock_path: Path, target: str) -> tuple[str, str]:
    """Send one CONNECT over the proxy socket; return (status line, body)."""
    reader, writer = await asyncio.open_unix_connection(str(sock_path))
    try:
        writer.write(f"CONNECT {target} HTTP/1.1\r\nHost: {target}\r\n\r\n".encode())
        await writer.drain()
        raw = await asyncio.wait_for(reader.read(4096), timeout=10)
    finally:
        writer.close()
    text = raw.decode("latin1", "replace")
    head, _, body = text.partition("\r\n\r\n")
    return head.splitlines()[0] if head else "", body


@pytest.fixture
async def origin():
    """A TCP server standing in for the origin. Yields (port, received)."""
    received: list[bytes] = []

    async def handle(reader, writer):
        received.append(await reader.read(64))
        writer.write(b"HTTP/1.1 200 OK\r\n\r\n")
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    async with server:
        yield port, received


@pytest.fixture
async def proxy(tmp_path):
    """The proxy, serving on a socket in tmp_path, with a policy file beside it."""
    started: list = []

    async def start(body: str):
        pf = _policy_file(tmp_path, body)
        sock = tmp_path / "net.sock"
        server = await netproxy.serve(sock, pf)
        started.append(server)
        return sock

    yield start
    for server in started:
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
class TestProxyDecisions:
    async def test_allowlisted_domain_tunnels(self, proxy, origin, monkeypatch):
        """The happy path, with the public-address check stubbed so the origin
        can be local. The check itself is tested for real just below."""
        port, received = origin
        monkeypatch.setattr(netproxy, "is_public_address", lambda _ip: True)
        sock = await proxy('[network]\nenabled = true\nallow = ["localhost"]\n')
        reader, writer = await asyncio.open_unix_connection(str(sock))
        writer.write(f"CONNECT localhost:{port} HTTP/1.1\r\n\r\n".encode())
        await writer.drain()
        status = (await asyncio.wait_for(reader.readline(), 10)).decode()
        assert "200" in status
        # And it is a tunnel, not just a 200: bytes cross in both directions.
        await reader.readline()
        writer.write(b"HEAD / HTTP/1.0\r\n\r\n")
        await writer.drain()
        echoed = await asyncio.wait_for(reader.read(64), 10)
        writer.close()
        assert echoed.startswith(b"HTTP/1.1 200 OK")
        assert received and received[0].startswith(b"HEAD /")

    async def test_domain_not_in_allowlist_is_refused(self, proxy):
        sock = await proxy('[network]\nenabled = true\nallow = ["pypi.org"]\n')
        status, body = await _connect_via(sock, "github.com:443")
        assert "403" in status and "allow list" in body

    async def test_hostname_resolving_to_private_ip_is_refused(self, proxy):
        """Even on the allowlist. Otherwise any name an operator controls is a
        direct path to whatever the host has bound on loopback."""
        sock = await proxy('[network]\nenabled = true\nallow = ["localhost"]\n')
        status, body = await _connect_via(sock, "localhost:9")
        assert "403" in status and "non-public" in body

    async def test_loopback_literal_is_refused(self, proxy):
        sock = await proxy('[network]\nenabled = true\nallow = ["127.0.0.1"]\n')
        status, body = await _connect_via(sock, "127.0.0.1:9")
        assert "403" in status and "IP literal" in body

    async def test_a_disabled_policy_refuses_everything(self, proxy):
        sock = await proxy('[network]\nenabled = false\nallow = ["pypi.org"]\n')
        status, _ = await _connect_via(sock, "pypi.org:443")
        assert "403" in status

    async def test_only_connect_is_spoken(self, proxy):
        """A plain `GET http://host/path` would need a second parser and a
        second policy surface, for traffic that should be TLS anyway."""
        sock = await proxy('[network]\nenabled = true\nallow = ["pypi.org"]\n')
        reader, writer = await asyncio.open_unix_connection(str(sock))
        writer.write(b"GET http://pypi.org/ HTTP/1.1\r\n\r\n")
        await writer.drain()
        status = (await asyncio.wait_for(reader.readline(), 10)).decode()
        writer.close()
        assert "405" in status


# ── the sandbox end: what a command can actually reach ──────────────────────

def _bash_argv(workspace: Path, command: str, *, network: bool) -> list[str]:
    return sandbox_mod.build_bwrap_argv(
        bwrap=shutil.which("bwrap") or "bwrap",
        command=command,
        allow_write=[str(workspace)],
        deny_read=[],
        deny_write=[],
        cwd=str(workspace),
        unshare_pid=True,
        fresh_proc=sandbox_mod.fresh_proc_mountable(shutil.which("bwrap") or "bwrap"),
        allow_network=network,
        empty_dir=str(workspace),
    )


@needs_bwrap
class TestInsideTheSandbox:
    def test_direct_connect_has_no_route(self, tmp_path):
        """Case 5 and 6: the namespace is empty, so the host's loopback is not
        there to be reached and no name can be resolved."""
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        port = listener.getsockname()[1]
        try:
            argv = _bash_argv(tmp_path, f"""python3 - <<'EOF'
import socket
for target in (("127.0.0.1", {port}), ("pypi.org", 443)):
    try:
        socket.create_connection(target, timeout=5).close()
        print("REACHED", target[0])
    except OSError as exc:
        print("refused", target[0], type(exc).__name__)
EOF""", network=False)
            out = subprocess.run(argv, capture_output=True, text=True, timeout=120)
        finally:
            listener.close()
        assert "REACHED" not in out.stdout, out.stdout
        assert out.stdout.count("refused") == 2, out.stdout + out.stderr

    @pytest.mark.asyncio
    async def test_the_bridge_carries_the_policy_into_the_sandbox(
            self, tmp_path, proxy, origin, monkeypatch):
        """End to end: the forwarder starts, HTTP_PROXY points at it, and the
        host's allowlist is what answers — an allowed host tunnels and a denied
        one comes back 403 from inside an empty network namespace."""
        port, _ = origin
        monkeypatch.setattr(netproxy, "is_public_address", lambda _ip: True)
        sock = await proxy('[network]\nenabled = true\nallow = ["localhost"]\n')
        monkeypatch.setenv(netproxy.ENV_PROXY_SOCKET, str(sock))

        workspace = tmp_path / "ws"
        workspace.mkdir()
        probe = f"""python3 - <<'EOF'
import os, socket
def probe(target):
    s = socket.create_connection(("127.0.0.1", {netproxy.proxy_port()}), timeout=10)
    s.sendall(("CONNECT %s HTTP/1.1\\r\\n\\r\\n" % target).encode())
    print(target, s.recv(200).decode("latin1", "replace").splitlines()[0])
    s.close()
print("HTTP_PROXY", os.environ.get("HTTP_PROXY"))
probe("localhost:{port}")
probe("github.com:443")
EOF"""
        argv = _bash_argv(workspace, probe, network=True)
        proc = await asyncio.create_subprocess_exec(
            *argv, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
        raw, _ = await asyncio.wait_for(proc.communicate(), timeout=120)
        out = raw.decode()
        assert f"HTTP_PROXY http://127.0.0.1:{netproxy.proxy_port()}" in out, out
        assert f"localhost:{port} HTTP/1.1 200" in out, out
        assert "github.com:443 HTTP/1.1 403" in out, out

    @pytest.mark.asyncio
    async def test_the_tool_sandbox_reaches_the_proxy_the_same_way(
            self, tmp_path, proxy, origin, monkeypatch):
        """The tool sandbox builds its root from a read whitelist rather than a
        read-only host root, and a tool's argv is not a shell — so the bridge
        gets there by a different route and needs its own measurement."""
        from topdown_agent.service import toolsandbox

        port, _ = origin
        monkeypatch.setattr(netproxy, "is_public_address", lambda _ip: True)
        sock = await proxy('[network]\nenabled = true\nallow = ["localhost"]\n')
        monkeypatch.setenv(netproxy.ENV_PROXY_SOCKET, str(sock))

        out_dir = tmp_path / "out"
        out_dir.mkdir()
        probe = f"""
import os, socket
print("HTTP_PROXY", os.environ.get("HTTP_PROXY"))
for target in ("localhost:{port}", "github.com:443"):
    s = socket.create_connection(("127.0.0.1", {netproxy.proxy_port()}), timeout=10)
    s.sendall(("CONNECT %s HTTP/1.1\\r\\n\\r\\n" % target).encode())
    print(target, s.recv(200).decode().splitlines()[0])
    s.close()
try:
    socket.create_connection(("127.0.0.1", {port}), timeout=3).close()
    print("DIRECT REACHED")
except OSError as exc:
    print("direct refused", type(exc).__name__)
"""
        argv = toolsandbox.build_argv(
            ["python3", "-c", probe], output_root=out_dir,
            binary="/usr/bin/python3", allow_network=True)
        proc = await asyncio.create_subprocess_exec(
            *argv, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
        raw, _ = await asyncio.wait_for(proc.communicate(), timeout=120)
        text = raw.decode()
        assert f"localhost:{port} HTTP/1.1 200" in text, text
        assert "github.com:443 HTTP/1.1 403" in text, text
        # The bridge is the only way out: the same port, dialled directly, is
        # not there — the namespace is still empty.
        assert "DIRECT REACHED" not in text, text
        assert "direct refused" in text, text


# ── B35: a proxy that died must not keep looking like an egress path ────────


class TestADeadProxyIsNotAnEgressPath:
    """The host proxy exited silently; its socket file stayed on disk.

    `os.stat` still answered S_ISSOCK, so `proxy_socket` kept saying yes,
    `network_profile` kept saying "proxied", and every sandboxed command was
    bridged to an address nothing answers — coming back as one bare 502 that
    the agent read as "the internet is unreachable".
    """

    @staticmethod
    def _dead_socket(tmp_path):
        """A socket file whose listener is gone — what a crashed proxy leaves."""
        path = tmp_path / "net.sock"
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.bind(str(path))
        s.listen(1)
        s.close()
        return path

    def test_a_socket_file_nobody_listens_on_is_not_a_proxy(
            self, tmp_path, monkeypatch, caplog):
        path = self._dead_socket(tmp_path)
        assert path.is_socket(), "the stale file still looks like a socket"
        monkeypatch.setenv(netproxy.ENV_PROXY_SOCKET, str(path))
        with caplog.at_level("WARNING"):
            assert netproxy.proxy_socket() is None
        assert any("nothing is listening" in r.message for r in caplog.records)

    @pytest.mark.asyncio
    async def test_a_proxy_that_is_actually_listening_still_answers(
            self, proxy, monkeypatch):
        sock = await proxy('[network]\nenabled = true\nallow = ["pypi.org"]\n')
        monkeypatch.setenv(netproxy.ENV_PROXY_SOCKET, str(sock))
        assert netproxy.proxy_socket() == str(sock)

    def test_all_three_profiles_stay_truthful_about_a_dead_proxy(
            self, tmp_path, monkeypatch):
        """`direct` is the desktop profile: there is no proxy in it to be down,
        so a stale socket must never turn it into a proxy problem."""
        monkeypatch.setenv(netproxy.ENV_PROXY_SOCKET, str(self._dead_socket(tmp_path)))
        monkeypatch.setenv("STUDIO_SANDBOX_ALLOW_NETWORK", "1")
        monkeypatch.delenv("STUDIO_SANDBOX_PROFILE", raising=False)
        assert sandbox_mod.network_profile() == "off"
        monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "desktop")
        assert sandbox_mod.network_profile() == "direct"

    @pytest.mark.asyncio
    async def test_the_liveness_probe_is_not_logged_as_a_denial(
            self, proxy, monkeypatch, caplog):
        """The probe runs on every sandbox build. Logged as a policy event it
        would bury the real denials."""
        sock = await proxy('[network]\nenabled = true\nallow = ["pypi.org"]\n')
        monkeypatch.setenv(netproxy.ENV_PROXY_SOCKET, str(sock))
        with caplog.at_level("WARNING"):
            assert netproxy.proxy_socket() == str(sock)
            await asyncio.sleep(0.1)
        assert not [r for r in caplog.records if "non-CONNECT" in r.message]


class TestTheBridgeSaysWhyItFailed:
    """`curl -sI` shows the response headers and not the body — which is exactly
    how the reason ("sandbox proxy socket is not reachable") got lost."""

    def test_the_502_names_the_reason_in_a_header(self):
        from topdown_agent.service import sandbox_bridge
        blob = sandbox_bridge._BAD_GATEWAY.decode()
        head, _, body = blob.partition("\r\n\r\n")
        assert f"{netproxy.EGRESS_HEADER}: {netproxy.EGRESS_PROXY_UNREACHABLE}" in head
        assert netproxy.EGRESS_BODY in body
        # The bridge runs inside the sandbox and cannot import netproxy (the
        # deployment tree is tmpfs'd out from under it), so the two spellings
        # are kept in step by this test rather than by a shared constant.
        assert f"Content-Length: {len(body.encode())}" in head

    @pytest.mark.parametrize("text", [
        "HTTP/1.1 502 Bad Gateway\r\nX-Sandbox-Egress: proxy-unreachable\r\n",
        "curl: (56) Received HTTP code 502 from proxy\nsandbox proxy socket is not reachable",
    ])
    def test_either_half_of_the_answer_is_recognised(self, text):
        assert netproxy.EGRESS_NOTE == netproxy.egress_failure_note(text)

    @pytest.mark.parametrize("text", [
        "", "curl: (6) Could not resolve host: example.org",
        "HTTP/1.1 403 Forbidden\r\n\r\nhost is not on the allow list",
    ])
    def test_an_ordinary_failure_gets_no_note(self, text):
        assert netproxy.egress_failure_note(text) == ""

    def test_the_note_says_it_is_not_the_target_site(self):
        """The whole point: the model must not go looking for another URL."""
        assert "proxy" in netproxy.EGRESS_NOTE
        assert "not" in netproxy.EGRESS_NOTE
