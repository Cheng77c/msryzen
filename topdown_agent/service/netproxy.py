"""Host-side allowlisting HTTP CONNECT proxy, and the plumbing that reaches it.

Both sandboxes run with ``--unshare-net`` unconditionally, so nothing inside
them has a route to anywhere. A run that is allowed out gets exactly one:

    command  →  HTTP(S)_PROXY=127.0.0.1:3128
             →  forwarder inside the sandbox (service/sandbox_bridge.py)
             →  /run/td/net.sock  (a --bind of a host Unix socket)
             →  this module, on the host
             →  the origin server

The socket is the only hole in the namespace, and it speaks one protocol:
CONNECT to a host this deployment listed. Nothing else is reachable — not the
host's loopback (the agent server, Postgres, viewer-TD), not the private
network, not an IP typed as a literal to dodge the name check.

Same shape as Codex's managed-proxy mode ("--unshare-net plus an internal
TCP->UDS->TCP routing bridge so tool traffic reaches only configured proxy
endpoints", codex-rs/linux-sandbox/README.md:88-90), and the policy rules are
its rules: deny wins over allow, ``*.x.com`` matches subdomains only, a bare
``*`` is refused (network-proxy/README.md:216-217).

What this does NOT defend against: DNS rebinding. The proxy resolves the name
itself and dials the address it resolved — so the *origin* cannot be swapped
between our check and our connect — but a name whose TTL flips to a private
address on the next lookup gets a fresh decision each time, and nothing here
pins the earlier answer. Codex says the same of its own proxy
(network-proxy/README.md:236-238). Stated, not silently assumed away.
"""
from __future__ import annotations

import asyncio
import ipaddress
import logging
import os
import socket
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


# ── where things sit inside a sandbox ────────────────────────────────────────
# /run is masked with a tmpfs first: under `--ro-bind / /` bwrap cannot mkdir a
# mount point on the read-only root ("Can't mkdir /run/td: Read-only file
# system", measured on bubblewrap 0.9.0), but it can create one inside a tmpfs
# it just mounted. The tool sandbox builds its root from scratch and does not
# bind /run at all, so the tmpfs costs it nothing.
SANDBOX_RUN_DIR = "/run/td"
SANDBOX_SOCKET = f"{SANDBOX_RUN_DIR}/net.sock"
SANDBOX_BRIDGE = f"{SANDBOX_RUN_DIR}/bridge.py"

# The port the in-sandbox forwarder listens on, i.e. what HTTP_PROXY names.
DEFAULT_PROXY_PORT = 3128

ENV_PROXY_SOCKET = "STUDIO_NET_PROXY_SOCKET"
ENV_PROXY_PORT = "STUDIO_SANDBOX_PROXY_PORT"

# How long the liveness probe waits to be accepted. This is a local Unix socket:
# either someone is listening or the kernel refuses at once, so the timeout only
# bounds a proxy that is wedged rather than dead.
_PROBE_TIMEOUT_S = 0.5

#: Why the in-sandbox bridge refused — said in a response header as well as in
#: the body. `curl -sI` prints only the headers, and that is exactly how the
#: reason went missing: the agent saw a bare 502, read it as "the internet is
#: unreachable", and never tested the download it had been sent to test.
EGRESS_HEADER = "X-Sandbox-Egress"
EGRESS_PROXY_UNREACHABLE = "proxy-unreachable"
#: The same fact in the body, for a command that did not ask for headers.
EGRESS_BODY = "sandbox proxy socket is not reachable"

#: What the tools add to their result when they recognise either of the two.
EGRESS_NOTE = (
    "this deployment's egress proxy is not running, so the request never left "
    "the sandbox. This is not the target site being unreachable, and not a "
    "domain the allowlist refused — retrying, or trying a different URL, will "
    "not help. Say that the egress proxy is down rather than concluding that "
    "the network is."
)


def egress_failure_note(text: str) -> str:
    """``EGRESS_NOTE`` when *text* carries the bridge's proxy-unreachable answer.

    Either half counts, because which one a command sees depends on how it was
    invoked: `curl -sI` keeps the headers and throws the body away, a plain
    `curl` does the opposite.
    """
    if not text:
        return ""
    if EGRESS_HEADER.lower() in text.lower() or EGRESS_BODY in text:
        return EGRESS_NOTE
    return ""


def proxy_socket() -> str | None:
    """The host Unix socket to bridge in, or None when this deployment has none.

    A path that is set but not a live socket reads as None: binding a missing
    path would abort bwrap, and binding a regular file would hand the sandbox a
    proxy that accepts nothing. Absent means "no egress", which is the safe
    direction.

    "Live" is measured by connecting, not by `stat`. A proxy that exits leaves
    its socket file behind; `S_ISSOCK` goes on answering yes, sandboxes go on
    being bridged to an address nothing is listening on, and every command comes
    back as one bare 502 that reads like a broken internet. On a local
    socket the connect is a syscall pair, and it is the only check that tells
    the two apart.
    """
    raw = os.environ.get(ENV_PROXY_SOCKET, "").strip()
    if not raw:
        return None
    path = os.path.expanduser(raw)
    try:
        import stat
        if not stat.S_ISSOCK(os.stat(path).st_mode):
            raise OSError("not a socket")
    except OSError:
        logger.warning(
            "netproxy: %s=%s is not a live Unix socket — sandboxes stay offline",
            ENV_PROXY_SOCKET, raw)
        return None
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
            probe.settimeout(_PROBE_TIMEOUT_S)
            probe.connect(path)
    except OSError as exc:
        logger.warning(
            "netproxy: %s=%s exists but nothing is listening (%s) — "
            "sandboxes stay offline", ENV_PROXY_SOCKET, raw, exc)
        return None
    return path


def proxy_port() -> int:
    raw = os.environ.get(ENV_PROXY_PORT, "").strip()
    if raw.isdigit() and 0 < int(raw) < 65536:
        return int(raw)
    return DEFAULT_PROXY_PORT


def bridge_source() -> str:
    """Host path of the in-sandbox forwarder script."""
    return str(Path(__file__).resolve().parent / "sandbox_bridge.py")


def sandbox_mount_args(socket_path: str) -> list[str]:
    """bwrap arguments that put the socket and the forwarder inside the sandbox.

    Must be emitted AFTER the root bind (or the root masks the tmpfs) and
    BEFORE the deny-read masks: the forwarder lives under the deployment tree,
    which the B-tier read denies cover with a tmpfs. bwrap applies operations in
    order, so binding the script first keeps the copy at /run/td/bridge.py while
    its source disappears.
    """
    return [
        "--tmpfs", "/run",
        "--bind", socket_path, SANDBOX_SOCKET,
        "--ro-bind", bridge_source(), SANDBOX_BRIDGE,
    ]


def sandbox_env_args(port: int | None = None) -> list[str]:
    """`--setenv` pairs pointing the usual suspects at the in-sandbox forwarder.

    Both cases are set because the ecosystem is split: curl and most C programs
    read the lowercase names, requests/pip and the JVM read either. NO_PROXY is
    set *empty* rather than left unset — an empty value bypasses nothing, while
    an inherited one would carve a hole we did not choose (and --clearenv has
    already dropped the host's).
    """
    url = f"http://127.0.0.1:{port or proxy_port()}"
    args: list[str] = []
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        args += ["--setenv", name, url]
    for name in ("NO_PROXY", "no_proxy"):
        args += ["--setenv", name, ""]
    return args


def bridge_prelude(port: int | None = None) -> str:
    """Shell that starts the forwarder and returns once its port is listening.

    ``sandbox_bridge.py`` binds and listens before it forks, so this is a plain
    synchronous call with no sleep and no readiness poll — the port is up the
    moment the command returns. A failure warns and lets the real command run:
    the command may not need the network at all, and killing it here would turn
    a degraded proxy into a broken sandbox.
    """
    return (
        f"python3 {SANDBOX_BRIDGE} {SANDBOX_SOCKET} {port or proxy_port()} "
        f'|| echo "sandbox: network bridge failed to start" >&2\n'
    )


# ── policy ──────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class NetworkPolicy:
    """Which hosts a sandboxed command may reach. Parsed from `[network]`."""

    enabled: bool = False
    allow: tuple[str, ...] = ()
    deny: tuple[str, ...] = ()

    @classmethod
    def from_toml(cls, data: dict) -> "NetworkPolicy":
        section = data.get("network", {})
        if not isinstance(section, dict):
            return cls()
        def _hosts(key: str) -> tuple[str, ...]:
            raw = section.get(key, [])
            if not isinstance(raw, list):
                return ()
            out = []
            for entry in raw:
                host = str(entry).strip().lower().rstrip(".")
                if not host:
                    continue
                if host == "*":
                    # Codex refuses it too (network-proxy/README.md:216). An
                    # allowlist that allows everything is a disabled allowlist
                    # wearing the word "allow", and nothing in the UI would say so.
                    logger.warning("netproxy: '*' is not an accepted host pattern — ignored")
                    continue
                out.append(host)
            return tuple(dict.fromkeys(out))
        return cls(
            enabled=bool(section.get("enabled", False)),
            allow=_hosts("allow"),
            deny=_hosts("deny"),
        )

    def decide(self, host: str) -> tuple[bool, str]:
        """(allowed, reason) for a hostname. Deny wins; an IP literal never wins.

        An IP literal is refused outright rather than checked against the
        allowlist: the allowlist is a list of *names*, and a literal is how a
        command asks to skip the name check — including the interesting ones,
        127.0.0.1 and 10.x.
        """
        if not self.enabled:
            return False, "network policy is disabled"
        name = host.strip().lower().rstrip(".")
        if not name:
            return False, "empty host"
        if _is_ip_literal(name):
            return False, "IP literals are not accepted; name a host"
        if any(_matches(name, p) for p in self.deny):
            return False, "host is on the deny list"
        if any(_matches(name, p) for p in self.allow):
            return True, "host is on the allow list"
        return False, "host is not on the allow list"


def _is_ip_literal(host: str) -> bool:
    try:
        ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        return False
    return True


def _matches(host: str, pattern: str) -> bool:
    """Exact hostname, or `*.suffix` meaning subdomains of `suffix` only.

    `*.x.com` deliberately does not match `x.com`: a deployment that wants the
    apex lists it as well. Silently folding the two in is how an allowlist for
    a CDN ends up covering the site that owns it.
    """
    if pattern.startswith("*."):
        return host.endswith(pattern[1:])
    return host == pattern


def is_public_address(ip: str) -> bool:
    """Whether an address is on the public internet, and nothing nearer."""
    try:
        addr = ipaddress.ip_address(ip)
    except ValueError:
        return False
    return not (addr.is_loopback or addr.is_private or addr.is_link_local
                or addr.is_reserved or addr.is_multicast or addr.is_unspecified)


class PolicyFile:
    """The `[network]` section of a TOML file, reloaded when the file changes.

    Reloaded by mtime on each request rather than on a signal or a restart: the
    whole point of an allowlist is that an operator can widen it while a long
    run is in flight, and a restart would drop every tunnel that run holds open.
    """

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._mtime: float | None = None
        self._policy = NetworkPolicy()
        self._loaded = False

    @property
    def path(self) -> Path:
        return self._path

    def current(self) -> NetworkPolicy:
        try:
            mtime = self._path.stat().st_mtime
        except OSError:
            if self._loaded:
                logger.warning("netproxy: %s disappeared — keeping the last policy",
                               self._path)
            self._loaded = True
            return self._policy
        if self._loaded and mtime == self._mtime:
            return self._policy
        try:
            data = tomllib.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:  # ValueError: bad TOML and bad UTF-8 alike
            # A broken edit must not silently widen anything, and must not
            # break the tunnels already running: keep what was last valid.
            # type only: the parser's message quotes text from the file
            logger.warning("netproxy: cannot read %s (%s) — keeping the last policy",
                           self._path, type(exc).__name__)
            self._mtime = mtime
            self._loaded = True
            return self._policy
        self._policy = NetworkPolicy.from_toml(data)
        self._mtime = mtime
        self._loaded = True
        logger.info("netproxy: policy loaded from %s (enabled=%s, %d allow, %d deny)",
                    self._path, self._policy.enabled,
                    len(self._policy.allow), len(self._policy.deny))
        return self._policy


# ── the proxy itself ────────────────────────────────────────────────────────

_HEADER_TIMEOUT = 10.0
_CONNECT_TIMEOUT = 15.0
_MAX_HEADERS = 64


async def _pipe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        while True:
            chunk = await reader.read(65536)
            if not chunk:
                break
            writer.write(chunk)
            await writer.drain()
    except (OSError, asyncio.IncompleteReadError):
        pass
    finally:
        if not writer.is_closing():
            writer.close()


def _deny(writer: asyncio.StreamWriter, status: str, body: str) -> None:
    writer.write(f"HTTP/1.1 {status}\r\nContent-Length: {len(body)}\r\n"
                 f"Connection: close\r\n\r\n{body}".encode("latin1", "replace"))


class ProxyServer:
    """An HTTP CONNECT proxy on a Unix socket, gated by a PolicyFile."""

    def __init__(self, policy: PolicyFile) -> None:
        self._policy = policy

    async def handle(self, reader: asyncio.StreamReader,
                     writer: asyncio.StreamWriter) -> None:
        upstream_writer: asyncio.StreamWriter | None = None
        try:
            request = await asyncio.wait_for(reader.readline(), _HEADER_TIMEOUT)
            if not request.strip():
                # `proxy_socket`'s liveness probe: connects, sends nothing,
                # closes — once per sandbox build. Reported as a policy event it
                # would bury the denials that actually mean something.
                return
            for _ in range(_MAX_HEADERS):
                header = await asyncio.wait_for(reader.readline(), _HEADER_TIMEOUT)
                if header in (b"\r\n", b"\n", b""):
                    break
            parts = request.decode("latin1", "replace").split()
            if len(parts) < 2 or parts[0].upper() != "CONNECT":
                # Only CONNECT. A plain `GET http://host/path` would make this
                # an origin-rewriting proxy, with a second parser and a second
                # policy surface, for traffic that should be TLS anyway.
                _deny(writer, "405 Method Not Allowed", "this proxy speaks CONNECT only\n")
                logger.warning("netproxy deny: non-CONNECT request %r", parts[:2])
                return
            host, _, port_text = parts[1].rpartition(":")
            host = host.strip("[]")
            if not host or not port_text.isdigit():
                _deny(writer, "400 Bad Request", "expected host:port\n")
                return
            port = int(port_text)

            allowed, reason = self._policy.current().decide(host)
            if not allowed:
                _deny(writer, "403 Forbidden", f"{reason}\n")
                logger.warning("netproxy deny %s:%d — %s", host, port, reason)
                return

            try:
                infos = await asyncio.get_running_loop().getaddrinfo(
                    host, port, type=socket.SOCK_STREAM)
            except (OSError, socket.gaierror) as exc:
                _deny(writer, "502 Bad Gateway", f"cannot resolve {host}\n")
                logger.warning("netproxy deny %s:%d — DNS failed (%s)", host, port, exc)
                return
            addresses = [info[4][0] for info in infos]
            private = [ip for ip in addresses if not is_public_address(ip)]
            if private or not addresses:
                # Checked even for an allowlisted name: "localhost" in the
                # allowlist, or any name an operator controls, is otherwise a
                # direct path to whatever the host has bound on loopback.
                _deny(writer, "403 Forbidden",
                      f"{host} resolves to a non-public address\n")
                logger.warning("netproxy deny %s:%d — resolves to %s",
                               host, port, private or "nothing")
                return

            # Every resolved address in turn, not just the first: getaddrinfo
            # puts IPv6 ahead of IPv4 on a dual-stack host, and a host with no
            # IPv6 route then fails on an address the origin is not even
            # listening on. Each one was checked public above.
            upstream_reader = None
            chosen = ""
            last_error: Exception | None = None
            for ip in addresses:
                try:
                    upstream_reader, upstream_writer = await asyncio.wait_for(
                        asyncio.open_connection(ip, port), _CONNECT_TIMEOUT)
                    chosen = ip
                    break
                except (OSError, asyncio.TimeoutError) as exc:
                    last_error = exc
            if upstream_reader is None:
                _deny(writer, "502 Bad Gateway", f"cannot reach {host}:{port}\n")
                logger.warning("netproxy deny %s:%d — upstream failed (%s)",
                               host, port, last_error)
                return
            writer.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
            await writer.drain()
            logger.info("netproxy allow %s:%d -> %s", host, port, chosen)
            await asyncio.gather(_pipe(reader, upstream_writer),
                                 _pipe(upstream_reader, writer))
        except (OSError, asyncio.TimeoutError, asyncio.IncompleteReadError) as exc:
            logger.debug("netproxy: connection ended (%s)", exc)
        finally:
            for w in (upstream_writer, writer):
                if w is not None and not w.is_closing():
                    w.close()


async def serve(socket_path: str | Path, policy: PolicyFile) -> asyncio.AbstractServer:
    """Start the proxy on `socket_path` and return the (already serving) server.

    A stale socket file is removed first — the previous process's, after a
    crash — because bind() on an existing path fails with EADDRINUSE whether or
    not anything is listening. 0600 so only this user's sandboxes can reach it.
    """
    path = Path(socket_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    server = await asyncio.start_unix_server(ProxyServer(policy).handle, path=str(path))
    os.chmod(path, 0o600)
    logger.info("netproxy: listening on %s", path)
    return server


async def _main(socket_path: str, config_path: str) -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    server = await serve(socket_path, PolicyFile(config_path))
    async with server:
        await server.serve_forever()
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(f"usage: python3 -m {__spec__.name if __spec__ else 'netproxy'} "
              "<socket-path> <tool_service.toml>", file=sys.stderr)
        raise SystemExit(2)
    raise SystemExit(asyncio.run(_main(sys.argv[1], sys.argv[2])))
