"""Readiness probes, login-code minting, browser launch, and SSH tunnel hints."""
from __future__ import annotations

import json
import shutil
import socket
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from topdown_agent.launcher.config_gen import build_postgres_env
from topdown_agent.launcher.paths import LauncherPaths, RuntimeLayout
from topdown_agent.launcher.runner import ProcessRunner
from topdown_agent.platform_layer import launcher_posix

TOKEN_HEADER = "X-Topdown-Token"
_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class MintCodeError(RuntimeError):
    """Raised when ``POST /internal/mint-code`` fails or returns an invalid payload."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class MintCodeResult:
    """One-time browser login code returned by ``POST /internal/mint-code``."""

    code: str
    expires_at: str
    login_url: str


def http_get_status(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 2.0,
) -> int | None:
    """Send a loopback HTTP GET bypassing host proxies and return status code or None."""
    req = urllib.request.Request(url, method="GET")
    for key, val in (headers or {}).items():
        req.add_header(key, val)
    try:
        with _NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
            return int(resp.status)
    except urllib.error.HTTPError as exc:
        return int(exc.code)
    except (urllib.error.URLError, TimeoutError, OSError):
        return None


def probe_postgres_ready(
    runtime: RuntimeLayout,
    paths: LauncherPaths,
    runner: ProcessRunner,
    *,
    home: Path,
    username: str,
) -> bool:
    """Return True when ``pg_isready -h <sock> -d postgres`` succeeds."""
    env = build_postgres_env(runtime, home=home, username=username)
    result = runner.run_oneshot(
        (
            str(runtime.pg_isready_bin),
            "-h",
            str(paths.pg_sock_dir),
            "-d",
            "postgres",
            "-U",
            username,
        ),
        env=env,
        cwd=paths.run_dir,
        timeout=5.0,
    )
    return result.returncode == 0


def probe_viewer_ready(port: int) -> bool:
    """Return True when the viewer ``/health`` endpoint answers 200."""
    return http_get_status(f"http://127.0.0.1:{port}/health") == 200


def probe_backend_ready(port: int) -> bool:
    """Return True when the backend ``/ok`` endpoint answers 200."""
    return http_get_status(f"http://127.0.0.1:{port}/ok") == 200


def probe_frontend_ready(port: int, token: str) -> bool:
    """Return True when the frontend responds 2xx/3xx with the desktop token header."""
    status = http_get_status(f"http://127.0.0.1:{port}/", headers={TOKEN_HEADER: token})
    return status is not None and 200 <= status < 400


def mint_login_code(
    frontend_port: int,
    token: str,
    *,
    timeout: float = 5.0,
) -> MintCodeResult:
    """Request a single-use login code from ``POST http://127.0.0.1:<fe>/internal/mint-code``."""
    url = f"http://127.0.0.1:{frontend_port}/internal/mint-code"
    req = urllib.request.Request(url, data=b"", method="POST")
    req.add_header(TOKEN_HEADER, token)
    try:
        with _NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
            status = int(resp.status)
            body = resp.read(65536).decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        raise MintCodeError(
            f"mint-code endpoint {url} returned HTTP {exc.code}",
            status_code=int(exc.code),
        ) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise MintCodeError(f"failed to reach mint-code endpoint {url}: {exc}") from exc

    if status != 200:
        raise MintCodeError(f"mint-code endpoint {url} returned HTTP {status}", status_code=status)
    try:
        payload = json.loads(body)
    except json.JSONDecodeError as exc:
        raise MintCodeError(f"mint-code endpoint {url} returned invalid JSON") from exc
    if not isinstance(payload, dict):
        raise MintCodeError(f"mint-code endpoint {url} returned non-object JSON")
    code = payload.get("code")
    expires_at = payload.get("expires_at")
    if not isinstance(code, str) or not code or not isinstance(expires_at, str) or not expires_at:
        raise MintCodeError(f"mint-code endpoint {url} response missing 'code' or 'expires_at'")
    login_url = f"http://127.0.0.1:{frontend_port}/auth?code={code}"
    return MintCodeResult(code=code, expires_at=expires_at, login_url=login_url)


def format_ssh_hint(frontend_port: int, username: str, hostname: str | None = None) -> str:
    """Format the ``ssh -L`` forwarding command for headless server sessions."""
    host = hostname or socket.gethostname() or "host"
    return f"ssh -L {frontend_port}:127.0.0.1:{frontend_port} {username}@{host}"


def open_url_in_browser(url: str) -> bool:
    """Launch ``xdg-open <url>`` without blocking; return False if ``xdg-open`` is absent."""
    opener = shutil.which("xdg-open")
    if not opener:
        return False
    return launcher_posix.spawn_detached_quiet((opener, url))
