"""Three-tier restricted tool acquirer with fail-closed SSRF guard."""
from __future__ import annotations

import errno
import http.client
import ipaddress
import re
import secrets
import shutil
import socket
import ssl
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from topdown_agent.launcher.academic_profile import AcademicProfile, validate_academic_profile
from topdown_agent.launcher.generations import read_current_pointer
from topdown_agent.launcher.installer import InstallerDeps
from topdown_agent.launcher.manifest import (
    ReleaseManifest,
    RestrictedToolSpec,
    host_matches_allowlist,
    is_safe_relpath,
    is_valid_domain_host,
    load_release_manifest,
)
from topdown_agent.launcher.nesvilab_response import classify_nesvilab_verification_body
from topdown_agent.launcher.paths import InstallLockError, LauncherError, LauncherPaths
from topdown_agent.launcher.tool_import import (
    ImportResult,
    ReloadBackendFn,
    ToolsImportOptions,
    import_restricted_tool,
)
from topdown_agent.launcher.tool_import_link import is_archive_file
from topdown_agent.platform_layer import file_lock

DEFAULT_MAX_DOWNLOAD_BYTES = 1 << 30
DEFAULT_MAX_REDIRECTS = 5
_DEFAULT_TIMEOUT_S = 120.0
_DOWNLOAD_CHUNK_BYTES = 1 << 16
_MAX_TEXT_RESPONSE_BYTES = 64 << 10
_ERROR_SNIPPET_BYTES = 4096
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
_ERROR_CONTENT_TYPES = frozenset({"text/html", "text/plain", "application/xhtml+xml"})
_CTRL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")
_CONTENT_DISP_RE = re.compile(r'filename="?([^";\r\n]+)"?', re.IGNORECASE)

ResolverFn = Callable[[str, int], Sequence[str]]
HttpOpenerFn = Callable[[urllib.request.Request, float], Any]
ProgressFn = Callable[[int, int | None], None]


class AcquireError(LauncherError):
    """Structured error raised when restricted tool acquisition fails."""

    def __init__(
        self,
        error_code: str,
        message: str,
        *,
        next_step: str,
        official_url: str | None = None,
        license_url: str | None = None,
    ) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.message = message
        self.next_step = next_step
        self.official_url = official_url
        self.license_url = license_url


@dataclass(frozen=True)
class VerificationRequestResult:
    """Confirmation returned after submitting a Nesvilab verification request."""

    tool: str
    email: str
    message: str


def _default_resolve_host(host: str, port: int) -> tuple[str, ...]:
    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    return tuple(dict.fromkeys(str(info[4][0]) for info in infos))


def _enable_tcp_nodelay(sock: socket.socket) -> None:
    try:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    except OSError as exc:
        if exc.errno != errno.ENOPROTOOPT:
            raise


def _connect_one_ip(
    ip: str,
    port: int,
    timeout: Any,
    source_address: tuple[str, int] | None,
) -> socket.socket:
    addr = ipaddress.ip_address(ip)
    family = socket.AF_INET6 if isinstance(addr, ipaddress.IPv6Address) else socket.AF_INET
    sockaddr: tuple[Any, ...] = (ip, port, 0, 0) if family == socket.AF_INET6 else (ip, port)
    sock = socket.socket(family, socket.SOCK_STREAM)
    connected = False
    try:
        if isinstance(timeout, (int, float)):
            sock.settimeout(timeout)
        if source_address:
            sock.bind(source_address)
        sock.connect(sockaddr)
        _enable_tcp_nodelay(sock)
        connected = True
        return sock
    finally:
        if not connected:
            sock.close()


def _connect_pinned_ips(
    pinned_ips: tuple[str, ...],
    port: int,
    timeout: Any,
    source_address: tuple[str, int] | None,
) -> socket.socket:
    last_err: OSError | None = None
    for ip in pinned_ips:
        try:
            return _connect_one_ip(ip, port, timeout, source_address)
        except OSError as exc:
            last_err = exc
    if last_err is not None:
        raise last_err
    raise OSError("No validated public IP addresses available to connect")


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """HTTPS connection that dials pre-validated public IPs while verifying TLS against the original host."""

    def __init__(
        self,
        host: str,
        *,
        pinned_ips: tuple[str, ...],
        timeout: float | None = None,
        context: ssl.SSLContext | None = None,
    ) -> None:
        if timeout is None:
            super().__init__(host, context=context)
        else:
            super().__init__(host, timeout=timeout, context=context)
        self._pinned_ips = pinned_ips

    def connect(self) -> None:
        if self._tunnel_host:
            raise OSError("HTTP tunnel is not permitted for pinned HTTPS connections")
        raw_sock = _connect_pinned_ips(self._pinned_ips, self.port, self.timeout, self.source_address)
        wrapped: ssl.SSLSocket | None = None
        try:
            wrapped = self._context.wrap_socket(raw_sock, server_hostname=self.host)
        finally:
            if wrapped is None:
                raw_sock.close()
        self.sock = wrapped


class _PinnedHTTPSHandler(urllib.request.HTTPSHandler):
    """HTTPS-only handler that connects exclusively to pre-validated public IPs."""

    def __init__(self, pinned_ips: tuple[str, ...]) -> None:
        super().__init__()
        self._pinned_ips = pinned_ips

    def https_open(self, req: urllib.request.Request) -> http.client.HTTPResponse:
        pinned = self._pinned_ips

        def _make_conn(host: str, **kwargs: Any) -> _PinnedHTTPSConnection:
            return _PinnedHTTPSConnection(host, pinned_ips=pinned, **kwargs)

        return self.do_open(_make_conn, req, context=self._context)


def _open_pinned_https(
    req: urllib.request.Request,
    timeout: float,
    pinned_ips: tuple[str, ...],
) -> Any:
    """Open an HTTPS request using pre-validated public IPs without redirect or proxy handling."""
    opener = urllib.request.OpenerDirector()
    handler = _PinnedHTTPSHandler(pinned_ips)
    opener.add_handler(handler)
    req.timeout = timeout  # type: ignore[attr-defined]  # reason: urllib attaches timeout on Request
    prepared = handler.https_request(req)
    return handler.https_open(prepared)


def _default_http_open(req: urllib.request.Request, timeout: float) -> Any:
    host = urllib.parse.urlsplit(req.full_url).hostname or ""
    return _open_pinned_https(req, timeout, _default_resolve_host(host, 443))


@dataclass(frozen=True)
class AcquireDeps:
    """Injectable network, installer, and progress dependencies for offline-testable acquisition."""

    resolver: ResolverFn = _default_resolve_host
    http_opener: HttpOpenerFn = _default_http_open
    installer_deps: InstallerDeps | None = None
    reload_backend_fn: ReloadBackendFn | None = None
    timeout_s: float = _DEFAULT_TIMEOUT_S
    max_bytes: int = DEFAULT_MAX_DOWNLOAD_BYTES
    max_redirects: int = DEFAULT_MAX_REDIRECTS
    on_progress: ProgressFn | None = None
    mirror: str | None = None
    offline: str | None = None
    accept_vendor_licenses: bool = False


@dataclass(frozen=True)
class _HttpRequestSpec:
    url: str
    spec: RestrictedToolSpec
    method: str = "GET"
    body: bytes | None = None
    headers: tuple[tuple[str, str], ...] = ()


def _manual_next_step(spec: RestrictedToolSpec | None) -> str:
    if spec is not None:
        return (
            f"Download the official package from {spec.official_url} "
            "and import it locally with `msryzen tools import`."
        )
    return "Download the official package manually and import it locally with `msryzen tools import`."


def _acquire_error(
    error_code: str,
    message: str,
    spec: RestrictedToolSpec | None,
    *,
    next_step: str | None = None,
) -> AcquireError:
    return AcquireError(
        error_code,
        message,
        next_step=next_step or _manual_next_step(spec),
        official_url=spec.official_url if spec is not None else None,
        license_url=spec.license_url if spec is not None else None,
    )


def _load_restricted_spec(paths: LauncherPaths, tool_name: str) -> tuple[ReleaseManifest, RestrictedToolSpec]:
    try:
        pointer = read_current_pointer(paths.data_dir)
    except LauncherError as exc:
        raise _acquire_error("RELEASE_NOT_READY", str(exc), None) from exc
    if pointer is None:
        raise _acquire_error("NO_ACTIVE_RUNTIME", "No active MSRyzen runtime is installed.", None)
    runtime_dir = paths.data_dir / pointer.current
    try:
        manifest = load_release_manifest(runtime_dir / "release.json")
    except LauncherError as exc:
        raise _acquire_error("RELEASE_NOT_READY", str(exc), None) from exc
    spec = manifest.restricted.get(tool_name)
    if spec is None:
        raise _acquire_error("UNKNOWN_TOOL", f"Unknown restricted tool {tool_name!r}.", None)
    return manifest, spec


def _validate_url_for_ssrf(url: str, spec: RestrictedToolSpec) -> str:
    if not isinstance(url, str) or not url or _CTRL_CHAR_RE.search(url) or any(ch.isspace() for ch in url):
        raise _acquire_error("SSRF_INVALID_URL", "Download URL is empty or contains invalid characters.", spec)
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https":
        raise _acquire_error("SSRF_SCHEME_REJECTED", f"Only https:// URLs are allowed (got {parsed.scheme!r}).", spec)
    if parsed.username is not None or parsed.password is not None:
        raise _acquire_error("SSRF_CREDENTIALS_REJECTED", "URLs with embedded credentials are not allowed.", spec)
    try:
        port = parsed.port
    except ValueError as exc:
        raise _acquire_error("SSRF_INVALID_PORT", "Download URL contains an invalid port.", spec) from exc
    if port is not None and port != 443:
        raise _acquire_error("SSRF_PORT_REJECTED", f"Non-standard HTTPS port {port} is not allowed.", spec)
    host = (parsed.hostname or "").lower()
    if not is_valid_domain_host(host):
        raise _acquire_error("SSRF_HOST_REJECTED", f"Host {host!r} is not a valid public domain name.", spec)
    if not host_matches_allowlist(host, spec.allowed_download_hosts):
        raise _acquire_error(
            "SSRF_HOST_NOT_ALLOWED",
            f"Host {host!r} is not in allowed_download_hosts for {spec.name}.",
            spec,
        )
    return host


def _check_resolved_ips(host: str, deps: AcquireDeps, spec: RestrictedToolSpec) -> tuple[str, ...]:
    try:
        ips = deps.resolver(host, 443)
    except OSError as exc:
        raise _acquire_error("DNS_RESOLUTION_FAILED", f"Failed to resolve host {host!r}: {exc}", spec) from exc
    if not ips:
        raise _acquire_error("DNS_RESOLUTION_FAILED", f"DNS returned no addresses for {host!r}.", spec)
    validated = [_check_one_ip(raw_ip, host, spec) for raw_ip in ips]
    return tuple(dict.fromkeys(validated))


def _check_one_ip(raw_ip: str, host: str, spec: RestrictedToolSpec) -> str:
    cleaned = raw_ip.split("%", 1)[0]
    try:
        addr = ipaddress.ip_address(cleaned)
    except ValueError as exc:
        raise _acquire_error("SSRF_INVALID_IP", f"Invalid IP address {raw_ip!r} for {host!r}.", spec) from exc
    candidates = [addr]
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        candidates.append(addr.ipv4_mapped)
    for ip in candidates:
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
            or not ip.is_global
        ):
            raise _acquire_error(
                "SSRF_PRIVATE_IP",
                f"Refused connection to non-public IP resolved for {host!r}.",
                spec,
            )
    return str(addr)


def _open_single_hop(
    req_spec: _HttpRequestSpec,
    pinned_ips: tuple[str, ...],
    deps: AcquireDeps,
) -> tuple[int, Any, Any]:
    req = urllib.request.Request(
        req_spec.url,
        data=req_spec.body,
        headers=dict(req_spec.headers),
        method=req_spec.method,
    )
    try:
        if deps.http_opener is _default_http_open:
            resp = _open_pinned_https(req, deps.timeout_s, pinned_ips)
        else:
            resp = deps.http_opener(req, deps.timeout_s)
    except urllib.error.HTTPError as exc:
        if exc.code in _REDIRECT_STATUSES:
            return exc.code, exc.headers, exc
        raise _acquire_error(
            "HTTP_ERROR", f"Remote server returned HTTP {exc.code} for {req_spec.spec.name}.", req_spec.spec
        ) from exc
    except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
        raise _acquire_error(
            "NETWORK_ERROR", f"Network request failed for {req_spec.spec.name}: {exc}", req_spec.spec
        ) from exc
    status = int(getattr(resp, "status", 200))
    return status, getattr(resp, "headers", {}), resp


def _ssrf_open(req_spec: _HttpRequestSpec, deps: AcquireDeps) -> tuple[str, Any]:
    current_url = req_spec.url
    method = req_spec.method
    body = req_spec.body
    headers = dict(req_spec.headers)
    for hop in range(deps.max_redirects + 1):
        host = _validate_url_for_ssrf(current_url, req_spec.spec)
        pinned_ips = _check_resolved_ips(host, deps, req_spec.spec)
        hop_spec = _HttpRequestSpec(
            url=current_url,
            spec=req_spec.spec,
            method=method,
            body=body,
            headers=tuple(headers.items()),
        )
        status, resp_headers, resp = _open_single_hop(hop_spec, pinned_ips, deps)
        if status not in _REDIRECT_STATUSES:
            if not (200 <= status < 300):
                _close_quietly(resp)
                raise _acquire_error(
                    "HTTP_ERROR",
                    f"Remote server returned HTTP {status} for {req_spec.spec.name}.",
                    req_spec.spec,
                )
            return current_url, resp
        location = _header_get(resp_headers, "Location")
        _close_quietly(resp)
        if hop >= deps.max_redirects:
            raise _acquire_error(
                "TOO_MANY_REDIRECTS",
                f"Exceeded maximum redirect limit ({deps.max_redirects}).",
                req_spec.spec,
            )
        if not location:
            raise _acquire_error("INVALID_REDIRECT", "Redirect response missing Location header.", req_spec.spec)
        current_url = urllib.parse.urljoin(current_url, location)
        if status in (301, 302, 303) and method == "POST":
            method = "GET"
            body = None
            headers.pop("Content-Type", None)
    raise _acquire_error(
        "TOO_MANY_REDIRECTS",
        f"Exceeded maximum redirect limit ({deps.max_redirects}).",
        req_spec.spec,
    )


def _close_quietly(resp: Any) -> None:
    close_fn = getattr(resp, "close", None)
    if callable(close_fn):
        close_fn()


def _header_get(headers: Any, name: str) -> str | None:
    if headers is None:
        return None
    val = headers.get(name)
    if val is not None:
        return str(val)
    low = name.lower()
    if hasattr(headers, "items"):
        for k, v in headers.items():
            if str(k).lower() == low:
                return str(v)
    return None


def _parse_content_length(headers: Any) -> int | None:
    raw = _header_get(headers, "Content-Length")
    if raw is None:
        return None
    try:
        parsed = int(raw.strip())
    except ValueError:
        return None
    return parsed if parsed >= 0 else None


def _check_error_content(content_type: str, first_chunk: bytes, spec: RestrictedToolSpec) -> None:
    media = content_type.split(";", 1)[0].strip().lower()
    head = first_chunk[:_ERROR_SNIPPET_BYTES]
    low_head = head.lstrip().lower()
    looks_html = low_head.startswith((b"<!doctype html", b"<html"))
    if media not in _ERROR_CONTENT_TYPES and not looks_html:
        return
    snippet = head.decode("utf-8", errors="replace").strip()
    if "expired" in snippet.lower():
        raise _acquire_error(
            "TOKEN_EXPIRED",
            f"Verification code or download link for {spec.name} has expired.",
            spec,
            next_step="Request a new verification code or download manually from the official site.",
        )
    raise _acquire_error(
        "UNEXPECTED_ERROR_PAGE",
        f"Server returned an HTML/text error page instead of {spec.name} binary archive.",
        spec,
    )


def _choose_download_filename(url: str, headers: Any, first_chunk: bytes, spec: RestrictedToolSpec) -> str:
    disp = _header_get(headers, "Content-Disposition") or ""
    match = _CONTENT_DISP_RE.search(disp)
    candidate = Path(match.group(1).strip()).name if match else Path(urllib.parse.urlsplit(url).path).name
    if (
        candidate
        and is_safe_relpath(candidate)
        and "/" not in candidate
        and (is_archive_file(Path(candidate)) or candidate.lower().endswith((".jar", ".dll")))
    ):
        return candidate
    if first_chunk.startswith(b"PK\x03\x04"):
        return f"{spec.name}-{spec.version}.zip"
    if first_chunk.startswith(b"\x1f\x8b"):
        return f"{spec.name}-{spec.version}.tar.gz"
    if candidate and is_safe_relpath(candidate) and "/" not in candidate:
        return candidate
    return f"{spec.name}-{spec.version}.zip"


def _read_response_chunk(resp: Any, size: int, spec: RestrictedToolSpec) -> bytes:
    try:
        return bytes(resp.read(size))
    except (http.client.HTTPException, TimeoutError, OSError) as exc:
        raise _acquire_error("NETWORK_ERROR", f"Network read failed for {spec.name}: {exc}", spec) from exc


def _download_to_temp(
    url: str,
    spec: RestrictedToolSpec,
    dest_dir: Path,
    deps: AcquireDeps,
) -> Path:
    final_url, resp = _ssrf_open(_HttpRequestSpec(url=url, spec=spec), deps)
    with resp:
        headers = getattr(resp, "headers", {})
        total = _parse_content_length(headers)
        if total is not None and total > deps.max_bytes:
            raise _acquire_error(
                "DOWNLOAD_TOO_LARGE",
                f"Download size ({total} bytes) exceeds size limit ({deps.max_bytes} bytes).",
                spec,
            )
        first_chunk = _read_response_chunk(resp, _DOWNLOAD_CHUNK_BYTES, spec)
        if not first_chunk:
            raise _acquire_error("EMPTY_DOWNLOAD", f"Server returned an empty response for {spec.name}.", spec)
        _check_error_content(_header_get(headers, "Content-Type") or "", first_chunk, spec)
        filename = _choose_download_filename(final_url, headers, first_chunk, spec)
        out_path = dest_dir / filename
        _stream_chunks_to_file(resp, first_chunk, out_path, total, deps, spec)
        return out_path


def _write_response_chunks(
    resp: Any,
    first_chunk: bytes,
    fh: Any,
    total: int | None,
    deps: AcquireDeps,
    spec: RestrictedToolSpec,
) -> None:
    downloaded = 0
    chunk: bytes = first_chunk
    while chunk:
        downloaded += len(chunk)
        if downloaded > deps.max_bytes:
            raise _acquire_error(
                "DOWNLOAD_TOO_LARGE",
                f"Download exceeded size limit ({deps.max_bytes} bytes).",
                spec,
            )
        fh.write(chunk)
        if deps.on_progress is not None:
            deps.on_progress(downloaded, total)
        chunk = _read_response_chunk(resp, _DOWNLOAD_CHUNK_BYTES, spec)


def _stream_chunks_to_file(
    resp: Any,
    first_chunk: bytes,
    out_path: Path,
    total: int | None,
    deps: AcquireDeps,
    spec: RestrictedToolSpec,
) -> None:
    try:
        with open(out_path, "wb") as fh:
            _write_response_chunks(resp, first_chunk, fh, total, deps, spec)
    except AcquireError:
        out_path.unlink(missing_ok=True)
        raise
    except OSError as exc:
        out_path.unlink(missing_ok=True)
        raise _acquire_error("DOWNLOAD_WRITE_ERROR", f"Failed to write download: {exc}", spec) from exc


def _import_downloaded_artifact(
    paths: LauncherPaths,
    spec: RestrictedToolSpec,
    artifact_path: Path,
    deps: AcquireDeps,
) -> ImportResult:
    opts = ToolsImportOptions(
        source=str(artifact_path),
        mirror=deps.mirror,
        offline=deps.offline,
        accept_license=True,
        accept_vendor_licenses=deps.accept_vendor_licenses,
        expected_tool=spec.name,
    )
    try:
        return import_restricted_tool(
            paths,
            opts,
            deps=deps.installer_deps,
            reload_backend_fn=deps.reload_backend_fn,
        )
    except AcquireError:
        raise
    except (file_lock.LockTimeout, InstallLockError) as exc:
        raise _acquire_error(
            "INSTALL_LOCK_BUSY",
            str(exc),
            spec,
            next_step="Wait for the running install or import operation to finish, then retry.",
        ) from exc
    except LauncherError as exc:
        if isinstance(exc.__cause__, file_lock.LockTimeout):
            raise _acquire_error(
                "INSTALL_LOCK_BUSY",
                str(exc),
                spec,
                next_step="Wait for the running install or import operation to finish, then retry.",
            ) from exc
        raise _acquire_error("IMPORT_VERIFICATION_FAILED", str(exc), spec) from exc


def _check_required_agreements(spec: RestrictedToolSpec, accepted_agreements: Collection[str]) -> None:
    accepted = set(accepted_agreements)
    missing = [ag.id for ag in spec.agreements if ag.id not in accepted]
    if missing:
        raise _acquire_error(
            "AGREEMENTS_NOT_ACCEPTED",
            f"All required agreements for {spec.name} must be explicitly accepted; missing: {', '.join(missing)}",
            spec,
            next_step="Review and accept every required license agreement before continuing.",
        )


def _encode_multipart_form(fields: Sequence[tuple[str, str]]) -> tuple[bytes, str]:
    boundary = f"----MSRyzenForm{secrets.token_hex(12)}"
    parts: list[bytes] = []
    for name, value in fields:
        header = f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n"
        parts.append(header.encode("utf-8") + value.encode("utf-8") + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def _check_nesvilab_verification_body(body_text: str, spec: RestrictedToolSpec) -> str:
    classified = classify_nesvilab_verification_body(body_text)
    if classified.status == "institutional_email":
        raise _acquire_error(
            "INSTITUTIONAL_EMAIL_REQUIRED",
            f"Nesvilab requires an institutional email address for {spec.name}: {classified.message}",
            spec,
            next_step="Use your academic/institutional email address, or download manually from the official site.",
        )
    if classified.status == "rejected":
        raise _acquire_error(
            "VERIFICATION_REJECTED",
            f"Verification request for {spec.name} was rejected: {classified.message}",
            spec,
        )
    return classified.message


def acquire_direct_license(
    paths: LauncherPaths,
    tool_name: str,
    *,
    accept_license: bool = False,
    deps: AcquireDeps | None = None,
) -> ImportResult:
    """Download and verify a Tier-1 ``direct_license`` restricted tool after explicit consent."""
    active = deps or AcquireDeps()
    _, spec = _load_restricted_spec(paths, tool_name)
    if spec.acquire != "direct_license" or not spec.download_url:
        raise _acquire_error(
            "UNSUPPORTED_ACQUIRE_MODE",
            f"Tool {spec.name!r} uses acquire={spec.acquire!r}, not 'direct_license'.",
            spec,
        )
    if not accept_license:
        raise _acquire_error(
            "LICENSE_NOT_ACCEPTED",
            f"Explicit license acceptance is required before downloading {spec.name}.",
            spec,
            next_step=f"Review {spec.license_url} and explicitly accept the license to proceed.",
        )
    stage_dir = Path(tempfile.mkdtemp(prefix=f".acquire-{spec.name}."))
    try:
        artifact = _download_to_temp(spec.download_url, spec, stage_dir, active)
        return _import_downloaded_artifact(paths, spec, artifact, active)
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)


def request_nesvilab_verification(
    paths: LauncherPaths,
    tool_name: str,
    profile: AcademicProfile,
    accepted_agreements: Collection[str],
    *,
    deps: AcquireDeps | None = None,
) -> VerificationRequestResult:
    """Submit user-confirmed academic profile and agreements to request a Nesvilab verification code."""
    active = deps or AcquireDeps()
    _, spec = _load_restricted_spec(paths, tool_name)
    if spec.acquire != "nesvilab_upgrader" or not spec.endpoint or not spec.download_id:
        raise _acquire_error(
            "UNSUPPORTED_ACQUIRE_MODE",
            f"Tool {spec.name!r} uses acquire={spec.acquire!r}, not 'nesvilab_upgrader'.",
            spec,
        )
    try:
        normalized = validate_academic_profile(profile)
    except LauncherError as exc:
        raise _acquire_error(
            "INVALID_ACADEMIC_PROFILE",
            str(exc),
            spec,
            next_step="Correct your academic profile fields and try again.",
        ) from exc
    _check_required_agreements(spec, accepted_agreements)
    form_fields: list[tuple[str, str]] = [
        ("first_name", normalized.first_name),
        ("last_name", normalized.last_name),
        ("email", normalized.email),
        ("organization", normalized.institution),
        *((ag.field, ag.value) for ag in spec.agreements),
        ("download", spec.download_id),
        ("is_fragpipe", "true"),
    ]
    body, content_type = _encode_multipart_form(form_fields)
    url = urllib.parse.urljoin(spec.endpoint, "upgrade_download.php")
    req_spec = _HttpRequestSpec(
        url=url,
        spec=spec,
        method="POST",
        body=body,
        headers=(("Content-Type", content_type),),
    )
    _, resp = _ssrf_open(req_spec, active)
    with resp:
        raw = _read_response_chunk(resp, _MAX_TEXT_RESPONSE_BYTES, spec)
    text = raw.decode("utf-8", errors="replace")
    message = _check_nesvilab_verification_body(text, spec)
    return VerificationRequestResult(tool=spec.name, email=normalized.email, message=message)


def acquire_nesvilab_download(
    paths: LauncherPaths,
    tool_name: str,
    verification_code: str,
    accepted_agreements: Collection[str],
    *,
    deps: AcquireDeps | None = None,
) -> ImportResult:
    """Download, verify, and register a Nesvilab tool using the user's emailed verification code."""
    active = deps or AcquireDeps()
    _, spec = _load_restricted_spec(paths, tool_name)
    if spec.acquire != "nesvilab_upgrader" or not spec.endpoint or not spec.download_id:
        raise _acquire_error(
            "UNSUPPORTED_ACQUIRE_MODE",
            f"Tool {spec.name!r} uses acquire={spec.acquire!r}, not 'nesvilab_upgrader'.",
            spec,
        )
    code = verification_code.strip()
    if not code or _CTRL_CHAR_RE.search(code) or any(ch.isspace() for ch in code):
        raise _acquire_error(
            "INVALID_VERIFICATION_CODE",
            "Verification code must be a non-empty token without whitespace.",
            spec,
            next_step="Enter the verification code sent to your institutional email.",
        )
    _check_required_agreements(spec, accepted_agreements)
    query = urllib.parse.urlencode({"token": code, "download": spec.download_id})
    url = f"{spec.endpoint}download.php?{query}"
    stage_dir = Path(tempfile.mkdtemp(prefix=f".acquire-{spec.name}."))
    try:
        artifact = _download_to_temp(url, spec, stage_dir, active)
        return _import_downloaded_artifact(paths, spec, artifact, active)
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)


def acquire_from_url(
    paths: LauncherPaths,
    tool_name: str,
    download_url: str,
    *,
    accept_license: bool = False,
    deps: AcquireDeps | None = None,
) -> ImportResult:
    """Download and verify a Tier-3 ``url_or_import`` tool from a user-supplied allowlisted URL."""
    active = deps or AcquireDeps()
    _, spec = _load_restricted_spec(paths, tool_name)
    if spec.acquire != "url_or_import":
        raise _acquire_error(
            "UNSUPPORTED_ACQUIRE_MODE",
            f"Tool {spec.name!r} uses acquire={spec.acquire!r}, not 'url_or_import'.",
            spec,
        )
    if not accept_license:
        raise _acquire_error(
            "LICENSE_NOT_ACCEPTED",
            f"Explicit license acceptance is required before downloading {spec.name}.",
            spec,
            next_step=f"Review {spec.license_url} and explicitly accept the license to proceed.",
        )
    stage_dir = Path(tempfile.mkdtemp(prefix=f".acquire-{spec.name}."))
    try:
        artifact = _download_to_temp(download_url, spec, stage_dir, active)
        return _import_downloaded_artifact(paths, spec, artifact, active)
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)
