"""Release manifest parsing, integrity verification, dependency resolution, and vendor notices."""
from __future__ import annotations

import hashlib
import ipaddress
import os
import re
import stat
import urllib.parse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from topdown_agent.common.jsonio import StateFileCorrupt, read_json
from topdown_agent.launcher.paths import LauncherError

DEFAULT_RELEASE_BASE_URL = "https://github.com/Cheng77c/msryzen/releases/latest/download"
SUPPORTED_RELEASE_SCHEMA = 1
ALLOWED_ACQUIRE_MODES = frozenset({"import", "direct_license", "nesvilab_upgrader", "url_or_import"})
REMOTE_ACQUIRE_MODES = frozenset({"direct_license", "nesvilab_upgrader", "url_or_import"})

_DIGEST_RE = re.compile(r"^[0-9a-f]{12}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_TOKEN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]*$")
_AGREEMENT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_DOMAIN_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
_CTRL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")
_SAFE_REL_RE = re.compile(r"^[^\x00-\x1f\\]+$")
_HASH_CHUNK_BYTES = 1 << 16

VENDOR_LICENSE_NOTICES: dict[str, tuple[str, str]] = {
    "thermo": (
        "Thermo Fisher Scientific RawFileReader (non-commercial EULA; no GPL combination)",
        "RawFileReader reading tool. Copyright (c) 2016 by Thermo Fisher Scientific, Inc. All rights reserved.",
    ),
    "bruker": (
        "Bruker CompassXtract / timsdata reader library (non-commercial EULA; no GPL combination)",
        "Bruker Daltonics reader library. Copyright (c) Bruker Daltonics GmbH & Co. KG. All rights reserved.",
    ),
    "sciex": (
        "AB SCIEX WIFF reader library (non-commercial EULA; no GPL combination)",
        "AB SCIEX WIFF reader library. Copyright (c) AB SCIEX. All rights reserved.",
    ),
    "waters": (
        "Waters MassLynx Raw Data Access Library (bundled strictly as part of ProteoWizard)",
        "Waters MassLynx Raw Data Access Library. Copyright (c) Waters Corporation. All rights reserved.",
    ),
    "shimadzu": (
        "Shimadzu LCD / QGD reader library (non-commercial EULA)",
        "Shimadzu reader library. Copyright (c) Shimadzu Corporation. All rights reserved.",
    ),
    "agilent": (
        "Agilent MassHunter Data Access Component (non-commercial EULA)",
        "Agilent MassHunter Data Access Component. Copyright (c) Agilent Technologies, Inc. All rights reserved.",
    ),
}


@dataclass(frozen=True)
class ArchiveSpec:
    """One verified downloadable artifact declared in ``release.json``."""

    file: str
    size: int
    sha256: str


@dataclass(frozen=True)
class ToolRecord:
    """Metadata for a single tool shipped inside a module."""

    name: str
    version: str
    license: str


@dataclass(frozen=True)
class ModuleSpec:
    """Module entry in ``release.json``."""

    name: str
    version: str
    digest: str
    depends: tuple[str, ...]
    default: bool
    payload: ArchiveSpec
    vendor_licenses: tuple[str, ...]
    tools: tuple[ToolRecord, ...]

    @property
    def dir_name(self) -> str:
        """Return the content-addressed directory name under ``modules/``."""
        return f"{self.name}-{self.digest}"


@dataclass(frozen=True)
class RuntimeManifest:
    """Runtime section of ``release.json``."""

    digest: str
    archives: tuple[ArchiveSpec, ...]


@dataclass(frozen=True)
class AgreementSpec:
    """One vendor/academic agreement checkbox required by a remote acquirer."""

    id: str
    field: str
    value: str
    label: str
    url: str


@dataclass(frozen=True)
class RestrictedToolSpec:
    """Restricted tool whitelist entry in ``release.json``."""

    name: str
    version: str
    acquire: str
    accepted_sha256: tuple[str, ...]
    requires: tuple[str, ...]
    license_url: str
    official_url: str
    download_url: str | None = None
    register_url: str | None = None
    endpoint: str | None = None
    download_id: str | None = None
    agreements: tuple[AgreementSpec, ...] = ()
    allowed_download_hosts: tuple[str, ...] = ()

    @property
    def dir_name(self) -> str:
        """Return the installation directory name ``<name>-<version>`` under ``tools/``."""
        return f"{self.name}-{self.version}"


@dataclass(frozen=True)
class ReleaseManifest:
    """Validated representation of ``release.json``."""

    schema: int
    product_version: str
    source_commit: str
    runtime: RuntimeManifest
    modules: Mapping[str, ModuleSpec]
    restricted: Mapping[str, RestrictedToolSpec] = field(default_factory=dict)

    @property
    def runtime_dir_name(self) -> str:
        """Return ``runtime-<product_version>-<digest>``."""
        return f"runtime-{self.product_version}-{self.runtime.digest}"

    @property
    def default_module_names(self) -> tuple[str, ...]:
        """Return sorted names of modules marked ``default: true``."""
        return tuple(sorted(name for name, mod in self.modules.items() if mod.default))


@dataclass(frozen=True)
class VerifyFilesReport:
    """Outcome of verifying an unpacked runtime tree against ``files.sha256``."""

    ok_count: int
    missing: tuple[str, ...]
    changed: tuple[str, ...]

    @property
    def ok(self) -> bool:
        """Return True when every manifest entry is present and matches its hash."""
        return not self.missing and not self.changed


def is_safe_relpath(rel: str) -> bool:
    """Return True when ``rel`` is a normalized, traversal-free POSIX relative path."""
    if not rel or rel.startswith("/") or not _SAFE_REL_RE.match(rel):
        return False
    return all(seg not in ("", ".", "..") for seg in rel.split("/"))


def validate_safe_relpath(value: object, field: str) -> str:
    """Validate that ``value`` is a safe relative path without traversal segments."""
    if not isinstance(value, str) or not is_safe_relpath(value):
        raise LauncherError(f"release.json: '{field}' must be a safe relative path, got {value!r}")
    return value


def validate_token(value: object, field: str) -> str:
    """Validate a directory-safe identifier such as a product version or module name."""
    if not isinstance(value, str) or not _TOKEN_RE.fullmatch(value) or value in {".", ".."}:
        raise LauncherError(f"release.json: '{field}' contains invalid characters: {value!r}")
    return value


def validate_digest(value: object, field: str) -> str:
    """Validate a 12-character lowercase hexadecimal content digest."""
    if not isinstance(value, str) or not _DIGEST_RE.fullmatch(value):
        raise LauncherError(f"release.json: '{field}' must be 12 lowercase hex chars, got {value!r}")
    return value


def validate_sha256(value: object, field: str) -> str:
    """Validate a 64-character lowercase hexadecimal SHA-256 digest."""
    if not isinstance(value, str) or not _HEX64_RE.fullmatch(value):
        raise LauncherError(f"release.json: '{field}' must be 64 lowercase hex chars, got {value!r}")
    return value


def _validate_size(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise LauncherError(f"release.json: '{field}' must be a non-negative integer, got {value!r}")
    return value


def _parse_archive_spec(raw: object, context: str) -> ArchiveSpec:
    if not isinstance(raw, dict):
        raise LauncherError(f"release.json: '{context}' must be an object")
    file_rel = validate_safe_relpath(raw.get("file"), f"{context}.file")
    size = _validate_size(raw.get("size"), f"{context}.size")
    sha256 = validate_sha256(raw.get("sha256"), f"{context}.sha256")
    return ArchiveSpec(file=file_rel, size=size, sha256=sha256)


def _parse_tools(raw_tools: object, mod_name: str) -> tuple[ToolRecord, ...]:
    if raw_tools is None:
        return ()
    if not isinstance(raw_tools, dict):
        raise LauncherError(f"release.json: 'modules.{mod_name}.tools' must be an object")
    records: list[ToolRecord] = []
    for tool_name, item in sorted(raw_tools.items()):
        if not isinstance(tool_name, str) or not isinstance(item, dict):
            raise LauncherError(f"release.json: invalid tool entry under 'modules.{mod_name}.tools'")
        lic_file_raw = item.get("license_file")
        if lic_file_raw is not None:
            validate_safe_relpath(lic_file_raw, f"modules.{mod_name}.tools.{tool_name}.license_file")
        records.append(
            ToolRecord(
                name=tool_name,
                version=str(item.get("version") or ""),
                license=str(item.get("license") or ""),
            )
        )
    return tuple(records)


def _parse_string_list(raw: object, field: str) -> tuple[str, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list) or not all(isinstance(x, str) and x.strip() for x in raw):
        raise LauncherError(f"release.json: '{field}' must be a list of non-empty strings")
    return tuple(raw)


def _parse_module_spec(name: str, raw: object) -> ModuleSpec:
    valid_name = validate_token(name, f"modules.{name}")
    if not isinstance(raw, dict):
        raise LauncherError(f"release.json: 'modules.{valid_name}' must be an object")
    version = str(raw.get("version") or "").strip()
    if not version:
        raise LauncherError(f"release.json: 'modules.{valid_name}.version' must be non-empty")
    digest = validate_digest(raw.get("digest"), f"modules.{valid_name}.digest")
    depends = _parse_string_list(raw.get("depends"), f"modules.{valid_name}.depends")
    default_val = raw.get("default", False)
    if not isinstance(default_val, bool):
        raise LauncherError(f"release.json: 'modules.{valid_name}.default' must be a boolean")
    payload = _parse_archive_spec(raw.get("payload"), f"modules.{valid_name}.payload")
    vendor_licenses = _parse_string_list(raw.get("vendor_licenses"), f"modules.{valid_name}.vendor_licenses")
    tools = _parse_tools(raw.get("tools"), valid_name)
    return ModuleSpec(
        name=valid_name,
        version=version,
        digest=digest,
        depends=depends,
        default=default_val,
        payload=payload,
        vendor_licenses=vendor_licenses,
        tools=tools,
    )


def _parse_runtime_manifest(raw: object) -> RuntimeManifest:
    if not isinstance(raw, dict):
        raise LauncherError("release.json: 'runtime' must be an object")
    digest = validate_digest(raw.get("digest"), "runtime.digest")
    raw_archives = raw.get("archives")
    if not isinstance(raw_archives, list) or not raw_archives:
        raise LauncherError("release.json: 'runtime.archives' must be a non-empty list")
    archives = tuple(_parse_archive_spec(item, f"runtime.archives[{idx}]") for idx, item in enumerate(raw_archives))
    seen: set[str] = set()
    for arc in archives:
        if arc.file in seen:
            raise LauncherError(f"release.json: duplicate runtime archive entry: {arc.file}")
        seen.add(arc.file)
    return RuntimeManifest(digest=digest, archives=archives)


def is_valid_domain_host(host: object) -> bool:
    """Return True when ``host`` is a valid multi-label DNS domain name (never an IP literal)."""
    if not isinstance(host, str) or not host or len(host) > 253 or host.endswith("."):
        return False
    low = host.lower()
    try:
        ipaddress.ip_address(low)
    except ValueError:
        pass
    else:
        return False
    labels = low.split(".")
    if len(labels) < 2 or labels[-1].isdigit():
        return False
    return all(_DOMAIN_LABEL_RE.fullmatch(label) is not None for label in labels)


def is_valid_host_pattern(pattern: object) -> bool:
    """Return True when ``pattern`` is a valid exact domain or ``*.domain.tld`` wildcard."""
    if not isinstance(pattern, str) or not pattern:
        return False
    low = pattern.lower()
    if low.startswith("*."):
        return is_valid_domain_host(low[2:])
    if "*" in low:
        return False
    return is_valid_domain_host(low)


def host_matches_allowlist(host: str, patterns: Sequence[str]) -> bool:
    """Return True when ``host`` is a valid domain matching any pattern in ``patterns``."""
    low = host.lower()
    if not is_valid_domain_host(low):
        return False
    for pat in patterns:
        p = pat.lower()
        if p.startswith("*."):
            suffix = p[2:]
            if low.endswith("." + suffix) and len(low) > len(suffix) + 1:
                return True
        elif low == p:
            return True
    return False


def _validate_http_url(value: object, field: str) -> str:
    if not isinstance(value, str) or len(value) <= 8 or not value.startswith(("https://", "http://")):
        raise LauncherError(f"release.json: '{field}' must be an http(s) URL, got {value!r}")
    return value


def _validate_https_url(value: object, field: str, *, require_trailing_slash: bool = False) -> tuple[str, str]:
    if not isinstance(value, str) or not value or _CTRL_CHAR_RE.search(value) or any(ch.isspace() for ch in value):
        raise LauncherError(f"release.json: '{field}' must be a valid https:// URL")
    parsed = urllib.parse.urlsplit(value)
    if parsed.scheme != "https":
        raise LauncherError(f"release.json: '{field}' must use https://, got {value!r}")
    if parsed.username is not None or parsed.password is not None:
        raise LauncherError(f"release.json: '{field}' must not contain embedded credentials")
    try:
        port = parsed.port
    except ValueError as exc:
        raise LauncherError(f"release.json: '{field}' contains an invalid port") from exc
    if port is not None and port != 443:
        raise LauncherError(f"release.json: '{field}' must use default HTTPS port 443")
    host = (parsed.hostname or "").lower()
    if not is_valid_domain_host(host):
        raise LauncherError(f"release.json: '{field}' must specify a valid domain hostname, got {host!r}")
    if require_trailing_slash and (parsed.query or parsed.fragment or not parsed.path.endswith("/")):
        raise LauncherError(f"release.json: '{field}' must end with '/' and omit query/fragment")
    return value, host


def _parse_allowed_download_hosts(raw: object, acquire: str, field: str) -> tuple[str, ...]:
    if raw is None:
        if acquire in REMOTE_ACQUIRE_MODES:
            raise LauncherError(f"release.json: '{field}' is required for acquire={acquire!r}")
        return ()
    if not isinstance(raw, list) or (acquire in REMOTE_ACQUIRE_MODES and not raw):
        raise LauncherError(f"release.json: '{field}' must be a non-empty list of domain patterns")
    hosts: list[str] = []
    for idx, item in enumerate(raw):
        if not is_valid_host_pattern(item):
            raise LauncherError(f"release.json: '{field}[{idx}]' is not a valid domain pattern: {item!r}")
        hosts.append(str(item).lower())
    return tuple(hosts)


def _parse_one_agreement(raw: object, field: str, seen_ids: set[str], seen_fields: set[str]) -> AgreementSpec:
    if not isinstance(raw, dict):
        raise LauncherError(f"release.json: '{field}' must be an object")
    ag_id = raw.get("id")
    if not isinstance(ag_id, str) or not _AGREEMENT_ID_RE.fullmatch(ag_id):
        raise LauncherError(f"release.json: '{field}.id' is invalid: {ag_id!r}")
    if ag_id in seen_ids:
        raise LauncherError(f"release.json: duplicate agreement id {ag_id!r} at '{field}'")
    seen_ids.add(ag_id)
    form_field = raw.get("field")
    if not isinstance(form_field, str) or not _AGREEMENT_ID_RE.fullmatch(form_field):
        raise LauncherError(f"release.json: '{field}.field' is invalid: {form_field!r}")
    if form_field in seen_fields:
        raise LauncherError(f"release.json: duplicate agreement field {form_field!r} at '{field}'")
    seen_fields.add(form_field)
    value = raw.get("value")
    label = raw.get("label")
    if not isinstance(value, str) or not value.strip() or _CTRL_CHAR_RE.search(value):
        raise LauncherError(f"release.json: '{field}.value' must be a non-empty string")
    if not isinstance(label, str) or not label.strip() or _CTRL_CHAR_RE.search(label):
        raise LauncherError(f"release.json: '{field}.label' must be a non-empty string")
    url, _ = _validate_https_url(raw.get("url"), f"{field}.url")
    return AgreementSpec(id=ag_id, field=form_field, value=value, label=label, url=url)


def _parse_agreements(raw: object, acquire: str, field: str) -> tuple[AgreementSpec, ...]:
    if raw is None:
        if acquire == "nesvilab_upgrader":
            raise LauncherError(f"release.json: '{field}' is required for nesvilab_upgrader")
        return ()
    if not isinstance(raw, list) or (acquire == "nesvilab_upgrader" and not raw):
        raise LauncherError(f"release.json: '{field}' must be a non-empty list of agreements")
    seen_ids: set[str] = set()
    seen_fields: set[str] = set()
    return tuple(
        _parse_one_agreement(item, f"{field}[{idx}]", seen_ids, seen_fields)
        for idx, item in enumerate(raw)
    )


def _parse_optional_https_field(
    raw: dict[str, object],
    key: str,
    prefix: str,
    *,
    required: bool,
    allowlist: tuple[str, ...] | None = None,
    require_trailing_slash: bool = False,
) -> str | None:
    val = raw.get(key)
    if val is None:
        if required:
            raise LauncherError(f"release.json: '{prefix}.{key}' is required")
        return None
    url, host = _validate_https_url(val, f"{prefix}.{key}", require_trailing_slash=require_trailing_slash)
    if allowlist is not None and not host_matches_allowlist(host, allowlist):
        raise LauncherError(f"release.json: '{prefix}.{key}' host {host!r} is not in allowed_download_hosts")
    return url


def _parse_download_id(raw: object, acquire: str, field: str) -> str | None:
    if raw is None:
        if acquire == "nesvilab_upgrader":
            raise LauncherError(f"release.json: '{field}' is required for nesvilab_upgrader")
        return None
    if not isinstance(raw, str) or not raw.strip() or _CTRL_CHAR_RE.search(raw):
        raise LauncherError(f"release.json: '{field}' must be a non-empty string without control chars")
    return raw


def _parse_restricted_spec(name: str, raw: object, seen_sha: dict[str, str]) -> RestrictedToolSpec:
    valid_name = validate_token(name, f"restricted.{name}")
    prefix = f"restricted.{valid_name}"
    if not isinstance(raw, dict):
        raise LauncherError(f"release.json: '{prefix}' must be an object")
    version = validate_token(raw.get("version"), f"{prefix}.version")
    acquire = raw.get("acquire")
    if not isinstance(acquire, str) or acquire not in ALLOWED_ACQUIRE_MODES:
        allowed_str = ", ".join(sorted(ALLOWED_ACQUIRE_MODES))
        raise LauncherError(f"release.json: '{prefix}.acquire' must be one of ({allowed_str}), got {acquire!r}")
    shas = _parse_restricted_shas(raw.get("accepted_sha256"), valid_name, seen_sha)
    requires = tuple(
        validate_token(req, f"{prefix}.requires")
        for req in _parse_string_list(raw.get("requires"), f"{prefix}.requires")
    )
    license_url = _validate_http_url(raw.get("license_url"), f"{prefix}.license_url")
    official_url = _validate_http_url(raw.get("official_url"), f"{prefix}.official_url")
    allowed_hosts = _parse_allowed_download_hosts(
        raw.get("allowed_download_hosts"), acquire, f"{prefix}.allowed_download_hosts"
    )
    agreements = _parse_agreements(raw.get("agreements"), acquire, f"{prefix}.agreements")
    download_url = _parse_optional_https_field(
        raw, "download_url", prefix, required=acquire == "direct_license", allowlist=allowed_hosts,
    )
    register_url = _parse_optional_https_field(raw, "register_url", prefix, required=acquire == "url_or_import")
    endpoint = _parse_optional_https_field(
        raw, "endpoint", prefix, required=acquire == "nesvilab_upgrader", allowlist=allowed_hosts,
        require_trailing_slash=True,
    )
    download_id = _parse_download_id(raw.get("download_id"), acquire, f"{prefix}.download_id")
    return RestrictedToolSpec(
        name=valid_name,
        version=version,
        acquire=acquire,
        accepted_sha256=shas,
        requires=requires,
        license_url=license_url,
        official_url=official_url,
        download_url=download_url,
        register_url=register_url,
        endpoint=endpoint,
        download_id=download_id,
        agreements=agreements,
        allowed_download_hosts=allowed_hosts,
    )


def _parse_restricted_shas(raw_shas: object, valid_name: str, seen_sha: dict[str, str]) -> tuple[str, ...]:
    if not isinstance(raw_shas, list) or not raw_shas:
        raise LauncherError(f"release.json: 'restricted.{valid_name}.accepted_sha256' must be a non-empty list")
    shas: list[str] = []
    for idx, item in enumerate(raw_shas):
        sha = validate_sha256(item, f"restricted.{valid_name}.accepted_sha256[{idx}]")
        owner = seen_sha.get(sha)
        if owner is not None:
            raise LauncherError(
                f"release.json: sha256 {sha} in 'restricted.{valid_name}' duplicates 'restricted.{owner}'"
            )
        seen_sha[sha] = valid_name
        shas.append(sha)
    return tuple(shas)


def _parse_restricted_section(raw: object) -> dict[str, RestrictedToolSpec]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise LauncherError("release.json: 'restricted' must be an object")
    seen_sha: dict[str, str] = {}
    return {str(name): _parse_restricted_spec(str(name), spec, seen_sha) for name, spec in sorted(raw.items())}


def parse_release_manifest(data: object) -> ReleaseManifest:
    """Validate and parse a decoded ``release.json`` object into a ``ReleaseManifest``."""
    if not isinstance(data, dict):
        raise LauncherError("release.json: root must be a JSON object")
    schema = data.get("schema")
    if schema != SUPPORTED_RELEASE_SCHEMA or isinstance(schema, bool):
        raise LauncherError(f"release.json: unsupported schema {schema!r} (expected {SUPPORTED_RELEASE_SCHEMA})")
    version = validate_token(data.get("product_version"), "product_version")
    commit = str(data.get("source_commit") or "").strip()
    runtime = _parse_runtime_manifest(data.get("runtime"))
    raw_modules = data.get("modules", {})
    if not isinstance(raw_modules, dict):
        raise LauncherError("release.json: 'modules' must be an object")
    modules = {str(name): _parse_module_spec(str(name), spec) for name, spec in raw_modules.items()}
    restricted = _parse_restricted_section(data.get("restricted"))
    return ReleaseManifest(
        schema=SUPPORTED_RELEASE_SCHEMA,
        product_version=version,
        source_commit=commit,
        runtime=runtime,
        modules=modules,
        restricted=restricted,
    )


def load_release_manifest(path: Path) -> ReleaseManifest:
    """Read and validate ``release.json`` from ``path``."""
    try:
        raw = read_json(path, expected_type=dict)
    except FileNotFoundError as exc:
        raise LauncherError(f"release manifest not found: {path}") from exc
    except StateFileCorrupt as exc:
        raise LauncherError(f"invalid release manifest {path}: {exc.detail}") from exc
    return parse_release_manifest(raw)


def resolve_module_closure(manifest: ReleaseManifest, requested: Sequence[str]) -> tuple[ModuleSpec, ...]:
    """Resolve ``requested`` module names and transitive dependencies in topological install order."""
    ordered: list[ModuleSpec] = []
    visited: set[str] = set()
    visiting: set[str] = set()

    def _visit(name: str) -> None:
        if name in visited:
            return
        if name in visiting:
            raise LauncherError(f"release.json: cyclic module dependency involving {name!r}")
        spec = manifest.modules.get(name)
        if spec is None:
            raise LauncherError(f"unknown module {name!r}")
        visiting.add(name)
        for dep in spec.depends:
            _visit(dep)
        visiting.remove(name)
        visited.add(name)
        ordered.append(spec)

    for name in requested:
        _visit(name)
    return tuple(ordered)


def sha256_file(path: Path) -> str:
    """Compute lowercase hexadecimal SHA-256 of ``path``."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(_HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_archive_file(path: Path, spec: ArchiveSpec) -> None:
    """Verify ``path`` exists as a regular file matching ``spec.size`` and ``spec.sha256``."""
    try:
        st = os.lstat(path)
    except FileNotFoundError as exc:
        raise LauncherError(f"missing payload file: {spec.file} ({path})") from exc
    except OSError as exc:
        raise LauncherError(f"cannot stat payload file {spec.file}: {exc}") from exc
    if not stat.S_ISREG(st.st_mode):
        raise LauncherError(f"payload path is not a regular file: {spec.file}")
    if st.st_size != spec.size:
        raise LauncherError(
            f"size mismatch for {spec.file}: expected {spec.size} bytes, got {st.st_size} bytes"
        )
    actual_sha = sha256_file(path)
    if actual_sha != spec.sha256:
        raise LauncherError(f"sha256 mismatch for {spec.file}: expected {spec.sha256}, got {actual_sha}")


def _parse_files_sha256(text: str) -> list[tuple[str, str]]:
    entries: list[tuple[str, str]] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        if "  " not in line:
            raise LauncherError(f"malformed files.sha256 line {lineno}")
        digest, rel = line.split("  ", 1)
        if not _HEX64_RE.fullmatch(digest):
            raise LauncherError(f"invalid sha256 in files.sha256 line {lineno}")
        if not is_safe_relpath(rel):
            raise LauncherError(f"unsafe relative path in files.sha256 line {lineno}: {rel!r}")
        entries.append((digest, rel))
    if not entries:
        raise LauncherError("files.sha256 is empty")
    return entries


def _is_regular_file(path: Path) -> bool:
    try:
        return stat.S_ISREG(os.lstat(path).st_mode)
    except OSError:
        return False


def verify_files_sha256(runtime_dir: Path, manifest_path: Path | None = None) -> VerifyFilesReport:
    """Verify every file listed in ``files.sha256`` exists as a regular file and matches its hash."""
    target = manifest_path or (runtime_dir / "files.sha256")
    if not target.is_file():
        raise LauncherError(f"missing files.sha256 manifest: {target}")
    entries = _parse_files_sha256(target.read_text(encoding="utf-8"))
    missing: list[str] = []
    changed: list[str] = []
    ok_count = 0
    for want_sha, rel in entries:
        candidate = runtime_dir / rel
        if not _is_regular_file(candidate):
            missing.append(rel)
            continue
        if sha256_file(candidate) != want_sha:
            changed.append(rel)
        else:
            ok_count += 1
    return VerifyFilesReport(ok_count=ok_count, missing=tuple(missing), changed=tuple(changed))


def modules_requiring_vendor_acceptance(modules: Sequence[ModuleSpec]) -> tuple[ModuleSpec, ...]:
    """Return modules with non-empty ``vendor_licenses``."""
    return tuple(mod for mod in modules if mod.vendor_licenses)


def _vendor_summary(vendor_id: str) -> str:
    entry = VENDOR_LICENSE_NOTICES.get(vendor_id.lower())
    if entry is not None:
        return entry[0]
    return f"{vendor_id} proprietary vendor reader library (see license text)"


def _vendor_copyright(vendor_id: str) -> str:
    entry = VENDOR_LICENSE_NOTICES.get(vendor_id.lower())
    if entry is not None:
        return entry[1]
    return f"{vendor_id} vendor reader library. All rights reserved by the respective copyright holder."


def format_vendor_license_prompt(modules: Sequence[ModuleSpec], *, data_dir: Path, runtime_name: str) -> str:
    """Format the vendor-license summary and full-text locations shown before installation."""
    lines = ["The following modules include proprietary vendor reader libraries requiring license acceptance:"]
    seen_vendors: list[str] = []
    for mod in modules:
        if not mod.vendor_licenses:
            continue
        mod_vendors = list(dict.fromkeys(mod.vendor_licenses))
        lines.append(f"  - Module {mod.name} ({mod.version}): vendors [{', '.join(mod_vendors)}]")
        lines.append(f"      vendor license texts: {data_dir / 'modules' / mod.dir_name / 'licenses'}/")
        for vendor in mod_vendors:
            if vendor not in seen_vendors:
                seen_vendors.append(vendor)
    lines.append("Vendor licenses requiring acceptance:")
    for vendor in seen_vendors:
        lines.append(f"  * {vendor}: {_vendor_summary(vendor)}")
    notices_path = data_dir / runtime_name / "app" / "licenses" / "THIRD-PARTY-NOTICES.txt"
    lines.append(f"Open-source third-party notices: {notices_path}")
    return "\n".join(lines)


def format_version_banner(
    *,
    product_version: str,
    runtime_name: str,
    runtime_digest: str,
    runtime_dir: Path | None,
    extra_vendors: Sequence[str] = (),
) -> str:
    """Format ``msryzen --version`` output including required vendor copyright notices."""
    lines = [
        f"MSRyzen {product_version}",
        f"Runtime: {runtime_name} (digest: {runtime_digest})",
        "Vendor library notices:",
    ]
    vendor_ids: list[str] = list(VENDOR_LICENSE_NOTICES.keys())
    for vendor in extra_vendors:
        key = vendor.lower()
        if key not in vendor_ids:
            vendor_ids.append(vendor)
    for vendor in vendor_ids:
        lines.append(f"  - {_vendor_copyright(vendor)}")
    if runtime_dir is not None:
        lines.append(f"License texts: {runtime_dir / 'app' / 'licenses'}")
    return "\n".join(lines)
