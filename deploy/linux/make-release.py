#!/usr/bin/env python3
"""Assemble and validate release.json from L-3 bundle.json and L-4 module fragments (stdlib only)."""

from __future__ import annotations

import argparse
import ipaddress
import json
import re
import sys
import urllib.parse
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

HEX12_RE = re.compile(r"^[0-9a-f]{12}$")
HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
MODULE_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")
VERSION_TOKEN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]*$")
SAFE_REL_RE = re.compile(r"^[^\x00-\x1f\\]+$")
AGREEMENT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
DOMAIN_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
CTRL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")
ALLOWED_ACQUIRE_MODES = frozenset({"import", "direct_license", "nesvilab_upgrader", "url_or_import"})
REMOTE_ACQUIRE_MODES = frozenset({"direct_license", "nesvilab_upgrader", "url_or_import"})
DEFAULT_RESTRICTED_TABLE = Path(__file__).resolve().with_name("restricted-tools.json")


class ReleaseSchemaError(ValueError):
    """Raised when bundle.json, a module fragment, or release.json violates the §4.4 contract."""


def _is_safe_relpath(rel: str) -> bool:
    if not rel or rel.startswith("/") or not SAFE_REL_RE.match(rel):
        return False
    return all(seg not in ("", ".", "..") for seg in rel.split("/"))


def _is_non_empty_str(val: object) -> bool:
    return isinstance(val, str) and bool(val.strip())


def _is_non_neg_int(val: object) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val >= 0


def _validate_archive_entry(entry: object, label: str) -> list[str]:
    if not isinstance(entry, Mapping):
        return [f"{label}: expected object"]
    errs: list[str] = []
    file_name = entry.get("file")
    if not isinstance(file_name, str) or not _is_safe_relpath(file_name) or "/" in file_name:
        errs.append(f"{label}.file: must be a plain relative filename, got {file_name!r}")
    if not _is_non_neg_int(entry.get("size")):
        errs.append(f"{label}.size: must be a non-negative integer")
    sha = entry.get("sha256")
    if not isinstance(sha, str) or not HEX64_RE.fullmatch(sha):
        errs.append(f"{label}.sha256: must be 64 lowercase hex chars")
    return errs


def _validate_tool_meta(tool_name: str, entry: object, prefix: str) -> list[str]:
    label = f"{prefix}.tools.{tool_name}"
    if not _is_non_empty_str(tool_name):
        return [f"{prefix}.tools: tool name must be non-empty"]
    if not isinstance(entry, Mapping):
        return [f"{label}: expected object"]
    errs: list[str] = []
    if not _is_non_empty_str(entry.get("version")):
        errs.append(f"{label}.version: must be a non-empty string")
    if not _is_non_empty_str(entry.get("license")):
        errs.append(f"{label}.license: must be a non-empty string")
    lic_file = entry.get("license_file")
    if not isinstance(lic_file, str) or not _is_safe_relpath(lic_file) or not lic_file.startswith("licenses/"):
        errs.append(f"{label}.license_file: must be a safe path under 'licenses/', got {lic_file!r}")
    return errs


def _validate_module_entry(name: str, entry: object, all_modules: Mapping[str, object]) -> list[str]:
    prefix = f"modules.{name}"
    errs: list[str] = []
    if not MODULE_NAME_RE.fullmatch(name):
        errs.append(f"{prefix}: invalid module name {name!r}")
    if not isinstance(entry, Mapping):
        return [*errs, f"{prefix}: expected object"]
    if not _is_non_empty_str(entry.get("version")):
        errs.append(f"{prefix}.version: must be a non-empty string")
    digest = entry.get("digest")
    if not isinstance(digest, str) or not HEX12_RE.fullmatch(digest):
        errs.append(f"{prefix}.digest: must be 12 lowercase hex chars")
    if not isinstance(entry.get("default"), bool):
        errs.append(f"{prefix}.default: must be boolean")
    errs.extend(_validate_module_lists(name, entry, all_modules, prefix))
    errs.extend(_validate_module_payload_and_tools(name, digest, entry, prefix))
    return errs


def _validate_module_lists(
    name: str,
    entry: Mapping[str, object],
    all_modules: Mapping[str, object],
    prefix: str,
) -> list[str]:
    errs: list[str] = []
    depends = entry.get("depends")
    if not isinstance(depends, list) or not all(isinstance(d, str) and MODULE_NAME_RE.fullmatch(d) for d in depends):
        errs.append(f"{prefix}.depends: must be a list of valid module names")
    else:
        for dep in depends:
            if dep == name:
                errs.append(f"{prefix}.depends: module cannot depend on itself")
            elif dep not in all_modules:
                errs.append(f"{prefix}.depends: unknown dependency {dep!r}")
    vlics = entry.get("vendor_licenses")
    if not isinstance(vlics, list) or not all(_is_non_empty_str(v) for v in vlics):
        errs.append(f"{prefix}.vendor_licenses: must be a list of non-empty strings")
    return errs


def _validate_module_payload_and_tools(
    name: str,
    digest: object,
    entry: Mapping[str, object],
    prefix: str,
) -> list[str]:
    payload = entry.get("payload")
    errs = _validate_archive_entry(payload, f"{prefix}.payload")
    if isinstance(payload, Mapping) and isinstance(digest, str) and HEX12_RE.fullmatch(digest):
        expected_file = f"{name}-{digest}.tar.gz"
        if payload.get("file") != expected_file:
            errs.append(f"{prefix}.payload.file: expected {expected_file!r}, got {payload.get('file')!r}")
    tools = entry.get("tools")
    if not isinstance(tools, Mapping) or not tools:
        errs.append(f"{prefix}.tools: must be a non-empty object")
    else:
        for tool_name, tool_meta in tools.items():
            errs.extend(_validate_tool_meta(str(tool_name), tool_meta, prefix))
    return errs


def _is_http_url(val: object) -> bool:
    return isinstance(val, str) and (val.startswith("https://") or val.startswith("http://")) and len(val) > 8


def _is_valid_domain_host(host: object) -> bool:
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
    return all(DOMAIN_LABEL_RE.fullmatch(label) is not None for label in labels)


def _is_valid_host_pattern(pattern: object) -> bool:
    if not isinstance(pattern, str) or not pattern:
        return False
    low = pattern.lower()
    if low.startswith("*."):
        return _is_valid_domain_host(low[2:])
    if "*" in low:
        return False
    return _is_valid_domain_host(low)


def _host_matches_allowlist(host: str, patterns: Sequence[str]) -> bool:
    low = host.lower()
    if not _is_valid_domain_host(low):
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


def _validate_https_url(val: object, *, require_trailing_slash: bool = False) -> tuple[str | None, str | None]:
    if not isinstance(val, str) or not val or CTRL_CHAR_RE.search(val) or any(ch.isspace() for ch in val):
        return None, "must be a valid https:// URL without whitespace"
    parsed = urllib.parse.urlsplit(val)
    if parsed.scheme != "https":
        return None, "must use https://"
    if parsed.username is not None or parsed.password is not None:
        return None, "must not contain embedded credentials"
    try:
        port = parsed.port
    except ValueError:
        return None, "contains an invalid port"
    if port is not None and port != 443:
        return None, "must use default HTTPS port 443"
    host = (parsed.hostname or "").lower()
    if not _is_valid_domain_host(host):
        return None, "must specify a valid domain hostname"
    if require_trailing_slash and (parsed.query or parsed.fragment or not parsed.path.endswith("/")):
        return None, "must end with '/' and have no query or fragment"
    return host, None


def _validate_allowed_hosts(entry: Mapping[str, object], acquire: object, prefix: str) -> tuple[list[str], list[str]]:
    raw = entry.get("allowed_download_hosts")
    if raw is None:
        if acquire in REMOTE_ACQUIRE_MODES:
            return [], [f"{prefix}.allowed_download_hosts: required non-empty list for acquire={acquire!r}"]
        return [], []
    if not isinstance(raw, list) or (acquire in REMOTE_ACQUIRE_MODES and not raw):
        return [], [f"{prefix}.allowed_download_hosts: must be a non-empty list of domain patterns"]
    errs: list[str] = []
    hosts: list[str] = []
    for idx, item in enumerate(raw):
        if not _is_valid_host_pattern(item):
            errs.append(f"{prefix}.allowed_download_hosts[{idx}]: invalid domain pattern {item!r}")
        else:
            hosts.append(str(item).lower())
    return hosts, errs


def _validate_agreements(entry: Mapping[str, object], acquire: object, prefix: str) -> list[str]:
    raw = entry.get("agreements")
    if raw is None:
        if acquire == "nesvilab_upgrader":
            return [f"{prefix}.agreements: required non-empty list for nesvilab_upgrader"]
        return []
    if not isinstance(raw, list) or (acquire == "nesvilab_upgrader" and not raw):
        return [f"{prefix}.agreements: must be a non-empty list of agreement objects"]
    errs: list[str] = []
    seen_ids: set[str] = set()
    seen_fields: set[str] = set()
    for idx, item in enumerate(raw):
        errs.extend(_validate_one_agreement(item, f"{prefix}.agreements[{idx}]", seen_ids, seen_fields))
    return errs


def _validate_one_agreement(
    item: object,
    label: str,
    seen_ids: set[str],
    seen_fields: set[str],
) -> list[str]:
    if not isinstance(item, Mapping):
        return [f"{label}: expected object"]
    errs: list[str] = []
    ag_id = item.get("id")
    if not isinstance(ag_id, str) or not AGREEMENT_ID_RE.fullmatch(ag_id):
        errs.append(f"{label}.id: invalid agreement id {ag_id!r}")
    elif ag_id in seen_ids:
        errs.append(f"{label}.id: duplicate agreement id {ag_id!r}")
    else:
        seen_ids.add(ag_id)
    field_name = item.get("field")
    if not isinstance(field_name, str) or not AGREEMENT_ID_RE.fullmatch(field_name):
        errs.append(f"{label}.field: invalid form field {field_name!r}")
    elif field_name in seen_fields:
        errs.append(f"{label}.field: duplicate form field {field_name!r}")
    else:
        seen_fields.add(field_name)
    for key in ("value", "label"):
        val = item.get(key)
        if not isinstance(val, str) or not val.strip() or CTRL_CHAR_RE.search(val):
            errs.append(f"{label}.{key}: must be a non-empty string without control chars")
    _, url_err = _validate_https_url(item.get("url"))
    if url_err is not None:
        errs.append(f"{label}.url: {url_err}")
    return errs


def _validate_restricted_remote_fields(
    entry: Mapping[str, object],
    acquire: object,
    prefix: str,
) -> list[str]:
    hosts, errs = _validate_allowed_hosts(entry, acquire, prefix)
    errs.extend(_validate_agreements(entry, acquire, prefix))
    errs.extend(_validate_optional_url_field(entry, "download_url", acquire == "direct_license", hosts, prefix))
    errs.extend(_validate_optional_url_field(entry, "register_url", acquire == "url_or_import", None, prefix))
    errs.extend(
        _validate_optional_url_field(
            entry, "endpoint", acquire == "nesvilab_upgrader", hosts, prefix, require_trailing_slash=True
        )
    )
    dl_id = entry.get("download_id")
    if acquire == "nesvilab_upgrader" and (
        not isinstance(dl_id, str) or not dl_id.strip() or CTRL_CHAR_RE.search(dl_id)
    ):
        errs.append(f"{prefix}.download_id: required non-empty string for nesvilab_upgrader")
    elif dl_id is not None and (not isinstance(dl_id, str) or not dl_id.strip() or CTRL_CHAR_RE.search(dl_id)):
        errs.append(f"{prefix}.download_id: must be a non-empty string without control chars")
    return errs


def _validate_optional_url_field(
    entry: Mapping[str, object],
    field_name: str,
    required: bool,
    allowlist: Sequence[str] | None,
    prefix: str,
    *,
    require_trailing_slash: bool = False,
) -> list[str]:
    val = entry.get(field_name)
    if val is None:
        return [f"{prefix}.{field_name}: required https URL"] if required else []
    host, err = _validate_https_url(val, require_trailing_slash=require_trailing_slash)
    if err is not None:
        return [f"{prefix}.{field_name}: {err}"]
    if allowlist is not None and host is not None and not _host_matches_allowlist(host, allowlist):
        return [f"{prefix}.{field_name}: host {host!r} is not in allowed_download_hosts"]
    return []


def _validate_restricted_sha_list(
    entry: Mapping[str, object],
    name: str,
    prefix: str,
    seen_sha: dict[str, str],
) -> list[str]:
    shas = entry.get("accepted_sha256")
    if not isinstance(shas, list) or not shas:
        return [f"{prefix}.accepted_sha256: must be a non-empty list of 64 lowercase hex chars"]
    errs: list[str] = []
    local_seen: set[str] = set()
    for idx, sha in enumerate(shas):
        if not isinstance(sha, str) or not HEX64_RE.fullmatch(sha):
            errs.append(f"{prefix}.accepted_sha256[{idx}]: must be 64 lowercase hex chars")
            continue
        if sha in local_seen:
            errs.append(f"{prefix}.accepted_sha256[{idx}]: duplicate sha256 {sha!r}")
        elif sha in seen_sha:
            errs.append(f"{prefix}.accepted_sha256[{idx}]: sha256 {sha!r} already belongs to {seen_sha[sha]!r}")
        else:
            seen_sha[sha] = name
        local_seen.add(sha)
    return errs


def _validate_restricted_entry(name: str, entry: object, seen_sha: dict[str, str]) -> list[str]:
    prefix = f"restricted.{name}"
    errs: list[str] = []
    if not MODULE_NAME_RE.fullmatch(name):
        errs.append(f"{prefix}: invalid tool name {name!r}")
    if not isinstance(entry, Mapping):
        return [*errs, f"{prefix}: expected object"]
    ver = entry.get("version")
    if not isinstance(ver, str) or not VERSION_TOKEN_RE.fullmatch(ver) or ver in {".", ".."}:
        errs.append(f"{prefix}.version: must be a safe non-empty version token")
    acquire = entry.get("acquire")
    if acquire not in ALLOWED_ACQUIRE_MODES:
        allowed_str = ", ".join(sorted(ALLOWED_ACQUIRE_MODES))
        errs.append(f"{prefix}.acquire: expected one of ({allowed_str}), got {acquire!r}")
    errs.extend(_validate_restricted_sha_list(entry, name, prefix, seen_sha))
    reqs = entry.get("requires")
    if not isinstance(reqs, list) or not all(isinstance(r, str) and MODULE_NAME_RE.fullmatch(r) for r in reqs):
        errs.append(f"{prefix}.requires: must be a list of valid module names")
    if not _is_http_url(entry.get("license_url")):
        errs.append(f"{prefix}.license_url: must be an http(s) URL")
    if not _is_http_url(entry.get("official_url")):
        errs.append(f"{prefix}.official_url: must be an http(s) URL")
    errs.extend(_validate_restricted_remote_fields(entry, acquire, prefix))
    return errs


def _validate_restricted_section(restricted: object) -> list[str]:
    if not isinstance(restricted, Mapping):
        return ["restricted: must be an object"]
    errs: list[str] = []
    seen_sha: dict[str, str] = {}
    for name, entry in sorted(restricted.items()):
        errs.extend(_validate_restricted_entry(str(name), entry, seen_sha))
    return errs


def validate_release_manifest(doc: object) -> list[str]:
    """Validate a release.json object against the §4.4 contract; return a list of errors."""
    if not isinstance(doc, Mapping):
        return ["release manifest must be a JSON object"]
    errs: list[str] = []
    if doc.get("schema") != 1:
        errs.append(f"schema: expected 1, got {doc.get('schema')!r}")
    if not _is_non_empty_str(doc.get("product_version")):
        errs.append("product_version: must be a non-empty string")
    commit = doc.get("source_commit")
    if not isinstance(commit, str) or not HEX40_RE.fullmatch(commit):
        errs.append(f"source_commit: must be 40 lowercase hex chars, got {commit!r}")
    errs.extend(_validate_runtime_section(doc.get("runtime")))
    modules = doc.get("modules")
    if not isinstance(modules, Mapping) or not modules:
        errs.append("modules: must be a non-empty object")
    else:
        for name, entry in modules.items():
            errs.extend(_validate_module_entry(str(name), entry, modules))
    errs.extend(_validate_restricted_section(doc.get("restricted")))
    return errs


def _validate_runtime_section(runtime: object) -> list[str]:
    if not isinstance(runtime, Mapping):
        return ["runtime: must be an object"]
    errs: list[str] = []
    digest = runtime.get("digest")
    if not isinstance(digest, str) or not HEX12_RE.fullmatch(digest):
        errs.append(f"runtime.digest: must be 12 lowercase hex chars, got {digest!r}")
    archives = runtime.get("archives")
    if not isinstance(archives, list) or not archives:
        errs.append("runtime.archives: must be a non-empty list")
        return errs
    seen_files: set[str] = set()
    for idx, entry in enumerate(archives):
        errs.extend(_validate_archive_entry(entry, f"runtime.archives[{idx}]"))
        if isinstance(entry, Mapping) and isinstance(entry.get("file"), str):
            fn = entry["file"]
            if fn in seen_files:
                errs.append(f"runtime.archives: duplicate archive {fn!r}")
            seen_files.add(fn)
    return errs


def runtime_from_bundle(bundle: Mapping[str, Any]) -> tuple[str, str, dict[str, Any]]:
    """Extract (product_version, source_commit, runtime_section) from L-3 bundle.json."""
    if bundle.get("schema") != 1:
        raise ReleaseSchemaError(f"bundle.json schema must be 1, got {bundle.get('schema')!r}")
    version = str(bundle.get("bundle_version") or "").strip()
    source_commit = str(bundle.get("source_commit") or "").strip()
    digest = str(bundle.get("digest") or "").strip()
    components = bundle.get("components")
    if not isinstance(components, Mapping) or not components:
        raise ReleaseSchemaError("bundle.json missing non-empty 'components' object")
    archives: list[dict[str, Any]] = []
    for comp in components.values():
        if not isinstance(comp, Mapping):
            raise ReleaseSchemaError("bundle.json component entry must be an object")
        archives.append(
            {
                "file": str(comp.get("archive") or ""),
                "size": comp.get("compressed_bytes"),
                "sha256": str(comp.get("sha256") or "").strip().lower(),
            }
        )
    archives.sort(key=lambda item: item["file"])
    return version, source_commit, {"digest": digest, "archives": archives}


def module_entry_from_fragment(fragment: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    """Normalize one module fragment JSON into (module_name, release_module_entry)."""
    name = str(fragment.get("name") or "").strip()
    if not name:
        raise ReleaseSchemaError("module fragment missing non-empty 'name'")
    payload = fragment.get("payload")
    if not isinstance(payload, Mapping):
        raise ReleaseSchemaError(f"module fragment {name!r} missing 'payload' object")
    depends = fragment.get("depends", [])
    vlics = fragment.get("vendor_licenses", [])
    tools = fragment.get("tools", {})
    entry: dict[str, Any] = {
        "version": fragment.get("version"),
        "digest": fragment.get("digest"),
        "depends": list(depends) if isinstance(depends, list) else depends,
        "default": fragment.get("default"),
        "payload": {
            "file": payload.get("file"),
            "size": payload.get("size"),
            "sha256": str(payload.get("sha256") or "").strip().lower(),
        },
        "vendor_licenses": list(vlics) if isinstance(vlics, list) else vlics,
        "tools": dict(tools) if isinstance(tools, Mapping) else tools,
    }
    return name, entry


def restricted_from_table(table: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Normalize a checked-in restricted-tools.json table into the §4.4 release.json section."""
    if table.get("schema") != 1:
        raise ReleaseSchemaError(f"restricted-tools.json schema must be 1, got {table.get('schema')!r}")
    raw_tools = table.get("tools")
    if not isinstance(raw_tools, Mapping):
        raise ReleaseSchemaError("restricted-tools.json missing 'tools' object")
    out: dict[str, dict[str, Any]] = {}
    for name in sorted(raw_tools):
        entry = raw_tools[name]
        if not isinstance(entry, Mapping):
            raise ReleaseSchemaError(f"restricted-tools.json tools.{name} must be an object")
        shas = entry.get("accepted_sha256")
        norm_shas = [str(s).strip().lower() for s in shas] if isinstance(shas, list) else shas
        reqs = entry.get("requires", [])
        norm_entry: dict[str, Any] = {
            "version": entry.get("version"),
            "acquire": entry.get("acquire"),
            "accepted_sha256": norm_shas,
            "requires": list(reqs) if isinstance(reqs, list) else reqs,
            "license_url": entry.get("license_url"),
            "official_url": entry.get("official_url"),
        }
        _copy_optional_restricted_fields(entry, norm_entry)
        out[str(name)] = norm_entry
    return out


def _copy_optional_restricted_fields(entry: Mapping[str, Any], target: dict[str, Any]) -> None:
    for key in ("download_url", "register_url", "endpoint", "download_id"):
        if key in entry and entry[key] is not None:
            target[key] = entry[key]
    if "allowed_download_hosts" in entry and entry["allowed_download_hosts"] is not None:
        raw_hosts = entry["allowed_download_hosts"]
        target["allowed_download_hosts"] = (
            [str(h).strip().lower() for h in raw_hosts] if isinstance(raw_hosts, list) else raw_hosts
        )
    if "agreements" in entry and entry["agreements"] is not None:
        raw_ags = entry["agreements"]
        target["agreements"] = (
            [dict(a) if isinstance(a, Mapping) else a for a in raw_ags]
            if isinstance(raw_ags, list)
            else raw_ags
        )


def assemble_release(
    bundle: Mapping[str, Any],
    fragments: Sequence[Mapping[str, Any]],
    *,
    restricted: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble and strictly validate a release.json document."""
    product_version, source_commit, runtime = runtime_from_bundle(bundle)
    modules: dict[str, dict[str, Any]] = {}
    for frag in fragments:
        name, entry = module_entry_from_fragment(frag)
        if name in modules:
            raise ReleaseSchemaError(f"duplicate module fragment for {name!r}")
        modules[name] = entry
    release: dict[str, Any] = {
        "schema": 1,
        "product_version": product_version,
        "source_commit": source_commit,
        "runtime": runtime,
        "modules": {k: modules[k] for k in sorted(modules)},
        "restricted": {k: restricted[k] for k in sorted(restricted)} if restricted is not None else {},
    }
    errors = validate_release_manifest(release)
    if errors:
        raise ReleaseSchemaError("release.json validation failed:\n  " + "\n  ".join(errors))
    return release


def _load_json_object(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ReleaseSchemaError(f"failed to read JSON {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ReleaseSchemaError(f"expected JSON object in {path}")
    return data


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_asm = sub.add_parser("assemble", help="Assemble release.json from bundle.json and module fragments")
    p_asm.add_argument("--bundle", required=True, type=Path, help="Path to L-3 bundle.json")
    p_asm.add_argument("--module", action="append", required=True, type=Path, help="Path to <name>-module.json")
    p_asm.add_argument(
        "--restricted",
        type=Path,
        default=None,
        help="Path to restricted-tools.json (default: deploy/linux/restricted-tools.json)",
    )
    p_asm.add_argument("--out", required=True, type=Path, help="Output release.json path")

    p_val = sub.add_parser("validate", help="Validate an existing release.json file")
    p_val.add_argument("release_json", type=Path, help="Path to release.json")
    return parser


def _cmd_assemble(args: argparse.Namespace) -> int:
    bundle = _load_json_object(args.bundle)
    fragments = [_load_json_object(p) for p in args.module]
    if args.restricted is not None:
        restricted = restricted_from_table(_load_json_object(args.restricted))
    elif DEFAULT_RESTRICTED_TABLE.is_file():
        restricted = restricted_from_table(_load_json_object(DEFAULT_RESTRICTED_TABLE))
    else:
        restricted = {}
    release = assemble_release(bundle, fragments, restricted=restricted)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(release, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    sys.stdout.write(
        f"wrote {args.out} (version={release['product_version']} "
        f"runtime={release['runtime']['digest']} modules={','.join(release['modules'])} "
        f"restricted={','.join(release['restricted'])})\n"
    )
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    doc = _load_json_object(args.release_json)
    errors = validate_release_manifest(doc)
    if errors:
        for err in errors:
            sys.stderr.write(f"ERROR: {err}\n")
        return 1
    sys.stdout.write(f"release.json valid: {args.release_json}\n")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for assembling or validating release.json."""
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "assemble":
            return _cmd_assemble(args)
        if args.command == "validate":
            return _cmd_validate(args)
    except ReleaseSchemaError as exc:
        sys.stderr.write(f"ERROR: {exc}\n")
        return 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
