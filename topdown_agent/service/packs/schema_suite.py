"""Suite-level and families.yml JSON Schemas and validation."""
from __future__ import annotations

import re
import urllib.parse
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from jsonschema import Draft202012Validator

from .schema_probe import PACK_SCHEMA, PROBE_SCHEMA, format_errors, probe_problems

KNOWN_PLATFORMS: tuple[str, ...] = ("linux-64", "win-64", "linux-aarch64")
_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_PINNED_IMAGE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/:-]*@sha256:[0-9a-f]{64}$")

_STR = {"type": "string"}
_BOOL = {"type": "boolean"}
_STRS = {"type": "array", "items": _STR}
_NAME = {"type": "string", "pattern": "^[a-z0-9]+(-[a-z0-9]+)*$"}
_PLATFORM_ENUM = {"enum": list(KNOWN_PLATFORMS)}


def _obj(props: dict[str, Any], *, required: tuple[str, ...] = (), doc: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {"type": "object", "properties": props, "additionalProperties": False}
    if required:
        out["required"] = list(required)
    if doc:
        out["description"] = doc
    return out


_BUILD_SRC = _obj({"url": _STR, "sha256": _STR, "file": _STR}, required=("url", "sha256"))
_BUILD_SRC_FIELD: dict[str, Any] = {
    "type": ["object", "array"],
    "properties": {"url": _STR, "sha256": _STR, "file": _STR},
    "additionalProperties": False,
    "minItems": 1,
    "items": _BUILD_SRC,
}

_PLATFORM_ENTRY = _obj({
    "source": {"enum": ["pixi", "fetch", "build", "manual", "link"]}, "ref": _STR, "url": _STR,
    "file": _STR, "sha256": _STR, "runtime": _STR, "target": _PLATFORM_ENUM, "wine": _STR,
    "src": _BUILD_SRC_FIELD, "image": _STR, "recipe": _STR, "patches": _STRS,
    "keep": {**_STRS, "description": "Only for source: manual. Globs of archive members to keep; each must match."},
}, required=("source",))

_SUITE_PROPERTIES: dict[str, Any] = {
    "pack_schema": {"const": PACK_SCHEMA}, "id": _NAME, "version": {"type": "string", "minLength": 1},
    "pack_rev": {"type": "integer", "minimum": 1}, "requires_app": _STR, "panel": _STR,
    "license": _obj({"spdx": _STR, "redistributable": _BOOL, "terms_url": _STR, "notice": _STR},
                    required=("spdx", "redistributable")),
    "platforms": {"type": "object", "minProperties": 1, "propertyNames": _PLATFORM_ENUM,
                  "additionalProperties": _PLATFORM_ENTRY},
    "unsupported": {"type": "object", "propertyNames": _PLATFORM_ENUM, "additionalProperties": _STR},
    "runtime": _STRS,
    "probe": PROBE_SCHEMA,
    "acquire": _obj({"file": _STR, "sha256": _STR, "url": _STR, "instructions": _STR, "terms_url": _STR}),
    "requires_types": _STRS,
    "companion_executables": {"type": "array", "items": {"type": "string", "minLength": 1}, "uniqueItems": True},
}

_SUITE_REQUIRED = ("pack_schema", "id", "version", "pack_rev", "license", "platforms")


def suite_json_schema() -> dict[str, Any]:
    """JSON Schema for packs/<suite>/<version>/suite.yml."""
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": f"suite.yml (pack_schema {PACK_SCHEMA})",
        **_obj(_SUITE_PROPERTIES, required=_SUITE_REQUIRED),
    }


_SUITE_VALIDATOR = Draft202012Validator(suite_json_schema())


def _is_safe_rel_path(value: str) -> bool:
    if not value or value.startswith("/") or "\\" in value or any(ord(ch) < 32 for ch in value):
        return False
    return all(seg not in ("", ".", "..") for seg in value.split("/"))


def _is_safe_dockerfile_path(value: str) -> bool:
    if not _is_safe_rel_path(value) or ":" in value or "@" in value:
        return False
    base = value.rsplit("/", 1)[-1]
    return base == "Dockerfile" or base.startswith("Dockerfile.") or base.endswith(".Dockerfile")


def _build_src_item_problems(item: Any, label: str) -> list[str]:
    if not isinstance(item, Mapping):
        return [f"{label}: expected mapping with url and sha256"]
    out: list[str] = []
    url = str(item.get("url") or "").strip()
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("https", "http") or not parsed.netloc:
        out.append(f"{label}.url: expected http(s) URL")
    sha = str(item.get("sha256") or "").strip()
    if not _HEX64_RE.fullmatch(sha):
        out.append(f"{label}.sha256: expected 64-character hex sha256")
    raw_file = item.get("file")
    if raw_file is not None and (
        not isinstance(raw_file, str) or not _is_safe_rel_path(raw_file.strip()) or "/" in raw_file
    ):
        out.append(f"{label}.file: expected safe filename")
    return out


def _build_src_problems(raw_src: Any, prefix: str) -> list[str]:
    if isinstance(raw_src, Mapping):
        return _build_src_item_problems(raw_src, f"{prefix}.src")
    if isinstance(raw_src, list) and raw_src:
        out: list[str] = []
        for idx, item in enumerate(raw_src):
            out.extend(_build_src_item_problems(item, f"{prefix}.src.{idx}"))
        return out
    return [f"{prefix}.src: build source requires src mapping or non-empty list with url and sha256"]


def _build_entry_problems(plat: str, entry: Mapping[str, Any]) -> list[str]:
    prefix = f"platforms.{plat}"
    out = _build_src_problems(entry.get("src"), prefix)
    image = entry.get("image")
    img_str = image.strip() if isinstance(image, str) else ""
    if not (_PINNED_IMAGE_RE.fullmatch(img_str) or _is_safe_dockerfile_path(img_str)):
        out.append(
            f"{prefix}.image: build image must be a pinned @sha256:<64-hex> digest or safe relative Dockerfile path",
        )
    recipe = entry.get("recipe")
    if not isinstance(recipe, str) or not _is_safe_rel_path(recipe.strip()):
        out.append(f"{prefix}.recipe: must be a safe relative path within the pack directory")
    patches = entry.get("patches")
    if isinstance(patches, list):
        for idx, patch in enumerate(patches):
            if not isinstance(patch, str) or not _is_safe_rel_path(patch.strip()):
                out.append(f"{prefix}.patches.{idx}: must be a safe relative path within the pack directory")
    return out


def _build_source_problems(data: Mapping[str, Any]) -> list[str]:
    platforms = data.get("platforms")
    if not isinstance(platforms, Mapping):
        return []
    out: list[str] = []
    for plat, entry in platforms.items():
        if isinstance(entry, Mapping) and entry.get("source") == "build":
            out.extend(_build_entry_problems(str(plat), entry))
        if isinstance(entry, Mapping) and "keep" in entry and entry.get("source") != "manual":
            out.append(f"platforms.{plat}.keep: only supported for source: manual")
    return out


def suite_problems(data: Any) -> list[str]:
    """Validate suite.yml; reject unknown pack_schema generations and unknown keys."""
    if not isinstance(data, dict):
        return [f"<top level>: suite.yml must be a mapping, got {type(data).__name__}"]
    gen = data.get("pack_schema")
    if isinstance(gen, bool) or gen != PACK_SCHEMA:
        return [f"pack_schema: unsupported pack_schema {gen!r} (expected {PACK_SCHEMA})"]
    out = format_errors(_SUITE_VALIDATOR, data)
    if not out:
        if "probe" in data:
            out.extend(probe_problems(data["probe"]))
        out.extend(_build_source_problems(data))
    return out


@dataclass(frozen=True, slots=True)
class FamilyEntry:
    """One controlled-vocabulary entry loaded from ``packs/_formats/families.yml``."""

    key: str
    label_zh: str
    order: int


_FAMILY_ENTRY = _obj(
    {
        "key": _NAME,
        "label_zh": {"type": "string", "minLength": 1},
        "order": {"type": "integer", "minimum": 0},
    },
    required=("key", "label_zh", "order"),
)


def families_json_schema() -> dict[str, Any]:
    """JSON Schema for packs/_formats/families.yml."""
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": f"families.yml (schema_version {PACK_SCHEMA})",
        **_obj(
            {
                "schema_version": {"const": PACK_SCHEMA},
                "families": {"type": "array", "minItems": 1, "items": _FAMILY_ENTRY},
            },
            required=("schema_version", "families"),
        ),
    }


_FAMILIES_VALIDATOR = Draft202012Validator(families_json_schema())


def _duplicate_family_key_problems(entries: Any) -> list[str]:
    if not isinstance(entries, list):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for idx, entry in enumerate(entries):
        key = entry.get("key") if isinstance(entry, dict) else None
        if not isinstance(key, str) or not key:
            continue
        if key in seen:
            out.append(f"families.{idx}.key: duplicate family key {key!r}")
        seen.add(key)
    return out


def families_problems(data: Any) -> list[str]:
    """Validate packs/_formats/families.yml; reject unknown schema versions, invalid rows, and duplicate keys."""
    if not isinstance(data, dict):
        return [f"<top level>: families.yml must be a mapping, got {type(data).__name__}"]
    gen = data.get("schema_version")
    if isinstance(gen, bool) or gen != PACK_SCHEMA:
        return [f"schema_version: unsupported schema_version {gen!r} (expected {PACK_SCHEMA})"]
    return [*format_errors(_FAMILIES_VALIDATOR, data), *_duplicate_family_key_problems(data.get("families"))]
