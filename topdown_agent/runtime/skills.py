"""SKILL.md manifest layer (Agent Skills spec, agentskills.io).

A *skill* is a directory ``<base>/<name>/SKILL.md`` whose YAML frontmatter
carries ``name`` and ``description`` and, optionally, the other keys the spec
allows: ``license``, ``compatibility``, ``metadata`` and ``allowed-tools``. The
markdown body is the knowledge content, returned to the LLM verbatim (replacing
the old flat ``knowledge/<tool>.md`` cards).

Our own keys (``tool`` / ``last-updated`` / ``sources`` / ``families`` …) live
under ``metadata``, as the spec asks. They used to sit at the top level, which
the spec's reference validator rejects; that layout is still read, and
``spec_problems`` reports it.

Skills come from two read-only sources:
1. General domain/platform skills under ``topdown_agent/skills/``.
2. Tool-specific skills shipped inside registered tool packs under
   ``<pack_root>/skills/<tool_id>/``, exposed under the ``tool:<tool_id>``
   namespace.

Nothing at runtime writes a skill; shipped skills change by a reviewed change
to the package.

This module only parses/validates/loads manifests, with discovery and caching
layered on top.
"""
from __future__ import annotations

import logging
import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from threading import Lock
from typing import Any

import yaml

from topdown_agent import path_bounds

logger = logging.getLogger(__name__)

# Resolves to ``topdown_agent/skills`` (package-level, first-class — skills are
# a superset of knowledge cards, so they live beside knowledge/, not under it).
_SHIPPED_DIR = Path(__file__).resolve().parent.parent / "skills"
_DEFAULT_DIR = _SHIPPED_DIR

# Namespace prefix for tool-specific skills loaded from tool packs.
TOOL_SKILL_PREFIX = "tool:"

# Level-3 resource dirs (Agent Skills spec): supporting files a skill ships
# alongside its instructions. Their *paths* are surfaced to the LLM; their
# contents are never read here.
_RESOURCE_DIRS = ("scripts", "references", "assets")

# A resource tree deeper than this is a symlink loop, not a skill.
_MAX_RESOURCE_DEPTH = 8

# ── Agent Skills spec ────────────────────────────────────────────────────────

# The only keys the spec allows at the top of the frontmatter.
SPEC_FIELDS = frozenset({
    "name", "description", "license", "compatibility", "metadata", "allowed-tools",
})
MAX_NAME_CHARS = 64
MAX_DESCRIPTION_CHARS = 1024
MAX_COMPATIBILITY_CHARS = 500
NAME_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")

# Top-level keys this project wrote before moving them under ``metadata``,
# mapped to their metadata key.
_LEGACY_KEYS = {
    "tool": "tool",
    "last_updated": "last-updated",
    "sources": "sources",
    "families": "families",
    "tool_type": "tool-type",
    "primary_tool": "primary-tool",
}

# ``metadata`` key that keeps a skill out of the model's catalog; the user can
# still invoke it by name.
IMPLICIT_INVOCATION_KEY = "allow-implicit-invocation"

# ``metadata`` key holding the one-sentence purpose shown in the model's
# catalog, one line per skill. Skills without it (vendored ones)
# fall back to the first sentence of the description.
INDEX_LINE_KEY = "index-line"
INDEX_LINE_FALLBACK_CHARS = 100

# ``metadata`` key naming the catalog group a skill is listed under, and the
# groups in catalog order. Every shipped skill declares one.
PACK_KEY = "pack"
PACKS = ("platform", "topdown", "bottomup", "stats")

# Tool names third-party skills use for the same primitives (Claude Code,
# Codex), mapped onto ours. ``allowed-tools`` is declarative here, but a
# vendored skill should validate against our registry without being edited.
_FOREIGN_TOOLS = {
    "read": "read_file",
    "write": "write_file",
    "edit": "edit_file",
    "multiedit": "edit_file",
    "bash": "bash",
    "glob": "file_search",
    "grep": "file_search",
    "ls": "list_directory",
}

# Cache keyed by (skills root, workspace) → (signature, {name: manifest}). The
# signature is a frozenset of (skill_dir, SKILL.md mtime_ns, resource paths)
# so edits, additions and resource churn all invalidate.
_cache: dict[tuple[Path, Path | None], tuple[frozenset, dict[str, "SkillManifest"]]] = {}
_cache_lock = Lock()


class SkillManifestError(Exception):
    """Raised when a SKILL.md is structurally invalid."""


@dataclass(frozen=True)
class SkillManifest:
    name: str
    description: str
    allowed_tools: list[str]
    body: str
    dir: Path
    families: list[str] | None = None
    last_updated: str | None = None
    sources: list[str] = field(default_factory=list)
    resources: list[str] = field(default_factory=list)
    license: str | None = None
    compatibility: str | None = None
    metadata: dict[str, str] = field(default_factory=dict)
    tool: str | None = None
    scope: str = "seed"

    @property
    def allow_implicit_invocation(self) -> bool:
        flag = self.metadata.get(IMPLICIT_INVOCATION_KEY, "true")
        return flag.strip().lower() != "false"

    @property
    def index_line(self) -> str:
        """One sentence for the catalog: ``metadata.index-line``, else the
        description's first sentence, cut to ``INDEX_LINE_FALLBACK_CHARS``."""
        line = " ".join(self.metadata.get(INDEX_LINE_KEY, "").split())
        if line:
            return line
        text = " ".join(self.description.split())
        m = re.search(r"[。；]|[.;](?:\s|$)", text)
        first = text[: m.end()].strip() if m else text
        if len(first) > INDEX_LINE_FALLBACK_CHARS:
            first = first[: INDEX_LINE_FALLBACK_CHARS - 1] + "…"
        return first


def _split_frontmatter(text: str) -> tuple[dict, str]:
    if not text.startswith("---\n"):
        raise SkillManifestError("SKILL.md missing frontmatter")
    end = text.find("\n---", 4)
    if end == -1:
        raise SkillManifestError("SKILL.md frontmatter not terminated")
    fm_text = text[4:end]
    body = text[end + 4 :]
    if body.startswith("\n"):
        body = body[1:]
    data = yaml.safe_load(fm_text) or {}
    if not isinstance(data, dict):
        raise SkillManifestError("SKILL.md frontmatter is not a mapping")
    return data, body


def _list_files(root: Path, *, reject_symlinks: bool = False) -> list[Path]:
    """Every file under ``root``, walked with ``os.listdir`` without following symlinks.

    Not ``rglob``: that iterates ``os.scandir``, which langgraph dev's
    blockbuster refuses on the event loop. ``os.listdir`` and ``os.stat`` are on
    the allowed side.
    """
    if path_bounds.is_link_or_junction(root):
        if reject_symlinks:
            raise SkillManifestError(f"{root.name}: symlink not allowed in skill directory")
        return []
    found: list[Path] = []
    stack = [(root, 0)]
    while stack:
        d, depth = stack.pop()
        for entry in os.listdir(d):
            p = d / entry
            if path_bounds.is_link_or_junction(p):
                if reject_symlinks:
                    raise SkillManifestError(f"{entry}: symlink not allowed in skill directory")
                continue
            if p.is_dir() and depth < _MAX_RESOURCE_DEPTH:
                stack.append((p, depth + 1))
            elif p.is_file():
                found.append(p)
    return found


def _scan_resources(skill_dir: Path, *, reject_symlinks: bool = False) -> list[str]:
    """Relative paths of a skill's level-3 resources (contents NOT read)."""
    found: list[str] = []
    for sub in _RESOURCE_DIRS:
        root = skill_dir / sub
        if path_bounds.is_link_or_junction(root):
            if reject_symlinks:
                raise SkillManifestError(f"{skill_dir.name}: resource dir {sub!r} must not be a symlink")
            continue
        if not root.is_dir():
            continue
        # Always "/": these are resource names handed to the model and joined
        # back onto skill_dir, and Path accepts "/" on every platform.
        found.extend(
            p.relative_to(skill_dir).as_posix()
            for p in _list_files(root, reject_symlinks=reject_symlinks)
        )
    return sorted(found)


def _walk_resource_signature(
    skill_dir: Path,
    root: Path,
    entries: list[tuple[str, bool]],
) -> None:
    stack = [(root, 0)]
    while stack:
        d, depth = stack.pop()
        for name in os.listdir(d):
            p = d / name
            is_link = path_bounds.is_link_or_junction(p)
            if is_link or p.is_file():
                entries.append((p.relative_to(skill_dir).as_posix(), is_link))
            elif p.is_dir() and depth < _MAX_RESOURCE_DEPTH:
                stack.append((p, depth + 1))


def _resource_signature(skill_dir: Path) -> tuple[tuple[str, bool], ...]:
    """Snapshot resource entries and symlink presence without following symlinks."""
    entries: list[tuple[str, bool]] = []
    for sub in _RESOURCE_DIRS:
        root = skill_dir / sub
        if path_bounds.is_link_or_junction(root):
            entries.append((sub, True))
        elif root.is_dir():
            _walk_resource_signature(skill_dir, root, entries)
    return tuple(sorted(entries))


def _parse_allowed_tools(raw: object) -> list[str]:
    """Normalise ``allowed-tools`` from either YAML form, onto our tool names.

    The Agent Skills spec's own examples write it unquoted —
    ``allowed-tools: Read Write Edit`` — which YAML delivers as a single
    string, and ``list()`` on a string is a list of its characters. That turned
    one field into thirty bogus tool names, each of which then failed
    ``validate_allowed_tools``. Third-party skills use the string form far more
    often than the list form, so both have to work. Their tool names are other
    harnesses' (``Read``, ``Bash(git:*)``), so those are mapped onto ours.
    """
    if raw is None:
        return []
    if isinstance(raw, str):
        items = [t for t in re.split(r"[,\s]+", raw.strip()) if t]
    else:
        items = [str(t) for t in raw]
    out: list[str] = []
    for item in items:
        bare = item.split("(", 1)[0]
        tool = _FOREIGN_TOOLS.get(bare.lower(), bare)
        if tool not in out:
            out.append(tool)
    return out


def _as_list(value: object) -> list[str]:
    """A metadata value (comma-separated string) or a legacy YAML list."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(v).strip() for v in value if str(v).strip()]
    return [v.strip() for v in str(value).split(",") if v.strip()]


def _effective_metadata(data: dict) -> dict[str, object]:
    """``metadata`` plus any legacy top-level key it does not already carry."""
    raw = data.get("metadata")
    meta: dict[str, object] = dict(raw) if isinstance(raw, dict) else {}
    for legacy, key in _LEGACY_KEYS.items():
        if legacy in data and key not in meta:
            meta[key] = data[legacy]
    return meta


def parse_manifest(skill_dir: Path) -> SkillManifest:
    """Read ``<skill_dir>/SKILL.md`` into a validated SkillManifest.

    Only what would make the skill unusable is an error here. Everything else
    the spec forbids is reported by :func:`spec_problems`; the shipped skills are
    held to the spec by a test.
    """
    skill_md = skill_dir / "SKILL.md"
    if path_bounds.is_link_or_junction(skill_md):
        raise SkillManifestError(f"{skill_dir.name}: SKILL.md must not be a symlink")
    text = skill_md.read_text(encoding="utf-8")
    data, body = _split_frontmatter(text)

    name = data.get("name")
    if not name or not isinstance(name, str):
        raise SkillManifestError(f"{skill_dir.name}: frontmatter missing 'name'")
    if name != skill_dir.name:
        raise SkillManifestError(
            f"{skill_dir.name}: name {name!r} must match directory name"
        )
    description = data.get("description")
    if not description or not isinstance(description, str) or not description.strip():
        raise SkillManifestError(f"{name}: frontmatter missing non-empty 'description'")

    meta = _effective_metadata(data)
    families = _as_list(meta["families"]) if "families" in meta else None
    last_updated = meta.get("last-updated")
    tool = meta.get("tool")
    license_ = data.get("license")
    compatibility = data.get("compatibility")

    return SkillManifest(
        name=name,
        description=description.strip(),
        allowed_tools=_parse_allowed_tools(data.get("allowed-tools")),
        body=body,
        dir=skill_dir,
        families=families,
        last_updated=str(last_updated) if last_updated is not None else None,
        sources=_as_list(meta.get("sources")),
        resources=_scan_resources(skill_dir, reject_symlinks=True),
        license=str(license_) if license_ is not None else None,
        compatibility=str(compatibility).strip() if compatibility else None,
        metadata={
            str(k): ", ".join(_as_list(v)) if isinstance(v, (list, tuple)) else str(v)
            for k, v in meta.items()
        },
        tool=str(tool) if tool is not None else None,
    )


def spec_problems(skill_dir: Path) -> list[str]:
    """What in ``<skill_dir>/SKILL.md`` the Agent Skills spec, or this
    project's card rules, do not allow.

    Empty means the skill passes the spec's reference validator (skills-ref)
    and declares its catalog group in ``metadata.pack``.
    The loader stays lenient; CI uses this to hold shipped skills to the spec.
    """
    try:
        text = (skill_dir / "SKILL.md").read_text(encoding="utf-8")
        data, _ = _split_frontmatter(text)
    except (OSError, SkillManifestError, yaml.YAMLError) as exc:
        return [str(exc)]

    problems: list[str] = []
    for key in sorted(set(data) - SPEC_FIELDS, key=str):
        hint = f" (put it under metadata as {_LEGACY_KEYS[key]!r})" if key in _LEGACY_KEYS else ""
        problems.append(f"unexpected frontmatter field {key!r}{hint}")

    name = data.get("name")
    if not isinstance(name, str) or not name:
        problems.append("name is required")
    else:
        if len(name) > MAX_NAME_CHARS:
            problems.append(f"name exceeds {MAX_NAME_CHARS} characters")
        if not NAME_RE.match(name):
            problems.append(
                "name may only contain lowercase letters, digits and single "
                "hyphens, and may not start or end with a hyphen"
            )
        if name != skill_dir.name:
            problems.append("name must match the directory name")

    description = data.get("description")
    if not isinstance(description, str) or not description.strip():
        problems.append("description is required")
    elif len(description.strip()) > MAX_DESCRIPTION_CHARS:
        problems.append(f"description exceeds {MAX_DESCRIPTION_CHARS} characters")

    if "compatibility" in data:
        comp = data["compatibility"]
        if not isinstance(comp, str) or not comp.strip() or len(comp) > MAX_COMPATIBILITY_CHARS:
            problems.append(f"compatibility must be 1-{MAX_COMPATIBILITY_CHARS} characters")

    if "license" in data and not isinstance(data["license"], str):
        problems.append("license must be a string")

    meta = data.get("metadata")
    if "metadata" in data and (not isinstance(meta, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in meta.items()
    )):
        problems.append("metadata must map string keys to string values")
    pack = meta.get(PACK_KEY) if isinstance(meta, dict) else None
    if pack not in PACKS:
        problems.append(f"metadata.{PACK_KEY} must be one of {', '.join(PACKS)}")
    return problems


@dataclass(frozen=True)
class _PackSkillSource:
    tool_id: str
    origin: str
    pack_root: Path


def _spec_pack_root(spec: Any, tool_id: str, origin: str) -> Path | None:
    del tool_id, origin
    pack = getattr(spec, "pack", None)
    suite_dir = getattr(pack, "suite_dir", None) if pack is not None else None
    return Path(suite_dir) if suite_dir is not None else None


def _pack_sources_from_specs(
    specs: Iterable[Any] | Mapping[str, Any],
) -> tuple[list[_PackSkillSource], frozenset[str]]:
    items = list(specs.values()) if isinstance(specs, Mapping) else list(specs)
    builtin_ids: set[str] = set()
    sources: list[_PackSkillSource] = []
    for spec in items:
        tool_id = str(getattr(spec, "name", "") or "")
        origin = str(getattr(spec, "origin", "builtin") or "builtin")
        if not tool_id:
            continue
        if origin == "builtin":
            builtin_ids.add(tool_id)
        if origin not in ("builtin", "user", "workspace"):
            continue
        pack_root = _spec_pack_root(spec, tool_id, origin)
        if pack_root is not None:
            sources.append(_PackSkillSource(tool_id=tool_id, origin=origin, pack_root=pack_root))
    sources.sort(key=lambda s: (0 if s.origin == "builtin" else 1, s.tool_id, str(s.pack_root)))
    return sources, frozenset(builtin_ids)


def _user_pack_sources(
    builtin_ids: frozenset[str],
    *,
    workspace: str | Path | None = None,
) -> list[_PackSkillSource]:
    """Return admitted, enabled user/workspace pack skill sources from the registry."""
    from topdown_agent.service import registry

    view = registry.view(workspace)
    sources: list[_PackSkillSource] = []
    for name, spec in sorted(view.tools.items()):
        origin = str(getattr(spec, "origin", "builtin") or "builtin")
        if origin not in ("user", "workspace"):
            continue
        if name in builtin_ids:
            logger.warning("skills: ignoring %s pack %s that collides with builtin tool", origin, name)
            continue
        pack_root = _spec_pack_root(spec, name, origin)
        if pack_root is not None:
            sources.append(_PackSkillSource(tool_id=name, origin=origin, pack_root=pack_root))
    return sources


def _registered_pack_sources(
    *,
    workspace: str | Path | None = None,
) -> tuple[list[_PackSkillSource], frozenset[str]]:
    from topdown_agent.service.specs import TOOL_SPECS

    builtin_sources, builtin_ids = _pack_sources_from_specs(TOOL_SPECS)
    user_sources = _user_pack_sources(builtin_ids, workspace=workspace)
    return [*builtin_sources, *user_sources], builtin_ids


def builtin_pack_skill_roots() -> tuple[Path, ...]:
    """Return existing ``skills/`` directories of registered builtin packs (never user packs)."""
    from topdown_agent.service.specs import TOOL_SPECS

    seen: set[Path] = set()
    roots: list[Path] = []
    for spec in TOOL_SPECS.values():
        if getattr(spec, "origin", None) != "builtin":
            continue
        pack = getattr(spec, "pack", None)
        suite_dir = getattr(pack, "suite_dir", None) if pack is not None else None
        if suite_dir is None:
            continue
        skills_dir = Path(suite_dir) / "skills"
        if path_bounds.is_link_or_junction(skills_dir) or not os.path.isdir(skills_dir):
            continue
        if not path_bounds.is_within(suite_dir, skills_dir):
            continue
        if skills_dir not in seen:
            seen.add(skills_dir)
            roots.append(skills_dir)
    return tuple(sorted(roots, key=str))


def builtin_pack_skill_dirs() -> dict[str, Path]:
    """Enumerate every ``skills/<name>/SKILL.md`` under builtin packs without skipping invalid cards."""
    out: dict[str, Path] = {}
    for skills_root in builtin_pack_skill_roots():
        for name in sorted(os.listdir(skills_root)):
            cand = skills_root / name
            if os.path.isfile(cand / "SKILL.md"):
                out[f"{TOOL_SKILL_PREFIX}{name}"] = cand
    return out


def _validate_pack_skill_dir(pack_root: Path, tool_id: str) -> Path | None:
    """Resolve ``<pack_root>/skills/<tool_id>`` with strict symlink and containment checks."""
    skills_root = pack_root / "skills"
    if path_bounds.is_link_or_junction(skills_root):
        raise SkillManifestError(f"{tool_id}: pack skills directory must not be a symlink")
    if not skills_root.is_dir():
        return None
    skill_dir = skills_root / tool_id
    if path_bounds.is_link_or_junction(skill_dir):
        raise SkillManifestError(f"{tool_id}: pack skill directory must not be a symlink")
    if not skill_dir.is_dir():
        return None
    skill_md = skill_dir / "SKILL.md"
    if path_bounds.is_link_or_junction(skill_md):
        raise SkillManifestError(f"{tool_id}: SKILL.md must not be a symlink")
    if not skill_md.is_file():
        return None
    if not path_bounds.is_within(pack_root, skill_dir) or not path_bounds.is_within(skill_dir, skill_md):
        raise SkillManifestError(f"{tool_id}: pack skill escapes pack root")
    for entry in os.listdir(skill_dir):
        if path_bounds.is_link_or_junction(skill_dir / entry):
            raise SkillManifestError(f"{tool_id}: symlink {entry!r} not allowed in pack skill directory")
    return skill_dir


def _dir_signature_entry(kind: str, tag: str, skill_dir: Path) -> tuple[Any, ...]:
    skill_md = skill_dir / "SKILL.md"
    is_link = path_bounds.is_link_or_junction(skill_dir) or path_bounds.is_link_or_junction(skill_md)
    mtime_ns = 0 if is_link else skill_md.stat().st_mtime_ns
    return (kind, tag, skill_dir, is_link, mtime_ns, _resource_signature(skill_dir))


def _build_signature(
    dirs: list[Path],
    sources: list[_PackSkillSource],
) -> frozenset[tuple[Any, ...]] | None:
    entries: list[tuple[Any, ...]] = []
    try:
        for p in dirs:
            entries.append(_dir_signature_entry("seed", p.name, p))
        for src in sources:
            skill_dir = src.pack_root / "skills" / src.tool_id
            skill_md = skill_dir / "SKILL.md"
            if path_bounds.is_link_or_junction(src.pack_root / "skills") or path_bounds.is_link_or_junction(skill_dir):
                entries.append(("pack-link", src.tool_id, src.origin, skill_dir))
            elif skill_md.is_file() or path_bounds.is_link_or_junction(skill_md):
                entries.append(_dir_signature_entry("pack", f"{src.origin}:{src.tool_id}", skill_dir))
    except OSError:
        return None
    return frozenset(entries)


def _load_pack_skills(
    sources: list[_PackSkillSource],
    builtin_ids: frozenset[str],
    manifests: dict[str, SkillManifest],
) -> None:
    for src in sources:
        skill_name = f"{TOOL_SKILL_PREFIX}{src.tool_id}"
        if src.origin != "builtin" and src.tool_id in builtin_ids:
            logger.warning("skills: refusing user pack skill %s shadowing builtin tool", skill_name)
            continue
        if skill_name in manifests:
            logger.warning("skills: skipping duplicate pack skill %s from %s", skill_name, src.pack_root)
            continue
        try:
            skill_dir = _validate_pack_skill_dir(src.pack_root, src.tool_id)
        except (SkillManifestError, OSError) as exc:
            logger.warning("skills: skipping unsafe pack skill %s: %s", skill_name, exc)
            continue
        if skill_dir is None:
            continue
        if src.tool_id in manifests and src.origin != "builtin":
            logger.warning("skills: refusing user pack skill %s colliding with general skill", skill_name)
            continue
        try:
            manifest = parse_manifest(skill_dir)
        except (SkillManifestError, OSError, yaml.YAMLError) as exc:
            logger.warning("skills: skipping invalid pack skill %s: %s", skill_name, exc)
            continue
        manifests[skill_name] = replace(
            manifest,
            name=skill_name,
            tool=manifest.tool or src.tool_id,
            scope="seed" if src.origin == "builtin" else "user",
        )


def _scan_dir(base: Path) -> list[Path]:
    if not os.path.isdir(base):
        return []
    out: list[Path] = []
    for name in sorted(os.listdir(base)):
        cand = base / name
        if os.path.isfile(cand / "SKILL.md"):
            out.append(cand)
    return out


def discover(
    *,
    base_dir: Path | None = None,
    pack_tools: Iterable[Any] | Mapping[str, Any] | None = None,
    workspace: str | Path | None = None,
) -> dict[str, SkillManifest]:
    """Scan shipped general skills and registered pack skills → ``{name: manifest}``.

    An explicit ``base_dir`` scans that directory instead of the shipped skills
    dir (tests / knowledge_router). Registered tool-pack skills are merged as
    ``tool:<tool_id>`` when running against the shipped skills dir or when
    ``pack_tools`` is passed explicitly.

    Invalid skills are logged and skipped (knowledge is supplementary, never a
    critical path). Cached on the set of (dir, SKILL.md mtime_ns, resources),
    so an edit or addition invalidates.
    """
    root = base_dir if base_dir is not None else _DEFAULT_DIR
    ws_key = Path(workspace).resolve() if workspace is not None else None
    cache_key = (root, ws_key)
    if pack_tools is not None:
        sources, builtin_ids = _pack_sources_from_specs(pack_tools)
        use_cache = False
    elif base_dir is None and root == _SHIPPED_DIR:
        sources, builtin_ids = _registered_pack_sources(workspace=workspace)
        use_cache = True
    else:
        sources, builtin_ids = [], frozenset()
        use_cache = True

    dirs = _scan_dir(root)
    signature = _build_signature(dirs, sources) if use_cache else None
    if signature is not None:
        with _cache_lock:
            cached = _cache.get(cache_key)
            if cached is not None and cached[0] == signature:
                return cached[1]

    manifests: dict[str, SkillManifest] = {}
    for d in dirs:
        try:
            m = parse_manifest(d)
        except (SkillManifestError, OSError, yaml.YAMLError) as exc:
            logger.warning("skills: skipping invalid skill %s: %s", d.name, exc)
            continue
        manifests[m.name] = m
    _load_pack_skills(sources, builtin_ids, manifests)

    if signature is not None:
        with _cache_lock:
            _cache[cache_key] = (signature, manifests)
    return manifests


def _foreign_pack_skill_dirs(sources: list[_PackSkillSource]) -> list[str]:
    registered_by_root: dict[Path, set[str]] = {}
    for src in sources:
        registered_by_root.setdefault(src.pack_root, set()).add(src.tool_id)
    conflicts: list[str] = []
    for pack_root, allowed_ids in sorted(registered_by_root.items(), key=lambda kv: str(kv[0])):
        skills_root = pack_root / "skills"
        if path_bounds.is_link_or_junction(skills_root) or not skills_root.is_dir():
            continue
        for entry in sorted(os.listdir(skills_root)):
            cand = skills_root / entry
            if entry in allowed_ids or path_bounds.is_link_or_junction(cand):
                continue
            if (cand / "SKILL.md").is_file():
                conflicts.append(
                    f"foreign skill directory '{entry}' under {skills_root} does not match any tool in pack"
                )
    return conflicts


def skill_conflicts(
    *,
    base_dir: Path | None = None,
    pack_tools: Iterable[Any] | Mapping[str, Any] | None = None,
    workspace: str | Path | None = None,
) -> list[str]:
    """Detect skill name collisions and unauthorized pack skill shadowing."""
    root = base_dir if base_dir is not None else _DEFAULT_DIR
    if pack_tools is not None:
        sources, builtin_ids = _pack_sources_from_specs(pack_tools)
    elif base_dir is None and root == _SHIPPED_DIR:
        sources, builtin_ids = _registered_pack_sources(workspace=workspace)
    else:
        sources, builtin_ids = [], frozenset()

    general_names = {d.name for d in _scan_dir(root)}
    seen_pack_skills: dict[str, Path] = {}
    conflicts: list[str] = []
    for src in sources:
        skill_name = f"{TOOL_SKILL_PREFIX}{src.tool_id}"
        skill_dir = src.pack_root / "skills" / src.tool_id
        has_skill = not path_bounds.is_link_or_junction(skill_dir) and (skill_dir / "SKILL.md").is_file()
        if src.origin != "builtin" and src.tool_id in builtin_ids:
            conflicts.append(f"user pack at {src.pack_root} attempts to shadow builtin tool '{src.tool_id}'")
            continue
        if not has_skill:
            continue
        if src.tool_id in general_names:
            conflicts.append(f"general skill '{src.tool_id}' duplicates pack skill '{skill_name}'")
        if skill_name in seen_pack_skills:
            conflicts.append(
                f"duplicate pack skill '{skill_name}' in {src.pack_root} (already in {seen_pack_skills[skill_name]})"
            )
            continue
        seen_pack_skills[skill_name] = src.pack_root
    conflicts.extend(_foreign_pack_skill_dirs(sources))
    return conflicts


def render_skill_for_llm(manifest: SkillManifest) -> str:
    """SKILL.md body verbatim, plus what the agent needs around it.

    Environment requirements (``compatibility``) come first, so they are read
    before any instruction that depends on them. Level 3 stays lazy: resource
    paths are listed, never inlined. A skill with neither renders byte-for-byte
    as its body.
    """
    lines: list[str] = []
    if manifest.compatibility:
        lines += [f"> 环境要求：{manifest.compatibility}", ""]
    lines.append(manifest.body)
    if manifest.resources:
        lines += ["", "---", "", "## 可用资源（按需读取或直接执行）", ""]
        for rel in manifest.resources:
            lines.append(f"- `{manifest.dir / rel}`")
        lines += [
            "",
            "脚本用 `bash` 工具直接运行（例：`python <上面的脚本路径> <参数>`），"
            "不要把内容抄进你自己的脚本；参考文档用 `read_file` 按需读取。",
        ]
    return "\n".join(lines)


def load_body(name: str, *, base_dir: Path | None = None) -> str | None:
    """Return the SKILL.md body for ``name``, or None if missing/invalid."""
    m = discover(base_dir=base_dir).get(name)
    return m.body if m is not None else None


def validate_allowed_tools(
    manifest: SkillManifest, known_tools: set[str]
) -> list[str]:
    """Return the allowed-tools entries that are not in ``known_tools``."""
    return [t for t in manifest.allowed_tools if t not in known_tools]


def reset_cache_for_tests() -> None:
    with _cache_lock:
        _cache.clear()


__all__ = [
    "IMPLICIT_INVOCATION_KEY",
    "MAX_COMPATIBILITY_CHARS",
    "MAX_DESCRIPTION_CHARS",
    "MAX_NAME_CHARS",
    "NAME_RE",
    "PACKS",
    "PACK_KEY",
    "SPEC_FIELDS",
    "TOOL_SKILL_PREFIX",
    "SkillManifest",
    "SkillManifestError",
    "builtin_pack_skill_dirs",
    "builtin_pack_skill_roots",
    "discover",
    "load_body",
    "parse_manifest",
    "render_skill_for_llm",
    "reset_cache_for_tests",
    "skill_conflicts",
    "spec_problems",
    "validate_allowed_tools",
]
