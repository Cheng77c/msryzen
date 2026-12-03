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

Skills come from one place: ``topdown_agent/skills/``, shipped with the
package. Nothing at runtime writes a skill; shipped skills change by a
reviewed change to the package.

This module only parses/validates/loads manifests, with discovery and caching
layered on top.
"""
from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock

import yaml

logger = logging.getLogger(__name__)

# Resolves to ``topdown_agent/skills`` (package-level, first-class — skills are
# a superset of knowledge cards, so they live beside knowledge/, not under it).
_DEFAULT_DIR = Path(__file__).resolve().parent.parent / "skills"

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

# Cache keyed by skills root → (signature, {name: manifest}). The
# signature is a frozenset of (skill_dir, SKILL.md mtime_ns, resource paths)
# so edits, additions and resource churn all invalidate.
_cache: dict[Path, tuple[frozenset, dict[str, "SkillManifest"]]] = {}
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


def _list_files(root: Path) -> list[Path]:
    """Every file under ``root``, walked with ``os.listdir``.

    Not ``rglob``: that iterates ``os.scandir``, which langgraph dev's
    blockbuster refuses on the event loop. The prompt's skill catalog is built
    on that loop, and the builder swallows errors — so a single skill shipping
    a ``scripts/`` directory made the whole catalog disappear, silently, on
    every turn. ``os.listdir`` and ``os.stat`` are on the allowed side.
    """
    found: list[Path] = []
    stack = [(root, 0)]
    while stack:
        d, depth = stack.pop()
        for entry in os.listdir(d):
            p = d / entry
            if p.is_dir():
                if depth < _MAX_RESOURCE_DEPTH:
                    stack.append((p, depth + 1))
            elif p.is_file():
                found.append(p)
    return found


def _scan_resources(skill_dir: Path) -> list[str]:
    """Relative paths of a skill's level-3 resources (contents NOT read)."""
    found: list[str] = []
    for sub in _RESOURCE_DIRS:
        root = skill_dir / sub
        if not root.is_dir():
            continue
        # Always "/": these are resource names handed to the model and joined
        # back onto skill_dir, and Path accepts "/" on every platform.
        found.extend(p.relative_to(skill_dir).as_posix() for p in _list_files(root))
    return sorted(found)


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
    text = (skill_dir / "SKILL.md").read_text(encoding="utf-8")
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
        resources=_scan_resources(skill_dir),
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


def _scan_dir(base: Path) -> list[Path]:
    if not base.is_dir():
        return []
    return sorted(p for p in base.iterdir() if (p / "SKILL.md").is_file())


def discover(*, base_dir: Path | None = None) -> dict[str, SkillManifest]:
    """Scan ``*/SKILL.md`` under the shipped skills dir → ``{name: manifest}``.

    An explicit ``base_dir`` scans that directory instead (tests /
    knowledge_router).

    Invalid skills are logged and skipped (knowledge is supplementary, never a
    critical path). Cached on the set of (dir, SKILL.md mtime_ns, resources),
    so an edit or addition invalidates.
    """
    root = base_dir if base_dir is not None else _DEFAULT_DIR
    dirs = _scan_dir(root)

    try:
        # The resource *list* (not its mtimes) is part of the signature: a
        # SKILL.md mtime alone cannot see a file added under scripts/, which
        # would leave the manifest advertising a stale resource index.
        signature = frozenset(
            (p, (p / "SKILL.md").stat().st_mtime_ns, tuple(_scan_resources(p)))
            for p in dirs
        )
    except OSError:
        signature = None

    if signature is not None:
        with _cache_lock:
            cached = _cache.get(root)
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

    if signature is not None:
        with _cache_lock:
            _cache[root] = (signature, manifests)
    return manifests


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
    "SkillManifest",
    "SkillManifestError",
    "discover",
    "load_body",
    "parse_manifest",
    "render_skill_for_llm",
    "reset_cache_for_tests",
    "spec_problems",
    "validate_allowed_tools",
]
