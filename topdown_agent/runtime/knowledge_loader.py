"""Knowledge-card loader — thin compatibility layer over the skills store.

Cards now physically live as ``topdown_agent/skills/<name>/SKILL.md`` (see
:mod:`topdown_agent.runtime.skills`). This module preserves the historical
public API so existing consumers (the ``load_skill`` tool and the
param-suggester pre-injection) keep working unchanged:

* :func:`load_card` — returns a skill's markdown body (frontmatter stripped),
  honouring the same ``dataset_family`` filter rule as before.
* :func:`list_card_index` — returns ``[(name, description), ...]`` for every
  skill in scope.
* :func:`catalog` — the manifests the always-on "Available Skills" block lists:
  every skill in scope except those that only the user may invoke.

Only the shipped skills are in scope. Discovery, caching, and validation live in :mod:`topdown_agent.runtime.skills`.
"""
from __future__ import annotations

from pathlib import Path

from topdown_agent.runtime import skills

_DEFAULT_DIR = skills._DEFAULT_DIR


def load_card(
    tool: str,
    *,
    base_dir: Path | None = None,
    dataset_family: str | None = None,
) -> str | None:
    """Return a skill's rendered card, or None if missing OR filtered out.

    "Rendered" = the SKILL.md body, plus an index of the skill's level-3
    resource paths when it ships any (see ``skills.render_skill_for_llm``).
    Skills without resources render byte-identically to their body.

    Filter rule (unchanged):
      - skill has no ``families`` frontmatter → always returned
      - ``dataset_family`` is None or 'unknown' → always returned
      - else returned iff ``dataset_family`` in the skill's families list
    """
    manifest = skills.discover(base_dir=base_dir).get(tool)
    if manifest is None:
        return None
    families = manifest.families
    if (
        families
        and dataset_family
        and dataset_family != "unknown"
        and dataset_family not in families
    ):
        return None
    return skills.render_skill_for_llm(manifest)


def list_card_index(*, base_dir: Path | None = None) -> list[tuple[str, str]]:
    """Return ``[(name, description), ...]`` for every skill, sorted by name."""
    found = skills.discover(base_dir=base_dir)
    return [(name, found[name].description) for name in sorted(found)]


def catalog() -> list[skills.SkillManifest]:
    """Skills the model may pick up on its own, sorted by name.

    A skill whose metadata switches implicit invocation off stays out of the
    model's list; the user can still invoke it by name.
    """
    found = skills.discover()
    return [found[n] for n in sorted(found) if found[n].allow_implicit_invocation]


#: Lines shipped cards use to mark a section that has nothing in it yet.
_EMPTY_SECTION_MARKERS = frozenset({
    "_无（待补充）_",
    "_无_",
    "_无（v1 未实证）_",
    "_无（与 TopFD 同语义 metric，解读规则同 TopFD 卡）_",
    "_无（与 TopFD 同语义 metric，跨工具诊断同 TopFD 卡）_",
    "_无（独立 pipeline，与 TopFD/TopPIC 不共享诊断剧本）_",
})


def _has_content(body: str) -> bool:
    """True when some section holds more than a heading or an empty-section placeholder."""
    return any(
        s and not s.startswith("#") and s not in _EMPTY_SECTION_MARKERS
        for s in (line.strip() for line in body.splitlines())
    )


def cards_for_tool(tool: str, *, limit: int = 3) -> list[dict[str, str]]:
    """Pointers to the non-empty cards that belong to ``tool``, by name.

    A card belongs to a tool when its name or its ``metadata.tool`` equals the
    tool name exactly (``visualization`` declares ``tool: visualize``). Cards
    whose sections are all placeholders are left out. No bodies — only where to
    load them.
    """
    found = skills.discover()
    out: list[dict[str, str]] = []
    for name in sorted(found):
        m = found[name]
        if tool in (m.name, m.tool) and _has_content(m.body):
            out.append({"skill": name, "summary": m.description,
                        "load_with": f"load_skill('{name}')"})
    return out[:limit]


def reset_cache_for_tests() -> None:
    skills.reset_cache_for_tests()


__all__ = ["cards_for_tool", "catalog", "list_card_index", "load_card", "reset_cache_for_tests"]
