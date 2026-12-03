"""/api/skills — the skills a user can invoke by name in the chat box.

The chat input offers a picker when the user types ``/``; the agent receives
the named skill's body when the segment opens (see ``prompts.explicit_skill_messages``).

The settings page reads the same two routes to *show* skills: the list (plus
the cards that failed to load, which discovery drops on the floor) and one
card's body. Both are read-only, like skills everywhere at runtime: shipped
skills change by a reviewed change to the package.
"""
from __future__ import annotations

import asyncio

import yaml
from fastapi import APIRouter, HTTPException

from topdown_agent.runtime import skills

router = APIRouter(prefix="/api/skills", tags=["skills"])


def _invalid_skills(loaded: dict[str, skills.SkillManifest]) -> list[dict]:
    """Skill directories that exist but did not load, with the reason.

    ``discover`` logs and skips them, which makes a badly written card
    simply vanish from the interface. A management page must not hide them
    (design §3.3), so they are listed separately — they have no description or
    body, only a name and what is wrong with them. The seed constant is read at
    call time — the api tests monkeypatch it.
    """
    out: list[dict] = []
    base = skills._DEFAULT_DIR
    if not base.is_dir():
        return out
    for d in sorted(base.iterdir()):
        if not (d / "SKILL.md").is_file():
            continue
        already = loaded.get(d.name)
        if already is not None and already.dir == d:
            continue
        try:
            skills.parse_manifest(d)
        except (skills.SkillManifestError, OSError, yaml.YAMLError) as exc:
            out.append({"name": d.name, "scope": "seed", "reason": str(exc)})
    return out


@router.get("")
async def list_skills() -> dict:
    """Every skill in scope, sorted by name, plus the ones that failed to load.

    ``implicit`` is False for skills the model never picks up on its own; the
    user can still invoke those by name.
    """
    found = await asyncio.to_thread(skills.discover)
    invalid = await asyncio.to_thread(_invalid_skills, found)
    return {
        "skills": [
            {
                "name": m.name,
                "description": m.description,
                "scope": m.scope,
                "implicit": m.allow_implicit_invocation,
            }
            for m in sorted(found.values(), key=lambda m: m.name)
        ],
        "invalid": invalid,
    }


@router.get("/{name}")
async def get_skill(name: str) -> dict:
    """One skill card: its body verbatim, and its declared ``last_updated``.

    ``problems`` is what the Agent Skills spec does not allow in this card.
    The loader is lenient, so a card can be in use and non-conforming at the
    same time; the page says so rather than silently rating it fine.
    """
    found = await asyncio.to_thread(skills.discover)
    m = found.get(name)
    if m is None:
        raise HTTPException(status_code=404, detail=f"no skill named {name!r}")
    problems = await asyncio.to_thread(skills.spec_problems, m.dir)
    return {
        "name": m.name,
        "description": m.description,
        "scope": m.scope,
        "implicit": m.allow_implicit_invocation,
        "body": m.body,
        "compatibility": m.compatibility,
        "last_updated": m.last_updated,
        "sources": m.sources,
        "problems": problems,
    }
