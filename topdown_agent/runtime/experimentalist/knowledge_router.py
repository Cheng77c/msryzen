"""Route knowledge-card content to the stage that needs it (FR-10 ②).

Not every stage gets every card. Different reasoning stages need different
slices:

- gap         : action / leverage guidance (which knobs are worth probing)
- hypothesize : metric-response mechanism (why a knob moves PFM)
- design      : PTM/var-mod knowledge + anti-patterns (bounds come from SearchSpace)
- reflect     : metric-interpretation rules + misjudgement guards

Sections are extracted by ``## `` or ``### `` headers from the verbatim cards
(search tool / deconvolution tool / ``ptm``). ``acquire`` / ``execute`` get nothing.
"""
from __future__ import annotations

import re
from pathlib import Path

from topdown_agent.runtime.knowledge_loader import load_card

from .tool_roles import DECONV_TOOL, SEARCH_TOOL

_SEARCH_CARD = f"tool:{SEARCH_TOOL}"
_DECONV_CARD = f"tool:{DECONV_TOOL}"

# stage -> [(tool, section_title | None), ...]; None = whole card (frontmatter stripped)
_ROUTES: dict[str, list[tuple[str, str | None]]] = {
    "gap": [(_SEARCH_CARD, "诊断与协议"), (_DECONV_CARD, "诊断与协议")],
    "hypothesize": [(_SEARCH_CARD, "指标"), (_DECONV_CARD, "指标")],
    "design": [("ptm", None), (_SEARCH_CARD, "诊断与协议")],
    "reflect": [(_SEARCH_CARD, "指标"), (_SEARCH_CARD, "诊断与协议"), (_DECONV_CARD, "指标")],
}

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")


def _strip_frontmatter(text: str) -> str:
    if text.startswith("---"):
        end = text.find("\n---", 3)
        if end != -1:
            nl = text.find("\n", end + 1)
            return text[nl + 1:] if nl != -1 else ""
    return text


def _parse_heading(line: str, fence: str) -> tuple[str, int, str]:
    """Return ``(next_fence, level, title)`` while skipping headings inside fences."""
    if fence:
        stripped = line.strip()
        closing = stripped.startswith(fence) and set(stripped) == {fence[0]}
        return ("" if closing else fence), 0, ""
    fence_match = _FENCE_RE.match(line)
    if fence_match:
        return fence_match.group(1), 0, ""
    heading = _HEADING_RE.match(line)
    if heading:
        return "", len(heading.group(1)), heading.group(2)
    return "", 0, ""


def _extract_section(card_text: str, title: str) -> str:
    """Return the ``##`` or ``###`` section body up to the next same- or higher-level heading."""
    out: list[str] = []
    target_level: int | None = None
    fence = ""
    for line in card_text.splitlines():
        fence, level, name = _parse_heading(line, fence)
        if target_level is not None and level and level <= target_level:
            break
        if target_level is None and level in (2, 3) and name == title:
            target_level = level
        if target_level is not None:
            out.append(line)
    return "\n".join(out).strip()


class KnowledgeRouter:
    def __init__(self, base_dir: Path | None = None) -> None:
        self._base_dir = base_dir

    def for_stage(self, stage: str) -> str:
        """Composed card content routed to ``stage`` (empty string if none)."""
        chunks: list[str] = []
        for tool, section in _ROUTES.get(stage, []):
            card = load_card(tool, base_dir=self._base_dir)
            if not card:
                continue
            if section is None:
                chunks.append(_strip_frontmatter(card).strip())
            else:
                body = _extract_section(card, section)
                if body:
                    chunks.append(f"[{tool}] {body}")
        return "\n\n".join(chunks)


__all__ = ["KnowledgeRouter"]
