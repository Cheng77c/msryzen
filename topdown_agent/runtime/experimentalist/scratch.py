"""ScratchPad — per-run knowledge file, no HITL.

See design §8 + requirements Q5.

File: outputs/<run-id>/scratch.md (markdown, with HTML comment entry markers)
Audit: outputs/<run-id>/scratch_audit.jsonl

Lookup priority: scratch > formal cards (per-run merge handled by caller).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from topdown_agent.runtime import run_io
from topdown_agent.service import beneath_io

Section = Literal["high_leverage", "pitfalls", "not_a_lever"]
_SECTIONS: tuple[Section, ...] = ("high_leverage", "pitfalls", "not_a_lever")


@dataclass(frozen=True, slots=True)
class ScratchEntry:
    entry_id: str
    run_id: str
    cycle_id: int
    tool: str
    section: Section
    content: str
    evidence: str
    promotable: bool = True


_ENTRY_RE = re.compile(
    r"<!--\s*entry:\s*(?P<id>[\w\-]+)\s+run:(?P<run>[\w\-]+)\s+cycle:(?P<cycle>\d+)\s+"
    r"tool:(?P<tool>\w+)\s+section:(?P<section>\w+)\s+promotable:(?P<prom>true|false)\s*-->\s*\n"
    r"(?P<content>.*?)(?=\n<!--\s*entry:|\Z)",
    re.DOTALL,
)

_EVIDENCE_RE = re.compile(r"\n+_evidence:\s*(.+?)_\s*$", re.DOTALL)


def split_evidence(content: str) -> tuple[str, str]:
    """ScratchPad stores the evidence as a trailing ``_evidence: …_`` line."""
    m = _EVIDENCE_RE.search(content)
    if not m:
        return content.strip(), ""
    return content[: m.start()].rstrip(), m.group(1).strip()


class ScratchPad:
    """File-backed per-run scratch knowledge."""

    def __init__(self, output_dir: Path, run_id: str) -> None:
        self._dir = Path(output_dir)
        self._run_id = run_id

    def append(
        self,
        cycle_id: int,
        tool: str,
        section: Section,
        content: str,
        evidence: str,
        promotable: bool = True,
    ) -> ScratchEntry:
        if section not in _SECTIONS:
            raise ValueError(f"section must be one of {_SECTIONS}, got {section!r}")
        entry_id = _gen_entry_id(self._run_id, tool, content)
        entry = ScratchEntry(
            entry_id=entry_id, run_id=self._run_id, cycle_id=cycle_id,
            tool=tool, section=section, content=content, evidence=evidence,
            promotable=promotable,
        )
        beneath_io.ensure_root_dir(self._dir)
        # Append to markdown
        marker = (
            f"<!-- entry:{entry.entry_id} run:{entry.run_id} cycle:{entry.cycle_id} "
            f"tool:{entry.tool} section:{entry.section} promotable:{str(promotable).lower()} -->\n"
        )
        body = f"{content}\n\n_evidence: {evidence}_\n\n"
        fd = run_io.open_append(self._dir, "scratch.md")
        with os.fdopen(fd, "a", encoding="utf-8") as f:
            if os.fstat(f.fileno()).st_size == 0:
                f.write(f"# Scratch — run {self._run_id}\n\n")
            f.write(marker)
            f.write(body)
        # Audit
        line = json.dumps({"ts": _utcnow(), "op": "append", **asdict(entry)})
        run_io.append_text(self._dir, "scratch_audit.jsonl", line + "\n")
        return entry

    def list(
        self, tool: str | None = None, section: Section | None = None,
    ) -> list[ScratchEntry]:
        try:
            text = run_io.read_text_beneath(self._dir, "scratch.md")
        except FileNotFoundError:
            return []
        out: list[ScratchEntry] = []
        for m in _ENTRY_RE.finditer(text):
            entry = ScratchEntry(
                entry_id=m.group("id"),
                run_id=m.group("run"),
                cycle_id=int(m.group("cycle")),
                tool=m.group("tool"),
                section=m.group("section"),
                content=m.group("content").strip(),
                # evidence is buried in content (we wrote it as italic line); leave parse to caller
                evidence="",
                promotable=(m.group("prom") == "true"),
            )
            if tool is not None and entry.tool != tool:
                continue
            if section is not None and entry.section != section:
                continue
            out.append(entry)
        return out

    def get(self, entry_id: str) -> ScratchEntry | None:
        for e in self.list():
            if e.entry_id == entry_id:
                return e
        return None


def _gen_entry_id(run_id: str, tool: str, content: str) -> str:
    h = hashlib.sha256(
        f"{run_id}|{tool}|{content}|{_utcnow()}".encode()
    ).hexdigest()[:8]
    return f"k-scratch-{tool}-{h}"


def _utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
