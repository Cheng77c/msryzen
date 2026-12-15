"""Splitting a command or path text into the words a credential rule compares."""
from __future__ import annotations

import re

_WORD_SPLIT = re.compile(r"[\s;|&<>()`]+")
_BRACE = re.compile(r"\{([^{}]*,[^{}]*)\}")


def braces(word: str) -> list[str]:
    """Brace expansion as bash does it (`.{ssh,aws}` -> `.ssh` `.aws`), at most 64 words."""
    out, todo = [], [word]
    while todo and len(out) + len(todo) <= 64:
        w = todo.pop()
        m = _BRACE.search(w)
        if not m:
            out.append(w)
            continue
        todo.extend(w[:m.start()] + alt + w[m.end():] for alt in m.group(1).split(","))
    return out + todo


def words(reading: str) -> list[str]:
    out: list[str] = []
    for w in _WORD_SPLIT.split(reading):
        for e in braces(w):
            out.extend(x for x in re.split(r"[=:,]", e) if x)
    return out
