"""Safe whitelist-only message template validation and rendering without ``str.format``.

Stdlib-only so both ``service/graph_rules.py`` and ``service/packs/param_rules.py``
can import it during pack loading without circular imports.
"""
from __future__ import annotations

import re
from collections.abc import Collection, Mapping
from typing import Any

# Linear single-pass tokenizer: escaped braces, single-level {token}, or stray/nested braces.
_BRACE_TOKEN_RE = re.compile(r"\{\{|\}\}|\{([^{}]*)\}|([{}])")


def validate_template(
    template: str,
    allowed: Collection[str],
    *,
    field_path: str = "message",
) -> list[str]:
    """Validate that ``template`` only uses whitelisted ``{name}`` placeholders and escaped braces.

    Rejects format specifiers (``:``), conversion flags (``!``), nested or unmatched braces,
    and any placeholder name not present in ``allowed``. Never invokes ``str.format``.
    """
    allowed_set = frozenset(allowed)
    errors: list[str] = []
    for match in _BRACE_TOKEN_RE.finditer(template):
        if match.group(2) is not None:
            errors.append(f"{field_path}: unescaped or nested brace {match.group(2)!r} is not permitted")
            continue
        token = match.group(1)
        if token is None:
            continue
        if ":" in token:
            errors.append(f"{field_path}: format specifier in '{{{token}}}' is not permitted")
        elif "!" in token:
            errors.append(f"{field_path}: conversion flag in '{{{token}}}' is not permitted")
        elif token not in allowed_set:
            errors.append(f"{field_path}: unknown placeholder '{{{token}}}' (allowed: {sorted(allowed_set)})")
    return errors


def render_template(
    template: str,
    values: Mapping[str, Any],
    *,
    allowed: Collection[str] | None = None,
) -> str:
    """Safely substitute whitelisted ``{name}`` placeholders in a single regex pass."""
    allowed_set = frozenset(values) if allowed is None else frozenset(allowed)
    if problems := validate_template(template, allowed_set):
        raise ValueError("; ".join(problems))

    def _replace(match: re.Match[str]) -> str:
        raw = match.group(0)
        if raw == "{{":
            return "{"
        if raw == "}}":
            return "}"
        val = values.get(match.group(1))
        return "" if val is None else str(val)

    return _BRACE_TOKEN_RE.sub(_replace, template)
