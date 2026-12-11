"""Lint output tracking and command detection helpers for ``integrate_tool``."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

from topdown_agent.agent import bash_rules

if TYPE_CHECKING:
    from topdown_agent.agent.tools.task_integrate import IntegrationTracker

_MAX_LINT_CODES = 12
_LINT_CODE_RE = re.compile(r'"code"\s*:\s*"([A-Z0-9_]+)"')
_BASH_TRAILER_RE = re.compile(
    r"^\[(?:Command (?:succeeded|failed|terminated|ended)|Permission rules:|Network:|jq |tar ).*\]$"
)
_PYTHON_BIN_RE = re.compile(r"^python(?:\d+(?:\.\d+)*)?$")


def _parse_json_dict(raw: Any) -> dict[str, Any] | None:
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str):
        return None
    try:
        obj = json.loads(raw)
    except ValueError:
        return None
    return obj if isinstance(obj, dict) else None


def bash_commands(args: Any) -> str:
    """Return the command string from ``bash`` tool arguments, or empty string."""
    if not isinstance(args, dict):
        return ""
    raw = args.get("commands")
    if raw is None:
        raw = args.get("command")
    return raw if isinstance(raw, str) else ""


def _argv_runs_lint_pack(argv: tuple[str, ...]) -> bool:
    idx = 1 if argv and Path(argv[0]).name == "env" else 0
    while idx > 0 and idx < len(argv) and (argv[idx].startswith("-") or "=" in argv[idx]):
        idx += 2 if argv[idx] in {"-u", "--unset", "-C", "--chdir", "-S", "--split-string"} else 1
    if idx >= len(argv):
        return False
    head = Path(argv[idx]).name
    if head == "lint_pack.py":
        return True
    if not _PYTHON_BIN_RE.match(head):
        return False
    it = iter(argv[idx + 1 :])
    for tok in it:
        if tok in {"-c", "-m", "-"} or tok.startswith(("-c", "-m")):
            return False
        if tok in {"-W", "-X", "--check-hash-based-pycs"}:
            next(it, None)
        elif tok == "--" or not tok.startswith("-"):
            return Path(next(it, "") if tok == "--" else tok).name == "lint_pack.py"
    return False


def _is_lint_pack_command(commands: str) -> bool:
    if not isinstance(commands, str) or "lint_pack.py" not in commands:
        return False
    return any(_argv_runs_lint_pack(cmd.argv) for cmd in bash_rules.classify(commands))


def _strip_bash_trailers(text: str) -> str:
    lines = text.splitlines()
    while lines and (not lines[-1].strip() or _BASH_TRAILER_RE.match(lines[-1].strip())):
        lines.pop()
    return "\n".join(lines).strip()


def _is_lint_dict(obj: dict[str, Any]) -> bool:
    if any(k in obj for k in ("ok", "error_code", "errors", "warnings")):
        return True
    data = obj.get("data")
    return isinstance(data, dict) and any(k in data for k in ("errors", "warnings"))


def _extract_lint_envelope(text: str) -> tuple[dict[str, Any] | None, str]:
    cleaned = _strip_bash_trailers(text)
    if not cleaned:
        return None, ""
    if (direct := _parse_json_dict(cleaned)) is not None:
        return direct, cleaned
    decoder, found, pos = json.JSONDecoder(), None, 0
    while (start := cleaned.find("{", pos)) != -1:
        try:
            obj, end_rel = decoder.raw_decode(cleaned[start:])
        except ValueError:
            pos = start + 1
            continue
        pos = start + end_rel
        if isinstance(obj, dict) and _is_lint_dict(obj):
            found = obj
    return found, cleaned


def extract_check_lint_codes(payload: dict[str, Any] | None) -> list[str]:
    """Return deduplicated lint error/warning codes from a platform check/verify envelope."""
    if not isinstance(payload, dict):
        return []
    inner = payload.get("data")
    body = inner if isinstance(inner, dict) else payload
    static = body.get("static")
    groups = (
        body.get("errors"),
        body.get("warnings"),
        static.get("warnings") if isinstance(static, dict) else None,
    )
    codes = [
        item["code"]
        for grp in groups if isinstance(grp, list)
        for item in grp if isinstance(item, dict) and isinstance(item.get("code"), str)
    ]
    return list(dict.fromkeys(codes))[:_MAX_LINT_CODES]


def collect_lint_warnings(
    result_str: str,
    tracker: IntegrationTracker,
    *,
    commands: str | None = None,
) -> None:
    """Update ``tracker.lint_warnings`` from the latest ``lint_pack.py`` bash output.

    When ``commands`` is provided and does not execute ``lint_pack.py``,
    ``tracker.lint_warnings`` is left unchanged.
    """
    if commands is not None and not _is_lint_pack_command(commands):
        return
    outer = _parse_json_dict(result_str)
    stdout = str(outer.get("stdout") or "") if outer and "stdout" in outer else result_str
    inner, cleaned = (outer, stdout) if outer and "stdout" not in outer else _extract_lint_envelope(stdout)
    if inner is None:
        if codes := _LINT_CODE_RE.findall(cleaned):
            tracker.lint_warnings = list(dict.fromkeys(codes))[:_MAX_LINT_CODES]
        return
    body = inner["data"] if isinstance(inner.get("data"), dict) else inner
    groups = [g for g in (body.get("errors"), body.get("warnings")) if isinstance(g, list)]
    err_code = inner.get("error_code")
    has_err_code = isinstance(err_code, str) and bool(err_code.strip())
    if groups:
        codes = [x["code"] for g in groups for x in g if isinstance(x, dict) and isinstance(x.get("code"), str)]
        if codes or inner.get("ok") is not False or not has_err_code:
            tracker.lint_warnings = list(dict.fromkeys(codes))[:_MAX_LINT_CODES]
            return
    if has_err_code:
        tracker.lint_warnings = [err_code.strip()]
