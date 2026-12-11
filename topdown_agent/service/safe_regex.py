"""Bounded, ReDoS-safe regex helpers shared across L4 checks and declarative executors."""
from __future__ import annotations

import regex

MAX_REGEX_LENGTH = 1024
DEFAULT_REGEX_TIMEOUT_SECONDS = 0.25
_BACKREF_RE = regex.compile(r"(?<!\\)(?:\\\\)*(\\[1-9]|\(\?P=|\\g<)")


class RegexTimeoutError(RuntimeError):
    """Regex evaluation exceeded its per-call or cumulative time budget."""


class UnsafePatternError(ValueError):
    """Declared regex violated length, safety, or syntax bounds."""


def compile_safe_regex(
    pattern: str, *, ignore_case: bool = False, multiline: bool = False,
) -> regex.Pattern[str]:
    """Compile a declared regex after enforcing length, backreference, and syntax checks."""
    if not isinstance(pattern, str) or not pattern or len(pattern) > MAX_REGEX_LENGTH:
        raise UnsafePatternError(f"regex pattern must be 1..{MAX_REGEX_LENGTH} characters")
    if _BACKREF_RE.search(pattern):
        raise UnsafePatternError("backreferences are not permitted in declared regexes")
    flags = (regex.IGNORECASE if ignore_case else 0) | (regex.MULTILINE if multiline else 0)
    try:
        return regex.compile(pattern, flags)
    except regex.error as exc:
        raise UnsafePatternError(f"invalid regex pattern: {exc}") from exc


def compile_safe_suffix_regex(pattern: str) -> regex.Pattern[str]:
    """Compile a safe regex anchored to match only a trailing suffix at end-of-string."""
    # Validate the raw pattern first so unbalanced parentheses cannot hide inside our wrapper.
    compile_safe_regex(pattern)
    try:
        return regex.compile(f"(?:{pattern})\\Z")
    except regex.error as exc:
        raise UnsafePatternError(f"invalid suffix regex pattern: {exc}") from exc


def sub_bounded(
    compiled: regex.Pattern[str],
    repl: str,
    text: str,
    *,
    timeout_s: float | None = None,
    count: int = 0,
) -> str:
    """Run ``compiled.sub`` under a strict timeout, raising ``RegexTimeoutError`` on expiry."""
    limit = DEFAULT_REGEX_TIMEOUT_SECONDS if timeout_s is None else timeout_s
    try:
        return compiled.sub(repl, text, count=count, timeout=limit)
    except TimeoutError as exc:
        raise RegexTimeoutError("regex evaluation timed out (possible catastrophic backtracking)") from exc
