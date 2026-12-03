"""Shared secret and credential pattern detection for diagnostics and memory."""
from __future__ import annotations

import re

SECRET_KEY = re.compile(
    r"key|token|secret|password|passwd|credential|license|authorization",
    re.I,
)

_SECRET_WORDS = r"(?:key|token|secret|password|passwd|credential|license)"
_COMPOUND_PREFIX = (
    r"(?:api|auth|access|secret|private|client|bearer|db|oauth|jwt|session|signing|encrypt|master|admin|refresh)_?"
)
_BOUNDED_SECRET_NAME = (
    rf"(?:[\w.-]+[_.-])?(?:{_COMPOUND_PREFIX})?{_SECRET_WORDS}(?:[_.-][\w.-]+)*(?![A-Za-z])"
)
_FLAG_SECRET_NAME = (
    rf"(?:[\w-]+[-_])?(?:{_COMPOUND_PREFIX})?{_SECRET_WORDS}(?:[-_][\w-]+)*(?![A-Za-z])"
)
_VALUE_EXPR = r"(?:\"[^\r\n\"]*\"|\'[^\r\n\']*\'|[^\s,;]+)"
_KNOWN_PREFIXES = (
    r"\b(?:sk-|ghp_|gho_|ghu_|ghs_|ghr_|github_pat_|glpat-|xox[baprs]-)[A-Za-z0-9_-]+"
    r"|\b(?-i:AKIA|ASIA)[A-Z0-9]{12,}"
    r"|\b(?-i:AIza)[0-9A-Za-z_-]{16,}"
    r"|\b(?-i:hf_)[A-Za-z0-9]{16,}"
    r"|(?<![\w-])(?:Proxy-)?Authorization[\"\']?\s*[:=]\s*(?:\"[^\"\r\n]*\"|\'[^\'\r\n]*\'|[^\r\n]*)"
    r"|(?<![\w-])(?:Set-)?Cookie\s*:[^\r\n]*"
    r"|\bBearer\s+[^\s\"\',;]+"
)

# Log/binary redaction pattern shared with api/diagnostics.py.
SECRET_TEXT = re.compile(
    rf"(?:{_KNOWN_PREFIXES}"
    r"|(?<![\w.-])[\w.-]{1,64}_pass(?![\w])\s*[=:]\s*(?:\"[^\"]*\"|\'[^\']*\'|[^\s,;]+)"
    r"|(?<![\w.-])(?:--)?[\w.-]{0,64}(?:key|token|secret|password|passwd|credential|license)[\w.-]{0,64}"
    r"[\"\']?(?:\s*(?:=|:)\s*|\s+)(?:\"[^\"]*\"|\'[^\']*\'|[^\s,;]+))",
    re.I,
)

# Word-bounded credential pattern for memory content validation (assignments, --flag value, and prefixes only).
_MEMORY_SECRET_TEXT = re.compile(
    rf"(?:{_KNOWN_PREFIXES}"
    rf"|(?<![\w.-])[\w.-]{{1,64}}_pass(?![\w])\s*[=:]\s*{_VALUE_EXPR}"
    rf"|(?<![\w.-]){_BOUNDED_SECRET_NAME}[\"\']?\s*(?:=|:)\s*{_VALUE_EXPR}"
    rf"|(?<![\w-])--{_FLAG_SECRET_NAME}(?:\s*=\s*|\s+){_VALUE_EXPR})",
    re.I,
)

MASKED_SECRET = re.compile(r"[^\s=:]+[\"\']?\s*(?:[=:]\s*|\s+)[\"\']?\*\*\*[\"\']?\Z")
PEM_PRIVATE_KEY = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?(?:-----END [A-Z0-9 ]*PRIVATE KEY-----|\Z)",
    re.S,
)


def contains_secret(text: str) -> str | None:
    """Return a short reason label if text appears to contain a secret, else None."""
    if not text:
        return None
    if PEM_PRIVATE_KEY.search(text):
        return "private key block"
    if _MEMORY_SECRET_TEXT.search(text):
        return "credential or token pattern"
    return None


def redact_secrets(text: str) -> tuple[str, int]:
    """Replace detected PEM blocks and secret strings with '***' and return (text, count)."""
    masked, count = PEM_PRIVATE_KEY.subn("***", text)
    masked, more = SECRET_TEXT.subn("***", masked)
    return masked, count + more


def has_unmasked_secret(text: str) -> bool:
    """Return True if text still contains an unmasked private key or credential."""
    if PEM_PRIVATE_KEY.search(text):
        return True
    return any(not MASKED_SECRET.match(m.group()) for m in SECRET_TEXT.finditer(text))


__all__ = [
    "MASKED_SECRET",
    "PEM_PRIVATE_KEY",
    "SECRET_KEY",
    "SECRET_TEXT",
    "contains_secret",
    "has_unmasked_secret",
    "redact_secrets",
]
