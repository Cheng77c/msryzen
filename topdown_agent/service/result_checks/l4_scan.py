"""Bounded log and artifact scanners split out of ``result_checks.l4`` (Q1)."""
from __future__ import annotations

import os
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, BinaryIO

import regex

from ..safe_regex import RegexTimeoutError
from .models import CheckStatus, L4CheckResult, L4Input, L4Limits, l4_res

_CASTERS = {
    "int": int,
    "float": float,
    "bool": lambda s: s.strip().lower() in ("1", "true", "yes", "on"),
    "str": str,
}
_FORBID_CHUNK_BYTES = 64 << 10


@dataclass(frozen=True, slots=True)
class ArtifactRules:
    """Compiled artifact check rules."""

    require_contains: str | None
    forbid_contains: str | None
    require_re: regex.Pattern[str] | None
    forbid_re: regex.Pattern[str] | None
    extractors: tuple[tuple[regex.Pattern[str], Mapping[str, str]], ...]
    non_empty: bool
    max_bytes: int
    tail_bytes: int | None = None
    match_mode: str = "lines"


def search_bounded(
    compiled: regex.Pattern[str], text: str, *, timeout_s: float, deadline: float,
) -> regex.Match[str] | None:
    """Run ``compiled.search`` within per-call and cumulative time budgets."""
    if (remaining := deadline - time.monotonic()) <= 0:
        raise RegexTimeoutError("regex evaluation timed out (cumulative budget exceeded)")
    try:
        return compiled.search(text, timeout=min(timeout_s, remaining))
    except TimeoutError as exc:
        raise RegexTimeoutError("regex evaluation timed out (possible catastrophic backtracking)") from exc


def apply_extractors(
    text: str,
    extractors: Sequence[tuple[regex.Pattern[str], Mapping[str, str]]],
    extracted: dict[str, Any],
    *,
    timeout_s: float,
    deadline: float,
) -> None:
    """Extract named regex groups into ``extracted`` without overwriting earlier captures."""
    for pat, types_map in extractors:
        if (match := search_bounded(pat, text, timeout_s=timeout_s, deadline=deadline)) is None:
            continue
        for key, raw_val in match.groupdict().items():
            if raw_val is not None and key not in extracted:
                extracted[key] = _CASTERS.get(types_map.get(key, "str"), str)(raw_val)


def stream_lines(fh: BinaryIO, *, max_bytes: int, max_line_bytes: int) -> Iterator[tuple[str, bool]]:
    """Yield ``(decoded_line, truncated_flag)`` strictly within ``max_bytes``."""
    read_total = 0
    while read_total < max_bytes and (chunk := fh.readline(min(max_line_bytes, max_bytes - read_total))):
        read_total += len(chunk)
        # Drain overlong line tail without retaining it in memory.
        while not chunk.endswith(b"\n") and len(chunk) == max_line_bytes and read_total < max_bytes:
            piece = fh.readline(min(4096, max_bytes - read_total))
            read_total += len(piece)
            if not piece or piece.endswith(b"\n"):
                break
        yield chunk.decode("utf-8", errors="replace").rstrip("\r\n"), False
    if read_total >= max_bytes and fh.read(1):
        yield "", True


def iter_forbid_blocks(
    fh: BinaryIO, *, max_line_bytes: int, chunk_bytes: int = _FORBID_CHUNK_BYTES,
) -> Iterator[str]:
    """Stream newline-normalized blocks in bounded memory, keeping lines intact across chunks."""
    carry = b""
    discard_to_eol = False
    while chunk := fh.read(chunk_bytes):
        data = (carry + chunk).replace(b"\r\n", b"\n").replace(b"\r", b"\n")
        if discard_to_eol:
            if (nl := data.find(b"\n")) < 0:
                carry = b""
                continue
            data, discard_to_eol = data[nl + 1:], False
        if (last_nl := data.rfind(b"\n")) >= 0:
            complete, carry = data[:last_nl], data[last_nl + 1:]
            if complete:
                yield complete.decode("utf-8", errors="replace")
        else:
            carry = data
        if len(carry) >= max_line_bytes:
            yield carry[:max_line_bytes].decode("utf-8", errors="replace")
            carry, discard_to_eol = b"", True
    if carry:
        yield carry.decode("utf-8", errors="replace")


def scan_forbid_log_stream(
    fh: BinaryIO, decl: Mapping[str, Any], main_re: regex.Pattern[str], inp: L4Input,
) -> L4CheckResult:
    """Stream an entire log in bounded memory for ``forbid_match`` without size-based skips."""
    cid, msg, target = str(decl["id"]), str(decl.get("message") or ""), str(inp.log_file)
    t_s = inp.limits.regex_timeout_seconds
    deadline = time.monotonic() + inp.limits.regex_total_budget_seconds
    try:
        for block in iter_forbid_blocks(fh, max_line_bytes=inp.limits.max_line_bytes):
            if search_bounded(main_re, block, timeout_s=t_s, deadline=deadline):
                return l4_res(cid, CheckStatus.FAILED, msg or "forbidden log pattern matched", target=target)
    except (RegexTimeoutError, ValueError) as exc:
        return l4_res(cid, CheckStatus.FAILED, str(exc), target=target)
    return l4_res(cid, CheckStatus.PASSED, "no forbidden log pattern matched", target=target)


def seek_artifact_tail(fh: BinaryIO, rules: ArtifactRules) -> tuple[int, bool]:
    """Seek to the start of the tail window when ``tail_bytes`` is set."""
    if rules.tail_bytes is None:
        return rules.max_bytes, False
    fh.seek(0, os.SEEK_END)
    size = fh.tell()
    scan_bytes = min(rules.tail_bytes, rules.max_bytes)
    fh.seek(max(0, size - scan_bytes))
    return scan_bytes, rules.tail_bytes > rules.max_bytes and size > rules.max_bytes


def _forbid_hit(text: str, rules: ArtifactRules, *, timeout_s: float, deadline: float) -> str | None:
    if rules.forbid_contains and rules.forbid_contains in text:
        return f"forbidden content {rules.forbid_contains!r} found"
    if rules.forbid_re and search_bounded(rules.forbid_re, text, timeout_s=timeout_s, deadline=deadline):
        return "forbidden content pattern matched"
    return None


def scan_artifact_tail_block(
    fh: BinaryIO, rules: ArtifactRules, limits: L4Limits,
) -> tuple[CheckStatus, str, dict[str, Any]]:
    """Evaluate artifact rules against the entire bounded tail block rather than per line."""
    scan_bytes, was_truncated = seek_artifact_tail(fh, rules)
    text = fh.read(scan_bytes).decode("utf-8", errors="replace")
    t_s, deadline = limits.regex_timeout_seconds, time.monotonic() + limits.regex_total_budget_seconds
    if (forb := _forbid_hit(text, rules, timeout_s=t_s, deadline=deadline)) is not None:
        return CheckStatus.FAILED, forb, {}
    if rules.require_contains and rules.require_contains not in text:
        return CheckStatus.FAILED, f"required content {rules.require_contains!r} not found", {}
    if rules.require_re and not search_bounded(rules.require_re, text, timeout_s=t_s, deadline=deadline):
        return CheckStatus.FAILED, "required content pattern not found", {}
    extracted: dict[str, Any] = {}
    if rules.extractors:
        apply_extractors(text, rules.extractors, extracted, timeout_s=t_s, deadline=deadline)
    if was_truncated and (rules.forbid_contains or rules.forbid_re):
        return CheckStatus.SKIPPED, "artifact truncated at read limit; cannot confirm absence of forbidden content", {}
    return CheckStatus.PASSED, "artifact check passed", extracted


def scan_artifact_stream(
    fh: BinaryIO, rules: ArtifactRules, limits: L4Limits,
) -> tuple[CheckStatus, str, dict[str, Any]]:
    """Evaluate artifact rules line-by-line (or on the whole tail block when ``match_mode='tail_block'``)."""
    if rules.match_mode == "tail_block":
        return scan_artifact_tail_block(fh, rules, limits)
    seen_req_c, seen_req_r = rules.require_contains is None, rules.require_re is None
    scan_bytes, was_truncated = seek_artifact_tail(fh, rules)
    extracted, t_s, deadline = {}, limits.regex_timeout_seconds, time.monotonic() + limits.regex_total_budget_seconds
    for line, truncated in stream_lines(fh, max_bytes=scan_bytes, max_line_bytes=limits.max_line_bytes):
        if truncated:
            was_truncated = True
            break
        if (forb := _forbid_hit(line, rules, timeout_s=t_s, deadline=deadline)) is not None:
            return CheckStatus.FAILED, forb, {}
        seen_req_c = seen_req_c or bool(rules.require_contains and rules.require_contains in line)
        if not seen_req_r and rules.require_re:
            seen_req_r = bool(search_bounded(rules.require_re, line, timeout_s=t_s, deadline=deadline))
        if rules.extractors:
            apply_extractors(line, rules.extractors, extracted, timeout_s=t_s, deadline=deadline)
    if not seen_req_c:
        return CheckStatus.FAILED, f"required content {rules.require_contains!r} not found", {}
    if not seen_req_r:
        return CheckStatus.FAILED, "required content pattern not found", {}
    if was_truncated and (rules.forbid_contains or rules.forbid_re):
        return CheckStatus.SKIPPED, "artifact truncated at read limit; cannot confirm absence of forbidden content", {}
    return CheckStatus.PASSED, "artifact check passed", extracted
