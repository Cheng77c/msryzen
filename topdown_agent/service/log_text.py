"""Bounded text decoding shared by log and output previews."""
from __future__ import annotations

import codecs
from functools import lru_cache

from topdown_agent.service.tool_text import windows_codepages


@lru_cache(maxsize=128)
def detect_encoding(head: bytes, identity: tuple = ()) -> str:
    """Cache by file identity + sampled bytes (rewrites invalidate the sample)."""
    if head.startswith(codecs.BOM_UTF16_LE):
        return "utf-16-le"
    if head.startswith(codecs.BOM_UTF16_BE):
        return "utf-16-be"
    if head.startswith(codecs.BOM_UTF8):
        return "utf-8-sig"
    sample = head[:200]
    if b"\0" in sample:
        return "utf-16-be" if sample[::2].count(0) > sample[1::2].count(0) else "utf-16-le"
    return "utf-8"


def decode_text(raw: bytes, encoding: str = "utf-8", *, truncated: bool = False,
                fallback: bool = True) -> str:
    """UTF-16 is decoded as a block; byte encodings fall back per physical line.

    A clipped final code point is retained by the incremental decoder, not
    displayed as replacement text or mistaken for evidence of another encoding.
    """
    def decode(part, codec, errors="strict"):
        return codecs.getincrementaldecoder(codec)(errors=errors).decode(part, final=not truncated)

    if encoding.startswith("utf-16"):
        return decode(raw, encoding, "replace").removeprefix("\ufeff")
    codecs_to_try = tuple(dict.fromkeys((encoding, "gbk", *windows_codepages()))) if fallback else (encoding,)
    result = []
    for part in raw.splitlines(keepends=True):
        for codec in codecs_to_try:
            try:
                result.append(decode(part, codec))
                break
            except (UnicodeDecodeError, LookupError):
                continue
        else:
            result.append(decode(part, encoding, "replace"))
    return "".join(result)


def line_ending(raw: bytes, encoding: str) -> bool:
    unit = 2 if encoding.startswith("utf-16") else 1
    codec = encoding if unit == 2 else "ascii"
    return raw.endswith(("\n".encode(codec), "\r".encode(codec)))


def read_line(fh, limit: int, encoding: str) -> bytes:
    """Read a bounded physical line, preserving byte budgets and UTF-16 alignment.

    CR, LF and CRLF count as one terminator. The file's buffered peek keeps this
    streaming even when a line is much larger than the preview limit.
    """
    unit = 2 if encoding.startswith("utf-16") else 1
    codec = encoding if unit == 2 else "ascii"
    cr, lf = "\r".encode(codec), "\n".encode(codec)
    # An odd budget must not move the next read to an odd UTF-16 offset.
    limit = max(unit, limit - limit % unit)
    parts = []
    used = 0
    while used < limit:
        data = fh.peek(min(8192, limit - used))[:min(8192, limit - used)]
        if not data:
            break
        n = len(data) - len(data) % unit
        if not n:  # malformed final odd byte: returned for replacement decoding
            parts.append(fh.read(1))
            break
        boundary = next((i for i in range(0, n, unit) if data[i:i + unit] in (cr, lf)), None)
        take = n if boundary is None else boundary + unit
        parts.append(fh.read(take))
        used += take
        if boundary is not None:
            if data[boundary:boundary + unit] == cr and fh.peek(unit)[:unit] == lf:
                parts.append(fh.read(unit))
            break
    return b"".join(parts)
