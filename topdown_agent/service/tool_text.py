"""Decoding of a tool's console bytes.

Most tools print UTF-8. .NET tools on a Chinese Windows (MSPathFinderT, PBFGen,
ProMex ...) print their own messages in the console code page (OEM 936 = GBK), so
decoding every line as UTF-8 turns the exception text into U+FFFD.
"""
from __future__ import annotations

import codecs
import functools
import sys


@functools.lru_cache(maxsize=1)
def windows_codepages() -> tuple[str, ...]:
    """Console (OEM) then ANSI code page of this Windows machine, deduplicated, e.g. ('cp936',); read once."""
    if sys.platform != "win32":
        return ()
    try:
        import ctypes
        k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        return tuple(dict.fromkeys((f"cp{k32.GetOEMCP()}", f"cp{k32.GetACP()}")))
    except Exception:
        return ()


def decode_line(raw: bytes, encoding: str, errors: str, truncated: bool = False) -> str:
    """The configured encoding when the bytes are valid in it; otherwise the first
    Windows code page that reads them cleanly; otherwise the configured fallback.
    ``truncated``: ``raw`` was cut at an arbitrary byte, so an incomplete character at
    the very end is dropped rather than taken as proof the text is not in ``encoding``."""
    try:
        if truncated:
            return codecs.getincrementaldecoder(encoding)().decode(raw, final=False)
        return raw.decode(encoding)
    except UnicodeDecodeError:
        for page in windows_codepages():
            try:
                return raw.decode(page)
            except (UnicodeDecodeError, LookupError):
                continue
    return raw.decode(encoding, errors=errors)
