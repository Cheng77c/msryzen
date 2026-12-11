"""Advisory L4 check script reporting MaxQuant mzML staging notes as receipt facts."""
from __future__ import annotations

import argparse
import json
import os
import stat
import sys
from pathlib import Path
from typing import Any

_NOTES_FILENAME = "maxquant_staging_notes.json"
_MAX_NOTES_BYTES = 65536
_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)
_O_BINARY = getattr(os, "O_BINARY", 0)


def _read_context(path: str | None) -> dict[str, Any]:
    raw = Path(path).read_text(encoding="utf-8") if path else sys.stdin.read()
    data = json.loads(raw)
    return data if isinstance(data, dict) else {}


def _read_notes(out_root: Path) -> dict[str, int]:
    flags = os.O_RDONLY | _NOFOLLOW | _O_NONBLOCK | _O_BINARY
    try:
        fd = os.open(out_root / _NOTES_FILENAME, flags)
    except OSError:
        return {}
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return {}
        with os.fdopen(fd, "rb") as fh:
            raw = fh.read(_MAX_NOTES_BYTES + 1)
            fd = -1
    finally:
        if fd >= 0:
            os.close(fd)
    if len(raw) > _MAX_NOTES_BYTES:
        return {}
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return {}
    if not isinstance(parsed, dict) or not parsed:
        return {}
    cleaned: dict[str, int] = {}
    for name, count in parsed.items():
        if isinstance(name, str) and isinstance(count, int) and not isinstance(count, bool) and count > 0:
            cleaned[name] = count
    return cleaned


def main(cli_args: list[str] | None = None) -> int:
    """Read ``maxquant_staging_notes.json`` and emit the ``maxquant_staging`` fact."""
    parser = argparse.ArgumentParser(description="MaxQuant staging-notes advisory L4 check")
    parser.add_argument("--context", default=None)
    ns = parser.parse_args(cli_args)

    ctx = _read_context(ns.context)
    out_raw = ctx.get("output_root")
    if not out_raw and ctx.get("log_file"):
        out_raw = str(Path(str(ctx["log_file"])).parent)
    if not out_raw:
        print(json.dumps({"status": "passed", "reason": "no output root", "facts": {}}))
        return 0

    notes = _read_notes(Path(str(out_raw)))
    if not notes:
        print(json.dumps({"status": "passed", "reason": "no staging notes", "facts": {}}))
        return 0

    message = (
        "Dropped "
        + "; ".join(f"{n} MS2 spectra located before the first MS1 in {f}" for f, n in notes.items())
        + " from the copy given to MaxQuant (MaxQuant fails on them); the original files "
          "are unchanged. In MaxQuant's output the scan number of a later spectrum is "
          "the original spectrum index minus the dropped count (native ids are unchanged)."
    )
    payload = {
        "status": "passed",
        "reason": "recorded maxquant staging notes",
        "facts": {"maxquant_staging": {"dropped_leading_ms2": notes, "message": message}},
    }
    print(json.dumps(payload, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
