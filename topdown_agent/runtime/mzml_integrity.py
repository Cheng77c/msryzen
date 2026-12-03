"""Find undecodable binary arrays in an mzML, so a failed step can name them.

Every tool reports a damaged array differently: OpenMS "zlib::inflate failed
with code -3", MaxQuant "archive entry was compressed using an unsupported
compression method", MSFragger a stack trace in MZMLPeaksDecoder, Sage "error
decoding base64". In the cai2019 reproduction the agent read those literally —
"the search engine does not support this compression", "the file is
truncated" — when one spectrum in a 2 GB export was damaged. Naming the file
and the spectrum turns that into a decision the agent can make.
"""
from __future__ import annotations

import base64
import re
import time
import zlib
from dataclasses import dataclass
from pathlib import Path

_INDEX = re.compile(rb'index="(\d+)"')
_BINARY = re.compile(rb"<binary>(.*?)</binary>")


@dataclass(frozen=True)
class IntegrityReport:
    path: str
    arrays: int
    bad: int
    first_bad_spectrum: int | None
    complete: bool          # False when the time budget ran out first

    def describe(self) -> str:
        name = Path(self.path).name
        where = (f", first at spectrum index {self.first_bad_spectrum}"
                 if self.first_bad_spectrum is not None else "")
        scope = "" if self.complete else " (scan stopped at its time limit)"
        return (f"{name}: {self.bad} of {self.arrays} binary arrays cannot be decoded"
                f"{where}{scope} — the file itself is damaged; other spectra are intact")


def scan(path: str | Path, *, max_seconds: float = 120.0) -> IntegrityReport:
    """Decode every <binary> array (base64, then zlib when declared)."""
    started = time.monotonic()
    arrays = bad = 0
    first_bad: int | None = None
    spectrum: int | None = None
    zlib_on = False
    complete = True
    with open(path, "rb") as fh:
        for line in fh:
            if b"<spectrum " in line:
                m = _INDEX.search(line)
                spectrum = int(m.group(1)) if m else spectrum
            if b"zlib compression" in line:
                zlib_on = True
            elif b"no compression" in line:
                zlib_on = False
            if b"<binary>" not in line:
                continue
            m = _BINARY.search(line)
            if not m:
                continue
            arrays += 1
            try:
                raw = base64.b64decode(m.group(1), validate=True)
                if zlib_on:
                    zlib.decompress(raw)
            except Exception:
                bad += 1
                if first_bad is None:
                    first_bad = spectrum
            if arrays % 256 == 0 and time.monotonic() - started > max_seconds:
                complete = False
                break
    return IntegrityReport(str(path), arrays, bad, first_bad, complete)


def damaged_inputs(paths: list[str], *, max_seconds: float = 120.0) -> list[IntegrityReport]:
    """Reports for the mzML inputs that contain undecodable arrays."""
    out: list[IntegrityReport] = []
    for p in paths:
        if not str(p).lower().endswith(".mzml") or not Path(p).is_file():
            continue
        report = scan(p, max_seconds=max_seconds)
        if report.bad:
            out.append(report)
    return out


def _scan_one(args: tuple[str, float]) -> IntegrityReport:
    """Scan until the batch's wall-clock deadline: a file still queued when it
    passes is reported unfinished instead of getting a time limit of its own."""
    path, deadline = args
    left = deadline - time.time()
    if left <= 0:
        return IntegrityReport(path, 0, 0, None, False)
    return scan(path, max_seconds=left)


def check_inputs(paths: list[str], *, max_seconds: float = 600.0,
                 workers: int | None = None) -> tuple[list[IntegrityReport], list[IntegrityReport]]:
    """``(damaged, unfinished)`` over the mzML files in ``paths``, scanned in
    separate processes.

    Threads were not enough: decoding base64 holds the GIL, so a step with 21
    inputs scanned them nearly one after another, each file's time limit ran out
    while it waited, and the damaged spectrum in the second half of a 2 GB export
    was never reached (cai2019 goal run: MaxQuant aborted on it twice, and the
    second time the agent got no hint at all). A fresh ``spawn`` pool keeps a
    threaded server process from being forked."""
    import multiprocessing
    import os
    from concurrent.futures import ProcessPoolExecutor

    mzmls = [str(p) for p in paths
             if str(p).lower().endswith(".mzml") and Path(p).is_file()]
    if not mzmls:
        return [], []
    n = workers or max(1, min(8, len(mzmls), (os.cpu_count() or 2) // 2))
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=n, mp_context=ctx) as pool:
        deadline = time.time() + max_seconds
        reports = list(pool.map(_scan_one, [(p, deadline) for p in mzmls]))
    damaged = [r for r in reports if r.bad]
    unfinished = [r for r in reports if not r.bad and not r.complete]
    return damaged, unfinished

