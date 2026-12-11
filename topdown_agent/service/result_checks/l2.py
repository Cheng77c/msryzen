"""L2 format-level check dispatch and symlink-safe bounded format checkers."""
from __future__ import annotations

import codecs
import logging
import os
import re
import stat
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO, Protocol

from .. import artifact_types, beneath_io, hookkit
from .models import (
    DEFAULT_LIMITS,
    CheckLayer,
    CheckLimits,
    CheckResult,
    CheckStatus,
    known_artifact_types,
    stat_regular_beneath,
)

logger = logging.getLogger(__name__)

class FormatChecker(Protocol):
    """Callable protocol for read-only L2 format checkers confined to ``root``."""

    def __call__(
        self,
        path: Path,
        limits: CheckLimits = ...,
        *,
        root: Path,
    ) -> CheckResult: ...

_BINARY_MAGICS: tuple[bytes, ...] = (
    b"\x1f\x8b",
    b"\xff\xfe",
    b"\xfe\xff",
    b"PK\x03\x04",
    b"\x28\xb5\x2f\xfd",
    b"\x04\x22\x4d\x18",
    b"7z\xbc\xaf\x27\x1c",
)
_XML_PROLOG_RE = re.compile(r"^(?:\s|<\?xml\b.*?\?>|<!--.*?-->)+", re.DOTALL)
# Reuse the closing-tag tuple owned by hookkit.mz_file_closed, scoped to mzML roots.
_MZML_CLOSERS: dict[str, bytes] = {
    tag[2:-1].decode("ascii"): tag
    for tag in hookkit.MZ_CLOSERS
    if tag.lower().endswith(b"mzml>")
}
_MZML_ROOT_RE = re.compile(
    r"^<(" + "|".join(re.escape(root) for root in sorted(_MZML_CLOSERS, key=len, reverse=True)) + r")(?=[\s>])"
)


def _result(name: str, status: CheckStatus, reason: str, path: Path) -> CheckResult:
    return CheckResult(
        layer=CheckLayer.L2,
        name=name,
        status=status,
        reason=reason,
        target=str(path),
    )


@contextmanager
def _open_confined_file(
    name: str, path: Path, root: Path
) -> Iterator[tuple[BinaryIO | None, int, CheckResult | None]]:
    rel, pre_st, err = stat_regular_beneath(root, path)
    if err is not None or pre_st is None:
        yield None, 0, _result(name, CheckStatus.FAILED, err or "path is not a regular file", path)
        return
    if pre_st.st_size == 0:
        yield None, 0, _result(name, CheckStatus.FAILED, "file is empty (0 bytes)", path)
        return
    try:
        fd = beneath_io.open_read(root, rel)
    except FileNotFoundError:
        yield None, 0, _result(name, CheckStatus.FAILED, "file does not exist", path)
        return
    except (beneath_io.BeneathPathError, IsADirectoryError, NotADirectoryError) as exc:
        yield None, 0, _result(name, CheckStatus.FAILED, f"refused unsafe or non-file path: {exc}", path)
        return
    try:
        st = beneath_io.fstat_fd(fd)
    except BaseException:
        os.close(fd)
        raise
    if not stat.S_ISREG(st.st_mode):
        os.close(fd)
        yield None, 0, _result(name, CheckStatus.FAILED, "path is not a regular file", path)
        return
    if st.st_size == 0:
        os.close(fd)
        yield None, 0, _result(name, CheckStatus.FAILED, "file is empty (0 bytes)", path)
        return
    with os.fdopen(fd, "rb") as fh:
        yield fh, st.st_size, None


def _read_tail_from_fh(fh: BinaryIO, size: int, limit: int) -> bytes:
    fh.seek(max(0, size - limit))
    return fh.read(limit)


def _has_binary_bytes(raw: bytes) -> bool:
    return b"\x00" in raw or raw.startswith(_BINARY_MAGICS)


def _strip_xml_prolog(text: str) -> str:
    body = text.lstrip("\ufeff")
    match = _XML_PROLOG_RE.match(body)
    return body[match.end() :] if match else body


def check_mzml(
    path: Path, limits: CheckLimits = DEFAULT_LIMITS, *, root: Path
) -> CheckResult:
    """Verify mzML XML root element and matching closing tag using confined head/tail reads."""
    name = "l2.mzml"
    with _open_confined_file(name, path, root) as (fh, size, err):
        if err is not None or fh is None:
            assert err is not None
            return err
        head_raw = fh.read(limits.max_head_bytes)
        if _has_binary_bytes(head_raw):
            return _result(name, CheckStatus.FAILED, "file appears to be binary, not XML mzML", path)
        body = _strip_xml_prolog(head_raw.decode("utf-8", errors="replace"))
        match = _MZML_ROOT_RE.match(body)
        if match is None:
            return _result(
                name,
                CheckStatus.FAILED,
                "missing mzML XML root element (<mzML> or <indexedmzML>)",
                path,
            )
        root_tag = match.group(1)
        expected_closer = _MZML_CLOSERS[root_tag]
        tail = _read_tail_from_fh(fh, size, limits.max_tail_bytes).rstrip()
    if not tail.endswith(expected_closer):
        return _result(
            name,
            CheckStatus.FAILED,
            f"mzML file is truncated or mismatched: missing closing </{root_tag}> tag",
            path,
        )
    return _result(name, CheckStatus.PASSED, f"valid {root_tag} root and closing tag", path)


def _step_msalign_token(token: str, in_block: bool) -> tuple[bool, int, str | None]:
    if token == "BEGIN IONS":
        if in_block:
            return in_block, 0, "nested BEGIN IONS without END IONS"
        return True, 0, None
    if token == "END IONS":
        if not in_block:
            return in_block, 0, "END IONS without matching BEGIN IONS"
        return False, 1, None
    return in_block, 0, None


def _scan_msalign_lines(path: Path, lines: list[str]) -> CheckResult:
    name = "l2.msalign"
    in_block = False
    blocks = 0
    for raw_line in lines:
        in_block, closed, err = _step_msalign_token(raw_line.strip(), in_block)
        if err is not None:
            return _result(name, CheckStatus.FAILED, err, path)
        blocks += closed
    if in_block:
        return _result(name, CheckStatus.FAILED, "unclosed BEGIN IONS block (missing END IONS)", path)
    if blocks == 0:
        return _result(name, CheckStatus.FAILED, "no BEGIN IONS / END IONS blocks found", path)
    return _result(name, CheckStatus.PASSED, f"{blocks} paired BEGIN IONS / END IONS block(s)", path)


def _validate_msalign_head(lines: list[str]) -> str | None:
    in_block = False
    seen_begin = False
    for raw in lines:
        token = raw.strip()
        in_block, _, err = _step_msalign_token(token, in_block)
        if err is not None:
            return f"{err} in head"
        seen_begin = seen_begin or token == "BEGIN IONS"
    return None if seen_begin else "no BEGIN IONS block found in file head"


def _validate_msalign_tail(lines: list[str]) -> str | None:
    meaningful = [ln.strip() for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]
    if not meaningful or meaningful[-1] != "END IONS":
        return "truncated msalign: file does not end with END IONS"
    last_marker = ""
    for token in meaningful:
        if token not in ("BEGIN IONS", "END IONS"):
            continue
        if token == last_marker:
            return f"consecutive {token} markers found in tail"
        last_marker = token
    return None


def _scan_msalign_head_tail(path: Path, head_raw: bytes, tail_raw: bytes) -> CheckResult:
    name = "l2.msalign"
    if _has_binary_bytes(tail_raw):
        return _result(name, CheckStatus.FAILED, "file tail contains binary bytes", path)
    head_lines = head_raw.decode("utf-8", errors="replace").splitlines()
    if len(head_lines) > 1 and not head_raw.endswith(b"\n"):
        head_lines = head_lines[:-1]
    head_err = _validate_msalign_head(head_lines)
    if head_err is not None:
        return _result(name, CheckStatus.FAILED, head_err, path)
    tail_lines = tail_raw.decode("utf-8", errors="replace").splitlines()
    tail_err = _validate_msalign_tail(tail_lines[1:] if len(tail_lines) > 1 else tail_lines)
    if tail_err is not None:
        return _result(name, CheckStatus.FAILED, tail_err, path)
    return _result(name, CheckStatus.PASSED, "head/tail BEGIN IONS and END IONS markers valid", path)


def check_msalign(
    path: Path, limits: CheckLimits = DEFAULT_LIMITS, *, root: Path
) -> CheckResult:
    """Verify msalign BEGIN IONS / END IONS pairing within size bounds using confined reads."""
    name = "l2.msalign"
    with _open_confined_file(name, path, root) as (fh, size, err):
        if err is not None or fh is None:
            assert err is not None
            return err
        head_raw = fh.read(limits.max_head_bytes)
        if _has_binary_bytes(head_raw):
            return _result(name, CheckStatus.FAILED, "file appears to be binary, not msalign text", path)
        if size <= limits.max_scan_bytes:
            full_raw = head_raw if size <= len(head_raw) else head_raw + fh.read(size - len(head_raw))
            return _scan_msalign_lines(path, full_raw.decode("utf-8", errors="replace").splitlines())
        tail_raw = _read_tail_from_fh(fh, size, limits.max_tail_bytes)
    return _scan_msalign_head_tail(path, head_raw, tail_raw)


def _decode_head_text(raw: bytes, complete: bool) -> str | None:
    try:
        return codecs.getincrementaldecoder("utf-8-sig")().decode(raw, final=complete)
    except UnicodeDecodeError:
        return None


def _step_fasta_line(
    line: str, seen_header: bool, has_seq: bool
) -> tuple[bool, bool, int, str | None]:
    if not seen_header:
        if not line.startswith(">"):
            return False, False, 0, "FASTA must start with a '>' header line"
        if not line[1:].strip():
            return False, False, 0, "FASTA header line has no identifier"
        return True, False, 0, None
    if line.startswith(">"):
        if not has_seq:
            return True, False, 0, "FASTA record carries a header with no sequence"
        if not line[1:].strip():
            return True, False, 0, "FASTA header line has no identifier"
        return True, False, 1, None
    return True, True, 0, None


def _inspect_fasta_lines(lines: list[str], *, complete: bool) -> tuple[CheckStatus, str]:
    seen_header = False
    has_seq = False
    complete_records = 0
    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue
        seen_header, has_seq, done, err = _step_fasta_line(line, seen_header, has_seq)
        if err is not None:
            return CheckStatus.FAILED, err
        complete_records += done
    if not seen_header:
        return CheckStatus.FAILED, "FASTA contains no header records"
    if has_seq:
        complete_records += 1
    elif complete:
        return CheckStatus.FAILED, "FASTA record carries a header with no sequence"
    if complete_records == 0:
        return CheckStatus.FAILED, "FASTA contains no sequence residues"
    return CheckStatus.PASSED, f"valid FASTA ({complete_records} sequence record(s) inspected)"


def check_fasta(
    path: Path, limits: CheckLimits = DEFAULT_LIMITS, *, root: Path
) -> CheckResult:
    """Verify FASTA starts with '>' and contains at least one sequence within head bounds."""
    name = "l2.fasta"
    with _open_confined_file(name, path, root) as (fh, size, err):
        if err is not None or fh is None:
            assert err is not None
            return err
        head_raw = fh.read(limits.max_head_bytes)
    if _has_binary_bytes(head_raw):
        return _result(name, CheckStatus.FAILED, "file appears to be binary, not FASTA text", path)
    complete = size <= len(head_raw)
    text = _decode_head_text(head_raw, complete)
    if text is None:
        return _result(name, CheckStatus.FAILED, "FASTA is not valid UTF-8 text", path)
    lines = text.splitlines()
    if not complete and len(lines) > 1 and not head_raw.endswith(b"\n") and lines[-1].lstrip().startswith(">"):
        lines = lines[:-1]
    status, reason = _inspect_fasta_lines(lines, complete=complete)
    return _result(name, status, reason, path)


def _trimmed_col_count(raw_line: str) -> int:
    cells = raw_line.split("\t")
    while len(cells) > 1 and cells[-1] == "":
        cells.pop()
    return len(cells)


def _inspect_tsv_lines(lines: list[str]) -> tuple[CheckStatus, str]:
    nonempty = [ln for ln in lines if ln.strip()]
    first_idx = next((i for i, ln in enumerate(nonempty) if not ln.lstrip().startswith("#")), None)
    if first_idx is None:
        return CheckStatus.FAILED, "no header row found"

    header_cols = _trimmed_col_count(nonempty[first_idx])
    # A '#' line right before the first non-comment line with the same column count is the header.
    if first_idx > 0 and _trimmed_col_count(nonempty[first_idx - 1]) == header_cols:
        data_lines = nonempty[first_idx:]
    else:
        data_lines = nonempty[first_idx + 1 :]

    data_rows = 0
    for raw_line in data_lines:
        if raw_line.lstrip().startswith("#"):
            continue
        cols = _trimmed_col_count(raw_line)
        if cols > header_cols:
            return (
                CheckStatus.FAILED,
                f"TSV data row non-empty column count ({cols}) exceeds header ({header_cols})",
            )
        data_rows += 1
    if data_rows == 0:
        return CheckStatus.FAILED, "TSV has header only and no data rows"
    return CheckStatus.PASSED, f"valid TSV ({header_cols} column(s), {data_rows} data row(s) inspected)"


def check_tsv(
    path: Path, limits: CheckLimits = DEFAULT_LIMITS, *, root: Path
) -> CheckResult:
    """Verify TSV header and consistent data-row column count within head bounds."""
    name = "l2.tsv"
    with _open_confined_file(name, path, root) as (fh, size, err):
        if err is not None or fh is None:
            assert err is not None
            return err
        head_raw = fh.read(limits.max_head_bytes)
    if _has_binary_bytes(head_raw):
        return _result(name, CheckStatus.FAILED, "file appears to be binary, not TSV text", path)
    complete = size <= len(head_raw)
    text = _decode_head_text(head_raw, complete)
    if text is None:
        return _result(name, CheckStatus.FAILED, "TSV is not valid UTF-8 text", path)
    lines = text.splitlines()
    if not complete and len(lines) > 1 and not head_raw.endswith(b"\n"):
        lines = lines[:-1]
    status, reason = _inspect_tsv_lines(lines)
    return _result(name, status, reason, path)


DEFAULT_FORMAT_CHECKERS: dict[str, FormatChecker] = {
    "mzml": check_mzml,
    "msalign": check_msalign,
    "fasta": check_fasta,
    "tsv": check_tsv,
}


def resolve_format_checker(
    type_id: str,
    *,
    checkers: Mapping[str, FormatChecker] | None = None,
    known_types: dict[str, artifact_types.ArtifactType] | None = None,
) -> FormatChecker | None:
    """Resolve an L2 format checker by exact id, ArtifactType.parent, or TSV extension."""
    registry = DEFAULT_FORMAT_CHECKERS if checkers is None else checkers
    if type_id in registry:
        return registry[type_id]
    types = known_artifact_types() if known_types is None else known_types
    entry = types.get(type_id)
    if entry is not None and entry.parent and entry.parent in registry:
        return registry[entry.parent]
    if "tsv" in registry and ".tsv" in artifact_types.extensions_of(types, type_id):
        return registry["tsv"]
    return None


def run_l2_check(
    type_id: str,
    path: Path | str,
    *,
    root: Path,
    checkers: Mapping[str, FormatChecker] | None = None,
    limits: CheckLimits = DEFAULT_LIMITS,
) -> CheckResult:
    """Execute the resolved L2 format check with fail-open exception isolation."""
    target = Path(path)
    checker = resolve_format_checker(type_id, checkers=checkers)
    if checker is None:
        return CheckResult(
            layer=CheckLayer.L2,
            name=f"l2.{type_id}",
            status=CheckStatus.SKIPPED,
            reason=f"no format checker registered for artifact type {type_id!r}",
            target=str(target),
        )
    try:
        return checker(target, limits, root=root)
    except Exception as exc:  # isolation point: L2 format checks are fail-open and logged
        logger.exception("L2 format check %s raised on %s", type_id, target)
        return CheckResult(
            layer=CheckLayer.L2,
            name=f"l2.{type_id}",
            status=CheckStatus.ERROR,
            reason=f"checker error ({type(exc).__name__}): {exc}",
            target=str(target),
        )
