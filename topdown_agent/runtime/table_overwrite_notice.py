"""Deterministic, bounded header-only check for delimited table column loss on overwrite."""
from __future__ import annotations

import csv
import io
import json
import os
import re
import stat
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from topdown_agent.path_bounds import is_within
from topdown_agent.workspace import layout

_TABLE_SUFFIXES: dict[str, str] = {
    ".tsv": "\t",
    ".tab": "\t",
    ".csv": ",",
}
_ALT_DELIMITERS: tuple[str, ...] = ("\t", ",", ";", "|")
_SCRIPT_SUFFIXES: frozenset[str] = frozenset({".py", ".sh", ".bash", ".r", ".pl", ".rb"})
_SKIP_DIR_NAMES: frozenset[str] = frozenset(
    {"node_modules", "__pycache__", ".venv", "venv", Path(layout.PRODUCT_RUNS_DIR).parts[0]}
)

_MAX_HEADER_BYTES = 32 * 1024
_MAX_HEADER_SCAN_LINES = 64
_MAX_COLS_PER_HEADER = 256
_MAX_SCRIPT_BYTES = 64 * 1024
_MAX_EXPLICIT_SCRIPTS = 4

_MAX_SCAN_DEPTH = 6
_MAX_SCAN_ENTRIES = 4096
_MAX_SCAN_DIRS = 256
_MAX_SNAPSHOT_TABLES = 256

_MAX_LOST_COLS_SHOWN = 6
_MAX_REPORTED_TABLES = 5
_MAX_COL_NAME_LEN = 40

_NOFOLLOW_FLAG = getattr(os, "O_NOFOLLOW", 0)
_STAR_BANNER_RE = re.compile(r"^\*{3,}.*\*{3,}$")
_NUMERIC_CELL_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
_NEWLINE_WS_RE = re.compile(r"\s*[\r\n]+\s*")
_TOKEN_PATH_RE = re.compile(
    r"""["']([^"'\r\n]{1,512}\.(?:tsv|tab|csv))["']|(?:^|[\s=><(,;|&])([^\s"'=><(,;|&]{1,512}\.(?:tsv|tab|csv))(?=$|[\s"'=><),;|&])""",
    re.IGNORECASE,
)
_SCRIPT_TOKEN_RE = re.compile(
    r"""["']([^"'\r\n]{1,512}\.(?:py|sh|bash|r|pl|rb))["']|(?:^|[\s;|&(])([^\s"'=><(,;|&]{1,512}\.(?:py|sh|bash|r|pl|rb))(?=$|[\s"'=><),;|&])""",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class TableSnapshot:
    cols: tuple[str, ...]
    delimiter: str
    ino: int
    mtime_ns: int
    ctime_ns: int
    size: int
    explicit: bool = False


def delimiter_for_path(path: Path) -> str | None:
    """Return the expected column delimiter for delimited table suffixes, else None."""
    return _TABLE_SUFFIXES.get(path.suffix.lower())


def _is_sensitive(path: Path, workspace_root: Path) -> bool:
    """Avoid inspecting workspace credential files using existing sensitive-path rules."""
    try:
        from topdown_agent.agent import sensitive_paths

        return (
            sensitive_paths.sensitive_reference(str(path), workspace_root=str(workspace_root)) is not None
            or sensitive_paths.restricted_read(path, str(workspace_root))
        )
    except Exception:
        return True


def _parse_row_with_span(text_slice: str, delimiter: str) -> tuple[list[str], int]:
    try:
        reader = csv.reader(io.StringIO(text_slice), delimiter=delimiter)
        row = next(reader, [])
        return row, max(1, reader.line_num)
    except csv.Error:
        return text_slice.split(delimiter), 1


def _parse_row(text_slice: str, delimiter: str) -> list[str]:
    return _parse_row_with_span(text_slice, delimiter)[0]


def _clean_cols(raw_cells: Sequence[str]) -> list[str]:
    cols: list[str] = []
    seen: set[str] = set()
    for cell in raw_cells:
        name = _NEWLINE_WS_RE.sub(" ", cell).strip()
        if not name or name in seen:
            continue
        seen.add(name)
        cols.append(name)
        if len(cols) >= _MAX_COLS_PER_HEADER:
            break
    return cols


def _prepare_header_lines(head: bytes) -> list[str] | None:
    if not head or b"\x00" in head:
        return None
    if b"\n" not in head and b"\r" not in head and len(head) >= _MAX_HEADER_BYTES:
        return None

    text = head.decode("utf-8", errors="replace").lstrip("\ufeff")
    if "\r" in text:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")
    if len(head) >= _MAX_HEADER_BYTES and not text.endswith("\n"):
        lines = lines[:-1]
    return lines


def _next_content_line(lines: list[str], start: int, limit: int) -> str | None:
    in_star_block = False
    for idx in range(start, min(len(lines), limit)):
        raw = lines[idx]
        stripped = raw.strip()
        if not stripped:
            continue
        if _STAR_BANNER_RE.match(stripped):
            in_star_block = not in_star_block
            continue
        if in_star_block or stripped.startswith("##") or stripped.startswith("#"):
            continue
        return raw
    return None


def _is_ambiguous_single_col(lines: list[str], fallback_col: str, limit: int) -> bool:
    """Reject space- or colon-delimited multi-column layouts masquerading as a 1-col header."""
    content: list[str] = []
    in_star_block = False
    for raw in lines[:limit]:
        stripped = raw.strip()
        if not stripped:
            continue
        if _STAR_BANNER_RE.match(stripped):
            in_star_block = not in_star_block
            continue
        if in_star_block or stripped.startswith("#"):
            continue
        content.append(stripped)
        if len(content) >= 2:
            break
    if not content:
        return False
    if len(content) == 1:
        return len(fallback_col.split()) >= 3
    if all(len(row.split()) >= 2 for row in content):
        return True
    if all(":" in row and len([p for p in row.split(":") if p.strip()]) >= 2 for row in content):
        return True
    return False


def _next_non_double_hash_idx(lines: list[str], start: int, limit: int) -> int | None:
    in_star_block = False
    for idx in range(start, min(len(lines), limit)):
        stripped = lines[idx].strip()
        if not stripped:
            continue
        if _STAR_BANNER_RE.match(stripped):
            in_star_block = not in_star_block
            continue
        if in_star_block or stripped.startswith("##"):
            continue
        return idx
    return None


def _is_hash_comment_preamble(
    lines: list[str], idx: int, limit: int, delimiter: str, cols_here: Sequence[str]
) -> bool:
    """Distinguish '# metadata, note' comment lines from genuine '#CHROM'-style headers."""
    if len(cols_here) < 2:
        return True
    next_idx = _next_non_double_hash_idx(lines, idx + 1, limit)
    if next_idx is None:
        return True
    next_raw = lines[next_idx]
    next_stripped = next_raw.strip()
    if next_stripped.startswith("#"):
        return True
    next_slice = "\n".join(lines[next_idx : next_idx + 8]) if delimiter == "," else next_raw
    next_cols = _clean_cols(_parse_row(next_slice, delimiter))
    if len(next_cols) > len(cols_here):
        return True
    stripped_here = lines[idx].strip()
    if len(stripped_here) > 1 and stripped_here[1].isspace() and len(next_cols) >= 2:
        if not any(_NUMERIC_CELL_RE.match(c) for c in next_cols):
            return True
    return False


def _looks_like_json_line(stripped: str) -> bool:
    if stripped.startswith(('{"', "[{")):
        return True
    if stripped[0] in "{[" and stripped[-1] in "}]":
        try:
            return isinstance(json.loads(stripped), (dict, list))
        except ValueError:
            return False
    return False


def _parse_lines_header(
    lines: list[str], delimiter: str, *, min_cols: int = 2
) -> tuple[list[str], int, int] | None:
    in_star_block = False
    first_fallback: str | None = None
    limit = min(len(lines), _MAX_HEADER_SCAN_LINES)

    idx = 0
    while idx < limit:
        raw = lines[idx]
        if "\ufffd" in raw or any(ord(ch) < 32 and ch != "\t" for ch in raw):
            return None
        stripped = raw.strip()
        if not stripped:
            idx += 1
            continue
        if _STAR_BANNER_RE.match(stripped):
            in_star_block = not in_star_block
            idx += 1
            continue
        if in_star_block:
            idx += 1
            continue
        if stripped.startswith("##"):
            idx += 1
            continue
        is_hash = stripped.startswith("#")
        if is_hash and delimiter not in raw:
            idx += 1
            continue
        if not is_hash and _looks_like_json_line(stripped):
            return None
        unclosed_csv_quote = delimiter == "," and not is_hash and (raw.count('"') % 2 == 1)
        if delimiter not in raw and not unclosed_csv_quote:
            if first_fallback is None:
                first_fallback = stripped
            idx += 1
            continue

        row_slice = "\n".join(lines[idx : idx + 8]) if delimiter == "," else raw
        raw_row, span = _parse_row_with_span(row_slice, delimiter)
        if delimiter == "," and sum(lines[idx + k].count('"') for k in range(min(span, len(lines) - idx))) % 2 == 1:
            return None
        cols = _clean_cols(raw_row)
        if is_hash and _is_hash_comment_preamble(lines, idx, limit, delimiter, cols):
            idx += 1
            continue
        if len(cols) >= 2:
            return cols, idx, idx + span
        if not is_hash and cols and first_fallback is None:
            first_fallback = cols[0]
        idx += span if delimiter == "," else 1

    if min_cols <= 1 and first_fallback:
        return [first_fallback[:256]], limit, limit
    return None


def _parse_table_header_flex(
    head: bytes, primary_delim: str, *, min_cols: int = 2
) -> list[str] | None:
    """Parse header with *primary_delim*, probing alternative delimiters before 1-col fallback."""
    lines = _prepare_header_lines(head)
    if not lines:
        return None

    limit = min(len(lines), _MAX_HEADER_SCAN_LINES)
    primary = _parse_lines_header(lines, primary_delim, min_cols=2)
    first_content = _next_content_line(lines, 0, limit)
    if primary is not None and (first_content is None or lines[primary[1]] == first_content):
        return primary[0]

    p_start = primary[1] if primary is not None else limit
    best_alt: tuple[bool, int, list[str]] | None = None
    for alt in _ALT_DELIMITERS:
        if alt == primary_delim:
            continue
        parsed = _parse_lines_header(lines, alt, min_cols=2)
        if parsed is None:
            continue
        alt_cols, alt_start, alt_end = parsed
        if primary is not None and alt_start >= p_start:
            continue
        next_line = _next_content_line(lines, alt_end, limit)
        if next_line is not None:
            if not any(len(_parse_row(next_line, d)) >= 2 for d in _ALT_DELIMITERS):
                continue
            consistent = len(_parse_row(next_line, alt)) == len(alt_cols)
        else:
            consistent = True
        score = (consistent, len(alt_cols))
        if best_alt is None or score > best_alt[:2]:
            best_alt = (consistent, len(alt_cols), alt_cols)

    if best_alt is not None:
        return best_alt[2]
    if primary is not None:
        return primary[0]

    if min_cols <= 1:
        single = _parse_lines_header(lines, primary_delim, min_cols=1)
        if single is not None and not _is_ambiguous_single_col(lines, single[0][0], limit):
            return single[0]
    return None


def parse_table_header(
    head: bytes, delimiter: str, *, min_cols: int = 2
) -> list[str] | None:
    """Parse header column names from a bounded byte prefix without scanning file bodies."""
    lines = _prepare_header_lines(head)
    if not lines:
        return None
    parsed = _parse_lines_header(lines, delimiter, min_cols=min_cols)
    return parsed[0] if parsed is not None else None


def read_table_header_from_text(
    text: str, suffix: str, *, min_cols: int = 2
) -> list[str] | None:
    """Parse header column names from a bounded UTF-8 prefix of in-memory *text*."""
    delim = _TABLE_SUFFIXES.get(suffix.lower())
    if delim is None or not text:
        return None
    # Bound decoded prefix before encoding so multi-MiB writes never encode full text.
    prefix_bytes = text[:_MAX_HEADER_BYTES].encode("utf-8", errors="replace")[:_MAX_HEADER_BYTES]
    return _parse_table_header_flex(prefix_bytes, delim, min_cols=min_cols)


def _open_read_bounded(
    target: Path, max_bytes: int, *, workspace_root: Path | None = None
) -> tuple[bytes, os.stat_result] | None:
    """Safely open a regular workspace file (no symlink follow on final component) and read bounded bytes."""
    try:
        resolved = target.resolve(strict=True)
    except OSError:
        return None
    if workspace_root is not None:
        if not is_within(workspace_root, resolved) or _is_sensitive(resolved, workspace_root):
            return None
    try:
        fd = os.open(resolved, os.O_RDONLY | _NOFOLLOW_FLAG)
    except OSError:
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size <= 0:
            return None
        data = os.read(fd, max_bytes)
        return data, st
    except OSError:
        return None
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


def read_table_header_from_path(
    path: Path, *, min_cols: int = 2, workspace_root: Path | None = None
) -> list[str] | None:
    """Read at most _MAX_HEADER_BYTES from *path* and parse its header column list."""
    delim = delimiter_for_path(path)
    if delim is None:
        return None
    opened = _open_read_bounded(path, _MAX_HEADER_BYTES, workspace_root=workspace_root)
    if opened is None:
        return None
    head, _ = opened
    return _parse_table_header_flex(head, delim, min_cols=min_cols)


def lost_table_columns(
    prev_cols: Sequence[str] | None, new_cols: Sequence[str] | None
) -> list[str]:
    """Return previously present header columns missing after an overwrite, in original order."""
    if not prev_cols or len(prev_cols) < 2 or not new_cols:
        return []
    new_set = set(new_cols)
    return [col for col in prev_cols if col not in new_set]


def _truncate_col(name: str, limit: int = _MAX_COL_NAME_LEN) -> str:
    if len(name) <= limit:
        return name
    return name[: limit - 3] + "..."


def format_table_column_loss_notice(
    losses: Sequence[tuple[str, Sequence[str]]],
) -> str:
    """Format a bilingual, non-blocking EN/ZH notice listing dropped columns cleanly."""
    if not losses:
        return ""
    shown_tables = list(losses[:_MAX_REPORTED_TABLES])
    en_parts: list[str] = []
    zh_parts: list[str] = []
    for rel_path, cols in shown_tables:
        col_list = [_truncate_col(c) for c in cols[:_MAX_LOST_COLS_SHOWN]]
        shown_cols = ", ".join(col_list)
        extra_cols = len(cols) - len(col_list)
        en_suffix = f" (+{extra_cols} more)" if extra_cols > 0 else ""
        zh_suffix = f"（另有 {extra_cols} 列）" if extra_cols > 0 else ""
        en_parts.append(f"{rel_path} (missing {len(cols)} column(s): {shown_cols}{en_suffix})")
        zh_parts.append(f"{rel_path}（缺失 {len(cols)} 列：{shown_cols}{zh_suffix}）")

    extra_files = len(losses) - len(shown_tables)
    en_more = f", +{extra_files} more file(s)" if extra_files > 0 else ""
    zh_more = f"，另有 {extra_files} 个文件" if extra_files > 0 else ""
    en_detail = "; ".join(en_parts) + en_more
    zh_detail = "；".join(zh_parts) + zh_more

    return (
        f"[Note: delimited table overwrite dropped previously existing header column(s) in {en_detail}; "
        "preserve required columns or write to a separate path if the earlier schema was still needed. / "
        f"提示：本次分隔表覆盖写操作使 {zh_detail} 相比覆盖前丢失了原有表头列；"
        "如仍需原有字段，请保留对应列或改为输出到独立文件路径。]"
    )


def check_written_text_column_loss(
    prev_cols: Sequence[str] | None,
    suffix: str,
    text: str,
    rel_path: str,
) -> str:
    """Compare *prev_cols* against in-memory overwritten *text* and return '\\n[Note: ...]' or ''."""
    if not prev_cols or len(prev_cols) < 2:
        return ""
    new_cols = read_table_header_from_text(text, suffix, min_cols=1)
    lost = lost_table_columns(prev_cols, new_cols)
    if not lost:
        return ""
    return "\n" + format_table_column_loss_notice([(rel_path, lost)])


def check_path_column_loss(
    prev_cols: Sequence[str] | None,
    target_path: Path,
    rel_path: str,
) -> str:
    """Compare *prev_cols* against written *target_path* and return '\\n[Note: ...]' or ''."""
    if not prev_cols or len(prev_cols) < 2:
        return ""
    new_cols = read_table_header_from_path(target_path, min_cols=1)
    lost = lost_table_columns(prev_cols, new_cols)
    if not lost:
        return ""
    return "\n" + format_table_column_loss_notice([(rel_path, lost)])


def _resolve_candidate(raw: str, ws_root: Path) -> Path | None:
    tok = raw.strip().strip("\"'`")
    if not tok or "\x00" in tok or len(tok) > 512:
        return None
    normalized = tok.replace("\\", "/")
    try:
        cand = Path(normalized)
        if not cand.is_absolute():
            cand = ws_root / cand
        resolved = cand.resolve(strict=True)
    except (OSError, ValueError):
        return None
    if not is_within(ws_root, resolved) or _is_sensitive(resolved, ws_root):
        return None
    return resolved


def _extract_explicit_tables(command: str, ws_root: Path) -> list[Path]:
    found: list[Path] = []
    seen: set[Path] = set()

    def _scan_text_for_tables(src: str) -> None:
        for m in _TOKEN_PATH_RE.finditer(src):
            raw = m.group(1) or m.group(2)
            if not raw:
                continue
            resolved = _resolve_candidate(raw, ws_root)
            if resolved is not None and resolved not in seen:
                seen.add(resolved)
                found.append(resolved)

    _scan_text_for_tables(command)
    script_count = 0
    for m in _SCRIPT_TOKEN_RE.finditer(command):
        if script_count >= _MAX_EXPLICIT_SCRIPTS:
            break
        raw_script = m.group(1) or m.group(2)
        if not raw_script:
            continue
        script_path = _resolve_candidate(raw_script, ws_root)
        if script_path is None or script_path.suffix.lower() not in _SCRIPT_SUFFIXES:
            continue
        script_count += 1
        opened = _open_read_bounded(script_path, _MAX_SCRIPT_BYTES, workspace_root=ws_root)
        if opened is None:
            continue
        script_bytes, _ = opened
        if b"\x00" not in script_bytes:
            _scan_text_for_tables(script_bytes.decode("utf-8", errors="ignore"))

    return found


def snapshot_workspace_table_headers(
    command: str, workspace: str
) -> dict[Path, TableSnapshot]:
    """Snapshot pre-command delimited table headers in *workspace* within strict I/O bounds."""
    try:
        ws_root = Path(workspace).resolve(strict=True)
    except OSError:
        return {}
    if not ws_root.is_dir():
        return {}

    snapshots: dict[Path, TableSnapshot] = {}

    def _record(path: Path, *, explicit: bool) -> None:
        delim = delimiter_for_path(path)
        if delim is None:
            return
        try:
            resolved = path.resolve(strict=True)
        except OSError:
            return
        if resolved in snapshots:
            return
        opened = _open_read_bounded(resolved, _MAX_HEADER_BYTES, workspace_root=ws_root)
        if opened is None:
            return
        head, st = opened
        cols = _parse_table_header_flex(head, delim, min_cols=2)
        if not cols or len(cols) < 2:
            return
        snapshots[resolved] = TableSnapshot(
            cols=tuple(cols),
            delimiter=delim,
            ino=st.st_ino,
            mtime_ns=st.st_mtime_ns,
            ctime_ns=st.st_ctime_ns,
            size=st.st_size,
            explicit=explicit,
        )

    for explicit_path in _extract_explicit_tables(command, ws_root):
        if len(snapshots) >= _MAX_SNAPSHOT_TABLES:
            break
        _record(explicit_path, explicit=True)

    # Bounded BFS across workspace directories so script-internal outputs are also covered.
    queue: deque[tuple[Path, int]] = deque([(ws_root, 0)])
    visited_entries = 0
    visited_dirs = 0

    while (
        queue
        and visited_dirs < _MAX_SCAN_DIRS
        and visited_entries < _MAX_SCAN_ENTRIES
        and len(snapshots) < _MAX_SNAPSHOT_TABLES
    ):
        cur_dir, depth = queue.popleft()
        visited_dirs += 1
        try:
            with os.scandir(cur_dir) as it:
                for entry in it:
                    visited_entries += 1
                    if visited_entries > _MAX_SCAN_ENTRIES or len(snapshots) >= _MAX_SNAPSHOT_TABLES:
                        break
                    name = entry.name
                    if name.startswith(".") or name in _SKIP_DIR_NAMES:
                        continue
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            if depth + 1 <= _MAX_SCAN_DEPTH:
                                queue.append((Path(entry.path), depth + 1))
                        elif entry.is_file(follow_symlinks=False):
                            cand = Path(entry.path)
                            if delimiter_for_path(cand) is not None and cand not in snapshots:
                                _record(cand, explicit=False)
                    except OSError:
                        continue
        except OSError:
            continue

    return snapshots


def collect_overwritten_column_losses(
    snapshot: dict[Path, TableSnapshot], workspace: str
) -> list[tuple[str, list[str]]]:
    """Compare post-command table headers against *snapshot* and return lost columns per table."""
    if not snapshot:
        return []
    try:
        ws_root = Path(workspace).resolve(strict=True)
    except OSError:
        return []

    check_all = len(snapshot) <= 32
    losses: list[tuple[str, list[str]]] = []

    for path, snap in snapshot.items():
        if not is_within(ws_root, path):
            continue
        if not snap.explicit and not check_all:
            try:
                cur_st = os.stat(path, follow_symlinks=False)
            except OSError:
                continue
            if (
                cur_st.st_ino == snap.ino
                and cur_st.st_mtime_ns == snap.mtime_ns
                and cur_st.st_ctime_ns == snap.ctime_ns
                and cur_st.st_size == snap.size
            ):
                continue
        opened = _open_read_bounded(path, _MAX_HEADER_BYTES, workspace_root=ws_root)
        if opened is None:
            continue
        head, _ = opened
        new_cols = _parse_table_header_flex(head, snap.delimiter, min_cols=1)
        lost = lost_table_columns(snap.cols, new_cols)
        if lost:
            rel = os.path.relpath(path, ws_root).replace(os.sep, "/")
            losses.append((rel, lost))

    losses.sort(key=lambda item: item[0])
    return losses
