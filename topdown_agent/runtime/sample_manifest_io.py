"""``samples.tsv`` and FragPipe manifest: read and write (P3-A1, design 2.5).

Both are exchange formats, the database holds the manifest. Pure functions: no disk, no
database. A bad line fails the one import (``ManifestError`` with the line numbers), nothing
that is stored can be damaged by parsing.

* ``samples.tsv``: UTF-8, tab separated, a header row naming the columns (any order, any
  subset of the known ones, an unknown column is refused, not dropped), ``#`` lines ignored.
  A line ``#plexes <json>`` carries the plex definitions (the columns cannot) and is how a
  manifest with plexes survives export and import.
* FragPipe manifest: no header, four tab separated columns ``file experiment bioreplicate
  data_type``, lines separated by newline and no newline at the end (byte for byte what
  FragPipe writes, ``/share/jubao/fp-dryrun/wds/iTRAQ4/fragpipe-files.fp-manifest``).
"""
from __future__ import annotations

import json
import re
from typing import Any

from topdown_agent.runtime.sample_manifest import (
    DATA_TYPES, ROW_FIELDS, ManifestError, absolute_file)

FORMATS = ("samples.tsv", "fragpipe")
_PLEXES_PRAGMA = "#plexes "


def decode_bytes(data: bytes) -> str:
    """UTF-8 (with or without a BOM), else GBK. Never lossy: bytes that are neither, or a text cut
    in the middle of a character, are refused instead of being read with replacement characters."""
    for enc in ("utf-8-sig", "gbk"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    raise ManifestError("SAMPLES_DECODE", "文件不是 UTF-8 也不是 GBK 编码，或在某个字符中间被截断，无法读取")


def _lines(text: str) -> list[tuple[int, str]]:
    """``(line number, line)`` of the non-blank lines, BOM and the line ending removed."""
    out = []
    for n, line in enumerate(text.lstrip("﻿").split("\n"), start=1):
        line = line.rstrip("\r")
        if line.strip():
            out.append((n, line))
    return out


def detect_format(text: str) -> str:
    for _, line in _lines(text):
        if line.startswith("#"):
            continue
        cols = line.split("\t")
        if cols[0].strip() in ROW_FIELDS:
            return "samples.tsv"
        if len(cols) == 4 and cols[3].strip() in DATA_TYPES:
            return "fragpipe"
        raise ManifestError(
            "SAMPLES_FORMAT_UNKNOWN",
            f"无法识别格式：第一行既不是 samples.tsv 的表头（应以 {', '.join(ROW_FIELDS)} 之一开头），"
            "也不是 FragPipe manifest（无表头、四列、第四列为 data_type）")
    raise ManifestError("SAMPLES_FORMAT_UNKNOWN", "文件是空的")


def parse(text: str, fmt: str | None = None) -> tuple[list[dict[str, Any]], dict[str, Any], str]:
    """``(rows, plexes, format)``; ``fmt`` None detects it."""
    fmt = fmt or detect_format(text)
    if fmt == "samples.tsv":
        rows, plexes = parse_samples_tsv(text)
    elif fmt == "fragpipe":
        rows, plexes = parse_fragpipe(text), {}
    else:
        raise ManifestError("SAMPLES_FORMAT_UNKNOWN", f"format must be one of {', '.join(FORMATS)}")
    return rows, plexes, fmt


def data_lines(text: str, fmt: str) -> list[int]:
    """Physical line numbers (1-based) of the data rows, in row order: blank lines, ``#`` lines and
    the samples.tsv header are not rows. Validation counts rows; a person looks at file lines."""
    out: list[int] = []
    header_seen = fmt != "samples.tsv"
    for n, line in _lines(text):
        if line.startswith("#"):
            continue
        if not header_seen:
            header_seen = True
            continue
        out.append(n)
    return out


_ROW_WORDS = re.compile(r"第 (\d+(?:, \d+)*) 行")


def to_file_lines(errors: list[dict], lines: list[int]) -> list[dict]:
    """The row numbers in ``errors`` (``row`` and the ``第 N 行`` in messages) turned from data-row
    numbers into the file lines in ``lines``; a number outside the list is left as it is."""
    def line_of(i: int) -> int:
        return lines[i - 1] if 1 <= i <= len(lines) else i
    return [{**e,
             "row": line_of(e["row"]) if isinstance(e.get("row"), int) else e.get("row"),
             "message": _ROW_WORDS.sub(lambda m: "第 " + ", ".join(str(line_of(int(n))) for n in m.group(1).split(", ")) + " 行", e.get("message", ""))}
            for e in errors]


def parse_samples_tsv(text: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    plexes: dict[str, Any] = {}
    header: list[str] | None = None
    rows: list[dict[str, Any]] = []
    errs: list[dict] = []
    for n, line in _lines(text):
        if line.startswith(_PLEXES_PRAGMA):
            try:
                plexes = json.loads(line[len(_PLEXES_PRAGMA):])
                if not isinstance(plexes, dict):
                    raise ValueError("not an object")
            except ValueError:
                errs.append({"code": "SAMPLES_PARSE", "row": n, "field": "plexes",
                             "message": f"第 {n} 行：#plexes 后面不是合法的 JSON 对象"})
            continue
        if line.startswith("#"):
            continue
        cols = line.split("\t")
        if header is None:
            header = [c.strip() for c in cols]
            unknown = [c for c in header if c not in ROW_FIELDS]
            if unknown:
                errs.append({"code": "SAMPLES_PARSE", "row": n, "field": unknown[0],
                             "message": f"第 {n} 行表头有未知列：{', '.join(unknown)}（已知列：{', '.join(ROW_FIELDS)}）"})
            dup = {c for c in header if header.count(c) > 1}
            if dup:
                errs.append({"code": "SAMPLES_PARSE", "row": n, "field": sorted(dup)[0],
                             "message": f"第 {n} 行表头有重复的列：{', '.join(sorted(dup))}"})
            continue
        if len(cols) != len(header):
            errs.append({"code": "SAMPLES_PARSE", "row": n, "field": None,
                         "message": f"第 {n} 行有 {len(cols)} 列，表头有 {len(header)} 列"})
            continue
        rows.append(dict(zip(header, cols)))
    if header is None and not errs:
        errs.append({"code": "SAMPLES_PARSE", "row": None, "field": None, "message": "没有表头行"})
    if errs:
        raise ManifestError("SAMPLES_PARSE", f"{len(errs)} 处无法解析；首条：{errs[0]['message']}", errors=errs)
    return rows, plexes


def parse_fragpipe(text: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    errs: list[dict] = []
    for n, line in _lines(text):
        if line.startswith("#"):
            continue
        cols = line.split("\t")
        if len(cols) != 4:
            errs.append({"code": "SAMPLES_PARSE", "row": n, "field": None,
                         "message": f"第 {n} 行有 {len(cols)} 列，FragPipe manifest 应为 4 列（文件、实验、重复、数据类型）"})
            continue
        f, exp, bio, dt = (c.strip() for c in cols)
        # FragPipe calls its experiment the condition (experiment_annotation.tsv); the sample key
        # is the run name, a clash is reported by validation and never renamed
        rows.append({"file": f, "experiment": exp, "condition": exp, "bio_rep": bio, "data_type": dt})
    if errs:
        raise ManifestError("SAMPLES_PARSE", f"{len(errs)} 处无法解析；首条：{errs[0]['message']}", errors=errs)
    return rows


def export_samples_tsv(rows: list[dict[str, Any]], plexes: dict[str, Any] | None = None) -> str:
    out = []
    if plexes:
        out.append(_PLEXES_PRAGMA + json.dumps(plexes, ensure_ascii=False, sort_keys=True))
    out.append("\t".join(ROW_FIELDS))
    out += ["\t".join(r.get(f) or "" for f in ROW_FIELDS) for r in rows]
    return "\n".join(out) + "\n"


#: fields a FragPipe manifest cannot carry, said in the export dialog
FRAGPIPE_DROPPED = ("sample_key", "condition", "tech_rep", "fraction", "plex", "plexes")


def export_fragpipe(rows: list[dict[str, Any]], project_root: str | None = None) -> str:
    """Files as absolute paths (FragPipe resolves them from its own working directory): a file
    stored relative to the project is joined to ``project_root``."""
    def path(f: str) -> str:
        return absolute_file(f, project_root) if project_root and f else f
    return "\n".join("\t".join((path(r.get("file") or ""), r.get("experiment") or "",
                                r.get("bio_rep") or "", r.get("data_type") or ""))
                     for r in rows)
