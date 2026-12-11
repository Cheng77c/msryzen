"""Result facts: numbers computed mechanically after a run (design §10.2, C11).

The framework computes and the model judges. Nothing here decides whether a
run succeeded — validate_output has already done its simple check. These are
the numbers the model reads to tell the user whether a result can be trusted.

Each item appears only when it is configured and its input is present. A fact's
configured name is also the extractor it uses, unless the config names one with
``kind`` — that is how a tool reports two numbers of the same kind (e.g.
``proteins`` and ``peptides``) or the same number under the name the field
already has (e.g. ``psm`` counted from a pepXML rather than a q-value table).

* ``psm`` — ``spec.facts["psm"]``: rows, target / decoy counts, targets at
  q <= threshold (the run's own cut when ``fdr_param`` names it, else ``q_threshold``),
  and whether every q value lies in [0, 1], over every matching table. Decoys are told apart only by what the configuration declares
  (``decoy: {by: column|prefix|none}``; ``label_column`` / ``protein_column`` of
  a toolpack from before it are read as declarations; see
  ``declarative.decoy_rule``). A product with no decoy rows, or no declaration,
  gets ``decoy_status`` and none of ``target`` / ``decoy`` / ``fdr_estimate``.
  Unlike ``psm.identifications_at_fdr``, decoys are excluded from target_at_q.
* ``identifications`` — ``spec.facts["identifications"]``: identification and
  protein counts, counted from the output itself; validate_output's metadata is
  never read (C11).
* ``proteoforms`` — ``spec.facts["proteoforms"]``: the same count for the
  proteoform table. Both take an optional ``pattern`` to pick one file among
  several of the same type.
* ``spectra`` — ``spec.facts["spectra"]``: spectrum blocks (``BEGIN IONS``) in
  the outputs of the configured type.
* ``features`` — ``spec.facts["features"]``: data rows (lines after the header)
  in the outputs of the configured type.
* ``fasta`` — ``spec.facts["fasta"]``: records, targets and decoys in the
  declared FASTA *output*, plus the decoy tag and whether it sits at the front
  or the back. Both the parsing and the tag resolution are declarative's own
  (``_read_fasta`` / ``_decoy_tag``) — the very ones the retired ``fasta.*``
  contract checks used, so the numbers cannot drift from what those reported.
  This only counts; a target-only database is a fact here, never a failure.
* ``database`` — automatic for every input slot whose type satisfies ``fasta``:
  whether the FASTA handed in carries decoys, and under which prefix. A slot
  declared ``as_="param:<name>"`` also takes ``params[<name>]``.

Facts format v2 (``schema: 2`` at the top): every counted fact also carries
``coverage`` (files matched and read, rows streamed, whether that is all of it and
why not), ``basis`` (what the number is a count of) and ``source`` (the files read,
with the size and mtime they had, and the run's manifest by reference). Files are
de-duplicated by identity (``st_dev``, ``st_ino``) and declared role, never by
content; ``dedupe`` lists what was dropped. No v1 key is removed or re-defined.

Any counted fact may carry ``scope`` (``all_hits`` or ``fdr_filtered``; plus
``fdr_param`` naming the cut-off param, reported as ``fdr``): which filtering
the number was counted under. It is copied into the output unchanged.

Kinds that count across *every* matching output rather than the first, and so
report ``{"files": {path: n}, "count": <total>}``:

* ``xml_tag`` — occurrences of one opening tag (``tag``) in each declared XML
  output: ``<spectrum_query`` for the PSMs in a pepXML, ``<protein `` for the
  entries in a protXML. Every rank file of a DIA search counts, as the retired
  callback counted them.
* ``table_rows`` — data rows in each declared table output, plus ``nonzero``
  (rows whose ``nonzero_column`` reads above zero) and ``columns`` (how many of
  the named ``columns`` the headers carry) when those are configured.
* ``mzml_spectra`` — the spectra each declared mzML / mzXML output really
  holds (from the index of a closed indexedmzML, else by streaming), with
  ``truncated`` naming any output that stops before its closing tag.

Tables are read by streaming, every row, and ``coverage.rows_read`` says how many.
The contract checks in declarative read through ``_read_table_meta``, which stops
after 200 000 lines and reports ``truncated``.

Not computed yet, left for later (design §10.2): where elapsed time and
identification counts sit in their historical distribution. The non-zero
intensity share is now reported where a callback used to report it
(e.g. quantified PSM ``nonzero``), not yet for every quantification tool.

``compute_facts`` never raises. A failure becomes ``facts_status =
"error:<type>: <message>"`` and the items that did compute are kept; a clean
run reports ``facts_status = "ok"``.
"""
from __future__ import annotations

import fnmatch
import math
import os
import re
import stat
import sys
import time
from collections.abc import Callable, Iterable
from functools import lru_cache, partial
from pathlib import Path, PureWindowsPath
from typing import Any

from ..path_bounds import _key as _path_key
from ..platform_layer import fd as _fd_platform
from . import artifact_types, beneath_io, fact_vocab, hookkit, toolsandbox_host
from .declarative import _decoy_tag, _read_fasta, decoy_rule, is_decoy
from .hookkit import SPECTRUM_COUNT_RE, count_mz_spectra, fasta_has_decoys_stream, toppic_tsv_read
from .result_checks.l4 import apply_l4_facts_for_run, merge_l4_facts as merge_l4_facts


def _open_fact(
    path: Path, mode: str = "r", *, errors: str = "replace",
    encoding: str | None = "utf-8", input_only: bool = False,
):
    return toolsandbox_host.open_host_fact_file(
        path, mode=mode, encoding=encoding, errors=errors, input_only=input_only,
    )


def _stat_fact(path: Path, *, input_only: bool = False) -> os.stat_result:
    return toolsandbox_host.stat_host_fact_file(path, input_only=input_only)


def _fd_path(fh: Any) -> Path:
    if sys.platform.startswith("linux"):
        return Path(f"/proc/self/fd/{fh.fileno()}")
    return _fd_platform.fd_real_path(fh.fileno())


def _read_via_fd(path: Path, fn: Callable[..., Any], *args: Any, input_only: bool = False) -> Any:
    with _open_fact(path, input_only=input_only) as fh:
        return fn(_fd_path(fh), *args)

#: Facts format version, written at the top of facts.json. Absent = v1. v2 adds
#: ``coverage`` / ``basis`` / ``source`` to every counted fact and never removes or
#: re-defines a v1 key (the one exception, ``ions.count`` over several
#: experiments, is declared where it is computed).
SCHEMA = 2

# Filtering context travels with a count through batch and completion summaries.
COUNT_CONTEXT = ("level", "scope", "q_threshold", "fdr", "cutoff", "count_unit", "column", "protein_key",
                 "table_level")


def count_summary(name: str, fact: dict) -> dict:
    keys = ("count", "rows", "target_at_q", "decoy_at_q", "proteins", "distinct_proteins",
            "in_all_reports", "in_all_samples", "nonzero", "file", "per_file", "source", "basis", "method",
            *COUNT_CONTEXT)
    result = {k: fact[k] for k in keys if k in fact}
    if "target_at_q" in fact or "scope" in fact:
        result.setdefault("level", name.removesuffix("_fdr"))
    return result


def _ic_tsv_read(path: Path) -> tuple[int, set[str]]:
    """(rows, ProteinName set) in an IC ``_Ic*.tsv`` table; rows as its callback counts them."""
    rows = 0
    proteins: set[str] = set()
    with _open_fact(path) as fh:
        header = fh.readline().rstrip("\n").split("\t")
        pi = header.index("ProteinName") if "ProteinName" in header else None
        for line in fh:
            rows += 1
            parts = line.rstrip("\n").split("\t")
            if pi is not None and pi < len(parts) and parts[pi]:
                proteins.add(parts[pi])
    return rows, proteins


def _ic_tsv_counts(path: Path) -> tuple[int, int]:
    """(rows, unique ProteinName) in an IC ``_Ic*.tsv`` table."""
    rows, proteins = _ic_tsv_read(path)
    return rows, len(proteins)


_PARSERS: dict[str, Callable[[Path], tuple[int, set[str]]]] = {
    "toppic_tsv": partial(_read_via_fd, fn=toppic_tsv_read), "ic_tsv": _ic_tsv_read}


@lru_cache(maxsize=1)
def _types() -> dict[str, artifact_types.ArtifactType]:
    return artifact_types.load()


def _decoy_prefix(params: dict) -> str:
    return str(params.get("decoy_prefix") or params.get("decoy_tag") or "rev_")


def _matches(path: str, pattern: str) -> bool:
    """fnmatch on the path's last N components, N being the pattern's own."""
    depth = pattern.count("/") + 1
    parts = PureWindowsPath(path).parts if "\\" in path else Path(path).parts
    return fnmatch.fnmatch("/".join(parts[-depth:]), pattern)


def _identity(path: Path) -> tuple:
    """Which file a path is: ``(st_dev, st_ino)``, so a hard link or a symlink listed twice is
    one file. Without a usable inode (some Windows volumes) the path itself, compared the
    way the rest of the product compares paths. Not a hash: two *different* samples that
    happen to hold the same bytes must stay two."""
    try:
        st = _stat_fact(path)
        if st.st_ino:
            return ("inode", st.st_dev, st.st_ino)
    except (OSError, toolsandbox_host.ProgramLocationRefused):
        pass
    return ("path", _path_key(Path(os.path.realpath(path))))


def _collect(spec: Any, output_files: tuple[str, ...], want: str | list[str],
             pattern: str | None = None) -> tuple[list[tuple[Path, str]], list[dict]]:
    """Every output file whose declared type satisfies `want` (and matches `pattern`), as
    ``[(path, role)]`` with duplicates removed, and what was removed.

    `want` is one type id or several — a converter can write both mzML and mzXML,
    and one fact counts the spectra in whichever it produced. The role is the
    declared output pattern the file matched first (``*_toppic_prsm.tsv`` and
    ``*_toppic_prsm_single.tsv`` are two roles of one type). A file is a duplicate of an
    earlier one with the same identity and role.
    """
    wants = (want,) if isinstance(want, str) else tuple(want)
    kept: list[tuple[Path, str]] = []
    dropped: list[dict] = []
    seen: dict[tuple, str] = {}
    for f in output_files:
        if pattern is not None and not _matches(f, pattern):
            continue
        decl = next((o for o in spec.outputs if _matches(f, o.pattern)), None)
        if decl is None or not any(artifact_types.satisfies(decl.type, w) for w in wants):
            continue
        ident = _identity(Path(f))
        if (ident, decl.pattern) in seen:
            dropped.append({"path": f, "same_as": seen[(ident, decl.pattern)], "by": ident[0]})
            continue
        seen[(ident, decl.pattern)] = f
        kept.append((Path(f), decl.pattern))
    return kept, dropped


def _outputs_of(spec: Any, output_files: tuple[str, ...], want: str | list[str],
                pattern: str | None = None) -> list[Path]:
    """The paths of `_collect`."""
    return [p for p, _ in _collect(spec, output_files, want, pattern)[0]]


def _coverage(considered: int, read: int, *, rows: int | None = None,
              skipped: list[dict] | None = None, mode: str = "stream",
              cap: int | None = None, why: str | None = None) -> dict:
    """What a fact read: files matched (after de-duplication) and read, rows streamed, and
    whether that is all of it. ``why`` names the reason when it is not."""
    skipped = skipped or []
    complete = not skipped and why is None
    cov: dict[str, Any] = {
        "files_considered": considered, "files_read": read, "rows_read": rows,
        "rows_total": rows if complete else None, "complete": complete, "cap": cap,
        "why": None if complete else (why or skipped[0]["why"]), "mode": mode}
    if skipped:
        cov["skipped"] = skipped
    return cov


def _read_each(items: list[tuple[Path, str]], read: Callable[[Path], Any]
               ) -> tuple[list[tuple[Path, str, Any]], list[dict]]:
    """Run `read` on every file. One unreadable file is skipped and reported (it must not
    take the others' numbers with it); when none could be read the first error is raised."""
    done: list[tuple[Path, str, Any]] = []
    skipped: list[dict] = []
    first: Exception | None = None
    for path, role in items:
        try:
            done.append((path, role, read(path)))
        except (OSError, ValueError, toolsandbox_host.ProgramLocationRefused) as exc:
            skipped.append({"path": str(path), "why": f"unreadable:{type(exc).__name__}"})
            first = first or exc
    if not done and first is not None:
        raise first
    return done, skipped


def _with_dedupe(fact: dict, dropped: list[dict]) -> dict:
    if dropped:
        fact["dedupe"] = {"dropped": dropped}
    return fact


def _first_output(spec: Any, output_files: tuple[str, ...], want: str,
                  pattern: str | None = None) -> Path | None:
    """The first output file whose declared type satisfies `want` (and matches `pattern`)."""
    found = _outputs_of(spec, output_files, want, pattern)
    return found[0] if found else None


def _q_threshold(spec: Any, conf: dict, params: dict) -> float:
    """The q-value cut a ``psm`` fact counts at: the one the run used.

    ``fdr_param`` names the param that held it (e.g. ``test_fdr``); the run's value wins,
    then the tool's declared default. ``q_threshold`` is only the last resort, for a tool with no
    such param or a value that is not a number (e.g. a run setting a non-default --testFDR).
    """
    fallback = float(conf.get("q_threshold", 0.01))
    name = conf.get("fdr_param")
    if not name:
        return fallback
    value = params.get(name)
    if value is None and name in (spec.param_defs or {}):
        value = spec.param_defs[name].default
    try:
        value = float(value)
    except (TypeError, ValueError):
        return fallback
    return value if 0.0 < value <= 1.0 else fallback


def _psm(spec: Any, output_files: tuple[str, ...], conf: dict, params: dict) -> dict | None:
    """Targets within q of the PSM table(s), streamed: every row counts, no row cap.

    Decoys are told apart only by what the configuration declares (``decoy:`` — see
    declarative.decoy_rule). With no decoy rows in the product (``by: none``) or no
    declaration, the numbers that need them (``target`` / ``decoy`` / ``fdr_estimate``)
    are not given and ``decoy_status`` says why. Several matching files are summed;
    one that cannot be read is skipped and named in ``coverage``.
    """
    items, dropped = _collect(spec, output_files, conf["output_type"], conf.get("pattern"))
    if not items:
        return None
    rule = decoy_rule(conf, params)
    counting = rule is not None and rule.by != "none"
    q_col = conf["q_column"]
    threshold = _q_threshold(spec, conf, params)

    def read(path: Path) -> dict:
        with _open_fact(path, errors="ignore") as fh:
            lines = (ln.rstrip("\n") for ln in fh)
            lines = (ln for ln in lines if ln)
            header = next(lines, "").split("\t")
            if header == [""]:
                raise ValueError(f"{path.name} is empty: no table header to read")
            if q_col not in header:
                raise ValueError(f"{path.name} has no q-value column {q_col!r}")
            qi = header.index(q_col)
            ci = -1
            if counting:
                if rule.column not in header:
                    raise ValueError(
                        f"{path.name} has no column {rule.column!r} to tell targets from decoys")
                ci = header.index(rule.column)
            t = dict.fromkeys(("rows", "target", "decoy", "target_at_q", "decoy_at_q",
                               "out_of_range"), 0)
            t["min_q"] = None
            for line in lines:
                r = line.split("\t")
                t["rows"] += 1
                decoy_row = counting and ci < len(r) and is_decoy(rule, r[ci])
                if counting and ci < len(r):
                    t["decoy"] += decoy_row
                    t["target"] += not decoy_row
                if qi >= len(r):
                    continue
                try:
                    q = float(r[qi])
                except ValueError:
                    continue
                if not 0.0 <= q <= 1.0:
                    t["out_of_range"] += 1
                elif t["min_q"] is None or q < t["min_q"]:
                    t["min_q"] = q
                if q <= threshold:
                    t["decoy_at_q" if decoy_row else "target_at_q"] += 1
        return t

    done, skipped = _read_each(items, read)
    tot = {k: sum(t[k] for _, _, t in done) for k in done[0][2] if k != "min_q"}
    mins = [t["min_q"] for _, _, t in done if t["min_q"] is not None]
    out: dict[str, Any] = {"file": str(done[0][0]), "rows": tot["rows"]}
    if counting:
        out["target"], out["decoy"] = tot["target"], tot["decoy"]
    out.update({"target_at_q": tot["target_at_q"], "q_threshold": threshold,
                "q_in_range": tot["out_of_range"] == 0})
    if mins:
        out["min_q"] = min(mins)
    if len(done) > 1:
        out["files"] = [str(p) for p, _, _ in done]
    if rule is None:
        out["decoy_status"] = "undeclared"
    elif rule.by == "none":
        out["decoy_status"] = "not_in_product"
    else:
        out["decoy_status"] = "present" if tot["decoy"] else "none_found"
        if rule.by == "prefix":
            out["decoy_tag_source"] = rule.tag_source
        if tot["decoy"] and tot["target_at_q"]:
            out["decoy_at_q"] = tot["decoy_at_q"]
            out["fdr_estimate"] = tot["decoy_at_q"] / tot["target_at_q"]
    out["basis"] = (
        f"表的数据行；q 取 {q_col} 列，阈值 {threshold:g}；rows 是表里全部数据行（未按 q 过滤），"
        "q 不超过阈值的目标行数是 target_at_q（q_in_range 只表示 q 值都在 0-1 内，不表示都过了阈值）；"
        + ("decoy 不在本产物内，只给目标行数，不给 FDR 估计" if rule is not None and rule.by == "none"
           else "未声明 decoy 判定方式，不区分目标与 decoy" if rule is None
           else f"decoy 按 {rule.column} 列（{'取值' if rule.by == 'column' else '蛋白标签'}）判定，"
                "FDR 估计 = q 内 decoy 行 / q 内目标行"))
    out["coverage"] = _coverage(len(items), len(done), rows=tot["rows"], skipped=skipped)
    return _with_dedupe(out, dropped)


def _toppic_cutoff(path: Path, level: str = "Spectrum") -> dict | None:
    """The cut a top-down search table says it applied at ``level`` (``Spectrum`` or ``Proteoform``),
    from its own preamble.

    The default is an E-value cut and only ``-t FDR`` with ``-d`` (decoy
    search) gives an FDR, so neither is assumed: the file is read. None when the
    preamble does not say.
    """
    kind = value = search = None
    with _open_fact(path) as fh:
        for raw in fh:
            if raw.startswith("Data file name\t"):
                break
            key, _, val = raw.partition(":")
            key, val = key.strip(), val.strip()
            if key == f"{level}-level cutoff type":
                kind = val.upper()
            elif key == f"{level}-level cutoff value":
                try:
                    value = float(val)
                except ValueError:
                    pass
            elif key == "Search type":
                search = val.upper()
    # A cut that is not a finite, non-negative number is no basis
    # for naming a scope: say nothing rather than a wrong basis.
    if value is not None and not (math.isfinite(value) and value >= 0):
        value = None
    if kind == "EVALUE" and value is not None:
        return {"scope": "evalue_cutoff", "evalue": value}
    # An FDR of 1 is 100% (nothing filtered) and 0 is no usable cut: neither is fdr_filtered.
    if kind == "FDR" and value is not None and 0 < value < 1 and search and "DECOY" in search:
        return {"scope": "fdr_filtered", "fdr": value}
    return None


def _identifications(spec: Any, output_files: tuple[str, ...], conf: dict, params: dict) -> dict | None:
    """Identification or proteoform counts summed over matching tables per ``pattern``."""
    items, dropped = _collect(spec, output_files, conf["output_type"], conf.get("pattern"))
    if not items:
        return None
    parser = _PARSERS[conf["parser"]]
    done, skipped = _read_each(items, parser)
    proteins: set[str] = set().union(*(ps for _, _, (_, ps) in done))
    count = sum(n for _, _, (n, _) in done)
    out: dict[str, Any] = {"file": str(done[0][0]), "count": count, "proteins": len(proteins)}
    if len(done) > 1:
        out["files"] = [str(p) for p, _, _ in done]
        out["per_file"] = {str(p): {"count": n, "proteins": len(ps)} for p, _, (n, ps) in done}
    if conf.get("cutoff_from_preamble"):
        level = str(conf.get("cutoff_level", "Spectrum"))
        cuts = [_toppic_cutoff(p, level) for p, _, _ in done]
        if all(c == cuts[0] for c in cuts):
            out.update(cuts[0] or {})
        else:
            out["scope"] = "mixed"
    out["basis"] = conf.get("basis") or "各匹配表的数据行数（不含表头与空行）；蛋白数为各表蛋白登录号的并集"
    out["coverage"] = _coverage(len(items), len(done), rows=count, skipped=skipped)
    return _with_dedupe(out, dropped)


def _spectra(spec: Any, output_files: tuple[str, ...], conf: dict,
             params: dict) -> dict | None:
    items, dropped = _collect(spec, output_files, conf["output_type"])
    if not items:
        return None

    def read(path: Path) -> int:
        with _open_fact(path) as fh:
            return sum(1 for line in fh if line.rstrip("\n") == "BEGIN IONS")

    done, skipped = _read_each(items, read)
    out: dict[str, Any] = {"file": str(done[0][0]), "count": sum(n for _, _, n in done)}
    if len(done) > 1:
        out["files"] = {str(p): n for p, _, n in done}
    out["basis"] = "谱图块（BEGIN IONS）数，各匹配文件求和"
    out["coverage"] = _coverage(len(items), len(done), skipped=skipped)
    return _with_dedupe(out, dropped)


def _features(spec: Any, output_files: tuple[str, ...], conf: dict,
              params: dict) -> dict | None:
    items, dropped = _collect(spec, output_files, conf["output_type"])
    if not items:
        return None

    def read(path: Path) -> int:
        with _open_fact(path) as fh:
            fh.readline()
            return sum(1 for line in fh if line.strip())

    done, skipped = _read_each(items, read)
    count = sum(n for _, _, n in done)
    out: dict[str, Any] = {"file": str(done[0][0]), "count": count}
    if len(done) > 1:
        out["files"] = {str(p): n for p, _, n in done}
    out["basis"] = "数据行（表头之后、不含空行），各匹配文件求和"
    out["coverage"] = _coverage(len(items), len(done), rows=count, skipped=skipped)
    return _with_dedupe(out, dropped)


_MZXML_SCAN_COUNT_RE = re.compile(
    r'<msRun\b[^>]*\bscanCount=["\'](?P<count>\d+)["\']', re.IGNORECASE)


def _mzml_spectra(spec: Any, output_files: tuple[str, ...], conf: dict,
                  params: dict) -> dict | None:
    """The spectra each declared mzML / mzXML output really holds.

    Not the header's ``spectrumList count=`` / ``msRun scanCount=``: that is
    written before the first spectrum, so a truncated converter output still
    claimed all 57,041. A closed indexedmzML is counted from its index (a few
    MB at the end, 0.06 s for 2.25 GB); an unclosed file is streamed
    (about 1.5 s for 1.2 GB) and listed under ``truncated`` with what its header
    declared. Per file and not only summed, because that is where the signal
    is: a DIA-Umpire tier with 0 spectra means the isolation scheme does not
    match the data, and the total hides it.
    """
    items, dropped = _collect(spec, output_files, conf["output_type"], conf.get("pattern"))
    if not items:
        return None
    per: dict[str, int] = {}
    truncated: dict[str, dict[str, int]] = {}
    for path, _ in items:
        with _open_fact(path, "rb", encoding=None) as fh:
            fdp = _fd_path(fh)
            if path.suffix.lower() == ".mzxml":
                count, closed = hookkit._count_tag(fdp, b"</scan>"), hookkit.mz_file_closed(fdp)
            else:
                count, closed = count_mz_spectra(fdp)
            per[str(path)] = count
            if not closed:
                fh.seek(0)
                head = fh.read(65536).decode("utf-8", errors="replace")
                m = SPECTRUM_COUNT_RE.search(head) or _MZXML_SCAN_COUNT_RE.search(head)
                truncated[str(path)] = {"declared": int(m.group("count")) if m else -1,
                                        "complete": count}
    fact: dict[str, Any] = {"files": per, "count": sum(per.values())}
    if truncated:
        fact["truncated"] = truncated
    fact["basis"] = "mzML / mzXML 实际含有的谱图数（不取文件头声明），逐文件列出"
    fact["coverage"] = _coverage(
        len(items), len(items), mode="stream" if truncated else "index",
        why="truncated_input" if truncated else None)
    return _with_dedupe(fact, dropped)


def _table_rows(spec: Any, output_files: tuple[str, ...], conf: dict,
                params: dict) -> dict | None:
    """Data rows in each declared table output, and their total.

    Blank lines do not count, as in ``declarative._read_table``; unlike it the
    rows are not held or capped, since only their number is kept. Two optional
    columns of the same walk: ``nonzero_column`` counts the rows whose value
    there reads as a number above zero (quantified PSMs), and
    ``columns`` counts how many of the named ``columns`` the headers carry
    (reporter channels — none of them means the run produced no
    quantification at all).

    Files of different declared roles are never mixed into one number silently:
    ``by_role`` (when configured) gives each role's total, and ``primary_role`` names the
    role whose total is ``count`` whenever such files exist (e.g. the combined table
    describes the same ions as the per-experiment tables, so adding them double-counts).
    """
    items, dropped = _collect(spec, output_files, conf["output_type"], conf.get("pattern"))
    if not items:
        return None
    wanted = set(conf.get("columns") or ())
    quant = conf.get("nonzero_column")

    def read(path: Path) -> tuple[int, int, set[str]]:
        nonzero = rows = 0
        with _open_fact(path) as fh:
            header = fh.readline().rstrip("\n").split("\t")
            seen = wanted.intersection(header)
            qi = header.index(quant) if quant in header else None
            for line in fh:
                line = line.rstrip("\n")
                if not line:
                    continue
                rows += 1
                if qi is None:
                    continue
                cells = line.split("\t")
                if qi < len(cells):
                    try:
                        nonzero += float(cells[qi] or 0) > 0
                    except ValueError:
                        pass
        return rows, nonzero, seen

    done, skipped = _read_each(items, read)
    per = {str(p): r[0] for p, _, r in done}
    seen: set[str] = set().union(*(r[2] for _, _, r in done))
    total = sum(per.values())
    fact: dict[str, Any] = {"files": per, "count": total}
    roles: dict[str, int] = {}
    for _, role, r in done:
        roles[role] = roles.get(role, 0) + r[0]
    if conf.get("by_role"):
        fact["by_role"] = roles
        primary = conf.get("primary_role")
        if primary in roles:
            fact["count"] = roles[primary]
    if quant:
        fact["nonzero"] = sum(r[1] for _, _, r in done)
    if wanted:
        fact["columns"] = len(seen)
    fact["basis"] = ("各匹配表的数据行（不含表头与空行）"
                     + (f"；count 取 {conf['primary_role']} 的行数，其余角色见 by_role，不相加"
                        if conf.get("primary_role") in roles and conf.get("by_role") else ""))
    fact["coverage"] = _coverage(len(items), len(done), rows=total, skipped=skipped)
    if conf.get("protein_reports") and len(done) > 1:
        fact.update(protein_report_counts(list(per)))
    return _with_dedupe(fact, dropped)


def _protein_values(lines: Iterable[str], key_column: int | None,
                    value_columns: list[int]) -> tuple[int, dict[str, list[bool]]]:
    """Read distinct protein keys and their positive values with one rule for all summaries."""
    rows = 0
    seen: dict[str, list[bool]] = {}
    for n, line in enumerate(lines):
        if not line.strip():
            continue
        rows += 1
        cells = line.rstrip("\r\n").split("\t")
        if key_column is not None and key_column >= len(cells):
            continue
        key = cells[key_column] if key_column is not None else f"\0row{n}"
        if not key:
            continue
        have = seen.setdefault(key, [False] * len(value_columns))
        for j, i in enumerate(value_columns):
            try:
                have[j] = have[j] or (i < len(cells) and float(cells[i] or 0) > 0)
            except ValueError:
                pass
    return rows, seen


def protein_report_counts(paths: list[str], *, positive_column: str | None = None) -> dict:
    """Counts from separate protein reports; identities are compared only with the same key column."""
    per_file: dict[str, dict] = {}
    identities: list[set[str]] = []
    key_columns: set[str] = set()
    for name in paths:
        with _open_fact(Path(name)) as fh:
            header = fh.readline().rstrip("\r\n").split("\t")
            key = next((k for k in ("Protein ID", "Protein") if k in header), None)
            ki = header.index(key) if key else None
            qi = header.index(positive_column) if positive_column in header else None
            rows, seen = _protein_values(fh, ki, [qi] if qi is not None else [])
            proteins = {key for key, have in seen.items() if not positive_column or any(have)}
        record: dict[str, Any] = {"count": rows, "protein_key": key}
        if ki is not None and (not positive_column or qi is not None):
            record["proteins"] = len(proteins)
            identities.append(proteins)
            key_columns.add(key)
        if positive_column:
            record["column"] = positive_column
            record["table_level"] = "sample"
        per_file[name] = record
    out: dict[str, Any] = {"per_file": per_file, "count_unit": "report_rows"}
    if positive_column:
        out.update(column=positive_column, table_level="sample")
    if len(identities) == len(paths) and len(key_columns) == 1:
        out.update(distinct_proteins=len(set.union(*identities)),
                   in_all_reports=len(set.intersection(*identities)),
                   protein_key=next(iter(key_columns)))
    out["basis"] = ("separate protein reports; count is data rows summed across reports; "
                    "distinct_proteins is the union and in_all_reports the intersection of "
                    "the stated protein key"
                    + (f" with {positive_column} > 0" if positive_column else ""))
    return out


_MISSING = {"", "NA", "nan", "NaN", "null", "None"}


def _channel_labels(annotation: str) -> dict[str, str]:
    """``{sample: channel}`` from a whitespace-separated ``<channel> <sample>`` file."""
    try:
        with _open_fact(Path(annotation), input_only=True) as fh:
            lines = fh.read().splitlines()
    except (OSError, toolsandbox_host.ProgramLocationRefused):
        return {}
    return {p[1]: p[0] for line in lines if len(p := line.split()) >= 2}


def _table_columns(spec: Any, output_files: tuple[str, ...], conf: dict,
                   params: dict) -> dict | None:
    """Non-missing cells per sample column of the quantified table(s), named by channel.

    The columns after ``after_column`` are the samples (TMT-Integrator writes
    ``ReferenceIntensity`` then one column per channel). The reader of a 16-column
    count mislabelled and miscopied it, so it is counted here and keyed
    ``"126 (sample_01)"`` when the run's annotation file maps the channels.

    One file: ``file``, ``rows``, ``nonmissing``. Several (one per plex): ``rows`` is their
    sum and ``nonmissing`` is only given per file in ``per_file`` — a channel means
    something different in each plex, so channel counts are never added across files.
    """
    items, dropped = _collect(spec, output_files, conf["output_type"], conf.get("pattern"))
    if not items:
        return None
    anchor = conf["after_column"]
    labels = _channel_labels(str(params.get("annotation_file") or "")) \
        if params.get("annotation_file") else {}

    def read(path: Path) -> tuple[int, dict[str, int]] | None:
        with _open_fact(path) as fh:
            header = fh.readline().rstrip("\n").split("\t")
            if anchor not in header:
                return None
            first = header.index(anchor) + 1
            counts = [0] * (len(header) - first)
            rows = 0
            for line in fh:
                line = line.rstrip("\n")
                if not line:
                    continue
                rows += 1
                cells = line.split("\t")
                for i in range(len(counts)):
                    if first + i < len(cells) and cells[first + i].strip() not in _MISSING:
                        counts[i] += 1
        return rows, {(f"{labels[h]} ({h})" if h in labels else h): n
                      for h, n in zip(header[first:], counts)}

    done, skipped = _read_each(items, read)
    skipped += [{"path": str(p), "why": f"missing_column:{anchor}"} for p, _, r in done if r is None]
    done = [d for d in done if d[2] is not None]
    if not done:
        return None
    # v1 keys are the first file's. Several files are normalisations of one table (TMT-Integrator
    # writes _MD, _GN and _None of the same proteins): adding their rows or channel counts would
    # triple them, so none is added; every file is listed in `per_file`.
    out: dict[str, Any] = {"file": str(done[0][0]), "rows": done[0][2][0],
                           "nonmissing": done[0][2][1]}
    if len(done) > 1:
        out["files"] = [str(p) for p, _, _ in done]
        out["per_file"] = {str(p): {"rows": r[0], "nonmissing": r[1]} for p, _, r in done}
    out["basis"] = "各通道列中非缺失单元格数；多个文件时顶层取第一个，逐文件见 per_file，不跨文件相加"
    out["coverage"] = _coverage(len(items), len(done), rows=sum(r[0] for _, _, r in done),
                                skipped=skipped)
    return _with_dedupe(out, dropped)


def _table_samples(spec: Any, output_files: tuple[str, ...], conf: dict,
                   params: dict) -> dict | None:
    """Proteins with a positive value per sample, and in every sample, in each protein table.

    A ``combined_protein.tsv`` has one ``<sample> <suffix>`` column per
    sample (0 = not quantified). The first of ``suffixes`` the header has is read, so
    MaxLFQ values are used when the run wrote them (``column`` says which).
    ``protein.tsv`` instead has one sample's ``Total Intensity`` column. These are
    the tables the upstream search already filtered: nothing is filtered here, no
    decoy / contaminant / probability rule. A protein is one distinct ``Protein ID``
    (``Protein`` when there is none); a repeated key counts once and has a value in a
    sample when any of its rows has. ``proteins`` counts those that have a value in at
    least one sample: an all-zero row is not a quantified protein. ``basis`` says so.
    """
    items, dropped = _collect(spec, output_files, conf["output_type"], conf.get("pattern"))
    if not items:
        return None

    def read(path: Path) -> dict | None:
        with _open_fact(path) as fh:
            header = fh.readline().rstrip("\n").split("\t")
            if path.name == "protein.tsv" and "Total Intensity" in header:
                table_level = "sample"
                suffix = "Total Intensity"
                cols = [(path.parent.name, header.index(suffix))]
            else:
                table_level = "combined"
                for suffix in conf["suffixes"]:
                    cols = [(h[:-len(suffix)], i) for i, h in enumerate(header)
                            if h.endswith(suffix) and not (suffix == " Intensity" and h.endswith(" MaxLFQ Intensity"))]
                    if cols:
                        break
                else:
                    return None
            key_col = next((header.index(k) for k in ("Protein ID", "Protein") if k in header), None)
            rows, seen = _protein_values(fh, key_col, [i for _, i in cols])
        quantified = [v for v in seen.values() if any(v)]
        result = {"column": suffix.strip(), "proteins": len(quantified), "rows": rows,
                "nonzero": {name: sum(v[j] for v in quantified) for j, (name, _) in enumerate(cols)},
                "in_all_samples": sum(all(v) for v in quantified),
                "table_level": table_level}
        if path.name == "protein.tsv":
            result["protein_key"] = header[key_col] if key_col is not None else None
        return result

    done, skipped = _read_each(items, read)
    skipped += [{"path": str(p), "why": "missing_column:sample_suffix"} for p, _, r in done if r is None]
    done = [d for d in done if d[2] is not None]
    if not done:
        return None
    rows = sum(r.pop("rows") for _, _, r in done)
    primary = next((d for d in done if d[2]["table_level"] == "combined"), done[0])
    basis = (f"distinct proteins of the upstream-filtered {primary[2]['table_level']} table, "
             "an all-zero row not counted, a repeated protein key counted once")
    out = {"file": str(primary[0]), **primary[2], "basis": basis}
    if len(done) > 1:
        out["files"] = [str(p) for p, _, _ in done]
        out["per_file"] = {str(p): r for p, _, r in done}
        out["basis"] = basis + "; combined tables take priority; every table is separate in per_file"
    if all(p.name == "protein.tsv" for p, _, _ in done):
        reports = protein_report_counts([str(p) for p, _, _ in done], positive_column="Total Intensity")
        out.update({k: v for k, v in reports.items() if k != "per_file"})
        out["per_file"] = {str(p): r for p, _, r in done}
    out["coverage"] = _coverage(len(items), len(done), rows=rows, skipped=skipped)
    return _with_dedupe(out, dropped)


_MS_SCAN_CHUNK = 1 << 20
_MZML_LEVEL_TAG_RE = re.compile(r"<cvParam\b[^>]*>")
# XML attributes: either quote, any whitespace around "=".
_MS_LEVEL_NAME_RE = re.compile(r"""\bname\s*=\s*(["'])ms level\1|\baccession\s*=\s*(["'])MS:1000511\2""")


def count_ms_scans(path: Path, level: int) -> int:
    """Spectra of one MS level in an mzML / mzXML, streamed (a scan's level is
    its ``ms level`` cvParam / ``msLevel`` attribute)."""
    xml = path.suffix.lower() == ".mzxml"
    tag_re = re.compile(r"<scan\b[^>]*>") if xml else _MZML_LEVEL_TAG_RE
    value_re = re.compile(rf"""\bvalue\s*=\s*(["']){level}\1""")
    xml_level_re = re.compile(rf"""<scan\b[^>]*\bmsLevel\s*=\s*(["']){level}\1""")
    n = 0
    carry = ""
    with _open_fact(path) as fh:
        while True:
            chunk = fh.read(_MS_SCAN_CHUNK)
            buf = carry + chunk
            end = len(buf) if not chunk else buf.rfind(">") + 1   # only whole tags
            for m in tag_re.finditer(buf, 0, end):
                tag = m.group(0)
                if xml:
                    n += xml_level_re.match(tag) is not None
                else:
                    n += bool(_MS_LEVEL_NAME_RE.search(tag) and value_re.search(tag))
            carry = buf[end:]
            if not chunk:
                return n


def _count_ms2(path: Path) -> int:
    """MS2 spectra in an mzML / mzXML, streamed (a scan is MS2 by its ``ms level`` of 2)."""
    return count_ms_scans(path, 2)


#: msfragger data_type: 1 = DIA, 2 = gas-phase-fractionation DIA (0 and 3 are DDA).
_DIA_DATA_TYPES = (1, 2)


def _count_msalign(path: Path) -> int:
    with _open_fact(path) as fh:
        return sum(1 for line in fh if line.rstrip("\n") == "BEGIN IONS")


def _input_spectra(input_paths: tuple[str, ...], params: dict | None = None) -> dict | None:
    """MS2 spectra in the mzML / mzXML / MS2 msalign a search was handed: the
    denominator of its hit count.

    Only MS2 are counted — they are what a search matches. Counting every scan
    would add the MS1 survey scans and push the identification rate down.
    """
    per: dict[str, int] = {}
    for p in input_paths:
        low = p.lower()
        if low.endswith((".mzml", ".mzxml")) and Path(p).is_file():
            per[p] = _count_ms2(Path(p))
        elif low.endswith(".msalign") and Path(p).is_file():
            per[p] = _count_msalign(Path(p))
    if not per:
        return None
    out: dict[str, Any] = {"files": per, "count": sum(per.values()), "ms_level": 2}
    if (params or {}).get("data_type") in _DIA_DATA_TYPES:
        out["dia"] = True       # a window's spectra give several PSMs: no per-spectrum rate
    return out


def _xml_tag(spec: Any, output_files: tuple[str, ...], conf: dict, params: dict) -> dict | None:
    """Occurrences of one opening tag in each declared XML output, and their total.

    `<spectrum_query` counts the PSMs in a pepXML and `<protein ` — trailing
    space, so `<protein_summary>` and `<protein_group>` stay out — the entries
    in a protXML: the very strings the retired validate_output callbacks
    counted (C11). Every matching output is counted, not just the first: a DIA
    search reports its ranks as separate pepXMLs and the PSM total is their sum.
    """
    items, dropped = _collect(spec, output_files, conf["output_type"], conf.get("pattern"))
    if not items:
        return None
    needle = conf["tag"]

    def read(path: Path) -> int:
        with _open_fact(path) as fh:
            return sum(line.count(needle) for line in fh)

    done, skipped = _read_each(items, read)
    per = {str(p): n for p, _, n in done}
    return _with_dedupe({
        "files": per, "count": sum(per.values()),
        "basis": f"各匹配 XML 输出中 {needle.strip()!r} 标签出现次数之和",
        "coverage": _coverage(len(items), len(done), skipped=skipped)}, dropped)


def _fasta(spec: Any, output_files: tuple[str, ...], conf: dict, params: dict) -> dict | None:
    """Records / targets / decoys in the declared FASTA output.

    Reuses declarative's reader and tag resolution rather than parsing again, so
    these numbers mean exactly what the retired `fasta.*` checks meant. Counting
    only: no tag, or no decoys, is a number — never a verdict.
    """
    path = _first_output(spec, output_files, conf["output_type"])
    if path is None:
        return None
    tag, suffix = _decoy_tag(conf, params)
    order, _ = _read_via_fd(path, _read_fasta)
    decoys = sum(1 for a in order
                 if (a.endswith(tag) if suffix else a.startswith(tag))) if tag else 0
    return {"file": str(path), "records": len(order), "target": len(order) - decoys,
            "decoy": decoys, "decoy_tag": tag,
            "decoy_position": "suffix" if suffix else "prefix",
            "basis": "FASTA 记录数；decoy 按声明的标签与位置判定",
            "coverage": _coverage(1, 1)}


def _fasta_glance(path: Path) -> dict:
    """Records and the first three headers: lets the reader see what the library
    is (a header without a species tag, a different organism) beside the counts.
    Streams, so a large library costs a read and no memory; an unreadable file
    adds nothing rather than failing the fact."""
    records, heads = 0, []
    try:
        with _open_fact(path, input_only=True) as fh:
            for line in fh:
                if line.startswith(">"):
                    records += 1
                    if len(heads) < 3:
                        heads.append(line[1:].strip()[:80])
    except (OSError, toolsandbox_host.ProgramLocationRefused):
        return {}
    return {"records": records, "header_examples": heads}


def _input_decoy_info(path: Path, prefix: str) -> dict[str, Any] | None:
    try:
        if not stat.S_ISREG(_stat_fact(path, input_only=True).st_mode):
            return None
        with _open_fact(path, "rb", encoding=None, errors=None, input_only=True) as fh:
            has_dec = fasta_has_decoys_stream(fh, prefix)
    except (OSError, toolsandbox_host.ProgramLocationRefused):
        return None
    return {"file": str(path), "has_decoys": has_dec, "decoy_prefix": prefix, **_fasta_glance(path)}


def _database(spec: Any, input_paths: tuple[str, ...], params: dict) -> dict | None:
    prefix = _decoy_prefix(params)
    for slot in spec.inputs:
        if not artifact_types.satisfies(slot.type, "fasta"):
            continue
        exts = _types()[slot.type].extensions
        for p in input_paths:
            if p.lower().endswith(exts) and (info := _input_decoy_info(Path(p), prefix)) is not None:
                return info
        if (slot.as_ and slot.as_.startswith("param:")
                and (p := params.get(slot.as_.removeprefix("param:")))
                and (info := _input_decoy_info(Path(str(p)), prefix))):
            return info
    return None


def _header_changes(src: Path, out: Path) -> dict | None:
    """How many of the input library's header lines the output FASTA carries unchanged.

    Records are matched by accession (the first word of the header). A step that merges in
    another library (contaminants) can keep a record under its own header text; the sequence
    is not compared, only what the header says. ``rewritten``: same accession, other text;
    ``missing``: the accession is not in the output at all."""
    def heads(path: Path, *, is_input: bool) -> dict[str, str]:
        out: dict[str, str] = {}
        with _open_fact(path, errors="ignore", input_only=is_input) as fh:
            for line in fh:
                if line.startswith(">"):
                    h = line[1:].strip()
                    out.setdefault(h.split()[0] if h else "", h)
        return out

    try:
        before, after = heads(src, is_input=True), heads(out, is_input=False)
    except (OSError, toolsandbox_host.ProgramLocationRefused):
        return None
    changed = [(h, after[a]) for a, h in before.items() if a in after and after[a] != h]
    missing = sum(1 for a in before if a not in after)
    return {"input_records": len(before), "verbatim": len(before) - len(changed) - missing,
            "rewritten": len(changed), "missing": missing,
            "examples": [{"before": b[:120], "after": a[:120]} for b, a in changed[:3]],
            "basis": "输入库每条记录按登录号（标题第一个词）在输出库中比对标题全文"}


def _spectra_vs_input(spectra: dict, source: dict) -> dict | None:
    n_in, n_out = source.get("count"), spectra.get("count")
    if not isinstance(n_in, int) or not isinstance(n_out, int):
        return None
    return {"input": n_in, "output": n_out, "without_output": max(n_in - n_out, 0),
            "basis": "输入 mzML 中 MS2 谱图数与输出 *_ms2.msalign 的谱图块数之差"}


def _file_stats(spec: Any, output_files: tuple[str, ...], conf: dict, params: dict) -> dict | None:
    """File count and byte sizes for opaque binary outputs (no inner record parsing)."""
    items, dropped = _collect(spec, output_files, conf["output_type"], conf.get("pattern"))
    if not items:
        return None
    done, skipped = _read_each(items, lambda path: _stat_fact(path).st_size)
    per = {str(p): size for p, _, size in done}
    return _with_dedupe({"files": per, "count": len(per), "total_bytes": sum(per.values()),
                         "basis": "各匹配二进制输出文件数与字节大小（容器内部不解析）",
                         "coverage": _coverage(len(items), len(done), skipped=skipped, mode="index")}, dropped)

# Extractor per fact kind (configured name is kind unless `kind:` overrides it).
_EXTRACTORS: dict[str, Callable[..., dict | None]] = {
    "psm": _psm, "identifications": _identifications, "proteoforms": _identifications,
    "spectra": _spectra, "features": _features, "fasta": _fasta, "mzml_spectra": _mzml_spectra,
    "table_rows": _table_rows, "xml_tag": _xml_tag, "file_stats": _file_stats,
    "table_columns": _table_columns, "table_samples": _table_samples,
}
if frozenset(_EXTRACTORS) != fact_vocab.OUTPUT_FACT_KINDS:
    raise RuntimeError(f"_EXTRACTORS != fact_vocab.OUTPUT_FACT_KINDS: {sorted(_EXTRACTORS)}")

_DEFAULT_BASIS = {
    "database": "输入的 FASTA：记录数与前 3 个标题；是否含 decoy 看文件首尾",
    "input_spectra": "输入 mzML / mzXML / msalign 中 MS2 谱图数，逐文件求和",
}


def _source_files(value: dict) -> list[dict]:
    """The files a fact says it read, with the size and mtime they had when read, so a reader
    can tell later whether the fact has gone stale. No hash: the run's manifest has those."""
    names: list[str] = []
    for key in ("file", "files"):
        v = value.get(key)
        names += [v] if isinstance(v, str) else list(v or ())
    out = []
    for name in dict.fromkeys(names):
        try:
            st = _stat_fact(Path(name))
            out.append({"path": name, "size": st.st_size, "mtime_ns": st.st_mtime_ns})
        except (OSError, toolsandbox_host.ProgramLocationRefused):
            out.append({"path": name})
    return out


def _stamp(value: dict | None, kind: str, conf: dict, run_id: str | None) -> dict | None:
    """Give one fact the v2 fields an extractor did not set: ``coverage`` (``mode: unknown``
    — which the guard test refuses for any in-tree extractor), ``basis`` (the configured one,
    else the extractor's) and ``source`` (the files read; the run's manifest by reference)."""
    if value is None:
        return None
    if "coverage" not in value:
        n = len(value.get("files") or ()) if kind == "input_spectra" else 1 if kind == "database" else 0
        value["coverage"] = (_coverage(n, n) if n
                             else {"complete": None, "mode": "unknown"})
    if conf.get("basis"):
        value["basis"] = conf["basis"]
    elif "basis" not in value and kind in _DEFAULT_BASIS:
        value["basis"] = _DEFAULT_BASIS[kind]
    manifest = None
    if run_id:
        from ..runtime import run_records
        manifest = f"{run_records.RUN_SUBDIR}/{run_records.manifest_name(run_id)}"
    value["source"] = {"run_id": run_id, "manifest": manifest, "files": _source_files(value)}
    return value


def _with_scope(extract: Callable[..., dict | None], spec: Any,
                output_files: tuple[str, ...], conf: dict, params: dict,
                run_id: str | None = None, kind: str = "") -> dict | None:
    """Run one extractor and stamp the configured filtering scope on its count.

    ``scope`` is carried through verbatim: ``all_hits`` (every hit the tool
    wrote, no FDR cut) or ``fdr_filtered`` (already cut at an FDR). With
    ``fdr_param`` — the name of the param holding the cut-off — the threshold
    in force rides along as ``fdr`` (the run's value, else the param default).
    With ``when_param`` the scope holds only while that param is on; otherwise
    ``else_scope`` is reported and no ``fdr``. Every fact also gets its v2
    ``coverage`` / ``basis`` / ``source`` (``_stamp``).
    """
    value = _stamp(extract(spec, output_files, conf, params), kind, conf, run_id)
    if value is not None and conf.get("method"):
        value["method"] = conf["method"]
    if value is not None and conf.get("scope"):
        gate = conf.get("when_param")
        if gate:
            on = params.get(gate)
            if on is None and gate in (spec.param_defs or {}):
                on = spec.param_defs[gate].default
            if not on:
                # The cut the scope names was not applied on this run (e.g.
                # philosopher filter runs without --prot): say so, no fdr.
                value["scope"] = conf["else_scope"]
                return value
        value["scope"] = conf["scope"]
        fdr_param = conf.get("fdr_param")
        if fdr_param:
            if "q_threshold" in value:
                # the cut the count was made at, as a number: never the raw param (a text or
                # out-of-range value would sit next to a q_threshold that fell back to the default)
                value["fdr"] = value["q_threshold"]
                return value
            fdr = params.get(fdr_param)
            if fdr is None and fdr_param in (spec.param_defs or {}):
                fdr = spec.param_defs[fdr_param].default
            if fdr is not None:
                value["fdr"] = fdr
    return value


#: A search that identified fewer than this share of the MS2 spectra it searched,
#: at its FDR, is flagged. Ordinary runs sit far above it (bottom-up DDA on a
#: matching library typically identifies 20-50 % of MS2 spectra, top-down
#: PrSM / deconvoluted MS2 a few to tens of percent), while a library of the
#: wrong species leaves almost nothing above the decoys (well under 1 %). 2 % is
#: deliberately low so that a poor but legitimate run is not called abnormal.
MIN_IDENTIFICATION_RATE = 0.02
#: Below this many searched spectra the rate is noise (a handful of scans), so
#: it is reported but never flagged.
MIN_SEARCHED_SPECTRA = 100

_LOW_RATE_TAIL = (
    "常见原因：蛋白库与样品物种不符、质量误差或酶切设置与数据不符、数据质量问题；"
    "建议先核对蛋白库来源。富集样品、开放搜索或 labile 修饰搜索的鉴定率本来偏低，"
    "可结合实验设计判断。回复里要把这一警示转告用户，不要只给一个 0。")


#: What ``identified`` counts; without this unit label callers can misread
#: spectrum matches as proteoforms, proteins, or peptides.
from topdown_agent.service.role_labels import search_label as _search_label

_RATE_UNIT = f"谱图匹配数（{_search_label()} 为 PrSM，其余为 PSM），不是蛋白形式数、蛋白数或肽段数"


def _numerator(f: dict) -> tuple[int, int, tuple[str, float | None]] | None:
    """(tier, identified, (cut kind, value)) of one step's cut count; lower tier wins."""
    psm = f.get("psm")
    if isinstance(psm, dict) and psm.get("scope") == "fdr_filtered" and "count" in psm:
        return 0, int(psm["count"]), ("fdr", psm.get("fdr"))
    for key in ("psm_fdr", "psm"):
        v = f.get(key)
        if isinstance(v, dict) and "target_at_q" in v:
            return 1, int(v["target_at_q"]), ("fdr", v.get("q_threshold"))
    ids = f.get("identifications")
    if isinstance(ids, dict) and "count" in ids:
        if ids.get("scope") == "fdr_filtered":
            return 2, int(ids["count"]), ("fdr", ids.get("fdr"))
        if ids.get("scope") == "evalue_cutoff":
            return 2, int(ids["count"]), ("evalue", ids.get("evalue"))
    return None


def _spectra_of(f: dict) -> int:
    return int((f.get("input_spectra") or {}).get("count") or 0)


def _sample_of(f: dict) -> str:
    files = (f.get("input_spectra") or {}).get("files") or {}
    return ", ".join(Path(p).stem for p in files)


def _cut_text(kind: str, value: float | None) -> str:
    if kind == "evalue":
        return f"E 值 ≤ {value:g} 截断下" if value is not None else "E 值截断下"
    return f"{value * 100:g}% FDR 下" if value is not None else "FDR 截断下"


def _ancestors(node: str, lineage: dict[str, list[str]]) -> set[str]:
    seen: set[str] = set()
    todo = list(lineage.get(node, ()))
    while todo:
        n = todo.pop()
        if n not in seen:
            seen.add(n)
            todo.extend(lineage.get(n, ()))
    return seen


def _pairs(counted: list, searching: list[dict],
           lineage: dict[str, list[str]]) -> list[tuple[str, int, int]]:
    """(sample, identified, searched) per sample, or [] when the pairing is not certain.

    A step that holds both numbers is its own pair. Otherwise a counting step is
    paired with the searching step it descends from in the run's DAG (``lineage``:
    node id -> parent node ids; each step's facts carry their ``_node``): the order
    of the steps says nothing about which sample is which, so no ancestry, no
    per-sample answer.
    """
    if all(_spectra_of(f) for f, _ in counted):
        return [(_sample_of(f), n[1], _spectra_of(f)) for f, n in counted]
    by_node = {f.get("_node"): f for f in searching if f.get("_node")}
    out, used = [], set()
    for f, n in counted:
        node = f.get("_node")
        mine = [by_node[a] for a in _ancestors(node, lineage) if a in by_node] if node else []
        if len(mine) != 1 or id(mine[0]) in used:
            return []
        used.add(id(mine[0]))
        out.append((_sample_of(mine[0]), n[1], _spectra_of(mine[0])))
    return out


def _rate_of(identified: int, searched: int) -> dict[str, Any]:
    rate = identified / searched
    return {"identified": identified, "searched": searched, "rate": round(rate, 4),
            "low": searched >= MIN_SEARCHED_SPECTRA and rate < MIN_IDENTIFICATION_RATE}


def identification_rate(steps: list[dict], lineage: dict[str, list[str]] | None = None) -> dict | None:
    """Identifications at the cut / MS2 spectra searched, over the facts of the
    steps of one run (one step for self-filtering search engines; search + filter steps for a
    pipeline). Only the best-placed kind of count is used, so a chain that
    reports the same PSMs twice (rescorer, then report filter) is not
    summed twice.

    Samples are judged one by one when the steps pair up (a step that has both
    numbers, or as many counting steps as searching steps, in order): one bad
    sample among good ones must not hide in the total. ``low`` is true when any
    of them is low; ``note`` names them. None without both a cut count and a
    denominator, for DIA (several PSMs per window spectrum), and for a rate
    above 1 (the numbers are not of the same kind).
    """
    if any((f.get("input_spectra") or {}).get("dia") for f in steps):
        return None
    nums = [(f, n) for f in steps if (n := _numerator(f)) is not None]
    if not nums or not sum(map(_spectra_of, steps)):
        return None
    best = min(n[0] for _, n in nums)
    counted = [(f, n) for f, n in nums if n[0] == best]
    kind, fdr_or_e = next(((n[2][0], n[2][1]) for _, n in counted if n[2][1] is not None),
                          counted[0][1][2])
    pairs = _pairs(counted, [f for f in steps if _spectra_of(f)], lineage or {})
    identified = sum(n[1] for _, n in counted)
    searched = sum(map(_spectra_of, steps))
    if identified > searched:
        return None
    out = _rate_of(identified, searched)
    out["basis"] = ("E 值截断下的谱图匹配数 / 搜索的 MS2 谱图数" if kind == "evalue"
                    else "FDR 下的谱图匹配数 / 搜索的 MS2 谱图数")
    out["unit"] = _RATE_UNIT
    out["fdr" if kind == "fdr" else "evalue"] = fdr_or_e
    cut = _cut_text(kind, fdr_or_e)
    if len(pairs) > 1:
        per = []
        for name, i, n in pairs:
            if n and i > n:
                return None
            if n:
                per.append({"sample": name, **_rate_of(i, n)})
        out["per_sample"] = per
        out["low"] = any(x["low"] for x in per)
        entries = [f"样品 {x['sample']}：{x['identified']} 个谱图匹配 / {x['searched']} 张 MS2 谱图，"
                   f"约 {x['rate'] * 100:.2f}%（{cut}）" for x in per if x["low"]]
    else:
        entries = [f"{identified} 个谱图匹配 / {searched} 张 MS2 谱图，约 {identified / searched * 100:.2f}%（{cut}）"]
    if out["low"]:
        out["note"] = "鉴定率异常低：" + "；".join(entries) + "。" + _LOW_RATE_TAIL
    return out


def _param_on(spec: Any, params: dict, name: str) -> bool:
    """The run's value of a switch param, else the tool's declared default."""
    value = params.get(name)
    if value is None and name in (spec.param_defs or {}):
        value = spec.param_defs[name].default
    return bool(value)


def _resolve_level(spec: Any, conf: dict, params: dict) -> dict | None:
    """The fact's conf under the run's output level, or None when the fact does not apply.

    ``only_if_param: [name, wanted]`` keeps the fact only when that switch equals ``wanted``;
    ``pattern_unless: [name, pattern]`` reads ``pattern`` instead while the switch is off.
    A rescorer without ``only_psms`` writes peptides to ``target_psms.tsv`` and its PSM-level
    table to another file, so one fact name reads a different file per level.
    """
    gate = conf.get("only_if_param")
    if gate and _param_on(spec, params, gate[0]) != bool(gate[1]):
        return None
    alt = conf.get("pattern_unless")
    if alt and not _param_on(spec, params, alt[0]):
        conf = {**conf, "pattern": alt[1]}
    return conf


FALLBACK_MAX_BYTES = 200 * 1024 * 1024
FALLBACK_TIME_BUDGET_SECONDS = 5.0
_FALLBACK_CHUNK_BYTES = 1 << 20
_XML_RECORD_TAGS: dict[str, str] = {
    "pepxml": "<search_hit",
    "protxml": "<protein",
    "mzid": "<SpectrumIdentificationItem",
}
_XML_QUERY_TAGS: dict[str, str] = {
    "pepxml": "<spectrum_query",
    "mzid": "<SpectrumIdentificationResult",
}
_SPECTRA_RECORD_TAGS: dict[str, str] = {
    "mzml": "<spectrum",
    "mzxml": "<scan",
}
_COMPRESSED_SUFFIXES: tuple[str, ...] = (
    ".gz", ".bgz", ".bz2", ".xz", ".zip", ".zst", ".lz4", ".7z",
)
_BINARY_MAGIC_PREFIXES: tuple[bytes, ...] = (
    b"\x1f\x8b",            # gzip / bgzip
    b"BZh",                 # bzip2
    b"\xfd7zXZ\x00",        # xz
    b"PK\x03\x04",          # zip
    b"PK\x05\x06",          # empty zip
    b"\x28\xb5\x2f\xfd",    # zstd
    b"\x04\x22\x4d\x18",    # lz4
    b"7z\xbc\xaf\x27\x1c",  # 7z
)
_XML_TAG_BOUNDARY_CHARS = " \t\r\n>/"


def _fallback_category(type_id: str, table: dict[str, artifact_types.ArtifactType]) -> tuple[str, str, str | None] | None:
    """Map an artifact type from packs/_formats/types.yaml to its generic record counter."""
    if not type_id:
        return None
    for parent_id, tag in _XML_RECORD_TAGS.items():
        if artifact_types.satisfies(type_id, parent_id):
            return ("needle", tag, _XML_QUERY_TAGS.get(parent_id))
    for parent_id, tag in _SPECTRA_RECORD_TAGS.items():
        if artifact_types.satisfies(type_id, parent_id):
            return ("needle", tag, None)
    if artifact_types.satisfies(type_id, "fasta"):
        return ("fasta", ">", None)
    t = table.get(type_id)
    parent = table.get(t.parent) if t and t.parent else None
    exts = tuple(t.extensions if t else ()) + tuple(parent.extensions if parent else ())
    if ".tsv" in exts or artifact_types.satisfies(type_id, "maxquant_txt") or type_id == "pin":
        return ("table", "", None)
    return None


def _is_compressed_or_binary(path: Path) -> bool:
    """Detect compressed containers or raw binary heads before text counting."""
    lower_name = path.name.lower()
    if any(lower_name.endswith(ext) for ext in _COMPRESSED_SUFFIXES):
        return True
    with _open_fact(path, "rb", encoding=None) as fh:
        head = fh.read(512)
    if b"\x00" in head:
        return True
    return any(head.startswith(magic) for magic in _BINARY_MAGIC_PREFIXES)


def _count_table_bounded(path: Path, deadline: float) -> tuple[int | None, str | None]:
    noncomment_nonempty = 0
    seen_tab_header = False
    tab_data_rows = 0
    with _open_fact(path, encoding="utf-8-sig", errors="strict") as fh:
        for idx, line in enumerate(fh, 1):
            if idx & 1023 == 0 and time.monotonic() > deadline:
                return None, "time_limit"
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            noncomment_nonempty += 1
            if seen_tab_header:
                tab_data_rows += 1
            elif "\t" in line:
                # First tab-delimited non-comment line is the header row; any earlier
                # tabless lines are free-text run parameter preambles.
                seen_tab_header = True
    if seen_tab_header:
        return tab_data_rows, None
    if noncomment_nonempty == 0:
        return 0, None
    # Single-column tables have no tab delimiters at all: subtract 1 header line.
    return max(noncomment_nonempty - 1, 0), None


def _count_needle_bounded(path: Path, needle: str, deadline: float) -> tuple[int | None, str | None]:
    n = 0
    needle_len = len(needle)
    carry = ""
    with _open_fact(path, encoding="utf-8-sig", errors="strict") as fh:
        while True:
            if time.monotonic() > deadline:
                return None, "time_limit"
            chunk = fh.read(_FALLBACK_CHUNK_BYTES)
            eof = chunk == ""
            buf = carry + chunk
            pos = 0
            while True:
                idx = buf.find(needle, pos)
                if idx < 0:
                    break
                after_idx = idx + needle_len
                if after_idx == len(buf):
                    if not eof:
                        # Keep `<Tag` in `carry` until next chunk reveals element boundary char.
                        break
                    pos = after_idx
                    continue
                if buf[after_idx] in _XML_TAG_BOUNDARY_CHARS:
                    n += 1
                pos = after_idx
            if eof:
                return n, None
            tail_start = max(pos, len(buf) - needle_len)
            carry = buf[tail_start:]


def _count_fasta_bounded(path: Path, deadline: float) -> tuple[int | None, str | None]:
    records = 0
    with _open_fact(path, encoding="utf-8-sig", errors="strict") as fh:
        for idx, line in enumerate(fh, 1):
            if idx & 1023 == 0 and time.monotonic() > deadline:
                return None, "time_limit"
            if line.startswith(">"):
                records += 1
    return records, None


def _fallback_safe_binary(path: Path) -> tuple[bool, str | None]:
    try:
        return _is_compressed_or_binary(path), None
    except (OSError, toolsandbox_host.ProgramLocationRefused) as exc:
        return False, f"unreadable:{type(exc).__name__}"


def _fallback_output_summary(spec: Any, output_files: tuple[str, ...],
                             run_id: str | None) -> dict[str, Any] | None:
    """Count records in declared structured artifacts when a tool defines no `facts:`."""
    declared = tuple(getattr(spec, "outputs", None) or ())
    if not declared or not output_files:
        return None
    table = _types()
    matched: list[tuple[Path, str, str, tuple[str, str, str | None], bool]] = []
    seen: set[tuple] = set()
    for raw in output_files:
        decl = next((o for o in declared if _matches(raw, o.pattern)), None)
        if decl is None:
            continue
        cat = _fallback_category(str(decl.type), table)
        if cat is None:
            continue
        path = Path(raw)
        key = (_identity(path), decl.pattern)
        if key in seen:
            continue
        seen.add(key)
        is_primary_required = bool(getattr(decl, "required", False)) and not bool(
            getattr(decl, "allow_empty", False)
        )
        matched.append((path, str(decl.type), str(decl.pattern), cat, is_primary_required))
    if not matched:
        return None

    deadline = time.monotonic() + FALLBACK_TIME_BUDGET_SECONDS
    entries: list[dict[str, Any]] = []
    source_files: list[dict[str, Any]] = []
    for path, type_id, _pat, (kind, arg, q_tag), is_required in matched:
        fail: dict[str, Any] = {"path": str(path), "type": type_id, "records": None,
                                "counted": False, "required": is_required}
        try:
            st = _stat_fact(path)
        except (OSError, toolsandbox_host.ProgramLocationRefused) as exc:
            entries.append({**fail, "uncounted_reason": f"unreadable:{type(exc).__name__}"})
            continue
        source_files.append({"path": str(path), "size": st.st_size, "mtime_ns": st.st_mtime_ns})
        is_bin, bin_err = _fallback_safe_binary(path)
        if is_bin or bin_err:
            entries.append({**fail, "uncounted_reason": bin_err or "binary_or_compressed"})
            continue
        if st.st_size > FALLBACK_MAX_BYTES:
            entries.append({**fail, "uncounted_reason": "size_limit", "size_bytes": st.st_size})
            continue
        if time.monotonic() > deadline:
            entries.append({**fail, "uncounted_reason": "time_limit"})
            continue
        queries: int | None = None
        try:
            if kind == "table":
                count, reason = _count_table_bounded(path, deadline)
            elif kind == "needle":
                count, reason = _count_needle_bounded(path, arg, deadline)
                if reason is None and q_tag:
                    queries, q_reason = _count_needle_bounded(path, q_tag, deadline)
                    if q_reason is not None:
                        queries = None
            else:
                count, reason = _count_fasta_bounded(path, deadline)
        except UnicodeDecodeError:
            entries.append({**fail, "uncounted_reason": "binary_or_compressed"})
            continue
        except (OSError, UnicodeError, toolsandbox_host.ProgramLocationRefused) as exc:
            entries.append({**fail, "uncounted_reason": f"unreadable:{type(exc).__name__}"})
            continue
        if reason is not None or count is None:
            entries.append({**fail, "uncounted_reason": reason or "time_limit"})
        else:
            entry: dict[str, Any] = {"path": str(path), "type": type_id, "records": count,
                                    "counted": True, "required": is_required}
            if queries is not None:
                entry["queries"] = queries
            entries.append(entry)

    counted_entries = [e for e in entries if e["counted"]]
    uncounted_files = [{"path": e["path"], "reason": e.get("uncounted_reason", "unknown")} for e in entries if not e["counted"]]
    zero_record_files = [e["path"] for e in counted_entries if e["records"] == 0 and e.get("required")]
    total_records = sum(e["records"] for e in counted_entries) if counted_entries else None
    has_zero, all_zero = bool(zero_record_files), (bool(counted_entries) and total_records == 0 and not uncounted_files)
    note_parts = ([f"artifact exists but has 0 records: {', '.join(Path(p).name for p in zero_record_files)}"]
                  if zero_record_files else [])
    alert_set = set(zero_record_files)
    if neutral := [e for e in counted_entries if e["path"] not in alert_set]:
        note_parts.append(", ".join(f"{Path(e['path']).name}: {e['records']} records" for e in neutral))
    if uncounted_files:
        note_parts.append(", ".join(f"{Path(u['path']).name} (not counted: {u['reason']})" for u in uncounted_files))
    manifest = None
    if run_id:
        from ..runtime import run_records
        manifest = f"{run_records.RUN_SUBDIR}/{run_records.manifest_name(run_id)}"
    skipped = [{"path": u["path"], "why": u["reason"]} for u in uncounted_files]
    return {
        "files": entries, "total_records": total_records, "zero_record_files": zero_record_files,
        "uncounted_files": uncounted_files, "has_zero_records": has_zero, "all_zero_records": all_zero,
        "status_note": "; ".join(note_parts),
        "basis": "按产物类型对未声明专门 facts 的结构化输出做通用记录条数统计",
        "coverage": _coverage(
            len(matched), len(counted_entries), rows=total_records, skipped=skipped,
            cap=FALLBACK_MAX_BYTES if any(u["reason"] == "size_limit" for u in uncounted_files) else None,
        ),
        "source": {"run_id": run_id, "manifest": manifest, "files": source_files},
    }


def _non_default_params(spec: Any, params: dict[str, Any]) -> dict | None:
    """The parameters the spec declares ``effect="result"`` whose value differs from the default.

    Facts only: which values the run used and what the tool's own default is; whether
    the difference is right is for the model to judge. ``None`` (no key at all) when the
    spec declares nothing, or every declared parameter is at its default, so a tool
    without declarations and a default run both read exactly as before.
    """
    defs = getattr(spec, "param_defs", None) or {}
    defs = defs.values() if isinstance(defs, dict) else defs
    items = []
    for pdef in defs:
        if getattr(pdef, "effect", "") != "result" or pdef.name not in params:
            continue
        value, default = params[pdef.name], pdef.default
        norm = lambda v: list(v) if isinstance(v, tuple) else v
        if norm(value) == norm(default):
            continue
        items.append({"name": pdef.name, "value": norm(value),
                      "default": norm(default) if default is not None else "engine default"})
    if not items:
        return None
    return {"params": items,
            "basis": "parameters the tool declares as affecting its results, whose value differs from the default"}


def _post_headers_and_spectra(facts: dict[str, Any]) -> None:
    fa, db = facts.get("fasta"), facts.get("database")
    if (isinstance(fa, dict) and isinstance(db, dict) and fa.get("file") and db.get("file")
            and Path(str(fa["file"])) != Path(str(db["file"]))
            and (changes := _header_changes(Path(str(db["file"])), Path(str(fa["file"])))) is not None):
        fa["input_headers"] = changes
    if (isinstance(sp := facts.get("spectra"), dict) and isinstance(src := facts.get("source_spectra"), dict)
            and (vs := _spectra_vs_input(sp, src)) is not None):
        sp["of_input_ms2"] = vs


def _compute_facts_body(spec: Any, output_files: tuple[str, ...], input_paths: tuple[str, ...],
                        params: dict[str, Any], run_id: str | None, log_file: Path | None) -> dict[str, Any]:
    facts: dict[str, Any] = {"schema": SCHEMA}
    errors: list[str] = []

    def attempt(name: str, compute: Callable[[], dict | None]) -> None:
        try:
            if (value := compute()) is not None:
                facts[name] = value
        except Exception as exc:  # a fact must never fail the run it describes
            errors.append(f"error:{type(exc).__name__}: {exc}")

    params, outputs = dict(params or {}), tuple(output_files)
    try:
        for name, conf in (spec.facts or {}).items():
            kind = str(conf.get("kind") or name)
            if kind == "input_spectra":
                attempt(name, lambda: _stamp(_input_spectra(tuple(input_paths), params),
                                             "input_spectra", dict(conf), run_id))
                continue
            if (resolved := _resolve_level(spec, dict(conf), params)) is None:
                continue
            if (extract := _EXTRACTORS.get(kind)) is None:
                errors.append(f"error:KeyError: no extractor for fact kind {kind!r}")
                continue
            attempt(name, partial(_with_scope, extract, spec, outputs, dict(resolved), params, run_id, kind))
        attempt("database", lambda: _stamp(_database(spec, tuple(input_paths), params), "database", {}, run_id))
        attempt("non_default_params", lambda: _non_default_params(spec, params))
    except Exception as exc:
        errors.append(f"error:{type(exc).__name__}: {exc}")
    attempt("_hdr", lambda: _post_headers_and_spectra(facts))
    attempt("identification_rate", lambda: identification_rate([facts]))
    if not (spec.facts or {}):
        attempt("output_summary", lambda: _fallback_output_summary(spec, outputs, run_id))
    errors.extend(apply_l4_facts_for_run(facts, spec, outputs, params, log_file)[1])
    facts["facts_status"] = errors[0] if errors else "ok"
    return facts


def compute_facts(spec: Any, *, output_files: tuple[str, ...], input_paths: tuple[str, ...],
                  params: dict[str, Any], run_id: str | None = None,
                  log_file: Path | None = None) -> dict[str, Any]:
    """The result facts for one run. Sync (reads files): call through asyncio.to_thread.

    ``run_id`` only fills each fact's ``source`` (which run's manifest lists the products read).
    """
    if toolsandbox_host._FACT_READ_SCOPE.get() is not None:
        return _compute_facts_body(spec, output_files, input_paths, params, run_id, log_file)
    ws_root = (params or {}).get("_workspace_root")
    with beneath_io.anchor_scope(ws_root):
        out_root = toolsandbox_host.infer_output_root(tuple(output_files), log_file)
    with toolsandbox_host.host_read_scope(output_root=out_root, workspace_root=ws_root):
        return _compute_facts_body(spec, output_files, input_paths, params, run_id, log_file)
