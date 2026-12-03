"""Adapters that are data, not code.

A customer integrating their own tool must not have to write Python — and,
more importantly, must not be ABLE to. A toolpack's ``hooks.py`` is executed by
the registry at import time (`toolpacks.py`) and again inside the service
process on every draft preview, so a customer-supplied one would run arbitrary
code before any gate has a chance to look at it. That is a property of the
delivery format, not of the customer's intent.

So a toolpack may instead declare a ``command:`` section and ship **no
executable file at all**. The callbacks are then built here, from data, by
platform code. The customer describes their tool; they never hand us a program.

Two consequences that shape the design:

* **Argv is assembled from typed pieces, never from a string.** There is no
  template interpolation into a shell, no expression evaluation, no filters —
  because every one of those is a way back to arbitrary execution. A flag is a
  flag, a path is a path, and the only thing a declaration can do is choose
  which of them appear.

* **Domain checks are named, not written.** `contract.checks` picks from the
  registry below. A customer can say "this output must contain decoys carrying
  the tag I asked for"; they cannot say "run this code to decide". That keeps
  the acceptance criterion — the thing the whole channel exists to protect —
  out of customer hands while still letting it be tool-specific.

What this deliberately does NOT cover: tools that need a rendered config file,
multi-stage invocations, or a writable staging dance (CrystalC, MaxQuant,
EasyPQP). Those stay platform-maintained Python. A declaration that cannot
express a tool should fail loudly at load, not silently approximate it.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
import contextvars
import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from topdown_agent.path_bounds import is_within


# How a parameter becomes argv. The style is a property of the tool family, and
# getting it wrong is a usage error the tool reports as a crash — OpenMS booleans
# are switches and `-only_decoy false` exits 6.
PARAM_STYLES = {
    # `-name value`; bool params are bare switches
    "openms": lambda flag, v: [flag] if isinstance(v, bool) else [flag, str(v)],
    # `--name value`; bool params are bare switches
    "gnu": lambda flag, v: [flag] if isinstance(v, bool) else [flag, str(v)],
    # `--name=value`; bool params are bare switches
    "equals": lambda flag, v: [flag] if isinstance(v, bool) else [f"{flag}={v}"],
}

_SAFE_NAME = re.compile(r"^[A-Za-z0-9_.:-]+$")


class DeclarationError(ValueError):
    """A `command:` section that cannot be honoured. Raised at load time."""


MAX_STATIC_ERRORS = 12
MAX_STATIC_ERROR_CHARS = 3600
_CLIP_MARKER = " ... [truncated]"


def bound_static_errors(
    errors: Sequence[str],
    *,
    max_errors: int = MAX_STATIC_ERRORS,
    max_chars: int = MAX_STATIC_ERROR_CHARS,
    base_overflow: int = 0,
) -> tuple[tuple[str, ...], int]:
    """Deduplicate *errors* and enforce count and total-character ceilings."""
    unique = list(dict.fromkeys(str(e) for e in errors if str(e).strip()))
    base_extra = max(0, int(base_overflow))
    if not unique:
        return (), base_extra
    if len(unique) == 1 and not base_extra:
        msg = unique[0]
        if len(msg) <= max_chars:
            return (msg,), 0
        budget = max(0, max_chars - len(_CLIP_MARKER))
        return (msg[:budget] + _CLIP_MARKER if budget else msg[:max_chars],), 0

    kept: list[str] = []
    used = 0
    for idx, msg in enumerate(unique):
        if len(kept) >= max_errors:
            break
        remaining = len(unique) - (idx + 1) + base_extra
        overflow_note = f"\n... (+{remaining} more error(s) omitted)" if remaining else ""
        sep = 1 if kept else 0
        projected = used + sep + len(msg) + len(overflow_note)
        if projected <= max_chars:
            kept.append(msg)
            used += sep + len(msg)
            continue
        if not kept:
            # Always keep at least one bounded diagnostic rather than returning empty.
            first_overflow = len(unique) - 1 + base_extra
            note = f"\n... (+{first_overflow} more error(s) omitted)" if first_overflow else ""
            room = max(0, max_chars - len(note) - len(_CLIP_MARKER))
            clipped = msg[:room] + _CLIP_MARKER if room else msg[: max(0, max_chars - len(note))]
            kept.append(clipped)
        break
    return tuple(kept), base_extra + max(0, len(unique) - len(kept))


def format_static_errors(
    errors: Sequence[str],
    *,
    overflow: int = 0,
    max_chars: int = MAX_STATIC_ERROR_CHARS,
) -> str:
    """Format bounded static errors into a single capped string."""
    if not errors:
        return ""
    body = errors[0] if len(errors) == 1 else "\n".join(errors)
    if overflow > 0:
        body = f"{body}\n... (+{overflow} more error(s) omitted)"
    if len(body) <= max_chars:
        return body
    room = max(0, max_chars - len(_CLIP_MARKER))
    return body[:room] + _CLIP_MARKER if room else body[:max_chars]


class MultiDeclarationError(DeclarationError):
    """Bounded aggregation of independent declaration or template errors."""

    def __init__(self, errors: Sequence[str]) -> None:
        kept, overflow = bound_static_errors(errors)
        self.errors: tuple[str, ...] = kept
        self.overflow: int = overflow
        super().__init__(format_static_errors(kept, overflow=overflow))


# ── names the platform writes under a directory it chose ──────────────────
#
# `config.filename`, `output.name` and a slot's `stage_as` are joined onto the
# run directory and written there. Nothing constrained them, so a pack could
# name `../../x` or `/home/u/.bashrc`, and the config was written by the service
# process itself — outside any sandbox, and during the preview, before the
# pack was approved. Checked twice: at load (a pack that says this never
# registers) and again where the file is written, after links are resolved.

_DRIVE = re.compile(r"^[A-Za-z]:")


def check_output_name(name: Any, what: str) -> str:
    """Refuse a name that could leave the directory it is joined onto.

    Separators are read the way either platform reads them, so a Windows
    spelling (`..\\x`, `C:x`, `\\\\host\\share`) is refused on Linux too: the
    same manifest is meant to load on both.
    """
    if not isinstance(name, str) or not name.strip():
        raise DeclarationError(f"{what} must be a non-empty relative path")
    if any(c in name for c in "\0\r\n"):
        raise DeclarationError(f"{what} {name!r} contains a NUL or a line break")
    parts = re.split(r"[\\/]", name)
    if (name[0] in "/\\" or _DRIVE.match(name) or ".." in parts
            or all(p in ("", ".") for p in parts)):
        raise DeclarationError(
            f"{what} {name!r} must be a relative path that stays inside the run "
            f"directory: no absolute path, drive letter, UNC path or `..`")
    return name


def contained_path(root: Path, name: str, what: str) -> Path:
    """`root / name`, refused when it resolves outside `root`.

    The textual check above cannot see a symbolic link or a junction already
    sitting in the directory (`out -> /etc`), so the joined path is resolved
    and compared. The unresolved path is returned: it is what the argv shows.
    """
    check_output_name(name, what)
    target = root / name
    try:
        target.resolve().relative_to(root.resolve())
    except ValueError:
        raise DeclarationError(
            f"{what} {name!r} resolves outside {root} (through a symbolic link "
            f"or junction)") from None
    return target


# ── output contract checkers ──────────────────────────────────────────────
#
# Every check is implemented HERE. A declaration selects one by id and supplies
# arguments; it can never supply behaviour. Each returns None when satisfied or
# a message explaining the violation in the terms a scientist would use.

def _read_fasta(path: Path) -> tuple[list[str], dict[str, str]]:
    order: list[str] = []
    recs: dict[str, str] = {}
    acc, buf = None, []
    with path.open("r", errors="ignore") as fh:
        for line in fh:
            if line.startswith(">"):
                if acc is not None:
                    recs[acc] = "".join(buf)
                acc = line[1:].split()[0] if len(line) > 1 else ""
                order.append(acc)
                buf = []
            else:
                buf.append(line.strip())
    if acc is not None:
        recs[acc] = "".join(buf)
    return order, recs


def _check_non_empty(path: Path, args: dict, params: dict) -> str | None:
    if path.stat().st_size == 0:
        return f"{path.name} is empty"
    return None


def _check_min_bytes(path: Path, args: dict, params: dict) -> str | None:
    want = int(args.get("bytes", 1))
    got = path.stat().st_size
    return None if got >= want else f"{path.name} is {got} bytes, expected at least {want}"


def _check_fasta_has_records(path: Path, args: dict, params: dict) -> str | None:
    order, recs = _read_fasta(path)
    if not order:
        return f"{path.name} holds no FASTA records"
    empty = [a for a, s in recs.items() if not s]
    if empty:
        return (f"{len(empty)} record(s) carry a header but no sequence "
                f"(e.g. {empty[0]!r}); a header-only database identifies nothing")
    return None


def _decoy_tag(args: dict, params: dict) -> tuple[str, bool]:
    tag = args.get("tag")
    if isinstance(tag, str) and tag.startswith("param:"):
        tag = params.get(tag[len("param:"):], "")
    pos = args.get("position", "prefix")
    if isinstance(pos, str) and pos.startswith("param:"):
        pos = params.get(pos[len("param:"):], "prefix")
    return str(tag or ""), str(pos) == "suffix"


_PROTEIN_SPLIT_RE = re.compile(r"[,;\s]+")


@dataclass(frozen=True)
class DecoyRule:
    """How one table tells decoy rows from target rows — declared, never guessed.

    ``by``: ``column`` (the cell is one of ``values``), ``prefix`` (every protein the
    cell names carries ``tag`` at the front, or the back with ``suffix``) or ``none``
    (the product holds no decoy rows). ``tag_source`` says where a prefix tag came
    from: ``declaration``, ``param`` (the run's decoy_prefix / decoy_tag) or ``default``.
    """
    by: str
    column: str = ""
    values: frozenset = frozenset()
    tag: str = ""
    suffix: bool = False
    tag_source: str = ""


def is_decoy(rule: DecoyRule, cell: str) -> bool:
    """The one decoy test. Not ``tag in cell``: a target called ``protein_rev_domain`` or
    ``sp|P1|rev_kinase_HUMAN`` holds the tag in the middle and is still a target."""
    if rule.by == "column":
        return cell in rule.values
    if rule.by == "prefix":
        ids = [x for x in _PROTEIN_SPLIT_RE.split(cell) if x]
        return bool(ids) and all((x.endswith(rule.tag) if rule.suffix else x.startswith(rule.tag))
                                 for x in ids)
    return False


def decoy_rule(conf: dict, params: dict) -> DecoyRule | None:
    """The decoy rule a fact configuration declares, or None when it declares none.

    ``decoy: {by: column|prefix|none, ...}`` is the declaration. A toolpack from before it
    existed declares the same thing with ``label_column`` (+ ``decoy_values``) or
    ``protein_column``; those are read as declarations. A prefix whose tag resolves to
    nothing falls back to the run's decoy_prefix / decoy_tag, then ``rev_``, and says so.
    """
    d = conf.get("decoy")
    if d is None:
        if conf.get("label_column"):
            d = {"by": "column", "column": conf["label_column"],
                 "values": conf.get("decoy_values")}
        elif conf.get("protein_column"):
            d = {"by": "prefix", "column": conf["protein_column"],
                 "tag": conf.get("tag"), "position": conf.get("position", "prefix")}
        else:
            return None
    if not isinstance(d, dict) or d.get("by") not in ("column", "prefix", "none"):
        raise ValueError(f"decoy declaration must be {{by: column|prefix|none, ...}}, got {d!r}")
    if d["by"] == "none":
        return DecoyRule("none")
    if d["by"] == "column":
        col = d.get("column")
        if not col:
            raise ValueError("decoy declaration by column names no column")
        return DecoyRule("column", column=str(col),
                         values=frozenset(str(v) for v in (d.get("values") or ["-1"])))
    tag, suffix = _decoy_tag(d, params)
    source = "declaration"
    if not tag:
        tag = str(params.get("decoy_prefix") or params.get("decoy_tag") or "")
        source = "param"
        if not tag:
            tag, source = "rev_", "default"
    return DecoyRule("prefix", column=str(d.get("column") or "proteins"), tag=tag,
                     suffix=suffix, tag_source=source)


def _check_fasta_decoys_present(path: Path, args: dict, params: dict) -> str | None:
    tag, suffix = _decoy_tag(args, params)
    if not tag:
        return None
    order, _ = _read_fasta(path)
    hit = sum(1 for a in order if (a.endswith(tag) if suffix else a.startswith(tag)))
    if hit == 0:
        return (f"{len(order)} record(s) but none carry the decoy tag {tag!r}. "
                f"A target-only database makes every downstream FDR estimate "
                f"silently wrong.")
    return None


def _check_fasta_decoy_composition(path: Path, args: dict, params: dict) -> str | None:
    """A decoy must be a rearrangement of its target's residues.

    Not a whole-sequence reversal: with peptide termini kept, a reversing tool
    reverses peptides between cleavage sites, so `decoy == target[::-1]` holds
    for none of them. Composition is the claim that is actually true, and it
    still rejects a copied, invented or truncated decoy.
    """
    tag, suffix = _decoy_tag(args, params)
    if not tag:
        return None
    order, recs = _read_fasta(path)
    paired = mismatched = identical = 0
    for acc in order:
        is_decoy = acc.endswith(tag) if suffix else acc.startswith(tag)
        if not is_decoy:
            continue
        base = acc[: -len(tag)] if suffix else acc[len(tag):]
        target = recs.get(base)
        if target is None:
            continue
        paired += 1
        if sorted(recs[acc]) != sorted(target):
            mismatched += 1
        elif recs[acc] == target:
            identical += 1
    if paired and mismatched:
        return (f"{mismatched}/{paired} decoy record(s) do not share their "
                f"target's amino-acid composition, which breaks the null model "
                f"the FDR estimate rests on")
    # One identical decoy is legitimate — reversing a palindrome or a
    # homopolymer returns the same string. All of them identical means no
    # transformation happened.
    if paired and identical == paired:
        return (f"all {paired} decoy record(s) are byte-identical to their "
                f"targets; no decoy transformation was applied")
    return None


def _check_fasta_targets_present(path: Path, args: dict, params: dict) -> str | None:
    """In combined mode the database must still hold the targets.

    Keeping this check ensures a declarative tool config cannot accept an
    artifact with targets stripped out. A decoy-only file searched as if it
    were combined finds nothing real, and the FDR computed from it is
    meaningless rather than merely wrong.
    """
    tag, suffix = _decoy_tag(args, params)
    only_decoy = args.get("only_decoy")
    if isinstance(only_decoy, str) and only_decoy.startswith("param:"):
        only_decoy = params.get(only_decoy[len("param:"):], False)
    if only_decoy or not tag:
        return None
    order, _ = _read_fasta(path)
    targets = sum(1 for a in order if not (a.endswith(tag) if suffix else a.startswith(tag)))
    if targets == 0:
        return ("combined mode was requested but the output holds decoys only; "
                "the target sequences are gone")
    return None


# ── delimited-table checks ────────────────────────────────────────────────
#
# A search engine's real contract lives in its PSM table, and "the file is
# non-empty" does not touch it: a table holding only a header passes that and
# identifies nothing (for example when spectra do not match the database).

TABLE_ROW_LIMIT = 200_000


def _read_table_meta(path: Path, limit: int = TABLE_ROW_LIMIT,
                     skip_lines: int = 0) -> tuple[list[str], list[list[str]], dict]:
    """Header row, data rows, and what was read: ``{rows_read, truncated, limit}``.

    ``truncated`` is true when the file holds lines beyond ``limit`` that were not
    read. The bound is not widened (a table's rows are held in memory); the caller
    is told, so a result drawn from a cut table can say so.

    ``skip_lines`` drops a preamble the tool writes above its header — Comet
    puts its version, the run name and the database path on line 1 and the
    column names on line 2. Read without it, the header becomes that preamble
    and every column lookup fails with "no such column", which reads like a
    format change rather than an off-by-one.
    """
    header: list[str] = []
    rows: list[list[str]] = []
    truncated = False
    with path.open("r", errors="ignore") as fh:
        for i, line in enumerate(fh):
            if i < skip_lines:
                continue
            if i > limit:
                truncated = True
                break
            line = line.rstrip("\n")
            if not line:
                continue
            cells = line.split("\t")
            if not header:
                header = cells
            else:
                rows.append(cells)
    return header, rows, {"rows_read": len(rows), "truncated": truncated, "limit": limit}


def _read_table(path: Path, limit: int = TABLE_ROW_LIMIT,
                skip_lines: int = 0) -> tuple[list[str], list[list[str]]]:
    """Header row, then data rows (see ``_read_table_meta``; same walk, same bound)."""
    header, rows, _ = _read_table_meta(path, limit, skip_lines)
    return header, rows


#: Where a check running under ``run_check`` leaves what it wants said beside a pass.
_CHECK_NOTES: contextvars.ContextVar[list[str] | None] = contextvars.ContextVar(
    "declarative_check_notes", default=None)


def _note_if_truncated(path: Path, meta: dict) -> None:
    sink = _CHECK_NOTES.get()
    if meta["truncated"] and sink is not None:
        sink.append(f"{path.name}: 只检查了前 {meta['limit']} 行")


def run_check(check_id: str, path: Path, args: dict, params: dict) -> tuple[str | None, list[str]]:
    """One check, as ``(failure or None, notes)``. A check that passed on a table it
    only read the head of says so in ``notes``; a failure is not softened by it."""
    sink: list[str] = []
    token = _CHECK_NOTES.set(sink)
    try:
        failure = CHECKS[check_id](path, args, params)
    finally:
        _CHECK_NOTES.reset(token)
    return failure, ([] if failure else sink)


def _check_table_has_columns(path: Path, args: dict, params: dict) -> str | None:
    want = [str(c) for c in (args.get("columns") or [])]
    if not want:
        return None
    header, _ = _read_table(path, skip_lines=int(args.get("skip_lines", 0)))
    missing = [c for c in want if c not in header]
    if missing:
        return (f"{path.name} is missing column(s) {missing}; downstream steps "
                f"read them by name, so their absence breaks the pipeline later "
                f"rather than here")
    return None


def _check_table_has_data_rows(path: Path, args: dict, params: dict) -> str | None:
    least = int(args.get("min", 1))
    header, rows, meta = _read_table_meta(path, skip_lines=int(args.get("skip_lines", 0)))
    _note_if_truncated(path, meta)
    if not header:
        return f"{path.name} has no header row"
    if len(rows) < least:
        return (f"{path.name} holds {len(rows)} data row(s), expected at least "
                f"{least}. A header with no rows is a completed run that "
                f"identified nothing — which is a result, but not a successful "
                f"search, and it must not pass as one")
    return None


def _check_table_values_in_range(path: Path, args: dict, params: dict) -> str | None:
    col = str(args.get("column", ""))
    lo, hi = args.get("min"), args.get("max")
    header, rows, meta = _read_table_meta(path, skip_lines=int(args.get("skip_lines", 0)))
    _note_if_truncated(path, meta)
    if col not in header:
        return f"{path.name} has no column {col!r} to range-check"
    idx = header.index(col)
    bad = 0
    for r in rows:
        if idx >= len(r):
            continue
        try:
            v = float(r[idx])
        except ValueError:
            continue
        if (lo is not None and v < float(lo)) or (hi is not None and v > float(hi)):
            bad += 1
    if bad:
        return (f"{bad} value(s) in column {col!r} fall outside [{lo}, {hi}]; "
                f"a q-value or probability outside its own range means the "
                f"statistics were not computed as declared")
    return None


def _check_psm_target_decoy_both_present(path: Path, args: dict, params: dict) -> str | None:
    """Both classes must appear, or the FDR estimate has nothing to stand on.

    Two conventions are in use and both are supported: a label column (Sage
    writes 1/-1) and a decoy tag inside the protein accession (most others).
    """
    header, rows, meta = _read_table_meta(path, skip_lines=int(args.get("skip_lines", 0)))
    _note_if_truncated(path, meta)
    if not rows:
        return None                      # emptiness is has_data_rows' business
    col = args.get("label_column")
    if col:
        if col not in header:
            return f"{path.name} has no label column {col!r}"
        idx = header.index(col)
        decoy_vals = {str(v) for v in (args.get("decoy_values") or ["-1"])}
        seen = {r[idx] for r in rows if idx < len(r)}
        if not (seen - decoy_vals):
            return f"{path.name} holds decoy hits only — no targets were scored"
        if not (seen & decoy_vals):
            return (f"{path.name} holds no decoy hit at all. Without decoys the "
                    f"reported FDR is not an estimate of anything; a q-value "
                    f"column that looks populated is then actively misleading")
        return None
    prot_col = str(args.get("protein_column", "proteins"))
    tag, _suffix = _decoy_tag(args, params)
    if prot_col not in header or not tag:
        return None
    idx = header.index(prot_col)
    rule = DecoyRule("prefix", column=prot_col, tag=tag, suffix=_suffix)
    decoys = sum(1 for r in rows if idx < len(r) and is_decoy(rule, r[idx]))
    if decoys == 0:
        return (f"{path.name} holds no protein accession carrying the decoy tag "
                f"{tag!r}; the FDR estimate has no null distribution")
    if decoys == len(rows):
        return f"{path.name} holds decoy hits only — no targets were scored"
    return None


def _check_psm_identifications_at_fdr(path: Path, args: dict, params: dict) -> str | None:
    """At least one target must survive the declared FDR threshold.

    This is not a calibrated threshold — 1% FDR is the field's own convention
    and the q-value is computed by the tool itself. A search that reports zero
    identifications at its declared FDR is a completed run, not a successful
    search, and every earlier check passes it: the table has columns, it has
    rows, both target and decoy labels appear, and every q-value sits inside
    [0, 1] (for instance when targets exist only above the q threshold).
    """
    q_col = str(args.get("q_column", "spectrum_q"))
    thr = float(args.get("threshold", 0.01))
    least = int(args.get("min", 1))
    label_col = args.get("label_column")
    header, rows, meta = _read_table_meta(path, skip_lines=int(args.get("skip_lines", 0)))
    _note_if_truncated(path, meta)
    if q_col not in header:
        return f"{path.name} has no q-value column {q_col!r}"
    qi = header.index(q_col)
    li = header.index(label_col) if label_col and label_col in header else None
    decoy_vals = {str(v) for v in (args.get("decoy_values") or ["-1"])}
    passed = 0
    for r in rows:
        if qi >= len(r):
            continue
        if li is not None and li < len(r) and r[li] in decoy_vals:
            continue
        try:
            if float(r[qi]) <= thr:
                passed += 1
        except ValueError:
            continue
    if passed < least:
        return (f"{passed} target identification(s) at {q_col} <= {thr}, expected "
                f"at least {least}. The run completed and the table is well "
                f"formed, but nothing survived the declared FDR — the search "
                f"parameters do not fit this data")
    return None


CHECKS: dict[str, Callable[[Path, dict, dict], str | None]] = {
    "psm.identifications_at_fdr": _check_psm_identifications_at_fdr,
    "table.has_columns": _check_table_has_columns,
    "table.has_data_rows": _check_table_has_data_rows,
    "table.values_in_range": _check_table_values_in_range,
    "psm.target_decoy_both_present": _check_psm_target_decoy_both_present,
    "fasta.targets_present": _check_fasta_targets_present,
    "file.non_empty": _check_non_empty,
    "file.min_bytes": _check_min_bytes,
    "fasta.has_records": _check_fasta_has_records,
    "fasta.decoys_present": _check_fasta_decoys_present,
    "fasta.decoy_composition_matches_target": _check_fasta_decoy_composition,
}


# ── config-file rendering ─────────────────────────────────────────────────
#
# Most search engines in this domain are configured by FILE, not by flags:
# Sage takes a JSON document, MSFragger a params file, MaxQuant an XML. An
# adapter form that can only build argv therefore cannot express the single
# most important class of tool here, which is why `config:` exists.
#
# The renderer is deliberately not a template engine. A declaration says WHERE
# a value comes from (`from:`), never HOW to compute it — the same reason argv
# is assembled from typed pieces. Everything a `from:` can name is a value the
# platform already holds.

_FROM_PREFIXES = ("input:", "inputs:", "param:", "params:", "const:", "pack:")
_FROM_VALUES = ("output_dir", "output_file")


def _validate_from(spec: str) -> None:
    head, separator, name = spec.partition(":")
    if spec in _FROM_VALUES or (separator and f"{head}:" in _FROM_PREFIXES and name):
        return
    raise DeclarationError(
        f"config field `from: {spec}` must be one of {_FROM_VALUES}, or start "
        f"with one of {_FROM_PREFIXES} followed by a non-empty name. Note: `pack:<rel>` "
        f"only resolves unrendered static files inside the toolpack; if the file is "
        f"rendered from a template via `command.config.resources`, bind `from: output_dir` "
        f"(e.g. `{{key: <dir>, from: output_dir}}`) and reference `{{{{<dir>}}}}/<filename>` "
        f"in the template.")


def _resolve_pack_file(rel: str, pack_dir: Path | None, *, what: str = "pack:") -> Path:
    if pack_dir is None:
        raise DeclarationError(f"{what} needs the toolpack directory")
    full = (pack_dir / rel).resolve()
    if not rel or Path(rel).is_absolute() or not is_within(pack_dir, full) or not full.is_file():
        raise DeclarationError(f"{what}{rel} must be an existing file inside the toolpack")
    return full


def _resolve_from(spec: str, bound: dict[str, list[Path]], params: dict,
                  output_dir: Path, pack_dir: Path | None = None,
                  output_file: Path | None = None) -> Any:
    _validate_from(spec)
    if spec == "output_dir":
        return str(output_dir)
    if spec == "output_file":
        return str(output_file) if output_file is not None else None
    head, _, rest = spec.partition(":")
    if head == "input":
        got = bound.get(rest) or []
        return str(got[0]) if got else None
    if head == "inputs":
        return [str(p) for p in (bound.get(rest) or [])]
    if head == "param":
        return params.get(rest)
    if head == "params":
        # `params:lo,hi` builds a list from several params, which is how a
        # tolerance window like [-20, 20] is expressed without a template.
        return [params.get(n.strip()) for n in rest.split(",") if n.strip()]
    if head == "pack":
        # A file the pack ships, as an absolute path under the directory the pack
        # is loaded from: it follows the pack from the workspace draft to the registry.
        return str(_resolve_pack_file(rest, pack_dir))
    if head == "const":
        import json as _json
        try:
            return _json.loads(rest)
        except ValueError:
            return rest


def _set_dotted(root: dict, key: str, value: Any) -> None:
    parts = key.split(".")
    node = root
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = value


def _render_from_template(cfg: dict, pack_dir: Path, values: dict[str, Any]) -> str:
    """Override keys inside the tool's own complete config file.

    Some tools validate their config for COMPLETENESS, not just for the keys
    they need: Comet refuses a params file it judges outdated ("Error -
    outdated params file") and it means a file missing entries, not a wrong
    version string. Writing only the declared fields produces a file the tool
    will not run at all, so the declaration ships the tool's own generated
    config and names the lines to change.

    A key absent from the template is an ERROR, not an append. Appending it
    would put the setting somewhere the tool does not read while the run
    reports success — and a key that has vanished is exactly how a template
    from one version fails against another.
    """
    rel = str(cfg["template"])
    src = (pack_dir / rel).resolve()
    if pack_dir.resolve() not in src.parents or not src.is_file():
        raise DeclarationError(
            f"config.template {rel!r} must be a file inside the toolpack")
    source = src.read_text(encoding="utf-8")
    remaining = dict(values)
    out_lines: list[str] = []
    for line in source.splitlines():
        stripped = line.lstrip()
        key = line.split("=", 1)[0].strip() if ("=" in line and not stripped.startswith("#")) else None
        if key is not None and key in remaining:
            out_lines.append(f"{key} = {_one_line(key, remaining.pop(key))}")
        else:
            out_lines.append(line)
    if remaining:
        if _looks_like_xml(source):
            raise DeclarationError(
                f"config.template {rel!r} is XML; the default template renderer matches "
                "only key = value lines. Use format: xml with declared placeholders.")
        raise DeclarationError(
            f"config.template {rel!r} has no line for {sorted(remaining)}; a key "
            f"the template does not carry would be written where the tool does "
            f"not read it")
    return "\n".join(out_lines) + "\n"


_PLACEHOLDER = re.compile(r"\{\{([A-Za-z_][A-Za-z0-9_]*)\}\}")
_XML_START = re.compile(r"\s*(?:<\?xml\b.*?\?>\s*)?(?:<!--.*?-->\s*)*<[A-Za-z_:][\w:.-]*(?:\s|/?>)", re.S)
_XML_NON_VALUES = re.compile(r"<!--.*?-->|<!\[CDATA\[.*?\]\]>|<\?.*?\?>|<![^>]*>", re.S)


def _looks_like_xml(text: str) -> bool:
    return bool(_XML_START.match(text))


def _template_source(pack_dir: Path, rel: str) -> str:
    src = (pack_dir / rel).resolve()
    if not rel or Path(rel).is_absolute() or not is_within(pack_dir, src) or not src.is_file():
        raise DeclarationError(f"config.template {rel!r} must be a file inside the toolpack")
    try:
        return src.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise DeclarationError(f"cannot read template file {rel!r} as UTF-8 text: {exc}") from exc


def template_is_xml(cfg: dict, pack_dir: Path, missing_keys: list[str] | None = None) -> bool:
    if cfg.get("format") in ("xml", "text") or not cfg.get("template") or not cfg.get("fields"):
        return False
    try:
        if missing_keys is None:
            _, missing_keys = template_problems({"config": cfg}, pack_dir)
        return bool(missing_keys) and _looks_like_xml(_template_source(pack_dir, str(cfg["template"])))
    except (DeclarationError, OSError, UnicodeError):
        return False


def _config_destination(output_dir: Path, filename: str, bound: dict[str, list[Path]],
                        what: str) -> Path:
    try:
        destination = contained_path(output_dir, filename, what)
        canonical = destination.resolve()
        if any(canonical == Path(path).resolve() for paths in bound.values() for path in paths):
            raise DeclarationError(f"{what} {filename!r} matches a bound input")
        return destination
    except (OSError, RuntimeError) as exc:
        raise DeclarationError(f"cannot resolve {what} {filename!r}: {exc}") from exc


def _write_config_file(output_dir: Path, destination: Path, text: str) -> None:
    """Create a new config file under ordinary directories in the run directory."""
    directory_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    file_flags = (os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
                  | getattr(os, "O_BINARY", 0))
    relative = destination.relative_to(output_dir)
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        root_stat = output_dir.lstat()
        if not stat.S_ISDIR(root_stat.st_mode):
            raise DeclarationError(f"config directory {output_dir} must be an ordinary directory")
        if os.open in os.supports_dir_fd and os.mkdir in os.supports_dir_fd:
            directory_fd = os.open(output_dir, directory_flags)
            try:
                current = os.fstat(directory_fd)
                if (current.st_dev, current.st_ino) != (root_stat.st_dev, root_stat.st_ino):
                    raise DeclarationError(f"config directory {output_dir} changed")
                for part in relative.parts[:-1]:
                    try:
                        os.mkdir(part, dir_fd=directory_fd)
                    except FileExistsError:
                        pass
                    before = os.stat(part, dir_fd=directory_fd, follow_symlinks=False)
                    if not stat.S_ISDIR(before.st_mode):
                        raise DeclarationError(f"config directory {part!r} must be an ordinary directory")
                    next_fd = os.open(part, directory_flags, dir_fd=directory_fd)
                    try:
                        current = os.fstat(next_fd)
                        if ((current.st_dev, current.st_ino) != (before.st_dev, before.st_ino)
                                or not stat.S_ISDIR(current.st_mode)):
                            raise DeclarationError(f"config directory {part!r} changed")
                    except BaseException:
                        os.close(next_fd)
                        raise
                    os.close(directory_fd)
                    directory_fd = next_fd
                file_fd = os.open(relative.name, file_flags, 0o666, dir_fd=directory_fd)
            finally:
                os.close(directory_fd)
        else:
            parent = output_dir
            for part in relative.parts[:-1]:
                parent = parent / part
                parent.mkdir(exist_ok=True)
                if not stat.S_ISDIR(parent.lstat().st_mode):
                    raise DeclarationError(f"config directory {parent} must be an ordinary directory")
            file_fd = os.open(destination, file_flags, 0o666)
        with os.fdopen(file_fd, "wb") as stream:
            stream.write(text.encode("utf-8"))
    except OSError as exc:
        raise DeclarationError(f"cannot create config file {destination}: {exc}") from exc


def _structured_templates(cfg: dict, pack_dir: Path) -> list[tuple[str, str, str]]:
    templates = [(cfg.get("filename"), cfg.get("template"), cfg.get("format"))]
    resources = cfg.get("resources", [])
    if not isinstance(resources, list):
        raise DeclarationError("config.resources must be a list")
    for resource in resources:
        if not isinstance(resource, dict) or set(resource) - {"filename", "template", "format"}:
            raise DeclarationError("each config resource needs filename, template, and format")
        templates.append((resource.get("filename"), resource.get("template"),
                          resource.get("format", cfg.get("format"))))
    for filename, rel, fmt in templates:
        check_output_name(filename, "config resource filename")
        if not isinstance(rel, str) or not rel or fmt not in ("xml", "text"):
            raise DeclarationError("structured templates need a template file and format xml or text")
    return templates


def _render_structured_config(cfg: dict, bound: dict[str, list[Path]], params: dict,
                              output_dir: Path, pack_dir: Path, output_file: Path | None) -> Path:
    from xml.etree import ElementTree
    from xml.sax.saxutils import escape
    from .hookkit import previewing

    values: dict[str, Any] = {}
    for field in cfg.get("fields") or []:
        key = str(field.get("key", ""))
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key) or key in values:
            raise DeclarationError(f"config placeholder {key!r} must be a unique simple name")
        values[key] = _resolve_from(str(field.get("from", "")), bound, params,
                                    output_dir, pack_dir, output_file)
    rendered: list[tuple[Path, str]] = []
    destinations: set[Path] = set()
    used: set[str] = set()
    for filename, rel, fmt in _structured_templates(cfg, pack_dir):
        destination = _config_destination(output_dir, filename, bound, "config resource filename")
        canonical = destination.resolve()
        if canonical in destinations or (output_file is not None and canonical == output_file.resolve()):
            raise DeclarationError(f"duplicate config or output destination: {filename}")
        destinations.add(canonical)
        text = _template_source(pack_dir, rel)
        if fmt == "xml":
            if any(_PLACEHOLDER.search(part.group()) for part in _XML_NON_VALUES.finditer(text)):
                raise DeclarationError(f"XML template {rel!r} has a placeholder outside a value")
            try:
                ElementTree.fromstring(text)
            except ElementTree.ParseError as exc:
                raise DeclarationError(f"XML template {rel!r} is invalid: {exc}") from exc

        def replace(match: re.Match) -> str:
            key = match.group(1)
            used.add(key)
            if key not in values:
                raise DeclarationError(
                    f"template {rel!r} references undeclared config placeholder `{{{{{key}}}}}` "
                    f"(declared keys in `command.config.fields`: {sorted(values)}). Add "
                    f"`{{key: {key!r}, from: <source>}}` to `command.config.fields` "
                    f"(use `from: output_dir` for the run directory), or remove the unused placeholder."
                )
            value = values[key]
            if value is None or value == "" or isinstance(value, (dict, list, tuple)):
                raise DeclarationError(
                    f"config placeholder `{{{{{key}}}}}` resolved from `command.config.fields` "
                    f"has no non-empty scalar runtime value (got {value!r})"
                )
            value = _one_line(key, value)
            if fmt == "xml":
                if "\t" in value:
                    raise DeclarationError(f"XML placeholder {key!r} contains a tab")
                return escape(value, {'"': '&quot;', "'": '&apos;'})
            return value

        syntax_check = _PLACEHOLDER.sub("", text)
        if "{{" in syntax_check or "}}" in syntax_check:
            raise DeclarationError(f"template {rel!r} has an unrecognised placeholder")
        text = _PLACEHOLDER.sub(replace, text)
        if fmt == "xml":
            try:
                ElementTree.fromstring(text)
            except ElementTree.ParseError as exc:
                raise DeclarationError(f"rendered XML {rel!r} is invalid: {exc}") from exc
        rendered.append((destination, text))
    unused = sorted(set(values) - used)
    if unused:
        raise DeclarationError(f"config fields have no placeholder in the templates: {unused}")
    if not previewing():
        for destination, text in rendered:
            _write_config_file(output_dir, destination, text)
    return rendered[0][0]


def _one_line(key: str, value: Any) -> str:
    """A value written after `key = `, refused if it would start a new line.

    The line-based formats (a template, `keyvalue`) have no quoting, so a
    parameter or an input path carrying a line break would add lines of its
    own to the tool's config — settings the declaration never named.
    """
    text = str(value)
    if "\n" in text or "\r" in text:
        raise DeclarationError(
            f"config key {key!r}: the value contains a line break, which would "
            f"add lines of its own to the config file")
    return text


def render_config(cfg: dict, bound: dict[str, list[Path]], params: dict,
                  output_dir: Path, pack_dir: Path | None = None,
                  *, output_file: Path | None = None) -> Path:
    """Write the tool's config file and return its path.

    Inside `hookkit.preview()` the file is rendered — so a template missing a
    key still fails the preview — but not written.
    """
    from .hookkit import previewing
    if cfg.get("format") in ("xml", "text"):
        if pack_dir is None:
            raise DeclarationError("structured config needs the toolpack directory")
        return _render_structured_config(cfg, bound, params, output_dir, pack_dir, output_file)
    doc: dict[str, Any] = {}
    for field in cfg.get("fields") or []:
        value = _resolve_from(str(field.get("from", "")), bound, params, output_dir,
                              pack_dir, output_file)
        if value is None or value == "":
            continue
        _set_dotted(doc, str(field["key"]), value)
    out = _config_destination(output_dir, str(cfg.get("filename", "config.json")),
                              bound, "config.filename")
    if cfg.get("template"):
        if pack_dir is None:
            raise DeclarationError("config.template needs the toolpack directory")
        text = _render_from_template(cfg, pack_dir, doc)
    else:
        text = _render_fields(cfg, doc)
    if not previewing():
        _write_config_file(output_dir, out, text)
    return out


def _render_fields(cfg: dict, doc: dict[str, Any]) -> str:
    import json as _json
    fmt = cfg.get("format", "json")
    if fmt == "json":
        return _json.dumps(doc, indent=2) + "\n"
    elif fmt == "keyvalue":
        # `key = value` lines, the params-file convention (MSFragger, PRISM).
        lines = []

        def _walk(prefix: str, node: Any) -> None:
            if isinstance(node, dict):
                for k, v in node.items():
                    _walk(f"{prefix}{k}." if prefix else f"{k}.", v)
            else:
                val = ",".join(str(x) for x in node) if isinstance(node, list) else node
                key = prefix.rstrip('.')
                lines.append(f"{key} = {_one_line(key, val)}")

        _walk("", doc)
        return "\n".join(lines) + "\n"
    raise DeclarationError(f"unknown config format {fmt!r}")


# ── registration-time self-checks ────────────────────────────────────────
#
# Both ask, when a pack is registered, the question its execution carrier only
# answers on the first real run: does this declaration name things that carrier
# actually has. Two packs once passed installation validation and neither could
# run — so "registered" has to start meaning more than "the manifest parses".
# The checks report; composing what a reader is told is the caller's business.

#: Flags whose value must join with NO separator at all — neither a space nor
#: an `=`. Written out rather than matched by pattern, because the pattern that
#: looks right refuses flags that work: `-Dsun.jnu.encoding` under the equals
#: style renders `-Dsun.jnu.encoding=UTF-8`, which is exactly the form the JVM
#: wants, and `-XX:+UseG1GC` is a bare switch every style writes correctly.
#: Only a bare `-D` (whose key joins straight on) and the `-X` size options are
#: inexpressible. Guessing more broadly would refuse packs that run.
_STICKY_FLAGS = frozenset({"-Xmx", "-Xms", "-Xss", "-Xmn", "-D"})


def sticky_param_flags(cmd: dict, params: Any = ()) -> list[str]:
    """Param flags whose value must be joined on with no separator.

    Measured against `-Xmx` + `8G`: openms and gnu give `['-Xmx', '8G']`,
    equals gives `['-Xmx=8G']`, and the JVM rejects both — so a `command:`
    declaration cannot express `-Xmx8G` at all, and the tool has to be declared
    through the steps carrier instead. Reported whether or not a param_style
    was declared: declaring one silences nothing, which is the hole that let a
    pack install cleanly and still be unable to run.

    ``params`` are the manifest's param entries. A bool param is a bare switch
    (every style emits the flag alone), so it is never one of these.
    """
    if not isinstance(cmd, dict):
        return []
    mapped = {str(k): str(v) for k, v in (cmd.get("param_flags") or {}).items()}
    flags: list[str] = []
    for p in params or ():
        if not isinstance(p, dict) or p.get("type") == "bool":
            continue
        name = str(p.get("name", ""))
        flags.append(mapped.get(name, f"-{name.replace('__', ':')}"))
    return sorted({f for f in flags if f in _STICKY_FLAGS})


def template_problems(cmd: dict, pack_dir: Path) -> tuple[str | None, list[str]]:
    """(a `config.template` that is not a file in the pack, keys it has no line for).

    `_render_from_template` already treats a key absent from the template as
    fatal, and rightly: appending it would put the setting where the tool does
    not read it while the run reports success. What was missing is WHEN — the
    renderer runs on the first real run. Kojak passed inspection declaring
    `max_missed_cleavages` against a template spelling it `max_miscleavages`,
    and died the first time it ran.
    """
    cfg = cmd.get("config") if isinstance(cmd, dict) else None
    if not isinstance(cfg, dict) or not cfg.get("template"):
        return None, []
    rel = str(cfg["template"])
    if cfg.get("format") in ("xml", "text"):
        seen: set[str] = set()
        for _, template, _ in _structured_templates(cfg, pack_dir):
            try:
                seen.update(_PLACEHOLDER.findall(_template_source(pack_dir, template)))
            except (DeclarationError, OSError, UnicodeError):
                return template, []
        declared = {str(f["key"]) for f in (cfg.get("fields") or []) if f.get("key")}
        return None, sorted(declared - seen)
    src = (pack_dir / rel).resolve()
    if pack_dir.resolve() not in src.parents or not src.is_file():
        return rel, []
    keys = set()
    for line in src.read_text(errors="ignore", encoding="utf-8").splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            keys.add(line.split("=", 1)[0].strip())
    # `render_config` nests a dotted key, so the template carries its first
    # segment — the same thing the renderer then looks for.
    declared = {str(f["key"]).split(".")[0]
                for f in (cfg.get("fields") or []) if f.get("key")}
    return None, sorted(declared - keys)


def validate_config_declaration(cfg: dict, pack_dir: Path, *, manifest: Path | None = None) -> None:
    """Draft/registration-time static checks for `command.config` templates and `pack:` refs.

    Never run on built-in or already-registered tool loads: mirrors runtime
    renderer rules early so a broken template or unrendered `pack:` reference fails
    draft validation instead of silently running with raw `{{...}}` placeholders.
    Collects all declaration/template issues in one pass (bounded by
    ``MAX_STATIC_ERRORS`` / ``MAX_STATIC_ERROR_CHARS``).
    """
    from xml.etree import ElementTree

    prefix = f"{manifest}: " if manifest else ""
    fields = [f for f in (cfg.get("fields") or []) if isinstance(f, dict)]
    errors: list[str] = []

    template_paths: dict[Path, str] = {}
    if isinstance(cfg.get("template"), str) and cfg.get("template"):
        tpl_rel = str(cfg["template"])
        template_paths[(pack_dir / tpl_rel).resolve()] = tpl_rel
    resources = cfg.get("resources") or []
    resource_dest_by_path: dict[Path, str] = {}
    if isinstance(resources, list):
        for res in resources:
            if not isinstance(res, dict):
                continue
            r_tpl = res.get("template")
            if isinstance(r_tpl, str) and r_tpl:
                r_path = (pack_dir / r_tpl).resolve()
                template_paths[r_path] = r_tpl
                if isinstance(res.get("filename"), str) and res.get("filename"):
                    resource_dest_by_path[r_path] = str(res["filename"])

    for field in fields:
        src = str(field.get("from", ""))
        if not src.startswith("pack:"):
            continue
        rel = src[5:]
        key = field.get("key")
        try:
            target = _resolve_pack_file(
                rel, pack_dir, what=f"{prefix}config field {key!r} (`from: pack:`): pack:")
        except DeclarationError as exc:
            errors.append(str(exc))
            continue
        if target in template_paths:
            try:
                content = target.read_text(encoding="utf-8")
            except (OSError, UnicodeError) as exc:
                errors.append(
                    f"{prefix}config field {key!r} (`from: {src}`): cannot read template file {rel!r}: {exc}"
                )
                continue
            if _PLACEHOLDER.search(content) or "{{" in content or "}}" in content:
                dest_hint = resource_dest_by_path.get(target, "<rendered_file>")
                errors.append(
                    f"{prefix}config field {key!r} (`from: {src}`) points to template file {rel!r}, "
                    f"which contains unrendered `{{{{...}}}}` placeholders (`pack:` always resolves to "
                    f"the static source file in the toolpack directory, never a rendered file). "
                    f"Remove `from: {src}`, let `command.config.resources` render {rel!r} into the "
                    f"run directory (as {dest_hint!r}), bind `{{key: <dir_key>, from: output_dir}}` "
                    f"in `command.config.fields`, and reference `{{{{<dir_key>}}}}/{dest_hint}` in "
                    f"the parent template."
                )

    fmt = cfg.get("format", "json")
    if fmt in ("xml", "text"):
        declared: set[str] = set()
        for i, field in enumerate(fields):
            key = str(field.get("key", ""))
            is_dupe = key in declared
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key) or is_dupe:
                hint = (
                    " — rename duplicate keys so each `{{placeholder}}` maps to one field"
                    if is_dupe
                    else " (use only letters, digits, and underscores starting with a letter or `_`; "
                         "no spaces, commas, dots, or slashes — bind each `{{placeholder}}` one-to-one "
                         "with a matching field `key`)"
                )
                errors.append(
                    f"{prefix}command.config.fields[{i}] key {key!r} must be a unique simple name "
                    f"matching [A-Za-z_][A-Za-z0-9_]* for format={fmt!r} placeholder substitution"
                    f"{hint}"
                )
            else:
                declared.add(key)

        try:
            templates = _structured_templates(cfg, pack_dir)
        except DeclarationError as exc:
            errors.append(f"{prefix}{exc}")
            templates = []

        destinations: set[tuple[str, ...]] = set()
        for filename, rel, sub_fmt in templates:
            norm = tuple(p for p in Path(str(filename)).as_posix().split("/") if p and p != ".")
            if norm in destinations:
                errors.append(f"{prefix}duplicate config or output destination: {filename}")
            else:
                destinations.add(norm)
            try:
                text = _template_source(pack_dir, rel)
            except (DeclarationError, OSError, UnicodeError) as exc:
                msg = str(exc)
                errors.append(msg if prefix and msg.startswith(prefix) else f"{prefix}{msg}")
                continue
            syntax_check = _PLACEHOLDER.sub("", text)
            if "{{" in syntax_check or "}}" in syntax_check:
                bad_tokens = sorted({
                    m.group(0) for m in re.finditer(r"\{\{[^{}]*\}\}", text)
                    if not _PLACEHOLDER.fullmatch(m.group(0))
                })[:5]
                found_hint = f" ({', '.join(bad_tokens)})" if bad_tokens else ""
                errors.append(
                    f"{prefix}template {rel!r} has an unrecognised `{{{{...}}}}` placeholder{found_hint}; "
                    f"placeholders must match `{{{{[A-Za-z_][A-Za-z0-9_]*}}}}` and be declared in "
                    f"`command.config.fields` (declared keys: {sorted(declared)})"
                )
            if sub_fmt == "xml":
                if any(_PLACEHOLDER.search(part.group()) for part in _XML_NON_VALUES.finditer(text)):
                    errors.append(
                        f"{prefix}XML template {rel!r} has a placeholder outside an element value or "
                        f"attribute (e.g. inside a comment or CDATA); move placeholders into element "
                        f"text or attributes."
                    )
                try:
                    ElementTree.fromstring(text)
                except ElementTree.ParseError as exc:
                    errors.append(
                        f"{prefix}XML template {rel!r} is not valid XML: {exc}. Fix the XML syntax "
                        f"or mismatched tags in {rel!r} before declaring format: xml."
                    )
            undeclared = sorted(set(_PLACEHOLDER.findall(text)) - declared)
            if undeclared:
                ph_list = ", ".join(f"{{{{{k}}}}}" for k in undeclared)
                errors.append(
                    f"{prefix}template {rel!r} references undeclared placeholder(s) {ph_list} that are "
                    f"missing from `command.config.fields` (declared keys: {sorted(declared)}). "
                    f"Add `{{key: <name>, from: <source>}}` in `command.config.fields` for each "
                    f"placeholder (use `from: output_dir` for the run directory), or remove the "
                    f"unused placeholder."
                )

    if len(errors) == 1:
        raise DeclarationError(errors[0])
    if len(errors) > 1:
        raise MultiDeclarationError(errors)


def input_roles(cmd: dict) -> tuple[Any, ...]:
    """The declared slots, as the DAG needs to see them.

    `supported_input_extensions` is a flat union and cannot say that a search
    engine needs a spectrum file AND a database. These can, so a root step can
    be filled from what a tool declares rather than from its name.
    """
    from .specs import InputRole
    return tuple(
        InputRole(
            role=str(s["role"]),
            extensions=tuple(str(e).lower() for e in (s.get("extensions") or ())),
            required=bool(s.get("required", True)),
            multiple=bool(s.get("multiple", False)),
        )
        for s in cmd.get("inputs") or ()
    )


# ── result facts (design §5.1 `contract.facts`, §10.2) ───────────────────
#
# `contract.facts` tells service/facts.py which output to count and which
# columns to read. It names numbers to compute, never a verdict: nothing here
# can fail a run, and CHECKS above is not involved.

FACT_KEYS: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    # kind: (required keys, optional keys)
    "psm": (frozenset({"output_type", "q_column"}),
            frozenset({"label_column", "decoy_values", "protein_column", "q_threshold",
                       "decoy", "pattern", "fdr_param", "basis"})),
    "identifications": (frozenset({"output_type", "parser"}), frozenset({"pattern", "basis"})),
    # MS2 spectra in the run's own mzML / mzXML inputs: the denominator of the
    # identification rate. `kind` is required because the fact reads inputs, not outputs.
    "input_spectra": (frozenset({"kind"}), frozenset({"basis"})),
    # Records / targets / decoys in a declared FASTA output. Carries the counts
    # without issuing a verdict (retired `fasta.*` contract checks). `tag` / `position`
    # accept the same `param:<name>` indirection and are resolved by `_decoy_tag`.
    "fasta": (frozenset({"output_type"}), frozenset({"tag", "position", "basis"})),
}


def contract_facts(cmd: dict) -> dict[str, dict]:
    """`command.contract.facts`, checked for shape. Raises DeclarationError."""
    raw = (cmd.get("contract") or {}).get("facts") or {}
    if not isinstance(raw, dict):
        raise DeclarationError("`command.contract.facts` must be a mapping")
    for kind, conf in raw.items():
        if kind not in FACT_KEYS:
            raise DeclarationError(
                f"unknown contract fact {kind!r}. Available: {sorted(FACT_KEYS)}")
        need, may = FACT_KEYS[kind]
        if not isinstance(conf, dict) or need - set(conf) or set(conf) - need - may:
            raise DeclarationError(
                f"contract fact {kind!r} needs {sorted(need)} and may add {sorted(may)}, "
                f"got {conf!r}")
    for kind, conf in raw.items():
        try:
            decoy_rule(conf, {})            # a malformed `decoy:` block fails here, at load
        except ValueError as exc:
            raise DeclarationError(f"contract fact {kind!r}: {exc}") from None
    return {kind: dict(conf) for kind, conf in raw.items()}


# ── building the callbacks from a declaration ─────────────────────────────

def build_callbacks(manifest: Path, tool: str, cmd: dict, *,
                    validate: bool = False, staged_roles: Any = ()) -> dict[str, Any]:
    """Return the callbacks for a declarative toolpack.

    Kept with its signature for its callers; the code lives in
    service/executors (design §6.5) — `config_file` when the declaration
    renders a config, `argv` otherwise.
    """
    from .executors import argv, config_file
    extra: dict[str, Any] = {}
    if validate:
        extra["validate"] = True
    if staged_roles:
        extra["staged_roles"] = staged_roles
    if isinstance(cmd, dict) and cmd.get("config") is not None:
        return config_file.callbacks(manifest, tool, cmd, **extra)
    return argv.callbacks(manifest, tool, cmd, **extra)
