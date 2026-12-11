"""Deterministic A/B split of a deconvoluted run, for select-then-verify.

Choosing parameters on a sample and reporting that sample's count at the chosen
parameters reports a maximum over noise. The benchmark behind
`scripts/autosearch_v2.py` measured it: five of fourteen samples whose tuned
parameters won on the half they were chosen on lost to the defaults on the other
half. The sweep therefore selects on half A and adopts only what also wins on
half B, which never took part in a selection.

Membership is decided by a salted hash and by size, not by parity: alternating acquisition
(MS2 types, FAIMS voltages) would otherwise send one kind of scan to each half.
What is hashed is the spectrum's *group*: the connected component of spectra
linked by a shared precursor feature in the reference deconvolution. The
deconvolution engine assigns a multiplexed isolation window several features
(`1795:292`), and the same features appear on other scans in other combinations
(`292:1795`, `292`); keying on the feature string sent 63 of 497 features of
one real run to both halves, so half B re-scored precursors half A had selected
on. The component keeps every scan of every precursor on one side.

Feature ids change with the deconvolution parameters; spectrum ids do not (one
block per MS/MS scan). The group map is therefore taken once, from the baseline
deconvolution, and applied to every later one, so trials under different
deconvolution configurations are scored on the same spectra.

A split is published whole: both halves and their feature tables are written to
a scratch directory, a marker naming the salt and grouping is written last, and
the directory is renamed into place. A split without its marker (a crash in
between) is rebuilt rather than trusted.

The `_ms2.feature` table is split along with the msalign: the search engine
reads it by spectrum id, and a half that keeps the other half's feature rows is
a file deconvolution never produces.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import stat
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from topdown_agent.runtime import run_io
from topdown_agent.runtime.experimentalist.stages import execute_io
from topdown_agent.service import beneath_io

HALVES: tuple[str, str] = ("A", "B")
GROUPING_VERSION = 3

_ID_RE = re.compile(r"^(?:SPECTRUM_ID|ID)=(\S+)\s*$", re.MULTILINE)
_FEATURE_RE = re.compile(r"^PRECURSOR_FEATURE_ID=(\S+)\s*$", re.MULTILINE)
_BLOCK_RE = re.compile(r"BEGIN IONS.*?END IONS[ \t]*\r?\n?", re.DOTALL)


def half_of(group: str, salt: str) -> str:
    """Which half a group belongs to when sizes are not considered.

    Kept for callers that have a single group; `assign_halves` is what a split
    uses, because hashing each group on its own does not balance the halves.
    """
    return HALVES[_hash(group, salt) & 1]


def _hash(group: str, salt: str) -> int:
    return int.from_bytes(hashlib.blake2b(f"{salt}:{group}".encode(), digest_size=8).digest(), "big")


def assign_halves(groups: dict[str, str], salt: str) -> dict[str, str]:
    """group → half, with the two halves holding about as many spectra each.

    Hashing every group independently is unbiased per group but not per half:
    a run whose precursor features chain into a few big components then splits
    far from evenly. PXD060160 sample SW480_S1_F4_R1 has 300 spectra in 51
    groups, the largest holding 131, and independent hashing put 269 spectra in
    one half and 31 in the other — leaving a held-out half too small to measure
    anything on.

    Groups are placed largest first, each into the half that currently holds
    fewer spectra; the salted hash orders equal-sized groups and breaks a tie
    between equally loaded halves. Deterministic, and no group is split.
    """
    sizes: dict[str, int] = {}
    for grp in groups.values():
        sizes[grp] = sizes.get(grp, 0) + 1
    load = {"A": 0, "B": 0}
    out: dict[str, str] = {}
    for grp in sorted(sizes, key=lambda g: (-sizes[g], _hash(g, salt), g)):
        if load["A"] == load["B"]:
            half = half_of(grp, salt)
        else:
            half = "A" if load["A"] < load["B"] else "B"
        out[grp] = half
        load[half] += sizes[grp]
    return out


@dataclass(frozen=True, slots=True)
class SplitResult:
    paths: dict[str, Path]          # half -> msalign path
    counts: dict[str, int]          # half -> spectrum blocks
    feature_split: bool             # False when there was no feature table to split


def group_map(msalign: Path, *, src_roots: tuple[Path, ...] = ()) -> dict[str, str]:
    """spectrum id → group: the connected component of spectra sharing any
    precursor feature (a spectrum without a feature is its own group)."""
    with execute_io.open_customer_input_stream(msalign, src_roots=src_roots, errors="replace") as fh:
        text = fh.read()
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    spectra: list[str] = []
    for block in _BLOCK_RE.findall(text):
        m = _ID_RE.search(block)
        if not m:
            continue
        sid = f"S{m.group(1)}"
        spectra.append(sid)
        find(sid)
        f = _FEATURE_RE.search(block)
        for fid in re.split(r"[:,;]", f.group(1)) if f else []:
            fid = fid.strip()
            if fid and fid != "-1":
                union(sid, f"F{fid}")
    return {sid[1:]: f"G{find(sid)}" for sid in spectra}


def _cached_split(
    out_root: Path,
    msalign_name: str,
    feature_name: str,
    *,
    has_feature: bool,
    stamp: dict[str, Any],
    paths: dict[str, Path],
) -> tuple[bool, SplitResult | None]:
    try:
        beneath_io.stat_beneath(out_root.parent, out_root.name)
    except FileNotFoundError:
        return False, None
    try:
        meta = json.loads(run_io.read_text_beneath(out_root, "SPLIT.json"))
    except (FileNotFoundError, OSError, ValueError):
        return True, None
    if not all(meta.get(k) == v for k, v in stamp.items()):
        return True, None
    if bool(meta.get("feature_split")) != has_feature:
        return True, None
    if not all(run_io.is_file_beneath(out_root, f"{h}/{msalign_name}") for h in HALVES):
        return True, None
    if has_feature and not all(run_io.is_file_beneath(out_root, f"{h}/{feature_name}") for h in HALVES):
        return True, None
    return True, SplitResult(
        paths=paths, counts=dict(meta.get("counts") or {}),
        feature_split=bool(meta.get("feature_split")),
    )


def split_msalign(
    msalign: Path,
    out_root: Path,
    salt: str,
    groups: dict[str, str] | None = None,
    *,
    feature_path: Path | None = None,
    src_roots: tuple[Path, ...] = (),
) -> SplitResult:
    """Write ``out_root/<half>/<msalign.name>`` for both halves.

    File names are kept so search-tool naming still finds the sibling feature
    table (`X_ms2.msalign` -> `X_ms2.feature`). Idempotent: a split already
    published with the same salt and grouping is returned as is.
    """
    ws = execute_io.active_workspace_anchor(target=out_root.parent)
    ancs = execute_io.resolve_run_anchors(None, out_root.parent) if ws is None else ()
    if ws is None:
        ws = execute_io.active_workspace_anchor(ancs, target=out_root.parent)
    with execute_io.anchor_scopes(ancs), execute_io.host_input_scope(ws):
        return _split_msalign_anchored(
            msalign, out_root, salt, groups,
            feature_path=feature_path, src_roots=src_roots,
        )


def _split_msalign_anchored(
    msalign: Path,
    out_root: Path,
    salt: str,
    groups: dict[str, str] | None = None,
    *,
    feature_path: Path | None = None,
    src_roots: tuple[Path, ...] = (),
) -> SplitResult:
    paths = {h: out_root / h / msalign.name for h in HALVES}
    out_feature_name = msalign.with_suffix(".feature").name
    feature = _feature_sibling(
        msalign, feature_path=feature_path, out_root=out_root, src_roots=src_roots,
    )
    stamp = {"salt": salt, "grouping": GROUPING_VERSION if groups else 0,
             "source": msalign.name}
    out_exists, cached = _cached_split(
        out_root, msalign.name, out_feature_name,
        has_feature=(feature is not None), stamp=stamp, paths=paths,
    )
    if cached is not None:
        return cached
    if out_exists:
        run_io.rmtree_beneath(out_root.parent, out_root.name)  # unmarked or stale: rebuild

    with execute_io.open_customer_input_stream(
        msalign, out_root=out_root, src_roots=src_roots, errors="replace",
    ) as fh:
        text = fh.read()
    first = text.find("BEGIN IONS")
    header, body = (text, "") if first < 0 else (text[:first], text[first:])
    chunks: dict[str, list[str]] = {h: [] for h in HALVES}
    members: dict[str, set[str]] = {h: set() for h in HALVES}
    spectra = [(m.group(1) if (m := _ID_RE.search(b)) else str(i), b)
               for i, b in enumerate(_BLOCK_RE.findall(body))]
    by_group = {sid: (groups or {}).get(sid, f"S{sid}") for sid, _ in spectra}
    halves = assign_halves(by_group, salt)
    for sid, block in spectra:
        h = halves[by_group[sid]]
        chunks[h].append(block)
        members[h].add(sid)

    scratch = out_root.with_name(f"{out_root.name}.tmp-{uuid.uuid4().hex[:8]}")
    beneath_io.ensure_root_dir(out_root.parent)
    for h in HALVES:
        beneath_io.mkdir_p(out_root.parent, f"{scratch.name}/{h}", mode=0o755)
        _write_checked(scratch / h / msalign.name, header + "".join(chunks[h]), root_anchor=out_root.parent)
        if feature is not None:
            _split_feature(
                feature, scratch / h / out_feature_name, members[h],
                out_root=out_root, src_roots=src_roots, root_anchor=out_root.parent,
            )
    counts = {h: len(chunks[h]) for h in HALVES}
    _write_checked(
        scratch / "SPLIT.json",
        json.dumps({**stamp, "counts": counts, "feature_split": feature is not None}),
        root_anchor=out_root.parent,
    )
    run_io.rename_dir(out_root.parent, scratch.name, out_root.parent, out_root.name)
    return SplitResult(paths=paths, counts=counts, feature_split=feature is not None)


def _write_checked(path: Path, text: str, *, root_anchor: Path | None = None) -> None:
    """Write and read the size back. A full directory quota on the shared NAS
    truncates writes to zero bytes while reporting success; a split written that
    way would be published as an empty half."""
    roots = (root_anchor,) if root_anchor is not None else ()
    root, rel = run_io.beneath_loc(path, roots)
    beneath_io.write_text_atomic(root, rel, text, mode=0o644)
    if text and beneath_io.stat_beneath(root, rel).st_size == 0:
        raise OSError(f"write to {path} produced an empty file (storage quota?)")


def _feature_sibling(
    msalign: Path,
    *,
    feature_path: Path | None = None,
    out_root: Path | None = None,
    src_roots: tuple[Path, ...] = (),
) -> Path | None:
    cand = feature_path if feature_path is not None else msalign.with_suffix(".feature")
    try:
        st = execute_io.stat_customer_input(cand, out_root=out_root, src_roots=src_roots)
    except FileNotFoundError:
        if feature_path is not None:
            raise
        return None
    return cand if stat.S_ISREG(st.st_mode) else None


def _split_feature(
    src: Path,
    dst: Path,
    keep: set[str],
    *,
    out_root: Path | None = None,
    src_roots: tuple[Path, ...] = (),
    root_anchor: Path | None = None,
) -> None:
    """Keep the feature rows of this half's spectra. A table without a
    Spectrum_ID column (not produced by the deconvolution engine) is copied whole."""
    with execute_io.open_customer_input_stream(
        src, out_root=out_root, src_roots=src_roots, binary=True,
    ) as fh:
        lines = fh.read().decode("utf-8", errors="replace").splitlines(keepends=True)
    if not lines:
        _write_checked(dst, "", root_anchor=root_anchor)
        return
    cols = next(csv.reader([lines[0]], delimiter="\t"))
    if "Spectrum_ID" not in cols:
        _write_checked(dst, "".join(lines), root_anchor=root_anchor)
        return
    idx = cols.index("Spectrum_ID")
    kept = [lines[0]]
    for line in lines[1:]:
        fields = line.rstrip("\r\n").split("\t")
        if idx < len(fields) and fields[idx] in keep:
            kept.append(line)
    _write_checked(dst, "".join(kept), root_anchor=root_anchor)


__all__ = ["HALVES", "GROUPING_VERSION", "half_of", "assign_halves", "group_map",
           "SplitResult", "split_msalign"]
