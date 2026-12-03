"""The sample manifest as the run path sees it (P3-A2, design 3.1-3.3).

Pure data and pairing rules, nothing here touches the disk or the database. A run that
carries a manifest shards by ``sample_key`` (any character a key may hold, dots and Chinese
included) and pairs a shard with its upstream by provenance, not by the first dot of a name.
A run with no manifest never reaches this module (the first-dot rules stay as they were).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any, Iterable, Mapping

from topdown_agent.path_bounds import path_key
from topdown_agent.runtime.sharding import has_key_prefix, run_stem

#: `map_over` value that means "one shard per sample of the manifest" (reserved step id).
MAP_OVER_SAMPLES = "samples"

#: Leading modifiers a tool puts in front of the run name (`interact-<run>.pep.xml`, the
#: report's pepXML naming, specs._pepxml_run). Only these are stripped before matching.
_LEADING_MODIFIERS = ("interact-",)


@dataclass(frozen=True)
class SampleSet:
    """The switched-on rows of one manifest version, in manifest order."""
    keys: tuple[str, ...]
    files: Mapping[str, str]                    # sample_key -> absolute file
    manifest_id: str = ""
    version: int = 0
    content_hash: str = ""
    by_file: Mapping[str, str] = field(default_factory=dict)   # path_key(file) -> sample_key
    #: the manifest rows (sample_key -> row: experiment, bio_rep, plex ...) and its plex
    #: definitions: what the aggregating steps derive their parameters from (P3-A3)
    rows: Mapping[str, Mapping] = field(default_factory=dict)
    plexes: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def build(cls, keys: Iterable[str], files: Iterable[str], rows: Iterable[Mapping] = (),
              **meta) -> "SampleSet":
        ks, fs = tuple(keys), tuple(files)
        if len(ks) != len(fs):
            raise ValueError("sample keys and files differ in length")
        return cls(keys=ks, files=dict(zip(ks, fs)),
                   by_file={path_key(f): k for k, f in zip(ks, fs)},
                   rows={r["sample_key"]: r for r in rows}, **meta)

    def key_of_file(self, path: str) -> str | None:
        return self.by_file.get(path_key(path))

    @cached_property
    def input_name_stems(self) -> dict[str, frozenset[str]]:
        """The manifest's filename-to-sample map, shared by its shards."""
        return input_stems(self.files.values(), self, {})


def strip_modifiers(name: str) -> str:
    low = name.lower()
    for m in _LEADING_MODIFIERS:
        if low.startswith(m):
            return name[len(m):]
    return name


SHARED = "shared"
OWNED = "owned"
AMBIGUOUS = "ambiguous"


def attribute(name: str, stems: Mapping[str, frozenset[str]]) -> tuple[str, str | None]:
    """Whose product a file is, from the names of the files the producing step read.

    ``stems`` maps a run stem of the producer's input (``HeLa.rep1``) to the sample keys it
    stands for. The longest stem that prefixes the name at a boundary (``. _ -``) wins, after
    a leading ``interact-`` is dropped. Returns ``("owned", key)``, ``("shared", None)`` when no
    stem matches (a FASTA, a library: handed to every shard), or ``("ambiguous", None)`` when
    the winning stem stands for more than one sample (`/a/x`, `/b/x`)."""
    n = strip_modifiers(name).casefold()
    hits = [s for s in stems if has_key_prefix(n, s.casefold())]
    if not hits:
        return SHARED, None
    longest = max(len(s) for s in hits)
    keys = set().union(*(stems[s] for s in hits if len(s) == longest))
    if len(keys) == 1:
        return OWNED, next(iter(keys))
    return AMBIGUOUS, None


def input_stems(inputs: Iterable[str], samples: SampleSet,
                file_owner: Mapping[str, str]) -> dict[str, frozenset[str]]:
    """Run stem -> sample keys, for the files a step read. The owner of an input is exact
    where it is known (a manifest file, or a product of a step the caller has already
    attributed: a sharded step's, or an unsharded step's by its own inputs); otherwise the longest sample key that prefixes its name. An input
    nobody owns (a FASTA) adds nothing."""
    out: dict[str, set[str]] = {}
    for p in inputs:
        key = samples.key_of_file(p) or file_owner.get(p)
        if key is None:
            kind, key = attribute(Path(p).name, {k: frozenset({k}) for k in samples.keys})
            if kind != OWNED:
                continue
        name = Path(p).name
        # Search and validation use different pepXML suffixes for the same run.
        for suffix in (".pep.xml", ".pepxml"):
            if name.lower().endswith(suffix):
                name = strip_modifiers(name[:-len(suffix)])
                break
        out.setdefault(run_stem(name), set()).add(key)
    return {s: frozenset(v) for s, v in out.items()}


def report_table_owners(outs: Iterable[str], inputs: Iterable[str], output_dir: str,
                        experiments: Any, file_owner: Mapping[str, str]
                        ) -> dict[str, tuple[str, str | None]]:
    """Attribute report tables by the pepXML members of their actual experiment.

    A grouped psm.tsv has a fixed basename; its directory is the experiment,
    which may have a custom name. A group spanning samples cannot be given to
    a single-sample consumer. Ungrouped reports retain their shared tables.
    """
    from topdown_agent.service.specs import _report_experiments

    peps = [Path(p) for p in inputs if str(p).lower().endswith((".pepxml", ".pep.xml"))]
    groups = _report_experiments(peps, experiments)
    if not groups:
        return {}
    owners = {}
    for group, members in groups.items():
        keys = {file_owner.get(str(p)) for p in members}
        owners[path_key(str(Path(output_dir) / group))] = (
            (OWNED, next(iter(keys))) if len(keys) == 1 and None not in keys
            else (AMBIGUOUS, None))
    return {p: owners[path_key(str(Path(p).parent))] for p in outs
            if Path(p).name.lower() in {"psm.tsv", "peptide.tsv", "protein.tsv", "ion.tsv", "msstats.csv"}
            and path_key(str(Path(p).parent)) in owners}


#: Extensions of files a tool writes once per run (or per spectrum file). Such a file that
#: belongs to no sample is not a FASTA or a library, it is a product that lost its owner.
_PER_RUN_EXTS = (".pin", ".pepxml", ".pep.xml", ".mzml", ".mzxml", ".mgf", ".msalign", ".feature")


def unmatched_products(outs: Iterable[str], stems: Mapping[str, frozenset[str]]) -> list[str]:
    """Per-run files of an unsharded step that no sample owns (design 3.3 (4), PAIRING_UNMATCHED):
    handing them to every shard would let a single-valued slot take the first one."""
    return [p for p in outs
            if Path(p).name.lower().endswith(_PER_RUN_EXTS)
            and attribute(Path(p).name, stems)[0] == SHARED]


def split_products(outs: Iterable[str], stems: Mapping[str, frozenset[str]],
                   key: str) -> tuple[list[str], list[str]]:
    """(the products ``key`` takes, the files whose owner cannot be told) of an unsharded
    step: its own and the shared ones are taken, another sample's are not."""
    taken: list[str] = []
    unclear: list[str] = []
    for p in outs:
        kind, owner = attribute(Path(p).name, stems)
        if kind == AMBIGUOUS:
            unclear.append(p)
        elif kind == SHARED or owner == key:
            taken.append(p)
    return taken, unclear
