"""Fan-out keys for `map_over` branches.

Some tools turn one run into several: a pseudo-DDA deconvoluter splits a DIA mzML into
`<run>_Q1/_Q2/_Q3.mzML`, and downstream workflows search and rescore each separately.
Our DAG executed such a branch once, so a single-input rescorer — which takes one
`.pin` — got Q1 and Q2/Q3 were silently dropped.

A sharded step runs once per artifact of its `map_over` source. Everything
downstream in that branch pairs by *shard key*, the artifact's stem, which
survives the suffixes tools append (`_Q1.mzML` → `_Q1.pin` →
`_Q1_percolator_target.pin`). Inputs with no shard (the FASTA, a shared
library) are handed to every shard.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

# Files a tool writes alongside its real output: configs, logs, manifests.
# They carry no sample identity and must not spawn a shard of their own.
_SIDECAR_SUFFIXES = frozenset({
    ".log", ".params", ".txt", ".yml", ".yaml", ".json", ".cfg", ".conf",
})


#: What may follow a shard key in a file name that belongs to it: the end of
#: the name, an extension, or a `_` / `-` suffix (`_Q1`, `_percolator_target`).
#: Anything else — a digit, a letter — means a different run (`A1` vs `A10`).
_KEY_BOUNDARY = frozenset("._-")


def has_key_prefix(name: str, key: str) -> bool:
    """Whether file `name` starts with shard `key` at a boundary."""
    return name.startswith(key) and (len(name) == len(key) or name[len(key)] in _KEY_BOUNDARY)


def run_stem(name: str) -> str:
    """The run a spectra file stands for: `HeLa.rep1.mzML` → `HeLa.rep1`.

    `.mzML.gz` and friends lose both extensions. Files of one run in several
    formats (`s3.raw`, `s3.mzML`) and same-acquisition vendor sidecars (`s3.d` +
    `s3.u2`, `s3.wiff` + `s3.wiff.scan`) share a stem; `HeLa.rep1` and
    `HeLa.rep2` do not.
    """
    stem = name
    while True:
        low = stem.lower()
        compound = next((ext for ext in _COMPOUND_RUN_EXTS if len(stem) > len(ext) and low.endswith(ext)), None)
        if compound is not None:
            stem = stem[:-len(compound)]
            continue
        base, dot, ext = stem.rpartition(".")
        if not dot or not base or ext.lower() not in _RUN_EXTS:
            return stem
        stem = base


# Compound vendor sidecar suffixes that only belong to a raw file when paired
# (Sciex `.wiff.scan`, PSI-MS MS:1000562). Bare `.scan` is intentionally excluded.
_COMPOUND_RUN_EXTS = (".wiff.scan",)

# Open spectra and vendor acquisition / sidecar extensions (PSI-MS MS:1000560
# formats plus Bruker binary frame sidecars `.tdf_bin` / `.tsf_bin`).
_RUN_EXTS = frozenset({
    "gz", "zip",
    "mzml", "mzxml", "mz5", "mzmlb", "mgf",
    "raw", "d", "wiff", "wiff2",
    "baf", "u2", "tdf", "tdf_bin", "tsf", "tsf_bin", "yep", "lcd",
})


def shard_key(name: str) -> str:
    """The sample a file stands for: its full main name, not the part before the first dot.

    `HeLa.rep1.mzML` → `HeLa.rep1`, `x.mzML.gz` → `x`; a derived file such as
    `HeLa.rep1.pin` loses its one extension.
    """
    stem = run_stem(name)
    if stem != name:
        return stem
    base, dot, _ = name.rpartition(".")
    return base if dot and base else name


def shard_key_clashes(paths: Iterable[str | Path]) -> list[str]:
    """Runs that `shard_keys` would merge into one shard, as readable lines.

    The key is the file's full main name (`shard_key`), so only files whose keys
    coincide while their run stems differ clash. Two files of the *same* run
    (same stem) are not a clash.
    """
    by_key: dict[str, dict[str, str]] = {}
    for p in dict.fromkeys(str(x) for x in paths):
        name = Path(p).name
        by_key.setdefault(shard_key(name), {}).setdefault(run_stem(name), p)
    return [
        f"shard key '{key}' is shared by runs " + ", ".join(f"{stem} ({path})" for stem, path in runs.items())
        for key, runs in by_key.items() if len(runs) > 1
    ]


def shard_keys(outputs: Iterable[Path]) -> list[str]:
    """Shard key per artifact of the mapped step, in order, deduplicated.

    `map_over` names the spectra producer, so these artifacts are the runs
    themselves: one shard per mzML. (Mapping over the *search* instead looked
    natural but a DIA search writes five `<run>_rank*.pepXML` for a single run,
    which turned into five rescorer shards sharing one `.pin`.)
    """
    keys: list[str] = []
    for p in outputs:
        if p.suffix.lower() in _SIDECAR_SUFFIXES:
            continue
        key = shard_key(p.name)
        if key not in keys:
            keys.append(key)
    return keys


def shard_of(path: Path, keys: Iterable[str]) -> str | None:
    """Which shard an artifact belongs to, or None when it is shared.

    Longest match wins: with keys `run` and `run_Q1`, `run_Q1_extra.pin`
    belongs to `run_Q1`, not to the shorter prefix that also matches. A key
    only matches at a boundary (see `has_key_prefix`): `A1` does not claim `A10.pin`.
    """
    name = path.name
    matches = [k for k in keys if has_key_prefix(name, k)]
    return max(matches, key=len) if matches else None


def select_shard(paths: Iterable[Path], key: str, keys: Iterable[str]) -> list[Path]:
    """Inputs for one shard: its own artifacts plus everything unsharded."""
    keys = list(keys)
    return [p for p in paths if shard_of(p, keys) in (key, None)]
