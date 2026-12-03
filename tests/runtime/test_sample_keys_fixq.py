"""FIX-Q: a sample key is the run's full main name, never the part before the first dot or a library name."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from topdown_agent.runtime.facts_batch import _derived_key
from topdown_agent.runtime.sharding import shard_key_clashes, shard_keys, shard_of


@pytest.mark.parametrize("names, keys", [
    (["HeLa.rep1.mzML", "HeLa.rep2.mzML", "HeLa.rep3.mzML"], ["HeLa.rep1", "HeLa.rep2", "HeLa.rep3"]),
    (["a.b.raw", "c.k1.d", "e.f.mzML.gz"], ["a.b", "c.k1", "e.f"]),
    (["plain.mzML", "x.mzML.gz", "y.raw"], ["plain", "x", "y"]),
])
def test_shard_keys_keep_dotted_sample_names(names: list[str], keys: list[str]) -> None:
    assert shard_keys(Path(n) for n in names) == keys


def test_dotted_samples_do_not_clash_and_own_their_files() -> None:
    files = [f"/d/HeLa.rep{i}.mzML" for i in (1, 2, 3)]
    assert shard_key_clashes(files) == []
    keys = shard_keys(Path(f) for f in files)
    assert shard_of(Path("/o/HeLa.rep2.pin"), keys) == "HeLa.rep2"
    assert shard_of(Path("/o/HeLa.rep2_percolator_target.tsv"), keys) == "HeLa.rep2"


def _node(*paths: str):
    return SimpleNamespace(inputs=[SimpleNamespace(path=p) for p in paths])


def test_derived_sample_key_is_not_the_library_name() -> None:
    a = _derived_key(_node("/lib/human.fasta", "/d/st_1.mzML"))
    b = _derived_key(_node("/lib/human.fasta", "/d/st_2.mzML"))
    assert (a, b) == ("st_1", "st_2")
    assert _derived_key(_node("/lib/human.fasta")) is None


def test_derived_sample_key_strips_every_run_extension() -> None:
    assert _derived_key(_node("/lib/h.fasta", "/d/HeLa.rep1.mzML.gz")) == "HeLa.rep1"
