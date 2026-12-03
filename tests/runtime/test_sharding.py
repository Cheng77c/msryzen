"""Fan-out keys: pair a sharded branch's artifacts across steps."""
from __future__ import annotations


from pathlib import Path

from topdown_agent.runtime.sharding import run_stem, shard_key_clashes, shard_keys, shard_of, select_shard


UMPIRE_OUT = [
    Path("/out/umpire/HeLa_R01_Q1.mzML"),
    Path("/out/umpire/HeLa_R01_Q2.mzML"),
    Path("/out/umpire/HeLa_R01_Q3.mzML"),
]


class TestShardKeys:
    def test_one_key_per_artifact_in_order(self):
        assert shard_keys(UMPIRE_OUT) == ["HeLa_R01_Q1", "HeLa_R01_Q2", "HeLa_R01_Q3"]

    def test_ignores_non_spectra_sidecars(self):
        outs = [*UMPIRE_OUT, Path("/out/umpire/diaumpire_se.params"),
                Path("/out/umpire/stdout.log")]
        assert shard_keys(outs) == ["HeLa_R01_Q1", "HeLa_R01_Q2", "HeLa_R01_Q3"]

    def test_deduplicates_repeated_stems(self):
        outs = [Path("/o/a_Q1.mzML"), Path("/o/a_Q1.mzML")]
        assert shard_keys(outs) == ["a_Q1"]

    def test_shards_are_the_spectrum_runs(self):
        """`map_over` names the spectra producer, so its outputs are the runs.

        Mapping over the search instead looked natural until a DIA search wrote
        five `<run>_rank*.pepXML` for one run — five Percolator shards sharing
        a single `.pin`.
        """
        assert shard_keys([Path("/o/convert/run.mzML")]) == ["run"]
        umpire = [Path(f"/o/umpire/run_Q{n}.mzML") for n in (1, 2, 3)]
        assert shard_keys(umpire) == ["run_Q1", "run_Q2", "run_Q3"]

    def test_empty_when_nothing_to_map(self):
        assert shard_keys([]) == []


class TestShardOf:
    def test_derived_artifacts_keep_their_shard(self):
        assert shard_of(Path("/o/search/HeLa_R01_Q1.pin"),
                        ["HeLa_R01_Q1", "HeLa_R01_Q2"]) == "HeLa_R01_Q1"

    def test_suffixed_artifacts_still_match(self):
        # percolator writes <stem>_percolator_target.pin
        assert shard_of(Path("/o/HeLa_R01_Q2_percolator_target.pin"),
                        ["HeLa_R01_Q1", "HeLa_R01_Q2"]) == "HeLa_R01_Q2"

    def test_longest_key_wins(self):
        # a plain stem must not swallow a longer, more specific one
        assert shard_of(Path("/o/run_Q1_extra.pin"), ["run", "run_Q1"]) == "run_Q1"

    def test_unrelated_artifact_has_no_shard(self):
        assert shard_of(Path("/o/combined.prot.xml"), ["HeLa_R01_Q1"]) is None


class TestAcquisitionRunStemAndSidecars:
    def test_vendor_sidecars_and_archives_collapse_to_same_run_stem(self):
        assert run_stem("run_1.d") == "run_1"
        assert run_stem("run_1.u2") == "run_1"
        assert run_stem("run_1.U2") == "run_1"
        assert run_stem("run_1.tsf") == "run_1"
        assert run_stem("run_1.tsf_bin") == "run_1"
        assert run_stem("run_1.tdf_bin") == "run_1"
        assert run_stem("run_1.yep") == "run_1"
        assert run_stem("run_1.lcd") == "run_1"
        assert run_stem("run_1.mz5") == "run_1"
        assert run_stem("run_1.mzmlb") == "run_1"
        assert run_stem("run_1.wiff.scan") == "run_1"
        assert run_stem("run_1.wiff.scan.gz") == "run_1"
        assert shard_key_clashes(["/d/run_1.d", "/d/run_1.u2"]) == []
        assert shard_key_clashes(["/d/run_1.wiff", "/d/run_1.wiff.scan"]) == []
        assert shard_keys([Path("/d/run_1.d"), Path("/d/run_1.u2")]) == ["run_1"]

    def test_equivalence_for_non_spectra_and_dotted_names(self):
        assert run_stem("HeLa.rep1.mzML.gz") == "HeLa.rep1"
        assert run_stem("HeLa.rep1.pin") == "HeLa.rep1.pin"
        assert run_stem("foo.scan") == "foo.scan"
        assert run_stem(".u2") == ".u2"
        assert run_stem(".wiff.scan") == ".wiff.scan"


class TestSelectShard:
    def test_keeps_matching_and_shard_free_inputs(self):
        paths = [
            Path("/o/search/HeLa_R01_Q1.pin"),
            Path("/o/search/HeLa_R01_Q2.pin"),
            Path("/o/db/target-decoy.fas"),      # shared, not sharded
        ]
        picked = select_shard(paths, "HeLa_R01_Q1", ["HeLa_R01_Q1", "HeLa_R01_Q2"])
        assert picked == [Path("/o/search/HeLa_R01_Q1.pin"),
                          Path("/o/db/target-decoy.fas")]
