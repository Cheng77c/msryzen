"""P0-2:分片 key 冲突在预检/提交阶段就拒;前缀配对加边界。"""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.runtime.sharding import select_shard, shard_of
from topdown_agent.templates.loader import validate as validate_template
from topdown_agent.templates.semantic_preflight import preflight_template


def _codes(report) -> list[str]:
    return [e.code for e in report.errors]


def _preflight(raw: list[str], tool: str = "msconvert", **step_extra):
    step = {"step_id": "s1", "tool": tool, "params": {}, **step_extra}
    tpl = validate_template({"id": "t", "label": "t", "description": "d", "steps": [step],
                             "edges": [], "schema_version": 1}, origin="user")
    return preflight_template(tpl, raw_paths=raw, submitting=True)


class TestShardKeyClashRefusedBeforeSubmit:
    def test_rep_suffixed_runs_are_accepted_as_three_samples(self):
        # FIX-Q: the key is the full main name, so HeLa.rep1/2/3 no longer share the key `HeLa`
        r = _preflight(["/d/HeLa.rep1.mzML", "/d/HeLa.rep2.mzML", "/d/HeLa.rep3.mzML"])
        assert "SHARD_KEY_CLASH" not in _codes(r)

    def test_same_basename_in_two_directories_is_refused(self):
        r = _preflight(["/a/x.mzML", "/b/x.mzML"])
        assert "INPUT_NAME_CLASH" in _codes(r)
        msg = next(e.message for e in r.errors if e.code == "INPUT_NAME_CLASH")
        assert "/a/x.mzML" in msg and "/b/x.mzML" in msg

    def test_case_and_unicode_variants_always_clash(self):
        from topdown_agent.templates import semantic_preflight as sp

        assert sp.input_name_clashes(["/a/A.mzML", "/b/a.mzML"])
        assert sp.input_name_clashes(["/a/\u00e9.mzML", "/b/e\u0301.mzML"])
        assert "INPUT_NAME_CLASH" in _codes(_preflight(["/a/A.mzML", "/b/a.mzML"]))
        assert "INPUT_NAME_CLASH" in _codes(_preflight(["/a/\u00e9.mzML", "/b/e\u0301.mzML"]))

    def test_distinct_runs_and_raw_plus_mzml_of_one_run_are_accepted(self):
        r = _preflight(["/d/s1.mzML", "/d/s2.mzML", "/d/s3.raw", "/d/s3.mzML"])
        assert "SHARD_KEY_CLASH" not in _codes(r) and "INPUT_NAME_CLASH" not in _codes(r)


class TestPrefixPairingBoundary:
    def test_A1_does_not_claim_A10_files(self):
        assert shard_of(Path("A10.pin"), ["A1", "A10"]) == "A10"
        assert shard_of(Path("A10.pin"), ["A1"]) is None

    @pytest.mark.parametrize("name", ["A1.pin", "A1_percolator_target.pin", "A1-x.pin", "A1"])
    def test_boundary_characters_still_pair(self, name):
        assert shard_of(Path(name), ["A1"]) == "A1"

    def test_select_shard_for_A1_excludes_A10(self):
        paths = [Path("A1.pin"), Path("A10.pin"), Path("shared.fasta")]
        got = select_shard(paths, "A1", ["A1", "A10"])
        assert Path("A10.pin") not in got and Path("A1.pin") in got

    @pytest.mark.xfail(reason="无清单的运行仍不支持'前缀在前'(interact-A1.pep.xml);有清单的运行见 tests/runtime/test_samples_pairing.py", strict=True)
    def test_prefix_first_names_pair_by_provenance_not_yet(self):
        assert shard_of(Path("interact-A1.pep.xml"), ["A1", "A10"]) == "A1"


def test_submit_path_accepts_dotted_sample_names():
    """/dag/submit (`submit_dag_oneshot`) runs this report through `raise_for_errors`."""
    _preflight(["/d/HeLa.rep1.mzML", "/d/HeLa.rep2.mzML"]).raise_for_errors()
