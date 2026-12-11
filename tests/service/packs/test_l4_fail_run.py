"""Tests for L4 fail_run judging, artifact tail_bytes/when, single-run L4, and hook equivalences."""
from __future__ import annotations

import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import yaml

from topdown_agent.service import packs, runner
from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.packs.fields import Analyzer
from topdown_agent.service.result_checks import l4
from topdown_agent.service.result_checks.models import CheckStatus, L4Input
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service.toolpacks import ToolpackError


def _suite_doc(suite_id: str = "l4-fr-suite", version: str = "1.0.0") -> dict[str, Any]:
    return {
        "pack_schema": 1,
        "id": suite_id,
        "version": version,
        "pack_rev": 1,
        "license": {"spdx": "MIT", "redistributable": True},
        "platforms": {"linux-64": {"source": "link"}, "win-64": {"source": "link"}},
        "requires_types": ["_formats>=1"],
    }


def _meta_doc(tool_id: str = "l4-fr-tool", *, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "id": tool_id,
        "label": "L4 Fail-Run Demo",
        "summary": "Synthetic tool for L4 fail_run, tail_bytes, and when tests",
        "family": ["convert"],
        "binary": {"program": "demo-bin"},
        "supported_input_extensions": [".mzML"],
        "inputs": [{"role": "spectra", "type": "mzml", "extensions": [".mzML"]}],
        "outputs": [{"pattern": "*.mzML", "type": "mzml", "required": True}],
        "params": [
            {"name": "threads", "type": "int", "default": 1, "core": True, "min": 1},
            {"name": "zlib", "type": "bool", "default": True, "core": True},
            {"name": "numpress_linear", "type": "bool", "default": False},
            {"name": "numpress_pic", "type": "bool", "default": False},
            {"name": "numpress_slof", "type": "bool", "default": False},
            {"name": "numpress_all", "type": "bool", "default": False},
        ],
        "run": {
            "form": "command",
            "kind": "argv",
            "argv": {
                "param_style": "gnu",
                "inputs": [{"role": "spectra", "extensions": [".mzML"]}],
                "output": {"name": "out.mzML"},
            },
        },
    }
    if extra:
        doc.update(extra)
    return doc


def _build_pack(
    packs_root: Path,
    *,
    suite_id: str = "l4-fr-suite",
    version: str = "1.0.0",
    tool_id: str = "l4-fr-tool",
    meta_extra: dict[str, Any] | None = None,
    check_files: dict[str, str] | None = None,
    origin: str = "builtin",
) -> Any:
    suite_dir = packs_root / suite_id / version
    tool_dir = suite_dir / "tools" / tool_id
    tool_dir.mkdir(parents=True, exist_ok=True)
    suite_yaml = yaml.safe_dump(_suite_doc(suite_id, version), sort_keys=False)
    meta_yaml = yaml.safe_dump(_meta_doc(tool_id, extra=meta_extra), sort_keys=False)
    (suite_dir / "suite.yml").write_text(suite_yaml, encoding="utf-8")
    (tool_dir / "meta.yml").write_text(meta_yaml, encoding="utf-8")
    for rel_path, content in (check_files or {}).items():
        target = suite_dir / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    return packs.load_suite(
        suite_dir,
        origin=origin,  # type: ignore[arg-type] — synthetic test origin
        strict=True,
        platform="linux-64",
        packs_root=packs_root,
    )[tool_id]


def _py_writer(filename: str, body: str, *, log_line: str = "ok") -> Any:
    code = (
        "import pathlib; "
        f"print({log_line!r}); "
        f"(pathlib.Path({{out!r}}) / {filename!r}).write_text({body!r}, encoding='utf-8')"
    )
    return lambda _p, _i, out: [sys.executable, "-c", code.format(out=str(out))]


_VALID_MZML = '<?xml version="1.0" encoding="utf-8"?>\n<mzML id="s1"><binaryDataArray/></mzML>\n'
_TRUNCATED_MZML = '<?xml version="1.0" encoding="utf-8"?>\n<mzML id="s1"><run id="r1">\n'
_ZLIB_MZML = '<?xml version="1.0" encoding="utf-8"?>\n<mzML><cvParam accession="MS:1000574"/></mzML>\n'
_UNCOMP_MZML = '<?xml version="1.0" encoding="utf-8"?>\n<mzML><cvParam accession="MS:1000576"/></mzML>\n'


class TestChecksNewSchemaFields:
    @pytest.mark.parametrize(
        "checks_entry",
        [
            [{"id": "log_fail", "kind": "log_regex", "pattern": "OK", "fail_run": True}],
            [
                {
                    "id": "tail_ok",
                    "kind": "artifact",
                    "glob": "*.mzML",
                    "tail_bytes": 4096,
                    "match": "tail_block",
                    "require_contains": "</mzML>",
                    "fail_run": True,
                },
            ],
            [
                {
                    "id": "zlib_off",
                    "kind": "artifact",
                    "glob": "*.mzML",
                    "when": {"zlib": False},
                    "forbid_contains": "MS:1000574",
                    "fail_run": True,
                },
            ],
            [{"id": "script_gate", "kind": "script", "script": "checks/gate.py", "fail_run": True}],
            [{"id": "ref_gate", "file": "checks/art.yml", "fail_run": True}],
        ],
    )
    def test_valid_new_check_fields_accepted(self, tmp_path: Path, checks_entry: list[Any]) -> None:
        spec = _build_pack(tmp_path / "packs", meta_extra={"checks": checks_entry})
        assert spec.pack.meta["checks"] == checks_entry

    @pytest.mark.parametrize(
        "bad_entry",
        [
            {"id": "bad_fail_run", "kind": "log_regex", "pattern": "OK", "fail_run": "yes"},
            {"id": "bad_tail_zero", "kind": "artifact", "glob": "*.mzML", "tail_bytes": 0},
            {"id": "bad_tail_bool", "kind": "artifact", "glob": "*.mzML", "tail_bytes": True},
            {"id": "bad_tail_kind", "kind": "log_regex", "pattern": "OK", "tail_bytes": 128},
            {"id": "bad_match_no_tail", "kind": "artifact", "glob": "*.mzML", "match": "tail_block"},
            {"id": "bad_match_val", "kind": "artifact", "glob": "*.mzML", "tail_bytes": 64, "match": "whole"},
            {"id": "bad_when_empty", "kind": "artifact", "glob": "*.mzML", "when": {}},
            {"id": "bad_when_op", "kind": "artifact", "glob": "*.mzML", "when": {"zlib": {"unknown": True}}},
            {"id": "bad_when_undeclared", "kind": "artifact", "glob": "*.mzML", "when": {"ghost_param": True}},
            {"id": "bad_unknown_key", "kind": "artifact", "glob": "*.mzML", "extra_bogus": 1},
            {"file": "checks/art.yml", "unknown_ref_key": True},
        ],
    )
    def test_invalid_or_unknown_check_fields_rejected(self, tmp_path: Path, bad_entry: dict[str, Any]) -> None:
        with pytest.raises(ToolpackError):
            _build_pack(tmp_path / "packs", meta_extra={"checks": [bad_entry]})


class TestArtifactTailBytesAndWhen:
    def test_tail_bytes_reads_end_of_large_file_beyond_max_artifact_bytes(self, tmp_path: Path) -> None:
        spec = _build_pack(
            tmp_path / "packs",
            meta_extra={
                "checks": [
                    {
                        "id": "mz_closed",
                        "kind": "artifact",
                        "glob": "*.mzML",
                        "tail_bytes": 512,
                        "require_regex": r"</(?:indexed)?mzML>\s*$",
                        "message": "output is truncated (no closing tag)",
                        "fail_run": True,
                    },
                ],
            },
        )
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        closed_file = out_dir / "big_ok.mzML"
        closed_file.write_text("<mzML>\n" + ("<spectrum/>\n" * 600) + "</mzML>\n", encoding="utf-8")
        trunc_file = out_dir / "big_bad.mzML"
        trunc_file.write_text("<mzML>\n" + ("<spectrum/>\n" * 600) + "<partial", encoding="utf-8")

        tight = l4.L4Limits(max_artifact_bytes=1024)
        ok_inp = l4.L4Input(spec=spec, output_root=out_dir, output_files=(str(closed_file),), limits=tight)
        ok_res = l4.run_l4_checks(ok_inp)
        assert ok_res.results[0].status is CheckStatus.PASSED
        assert ok_res.results[0].fail_run is True

        bad_inp = l4.L4Input(spec=spec, output_root=out_dir, output_files=(str(trunc_file),), limits=tight)
        bad_res = l4.run_l4_checks(bad_inp)
        assert bad_res.results[0].status is CheckStatus.FAILED
        assert bad_res.results[0].fail_run is True
        assert "truncated" in bad_res.results[0].reason

    def test_tail_bytes_forbid_scans_only_tail_without_truncation_skip(self, tmp_path: Path) -> None:
        spec = _build_pack(
            tmp_path / "packs",
            meta_extra={
                "checks": [
                    {
                        "id": "no_tail_err",
                        "kind": "artifact",
                        "glob": "*.txt",
                        "tail_bytes": 256,
                        "forbid_contains": "TAIL_BAD",
                    },
                ],
            },
        )
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        art = out_dir / "data.txt"
        art.write_text("TAIL_BAD_IN_HEAD\n" + ("ok row\n" * 400) + "clean footer\n", encoding="utf-8")

        tight = l4.L4Limits(max_artifact_bytes=1024)
        res = l4.run_l4_checks(
            l4.L4Input(spec=spec, output_root=out_dir, output_files=(str(art),), limits=tight),
        )
        assert res.results[0].status is CheckStatus.PASSED

    def test_tail_block_matches_whole_tail_and_equals_mz_file_closed(self, tmp_path: Path) -> None:
        from topdown_agent.service.hookkit import mz_file_closed

        spec = _build_pack(
            tmp_path / "packs",
            meta_extra={
                "checks": [
                    {
                        "id": "mzml_closed",
                        "kind": "artifact",
                        "glob": "*.mzML",
                        "tail_bytes": 4096,
                        "match": "tail_block",
                        "require_regex": r"</(?:(?:indexed)?mzML|mzXML)>\s*$",
                        "fail_run": True,
                    },
                ],
            },
        )
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        cases = [
            ("plain_closed.mzML", "<mzML><run/></mzML>\n"),
            (
                "indexed_closed.mzML",
                "<indexedmzML><mzML><run/></mzML>\n<indexList/><fileChecksum>0</fileChecksum>\n</indexedmzML>  \r\n",
            ),
            (
                "i03_fixture.mzML",
                'product\n<peptideprophet_result probability="0.99"/>\n</indexedmzML>\n</mzML>\n</mzXML>\n',
            ),
            (
                "trunc_in_index.mzML",
                '<indexedmzML><mzML><run/></mzML>\n<indexList count="1">\n  <index name="spectrum">',
            ),
            ("trunc_in_checksum.mzML", "<indexedmzML><mzML><run/></mzML>\n<indexList/>\n<fileChecksum>ab"),
            ("trailing_junk.mzML", "<mzML><run/></mzML>\n<!-- trailing -->"),
            ("wrong_case.mzML", "<mzML><run/></mzml>\n"),
            ("empty.mzML", ""),
            ("large_closed.mzML", "<indexedmzML><mzML>\n" + ("<s/>\n" * 2000) + "</mzML><indexList/></indexedmzML>\n"),
            (
                "large_trunc_index.mzML",
                "<indexedmzML><mzML>\n" + ("<s/>\n" * 2000) + "</mzML>\n<indexList count='1'>",
            ),
        ]
        for name, body in cases:
            f = out_dir / name
            f.write_text(body, encoding="utf-8")
            res = l4.run_l4_checks(l4.L4Input(spec=spec, output_root=out_dir, output_files=(str(f),))).results[0]
            expected_pass = mz_file_closed(f)
            assert (res.status is CheckStatus.PASSED) is expected_pass, f"mismatch on {name}: {res}"

    def test_forbid_match_streams_past_max_log_bytes_and_handles_cr_and_chunk_boundary(self, tmp_path: Path) -> None:
        spec = _build_pack(
            tmp_path / "packs",
            meta_extra={
                "checks": [
                    {
                        "id": "no_err",
                        "kind": "log_regex",
                        "mode": "forbid_match",
                        "pattern": r"Conversion failed for \d+ runs? in .+",
                        "fail_run": True,
                    },
                    {
                        "id": "capped_no_err",
                        "kind": "log_regex",
                        "mode": "forbid_match",
                        "pattern": r"LATE_CAP_ERR",
                        "max_bytes": 512,
                    },
                ],
            },
        )
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        tight = l4.L4Limits(max_log_bytes=1024, max_line_bytes=2048)

        clean_log = out_dir / "clean.log"
        clean_log.write_text("writing spectra: 1/9999\r" * 4000, encoding="utf-8")
        clean_res = l4.run_l4_checks(l4.L4Input(spec=spec, output_root=out_dir, log_file=clean_log, limits=tight))
        assert clean_res.results[0].status is CheckStatus.PASSED
        assert clean_res.results[1].status is CheckStatus.SKIPPED

        boundary_log = out_dir / "boundary.log"
        # Place the forbidden line straddling the 64 KiB streaming chunk boundary after CR-delimited progress.
        prefix = "writing spectra: 1/9999\r" * 2730
        pad = "x" * max(0, (64 << 10) - len(prefix) - 10)
        boundary_log.write_text(prefix + pad + "\rConversion failed for 1 run in late.raw\n", encoding="utf-8")
        bad_res = l4.run_l4_checks(l4.L4Input(spec=spec, output_root=out_dir, log_file=boundary_log, limits=tight))
        assert bad_res.results[0].status is CheckStatus.FAILED

    def test_artifact_when_reuses_param_rules_predicates_and_defaults(self, tmp_path: Path) -> None:
        spec = _build_pack(
            tmp_path / "packs",
            meta_extra={
                "checks": [
                    {
                        "id": "forbid_zlib_when_off",
                        "kind": "artifact",
                        "glob": "*.mzML",
                        "when": {"zlib": False},
                        "forbid_contains": "MS:1000574",
                        "fail_run": True,
                    },
                    {
                        "id": "forbid_uncompressed_when_zlib_on",
                        "kind": "artifact",
                        "glob": "*.mzML",
                        "when": {"zlib": True, "numpress_linear": {"truthy": False}},
                        "forbid_contains": "MS:1000576",
                        "fail_run": True,
                    },
                ],
            },
        )
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        zlib_file = out_dir / "z.mzML"
        zlib_file.write_text(_ZLIB_MZML, encoding="utf-8")

        # Default zlib=True, numpress_linear=False: only second check applies and passes.
        res_default = l4.run_l4_checks(
            l4.L4Input(spec=spec, output_root=out_dir, output_files=(str(zlib_file),), params={}),
        )
        assert [r.name for r in res_default.results] == ["forbid_uncompressed_when_zlib_on"]
        assert res_default.results[0].status is CheckStatus.PASSED

        # Explicit zlib=False: first check applies and fails on MS:1000574.
        res_off = l4.run_l4_checks(
            l4.L4Input(spec=spec, output_root=out_dir, output_files=(str(zlib_file),), params={"zlib": False}),
        )
        assert [r.name for r in res_off.results] == ["forbid_zlib_when_off"]
        assert res_off.results[0].status is CheckStatus.FAILED

        # zlib=True + numpress_linear=True: neither check applies.
        res_numpress = l4.run_l4_checks(
            l4.L4Input(
                spec=spec,
                output_root=out_dir,
                output_files=(str(zlib_file),),
                params={"zlib": True, "numpress_linear": True},
            ),
        )
        assert res_numpress.results == ()


class TestFailRunJudgingAndSingleExecution:
    @pytest.mark.asyncio
    async def test_fail_run_check_failed_fails_run_with_output_validation_failed(self, tmp_path: Path) -> None:
        base_spec = _build_pack(
            tmp_path / "packs",
            meta_extra={
                "checks": [
                    {
                        "id": "require_marker",
                        "kind": "log_regex",
                        "mode": "require_match",
                        "pattern": "CONVERSION_OK",
                        "message": "conversion marker missing from log",
                        "fail_run": True,
                    },
                ],
            },
        )
        out_dir = tmp_path / "run_fail"
        out_dir.mkdir()
        spec = replace(base_spec, build_command=_py_writer("a.mzML", _VALID_MZML, log_line="no marker here"))

        res = await runner.run_tool_process(spec, (), out_dir, {"binary_path": sys.executable}, ToolServiceConfig())
        assert res.status == "failed"
        assert res.error_code == "OUTPUT_VALIDATION_FAILED"
        assert res.output_files == ()
        assert "conversion marker missing from log" in (res.error_message or "")
        l4_checks = res.metadata["execution"]["l4_checks"]
        assert l4_checks[0]["name"] == "require_marker"
        assert l4_checks[0]["status"] == "failed"

    @pytest.mark.asyncio
    async def test_non_fail_run_check_failed_keeps_completed_and_downgrades_verification(self, tmp_path: Path) -> None:
        base_spec = _build_pack(
            tmp_path / "packs",
            meta_extra={
                "checks": [
                    {
                        "id": "advisory_marker",
                        "kind": "log_regex",
                        "mode": "require_match",
                        "pattern": "NICE_TO_HAVE",
                        "message": "advisory marker absent",
                    },
                ],
            },
        )
        out_dir = tmp_path / "run_advisory"
        out_dir.mkdir()
        spec = replace(base_spec, build_command=_py_writer("a.mzML", _VALID_MZML, log_line="done"))

        res = await runner.run_tool_process(spec, (), out_dir, {"binary_path": sys.executable}, ToolServiceConfig())
        assert res.status == "completed"
        assert res.error_code is None
        execution = res.metadata["execution"]
        assert execution["l4_checks"][0]["status"] == "failed"
        assert execution["verification"]["status"] == "unverified"

    @pytest.mark.asyncio
    async def test_file_ref_fail_run_propagates_to_verdict(self, tmp_path: Path) -> None:
        check_yml = yaml.safe_dump(
            {
                "id": "must_close",
                "kind": "artifact",
                "glob": "*.mzML",
                "tail_bytes": 512,
                "require_contains": "</mzML>",
            },
            sort_keys=False,
        )
        base_spec = _build_pack(
            tmp_path / "packs",
            meta_extra={"checks": [{"file": "checks/close.yml", "fail_run": True}]},
            check_files={"checks/close.yml": check_yml},
        )
        out_dir = tmp_path / "run_ref"
        out_dir.mkdir()
        spec = replace(base_spec, build_command=_py_writer("a.mzML", _TRUNCATED_MZML))

        res = await runner.run_tool_process(spec, (), out_dir, {"binary_path": sys.executable}, ToolServiceConfig())
        assert res.status == "failed"
        assert res.error_code == "OUTPUT_VALIDATION_FAILED"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("fail_run", [True, False])
    async def test_fail_run_checker_error_fails_closed_while_non_fail_run_stays_completed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_run: bool,
    ) -> None:
        base_spec = _build_pack(
            tmp_path / "packs",
            meta_extra={
                "checks": [
                    {
                        "id": "boom_check",
                        "kind": "log_regex",
                        "mode": "require_match",
                        "pattern": "OK",
                        **({"fail_run": True} if fail_run else {}),
                    },
                ],
            },
        )
        out_dir = tmp_path / "run_err"
        out_dir.mkdir()
        spec = replace(base_spec, build_command=_py_writer("a.mzML", _VALID_MZML, log_line="OK"))

        def _boom(_decl: Any, _inp: Any) -> Any:
            raise RuntimeError("simulated l4 crash")

        monkeypatch.setattr(l4, "_run_log_regex", _boom)

        res = await runner.run_tool_process(spec, (), out_dir, {"binary_path": sys.executable}, ToolServiceConfig())
        if fail_run:
            assert res.status == "failed"
            assert res.error_code == "OUTPUT_VALIDATION_FAILED"
            assert res.output_files == ()
            assert "boom_check" in (res.error_message or "")
            assert "error" in (res.error_message or "").lower()
        else:
            assert res.status == "completed"
            assert res.error_code is None
            assert res.metadata["execution"]["l4_checks"][0]["status"] == "error"
            assert res.metadata["execution"]["verification"]["status"] == "unverified"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("fail_run", [True, False])
    async def test_fail_run_skipped_missing_log_fails_closed_while_non_fail_run_stays_completed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_run: bool,
    ) -> None:
        base_spec = _build_pack(
            tmp_path / "packs",
            meta_extra={
                "checks": [
                    {
                        "id": "log_gate",
                        "kind": "log_regex",
                        "mode": "require_match",
                        "pattern": "OK",
                        **({"fail_run": True} if fail_run else {}),
                    },
                ],
            },
        )
        out_dir = tmp_path / "run_missing_log"
        out_dir.mkdir()
        spec = replace(base_spec, build_command=_py_writer("a.mzML", _VALID_MZML, log_line="OK"))

        orig_run = l4.run_l4_checks

        def _without_log(inp: l4.L4Input) -> l4.L4RunResult:
            return orig_run(replace(inp, log_file=None))

        monkeypatch.setattr(l4, "run_l4_checks", _without_log)

        res = await runner.run_tool_process(spec, (), out_dir, {"binary_path": sys.executable}, ToolServiceConfig())
        if fail_run:
            assert res.status == "failed"
            assert res.error_code == "OUTPUT_VALIDATION_FAILED"
            assert res.output_files == ()
            assert "log_gate" in (res.error_message or "")
            assert "skip" in (res.error_message or "").lower() or "verify" in (res.error_message or "").lower()
        else:
            assert res.status == "completed"
            assert res.error_code is None
            assert res.metadata["execution"]["l4_checks"][0]["status"] == "skipped"
            assert res.metadata["execution"]["verification"]["status"] == "unverified"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("fail_run", [True, False])
    async def test_fail_run_skipped_truncated_forbid_artifact_fails_closed(
        self, tmp_path: Path, fail_run: bool,
    ) -> None:
        base_spec = _build_pack(
            tmp_path / "packs",
            meta_extra={
                "checks": [
                    {
                        "id": "forbid_bad",
                        "kind": "artifact",
                        "glob": "*.mzML",
                        "forbid_contains": "BAD_TOKEN",
                        "max_bytes": 32,
                        **({"fail_run": True} if fail_run else {}),
                    },
                ],
            },
        )
        out_dir = tmp_path / "run_trunc"
        out_dir.mkdir()
        big_mzml = '<?xml version="1.0" encoding="utf-8"?>\n<mzML id="s1">' + ("<s/>" * 50) + "</mzML>\n"
        spec = replace(base_spec, build_command=_py_writer("a.mzML", big_mzml))

        res = await runner.run_tool_process(spec, (), out_dir, {"binary_path": sys.executable}, ToolServiceConfig())
        if fail_run:
            assert res.status == "failed"
            assert res.error_code == "OUTPUT_VALIDATION_FAILED"
            assert res.output_files == ()
            assert "forbid_bad" in (res.error_message or "")
            assert "truncat" in (res.error_message or "").lower()
        else:
            assert res.status == "completed"
            assert res.error_code is None
            assert res.metadata["execution"]["l4_checks"][0]["status"] == "skipped"
            assert res.metadata["execution"]["verification"]["status"] == "unverified"

    @pytest.mark.asyncio
    async def test_l4_checks_run_exactly_once_even_with_analyzers(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        calls = 0
        orig = l4.run_l4_checks

        def _counting_run(inp: l4.L4Input) -> l4.L4RunResult:
            nonlocal calls
            calls += 1
            return orig(inp)

        monkeypatch.setattr(l4, "run_l4_checks", _counting_run)

        base_spec = _build_pack(
            tmp_path / "packs",
            meta_extra={
                "checks": [
                    {
                        "id": "sig_fact",
                        "kind": "log_regex",
                        "mode": "facts_only",
                        "pattern": r"SIG=(\d+)",
                        "fact_key": "sig_info",
                        "extract": [{"pattern": r"SIG=(?P<n>\d+)", "types": {"n": "int"}}],
                    },
                ],
            },
        )
        # Attach a dummy analyzer declaration that won't match any output, forcing post.py into the analyzer branch.
        spec_with_analyzer = replace(
            base_spec,
            analyzers=(Analyzer(analyzer="nonexistent", files=(".never",)),),
            build_command=_py_writer("a.mzML", _VALID_MZML, log_line="SIG=42"),
        )
        out_dir = tmp_path / "run_once"
        out_dir.mkdir()

        res = await runner.run_tool_process(
            spec_with_analyzer, (), out_dir, {"binary_path": sys.executable}, ToolServiceConfig(),
        )
        assert res.status == "completed"
        assert res.metadata["execution"]["facts"]["sig_info"] == {"n": 42}
        assert calls == 1


class TestRealHookEquivalences:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("content", "expect_failed"),
        [
            (_VALID_MZML, False),
            (_TRUNCATED_MZML, True),
        ],
    )
    async def test_equivalence_msconvert_verify_run_truncated_mzml(
        self, tmp_path: Path, content: str, expect_failed: bool,
    ) -> None:
        """Equivalence: artifact tail_bytes + fail_run matches msconvert verify_run on closed vs truncated mzML."""
        base_spec = _build_pack(
            tmp_path / "packs",
            tool_id="synth-conv",
            meta_extra={
                "checks": [
                    {
                        "id": "mz_closed",
                        "kind": "artifact",
                        "glob": "*.mzML",
                        "tail_bytes": 4096,
                        "require_regex": r"</(?:indexed)?mzML>\s*$",
                        "message": "output is truncated (no closing tag)",
                        "fail_run": True,
                    },
                ],
            },
        )
        out_dir = tmp_path / "run"
        out_dir.mkdir()
        spec = replace(base_spec, build_command=_py_writer("sample.mzML", content))

        res = await runner.run_tool_process(spec, (), out_dir, {"binary_path": sys.executable}, ToolServiceConfig())
        out_file = out_dir / "sample.mzML"
        log_file = Path(res.log_file)
        real_l4 = l4.run_l4_checks(
            L4Input(
                spec=TOOL_SPECS["msconvert"],
                output_root=out_dir,
                output_files=(str(out_file),),
                log_file=log_file,
            ),
        )
        failed = [r for r in real_l4.results if r.status is not CheckStatus.PASSED]

        # Frozen expectation of the former msconvert hooks.py::verify_run.
        assert bool(failed) is expect_failed
        if expect_failed:
            assert res.status == "failed"
            assert res.error_code == "OUTPUT_VALIDATION_FAILED"
            assert "output is truncated (no closing tag)" in (res.error_message or "")
            assert any(r.fail_run and "output is truncated (no closing tag)" in r.reason for r in failed)
        else:
            assert res.status == "completed"
            assert res.error_code is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("params", "content", "expect_failed"),
        [
            ({"zlib": False}, _ZLIB_MZML, True),
            ({"zlib": False}, _UNCOMP_MZML, False),
            ({"zlib": True}, _ZLIB_MZML, False),
            ({"zlib": True}, _UNCOMP_MZML, True),
            ({"zlib": True, "numpress_linear": True}, _UNCOMP_MZML, False),
        ],
    )
    async def test_equivalence_msconvert_verify_params_compression(
        self, tmp_path: Path, params: dict[str, Any], content: str, expect_failed: bool,
    ) -> None:
        """Equivalence: artifact when + fail_run matches msconvert verify_params across zlib/numpress settings."""
        base_spec = _build_pack(
            tmp_path / "packs",
            tool_id="synth-conv-params",
            meta_extra={
                "checks": [
                    {
                        "id": "zlib_off_check",
                        "kind": "artifact",
                        "glob": "*.mzML",
                        "when": {"zlib": False},
                        "forbid_contains": "MS:1000574",
                        "message": "请求的压缩设置与输出不一致（请求 zlib=关闭）",
                        "fail_run": True,
                    },
                    {
                        "id": "zlib_on_check",
                        "kind": "artifact",
                        "glob": "*.mzML",
                        "when": {
                            "zlib": True,
                            "numpress_linear": {"truthy": False},
                            "numpress_pic": {"truthy": False},
                            "numpress_slof": {"truthy": False},
                            "numpress_all": {"truthy": False},
                        },
                        "forbid_contains": "MS:1000576",
                        "message": "请求的压缩设置与输出不一致（请求 zlib=开启）",
                        "fail_run": True,
                    },
                ],
            },
        )
        out_dir = tmp_path / "run"
        out_dir.mkdir()
        spec = replace(base_spec, build_command=_py_writer("sample.mzML", content))

        res = await runner.run_tool_process(
            spec, (), out_dir, {"binary_path": sys.executable, **params}, ToolServiceConfig(),
        )
        out_file = out_dir / "sample.mzML"
        real_l4 = l4.run_l4_checks(
            L4Input(
                spec=TOOL_SPECS["msconvert"],
                output_root=out_dir,
                output_files=(str(out_file),),
                log_file=Path(res.log_file),
                params=params,
            ),
        )
        failed = [r for r in real_l4.results if r.status is not CheckStatus.PASSED]

        # Frozen expectation of the former msconvert hooks.py::verify_params.
        assert bool(failed) is expect_failed
        if expect_failed:
            assert res.status == "failed"
            assert res.error_code == "OUTPUT_VALIDATION_FAILED"
            assert "请求的压缩设置与输出不一致" in (res.error_message or "")
            assert any(r.fail_run and "请求的压缩设置与输出不一致" in r.reason for r in failed)
        else:
            assert res.status == "completed"
            assert res.error_code is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("xml_body", "expect_failed"),
        [
            ("<msms_pipeline_analysis><peptideprophet_result probability='0.99'/></msms_pipeline_analysis>\n", False),
            ("<msms_pipeline_analysis><search_hit/></msms_pipeline_analysis>\n", True),
        ],
    )
    async def test_equivalence_peptideprophet_verify_run(
        self, tmp_path: Path, xml_body: str, expect_failed: bool,
    ) -> None:
        """Equivalence: artifact scope=any + fail_run matches peptideprophet hooks.py::verify_run."""
        base_spec = _build_pack(
            tmp_path / "packs",
            tool_id="synth-pp",
            meta_extra={
                "outputs": [{"pattern": "*.pep.xml", "type": "pepxml", "required": True}],
                "checks": [
                    {
                        "id": "scored_psms",
                        "kind": "artifact",
                        "glob": "*.pep.xml",
                        "scope": "any",
                        "require_contains": "<peptideprophet_result",
                        "message": "PeptideProphet scored no PSMs",
                        "fail_run": True,
                    },
                ],
            },
        )
        out_dir = tmp_path / "run"
        out_dir.mkdir()
        spec = replace(base_spec, build_command=_py_writer("interact.pep.xml", xml_body))

        res = await runner.run_tool_process(spec, (), out_dir, {"binary_path": sys.executable}, ToolServiceConfig())
        out_file = out_dir / "interact.pep.xml"
        real_l4 = l4.run_l4_checks(
            L4Input(
                spec=TOOL_SPECS["peptideprophet"],
                output_root=out_dir,
                output_files=(str(out_file),),
                log_file=Path(res.log_file),
            ),
        )

        # Frozen expectation of the former peptideprophet hooks.py::verify_run.
        if expect_failed:
            assert res.status == "failed"
            assert res.error_code == "OUTPUT_VALIDATION_FAILED"
            assert "PeptideProphet scored no PSMs" in (res.error_message or "")
            assert real_l4.results[0].status is CheckStatus.FAILED
            assert real_l4.results[0].fail_run is True
            assert "PeptideProphet scored no PSMs" in real_l4.results[0].reason
        else:
            assert res.status == "completed"
            assert res.error_code is None
            assert real_l4.results[0].status is CheckStatus.PASSED


def test_exec_script_subprocess_tolerates_slow_reap_after_kill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.service.result_checks import l4_script
    from topdown_agent.service.result_checks.models import L4Limits

    class _FakeProc:
        pid = 999999
        stdin = stdout = stderr = None

        def __init__(self) -> None:
            self.calls = 0
            self.killed = False

        def poll(self):
            return -9 if self.killed else None

        def kill(self) -> None:
            self.killed = True

        def wait(self, timeout: float | None = None) -> int:
            self.calls += 1
            if self.calls <= 2:
                raise subprocess.TimeoutExpired(["demo"], timeout or 0.1)
            self.killed = True
            return -9

    monkeypatch.setattr(l4_script.subprocess, "Popen", lambda *a, **kw: _FakeProc())
    monkeypatch.setattr(l4_script, "_kill_proc_tree", lambda proc: None)
    rc, _, _, _, timed_out = l4_script._exec_script_subprocess(
        ["demo"], b"{}", cwd=tmp_path, timeout_s=0.1, limits=L4Limits(), env=None,
    )
    assert timed_out is True
    assert rc == -9


def test_exec_script_subprocess_shares_join_deadline_across_threads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.service.result_checks import l4_script
    from topdown_agent.service.result_checks.models import L4Limits

    clock = [100.0]
    seen_timeouts: list[float | None] = []

    class _FakeProc:
        pid = 999999
        stdin = stdout = stderr = None

        def __init__(self) -> None:
            self.calls = 0

        def poll(self):
            return None

        def wait(self, timeout: float | None = None) -> int:
            self.calls += 1
            if self.calls == 1:
                raise subprocess.TimeoutExpired(["demo"], timeout or 0.1)
            return -9

    class _RecordingThread:
        def __init__(self, target=None, args=(), daemon=False) -> None:
            pass

        def start(self) -> None:
            pass

        def join(self, timeout: float | None = None) -> None:
            seen_timeouts.append(timeout)
            if timeout is not None:
                clock[0] += timeout

    monkeypatch.setattr(l4_script.subprocess, "Popen", lambda *a, **kw: _FakeProc())
    monkeypatch.setattr(l4_script, "_kill_proc_tree", lambda proc: None)
    monkeypatch.setattr(l4_script.threading, "Thread", _RecordingThread)
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    l4_script._exec_script_subprocess(
        ["demo"], b"{}", cwd=tmp_path, timeout_s=0.1, limits=L4Limits(), env=None,
    )
    assert len(seen_timeouts) == 3
    assert sum(t or 0.0 for t in seen_timeouts) <= 2.01
