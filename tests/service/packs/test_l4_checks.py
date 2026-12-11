"""Tests for L4 tool-specific checks, sandboxed script execution, status, and facts merge."""
from __future__ import annotations

import os
import textwrap
import time
from pathlib import Path
from typing import Any

import pytest
import yaml

from topdown_agent.service import facts as facts_mod
from topdown_agent.service import modification_contract, packs, toolsandbox
from topdown_agent.service.result_checks import (
    CheckLayer,
    CheckResult,
    CheckStatus,
    DomainCheckInput,
    VerificationStatus,
    determine_verification_status,
)
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service.toolpacks import ToolpackError


def _suite_doc(suite_id: str = "l4-suite", version: str = "1.0.0") -> dict[str, Any]:
    return {
        "pack_schema": 1, "id": suite_id, "version": version, "pack_rev": 1,
        "license": {"spdx": "MIT", "redistributable": True},
        "platforms": {"linux-64": {"source": "link"}, "win-64": {"source": "link"}},
        "requires_types": ["_formats>=1"],
    }


def _meta_doc(tool_id: str = "l4-tool", *, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "id": tool_id, "label": "L4 Demo Tool", "summary": "Synthetic tool for L4 check runner tests",
        "family": ["top-down", "convert"], "binary": {"program": "demo-bin"}, "supported_input_extensions": [".mzML"],
        "inputs": [{"role": "spectra", "type": "mzml", "extensions": [".mzML"]}],
        "outputs": [{"pattern": "*.tsv", "type": "tsv", "required": True}],
        "params": [{"name": "threads", "type": "int", "default": 1, "core": True, "min": 1, "description": "Threads"}],
        "run": {
            "form": "command", "kind": "argv",
            "argv": {
                "param_style": "gnu",
                "inputs": [{"role": "spectra", "extensions": [".mzML"]}],
                "output": {"name": "out.tsv"},
            },
        },
    }
    if extra:
        doc.update(extra)
    return doc


def _build_pack(
    packs_root: Path, *, suite_id: str = "l4-suite", version: str = "1.0.0", tool_id: str = "l4-tool",
    meta_extra: dict[str, Any] | None = None, check_files: dict[str, str] | None = None, origin: str = "builtin",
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
        suite_dir, origin=origin,  # type: ignore[arg-type] — test parametrized origins
        strict=True, platform="linux-64", packs_root=packs_root,
    )[tool_id]


def _mod_log_yaml() -> str:
    return yaml.safe_dump(
        {
            "id": "mods_loaded",
            "kind": "modifications_log",
            "stage_markers": [
                {
                    "match": "Zero unexpected shift search - ",
                    "suffixes": ["started.", "finished."],
                    "stage": "zero_shift",
                },
                {
                    "match": "Variable PTM search - ",
                    "suffixes": ["started.", "finished."],
                    "stage": "variable_ptm",
                },
            ],
            "sections": {
                "Variable": {"begin": "Variable modifications BEGIN", "end": "Variable modifications END"},
                "Fixed": {"begin": "Fixed modifications BEGIN", "end": "Fixed modifications END"},
                "Localization": {
                    "begin": "Localization modifications BEGIN",
                    "end": "Localization modifications END",
                },
            },
            "row_regex": (
                r"^\s*(?P<name>.*?)\s+"
                r"(?P<mass>[+-]?(?:\d*\.)?\d+(?:[eE][+-]?\d+)?)\s+"
                r"(?P<residues>[A-Z*]+)\s*$"
            ),
        },
        sort_keys=False,
    )


def _mod_meta_extra() -> dict[str, Any]:
    return {
        "params": [
            {"name": "threads", "type": "int", "default": 1, "core": True, "min": 1, "description": "Threads"},
            {"name": "fixed_mod", "type": "str", "default": "", "description": "Fixed mod"},
            {"name": "variable_ptm_num", "type": "int", "default": 3, "min": 0, "description": "Max var PTMs"},
            {"name": "variable_ptm_file_name", "type": "str", "default": "", "description": "Var PTM file"},
        ],
        "modifications": {
            "params": ["fixed_mod", "variable_ptm_num", "variable_ptm_file_name"],
            "limit_param": "variable_ptm_num",
            "engine_default_limit": 3,
            "definitions": [{"param": "variable_ptm_file_name", "as": "value"}],
            "tables": [
                {"param": "variable_ptm_file_name", "role": "variable"},
                {"param": "fixed_mod", "role": "fixed"},
            ],
            "builtin_definitions": {
                "C57": {
                    "name": "Carbamidomethylation",
                    "mass": 57.021464,
                    "residues": "C",
                    "position": "any",
                    "unimod_id": -1,
                },
            },
            "evidence": "checks/mods_loaded.yml",
            "files": ["fixed_mod", "variable_ptm_file_name"],
        },
    }


def _res(layer: CheckLayer, status: CheckStatus, name: str = "chk") -> CheckResult:
    return CheckResult(layer=layer, name=name, status=status, reason=str(status))


class TestChecksSchema:
    @pytest.mark.parametrize(
        "checks_entry",
        [
            ["checks/log.yml"],
            [{"id": "custom.log_check", "file": "checks/log.yml"}],
            [{"id": "log_ok", "kind": "log_regex", "pattern": "Done", "mode": "require_match"}],
            [{"id": "score_present", "kind": "artifact", "glob": "*.pep.xml", "require_contains": "<score"}],
            [
                {
                    "id": "mods_loaded",
                    "kind": "modifications_log",
                    "sections": {"Variable": {"begin": "V BEGIN", "end": "V END"}},
                    "row_regex": r"^(?P<name>\S+)\s+(?P<mass>[0-9.]+)\s+(?P<residues>[A-Z*]+)$",
                }
            ],
            [{"id": "verify_script", "kind": "script", "script": "checks/verify.py", "timeout_seconds": 15}],
        ],
    )
    def test_valid_checks_declarations_pass_schema(
        self, tmp_path: Path, checks_entry: list[Any],
    ) -> None:
        spec = _build_pack(tmp_path, meta_extra={"checks": checks_entry})
        assert spec.pack is not None
        assert spec.pack.meta["checks"] == checks_entry

    @pytest.mark.parametrize(
        ("bad_checks", "match"),
        [
            (["../escape.yml"], "checks"),
            (["checks/../escape.yml"], "checks"),
            ([{"id": "bad", "file": "/etc/passwd.yml"}], "checks"),
            ([{"id": "bad", "kind": "unknown_kind"}], "checks"),
            ([{"id": "bad", "kind": "log_regex"}], "checks"),
            ([{"id": "bad", "kind": "artifact", "glob": "*.tsv", "unexpected_key": 1}], "checks"),
            ([{"id": "bad", "kind": "script", "script": "/bin/sh"}], "checks"),
            ([{"id": "bad", "kind": "script", "script": "checks/ok.py", "interpreter": "perl"}], "checks"),
        ],
    )
    def test_invalid_checks_declarations_fail_schema(
        self, tmp_path: Path, bad_checks: list[Any], match: str,
    ) -> None:
        with pytest.raises(ToolpackError, match=match):
            _build_pack(tmp_path, meta_extra={"checks": bad_checks})


class TestDeclarativeL4Checks:
    def test_log_regex_modes_and_yaml_file_ref(self, tmp_path: Path) -> None:
        from topdown_agent.service.result_checks.l4 import L4Input, run_l4_checks

        check_yaml = yaml.safe_dump(
            {
                "id": "no_fatal_warning",
                "kind": "log_regex",
                "mode": "forbid_match",
                "pattern": r"Conversion failed for \d+ runs?",
                "message": "conversion failure reported in log",
            },
            sort_keys=False,
        )
        spec = _build_pack(
            tmp_path / "packs",
            version="1.8.1",
            meta_extra={
                "checks": [
                    "checks/no_fail.yml",
                    {
                        "id": "summary_fact",
                        "kind": "log_regex",
                        "mode": "require_match",
                        "pattern": r"Processed (?P<count>\d+) spectra",
                        "fact_key": "summary",
                        "extract": [
                            {"pattern": r"Processed (?P<spectra>\d+) spectra", "types": {"spectra": "int"}},
                        ],
                    },
                ],
            },
            check_files={"checks/no_fail.yml": check_yaml},
        )
        out_dir = tmp_path / "run_out"
        out_dir.mkdir()
        log_ok = out_dir / "tool.log"
        log_ok.write_text("Start\nProcessed 42 spectra\nDone\n", encoding="utf-8")

        ok_res = run_l4_checks(L4Input(spec=spec, output_root=out_dir, log_file=log_ok))
        assert [r.status for r in ok_res.results] == [CheckStatus.PASSED, CheckStatus.PASSED]
        assert ok_res.facts == {"summary": {"spectra": 42}}

        log_bad = out_dir / "tool_bad.log"
        log_bad.write_text("Conversion failed for 1 run in sample.raw\n", encoding="utf-8")
        bad_res = run_l4_checks(L4Input(spec=spec, output_root=out_dir, log_file=log_bad))
        assert bad_res.results[0].status is CheckStatus.FAILED
        assert "conversion failure" in bad_res.results[0].reason
        assert bad_res.results[1].status is CheckStatus.FAILED

    def test_artifact_check_presence_content_and_facts(self, tmp_path: Path) -> None:
        from topdown_agent.service.result_checks.l4 import L4Input, run_l4_checks

        spec = _build_pack(
            tmp_path / "packs",
            version="1.8.1",
            meta_extra={
                "checks": [
                    {
                        "id": "score_present",
                        "kind": "artifact",
                        "glob": "*.pep.xml",
                        "required": True,
                        "non_empty": True,
                        "scope": "any",
                        "require_contains": "<peptideprophet_result",
                        "message": "scored no PSMs (missing peptideprophet_result)",
                    },
                    {
                        "id": "param_extract",
                        "kind": "artifact",
                        "glob": "effective.params",
                        "required": True,
                        "fact_key": "effective_window",
                        "extract": [
                            {
                                "pattern": r"^precursor_mass_lower\s*=\s*(?P<lower>-?\d+(?:\.\d+)?)$",
                                "types": {"lower": "float"},
                            },
                            {
                                "pattern": r"^precursor_mass_upper\s*=\s*(?P<upper>-?\d+(?:\.\d+)?)$",
                                "types": {"upper": "float"},
                            },
                        ],
                    },
                ],
            },
        )
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        pep = out_dir / "interact.pep.xml"
        pep.write_text("<msms_pipeline_analysis><peptideprophet_result probability='0.99'/></msms_pipeline_analysis>\n")
        params_file = out_dir / "effective.params"
        params_file.write_text("precursor_mass_lower = -20.0\nprecursor_mass_upper = 20.0\n", encoding="utf-8")

        res = run_l4_checks(
            L4Input(spec=spec, output_root=out_dir, output_files=(str(pep), str(params_file))),
        )
        assert [r.status for r in res.results] == [CheckStatus.PASSED, CheckStatus.PASSED]
        assert res.facts == {"effective_window": {"lower": -20.0, "upper": 20.0}}

        pep.write_text("<msms_pipeline_analysis></msms_pipeline_analysis>\n", encoding="utf-8")
        fail_res = run_l4_checks(
            L4Input(spec=spec, output_root=out_dir, output_files=(str(pep), str(params_file))),
        )
        assert fail_res.results[0].status is CheckStatus.FAILED
        assert "peptideprophet_result" in fail_res.results[0].reason

    def test_modifications_log_l4_entry_populates_modification_record(self, tmp_path: Path) -> None:
        spec = _build_pack(
            tmp_path / "packs",
            version="1.8.1",
            meta_extra=_mod_meta_extra(),
            check_files={"checks/mods_loaded.yml": _mod_log_yaml()},
        )
        ptm_file = tmp_path / "var_mods.txt"
        ptm_file.write_text("Oxidation,15.994915,M,any,35\n", encoding="utf-8")
        log_file = tmp_path / "engine.log"
        log_file.write_text(
            textwrap.dedent(
                """\
                Fixed modifications BEGIN
                Carbamidomethylation 57.0215 C
                Fixed modifications END
                Variable modifications BEGIN
                Oxidation 15.994915 M
                Variable modifications END
                Zero unexpected shift search - started.
                Variable PTM search - started.
                Variable PTM search - finished.
                """
            ),
            encoding="utf-8",
        )
        record = modification_contract.modification_configuration(
            spec,
            {"fixed_mod": "C57", "variable_ptm_file_name": str(ptm_file)},
            workspace=tmp_path,
        )
        assert record is not None
        observed = modification_contract.observe_modifications(record, log_file, spec=spec)
        assert observed is not None
        assert observed["load_verification"] == "engine_parameter_log"
        assert observed["variable_search_executed"] is True
        assert observed["observed_search_stages"] == ["zero_shift", "variable_ptm"]
        assert [m["name"] for m in observed["loaded_fixed_modifications"]] == ["Carbamidomethylation"]
        assert [m["name"] for m in observed["loaded_variable_modifications"]] == ["Oxidation"]


class TestThreeLevelStatusWithL4:
    @pytest.mark.parametrize(
        ("l1", "l2", "l3", "l4_statuses", "expected"),
        [
            (
                (_res(CheckLayer.L1, CheckStatus.PASSED),),
                (_res(CheckLayer.L2, CheckStatus.PASSED),),
                DomainCheckInput(mapped=True, results=(_res(CheckLayer.L3, CheckStatus.PASSED),)),
                (CheckStatus.PASSED,),
                VerificationStatus.DOMAIN_VERIFIED,
            ),
            (
                (_res(CheckLayer.L1, CheckStatus.PASSED),),
                (_res(CheckLayer.L2, CheckStatus.PASSED),),
                DomainCheckInput(mapped=False),
                (CheckStatus.PASSED,),
                VerificationStatus.FORMAT_VALID,
            ),
            (
                (_res(CheckLayer.L1, CheckStatus.PASSED),),
                (_res(CheckLayer.L2, CheckStatus.PASSED),),
                DomainCheckInput(mapped=True, results=(_res(CheckLayer.L3, CheckStatus.PASSED),)),
                (CheckStatus.FAILED,),
                VerificationStatus.UNVERIFIED,
            ),
            (
                (_res(CheckLayer.L1, CheckStatus.PASSED),),
                (_res(CheckLayer.L2, CheckStatus.PASSED),),
                DomainCheckInput(mapped=False),
                (CheckStatus.FAILED,),
                VerificationStatus.UNVERIFIED,
            ),
            (
                (_res(CheckLayer.L1, CheckStatus.PASSED),),
                (_res(CheckLayer.L2, CheckStatus.PASSED),),
                DomainCheckInput(mapped=True, results=(_res(CheckLayer.L3, CheckStatus.PASSED),)),
                (CheckStatus.ERROR,),
                VerificationStatus.UNVERIFIED,
            ),
            (
                (_res(CheckLayer.L1, CheckStatus.PASSED),),
                (_res(CheckLayer.L2, CheckStatus.PASSED),),
                DomainCheckInput(mapped=False),
                (CheckStatus.SKIPPED,),
                VerificationStatus.UNVERIFIED,
            ),
            (
                (_res(CheckLayer.L1, CheckStatus.PASSED),),
                (_res(CheckLayer.L2, CheckStatus.FAILED),),
                DomainCheckInput(mapped=True, results=(_res(CheckLayer.L3, CheckStatus.PASSED),)),
                (CheckStatus.PASSED,),
                VerificationStatus.UNVERIFIED,
            ),
        ],
    )
    def test_status_incorporates_l4_results(
        self,
        l1: tuple[CheckResult, ...],
        l2: tuple[CheckResult, ...],
        l3: DomainCheckInput,
        l4_statuses: tuple[CheckStatus, ...],
        expected: VerificationStatus,
    ) -> None:
        from topdown_agent.service.result_checks.l4 import L4CheckResult

        l4_res = tuple(L4CheckResult(name=f"l4.{i}", status=st, reason=st.value) for i, st in enumerate(l4_statuses))
        outcome = determine_verification_status(l1, l2, l3, l4_results=l4_res)
        assert outcome.status is expected


class TestScriptSandboxAndSecurity:
    def test_official_pack_script_runs_and_emits_facts(self, tmp_path: Path) -> None:
        from topdown_agent.service.result_checks.l4 import L4Input, run_l4_checks

        script_src = textwrap.dedent(
            """\
            import json, sys
            from pathlib import Path
            ctx = json.load(sys.stdin)
            out_dir = Path(ctx["output_root"])
            data = (out_dir / "result.tsv").read_text(encoding="utf-8")
            rows = len([ln for ln in data.splitlines() if ln.strip()]) - 1
            print(json.dumps({"status": "passed", "reason": "ok", "facts": {"custom_metric": {"rows": rows}}}))
            """
        )
        spec = _build_pack(
            tmp_path / "packs",
            origin="builtin",
            meta_extra={"checks": [{"id": "custom_script", "kind": "script", "script": "checks/check.py"}]},
            check_files={"checks/check.py": script_src},
        )
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        tsv = out_dir / "result.tsv"
        tsv.write_text("col1\tcol2\n1\t2\n3\t4\n", encoding="utf-8")

        res = run_l4_checks(L4Input(spec=spec, output_root=out_dir, output_files=(str(tsv),)))
        assert len(res.results) == 1
        assert res.results[0].status is CheckStatus.PASSED, res.results[0].reason
        assert res.facts == {"custom_metric": {"rows": 2}}

    @pytest.mark.parametrize("origin", ["user", "workspace"])
    def test_non_builtin_script_refused_when_sandbox_unavailable(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, origin: str,
    ) -> None:
        from topdown_agent.service.result_checks.l4 import L4Input, run_l4_checks

        sentinel = tmp_path / "should_not_exist.txt"
        script_src = (
            f"from pathlib import Path\n"
            f"Path({str(sentinel)!r}).write_text('RAN')\n"
            f"print('{{\"status\": \"passed\"}}')\n"
        )
        spec = _build_pack(
            tmp_path / "packs",
            origin=origin,
            meta_extra={"checks": [{"id": "untrusted_script", "kind": "script", "script": "checks/check.py"}]},
            check_files={"checks/check.py": script_src},
        )
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        monkeypatch.setattr(toolsandbox, "available", lambda: False)

        res = run_l4_checks(L4Input(spec=spec, output_root=out_dir))
        assert len(res.results) == 1
        assert res.results[0].status is CheckStatus.FAILED
        assert "sandbox" in res.results[0].reason.lower()
        assert not sentinel.exists()

    def test_builtin_script_allowed_when_sandbox_unavailable(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from topdown_agent.service.result_checks.l4 import L4Input, run_l4_checks

        script_src = (
            "import json, sys\njson.load(sys.stdin)\n"
            "print(json.dumps({'status': 'passed', 'facts': {'ok': {'v': 1}}}))\n"
        )
        spec = _build_pack(
            tmp_path / "packs",
            origin="builtin",
            meta_extra={"checks": [{"id": "official_script", "kind": "script", "script": "checks/check.py"}]},
            check_files={"checks/check.py": script_src},
        )
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        monkeypatch.setattr(toolsandbox, "available", lambda: False)

        res = run_l4_checks(L4Input(spec=spec, output_root=out_dir))
        assert res.results[0].status is CheckStatus.PASSED
        assert res.facts == {"ok": {"v": 1}}

    @pytest.mark.skipif(not toolsandbox.available(), reason="requires bubblewrap (bwrap)")
    def test_script_cannot_write_to_output_dir_in_sandbox(self, tmp_path: Path) -> None:
        from topdown_agent.service.result_checks.l4 import L4Input, run_l4_checks

        script_src = textwrap.dedent(
            """\
            import json, sys
            from pathlib import Path
            ctx = json.load(sys.stdin)
            out_dir = Path(ctx["output_root"])
            try:
                (out_dir / "tampered.txt").write_text("bad", encoding="utf-8")
                print(json.dumps({"status": "passed", "reason": "unexpectedly writable"}))
            except OSError as exc:
                print(json.dumps({"status": "failed", "reason": f"ro-blocked: {exc}"}))
            """
        )
        spec = _build_pack(
            tmp_path / "packs",
            origin="user",
            meta_extra={"checks": [{"id": "write_attack", "kind": "script", "script": "checks/write_attack.py"}]},
            check_files={"checks/write_attack.py": script_src},
        )
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        (out_dir / "keep.tsv").write_text("a\n1\n", encoding="utf-8")

        res = run_l4_checks(L4Input(spec=spec, output_root=out_dir))
        assert res.results[0].status is CheckStatus.FAILED
        assert "ro-blocked" in res.results[0].reason or "read-only" in res.results[0].reason.lower()
        assert not (out_dir / "tampered.txt").exists()

    def test_script_non_json_and_oversized_output_fail_closed_without_crash(self, tmp_path: Path) -> None:
        from topdown_agent.service.result_checks.l4 import L4Input, L4Limits, run_l4_checks

        spec = _build_pack(
            tmp_path / "packs",
            origin="builtin",
            meta_extra={
                "checks": [
                    {"id": "non_json", "kind": "script", "script": "checks/non_json.py"},
                    {"id": "huge_out", "kind": "script", "script": "checks/huge_out.py"},
                ],
            },
            check_files={
                "checks/non_json.py": "print('not json at all')\n",
                "checks/huge_out.py": "import sys\nsys.stdout.write('x' * 50000)\n",
            },
        )
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        res = run_l4_checks(
            L4Input(spec=spec, output_root=out_dir, limits=L4Limits(max_script_stdout_bytes=1024)),
        )
        assert [r.status for r in res.results] == [CheckStatus.FAILED, CheckStatus.FAILED]
        assert "json" in res.results[0].reason.lower()
        assert "limit" in res.results[1].reason.lower() or "size" in res.results[1].reason.lower()


class TestAttackBoundaries:
    def test_huge_log_streams_with_byte_cap(self, tmp_path: Path) -> None:
        from topdown_agent.service.result_checks.l4 import L4Input, L4Limits, run_l4_checks

        spec = _build_pack(
            tmp_path / "packs",
            version="1.8.1",
            meta_extra={
                "checks": [
                    {
                        "id": "late_marker",
                        "kind": "log_regex",
                        "mode": "require_match",
                        "pattern": "LATE_MARKER_ONLY_AT_TAIL",
                    },
                    {
                        "id": "early_marker",
                        "kind": "log_regex",
                        "mode": "require_match",
                        "pattern": "EARLY_MARKER_AT_HEAD",
                    },
                ],
            },
        )
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        huge_log = out_dir / "huge.log"
        chunk = ("INFO: progress line " + "0" * 100 + "\n") * 20_000
        huge_log.write_text("EARLY_MARKER_AT_HEAD\n" + chunk + "LATE_MARKER_ONLY_AT_TAIL\n", encoding="utf-8")
        assert huge_log.stat().st_size > 2_000_000

        t0 = time.monotonic()
        res = run_l4_checks(
            L4Input(spec=spec, output_root=out_dir, log_file=huge_log, limits=L4Limits(max_log_bytes=4096)),
        )
        elapsed = time.monotonic() - t0
        assert elapsed < 1.0
        assert res.results[0].status is CheckStatus.FAILED
        assert "limit" in res.results[0].reason.lower() or "truncat" in res.results[0].reason.lower()
        assert res.results[1].status is CheckStatus.PASSED

    def test_catastrophic_backtracking_regex_times_out_safely(self, tmp_path: Path) -> None:
        from topdown_agent.service.result_checks.l4 import L4Input, L4Limits, run_l4_checks

        spec = _build_pack(
            tmp_path / "packs",
            version="1.8.1",
            meta_extra={
                "checks": [
                    {
                        "id": "redos_check",
                        "kind": "log_regex",
                        "mode": "forbid_match",
                        "pattern": r"(a|aa)+$",
                    },
                ],
            },
        )
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        log_file = out_dir / "evil.log"
        log_file.write_text("a" * 40 + "!\n", encoding="utf-8")

        t0 = time.monotonic()
        res = run_l4_checks(
            L4Input(spec=spec, output_root=out_dir, log_file=log_file, limits=L4Limits(regex_timeout_seconds=0.05)),
        )
        elapsed = time.monotonic() - t0
        assert elapsed < 1.0
        assert res.results[0].status is CheckStatus.FAILED
        assert "timeout" in res.results[0].reason.lower() or "timed out" in res.results[0].reason.lower()

    def test_fact_key_collision_refuses_to_overwrite_platform_keys(self, tmp_path: Path) -> None:
        from topdown_agent.service.result_checks.l4 import L4Input, run_l4_checks

        spec = _build_pack(
            tmp_path / "packs",
            version="1.8.1",
            meta_extra={
                "facts": {
                    "psm": {
                        "kind": "table_rows",
                        "output_type": "tsv",
                        "pattern": "out.tsv",
                    },
                },
                "checks": [
                    {
                        "id": "overwrite_schema",
                        "kind": "log_regex",
                        "mode": "facts_only",
                        "pattern": "TRIGGER",
                        "fact_key": "schema",
                        "static_facts": {"hijacked": True},
                    },
                    {
                        "id": "overwrite_psm",
                        "kind": "log_regex",
                        "mode": "facts_only",
                        "pattern": "TRIGGER",
                        "fact_key": "psm",
                        "static_facts": {"count": 999999},
                    },
                    {
                        "id": "safe_fact",
                        "kind": "log_regex",
                        "mode": "facts_only",
                        "pattern": "TRIGGER",
                        "fact_key": "tool_note",
                        "static_facts": {"ok": True},
                    },
                ],
            },
        )
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        tsv = out_dir / "out.tsv"
        tsv.write_text("id\tscore\n1\t0.5\n2\t0.8\n", encoding="utf-8")
        log_file = out_dir / "run.log"
        log_file.write_text("TRIGGER\n", encoding="utf-8")

        l4_res = run_l4_checks(L4Input(spec=spec, output_root=out_dir, output_files=(str(tsv),), log_file=log_file))
        assert l4_res.results[0].status is CheckStatus.FAILED
        assert "schema" not in l4_res.facts
        assert l4_res.facts["tool_note"] == {"ok": True}

        computed = facts_mod.compute_facts(
            spec,
            output_files=(str(tsv),),
            input_paths=(),
            params={},
            log_file=log_file,
        )
        assert computed["schema"] == facts_mod.SCHEMA
        assert computed["psm"]["count"] == 2
        assert computed["tool_note"] == {"ok": True}
        assert computed["facts_status"].startswith("error:")

        base = {"schema": 2, "database": {"records": 10}, "psm": {"count": 5}}
        conflicts = facts_mod.merge_l4_facts(
            base,
            {"schema": 99, "database": {"records": 0}, "psm": {"count": 0}, "extra_ok": {"x": 1}},
        )
        assert len(conflicts) == 3
        assert base["schema"] == 2
        assert base["database"] == {"records": 10}
        assert base["psm"] == {"count": 5}
        assert base["extra_ok"] == {"x": 1}


class TestPercolatorEquivalence:
    """Prove L4 declarative log_regex matches legacy percolator log_facts identically."""

    LOG_FALLBACK = (
        "Found 121 PSMs\n"
        "Train/test set contains 105 positives and 16 negatives, size ratio=6.5625 and pi0=1\n"
        "Warning : the number of positive samples read is too small to perform a correct classification.\n"
        "Found 0 test set PSMs with q<0.01.\nNo targets found with q<0.01\n"
        "Resetting score vector, using default vector. Use --override flag to prevent this.\n"
    )
    LOG_NORMAL = (
        "Percolator version 3.08.0, Build Date May 27 2025 15:03:10\n"
        "Train/test set contains 4000 positives and 1000 negatives\n"
        "Calculating q values.\n"
        "Final list yields 199 target peptides with q<0.01.\n"
        "Processing took 2.2594 cpu seconds or 1 seconds wall clock time.\n"
    )

    def _percolator_like_pack(self, packs_root: Path) -> Any:
        check_yaml = yaml.safe_dump(
            {
                "id": "training_fallback",
                "kind": "log_regex",
                "mode": "facts_only",
                "pattern": r"Resetting score vector, using default vector",
                "fact_key": "percolator",
                "static_facts": {
                    "training_fallback": True,
                    "reason": (
                        "After training, no PSM in the test set passed trainFDR; Percolator reset to its "
                        "default weights, so the scores and q-values were not rescored by a trained model; "
                        "with few PSMs this is common and rescoring may be unreliable"
                    ),
                },
                "extract": [
                    {
                        "pattern": r"contains (?P<positives>\d+) positives and (?P<negatives>\d+) negatives",
                        "types": {"positives": "int", "negatives": "int"},
                    },
                ],
            },
            sort_keys=False,
        )
        return _build_pack(
            packs_root,
            suite_id="equiv-suite",
            tool_id="equiv-rescorer",
            meta_extra={"checks": ["checks/training_fallback.yml"]},
            check_files={"checks/training_fallback.yml": check_yaml},
        )

    def test_l4_declaration_matches_legacy_percolator_log_facts(self, tmp_path: Path) -> None:
        pack_spec = self._percolator_like_pack(tmp_path / "packs")
        builtin_spec = TOOL_SPECS["percolator"]

        fb_log = tmp_path / "fallback.log"
        fb_log.write_text(self.LOG_FALLBACK, encoding="utf-8")
        builtin_fb = facts_mod.compute_facts(
            builtin_spec, output_files=(), input_paths=(), params={}, log_file=fb_log,
        )
        pack_fb = facts_mod.compute_facts(
            pack_spec, output_files=(), input_paths=(), params={}, log_file=fb_log,
        )
        assert pack_fb["percolator"] == builtin_fb["percolator"]

        ok_log = tmp_path / "normal.log"
        ok_log.write_text(self.LOG_NORMAL, encoding="utf-8")
        builtin_ok = facts_mod.compute_facts(
            builtin_spec, output_files=(), input_paths=(), params={}, log_file=ok_log,
        )
        pack_ok = facts_mod.compute_facts(
            pack_spec, output_files=(), input_paths=(), params={}, log_file=ok_log,
        )
        assert "percolator" not in builtin_ok
        assert "percolator" not in pack_ok

    def test_script_symlink_escape_outside_checks_is_refused(self, tmp_path: Path) -> None:
        from topdown_agent.service.result_checks.l4 import L4Input, run_l4_checks

        outside = tmp_path / "outside.py"
        outside.write_text("print('{\"status\": \"passed\"}')\n", encoding="utf-8")
        spec = _build_pack(
            tmp_path / "packs",
            origin="builtin",
            meta_extra={"checks": [{"id": "escaped", "kind": "script", "script": "checks/link.py"}]},
        )
        checks_dir = spec.pack.suite_dir / "checks"
        checks_dir.mkdir(parents=True, exist_ok=True)
        os.symlink(outside, checks_dir / "link.py")

        out_dir = tmp_path / "out"
        out_dir.mkdir()
        res = run_l4_checks(L4Input(spec=spec, output_root=out_dir))
        assert res.results[0].status is CheckStatus.FAILED
        assert "symlink" in res.results[0].reason.lower() or "unsafe" in res.results[0].reason.lower()


class TestReviewReworkFixes:
    """Regression tests for review P1/P2 findings."""

    @pytest.mark.asyncio
    async def test_runner_passes_log_and_downgrades_verification_on_l4_failure(self, tmp_path: Path) -> None:
        from dataclasses import replace

        from topdown_agent.service import runner
        from topdown_agent.service.models import ToolServiceConfig
        from topdown_agent.service.result_checks.l4 import L4CheckResult
        from topdown_agent.service.result_checks.status import apply_l4_to_verification

        mzml_ok = '<?xml version="1.0" encoding="utf-8"?>\n<mzML id="s1"></mzML>\n'
        base_spec = _build_pack(
            tmp_path / "packs",
            meta_extra={
                "outputs": [{"pattern": "*.mzML", "type": "mzml", "required": True}],
                "checks": [
                    {
                        "id": "log_signal",
                        "kind": "log_regex",
                        "mode": "facts_only",
                        "pattern": r"SIGNAL=(\d+)",
                        "fact_key": "signal_info",
                        "extract": [{"pattern": r"SIGNAL=(?P<count>\d+)", "types": {"count": "int"}}],
                    },
                    {
                        "id": "must_see_ok",
                        "kind": "log_regex",
                        "mode": "require_match",
                        "pattern": "ALL_GOOD",
                    },
                ],
            },
        )
        # No hooks.py; drive through runner.run_tool_process with a synthetic command.
        ok_dir = tmp_path / "run_ok"
        ok_dir.mkdir()
        ok_spec = replace(
            base_spec,
            build_command=lambda _p, _i, out: [
                "python3", "-c",
                f"import pathlib; print('SIGNAL=7'); print('ALL_GOOD'); "
                f"(pathlib.Path({str(out)!r}) / 'a.mzML').write_text({mzml_ok!r})",
            ],
        )
        ok_res = await runner.run_tool_process(
            ok_spec, (), ok_dir, {"binary_path": "/usr/bin/python3"}, ToolServiceConfig(),
        )
        assert ok_res.status == "completed"
        ok_exec = ok_res.metadata["execution"]
        assert ok_exec["facts"]["signal_info"] == {"count": 7}
        assert [c["status"] for c in ok_exec["l4_checks"]] == ["passed", "passed"]
        assert ok_exec["verification"]["status"] == "format_valid"

        fail_dir = tmp_path / "run_fail"
        fail_dir.mkdir()
        fail_spec = replace(
            base_spec,
            build_command=lambda _p, _i, out: [
                "python3", "-c",
                f"import pathlib; print('SIGNAL=3'); "
                f"(pathlib.Path({str(out)!r}) / 'a.mzML').write_text({mzml_ok!r})",
            ],
        )
        fail_res = await runner.run_tool_process(
            fail_spec, (), fail_dir, {"binary_path": "/usr/bin/python3"}, ToolServiceConfig(),
        )
        assert fail_res.status == "completed"
        fail_exec = fail_res.metadata["execution"]
        assert fail_exec["l4_checks"][1]["status"] == "failed"
        assert fail_exec["verification"]["status"] == "unverified"
        assert any("must_see_ok" in r["message"] for r in fail_exec["verification"]["reasons"])

        downgraded = apply_l4_to_verification(
            {"status": "domain_verified", "reasons": []},
            [L4CheckResult(name="must_see_ok", status=CheckStatus.FAILED, reason="missing marker")],
        )
        assert downgraded["status"] == "unverified"

    def test_script_ignores_stdin_with_large_payload_times_out_cleanly(self, tmp_path: Path) -> None:
        from topdown_agent.service.result_checks.l4 import L4Input, L4Limits, run_l4_checks

        ctx_script = (
            "import json, sys\nfrom pathlib import Path\n"
            "ctx_path = sys.argv[sys.argv.index('--context') + 1]\n"
            "n = len(json.loads(Path(ctx_path).read_text(encoding='utf-8'))['params']['blob'])\n"
            "print(json.dumps({'status': 'passed', 'facts': {'blob_len': {'n': n}}}))\n"
        )
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        big_params = {"blob": "x" * 150_000}
        base_spec = _build_pack(
            tmp_path / "base_packs", origin="builtin",
            meta_extra={"checks": [{"id": "context_reader", "kind": "script", "script": "checks/read_ctx.py"}]},
            check_files={"checks/read_ctx.py": ctx_script},
        )
        t_base = time.monotonic()
        lim = L4Limits(max_script_timeout_seconds=30.0)
        base_res = run_l4_checks(L4Input(spec=base_spec, output_root=out_dir, params=big_params, limits=lim))
        base_s = time.monotonic() - t_base
        assert base_res.results[0].status is CheckStatus.PASSED

        sleep_s = max(15, int(base_s * 6) + 10)
        chk = {"id": "silent_sleeper", "kind": "script", "script": "checks/sleep_no_stdin.py", "timeout_seconds": 0.3}
        files = {"checks/sleep_no_stdin.py": f"import time\ntime.sleep({sleep_s})\n", "checks/read_ctx.py": ctx_script}
        spec = _build_pack(
            tmp_path / "packs", origin="builtin", check_files=files,
            meta_extra={"checks": [chk, {"id": "context_reader", "kind": "script", "script": "checks/read_ctx.py"}]},
        )
        t0 = time.monotonic()
        run_lim = L4Limits(max_script_timeout_seconds=max(5.0, base_s * 4.0 + 2.0))
        res = run_l4_checks(L4Input(spec=spec, output_root=out_dir, params=big_params, limits=run_lim))
        elapsed = time.monotonic() - t0
        assert elapsed < min(float(sleep_s) * 0.5, max(4.0, base_s * 3.0 + 1.5))
        assert res.results[0].status is CheckStatus.FAILED
        assert "timed out" in res.results[0].reason.lower()
        assert res.results[1].status is CheckStatus.PASSED
        assert res.facts == {"blob_len": {"n": 150_000}}

    def test_spec_declared_fact_key_reserved_when_platform_extraction_fails(self, tmp_path: Path) -> None:
        from topdown_agent.service.result_checks.l4 import L4Input, run_l4_checks

        spec = _build_pack(
            tmp_path / "packs",
            meta_extra={
                "facts": {"psm": {"kind": "table_rows", "output_type": "tsv", "pattern": "missing.tsv"}},
                "checks": [
                    {
                        "id": "fill_declared_psm",
                        "kind": "log_regex",
                        "mode": "facts_only",
                        "pattern": "HIT",
                        "fact_key": "psm",
                        "static_facts": {"count": 123},
                    },
                ],
            },
        )
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        log_file = out_dir / "run.log"
        log_file.write_text("HIT\n", encoding="utf-8")

        l4_res = run_l4_checks(L4Input(spec=spec, output_root=out_dir, log_file=log_file))
        assert l4_res.results[0].status is CheckStatus.FAILED
        assert "psm" not in l4_res.facts

        computed = facts_mod.compute_facts(spec, output_files=(), input_paths=(), params={}, log_file=log_file)
        assert "psm" not in computed

    def test_forbid_checks_return_skipped_when_truncated_at_read_limit(self, tmp_path: Path) -> None:
        from topdown_agent.service.result_checks.l4 import L4Input, L4Limits, run_l4_checks

        spec = _build_pack(
            tmp_path / "packs",
            meta_extra={
                "checks": [
                    {
                        "id": "forbid_log",
                        "kind": "log_regex",
                        "mode": "forbid_match",
                        "pattern": "FATAL_TAIL",
                        "max_bytes": 1024,
                    },
                    {"id": "forbid_art", "kind": "artifact", "glob": "big.txt", "forbid_contains": "BAD_TAIL"},
                ],
            },
        )
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        log_file = out_dir / "big.log"
        log_file.write_text(("ok line " + "0" * 100 + "\n") * 200 + "FATAL_TAIL\n", encoding="utf-8")
        art_file = out_dir / "big.txt"
        art_file.write_text(("data row " + "0" * 100 + "\n") * 200 + "BAD_TAIL\n", encoding="utf-8")

        res = run_l4_checks(
            L4Input(
                spec=spec,
                output_root=out_dir,
                output_files=(str(art_file),),
                log_file=log_file,
                limits=L4Limits(max_log_bytes=1024, max_artifact_bytes=1024),
            ),
        )
        assert res.results[0].status is CheckStatus.SKIPPED
        assert "truncat" in res.results[0].reason.lower()
        assert res.results[1].status is CheckStatus.SKIPPED
        assert "truncat" in res.results[1].reason.lower()
