"""Tests for MH: advisory L4 checks, static_facts templating, L4 key_parameters, and single compute_facts."""
from __future__ import annotations

import json
import logging
import os
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import yaml
from blockbuster import blockbuster_ctx

from topdown_agent.agent.tools import _shared
from topdown_agent.agent.tools._shared import key_run_parameters
from topdown_agent.runtime import param_record
from topdown_agent.runtime.models import InputSpec, NodeFact
from topdown_agent.service import facts as facts_mod
from topdown_agent.service import packs, registry, runner, toolsandbox, toolsandbox_host
from topdown_agent.service.execution import context as exec_ctx
from topdown_agent.service.execution import judge as exec_judge
from topdown_agent.service.execution import post as exec_post
from topdown_agent.service.models import ToolProgress, ToolServiceConfig
from topdown_agent.service.packs.fields import Analyzer, EscapeHatch
from topdown_agent.service.result_checks import l4
from topdown_agent.service.result_checks import status as rc_status
from topdown_agent.service.result_checks.models import (
    CheckLayer,
    CheckResult,
    CheckStatus,
    DomainCheckInput,
    L4CheckResult,
    VerificationStatus,
)
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service.toolpacks import ToolpackError

_VALID_MZML = '<?xml version="1.0" encoding="utf-8"?>\n<mzML id="s1"><binaryDataArray/></mzML>\n'


def _suite_doc(suite_id: str = "mh-suite", version: str = "1.0.0") -> dict[str, Any]:
    return {
        "pack_schema": 1, "id": suite_id, "version": version, "pack_rev": 1,
        "license": {"spdx": "MIT", "redistributable": True},
        "platforms": {"linux-64": {"source": "link"}, "win-64": {"source": "link"}},
        "requires_types": ["_formats>=1"],
    }


def _meta_doc(tool_id: str = "mh-tool", *, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "id": tool_id, "label": "MH Demo Tool",
        "summary": "Synthetic tool for MH L4 advisory and key_parameters tests",
        "family": ["convert"], "binary": {"program": "demo-bin"},
        "supported_input_extensions": [".mzML"],
        "inputs": [{"role": "spectra", "type": "mzml", "extensions": [".mzML"]}],
        "outputs": [{"pattern": "*.mzML", "type": "mzml", "required": True}],
        "params": [
            {"name": "threads", "type": "int", "default": 4, "core": True, "min": 1},
            {"name": "psm_fdr", "type": "float", "default": 0.01, "report": True, "min": 0, "max": 1},
            {"name": "precursor_tolerance_ppm", "type": "float", "default": 20.0, "report": True},
            {"name": "precursor_mass_lower_da", "type": "float", "report": True},
            {"name": "precursor_mass_upper_da", "type": "float", "report": True},
            {"name": "fragment_tolerance_ppm", "type": "float", "default": 20.0, "report": True},
            {"name": "enzyme_name", "type": "str", "default": "stricttrypsin", "report": True},
            {"name": "custom_settings", "type": "str", "default": ""},
        ],
        "run": {
            "form": "command", "kind": "argv",
            "argv": {"param_style": "gnu", "inputs": [{"role": "spectra", "extensions": [".mzML"]}],
                     "output": {"name": "out.mzML"}},
        },
    }
    if extra:
        doc.update(extra)
    return doc


def _build_pack(
    packs_root: Path,
    *,
    tool_id: str = "mh-tool",
    meta_extra: dict[str, Any] | None = None,
    check_files: dict[str, str] | None = None,
    origin: str = "builtin",
) -> Any:
    suite_dir = packs_root / "mh-suite" / "1.0.0"
    tool_dir = suite_dir / "tools" / tool_id
    tool_dir.mkdir(parents=True, exist_ok=True)
    (suite_dir / "suite.yml").write_text(yaml.safe_dump(_suite_doc(), sort_keys=False), encoding="utf-8")
    (tool_dir / "meta.yml").write_text(
        yaml.safe_dump(_meta_doc(tool_id, extra=meta_extra), sort_keys=False), encoding="utf-8",
    )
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


class TestL4AdvisorySchema:
    @pytest.mark.parametrize(
        "entry",
        [
            {"id": "adv_script", "kind": "script", "script": "checks/adv.py", "advisory": True},
            {
                "id": "adv_log",
                "kind": "log_regex",
                "mode": "facts_only",
                "pattern": "DONE",
                "fact_key": "note",
                "static_facts": {"summary": "threads={threads}", "flag": True},
                "advisory": True,
            },
        ],
    )
    def test_advisory_and_static_facts_templates_accepted(self, tmp_path: Path, entry: dict[str, Any]) -> None:
        spec = _build_pack(tmp_path / "packs", meta_extra={"checks": [entry]})
        assert spec.pack.meta["checks"] == [entry]

    @pytest.mark.parametrize(
        "bad_entry",
        [
            {"id": "adv_art", "kind": "artifact", "glob": "*.mzML", "advisory": True},
            {"id": "adv_mod", "kind": "modifications_log", "sections": {"Fixed": {"begin": "B", "end": "E"}},
             "row_regex": "(.+)", "advisory": True},
            {"id": "both_script", "kind": "script", "script": "checks/adv.py", "advisory": True, "fail_run": True},
            {"id": "both_log", "kind": "log_regex", "pattern": "OK", "advisory": True, "fail_run": True},
            {"id": "non_bool", "kind": "script", "script": "checks/adv.py", "advisory": "yes"},
            {"id": "bad_tpl_unknown", "kind": "log_regex", "pattern": "OK", "fact_key": "note",
             "static_facts": {"summary": "bad={ghost_param}"}},
            {"id": "bad_tpl_fmt", "kind": "log_regex", "pattern": "OK", "fact_key": "note",
             "static_facts": {"summary": "bad={threads:.1f}"}},
            {"id": "bad_tpl_conv", "kind": "log_regex", "pattern": "OK", "fact_key": "note",
             "static_facts": {"summary": "bad={threads!r}"}},
            {"id": "bad_tpl_brace", "kind": "artifact", "glob": "*.mzML", "fact_key": "note",
             "static_facts": {"summary": "unbalanced {"}},
        ],
    )
    def test_invalid_advisory_and_static_facts_rejected(self, tmp_path: Path, bad_entry: dict[str, Any]) -> None:
        with pytest.raises(ToolpackError):
            _build_pack(tmp_path / "packs", meta_extra={"checks": [bad_entry]})

    def test_file_ref_fail_run_on_advisory_yaml_rejected_at_load_and_runtime(self, tmp_path: Path) -> None:
        adv_yml = yaml.safe_dump(
            {"id": "adv_file", "kind": "script", "script": "checks/adv.py", "advisory": True},
            sort_keys=False,
        )
        with pytest.raises(ToolpackError, match="advisory"):
            _build_pack(
                tmp_path / "packs_load",
                meta_extra={"checks": [{"file": "checks/adv.yml", "fail_run": True}]},
                check_files={"checks/adv.yml": adv_yml, "checks/adv.py": "print('{\"status\":\"passed\"}')\n"},
            )
        # Runtime defense-in-depth if file is edited to advisory: true after load.
        strict_yml = yaml.safe_dump({"id": "adv_file", "kind": "script", "script": "checks/adv.py"}, sort_keys=False)
        spec = _build_pack(
            tmp_path / "packs_rt",
            meta_extra={"checks": [{"file": "checks/adv.yml", "fail_run": True}]},
            check_files={"checks/adv.yml": strict_yml, "checks/adv.py": "print('{\"status\":\"passed\"}')\n"},
        )
        (spec.pack.suite_dir / "checks" / "adv.yml").write_text(adv_yml, encoding="utf-8")
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        res = l4.run_l4_checks(l4.L4Input(spec=spec, output_root=out_dir))
        assert res.results[0].status is CheckStatus.FAILED
        assert res.results[0].fail_run is True
        assert "advisory" in res.results[0].reason.lower()


class TestL4AdvisoryRuntime:
    @pytest.mark.asyncio
    async def test_advisory_script_success_emits_facts_and_keeps_verified(self, tmp_path: Path) -> None:
        script_body = (
            "import json; print(json.dumps({'status': 'passed', "
            "'facts': {'staging_note': {'dropped': 2}}}))\n"
        )
        base_spec = _build_pack(
            tmp_path / "packs",
            meta_extra={
                "checks": [
                    {"id": "staging_info", "kind": "script", "script": "checks/info.py", "advisory": True},
                ],
            },
            check_files={"checks/info.py": script_body},
        )
        out_dir = tmp_path / "run_ok"
        out_dir.mkdir()
        spec = replace(base_spec, build_command=_py_writer("a.mzML", _VALID_MZML))

        res = await runner.run_tool_process(spec, (), out_dir, {"binary_path": sys.executable}, ToolServiceConfig())
        assert res.status == "completed"
        execution = res.metadata["execution"]
        assert execution["facts"]["staging_note"] == {"dropped": 2}
        assert execution["l4_checks"][0]["status"] == "passed"
        assert execution["l4_checks"][0]["advisory"] is True
        assert execution["verification"] == {"status": "format_valid", "reasons": []}

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("mode", "script_body", "timeout_s"),
        [
            ("timeout", "import time; time.sleep(2.0)\n", 0.2),
            (
                "nonzero_exit",
                "import sys; print('{\"status\": \"passed\", \"facts\": {\"leaked\": 1}}'); sys.exit(1)\n",
                5.0,
            ),
            ("bad_json", "print('not valid json {')\n", 5.0),
            (
                "failed_status",
                "print('{\"status\": \"failed\", \"reason\": \"nope\", \"facts\": {\"leaked\": 1}}')\n",
                5.0,
            ),
        ],
    )
    async def test_advisory_script_errors_discard_facts_log_warning_and_keep_verified(
        self,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
        mode: str,
        script_body: str,
        timeout_s: float,
    ) -> None:
        base_spec = _build_pack(
            tmp_path / "packs",
            meta_extra={
                "checks": [
                    {
                        "id": "adv_script",
                        "kind": "script",
                        "script": "checks/adv.py",
                        "timeout_seconds": timeout_s,
                        "advisory": True,
                    },
                ],
            },
            check_files={"checks/adv.py": script_body},
        )
        out_dir = tmp_path / f"run_{mode}"
        out_dir.mkdir()
        spec = replace(base_spec, build_command=_py_writer("a.mzML", _VALID_MZML))
        caplog.set_level(logging.WARNING)

        res = await runner.run_tool_process(spec, (), out_dir, {"binary_path": sys.executable}, ToolServiceConfig())
        assert res.status == "completed"
        execution = res.metadata["execution"]
        assert "leaked" not in execution["facts"]
        assert execution["l4_checks"][0]["status"] == "failed"
        assert execution["l4_checks"][0]["advisory"] is True
        assert execution["verification"] == {"status": "format_valid", "reasons": []}
        assert any("adv_script" in rec.getMessage() and rec.levelno >= logging.WARNING for rec in caplog.records)

    def test_advisory_user_pack_script_sandbox_refused_discards_facts_logs_and_keeps_verified(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
    ) -> None:
        spec = _build_pack(
            tmp_path / "packs",
            origin="user",
            meta_extra={
                "checks": [{"id": "adv_sbx", "kind": "script", "script": "checks/adv.py", "advisory": True}],
            },
            check_files={"checks/adv.py": "print('{\"status\": \"passed\", \"facts\": {\"leaked\": 1}}')\n"},
        )
        monkeypatch.setattr(
            toolsandbox,
            "prepare_script_sandbox",
            lambda _req: toolsandbox.ScriptSandboxPlan(
                argv=None,
                sandboxed=False,
                error_code="SANDBOX_UNAVAILABLE",
                error_message="no bwrap available in test",
            ),
        )
        out_dir = tmp_path / "out_sbx"
        out_dir.mkdir()
        caplog.set_level(logging.WARNING)

        outcome = l4.run_l4_checks(l4.L4Input(spec=spec, output_root=out_dir))
        assert outcome.results[0].status is CheckStatus.FAILED
        assert outcome.results[0].advisory is True
        assert "leaked" not in outcome.facts
        assert any("adv_sbx" in rec.getMessage() and rec.levelno >= logging.WARNING for rec in caplog.records)
        kept = rc_status.apply_l4_to_verification({"status": "format_valid", "reasons": []}, outcome.results)
        assert kept == {"status": "format_valid", "reasons": []}

    def test_advisory_log_regex_skip_and_non_advisory_downgrade(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture,
    ) -> None:
        spec = _build_pack(
            tmp_path / "packs",
            meta_extra={
                "checks": [
                    {
                        "id": "adv_missing_log",
                        "kind": "log_regex",
                        "mode": "facts_only",
                        "pattern": "DONE",
                        "fact_key": "adv_note",
                        "static_facts": {"seen": True},
                        "advisory": True,
                    },
                ],
            },
        )
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        caplog.set_level(logging.WARNING)

        adv_out = l4.run_l4_checks(l4.L4Input(spec=spec, output_root=out_dir, log_file=None))
        assert adv_out.results[0].status is CheckStatus.SKIPPED
        assert adv_out.results[0].advisory is True
        assert adv_out.facts == {}
        assert any("adv_missing_log" in rec.getMessage() for rec in caplog.records)

        l1_ok = (CheckResult(CheckLayer.L1, "l1.ok", CheckStatus.PASSED),)
        l2_ok = (CheckResult(CheckLayer.L2, "l2.ok", CheckStatus.PASSED),)
        l3_ok = DomainCheckInput(mapped=True, results=(CheckResult(CheckLayer.L3, "l3.ok", CheckStatus.PASSED),))

        kept = rc_status.determine_verification_status(l1_ok, l2_ok, l3_ok, l4_results=adv_out.results)
        assert kept.status is VerificationStatus.DOMAIN_VERIFIED
        kept_summary = rc_status.apply_l4_to_verification(
            {"status": "domain_verified", "reasons": []}, adv_out.results,
        )
        assert kept_summary == {"status": "domain_verified", "reasons": []}

        # Non-advisory L4 failure MUST still downgrade verification.
        strict_fail = L4CheckResult(name="strict_check", status=CheckStatus.FAILED, reason="broken output")
        mixed = (*adv_out.results, strict_fail)
        downgraded = rc_status.determine_verification_status(l1_ok, l2_ok, l3_ok, l4_results=mixed)
        assert downgraded.status is VerificationStatus.UNVERIFIED
        summary = rc_status.apply_l4_to_verification({"status": "domain_verified", "reasons": []}, mixed)
        assert summary["status"] == "unverified"
        assert len(summary["reasons"]) == 1
        assert "strict_check" in summary["reasons"][0]["message"]

    def test_static_facts_renders_effective_params_and_preserves_types(self, tmp_path: Path) -> None:
        spec = _build_pack(
            tmp_path / "packs",
            meta_extra={
                "checks": [
                    {
                        "id": "tpl_fact",
                        "kind": "log_regex",
                        "mode": "facts_only",
                        "pattern": "FINISHED",
                        "fact_key": "effective_summary",
                        "static_facts": {
                            "note": "threads={threads}, fdr={psm_fdr} {{raw}}",
                            "static_bool": True,
                            "static_int": 7,
                        },
                        "advisory": True,
                    },
                ],
            },
        )
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        log_file = out_dir / "tool.log"
        log_file.write_text("FINISHED\n", encoding="utf-8")

        res = l4.run_l4_checks(
            l4.L4Input(spec=spec, output_root=out_dir, log_file=log_file, params={"psm_fdr": 0.05}),
        )
        assert res.results[0].status is CheckStatus.PASSED
        assert res.facts["effective_summary"] == {
            "note": "threads=4, fdr=0.05 {raw}",
            "static_bool": True,
            "static_int": 7,
        }


class TestL4KeyParametersSchemaAndReceipt:
    @pytest.mark.parametrize(
        "checks",
        [
            [
                {
                    "id": "kp_script",
                    "kind": "script",
                    "script": "checks/kp.py",
                    "advisory": True,
                    "key_parameters": [
                        {
                            "fact_key": "precursor_window",
                            "replaces": [
                                "precursor_tolerance_ppm",
                                "precursor_mass_lower_da",
                                "precursor_mass_upper_da",
                            ],
                        },
                        {"fact_key": "fragment_tolerance", "replaces": ["fragment_tolerance_ppm"]},
                    ],
                },
            ],
            [
                {
                    "id": "kp_log",
                    "kind": "log_regex",
                    "mode": "facts_only",
                    "pattern": "FDR=(?P<v>[0-9.]+)",
                    "fact_key": "effective_fdr",
                    "advisory": True,
                    "key_parameters": [{"fact_key": "effective_fdr", "as": "psm_fdr", "replaces": ["psm_fdr"]}],
                },
            ],
            [
                {
                    "id": "kp_short",
                    "kind": "script",
                    "script": "checks/kp.py",
                    "advisory": True,
                    "key_parameters": ["note"],
                },
            ],
        ],
    )
    def test_valid_key_parameters_declarations_accepted(self, tmp_path: Path, checks: list[Any]) -> None:
        spec = _build_pack(tmp_path / "packs", meta_extra={"checks": checks})
        assert spec.pack.meta["checks"] == checks

    @pytest.mark.parametrize(
        "bad_checks",
        [
            [{"id": "mod_kp", "kind": "modifications_log", "sections": {"Fixed": {"begin": "B", "end": "E"}},
              "row_regex": "(.+)", "key_parameters": ["mods"]}],
            [{"id": "empty_kp", "kind": "script", "script": "checks/kp.py", "key_parameters": []}],
            [{"id": "reserved_kp", "kind": "script", "script": "checks/kp.py", "key_parameters": ["schema"]}],
            [{"id": "reserved_db", "kind": "script", "script": "checks/kp.py", "key_parameters": ["database"]}],
            [{"id": "bad_replaces", "kind": "script", "script": "checks/kp.py",
              "key_parameters": [{"fact_key": "win", "replaces": ["nonexistent_param"]}]}],
            [{"id": "dup_target", "kind": "script", "script": "checks/kp.py",
              "key_parameters": ["win", {"fact_key": "other", "as": "win"}]}],
            [{"id": "log_mismatch", "kind": "log_regex", "pattern": "OK", "fact_key": "actual_fact",
              "key_parameters": ["different_fact"]}],
            [{"id": "log_no_fact_key", "kind": "log_regex", "pattern": "OK", "key_parameters": ["some_fact"]}],
        ],
    )
    def test_invalid_key_parameters_declarations_rejected(self, tmp_path: Path, bad_checks: list[Any]) -> None:
        with pytest.raises(ToolpackError):
            _build_pack(tmp_path / "packs", meta_extra={"checks": bad_checks})

    def test_key_parameters_conflict_with_hooks_rejected(self, tmp_path: Path) -> None:
        with pytest.raises(ToolpackError, match=r"hooks.*removed"):
            _build_pack(
                tmp_path / "packs",
                meta_extra={
                    "hooks": ["key_parameters"],
                    "checks": [
                        {
                            "id": "kp_dup",
                            "kind": "script",
                            "script": "checks/kp.py",
                            "advisory": True,
                            "key_parameters": ["precursor_window"],
                        },
                    ],
                },
            )

    @pytest.mark.asyncio
    async def test_l4_key_parameters_preserves_receipt_shape_and_overrides_reported_params(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        script_body = (
            "import json, sys\n"
            "ctx = json.loads(sys.stdin.read())\n"
            "extra = ctx.get('params', {}).get('custom_settings', '')\n"
            "facts = {}\n"
            "if 'precursor_mass_lower' in extra:\n"
            "    facts['precursor_window'] = {'lower': -50.0, 'upper': 100.0, 'unit': 'ppm'}\n"
            "print(json.dumps({'status': 'passed', 'facts': facts}))\n"
        )
        kp_rules = [
            {
                "fact_key": "precursor_window",
                "replaces": ["precursor_tolerance_ppm", "precursor_mass_lower_da", "precursor_mass_upper_da"],
            },
            {"fact_key": "fragment_tolerance", "replaces": ["fragment_tolerance_ppm"]},
        ]
        base_spec = _build_pack(
            tmp_path / "packs",
            tool_id="mh-search",
            meta_extra={
                "checks": [
                    {
                        "id": "effective_windows",
                        "kind": "script",
                        "script": "checks/windows.py",
                        "advisory": True,
                        "key_parameters": kp_rules,
                    },
                ],
            },
            check_files={"checks/windows.py": script_body},
        )
        spec = replace(base_spec, build_command=_py_writer("a.mzML", _VALID_MZML))
        out_dir = tmp_path / "run_kp"
        out_dir.mkdir()
        override_val = "precursor_mass_lower = -50\nprecursor_mass_upper = 100"
        run_res = await runner.run_tool_process(
            spec, (), out_dir, {"binary_path": sys.executable, "custom_settings": override_val}, ToolServiceConfig(),
        )
        assert run_res.status == "completed"
        assert run_res.metadata["execution"]["verification"] == {"status": "format_valid", "reasons": []}

        real_view = registry.view
        monkeypatch.setattr(
            registry, "view",
            lambda ws, **kw: replace(real_view(ws, **kw), tools={**real_view(ws, **kw).tools, spec.name: spec}),
        )
        eff = param_record.effective(
            spec, graph={"custom_settings": override_val}, params={"custom_settings": override_val}, total=4,
        )
        node = NodeFact(
            node_id="n1", root_id="root", parent_node_id=None, job_group_id="g1",
            tool=spec.name, status="COMPLETED",
            metadata={
                "workflow_step_id": "search",
                "param_record": eff.record(),
                "execution": run_res.metadata["execution"],
            },
        )
        [row] = await key_run_parameters([node], None)
        # Pin the exact model-visible receipt row shape (D8).
        assert set(row.keys()) == {"step_id", "tool", "parameters", "sample_count"}
        assert row["step_id"] == "search" and row["tool"] == "mh-search" and row["sample_count"] == 1
        assert row["parameters"]["precursor_window"] == {"lower": -50.0, "upper": 100.0, "unit": "ppm"}
        assert "precursor_tolerance_ppm" not in row["parameters"]
        assert "precursor_mass_lower_da" not in row["parameters"]
        assert row["parameters"]["fragment_tolerance_ppm"] == 20.0
        assert row["parameters"]["enzyme_name"] == "stricttrypsin"

        # Without facts or with an opaque hatch, fallback and override_note rules stay intact.
        fallback = _shared._recorded_key_parameters(spec, eff.record()["effective"], facts={})
        assert fallback["precursor_tolerance_ppm"] == 20.0 and "precursor_window" not in fallback
        opaque_spec = replace(spec, escape_hatches=(EscapeHatch(param="custom_settings", style="argv"),))
        assert _shared._recorded_key_parameters(
            opaque_spec, {"custom_settings": "--x"}, facts=run_res.metadata["execution"]["facts"],
        ) == {"override_note": "已由扩展参数覆盖，见运行参数"}

    @pytest.mark.asyncio
    async def test_tool_with_only_l4_key_parameters_and_no_report_params_is_reported(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        spec = _build_pack(
            tmp_path / "packs",
            tool_id="mh-only-l4",
            meta_extra={
                "params": [{"name": "threads", "type": "int", "default": 1, "core": True, "min": 1}],
                "checks": [
                    {
                        "id": "kp_only",
                        "kind": "script",
                        "script": "checks/kp.py",
                        "advisory": True,
                        "key_parameters": ["effective_mode"],
                    },
                ],
            },
        )
        assert spec.report_params == ()
        real_view = registry.view
        monkeypatch.setattr(
            registry, "view",
            lambda ws, **kw: replace(real_view(ws, **kw), tools={**real_view(ws, **kw).tools, spec.name: spec}),
        )
        node = NodeFact(
            node_id="n-l4", root_id="root", parent_node_id=None, job_group_id="g2",
            tool=spec.name, status="COMPLETED",
            metadata={
                "workflow_step_id": "custom",
                "param_record": {"effective": {"threads": 1}},
                "execution": {"facts": {"effective_mode": {"mode": "fast"}}},
            },
        )
        rows = await key_run_parameters([node], None)
        assert rows == [{
            "step_id": "custom",
            "tool": "mh-only-l4",
            "parameters": {"effective_mode": {"mode": "fast"}},
            "sample_count": 1,
        }]


class TestSingleComputeFactsPerRun:
    @pytest.mark.asyncio
    async def test_compute_facts_and_l4_each_execute_once_when_analyzers_present(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        facts_calls = 0
        l4_calls = 0
        orig_body = facts_mod._compute_facts_body
        orig_l4 = l4.run_l4_checks

        def _count_facts(*args: Any, **kwargs: Any) -> dict[str, Any]:
            nonlocal facts_calls
            facts_calls += 1
            return orig_body(*args, **kwargs)

        def _count_l4(inp: l4.L4Input) -> l4.L4RunResult:
            nonlocal l4_calls
            l4_calls += 1
            return orig_l4(inp)

        monkeypatch.setattr(facts_mod, "_compute_facts_body", _count_facts)
        monkeypatch.setattr(l4, "run_l4_checks", _count_l4)

        script_body = "import json; print(json.dumps({'status': 'passed', 'facts': {'note': {'v': 9}}}))\n"
        base_spec = _build_pack(
            tmp_path / "packs",
            meta_extra={"checks": [{"id": "once", "kind": "script", "script": "checks/once.py", "advisory": True}]},
            check_files={"checks/once.py": script_body},
        )
        spec = replace(
            base_spec,
            analyzers=(Analyzer(analyzer="nonexistent", files=(".never",)),),
            build_command=_py_writer("a.mzML", _VALID_MZML),
        )
        out_dir = tmp_path / "run_once"
        out_dir.mkdir()

        res = await runner.run_tool_process(
            spec, (), out_dir, {"binary_path": sys.executable, "run_id": "run-once-1"}, ToolServiceConfig(),
        )
        assert res.status == "completed"
        assert res.metadata["execution"]["facts"]["note"] == {"v": 9}
        assert res.metadata["execution"]["facts"]["facts_status"] == "ok"
        assert l4_calls == 1
        assert facts_calls == 1

    @pytest.mark.asyncio
    async def test_compute_facts_runs_once_with_analyzers_and_no_l4_checks(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        facts_calls = 0
        orig_body = facts_mod._compute_facts_body

        def _count_facts(*args: Any, **kwargs: Any) -> dict[str, Any]:
            nonlocal facts_calls
            facts_calls += 1
            return orig_body(*args, **kwargs)

        monkeypatch.setattr(facts_mod, "_compute_facts_body", _count_facts)
        base_spec = _build_pack(tmp_path / "packs")
        spec = replace(
            base_spec,
            analyzers=(Analyzer(analyzer="nonexistent", files=(".never",)),),
            build_command=_py_writer("a.mzML", _VALID_MZML),
        )
        out_dir = tmp_path / "run_once_plain"
        out_dir.mkdir()

        res = await runner.run_tool_process(
            spec, (), out_dir, {"binary_path": sys.executable, "run_id": "run-plain-1"}, ToolServiceConfig(),
        )
        assert res.status == "completed"
        assert facts_calls == 1

    @pytest.mark.asyncio
    async def test_compute_facts_does_not_reuse_stale_facts_when_input_integrity_fails(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        base_spec = _build_pack(tmp_path / "packs")
        spec = replace(
            base_spec,
            analyzers=(Analyzer(analyzer="nonexistent", files=(".never",)),),
            build_command=_py_writer("a.mzML", _VALID_MZML),
        )

        async def _fail_integrity(_spec: Any, res: Any, _src: Any, _exec: Any, _out: Any) -> Any:
            return replace(res, status="failed", error_code="INPUT_MODIFIED", error_message="changed", output_files=())

        monkeypatch.setattr(runner, "_judge_inputs", _fail_integrity)
        out_dir = tmp_path / "run_stale"
        out_dir.mkdir()

        res = await runner.run_tool_process(
            spec, (), out_dir, {"binary_path": sys.executable, "run_id": "run-stale-1"}, ToolServiceConfig(),
        )
        assert res.status == "failed"
        assert res.output_files == ()
        summary = res.metadata["execution"]["facts"].get("output_summary") or {}
        assert summary.get("count", 0) == 0


class TestReviewReworkR1:
    """Red/regression tests for dual-track review r1 findings (P1 x5, P2 x3)."""

    @pytest.mark.asyncio
    async def test_p1_compute_facts_for_analysis_confines_to_workspace_host_read_scope(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        ws = tmp_path / "ws"
        out_dir = ws / "runs" / "s1"
        out_dir.mkdir(parents=True)
        outside = tmp_path / "outside.fasta"
        outside.write_text(">SECRET_EXTERNAL_PROTEIN\nMSEQ\n", encoding="utf-8")
        escaped_link = ws / "escape.fasta"
        os.symlink(outside, escaped_link)
        mzml = out_dir / "a.mzML"
        mzml.write_text(_VALID_MZML, encoding="utf-8")

        base_spec = _build_pack(tmp_path / "packs")
        spec = replace(base_spec, analyzers=(Analyzer(analyzer="nonexistent", files=(".never",)),))
        cfg = exec_ctx.RunConfig(
            spec=spec,
            input_specs=(InputSpec(input_type="fasta", name="escape.fasta", path=str(escaped_link)),),
            output_root=out_dir,
            config=ToolServiceConfig(),
        )
        params = {"binary_path": sys.executable, "run_id": "r-sec", "_workspace_root": str(ws), "threads": 4}
        ctx = exec_ctx.RunContext.open_run(cfg, params, {"binary": sys.executable, "inputs": [], "run_id": "r-sec"})
        ctx.last_progress = ToolProgress(
            tool=spec.name, status="running", message="r", timestamp=ctx.started_at, elapsed_seconds=0.0,
        )
        ctx.return_code = 0
        outcome = exec_judge.VerdictOutcome(output_files=(str(mzml),), metadata={"judgement": {}})
        observed_ws: list[Path | None] = []
        orig_body = facts_mod._compute_facts_body

        def _spy_scope(*args: Any, **kwargs: Any) -> dict[str, Any]:
            scope = toolsandbox_host._FACT_READ_SCOPE.get()
            observed_ws.append(scope.ws_raw if scope is not None else None)
            return orig_body(*args, **kwargs)

        monkeypatch.setattr(facts_mod, "_compute_facts_body", _spy_scope)
        await exec_post.finalize_completed(ctx, outcome)
        assert observed_ws == [ws.resolve()]

    @pytest.mark.asyncio
    async def test_p1_key_run_parameters_does_no_blocking_disk_io_under_blockbuster(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        kp_yml = yaml.safe_dump(
            {
                "id": "file_kp",
                "kind": "script",
                "script": "checks/kp.py",
                "advisory": True,
                "key_parameters": [{"fact_key": "precursor_window", "replaces": ["precursor_tolerance_ppm"]}],
            },
            sort_keys=False,
        )
        file_spec = _build_pack(
            tmp_path / "packs",
            tool_id="mh-file-kp",
            meta_extra={"checks": ["checks/kp.yml"]},
            check_files={"checks/kp.yml": kp_yml, "checks/kp.py": "print('{\"status\":\"passed\"}')\n"},
        )
        perc_spec = TOOL_SPECS["percolator"]
        known_map = {"percolator": perc_spec, file_spec.name: file_spec}

        async def _cached_known() -> dict[str, Any]:
            return known_map

        monkeypatch.setattr(_shared, "_known_tools", _cached_known)
        nodes = [
            NodeFact(
                node_id="n-perc", root_id="r", parent_node_id=None, job_group_id="g",
                tool="percolator", status="COMPLETED",
                metadata={"workflow_step_id": "rescore", "param_record": {"effective": {"test_fdr": 0.01}},
                          "execution": {"facts": {}}},
            ),
            NodeFact(
                node_id="n-kp", root_id="r", parent_node_id=None, job_group_id="g",
                tool=file_spec.name, status="COMPLETED",
                metadata={
                    "workflow_step_id": "search",
                    "param_record": {"effective": {"precursor_tolerance_ppm": 20.0}},
                    "execution": {"facts": {"precursor_window": {"lower": -10, "upper": 10, "unit": "ppm"}}},
                },
            ),
        ]
        with blockbuster_ctx():
            rows = await key_run_parameters(nodes, None)
        by_step = {r["step_id"]: r["parameters"] for r in rows}
        assert by_step["rescore"]["test_fdr"] == 0.01
        assert by_step["search"]["precursor_window"] == {"lower": -10, "upper": 10, "unit": "ppm"}
        assert "precursor_tolerance_ppm" not in by_step["search"]

    def test_p1_static_facts_blocks_internal_params_and_renders_unset_optional_and_single_pass(
        self, tmp_path: Path,
    ) -> None:
        # 1. File ref referencing internal _workspace_root / binary_path is refused at load and runtime.
        evil_yml = yaml.safe_dump(
            {
                "id": "leak_internal",
                "kind": "log_regex",
                "mode": "facts_only",
                "pattern": "DONE",
                "fact_key": "leak",
                "static_facts": {"ws": "{_workspace_root}", "bin": "{binary_path}"},
                "advisory": True,
            },
            sort_keys=False,
        )
        with pytest.raises(ToolpackError, match="unknown placeholder"):
            _build_pack(
                tmp_path / "packs_evil",
                meta_extra={"checks": ["checks/leak.yml"]},
                check_files={"checks/leak.yml": evil_yml},
            )
        # Runtime defense-in-depth if file is tampered post-load.
        safe_yml = yaml.safe_dump(
            {
                "id": "tpl_check",
                "kind": "log_regex",
                "mode": "facts_only",
                "pattern": "DONE",
                "fact_key": "info",
                "static_facts": {"opt": "lo={precursor_mass_lower_da}", "enz": "e={enzyme_name}"},
                "advisory": True,
            },
            sort_keys=False,
        )
        spec = _build_pack(
            tmp_path / "packs_ok",
            meta_extra={"checks": ["checks/tpl.yml"]},
            check_files={"checks/tpl.yml": safe_yml},
        )
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        log_file = out_dir / "run.log"
        log_file.write_text("DONE\n", encoding="utf-8")

        # Unset optional param renders empty (no ValueError); single-pass never re-expands {threads}.
        ok_res = l4.run_l4_checks(
            l4.L4Input(
                spec=spec, output_root=out_dir, log_file=log_file,
                params={"enzyme_name": "{threads}", "_workspace_root": "/secret/ws", "binary_path": "/secret/bin"},
            ),
        )
        assert ok_res.results[0].status is CheckStatus.PASSED
        assert ok_res.facts["info"] == {"opt": "lo=", "enz": "e={threads}"}

        # Tamper check file after load to inject {_workspace_root}: runtime must still refuse it.
        (spec.pack.suite_dir / "checks" / "tpl.yml").write_text(evil_yml, encoding="utf-8")
        bad_res = l4.run_l4_checks(
            l4.L4Input(
                spec=spec, output_root=out_dir, log_file=log_file,
                params={"_workspace_root": "/secret/ws", "binary_path": "/secret/bin"},
            ),
        )
        assert bad_res.results[0].status is CheckStatus.FAILED
        assert "leak" not in bad_res.facts

    @pytest.mark.asyncio
    async def test_p1_apply_l4_key_parameters_redacts_secrets_paths_and_bounds_size_and_depth(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        spec = _build_pack(
            tmp_path / "packs",
            tool_id="mh-redact",
            meta_extra={
                "checks": [
                    {
                        "id": "kp_sec",
                        "kind": "script",
                        "script": "checks/kp.py",
                        "advisory": True,
                        "key_parameters": ["secret_note", "deep_obj", "huge_blob"],
                    },
                ],
            },
        )
        deep: dict[str, Any] = {"leaf": "ok"}
        for _ in range(10):
            deep = {"nested": deep}
        facts = {
            "secret_note": {
                "cmd": "api_key=supersecret123 Bearer abcdefgh1234567890 /home/alice/private/db.fasta",
                "win": r"C:\Users\alice\secret\sample.raw",
            },
            "deep_obj": deep,
            "huge_blob": "A" * 30000,
        }
        got = l4.apply_l4_key_parameters(spec, {"enzyme_name": "stricttrypsin"}, facts)
        rendered = json.dumps(got, ensure_ascii=False)
        assert "supersecret123" not in rendered and "abcdefgh1234567890" not in rendered
        assert "/home/alice/private" not in rendered and "db.fasta" in rendered
        assert r"C:\Users\alice\secret" not in rendered and "sample.raw" in rendered
        assert "truncated" in json.dumps(got["deep_obj"]).lower()
        assert len(json.dumps(got["huge_blob"], ensure_ascii=False).encode("utf-8")) <= 2048
        assert "truncated" in json.dumps(got["huge_blob"]).lower()

        # Huge L4 fact must NOT cause key_run_parameters to drop the step's report_params/modifications.
        real_view = registry.view
        monkeypatch.setattr(
            registry, "view",
            lambda ws, **kw: replace(real_view(ws, **kw), tools={**real_view(ws, **kw).tools, spec.name: spec}),
        )
        node = NodeFact(
            node_id="n-big", root_id="r", parent_node_id=None, job_group_id="g",
            tool=spec.name, status="COMPLETED",
            metadata={
                "workflow_step_id": "search",
                "param_record": {"effective": {"enzyme_name": "stricttrypsin", "precursor_tolerance_ppm": 20.0}},
                "execution": {"facts": facts, "modifications": {"status": "ok"}},
            },
        )
        [row] = await key_run_parameters([node], None)
        assert row["parameters"]["enzyme_name"] == "stricttrypsin"
        assert row["modifications"] == {"status": "ok"}

    @pytest.mark.parametrize(
        ("match", "checks_entry", "check_files", "extra_meta"),
        [
            (
                "replaces",
                ["checks/kp.yml"],
                {"checks/kp.yml": yaml.safe_dump({
                    "id": "kp", "kind": "script", "script": "checks/kp.py", "advisory": True,
                    "key_parameters": [{"fact_key": "win", "replaces": ["ghost_param"]}],
                })},
                {},
            ),
            (
                "duplicate",
                [
                    {"id": "inline_kp", "kind": "script", "script": "checks/a.py", "key_parameters": ["win"]},
                    "checks/kp.yml",
                ],
                {"checks/kp.yml": yaml.safe_dump({
                    "id": "file_kp", "kind": "script", "script": "checks/b.py",
                    "key_parameters": [{"fact_key": "other", "as": "win"}],
                })},
                {},
            ),
            (
                r"hooks.*removed",
                ["checks/kp.yml"],
                {"checks/kp.yml": yaml.safe_dump({
                    "id": "file_kp", "kind": "script", "script": "checks/kp.py", "key_parameters": ["win"],
                })},
                {"hooks": ["key_parameters"]},
            ),
            (
                "unknown placeholder",
                ["checks/tpl.yml"],
                {"checks/tpl.yml": yaml.safe_dump({
                    "id": "tpl", "kind": "log_regex", "pattern": "OK", "fact_key": "note",
                    "static_facts": {"s": "{ghost_param}"},
                })},
                {},
            ),
        ],
    )
    def test_p1_file_ref_checks_validated_at_pack_load(
        self, tmp_path: Path, match: str, checks_entry: list[Any],
        check_files: dict[str, str], extra_meta: dict[str, Any],
    ) -> None:
        with pytest.raises(ToolpackError, match=match):
            _build_pack(tmp_path / "packs", meta_extra={"checks": checks_entry, **extra_meta}, check_files=check_files)

    def test_p2_advisory_key_conflict_discards_all_facts_from_that_check_atomically(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture,
    ) -> None:
        script_body = (
            "import json\n"
            "print(json.dumps({'status': 'passed', 'facts': {'good_key': {'v': 1}, 'schema': 'hijack'}}))\n"
        )
        spec = _build_pack(
            tmp_path / "packs",
            meta_extra={"checks": [{"id": "adv_clash", "kind": "script", "script": "checks/c.py", "advisory": True}]},
            check_files={"checks/c.py": script_body},
        )
        out_dir = tmp_path / "out_clash"
        out_dir.mkdir()
        caplog.set_level(logging.WARNING)
        res = l4.run_l4_checks(l4.L4Input(spec=spec, output_root=out_dir))
        assert res.results[0].status is CheckStatus.FAILED
        assert res.results[0].advisory is True
        assert res.facts == {}
        assert "good_key" not in res.facts and "schema" not in res.facts
        assert any("adv_clash" in rec.getMessage() for rec in caplog.records)
        assert rc_status.apply_l4_to_verification({"status": "format_valid", "reasons": []}, res.results) == {
            "status": "format_valid", "reasons": [],
        }
