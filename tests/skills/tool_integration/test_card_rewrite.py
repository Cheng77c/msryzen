"""Acceptance and attack tests for the rewritten tool-integration card (L5S-1ef, Attacks A5/A6)."""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from tests.agent.test_agent_visible_text_has_no_task_data import hits, visible_texts
from tests.agent.test_prompt_no_task_terms import task_vocabulary, violations
from tests.helpers.user_pack import write_user_pack
from tests.skills.test_card_structure import (
    _extract_ast_error_codes,
    validate_card,
)
from topdown_agent.runtime.skills import parse_manifest
from topdown_agent.service.packs import loader as pack_loader
from topdown_agent.service.toolpacks import ToolpackError

ROOT = Path(__file__).resolve().parents[3]
SKILL_DIR = ROOT / "topdown_agent" / "skills" / "tool-integration"
SUBAGENT_MD = SKILL_DIR / "SUBAGENT.md"
SCRIPTS_DIR = SKILL_DIR / "scripts"
FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"

_APPROVAL_CLAIM_RE = re.compile(r"审批|放行|请求确认|approv", re.IGNORECASE)
_EXPECTED_SCRIPT_CODES = frozenset({
    "OUT_PATH_OUTSIDE_WORKSPACE",
    "INVALID_NAME",
    "PROGRAM_NOT_FOUND",
    "NOT_A_PROGRAM",
    "INSTALLER_NOT_SUPPORTED",
    "SCHEMA_UNREADABLE",
    "INI_PARSE_FAILED",
    "PACK_EXISTS",
    "MANIFEST_NOT_FOUND",
    "MANIFEST_UNREADABLE",
    "LEGACY_PACK_FORMAT",
    "SCHEMA_INVALID",
    "PROBE_TEXT_COPIED",
    "DRAFT_PLACEHOLDER_LEFT",
    "RUN_NOT_FOUND",
    "RUN_NOT_FINISHED",
    "RUN_FAILED",
    "REQUIRED_OUTPUT_MISSING",
    "ZERO_RECORDS",
    "NOTHING_PROCESSED",
    "REFERENCE_MISMATCH",
})


def _run_script(ws: Path, script_name: str, *args: str) -> dict:
    proc = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / script_name), *args],
        cwd=ws,
        capture_output=True,
        text=True,
        env={"PATH": "/usr/bin:/bin", "PYTHONPATH": ""},
        check=False,
    )
    assert proc.returncode == 0, f"{script_name} failed ({proc.returncode}): {proc.stdout} {proc.stderr}"
    return json.loads(proc.stdout)


def test_tool_integration_card_opts_into_procedure_structure() -> None:
    manifest = parse_manifest(SKILL_DIR)
    assert manifest.metadata.get("pack") == "platform"
    assert manifest.metadata.get("card-type") == "procedure"
    assert SUBAGENT_MD.is_file()
    sub_text = SUBAGENT_MD.read_text(encoding="utf-8")
    assert 0 < len(sub_text) <= 6000
    assert "SUBAGENT.md" not in manifest.body
    assert "integrate_tool" in manifest.body and "register_toolpack" in manifest.body
    assert validate_card(SKILL_DIR) == []


def test_tool_integration_card_has_no_approval_claims_or_task_terms() -> None:
    for path in (SKILL_DIR / "SKILL.md", SUBAGENT_MD):
        text = path.read_text(encoding="utf-8")
        assert _APPROVAL_CLAIM_RE.findall(text) == [], path.name
        assert violations(text, task_vocabulary(), whole_word=True) == [], path.name
    card_hits = [h for h in hits(visible_texts()) if h.startswith("topdown_agent/skills/tool-integration/")]
    assert card_hits == []


def test_trial_report_uses_literal_error_codes_and_scripts_stay_off_subagent_card() -> None:
    ast_codes, ast_errors = _extract_ast_error_codes(SCRIPTS_DIR)
    assert ast_errors == []
    assert ast_codes == _EXPECTED_SCRIPT_CODES

    sub_text = SUBAGENT_MD.read_text(encoding="utf-8")
    for script_name in ("probe_tool.py", "scaffold_manifest.py", "lint_pack.py", "trial_report.py"):
        assert script_name not in sub_text, script_name
    for code in (
        "SANDBOX_UNAVAILABLE", "INSTALLER_NOT_SUPPORTED", "DRAFT_PLACEHOLDER_LEFT",
        "PROBE_TEXT_COPIED", "SCHEMA_INVALID", "EXAMPLE_RUN_FAILED",
    ):
        assert code in sub_text, code


def test_attack_a5_scripts_and_card_chain_executable_next_steps(tmp_path: Path) -> None:
    tool = tmp_path / "demo_tool.sh"
    tool.write_text("#!/bin/sh\necho 'demo 1.0'\n", encoding="utf-8")
    tool.chmod(0o755)

    probe_env = _run_script(tmp_path, "probe_tool.py", "--program", str(tool), "--name", "demo-tool")
    assert "scaffold_manifest.py" in probe_env["next"] and "lint_pack.py" in probe_env["next"]

    scaffold_env = _run_script(
        tmp_path,
        "scaffold_manifest.py",
        "--openms-ini",
        str(FIXTURES_DIR / "DecoyDemo.ini"),
        "--binary",
        "/usr/bin/DecoyDemo",
    )
    assert "register_toolpack(action='check'" in scaffold_env["next"]

    # The draft's summary and descriptions are TODO(subagent) placeholders (lint errors until rewritten, L2b-F14).
    manifest = tmp_path / ".msryzen" / "toolpacks" / "decoy-demo" / "3.5.0" / "tools" / "decoy-demo" / "meta.yml"
    draft_text = manifest.read_text(encoding="utf-8")
    manifest.write_text(re.sub(r"TODO\(subagent\):[^\"]*", "rewritten by the subagent", draft_text), encoding="utf-8")
    lint_env = _run_script(tmp_path, "lint_pack.py", ".msryzen/toolpacks/decoy-demo")
    assert "register_toolpack(action='check'" in lint_env["next"]

    check_dir = tmp_path / ".msryzen" / "integrations" / "decoy-demo" / "check-1"
    check_dir.mkdir(parents=True)
    (check_dir / ".run").mkdir()
    for src in (FIXTURES_DIR / "trial_pass").iterdir():
        if src.is_file():
            (check_dir / src.name).write_bytes(src.read_bytes())
    for src in (FIXTURES_DIR / "trial_pass" / ".run").iterdir():
        (check_dir / ".run" / src.name).write_bytes(src.read_bytes())

    trial_env = _run_script(
        tmp_path,
        "trial_report.py",
        "--run-dir",
        ".msryzen/integrations/decoy-demo/check-1",
    )
    assert "register_toolpack(action='register'" in trial_env["next"]

    sub_body = SUBAGENT_MD.read_text(encoding="utf-8")
    for marker in (
        "action='plan'",
        "action='help'",
        "action='scaffold'",
        "action='check'",
        "register_toolpack",
        "submit_result",
    ):
        assert marker in sub_body, marker
    for gone in ("probe_tool.py", "scaffold_manifest.py", "lint_pack.py", "trial_report.py"):
        assert gone not in sub_body, gone

    parent_body = parse_manifest(SKILL_DIR).body
    for marker in ("integrate_tool", "register_toolpack", "ready_to_register"):
        assert marker in parent_body


def test_card_binary_program_example_passes_strict_loader(tmp_path: Path) -> None:
    """Card teaches pack-relative binary.program (without pack:) and loader validates it."""
    body = SUBAGENT_MD.read_text(encoding="utf-8")
    assert "`binary.program` 写包内相对路径" in body
    assert "`pack:` 只用于 `steps.args` 与 `config.fields`" in body

    match = re.search(r"`binary\.program` 写包内相对路径（如 `([^`\n]+)`）", body)
    assert match is not None, "card must give a concrete binary.program path example"
    rel_prog = match.group(1)
    assert not rel_prog.startswith("pack:"), rel_prog

    def _write_pack(root: Path, program_value: str) -> Path:
        suite_dir = write_user_pack(
            root,
            "demo-pack",
            "1.0",
            tools={
                "demo-pack": {
                    "label": "Demo Pack",
                    "summary": "Neutral binary.program path check",
                    "family": ["bottom-up"],
                    "binary": {"program": program_value},
                    "supported_input_extensions": [".dat"],
                    "inputs": [{"role": "source", "type": "file", "extensions": [".dat"]}],
                    "outputs": [{"pattern": "*.out", "type": "file", "required": True}],
                    "params": [
                        {"name": "threads", "type": "int", "default": 1, "core": True, "description": "threads"},
                    ],
                    "run": {
                        "kind": "argv",
                        "argv": {
                            "inputs": [{"role": "source", "extensions": [".dat"]}],
                            "output": {"flag": "-o", "name": "{stem}.out"},
                        },
                    },
                },
            },
            tool_files={"demo-pack": {rel_prog: "#!/bin/sh\nexit 0\n"}},
        )
        exe = suite_dir / "tools" / "demo-pack" / rel_prog
        exe.chmod(0o755)
        return suite_dir

    valid_pack = _write_pack(tmp_path / "good", rel_prog)
    spec = pack_loader.load_suite(valid_pack, origin="workspace", strict=True)["demo-pack"]
    assert spec.default_binary == str((valid_pack / "tools" / "demo-pack" / rel_prog).resolve())

    invalid_pack = _write_pack(tmp_path / "bad", f"pack:{rel_prog}")
    with pytest.raises(ToolpackError):
        pack_loader.load_suite(invalid_pack, origin="workspace", strict=True)


def test_card_preserves_d378_help_exit_code_and_registration_rules() -> None:
    """Card enforces smoke verification for --help, exit_code source, and registration gates."""
    sub_body = SUBAGENT_MD.read_text(encoding="utf-8")
    parent_body = parse_manifest(SKILL_DIR).body
    assert "`--help` 可能自述有误，以 `check` 冒烟核验为准" in sub_body
    assert "平台 `check` 读自 `.run/execution.json`" in sub_body
    assert "`trial_report.py` 写入" not in sub_body
    assert "注册成功前不说「集成已完成」" in parent_body
    assert "被拒停下问用户、不换参数重试" in parent_body


def test_parent_card_smoke_fields_and_partial_guidance_match_contract() -> None:
    """D-524 P1: SKILL.md cites L5S 10.4 smoke fields (no smoke.ok) and partial follow-up action."""
    parent_body = parse_manifest(SKILL_DIR).body
    read_sec = parent_body.split("## 结果怎么解读", 1)[1].split("## 失败码含义", 1)[0]
    assert "smoke.ok" not in parent_body
    for field in ("exit_code", "products", "processed", "verdict"):
        assert field in read_sec, field
    assert "partial" in read_sec and "续跑" in read_sec


def test_subagent_card_includes_sandbox_budget_codes_and_delegates_download() -> None:
    """D-524 P2: SUBAGENT.md lists WRITE_OUT_OF_SCOPE_IN_SUBAGENT/CHECK_BUDGET_EXHAUSTED and no auto-download."""
    sub_body = SUBAGENT_MD.read_text(encoding="utf-8")
    assert "WRITE_OUT_OF_SCOPE_IN_SUBAGENT" in sub_body
    assert "CHECK_BUDGET_EXHAUSTED" in sub_body
    assert "获取可以自动" not in sub_body
    assert "needs_parent" in sub_body and "parent_actions" in sub_body
    assert "不出网" in sub_body


def test_subagent_card_check_budget_row_clarifies_per_delegation_limit() -> None:
    """CHECK_BUDGET_EXHAUSTED row states the 6-call cap applies per delegation and excludes prior check-*."""
    sub_body = SUBAGENT_MD.read_text(encoding="utf-8")
    assert len(sub_body) <= 6000
    budget_row = next(ln for ln in sub_body.splitlines() if "CHECK_BUDGET_EXHAUSTED" in ln)
    assert "本次委派" in budget_row
    assert "check-*" in budget_row
    assert "不计" in budget_row
    assert "草稿" in budget_row and "记录" in budget_row


def test_cards_enforce_subagent_example_subset_and_parent_resume_on_partial() -> None:
    """SUBAGENT.md forbids full datasets / limits trials to example/ subset; SKILL.md enforces partial resume."""
    sub_body = SUBAGENT_MD.read_text(encoding="utf-8")
    parent_body = parse_manifest(SKILL_DIR).body
    assert len(sub_body) <= 6000
    assert len(parent_body) <= 4000
    assert "example/" in sub_body and "最小子集" in sub_body and "全量" in sub_body

    read_sec = parent_body.split("## 结果怎么解读", 1)[1].split("## 失败码含义", 1)[0]
    partial_line = next(ln for ln in read_sec.splitlines() if "`partial`" in ln)
    assert "suite.yml" in partial_line and "meta.yml" in partial_line and "check" in partial_line
    assert "续派" in partial_line and "integrate_tool" in partial_line
    assert "bash" in partial_line and "register_toolpack" in partial_line
