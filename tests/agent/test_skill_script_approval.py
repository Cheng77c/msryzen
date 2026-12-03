"""Approval exemption tests for tool-integration skill scripts (L5S s1.4, Attack X1, D-288)."""
from __future__ import annotations

import shlex
from pathlib import Path

import pytest

import topdown_agent
from topdown_agent.agent import bash_rules, permissions

SCRIPTS_DIR = Path(topdown_agent.__file__).resolve().parent / "skills" / "tool-integration" / "scripts"
_POLICY = {"approval_mode": "auto", "approved_categories": [], "elevated_paths": []}


def _decide_bash(cmd: str, workspace: Path):
    return permissions.decide("bash", {"commands": cmd}, _POLICY, workspace_root=str(workspace))


@pytest.mark.parametrize(
    ("script_name", "args_tpl"),
    [
        ("probe_tool.py", "--program FileInfo --name file-info"),
        ("probe_tool.py", "--program tools/mytool --name mytool"),
        ("scaffold_manifest.py", "--openms-ini .msryzen/integrations/file-info/tool.ini --binary FileInfo"),
        ("lint_pack.py", ".msryzen/toolpacks/file-info"),
        ("trial_report.py", "--run-dir .msryzen/integrations/file-info/check-1"),
    ],
)
def test_skill_script_runs_without_approval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, script_name: str, args_tpl: str
) -> None:
    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: False)
    script_path = SCRIPTS_DIR / script_name
    assert script_path.is_file(), f"missing skill script {script_path}"
    decision = _decide_bash(f"python3 {shlex.quote(str(script_path))} {args_tpl}", tmp_path)
    assert decision.behavior == "allow", decision


def test_skill_script_approval_counterexamples(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    probe = SCRIPTS_DIR / "probe_tool.py"
    assert probe.is_file(), f"missing skill script {probe}"

    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: False)
    ext_prog = _decide_bash(
        f"python3 {shlex.quote(str(probe))} --program /opt/tools/FileInfo --name file-info",
        tmp_path,
    )
    assert ext_prog.behavior == "allow"
    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: True)
    ext_prog_unsandboxed = _decide_bash(
        f"python3 {shlex.quote(str(probe))} --program /opt/tools/FileInfo --name file-info",
        tmp_path,
    )
    assert ext_prog_unsandboxed.behavior == "ask"
    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: False)

    out_escape = _decide_bash(
        f"python3 {shlex.quote(str(probe))} --program FileInfo --name file-info --out-dir /etc/evil",
        tmp_path,
    )
    assert out_escape.behavior == "ask"

    outside_script = tmp_path.parent / "outside_script.py"
    outside = _decide_bash(f"python3 {shlex.quote(str(outside_script))} --help", tmp_path)
    assert outside.behavior == "ask"

    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: True)
    unsandboxed = _decide_bash(
        f"python3 {shlex.quote(str(probe))} --program FileInfo --name file-info",
        tmp_path,
    )
    assert unsandboxed.behavior == "ask"
