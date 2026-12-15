"""B28: every reason that reaches an approval card carries a stable code.

The card words the reason from the frontend dictionary by code + args, so the
English interface never shows the backend's Chinese. ``reason`` stays the same
Chinese text (logs, older frontends), and the zh dictionary must reproduce it
character for character — otherwise the Chinese interface's wording would drift.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from topdown_agent.agent.approval import build_generic_approval
from topdown_agent.agent.permissions import ASK_REASONS, MAX_ACTIVE_JOBS, PermissionFacts, decide

I18N = Path(__file__).resolve().parents[2] / "agent-chat-ui" / "src" / "i18n"
HAN = re.compile(r"[㐀-鿿豈-﫿]")


def _dictionary(lang: str) -> dict[str, str]:
    text = (I18N / f"{lang}.ts").read_text(encoding="utf-8")
    return {m.group(1): json.loads(m.group(2)) for m in re.finditer(
        r'^\s*"(approval\.reason\.[\w]+)":\s*("(?:[^"\\]|\\.)*"),\s*$', text, re.M)}


def _state(mode: str = "auto", **extra) -> dict:
    return {"approval_mode": mode, **extra}


# Every ask branch in permissions.decide, one case each.
CASES = [
    ("unregistered_tool", "no_such_tool", {}, _state(), {"tool": "no_such_tool"}),
    # 2026-10：项目外读默认放行，outside_workspace 只剩写入申请（scope=批准后记住的目录）；
    # 读还要问的（看图、别的对话的记忆）走 outside_workspace_read。
    ("outside_workspace", "write_file", {"file_path": "/srv/out/res.tsv", "text": "x"}, _state(),
     {"tool": "write_file", "path": "/srv/out/res.tsv", "scope": "/srv/out"}),
    ("outside_workspace_read", "view_image", {"file_path": "/opt/ref/logo.png"}, _state(),
     {"tool": "view_image", "path": "/opt/ref/logo.png", "scope": "/opt/ref/logo.png"}),
    ("destructive", "file_delete", {"file_path": "old.txt"}, _state(), {"tool": "file_delete"}),
    ("quota_active_jobs", "run_workflow", {"action": "start"},
     _state(), {"limit": MAX_ACTIVE_JOBS}),
    ("every_call", "register_toolpack", {"path": "toolpacks/x"}, _state(),
     {"tool": "register_toolpack"}),
    ("high_risk_auto", "manage_autosearch", {"run_id": "r-1", "action": "delete"}, _state(),
     {"tool": "manage_autosearch"}),
    ("needs_approval", "write_file", {"file_path": "a.txt", "content": "x"},
     _state("interactive"), {"tool": "write_file"}),
    ("overwrite_file", "write_file", {"file_path": "existing.txt", "text": "x"},
     _state(), {"tool": "write_file", "path": "existing.txt"}),
    ("bash_overwrite", "bash", {"commands": "echo x > existing.txt"}, _state(), {"path": "existing.txt"}),
    ("bash_unparsed", "bash", {"commands": "rm -rf 'unterminated"}, _state(), None),
    ("bash_command", "bash", {"commands": "rm -rf build"}, _state(), None),
    ("bash_commands", "bash", {"commands": "rm -rf build && rm -rf dist"}, _state(), None),
    # 只在桌面档出现（D149）；下面的用例为它设 STUDIO_SANDBOX_PROFILE=desktop。
    ("unsandboxed_code", "python_kernel", {"action": "exec", "code": "1"}, _state("interactive"),
     {"tool": "python_kernel"}),
    # A state directory inside the workspace (STUDIO_STATE_DIR set below): reads that may reach it.
    ("bash_state_scan", "bash", {"commands": "grep -r foo ."}, _state(), None),
    ("bash_state_unsure", "bash", {"commands": 'cd "$X" && cat a.txt'}, _state(), None),
]
_DESKTOP_ONLY = {"unsandboxed_code", "bash_state_scan", "bash_state_unsure"}


def test_every_code_is_exercised_by_a_case() -> None:
    assert {c[0] for c in CASES} == set(ASK_REASONS)


@pytest.mark.parametrize("code,tool,args,state,expected_args", CASES, ids=[c[0] for c in CASES])
def test_each_ask_carries_its_code_and_the_reason_is_its_template(
        tmp_path: Path, monkeypatch, code: str, tool: str, args: dict, state: dict,
        expected_args: dict | None) -> None:
    if code in _DESKTOP_ONLY:
        monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "desktop")
        monkeypatch.setenv("STUDIO_STATE_DIR", str(tmp_path / ".state"))
    (tmp_path / "existing.txt").write_text("original", encoding="utf-8")
    active_job_count = MAX_ACTIVE_JOBS if code == "quota_active_jobs" else 0
    d = decide(tool, args, state, workspace_root=str(tmp_path),
               facts=PermissionFacts(active_job_count=active_job_count))
    assert d.behavior == "ask", d
    assert d.code == code, d
    if expected_args is not None:
        assert d.code_args == expected_args
    assert d.reason == ASK_REASONS[code].format(**d.code_args)
    if code == "bash_commands":
        assert d.code_args["more"] == 1 and d.code_args["command"] == "rm -rf build"


def test_the_zh_dictionary_reproduces_every_backend_template_verbatim() -> None:
    zh = _dictionary("zh")
    assert {k.removeprefix("approval.reason.") for k in zh} == set(ASK_REASONS)
    for code, template in ASK_REASONS.items():
        assert zh[f"approval.reason.{code}"] == template, code


def test_the_en_dictionary_words_every_code_without_chinese_or_the_chinese_detail() -> None:
    en = _dictionary("en")
    assert {k.removeprefix("approval.reason.") for k in en} == set(ASK_REASONS)
    for code, template in ASK_REASONS.items():
        text = en[f"approval.reason.{code}"]
        assert not HAN.search(text), code
        # `detail` is Chinese prose from the bash rules; English never quotes it.
        assert "{detail}" not in text, code
        assert set(re.findall(r"\{(\w+)\}", text)) <= set(re.findall(r"\{(\w+)\}", template)), code


def test_the_generic_card_carries_the_code_and_its_args() -> None:
    d = decide("manage_autosearch", {"run_id": "r-1", "action": "delete"}, _state(), workspace_root="/ws")
    pending, _ = build_generic_approval(
        "manage_autosearch", {"run_id": "r-1", "action": "delete"}, "t-1", "tc-1",
        category=d.category, reason=d.reason, code=d.code, code_args=d.code_args)
    assert pending["permission"] == {
        "category": "op:manage_autosearch.delete", "reason": d.reason, "tool": "manage_autosearch",
        "code": "high_risk_auto", "args": {"tool": "manage_autosearch"},
    }
