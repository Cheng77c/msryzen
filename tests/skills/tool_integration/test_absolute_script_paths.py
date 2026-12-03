"""Tests for absolute skill script paths and parent raw-log isolation rules (L5S-F7)."""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from topdown_agent.agent.prompt_budget import SKILL_SUBAGENT_MAX_CHARS
from topdown_agent.agent.tools import task_integrate, toolpack_check
from topdown_agent.runtime.skills import parse_manifest

ROOT = Path(__file__).resolve().parents[3]
SKILL_DIR = ROOT / "topdown_agent" / "skills" / "tool-integration"
SCRIPTS_DIR = SKILL_DIR / "scripts"
SUBAGENT_MD = SKILL_DIR / "SUBAGENT.md"
_SCRIPT_PATH_RE = re.compile(r"(/[^\s`'\"|]+/scripts/[A-Za-z0-9_.-]+\.py)")
_SCRIPT_DIR_RE = re.compile(r"(/[^\s`'\"|]+/scripts)/")
_BARE_SCRIPT_RE = re.compile(r"(?<![/\w])(?:probe_tool|scaffold_manifest|lint_pack|trial_report)\.py")
_REL_SCRIPTS_DIR_RE = re.compile(r"(?<![/\w])scripts/")
_EXPECTED_SCRIPTS = {"probe_tool.py", "scaffold_manifest.py", "lint_pack.py", "trial_report.py"}


_TRIAL_SOURCE_PHRASE = "由 `{skill_dir}/scripts/` 下的 `trial_report.py` 读自 `.run/execution.json`"
_SUBAGENT_BASE_CHARS = 4431   # L2b-F15: measured after tightening wording for per-delegation check limit (was 4437)


def _strip_pack_steps_example(text: str) -> str:
    """Strip the toolpack-internal ``scripts/`` steps example subsection if present."""
    return re.sub(r"\n### `steps`[\s\S]*?(?=\n## 结果怎么解读)", "", text)


def _assert_rendered_script_paths_exist(text: str) -> None:
    assert "{skill_dir}" not in text
    assert re.findall(r"(?<![/\w])topdown_agent/skills/tool-integration/scripts/", text) == []
    assert _REL_SCRIPTS_DIR_RE.findall(_strip_pack_steps_example(text)) == []
    script_paths = _SCRIPT_PATH_RE.findall(text)
    assert {Path(raw).name for raw in script_paths} >= _EXPECTED_SCRIPTS
    for raw in script_paths:
        path = Path(raw)
        assert path.is_absolute() and path.is_file(), raw
    for raw_dir in _SCRIPT_DIR_RE.findall(text):
        dir_path = Path(raw_dir)
        assert dir_path.is_absolute() and dir_path.is_dir(), raw_dir


def _run_probe(ws: Path, program: Path, name: str) -> dict:
    proc = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "probe_tool.py"), "--program", str(program), "--name", name],
        cwd=ws,
        capture_output=True,
        text=True,
        env={"PATH": "/usr/bin:/bin", "PYTHONPATH": ""},
        check=False,
    )
    assert proc.returncode == 0, f"{proc.stdout} {proc.stderr}"
    return json.loads(proc.stdout)


def test_subagent_prompt_injects_existing_absolute_script_paths(tmp_path: Path) -> None:
    """Rendered subagent system prompt resolves every script path to an existing file."""
    sub_raw = SUBAGENT_MD.read_text(encoding="utf-8")
    assert len(sub_raw) <= SKILL_SUBAGENT_MAX_CHARS
    assert len(_strip_pack_steps_example(sub_raw)) <= _SUBAGENT_BASE_CHARS
    assert "脚本在 `{skill_dir}/scripts/`，用 `bash` 执行：" in sub_raw
    assert sub_raw.count("不翻平台源码，读代码算预算且沙箱已屏蔽") == 1
    assert _TRIAL_SOURCE_PHRASE in sub_raw
    assert "`trial_report.py` 读自 `.run/execution.json`" in sub_raw
    assert "{skill_dir}/scripts/" in sub_raw

    req = task_integrate.IntegrateRequest(
        instruction="Probe and draft demo-tool",
        expect="",
        profile="integrate_tool",
        tool_name="demo-tool",
        parent_permissions=None,
        task_id="task-paths-1",
    )
    msgs = task_integrate._build_initial_messages(req, tmp_path, task_integrate.PROFILES["integrate_tool"])
    sys_prompt = str(msgs[0].content)
    _assert_rendered_script_paths_exist(sys_prompt)

    rendered_phrase = _TRIAL_SOURCE_PHRASE.replace("{skill_dir}", str(SKILL_DIR.resolve()))
    assert rendered_phrase in sys_prompt
    cleaned = sys_prompt.replace(rendered_phrase, "")
    assert _BARE_SCRIPT_RE.findall(cleaned) == []


def test_probe_tool_next_uses_absolute_existing_script_paths(tmp_path: Path) -> None:
    """probe_tool emits existing absolute script paths for both generic and OpenMS branches."""
    generic = tmp_path / "generic_tool.sh"
    generic.write_text("#!/bin/sh\necho 'generic 1.0'\n", encoding="utf-8")
    generic.chmod(0o755)

    ini_xml = '<PARAMETERS><NODE name="x"><ITEM name="p" value="1" type="string"/></NODE></PARAMETERS>'
    openms = tmp_path / "openms_mock.sh"
    openms.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "-write_ini" ]; then\n'
        f"  printf '%s\\n' '{ini_xml}' > \"$2\"\n"
        "  exit 0\n"
        "fi\n"
        "echo 'OpenMS mock --help'\n",
        encoding="utf-8",
    )
    openms.chmod(0o755)

    expected_scaffold = str((SCRIPTS_DIR / "scaffold_manifest.py").resolve())
    expected_lint = str((SCRIPTS_DIR / "lint_pack.py").resolve())
    for prog, tool_name, expected_flag in (
        (generic, "demo-generic", "--schema"),
        (openms, "demo-openms", "--openms-ini"),
    ):
        ws = tmp_path / f"ws-{tool_name}"
        ws.mkdir()
        env = _run_probe(ws, prog, tool_name)
        nxt = env["next"]
        assert expected_flag in nxt
        assert expected_scaffold in nxt and expected_lint in nxt
        assert _BARE_SCRIPT_RE.findall(nxt) == []
        for raw in _SCRIPT_PATH_RE.findall(nxt):
            assert Path(raw).is_absolute() and Path(raw).is_file(), raw


def test_toolpack_check_next_uses_shared_script_path_helper(tmp_path: Path) -> None:
    """toolpack_check reuses task_integrate's script path helper for trial_report.py."""
    expected_trial = task_integrate.tool_integration_script_path("trial_report.py")
    assert Path(expected_trial).is_absolute() and Path(expected_trial).is_file()
    assert expected_trial == str((SCRIPTS_DIR / "trial_report.py").resolve())

    checks = (
        {"ran": True, "ok": True},
        {"ran": True, "ok": True},
        {
            "present": True, "ran": True, "ok": True,
            "records": 1, "warnings": [], "record_dir": ".msryzen/integrations/demo/check-1/",
        },
    )
    chk = toolpack_check._build_check_receipt(
        "demo-tool",
        ".msryzen/toolpacks/demo-tool",
        {"available": True, "verified": True, "reasons": []},
        checks,
        toolpack_check.ReadinessResult(ready=True, missing=()),
    )
    assert expected_trial in chk["next"]
    assert _BARE_SCRIPT_RE.findall(chk["next"]) == []

    check_dir = tmp_path / ".msryzen" / "integrations" / "demo-tool" / "check-1"
    (check_dir / ".run").mkdir(parents=True)
    smoke_res = SimpleNamespace(ok=False, reasons=["non-zero exit"], facts={})
    fail_env = toolpack_check._example_failure_envelope(
        check_dir, smoke_res, ".msryzen/toolpacks/demo-tool", ".msryzen/integrations/demo-tool/check-1/",
    )
    assert expected_trial in fail_env["next_step"]
    assert _BARE_SCRIPT_RE.findall(fail_env["next_step"]) == []


def test_skill_card_forbids_parent_reading_raw_probe_outputs_and_transcript() -> None:
    """SKILL.md tells the parent to use structured receipts instead of reading raw probe logs."""
    body = parse_manifest(SKILL_DIR).body
    assert "附上 `record_dir` 证据" not in body
    for token in ("结构化回执", "transcript", "record_dir", "help.txt", "tool.ini", "subagents/*.jsonl", "界面"):
        assert token in body, token
