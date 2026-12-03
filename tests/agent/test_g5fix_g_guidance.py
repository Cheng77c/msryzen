"""FIX-G: agent-facing guidance (tool descriptions, run notices, error notes, skill cards).

Each case reads the text the model actually receives, from the real builder, and checks the one
instruction a trace showed missing (phase5/trace-review, clusters #1 #2 #5 #7 #8 #9 #15 #16 #17 #27
#29 #31 #33 #35). Phrases are chosen so that deleting the instruction turns the case red; the
anti-teaching guard (test_agent_visible_text_has_no_task_data) checks the same text for task data.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _desc(builder) -> str:
    (tool,) = builder(object())
    return tool.description


def _card(name: str) -> str:
    return (ROOT / "topdown_agent/skills" / name / "SKILL.md").read_text(encoding="utf-8")


# ── #7: bash description sends the model to jq, which the environment does not have ──────────


def test_bash_description_names_python_and_not_jq_as_the_reader() -> None:
    from topdown_agent.agent.tools.bash_ops import build_bash_tools

    d = _desc(build_bash_tools)
    assert "python3" in d, "the description must name the JSON reader that exists"
    # jq may appear only as a non-guaranteed / unavailable fallback note (D-377 Ruling 3)
    for m in re.finditer(r"jq", d):
        around = d[max(0, m.start() - 24): m.end() + 24]
        assert re.search(r"没有|不可用|未安装|not (installed|available)", around), around


def test_a_jq_failure_gets_a_note_that_names_the_reader_that_works() -> None:
    from topdown_agent.agent.tools.bash_ops import _missing_program_note

    out = "bash: line 1: jq: command not found\n[exit 127]"
    note = _missing_program_note("cat f.json | jq .a", out)
    assert "jq" in note and "python3" in note
    # silence on output that has nothing to do with it (the note costs context every time)
    assert _missing_program_note("ls", "a b c\n[exit 0]") == ""
    assert _missing_program_note("grep jq notes.txt", "jq is a tool\n[exit 0]") == ""


def test_low_rate_note_asks_to_be_passed_on() -> None:
    from topdown_agent.service import facts

    assert "转告用户" in facts._LOW_RATE_TAIL or "告诉用户" in facts._LOW_RATE_TAIL


# ── #35 #29 #16: a tool the check reports missing ────────────────────────────────────────────


def test_find_tools_says_what_to_do_and_not_do_for_a_missing_tool() -> None:
    from topdown_agent.agent.tools.find_tools import build_find_tools

    d = _desc(build_find_tools)
    assert "不要" in d and re.search(r"文件系统.{0,10}(查找|搜索|找)", d), "no filesystem hunt"
    assert "安装路径" in d and "请用户提供机器上的路径" in d, "neither show nor ask for paths"


def test_library_check_does_not_send_the_user_for_a_server_path() -> None:
    from topdown_agent.agent.tools import _shared

    assert re.search(r"never ask .{0,40}(server )?path", _shared._LIBRARY_CHECK), _shared._LIBRARY_CHECK


# ── #9 #31: scope of a run, sample grouping ──────────────────────────────────────────────────


def test_run_workflow_description_limits_the_run_to_what_was_asked_and_names_grouping() -> None:
    from topdown_agent.agent.tools.find_tools import build_find_tools
    from topdown_agent.agent.tools.run_workflow import build_run_workflow_tools

    d = _desc(build_run_workflow_tools)
    f = _desc(build_find_tools)
    assert re.search(r"用户没(有)?要求.{0,60}(不要|不加)", d), "no extra steps or reports unasked"
    assert "请用户提供机器上的路径" in f
    assert "实验名" in d and "一组" in d, "an empty experiment column merges the samples into one group"


def test_msconvert_filters_default_is_kept_unless_the_user_asks() -> None:
    from pathlib import Path

    skill_path = Path(__file__).resolve().parents[2] / "topdown_agent/skills/workflow-authoring/SKILL.md"
    skill_text = skill_path.read_text(encoding="utf-8")
    assert "msconvert" not in skill_text.lower()
    assert "格式转换" in skill_text and "filters" in skill_text and "peakPicking" in skill_text
    assert "保留默认" in skill_text and "告知用户" in skill_text


def _find_param_description(key: str, marker: str) -> str:
    from topdown_agent.service.specs import TOOL_SPECS
    for spec in TOOL_SPECS.values():
        pd = spec.param_defs.get(key)
        if pd is not None and marker in pd.description:
            return pd.description
    raise AssertionError(f"{key} not found")


# ── #23 (P2): two parameters that look tied and are not ──────────────────────────────────────


def test_precursor_window_and_true_tolerance_are_said_to_be_independent() -> None:
    from topdown_agent.service.specs import TOOL_SPECS
    block = TOOL_SPECS["msfragger-closed"].param_defs["precursor_tolerance_ppm"].description
    assert "precursor_true_tolerance_ppm" in block and "separate" in block, block


def test_no_topfd_feature_says_why_the_flashdeconv_route_sets_it() -> None:
    from topdown_agent.service.specs import TOOL_SPECS
    line = next(s.param_defs["no_topfd_feature"].description for s in TOOL_SPECS.values()
                if "no_topfd_feature" in s.param_defs)
    assert "FLASHDeconv" in line, line


# ── #17 #33: skill card for reading results ──────────────────────────────────────────────────


def test_result_card_requires_both_numbers_when_own_count_and_tool_count_differ() -> None:
    c = _card("result-analysis")
    assert re.search(r"自己.{0,20}(target-decoy|TDC).{0,60}(不一致|不同)", c), "own TDC vs tool's q-value"
    assert "并列" in c


def test_result_card_requires_relaying_flagged_warnings() -> None:
    c = _card("result-analysis")
    assert re.search(r"警示.{0,40}(转述|告诉用户)", c)


def test_sample_card_names_the_experiment_column_before_a_multi_sample_run() -> None:
    c = _card("sample-manifest")
    assert "实验名" in c and "一组" in c


def test_system_prompt_does_not_teach_a_reader_the_image_lacks() -> None:
    from topdown_agent.agent import prompts

    src = Path(prompts.__file__).read_text(encoding="utf-8")
    assert "jq" not in src


def test_a_tar_ownership_error_gets_the_no_same_owner_hint() -> None:
    from topdown_agent.agent.tools.bash_ops import _tar_owner_note

    out = "tar: a/b.txt: Cannot change ownership to uid 1000, gid 1000: Operation not permitted\n[exit 2]"
    assert "--no-same-owner" in _tar_owner_note("tar xzf pack.tgz", out)
    assert "--no-same-owner" in _tar_owner_note("cd d && tar -xf pack.tar", out)
    # nothing to say when the option is already there, tar is not involved, or no such error
    assert _tar_owner_note("tar xzf pack.tgz --no-same-owner", out) == ""
    assert _tar_owner_note("ls", out) == ""
    assert _tar_owner_note("tar xzf pack.tgz", "done\n[exit 0]") == ""


def test_tar_hint_is_not_triggered_by_look_alike_words() -> None:
    from topdown_agent.agent.tools.bash_ops import _tar_owner_note

    out = "x: Cannot change ownership to uid 1000, gid 1000: Operation not permitted\n[exit 2]"
    assert _tar_owner_note("guitar x", out) == ""
    assert _tar_owner_note("ls star.tar", out) == ""
    assert _tar_owner_note("echo startar", out) == ""


async def test_bash_tool_receipt_carries_the_tar_hint(tmp_path, monkeypatch) -> None:
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from topdown_agent.agent.tools import bash_ops

    out = "tar: a.txt: Cannot change ownership to uid 1000, gid 1000: Operation not permitted\n[Command failed with exit code 2]"
    monkeypatch.setattr(bash_ops, "run_sandboxed", AsyncMock(return_value=out))
    tool = bash_ops.build_bash_tools(SimpleNamespace(_workspace_root=tmp_path))[0]
    assert "--no-same-owner" in await tool.ainvoke({"commands": "tar xf pack.tar"})
    assert "--no-same-owner" not in await tool.ainvoke({"commands": "guitar x"})
