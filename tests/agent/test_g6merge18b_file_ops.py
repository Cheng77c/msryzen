"""File replacements are atomic, while appends keep an unshared inode."""

import json
import os
import subprocess
import sys
from unittest.mock import Mock

import pytest

from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools.file_ops import build_file_tools


def _overwrite_refused(result: str) -> dict:
    """The write_file refusal of a placeholder-only overwrite (a failure envelope)."""
    body = json.loads(result)
    assert body["ok"] is False and body["error_code"] == "OVERWRITE_REFUSED" and body["field"] == "text", body
    return body


@pytest.fixture
async def tools(tmp_path, file_workspace):
    adapter = AgentAdapter(Mock(), Mock(), tmp_path)
    config = await file_workspace(adapter)
    return {tool.name: tool.with_config(config) for tool in build_file_tools(adapter)}


OPERATIONS = [
    ("write_file", {"text": "new contents"}, "new contents"),
    ("write_file", {"text": " plus", "append": True}, "old contents plus"),
    ("edit_file", {"old_string": "old", "new_string": "new"}, "new contents"),
]


@pytest.mark.parametrize("name,params,expected", OPERATIONS)
async def test_single_link_write_and_edit_replace_while_append_stays_in_place(tools, tmp_path, name, params, expected):
    target = tmp_path / "target.txt"
    target.write_text("old contents", encoding="utf-8")
    inode = target.stat().st_ino
    with target.open("r", encoding="utf-8") as opened:
        result = await tools[name].ainvoke({"file_path": target.name, **params})
        assert not result.startswith("{"), result
        assert (target.stat().st_ino == inode) is bool(params.get("append"))
        assert opened.read() == (expected if params.get("append") else "old contents")
    assert target.read_text(encoding="utf-8") == expected


@pytest.mark.parametrize("name,params,expected", OPERATIONS)
async def test_hardlinked_writes_leave_the_other_name_unchanged(tools, tmp_path, name, params, expected):
    peer = tmp_path / "peer.txt"
    target = tmp_path / "target.txt"
    peer.write_text("old contents", encoding="utf-8")
    os.link(peer, target)

    result = await tools[name].ainvoke({"file_path": target.name, **params})

    assert not result.startswith("{"), result
    assert target.read_text(encoding="utf-8") == expected
    assert peer.read_text(encoding="utf-8") == "old contents"
    assert target.stat().st_ino != peer.stat().st_ino


@pytest.mark.parametrize("append", [False, True])
async def test_write_creates_a_new_file(tools, tmp_path, append):
    result = await tools["write_file"].ainvoke({"file_path": "new/result.txt", "text": "created\n", "append": append})
    assert not result.startswith("{"), result
    assert (tmp_path / "new/result.txt").read_text(encoding="utf-8") == "created\n"


async def test_append_keeps_output_from_a_running_external_writer(tools, tmp_path):
    target = tmp_path / "live.txt"
    target.write_text("initial\n", encoding="utf-8")
    script = """
import select, sys, time
with open(sys.argv[1], 'a', encoding='utf-8', buffering=1) as output:
    count = 0
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        output.write(f'external-{count}\\n')
        count += 1
        if count == 1:
            print('ready', flush=True)
        if select.select([sys.stdin], [], [], 0.01)[0]:
            sys.stdin.readline()
            break
    output.write('external-final\\n')
    print(count, flush=True)
"""
    writer = subprocess.Popen([sys.executable, "-u", "-c", script, str(target)],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert writer.stdout.readline().strip() == "ready"
        result = await tools["write_file"].ainvoke({"file_path": target.name, "text": "agent\n", "append": True})
    finally:
        output, _ = writer.communicate(input="stop\n", timeout=15)
    assert writer.returncode == 0
    assert not result.startswith("{"), result
    count = int(output.strip())
    lines = target.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "initial"
    assert lines.count("agent") == 1
    assert [line for line in lines if line.startswith("external-")] == [
        *(f"external-{i}" for i in range(count)), "external-final"]


@pytest.mark.parametrize("rel,payload", [
    ("analysis/input-audit.tsv",
     "input\\tbytes\\tsha256\\tevidence_or_limitation\\n"
     "data/sample_1.mzML\\t1048576\\tabc123\\tMS1 and MS2 characterized\\n"),
    ("analysis/table.TAB", "a\\tb\\n1\\t2\\n"),
    ("analysis/table.tsv", "a\\tb\n1\\t2\n"),
    ("analysis/table.csv", "a,b\\n1,2\\n"),
    ("analysis/table_no_trailing.csv", "a,b\\n1,2"),
])
async def test_write_file_warns_without_blocking_on_escaped_delimited_table(tools, tmp_path, rel, payload):
    from langchain_core.messages import ToolMessage

    from topdown_agent.agent.tool_result import Outcome, outcome

    result = await tools["write_file"].ainvoke({"file_path": rel, "text": payload})
    norm = rel.replace("\\", "/")
    assert result.startswith(f"File written successfully to {norm}.")
    assert "Warning:" in result and "literal" in result
    assert (tmp_path / norm).read_text(encoding="utf-8") == payload
    msg = ToolMessage(name="write_file", content=result, tool_call_id="w-escaped")
    assert outcome(msg) is Outcome.OK


@pytest.mark.parametrize("rel,payload,append", [
    ("analysis/normal.tsv", "col1\tcol2\nval1\tC:\\temp\\notes\n", False),
    ("analysis/normal.csv", "col1,col2\nval1,C:\\new\\file\n", False),
    ("analysis/1col_win_path.tsv", "raw_file\nC:\\temp\\sample1.raw\nC:\\temp\\sample2.raw\n", False),
    ("analysis/1col_win_path.tab", "raw_file\nC:\\temp\\sample1.raw\nC:\\temp\\sample2.raw\n", False),
    ("analysis/1col_regex.tsv", "regex_rule\n^\\t+MS1$\n^\\t+MS2$\n", False),
    ("analysis/single_line_win_path.csv", "sample1,C:\\new_batch\\run1.raw", False),
    ("analysis/single_line_rel_path.csv", "sample1,data\\new_batch\\run1.raw", False),
    ("analysis/two_rel_paths.tsv", "dir\\new_1\\a.raw\tdir\\new_2\\b.raw", False),
    ("notes.txt", "line1\\tline2\\n", False),
    ("analysis/appended.tsv", "a\\tb\\n", True),
])
async def test_write_file_normal_or_nondelimited_tables_have_exact_baseline_receipt(tools, rel, payload, append):
    result = await tools["write_file"].ainvoke({"file_path": rel, "text": payload, "append": append})
    assert result == f"File written successfully to {rel}."
    assert "Warning:" not in result


def _initial_99line_script() -> str:
    from pathlib import Path

    fixture = Path(__file__).resolve().parents[1] / "data" / "g6_write_overwrite_initial.py"
    return fixture.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "stub_payload",
    [
        "# Additional reproducibility/report material generation appended below.\n",
        "# TODO: fill in later\n...\n",
        '"""Placeholder docstring."""\npass\n',
        "# Placeholder stub\r\n# 待补充\r\nraise NotImplementedError()\r\n",
    ],
    ids=["trace_116_comment", "todo_ellipsis", "docstring_pass", "crlf_stub"],
)
async def test_write_file_blocks_comment_or_placeholder_overwrite_of_multiline_file(
    tools, tmp_path, stub_payload
):
    from langchain_core.messages import ToolMessage

    from topdown_agent.agent.tool_result import Outcome, outcome

    initial = _initial_99line_script()
    target = tmp_path / "analysis" / "assessment.py"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(initial, encoding="utf-8")

    result = await tools["write_file"].ainvoke(
        {"file_path": "analysis/assessment.py", "text": stub_payload, "append": False}
    )

    body = _overwrite_refused(result)
    # Must preserve original multi-line file untouched.
    assert target.read_text(encoding="utf-8") == initial
    # Actionable next steps must be clear and consistent in EN & ZH.
    steps = body["next_step"]
    assert "append=True" in steps
    assert "edit_file" in steps
    assert 'text=""' in steps
    assert ("overwrite" in body["message"].lower()) and ("覆盖" in body["message"])
    assert ("append" in steps.lower()) and ("追加" in steps)
    assert ("clear" in steps.lower()) and ("清空" in steps)
    msg = ToolMessage(name="write_file", content=result, tool_call_id="w-blocked")
    assert outcome(msg) is Outcome.FAILED

    # Passing append=True immediately succeeds on the same comment text.
    appended = await tools["write_file"].ainvoke(
        {"file_path": "analysis/assessment.py", "text": stub_payload, "append": True}
    )
    assert appended.startswith("File written successfully to analysis/assessment.py."), appended
    assert target.read_bytes() == (initial + stub_payload).encode("utf-8")


async def test_write_file_blocks_crlf_existing_file_stub_overwrite_and_warns_on_shrink(tools, tmp_path):
    from langchain_core.messages import ToolMessage

    from topdown_agent.agent.tool_result import Outcome, outcome

    initial = _initial_99line_script().replace("\n", "\r\n")
    target = tmp_path / "analysis" / "win_script.py"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(initial.encode("utf-8"))

    blocked = await tools["write_file"].ainvoke(
        {"file_path": "analysis/win_script.py", "text": "# replaced?\r\n# TODO\r\n", "append": False}
    )
    _overwrite_refused(blocked)
    assert target.read_bytes() == initial.encode("utf-8")

    # Replacing with a much shorter valid script succeeds with a non-blocking shrinkage Warning.
    short_valid = 'import json\r\nprint(json.dumps({"ok": True}))\r\n'
    shrunk = await tools["write_file"].ainvoke(
        {"file_path": "analysis/win_script.py", "text": short_valid, "append": False}
    )
    assert shrunk.startswith("File written successfully to analysis/win_script.py."), shrunk
    assert "Warning:" in shrunk
    assert target.read_bytes() == short_valid.encode("utf-8")
    msg = ToolMessage(name="write_file", content=shrunk, tool_call_id="w-shrunk")
    assert outcome(msg) is Outcome.OK


@pytest.mark.parametrize(
    "rel,existing,replacement",
    [
        # Class 1: intentional clearing
        ("analysis/clear_me.py", _initial_99line_script(), ""),
        # Class 2: shorter valid rewrite (including with leading comment)
        ("analysis/short_rewrite.py", _initial_99line_script(), "# concise rewrite\nprint('ok')\n"),
        ("analysis/single_stmt.py", _initial_99line_script(), "RESULT = {'ok': True}\n"),
        # Class 3: comment-heavy docs, configs, and already comment-dominated files
        ("analysis/notes.md", "# Old Title\n\nSome paragraph.\n\n## Section\nBody.\n", "# New Title\n# Subtitle\n"),
        ("config/settings.ini", "[core]\nworkers = 4\nmode = fast\n", "# all options commented out\n# workers = 2\n"),
        ("config/params.yaml", "alpha: 1\nbeta: 2\ngamma: 3\n", "# disabled defaults\n# alpha: 1\n"),
        (".gitignore", "*.pyc\n__pycache__/\ndist/\n", "# ignore build outputs\n# kept empty for now\n"),
        ("analysis/comments_only.py", "# note 1\n# note 2\n# note 3\nX = 1\n", "# updated note 1\n# updated note 2\n"),
    ],
    ids=[
        "intentional_clear",
        "shorter_valid_with_comment",
        "shorter_valid_single_stmt",
        "markdown_headings",
        "ini_comments",
        "yaml_comments",
        "gitignore_comments",
        "previously_comment_heavy_py",
    ],
)
async def test_write_file_zero_false_positives_on_valid_overwrites(
    tools, tmp_path, rel, existing, replacement
):
    target = tmp_path / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(existing, encoding="utf-8")

    result = await tools["write_file"].ainvoke({"file_path": rel, "text": replacement, "append": False})
    assert result.startswith(f"File written successfully to {rel}."), result
    assert not result.startswith("{"), result
    assert target.read_text(encoding="utf-8") == replacement


async def test_write_file_new_file_append_and_edit_file_unchanged(tools, tmp_path):
    # Class 4: new file with comment-only text must not be blocked.
    new_res = await tools["write_file"].ainvoke(
        {"file_path": "analysis/new_stub.py", "text": "# new placeholder\npass\n", "append": False}
    )
    assert new_res == "File written successfully to analysis/new_stub.py."

    # edit_file and append=True remain unchanged on multi-line code files.
    code = _initial_99line_script()
    target = tmp_path / "analysis" / "keep_edit.py"
    target.write_text(code, encoding="utf-8")

    app_res = await tools["write_file"].ainvoke(
        {"file_path": "analysis/keep_edit.py", "text": "# trailing note\n", "append": True}
    )
    assert app_res == "File written successfully to analysis/keep_edit.py."

    edit_res = await tools["edit_file"].ainvoke(
        {"file_path": "analysis/keep_edit.py", "old_string": '    main(".")', "new_string": "    # disabled main"}
    )
    assert edit_res == "Edited analysis/keep_edit.py."


@pytest.mark.parametrize(
    "payload,should_allow",
    [
        ('"""doc"""; x = 1\n', True),
        ("'''doc''' ; result = 42\n", True),
        ('"""escaped \\""" quote""".strip()\n', True),
        ('"""\nheader\n""" ; x = 1\n', True),
        ('"""doc""" # only trailing comment\n', False),
        ('"""doc"""; pass\n', False),
    ],
    ids=[
        "dbl_triple_inline_code",
        "sgl_triple_inline_code",
        "escaped_triple_method_call",
        "multiline_doc_closing_inline_code",
        "triple_trailing_comment_only",
        "triple_trailing_placeholder_only",
    ],
)
async def test_write_file_triple_quote_trailing_code_distinguished_from_stubs(
    tools, tmp_path, payload, should_allow
):
    target = tmp_path / "analysis" / "sdoc.py"
    target.parent.mkdir(parents=True, exist_ok=True)
    initial = "a = 1\nb = 2\nc = 3\n"
    target.write_text(initial, encoding="utf-8")

    result = await tools["write_file"].ainvoke({"file_path": "analysis/sdoc.py", "text": payload, "append": False})
    if should_allow:
        assert result.startswith("File written successfully to analysis/sdoc.py."), result
        assert target.read_text(encoding="utf-8") == payload
    else:
        _overwrite_refused(result)
        assert target.read_text(encoding="utf-8") == initial


async def test_write_file_blocks_stub_overwrite_when_existing_has_midline_multiline_strings(tools, tmp_path):
    # Reproduces P2-3: SQL = """\nSELECT 1\nFROM t\n""" must not flip subsequent lines into comments.
    sql_mod = tmp_path / "analysis" / "sqlmod.py"
    sql_mod.parent.mkdir(parents=True, exist_ok=True)
    initial_sql = (
        'SQL = """\n'
        "SELECT 1\n"
        "FROM t\n"
        '"""\n'
        "a = 1\n"
        "b = 2\n"
        "c = 3\n"
        "d = 4\n"
        "e = 5\n"
        "f = 6\n"
    )
    sql_mod.write_text(initial_sql, encoding="utf-8")

    blocked = await tools["write_file"].ainvoke(
        {"file_path": "analysis/sqlmod.py", "text": "# stub\n", "append": False}
    )
    _overwrite_refused(blocked)
    assert sql_mod.read_text(encoding="utf-8") == initial_sql

    # Also test mid-line single-triple quotes with trailing code on closing line and indented close.
    tmpl_mod = tmp_path / "analysis" / "tmplmod.py"
    initial_tmpl = (
        "TMPL = '''\n"
        "  row\n"
        "  ''' + 'end'\n"
        "x = 10\n"
        "y = 20\n"
    )
    tmpl_mod.write_text(initial_tmpl, encoding="utf-8")
    blocked_tmpl = await tools["write_file"].ainvoke(
        {"file_path": "analysis/tmplmod.py", "text": "# placeholder\n", "append": False}
    )
    _overwrite_refused(blocked_tmpl)
    assert tmpl_mod.read_text(encoding="utf-8") == initial_tmpl

    # Ensure '# """' in a comment or '\'"""\'' inside single-quoted string never causes false literal state.
    comment_mod = tmp_path / "analysis" / "comment_with_triple.py"
    comment_mod.write_text(
        '# see """ docstring syntax\n'
        "# line 2\n"
        "# line 3\n"
        "x = 1\n",
        encoding="utf-8",
    )
    allowed_comment = await tools["write_file"].ainvoke(
        {"file_path": "analysis/comment_with_triple.py", "text": "# replacement comment\n", "append": False}
    )
    assert allowed_comment.startswith("File written successfully to analysis/comment_with_triple.py."), allowed_comment
