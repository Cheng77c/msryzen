import json

import pytest

from tests.helpers.state import state_env
from topdown_agent.agent import bash_rules, goal
from topdown_agent.agent.permissions import decide
from topdown_agent.workspace.layout import thread_state_dir

THREAD = "session"
OPERATIONS = [
    ("write_file", {"file_path": "{raw}", "text": "x"}, "write"),
    ("edit_file", {"file_path": "{raw}"}, "edit"),
    ("copy_file", {"source_path": "source.txt", "destination_path": "{raw}"}, "copy"),
    ("move_file", {"source_path": "source.txt", "destination_path": "{raw}"}, "move"),
    ("ptm_lookup", {"op": "protocol", "scenario": "histone", "output_path": "{raw}"}, "ptm"),
    ("uniprot_search", {"query": "TP53", "output_path": "{raw}"}, "uniprot"),
    ("convert_library", {"action": "start", "source_path": "source.parquet", "output_path": "{raw}"}, "convert"),
    ("bash", {"commands": "printf x > {raw}"}, "redirect"),
    ("bash", {"commands": "printf x >> {raw}"}, "append"),
    ("bash", {"commands": "tee {raw}"}, "tee"),
    ("bash", {"commands": "cp source.txt {raw}"}, "cp"),
    ("bash", {"commands": "mv source.txt {raw}"}, "mv"),
]


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: False)
    monkeypatch.setattr(goal, "is_demo", lambda _thread: False)
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "source.txt").write_text("source")
    return root


def _written(root):
    return thread_state_dir(root, THREAD) / "written.jsonl"


def _register(root, rel):
    path = _written(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"rel": rel, "at": "2026-11-01T00:00:00.000000Z", "by": "write_file"}) + "\n")
    return path


def _decide(workspace, tool, args, grants=(), *, thread=THREAD):
    return decide(tool, args, {"approval_mode": "auto", "approved_categories": list(grants)},
                  workspace_root=str(workspace), thread_id=thread)


@pytest.mark.parametrize("tool,template", [pytest.param(tool, args, id=name) for tool, args, name in OPERATIONS])
@pytest.mark.parametrize("kind", ["missing", "written", "customer", "external"])
def test_overwrite_matrix(workspace, tool, template, kind):
    raw = "../outside.txt" if kind == "external" else "result.txt"
    if kind != "missing":
        (workspace / raw).write_text("existing")
    if kind == "written":
        _register(workspace, raw)
    args = {key: value.format(raw=raw) for key, value in template.items()}
    verdict = _decide(workspace, tool, args)
    if kind == "external":
        if tool == "bash":
            assert (verdict.behavior, verdict.code) == ("deny", None), verdict
        else:
            assert (verdict.behavior, verdict.code) == ("ask", "outside_workspace")
    elif kind == "customer":
        if tool == "bash":
            assert (verdict.behavior, verdict.code, verdict.category) == ("ask", "bash_overwrite", None)
        else:
            assert (verdict.behavior, verdict.code, verdict.category) == (
                "ask", "overwrite_file", "overwrite:result.txt",
            )
    else:
        assert verdict.behavior == "allow", verdict


@pytest.mark.parametrize("kind", ["invalid-row", "unreadable"])
def test_unreadable_ledger_requires_approval(workspace, kind):
    (workspace / "existing.txt").write_text("existing")
    if kind == "invalid-row":
        path = _register(workspace, "existing.txt")
        with path.open("a") as output:
            output.write("{\n")
    else:
        _written(workspace).mkdir(parents=True)
    file = _decide(workspace, "write_file", {"file_path": "existing.txt"})
    shell = _decide(workspace, "bash", {"commands": "printf x > existing.txt"})
    assert (file.behavior, file.code) == ("ask", "overwrite_file")
    assert (shell.behavior, shell.code) == ("ask", "bash_overwrite")


def test_overwrite_grant_is_for_one_file(workspace):
    for name in ("one.txt", "two.txt"):
        (workspace / name).write_text("existing")
    grants = ["overwrite:one.txt", "tool:write_file", "tool:bash"]
    assert _decide(workspace, "write_file", {"file_path": "one.txt"}, grants).behavior == "allow"
    assert _decide(workspace, "write_file", {"file_path": "two.txt"}, grants).code == "overwrite_file"
    assert _decide(workspace, "bash", {"commands": "printf x > one.txt"}, grants).code == "bash_overwrite"


def test_ledger_membership_is_per_session(workspace):
    (workspace / "result.txt").write_text("existing")
    _register(workspace, "result.txt")
    assert _decide(workspace, "edit_file", {"file_path": "result.txt"}, thread="another").code == "overwrite_file"


@pytest.mark.parametrize("tool", ["copy_file", "move_file"])
def test_transfer_checks_the_file_inside_the_directory(workspace, tool):
    (workspace / "results").mkdir()
    args = {"source_path": "source.txt", "destination_path": "results"}
    assert _decide(workspace, tool, args).behavior == "allow"
    (workspace / "results/source.txt").write_text("existing")
    ask = _decide(workspace, tool, args)
    assert (ask.behavior, ask.code, ask.category) == ("ask", "overwrite_file", "overwrite:results/source.txt")


@pytest.mark.parametrize("tool", ["ptm_lookup", "uniprot_search", "convert_library"])
def test_output_path_uses_overwrite_judgement(workspace, tool):
    (workspace / "result.txt").write_text("existing")
    verdict = _decide(workspace, tool, {"output_path": "result.txt"})
    assert (verdict.behavior, verdict.code, verdict.category) == ("ask", "overwrite_file", "overwrite:result.txt")


@pytest.mark.parametrize(("tool", "args", "code"), [
    ("write_file", {"file_path": "existing.txt", "text": "new"}, "overwrite_file"),
    ("bash", {"commands": "echo new > existing.txt"}, "bash_overwrite"),
])
def test_active_goal_declines_overwriting_a_customer_file(tmp_path, monkeypatch, tool, args, code):
    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: False)
    state_env(monkeypatch, tmp_path)
    (tmp_path / "existing.txt").write_text("original")
    goal.create(THREAD, "g")
    decision = decide(tool, args, {"approval_mode": "auto"}, workspace_root=str(tmp_path))
    assert (decision.behavior, decision.code) == ("ask", code)
    assert goal.review_ask(THREAD, decision.code, unsandboxed=False, code_args=decision.code_args) == "decline"


@pytest.mark.parametrize("command", [
    pytest.param("cp *.csv sub/", id="glob-cp-slash"),
    pytest.param("cp -r d1/* d2/", id="glob-cp-recursive"),
    pytest.param("cp *.txt dir", id="glob-cp-dir"),
    pytest.param("cp -t dir *.txt", id="glob-cp-t"),
    pytest.param("cp *.missing dir", id="glob-unmatched-dir"),
    pytest.param("echo x > a\\ b.txt", id="escaped-space"),
    pytest.param("cp --debug source.txt a.csv", id="cp-debug"),
    pytest.param("cp -Z source.txt a.csv", id="cp-Z"),
    pytest.param("cp --dereference source.txt a.csv", id="cp-dereference"),
    pytest.param("mv -Z source.txt a.csv", id="mv-Z"),
    pytest.param("mv --exchange source.txt a.csv", id="mv-exchange"),
    pytest.param("env cp source.txt a.csv", id="env-cp"),
    pytest.param("timeout 5 cp source.txt a.csv", id="timeout-cp"),
    pytest.param("nice -n 5 cp source.txt a.csv", id="nice-cp"),
    pytest.param("nohup cp source.txt a.csv", id="nohup-cp"),
    pytest.param("command cp source.txt a.csv", id="command-cp"),
    pytest.param("echo source.txt | xargs cp a.csv", id="xargs-cp"),
    pytest.param("sort -o a.csv source.txt", id="sort-o"),
    pytest.param("ln -sf source.txt a.csv", id="ln-sf"),
])
def test_bash_overwrite_catches_globs_escapes_flags_wrappers_sort_and_ln(tmp_path, monkeypatch, command):
    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: False)
    state_env(monkeypatch, tmp_path)
    ws = tmp_path / "ws"
    ws.mkdir()
    for d in ("sub", "d1", "d2", "dir"):
        (ws / d).mkdir()
    for name in ("source.txt", "a.csv", "a.txt", "a b.txt", "d1/item.txt",
                 "sub/a.csv", "d2/item.txt", "dir/a.txt"):
        (ws / name).write_text("customer\n")
    verdict = decide("bash", {"commands": command}, {"approval_mode": "auto"},
                     workspace_root=str(ws), thread_id=THREAD)
    assert (verdict.behavior, verdict.code, verdict.category) == ("ask", "bash_overwrite", None), verdict
    goal.create(THREAD, "g")
    assert goal.review_ask(THREAD, verdict.code, unsandboxed=False, code_args=verdict.code_args) == "decline"


@pytest.mark.parametrize("action", ["status", "verify", "cancel"])
def test_convert_library_non_start_actions_do_not_trigger_overwrite(workspace, action):
    (workspace / "lib.tsv").write_text("existing")
    verdict = _decide(workspace, "convert_library", {"action": action, "output_path": "lib.tsv"})
    assert verdict.behavior == "allow", verdict


def test_bash_overwrite_merges_other_ask_reasons(workspace, monkeypatch):
    monkeypatch.setattr(bash_rules, "network_profile", lambda: "proxied")
    (workspace / "existing.txt").write_text("customer")
    (workspace / "other.txt").write_text("customer")
    rm_verdict = _decide(workspace, "bash", {"commands": "echo x > existing.txt && rm other.txt"})
    assert (rm_verdict.behavior, rm_verdict.code, rm_verdict.category) == ("ask", "bash_overwrite", None)
    assert "existing.txt" in rm_verdict.reason and "删除不可逆" in rm_verdict.reason
    assert "rm" in (rm_verdict.code_args or {}).get("rules", [])

    net_verdict = _decide(workspace, "bash", {"commands": "echo x > existing.txt && curl https://example.com"})
    assert (net_verdict.behavior, net_verdict.code, net_verdict.category) == ("ask", "bash_overwrite", None)
    assert "existing.txt" in net_verdict.reason and "出网请求" in net_verdict.reason
    assert "network-fetch" in (net_verdict.code_args or {}).get("rules", [])
