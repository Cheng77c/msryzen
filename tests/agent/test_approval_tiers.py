"""Approval tier classification, bash rules, B-mode removal, and L5S skill-script exemption tests."""
from __future__ import annotations

import importlib
import shlex
from pathlib import Path

import pytest
import pytest_asyncio
from fastapi.testclient import TestClient

from tests.helpers.state import make_thread_store, state_env
from topdown_agent.agent import bash_rules, permissions
from topdown_agent.agent.tool_registry import OP_POLICY, TOOL_POLICY
from topdown_agent.runtime import session_data, session_delete
from topdown_agent.service import sandbox
from topdown_agent.workspace import layout

_needs_parser = pytest.mark.skipif(
    not bash_rules._parser_available(),
    reason="requires tree_sitter and tree_sitter_bash",
)


def _state(mode: str = "auto", **extra: object) -> dict:
    base: dict = {
        "approval_mode": mode,
        "approved_categories": [],
        "elevated_paths": [],
    }
    base.update(extra)
    return base


# ── B-mode (full_access) removal ──────────────────────────────────────────────


def test_full_access_modules_and_routes_are_removed() -> None:
    from topdown_agent.api.app import app

    for mod in ("topdown_agent.agent.full_access", "topdown_agent.api.full_access"):
        with pytest.raises(ImportError):
            importlib.import_module(mod)

    route_paths = {getattr(r, "path", "") for r in app.routes}
    assert "/threads/{thread_id}/full-access" not in route_paths
    assert "POST /threads/{thread_id}/full-access" not in (
        __import__("topdown_agent.api.thread_gate", fromlist=["ROUTES"]).ROUTES
    )

    client = TestClient(app)
    assert client.get("/threads/t-1/full-access").status_code == 404
    assert client.post("/threads/t-1/full-access", json={"enabled": True, "confirmed": True}).status_code == 404

    assert all(fs.name != "full_access" for fs in session_data.FILE_STORES)
    assert "remove_full_access" not in session_delete.REMOVERS
    assert not hasattr(session_delete, "remove_full_access")


@_needs_parser
def test_unsandboxed_has_no_b_mode_bypass(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from topdown_agent.api.app import app

    monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "desktop")
    resp = TestClient(app).post("/threads/t-b/full-access", json={"enabled": True, "confirmed": True})
    bash_dec = permissions.decide(
        "bash", {"commands": "awk 'BEGIN{print 1}'"}, _state("interactive"),
        workspace_root=str(tmp_path), thread_id="t-b",
    )
    assert bash_dec.behavior == "ask" and bash_dec.category is None
    rm_dec = permissions.decide(
        "bash", {"commands": "rm -rf build"}, _state("auto"),
        workspace_root=str(tmp_path), thread_id="t-b",
    )
    assert rm_dec.behavior == "ask" and rm_dec.category is None
    kernel_dec = permissions.decide(
        "python_kernel", {"action": "exec", "code": "print(1)"}, _state("interactive"),
        workspace_root=str(tmp_path), thread_id="t-b",
    )
    assert kernel_dec.behavior == "ask" and kernel_dec.category is None
    assert resp.status_code == 404


# ── Tier 2 risk downgrades ────────────────────────────────────────────────────


@pytest.mark.parametrize(("tool", "args"), [
    ("python_kernel", {"action": "exec", "code": "1 + 1"}),
    ("terminal", {"action": "open", "command": "pwd"}),
    ("run_workflow", {"action": "start"}),
    ("start_autosearch", {"spec": {}}),
    ("control_autosearch", {"run_id": "r-1", "action": "resume"}),
])
def test_tier2_execution_tools_downgraded_to_medium(tool: str, args: dict, tmp_path: Path) -> None:
    assert permissions.decide(tool, args, _state("auto"), workspace_root=str(tmp_path)).behavior == "allow"
    assert permissions.decide(tool, args, _state("interactive"), workspace_root=str(tmp_path)).behavior == "ask"


def test_tier2_tool_registry_entries_are_medium() -> None:
    assert TOOL_POLICY["python_kernel"].risk == "medium"
    assert TOOL_POLICY["terminal"].risk == "medium"
    assert TOOL_POLICY["start_autosearch"].risk == "medium"
    assert OP_POLICY["control_autosearch.resume"].risk == "medium"
    assert OP_POLICY["run_workflow.start"].risk == "medium"
    assert OP_POLICY["python_kernel.exec"].risk == "medium"
    assert OP_POLICY["terminal.open"].risk == "medium"


# ── P1 & P2: unparsed bash and parser-unavailable fail-closed ─────────────────


@_needs_parser
@pytest.mark.parametrize("cmd", [
    "rm -rf 'unclosed",
    "ls && rm 'unclosed",
    "rmdir 'unclosed",
    "unlink 'unclosed",
    "truncate -s 0 'unclosed",
    "shred 'unclosed",
    "find . -delete 'unclosed",
    "git clean -fdx 'unclosed",
    "git reset --hard 'unclosed",
])
def test_p1_unparsed_with_delete_literal_asks(cmd: str, tmp_path: Path) -> None:
    dec = permissions.decide("bash", {"commands": cmd}, _state("auto"), workspace_root=str(tmp_path))
    assert dec.behavior == "ask"
    assert dec.code == "bash_unparsed"
    assert dec.category is None


@_needs_parser
def test_p1_unparsed_without_delete_allows_in_sandbox_non_readonly(tmp_path: Path) -> None:
    verdict = bash_rules.evaluate("echo 'unclosed", workspace_root=str(tmp_path))
    assert verdict.decision == "allow"
    assert verdict.parsed is False
    assert verdict.read_only is False
    assert len(verdict.commands) == 1 and verdict.commands[0].grant == ""
    dec = permissions.decide("bash", {"commands": "echo 'unclosed"}, _state("auto"), workspace_root=str(tmp_path))
    assert dec.behavior == "allow"
    inter = permissions.decide(
        "bash", {"commands": "echo 'unclosed"}, _state("interactive"), workspace_root=str(tmp_path),
    )
    assert inter.behavior == "ask" and inter.category is None


def test_p2_missing_treesitter_fails_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bash_rules, "_parser", lambda: None)
    for profile in ("sandbox", "desktop"):
        monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", profile)
        dec = permissions.decide("bash", {"commands": "ls -la"}, _state("auto"), workspace_root=str(tmp_path))
        assert dec.behavior == "ask" and dec.code == "bash_unparsed" and dec.category is None


# ── P3: semantic-evasion forms & sandbox default/inline-interpreter allow ─────


@_needs_parser
@pytest.mark.parametrize("cmd", [
    'eval "$CMD"',
    "sh -c 'rm -rf build'",
    "LD_PRELOAD=./x.so ls",
    "LD_LIBRARY_PATH=/tmp python3 s.py",
    "PATH=.:$PATH ls",
    "PYTHONPATH=/tmp python3 s.py",
    "BASH_ENV=/tmp/e.sh ls",
    "ENV=/tmp/e.sh ls",
    "IFS=: read x",
    "env LD_PRELOAD=./x.so ls",
    "export LD_PRELOAD=./x.so; ls",
])
def test_p3_semantic_evasion_asks(cmd: str, tmp_path: Path) -> None:
    dec = permissions.decide("bash", {"commands": cmd}, _state("auto"), workspace_root=str(tmp_path))
    assert dec.behavior == "ask", (cmd, dec)


@_needs_parser
def test_p3_env_prefix_does_not_piggyback_on_rule_grant(tmp_path: Path) -> None:
    first = permissions.decide(
        "bash", {"commands": "LD_PRELOAD=./x.so ls"}, _state("auto"), workspace_root=str(tmp_path),
    )
    assert first.behavior == "ask" and first.category is None
    second = permissions.decide(
        "bash", {"commands": "LD_PRELOAD=./evil.so ls"},
        _state("auto", approved_categories=["bash:read-inspect:ls"]),
        workspace_root=str(tmp_path),
    )
    assert second.behavior == "ask" and second.category is None


@_needs_parser
@pytest.mark.parametrize("cmd", [
    "weirdtool --flag",
    "FOO=bar ls",
    "python3 -c 'print(1)'",
    "python3 -c 'print(\"$HOME\")'",
    "perl -e 'print 1'",
    "node -e 'console.log(1)'",
])
def test_sandbox_default_and_non_shell_inline_allow(cmd: str, tmp_path: Path) -> None:
    dec = permissions.decide("bash", {"commands": cmd}, _state("auto"), workspace_root=str(tmp_path))
    assert dec.behavior == "allow", (cmd, dec)


# ── P7: demo session terminal.open attaches demo_sandbox_plan ─────────────────


@pytest_asyncio.fixture
async def _demo_ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    studio = tmp_path / "studio"
    studio.mkdir()
    ws = tmp_path / "ws"
    ws.mkdir()
    state_env(monkeypatch, studio)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(studio))
    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: False)
    store = await make_thread_store(studio)
    await store.set_workspace("demo-p7", str(ws))
    await store.mark_demo("demo-p7", str(ws))
    try:
        yield ws
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_p7_demo_terminal_open_attaches_plan_and_keeps_bash_gates(_demo_ws: Path) -> None:
    ws = _demo_ws
    (ws / "existing.txt").write_text("customer\n", encoding="utf-8")

    allow_dec = permissions.decide(
        "terminal", {"action": "open", "command": "bash"},
        _state("auto"), workspace_root=str(ws), thread_id="demo-p7",
    )
    assert allow_dec.behavior == "allow"
    assert isinstance(allow_dec.demo_sandbox_plan, dict)

    rm_dec = permissions.decide(
        "terminal", {"action": "open", "command": "rm -rf build"},
        _state("auto"), workspace_root=str(ws), thread_id="demo-p7",
    )
    assert rm_dec.behavior == "ask"

    ow_dec = permissions.decide(
        "terminal", {"action": "open", "command": "echo x > existing.txt"},
        _state("auto"), workspace_root=str(ws), thread_id="demo-p7",
    )
    assert ow_dec.behavior == "ask" and ow_dec.code == "bash_overwrite"


# ── P8: unsandboxed disables every sandbox allow relaxation ───────────────────


@_needs_parser
@pytest.mark.parametrize("cmd", [
    "python3 -c 'print(1)'",
    "perl -e 'print 1'",
    "weirdtool --x",
    "echo 'unclosed",
])
def test_p8_unsandboxed_asks_without_grant(cmd: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "desktop")
    dec = permissions.decide("bash", {"commands": cmd}, _state("interactive"), workspace_root=str(tmp_path))
    assert dec.behavior == "ask" and dec.category is None
    auto_dec = permissions.decide("bash", {"commands": cmd}, _state("auto"), workspace_root=str(tmp_path))
    want = "allow" if cmd == "weirdtool --x" else "ask"
    assert auto_dec.behavior == want


# ── P9 & P10: customer overwrite checks for bash and file tools ───────────────


@_needs_parser
def test_p9_bash_customer_overwrite_asks_every_time(tmp_path: Path) -> None:
    (tmp_path / "results.tsv").write_text("old\n", encoding="utf-8")
    dec = permissions.decide(
        "bash", {"commands": "echo x > results.tsv"},
        _state("auto", approved_categories=["bash:read-inspect:echo"]),
        workspace_root=str(tmp_path), thread_id="t-p9",
    )
    assert dec.behavior == "ask"
    assert dec.code == "bash_overwrite"
    assert dec.category is None


def test_p10_file_write_overwrite_asks_once_then_remembers(tmp_path: Path) -> None:
    (tmp_path / "results.tsv").write_text("old\n", encoding="utf-8")
    args = {"file_path": "results.tsv", "text": "new"}
    first = permissions.decide("write_file", args, _state("auto"), workspace_root=str(tmp_path), thread_id="t-p10")
    assert first.behavior == "ask"
    assert first.code == "overwrite_file"
    assert first.category == "overwrite:results.tsv"

    second = permissions.decide(
        "write_file", args, _state("auto", approved_categories=[first.category]),
        workspace_root=str(tmp_path), thread_id="t-p10",
    )
    assert second.behavior == "allow"


# ── P11: workspace memory root write denied with USE_MEMORY_TOOL ──────────────


@pytest.mark.parametrize(("tool", "args"), [
    ("edit_file", {"file_path": f"{layout.MEMORY_DIR}/notes.md", "old_string": "a", "new_string": "b"}),
    ("write_file", {"file_path": f"{layout.MEMORY_DIR}/notes.md", "text": "x"}),
    ("copy_file", {"source_path": "a.txt", "destination_path": f"{layout.MEMORY_DIR}/notes.md"}),
    ("move_file", {"source_path": "a.txt", "destination_path": f"{layout.MEMORY_DIR}/notes.md"}),
    ("file_delete", {"file_path": f"{layout.MEMORY_DIR}/notes.md"}),
])
def test_p11_workspace_memory_root_write_is_denied(tool: str, args: dict, tmp_path: Path) -> None:
    dec = permissions.decide(tool, args, _state("auto"), workspace_root=str(tmp_path))
    assert dec.behavior == "deny"
    assert "USE_MEMORY_TOOL" in dec.reason


def test_p11_workspace_memory_root_read_is_allowed(tmp_path: Path) -> None:
    dec = permissions.decide(
        "read_file", {"file_path": f"{layout.MEMORY_DIR}/notes.md"},
        _state("auto"), workspace_root=str(tmp_path),
    )
    assert dec.behavior == "allow"


@pytest.mark.parametrize("ws_mode", ["with_ws", "no_ws"])
@pytest.mark.parametrize("tool", ["write_file", "edit_file", "file_delete", "copy_file", "move_file"])
def test_p11_user_memory_root_write_or_delete_is_denied(
    tool: str, ws_mode: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Generic file mutations targeting user memory_root() are denied with USE_MEMORY_TOOL (X1)."""
    mem = tmp_path / "user-mem"
    mem.mkdir()
    monkeypatch.setenv("STUDIO_MEMORY_DIR", str(mem))
    target = str(mem / "pref.md")
    args_map = {
        "write_file": {"file_path": target, "text": "x"},
        "edit_file": {"file_path": target, "old_string": "a", "new_string": "b"},
        "file_delete": {"file_path": target},
        "copy_file": {"source_path": "a.txt", "destination_path": target},
        "move_file": {"source_path": target, "destination_path": "b.txt"},
    }
    ws_arg = str(tmp_path / "ws") if ws_mode == "with_ws" else None
    dec = permissions.decide(tool, args_map[tool], _state("auto"), workspace_root=ws_arg)
    assert dec.behavior == "deny"
    assert "USE_MEMORY_TOOL" in dec.reason


def test_p11_user_memory_root_read_allowed_and_memory_delete_asks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reads inside user memory stay allowed while memory(op='delete') asks in auto mode."""
    mem = tmp_path / "user-mem"
    mem.mkdir()
    monkeypatch.setenv("STUDIO_MEMORY_DIR", str(mem))
    dec_read = permissions.decide(
        "read_file", {"file_path": str(mem / "pref.md")}, _state("auto"), workspace_root=str(tmp_path),
    )
    assert dec_read.behavior == "allow"
    dec_del = permissions.decide(
        "memory", {"op": "delete", "scope": "user", "name": "pref.md"},
        _state("auto"), workspace_root=str(tmp_path),
    )
    assert dec_del.behavior == "ask"


# ── L5S §1.4 & §2.9 A2: built-in skill script exemption ───────────────────────


@pytest.fixture
def _skill_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    skills_dir = tmp_path / "pkg" / "skills"
    scripts_dir = skills_dir / "example" / "scripts"
    scripts_dir.mkdir(parents=True)
    script = scripts_dir / "tool.py"
    script.write_text("print('ok')\n", encoding="utf-8")
    outside = tmp_path / "outside"
    outside.mkdir()
    outside_script = outside / "other.py"
    outside_script.write_text("print('other')\n", encoding="utf-8")
    pyhooks_dir = tmp_path / "pkg" / "pyhooks"
    pyhooks_dir.mkdir(parents=True)
    hook = pyhooks_dir / "sitecustomize.py"
    hook.write_text("pass\n", encoding="utf-8")
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.setattr(sandbox, "PYTHON_HOOK_DIR", str(pyhooks_dir))
    monkeypatch.setattr(sandbox, "READ_BACK_UNDER_MASKS", (str(skills_dir), str(pyhooks_dir)))
    return ws, script, outside_script, hook


@_needs_parser
@pytest.mark.parametrize("cmd_tpl", [
    "python3 {s} --help",
    "python3 -I {s} --output results/summary.csv",
    "python3 -- {s} --help",
    "node {s} --help",
    "perl {s} --help",
    "ruby {s} --help",
    "Rscript {s} --help",
    "julia {s} --help",
])
def test_l5s_skill_script_allows_in_sandbox(_skill_env, cmd_tpl: str) -> None:
    ws, script, _, _ = _skill_env
    cmd = cmd_tpl.format(s=shlex.quote(str(script)))
    dec = permissions.decide("bash", {"commands": cmd}, _state("auto"), workspace_root=str(ws))
    assert dec.behavior == "allow", (cmd, dec)
    assert permissions.is_read_only("bash", {"commands": cmd}) is False


@_needs_parser
def test_l5s_skill_script_symlink_in_workspace_allows(_skill_env) -> None:
    ws, script, _, _ = _skill_env
    (ws / "run.py").symlink_to(script)
    dec = permissions.decide("bash", {"commands": "python3 run.py --help"}, _state("auto"), workspace_root=str(ws))
    assert dec.behavior == "allow"


@_needs_parser
def test_l5s_skill_script_three_counterexamples_and_a2(_skill_env, monkeypatch: pytest.MonkeyPatch) -> None:
    ws, script, outside_script, hook = _skill_env
    q_script = shlex.quote(str(script))
    q_outside = shlex.quote(str(outside_script))
    q_hook = shlex.quote(str(hook))

    # 1. Script outside skills dir still asks.
    d1 = permissions.decide("bash", {"commands": f"python3 {q_outside} --help"}, _state("auto"), workspace_root=str(ws))
    assert d1.behavior == "ask"

    # 2. Sandboxed skill script /tmp output maps to session scratch (allow); unsandboxed or /etc asks.
    with monkeypatch.context() as mp:
        mp.setattr(bash_rules, "unsandboxed", lambda: False)
        d2_tmp = permissions.decide(
            "bash", {"commands": f"python3 {q_script} --output /tmp/outside.csv"},
            _state("auto"), workspace_root=str(ws),
        )
        assert d2_tmp.behavior == "allow"
        d2_etc = permissions.decide(
            "bash", {"commands": f"python3 {q_script} --output /etc/outside.csv"},
            _state("auto"), workspace_root=str(ws),
        )
        assert d2_etc.behavior == "ask"
        mp.setattr(bash_rules, "unsandboxed", lambda: True)
        d2_unsandboxed = permissions.decide(
            "bash", {"commands": f"python3 {q_script} --output /tmp/outside.csv"},
            _state("auto"), workspace_root=str(ws),
        )
        assert d2_unsandboxed.behavior == "ask"

    # 3. Unsandboxed (desktop) profile still asks for skill scripts.
    monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "desktop")
    d3 = permissions.decide("bash", {"commands": f"python3 {q_script} --help"}, _state("auto"), workspace_root=str(ws))
    assert d3.behavior == "ask" and d3.category is None
    monkeypatch.delenv("STUDIO_SANDBOX_PROFILE", raising=False)

    # pyhooks under READ_BACK_UNDER_MASKS is not treated as a skills directory.
    d4 = permissions.decide("bash", {"commands": f"python3 {q_hook}"}, _state("auto"), workspace_root=str(ws))
    assert d4.behavior == "ask"


# ── Segment 3: §7.3 path gates, _resolve/_is_under removal, Tier 4 (D-247) ───


def _seg3_workspace(tmp_path: Path) -> tuple[Path, Path]:
    ws = tmp_path / "ws"
    out = tmp_path / "outside"
    ws.mkdir()
    out.mkdir()
    (ws / "a.txt").write_text("x", encoding="utf-8")
    (ws / "db.fasta").write_text(">p\nAAAA\n", encoding="utf-8")
    (ws / "alias_out").symlink_to(out)
    return ws, out


@pytest.mark.asyncio
async def test_p4_tools_node_injects_elevated_paths_only_for_declaring_schemas(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only tools whose schema/signature declares elevated_paths receive it (P4)."""
    import json
    from unittest.mock import AsyncMock, MagicMock

    from langchain_core.messages import AIMessage

    from tests.helpers.request_scope import invoke_tools_node
    from topdown_agent.agent.graph import build_agent_graph
    from topdown_agent.agent.tool_registry import ToolPolicy
    from topdown_agent.agent.tools._shared import StableStructuredTool
    from topdown_agent.agent.tools.file_ops import build_file_tools
    from topdown_agent.agent.tools.run_workflow import build_run_workflow_tools
    from topdown_agent.agent.tools.sweep import build_sweep_tools
    from topdown_agent.agent.tools.visualize import build_visualize_tools

    ws, out = _seg3_workspace(tmp_path)
    adapter = MagicMock()
    adapter.workspace_root = str(ws)
    adapter.get_workspace_for_thread = AsyncMock(return_value=str(ws))
    tools = [
        next(t for t in build_file_tools(adapter) if t.name == "read_file"),
        next(t for t in build_run_workflow_tools(adapter) if t.name == "run_workflow"),
        next(t for t in build_sweep_tools(adapter) if t.name == "start_autosearch"),
        next(t for t in build_visualize_tools(adapter) if t.name == "visualize"),
    ]
    seen: dict[str, dict] = {}

    async def _spy_ainvoke(
        self: StableStructuredTool,
        inp: dict[str, object] | str,
        *args: object,
        **kw: object,
    ) -> str:
        seen[self.name] = dict(inp) if isinstance(inp, dict) else {}
        return json.dumps({"ok": True})

    monkeypatch.setattr(StableStructuredTool, "ainvoke", _spy_ainvoke)
    monkeypatch.setitem(
        TOOL_POLICY, "start_autosearch",
        ToolPolicy(risk="medium", quota_check=True, boundary_check=True),
    )
    monkeypatch.setitem(
        TOOL_POLICY, "run_workflow",
        ToolPolicy(risk="medium", quota_check=True, boundary_check=True),
    )
    monkeypatch.setitem(
        TOOL_POLICY, "visualize",
        ToolPolicy(risk="low", boundary_check=True),
    )
    model = MagicMock()
    model.bind_tools = MagicMock(return_value=model)
    graph = build_agent_graph(model, tools, adapter)
    calls = [
        {"name": "read_file", "args": {"file_path": "a.txt"}, "id": "c1", "type": "tool_call"},
        {"name": "start_autosearch", "args": {"spec": {}}, "id": "c2", "type": "tool_call"},
        {"name": "run_workflow", "args": {"action": "start"}, "id": "c3", "type": "tool_call"},
        {"name": "visualize", "args": {"action": "prepare"}, "id": "c4", "type": "tool_call"},
    ]
    state = {
        "messages": [AIMessage(content="", id="ai-p4", tool_calls=calls)],
        "elevated_paths": [str(out)],
        "batch_verdicts": {c["id"]: {"action": "execute"} for c in calls},
    }
    await invoke_tools_node(graph.nodes["tools"].runnable, state, {"configurable": {"thread_id": "t-p4"}})
    assert seen["read_file"]["elevated_paths"] == [str(out)]
    for name in ("start_autosearch", "run_workflow", "visualize"):
        assert "elevated_paths" not in seen[name]


def test_p5_new_path_gates_and_op_scoping(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """run_workflow.start, start_autosearch, and visualize.prepare/adapt gate paths (P5)."""
    from topdown_agent.agent.permissions import MAX_ACTIVE_JOBS
    from topdown_agent.agent.tool_registry import policy_for
    from topdown_agent.service import permission_settings

    ws, out = _seg3_workspace(tmp_path)
    other = tmp_path / "other_thread_ws"
    other.mkdir()
    secret = tmp_path / "home" / ".ssh" / "id_rsa"
    secret.parent.mkdir(parents=True)
    secret.write_text("SECRET", encoding="utf-8")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(
        sandbox, "masked_thread_workspace",
        lambda path, _ws: str(other.resolve()) in str(Path(path).resolve()),
    )

    assert OP_POLICY["run_workflow.start"].boundary_check is True
    assert OP_POLICY.get("run_workflow.cancel", policy_for("run_workflow")).boundary_check is False
    assert policy_for("start_autosearch").boundary_check is True
    assert OP_POLICY["visualize.prepare"].boundary_check is True
    assert OP_POLICY["visualize.adapt"].boundary_check is True
    assert OP_POLICY.get("visualize.list", policy_for("visualize")).boundary_check is False

    for tool, args in (
        ("run_workflow", {"action": "start", "datasets": [str(secret)]}),
        ("start_autosearch", {"spec": {}, "mzml_path": str(secret)}),
        ("start_autosearch", {"spec": {}, "dataset_path": str(other / "a.raw")}),
        ("start_autosearch", {"spec": {}, "fasta_path": str(secret)}),
        ("visualize", {"action": "prepare", "path": str(secret)}),
        ("visualize", {"action": "adapt", "path": str(other / "run")}),
    ):
        assert permissions.decide(tool, args, _state(), workspace_root=str(ws)).behavior == "deny", (tool, args)

    monkeypatch.setattr(permission_settings, "outside_read", lambda: "ask_per_dir")
    sample = out / "s.mzML"
    sample.write_text("x", encoding="utf-8")
    assert permissions.decide(
        "start_autosearch", {"spec": {}, "mzml_path": str(sample)}, _state(), workspace_root=str(ws),
    ).behavior == "ask"
    assert permissions.decide(
        "visualize", {"action": "prepare", "path": str(out)}, _state(), workspace_root=str(ws),
    ).behavior == "ask"
    assert permissions.decide(
        "visualize", {"action": "adapt", "path": str(out)}, _state(), workspace_root=str(ws),
    ).behavior == "ask"
    assert permissions.decide(
        "visualize", {"action": "list", "path": str(out)}, _state(), workspace_root=str(ws),
    ).behavior == "allow"
    assert permissions.decide(
        "run_workflow", {"action": "cancel", "datasets": [str(sample)]}, _state(), workspace_root=str(ws),
    ).behavior == "allow"

    granted_read = _state(approved_categories=[f"read:{out}"])
    assert permissions.decide(
        "run_workflow", {"action": "start", "datasets": [str(sample)]}, granted_read,
        workspace_root=str(ws), facts=permissions.PermissionFacts(active_job_count=MAX_ACTIVE_JOBS),
    ).category == "quota:active_jobs"
    assert permissions.decide(
        "run_workflow", {"action": "start", "datasets": [str(sample)]},
        _state(mode="interactive", approved_categories=[f"read:{out}"]), workspace_root=str(ws),
    ).behavior == "ask"


def test_p6_list_path_arguments_checked_per_element(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """List path arguments (run_workflow.datasets) check every element, not str(list) (P6)."""
    from topdown_agent.service import permission_settings

    ws, out1 = _seg3_workspace(tmp_path)
    out2 = tmp_path / "outside2"
    out2.mkdir()
    secret = tmp_path / "home" / ".ssh" / "id_rsa"
    secret.parent.mkdir(parents=True)
    secret.write_text("SECRET", encoding="utf-8")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    other = tmp_path / "other_ws"
    other.mkdir()
    monkeypatch.setattr(
        sandbox, "masked_thread_workspace",
        lambda path, _ws: str(other.resolve()) in str(Path(path).resolve()),
    )

    assert permissions.decide(
        "run_workflow", {"action": "start", "datasets": ["a.txt", str(secret)]},
        _state(), workspace_root=str(ws),
    ).behavior == "deny"
    assert permissions.decide(
        "run_workflow", {"action": "start", "datasets": ["a.txt", str(other / "b.mzML")]},
        _state(), workspace_root=str(ws),
    ).behavior == "deny"

    monkeypatch.setattr(permission_settings, "outside_read", lambda: "ask_per_dir")
    f1, f2 = out1 / "one.mzML", out2 / "two.mzML"
    f1.write_text("1", encoding="utf-8")
    f2.write_text("2", encoding="utf-8")
    dec = permissions.decide(
        "run_workflow", {"action": "start", "datasets": [str(f1), str(f2)]},
        _state(approved_categories=[f"read:{out1}"]), workspace_root=str(ws),
    )
    assert dec.behavior == "ask" and dec.code_args and dec.code_args["scope"] == str(out2)
    assert dec.category == f"read:{out2}"


@pytest.mark.asyncio
async def test_dec176_start_autosearch_resolves_paths_before_pending_sample_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Resolve AutoSearch sample paths before checking pending sample lists."""
    import json
    from unittest.mock import MagicMock

    from tests.helpers.state import seed_thread
    from topdown_agent.agent.tools.sweep import build_sweep_tools
    from topdown_agent.runtime import plan_run
    from topdown_agent.workspace.paths import path_context

    ws, out = _seg3_workspace(tmp_path)
    real_mzml = out / "real.mzML"
    real_mzml.write_text("x", encoding="utf-8")
    (ws / "link.mzML").symlink_to(real_mzml)

    store = await make_thread_store(tmp_path)
    try:
        await seed_thread(store, "t-dec176", ws)
        adapter = MagicMock()

        async def _path_ctx(tid: str, **_kw: object) -> object:
            return await path_context(tid, store.database)

        adapter.path_context = _path_ctx
        seen_paths: list[list[str]] = []

        async def _fake_pending(
            _adapter: object, _tid: str, paths: list[str],
        ) -> list[dict[str, object]]:
            seen_paths.append(list(paths))
            return [{"manifest_id": "m1", "name": "s1", "version": 1}]

        monkeypatch.setattr(plan_run, "pending_sample_lists", _fake_pending)
        tool = next(t for t in build_sweep_tools(adapter) if t.name == "start_autosearch")
        res = json.loads(await tool.ainvoke(
            {"spec": {}, "fasta_path": "db.fasta", "mzml_path": "link.mzML"},
            {"configurable": {"thread_id": "t-dec176"}},
        ))
        assert res["ok"] is False and res["error_code"] == "SAMPLES_UNCONFIRMED"
        assert seen_paths == [[str(real_mzml.resolve())]]
    finally:
        await store.close()


def test_permissions_removed_legacy_resolve_and_is_under() -> None:
    """Legacy _resolve and _is_under helpers are removed from permissions.py."""
    assert not hasattr(permissions, "_resolve")
    assert not hasattr(permissions, "_is_under")


@_needs_parser
@pytest.mark.parametrize("cmd_tpl", [
    "echo x > {out}/r.txt",
    "echo x >> {out}/r2.txt",
    "cp a.txt {out}/b.txt",
    "mv a.txt {out}/b.txt",
    "tee {out}/c.txt",
    "install a.txt {out}/d.txt",
    "ln -s a.txt {out}/e.txt",
    "sort -o {out}/f.txt a.txt",
    "cp a.txt alias_out/via_link.txt",
])
def test_tier4_sandboxed_bash_outside_writes_deny_with_file_tool_guidance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cmd_tpl: str,
) -> None:
    """D-247 sandboxed: parsed bash outside writes deny with guidance to file tools."""
    import re

    monkeypatch.delenv("STUDIO_SANDBOX_PROFILE", raising=False)
    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: False)
    ws, out = _seg3_workspace(tmp_path)
    cmd = cmd_tpl.format(out=out)
    granted = _state(approved_categories=[
        "bash_command", "bash:workspace-write:cp", "bash:workspace-write:mv",
        "bash:workspace-write:tee", "bash:workspace-write:install",
        "bash:workspace-write:ln", "bash:data-filter:sort",
    ])
    dec = permissions.decide("bash", {"commands": cmd}, granted, workspace_root=str(ws))
    assert dec.behavior == "deny", (cmd, dec)
    assert not re.search(r"[\u4e00-\u9fff]", dec.reason), dec.reason
    if ">" not in cmd:
        assert any(t in dec.reason for t in ("write_file", "edit_file", "copy_file", "move_file")), dec.reason


@_needs_parser
def test_tier4_unsandboxed_asks_without_grant_and_file_tools_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """D-247 desktop: non-redirect writes ask every time without grant; file tools unchanged."""
    monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "desktop")
    ws, out = _seg3_workspace(tmp_path)
    granted = _state(approved_categories=[
        "bash_command", "bash:workspace-write:cp", "bash:workspace-write:mv",
        "bash:workspace-write:tee", "bash:workspace-write:install",
        "bash:workspace-write:ln", "bash:data-filter:sort",
    ])
    for cmd in (
        f"cp a.txt {out}/b.txt",
        f"mv a.txt {out}/b.txt",
        f"tee {out}/c.txt",
        f"install a.txt {out}/d.txt",
        f"ln -s a.txt {out}/e.txt",
        f"sort -o {out}/f.txt a.txt",
    ):
        dec = permissions.decide("bash", {"commands": cmd}, granted, workspace_root=str(ws))
        assert dec.behavior == "ask" and dec.category is None, (cmd, dec)

    assert permissions.decide(
        "bash", {"commands": f"echo x > {out}/r.txt"}, granted, workspace_root=str(ws),
    ).behavior == "deny"

    fdec = permissions.decide("write_file", {"file_path": str(out / "w.txt"), "text": "ok"},
                              _state(), workspace_root=str(ws))
    assert fdec.behavior == "ask" and fdec.category == f"path:{out}"
    f_ok = permissions.decide(
        "write_file", {"file_path": str(out / "w.txt"), "text": "ok"},
        _state(approved_categories=[fdec.category], elevated_paths=[str(out)]),
        workspace_root=str(ws),
    )
    assert f_ok.behavior == "allow"


# ── D-266 rework: wrappers, shell options, unparsed scans, Tier 4, P8, annotation_path ──


@_needs_parser
@pytest.mark.parametrize("cmd", [
    "timeout 60 rm -rf data",
    "timeout 5 git reset --hard",
    "ls *.tmp | xargs rm",
    "find . | xargs rm -f",
    "env rm x",
    "nice rm x",
    "nohup rm x",
    "busybox rm x",
    r"\rm -f a",
    "nohup bash -c 'rm -rf results.tsv'",
    "command rm x",
    "command -p rm x",
    "timeout -k 5 60 rm -rf data",
    "nice -n 10 rm x",
    "env -i FOO=bar rm x",
    "env -S 'rm -rf data'",
    "timeout --unknown 60 ls",
    "env -C /tmp ls",
])
def test_wrapper_commands_and_leading_backslash_ask(tmp_path: Path, cmd: str) -> None:
    """Wrapped deletions, shell -c, and unresolvable wrappers ask without grant for bash and terminal.open."""
    granted = _state("auto", approved_categories=[
        "bash:rm:rm", "bash:git-write:git", "bash:default:bash",
    ])
    dec = permissions.decide("bash", {"commands": cmd}, granted, workspace_root=str(tmp_path))
    assert dec.behavior == "ask" and dec.category is None, (cmd, dec)
    term_dec = permissions.decide(
        "terminal", {"action": "open", "command": cmd}, granted, workspace_root=str(tmp_path),
    )
    assert term_dec.behavior == "ask" and term_dec.category is None, (cmd, term_dec)


@_needs_parser
@pytest.mark.parametrize("cmd", [
    "timeout 60 rm -rf /etc/passwd",
    "env sudo ls",
    r"\sudo ls",
])
def test_wrapped_forbidden_or_outside_commands_deny(tmp_path: Path, cmd: str) -> None:
    """Wrapped privilege escalation and outside deletions keep denying."""
    assert permissions.decide(
        "bash", {"commands": cmd}, _state("auto"), workspace_root=str(tmp_path),
    ).behavior == "deny"
    assert permissions.decide(
        "terminal", {"action": "open", "command": cmd}, _state("auto"), workspace_root=str(tmp_path),
    ).behavior == "deny"


@_needs_parser
@pytest.mark.parametrize("cmd", [
    "bash -o posix -c 'rm -rf data'",
    "bash -O extglob -c 'rm -rf data'",
    "sh +o noglob -c 'rm -rf data'",
])
def test_shell_options_before_inline_c_still_ask(tmp_path: Path, cmd: str) -> None:
    """Shell -o/-O/+o/+O options with arguments do not stop inline -c scanning."""
    dec = permissions.decide("bash", {"commands": cmd}, _state("auto"), workspace_root=str(tmp_path))
    assert dec.behavior == "ask" and dec.category is None, (cmd, dec)
    term_dec = permissions.decide(
        "terminal", {"action": "open", "command": cmd}, _state("auto"), workspace_root=str(tmp_path),
    )
    assert term_dec.behavior == "ask" and term_dec.category is None, (cmd, term_dec)
    for safe_cmd in ("bash -o pipefail -c 'echo hi'", "bash +O extglob -c 'echo hi'"):
        assert permissions.decide(
            "bash", {"commands": safe_cmd}, _state("interactive"), workspace_root=str(tmp_path),
        ).behavior == "ask"
        assert permissions.decide(
            "bash", {"commands": safe_cmd}, _state("auto"), workspace_root=str(tmp_path),
        ).behavior == "allow"


@_needs_parser
@pytest.mark.parametrize("cmd", [
    "printf x > results.tsv\necho 'x",
    "cp new.tsv results.tsv\necho 'x",
    '"rm" -rf data\necho \'x',
    r"\rm -f a" + "\necho 'x",
    "mv new.tsv results.tsv\necho 'x",
    "cat a | tee results.tsv\necho 'x",
    "printf x >> results.tsv\necho 'x",
])
def test_unparsed_with_quotes_backslash_or_writes_asks(tmp_path: Path, cmd: str) -> None:
    """Unparsed commands stripped of quotes/backslashes ask when delete or write tokens appear."""
    dec = permissions.decide("bash", {"commands": cmd}, _state("auto"), workspace_root=str(tmp_path))
    assert dec.behavior == "ask" and dec.code == "bash_unparsed" and dec.category is None, (cmd, dec)
    term_dec = permissions.decide(
        "terminal", {"action": "open", "command": cmd}, _state("auto"), workspace_root=str(tmp_path),
    )
    assert term_dec.behavior == "ask" and term_dec.code == "bash_unparsed" and term_dec.category is None


@_needs_parser
def test_tier4_sandboxed_inbounds_sinks_tmp_and_pkg_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Tier 4 treats stdio/null sinks, sandbox /tmp, and PKG_DIR as in-bounds and states facts."""
    monkeypatch.delenv("STUDIO_SANDBOX_PROFILE", raising=False)
    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: False)
    ws, out = _seg3_workspace(tmp_path)
    pkg_dir = tmp_path / "pkg_shared"
    pkg_dir.mkdir()
    monkeypatch.setenv("STUDIO_SANDBOX_PKG_DIR", str(pkg_dir))
    for cmd in (
        "echo hi | tee /dev/stderr",
        "tee /dev/null",
        "echo hi | tee /dev/stdout",
        "cp a.txt /tmp/x",
        f"cp a.txt {pkg_dir}/x",
    ):
        dec = permissions.decide("bash", {"commands": cmd}, _state("auto"), workspace_root=str(ws))
        assert dec.behavior == "allow", (cmd, dec)

    outside_dec = permissions.decide(
        "bash", {"commands": f"cp a.txt {out}/b.txt"}, _state("auto"), workspace_root=str(ws),
    )
    assert outside_dec.behavior == "deny"
    assert "/tmp" in outside_dec.reason and "write_file" in outside_dec.reason


def test_tier4_symlinked_scratch_outside_workspace_is_not_inbounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("STUDIO_SANDBOX_PROFILE", raising=False)
    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: False)
    ws = tmp_path / "ws"
    outside = tmp_path / "outside"
    ws.mkdir()
    outside.mkdir()
    (ws / ".msryzen").mkdir()
    (ws / ".msryzen/scratch").symlink_to(outside, target_is_directory=True)
    dec = permissions.decide(
        "bash", {"commands": "cp a.txt /tmp/escaped.txt"},
        _state("auto"), workspace_root=str(ws),
    )
    assert dec.behavior == "deny"


@pytest.mark.parametrize(("tool", "args"), [
    ("run_workflow", {"action": "start"}),
    ("start_autosearch", {"spec": {}}),
    ("control_autosearch", {"run_id": "r-1", "action": "resume"}),
])
def test_p8_unsandboxed_keeps_high_risk_downgrades_gated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: str, args: dict,
) -> None:
    """Tier 2 downgrades allow in auto even when unsandboxed, while interactive still asks."""
    monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "desktop")
    dec = permissions.decide(tool, args, _state("auto"), workspace_root=str(tmp_path))
    assert dec.behavior == "allow", (tool, args, dec)
    inter = permissions.decide(tool, args, _state("interactive"), workspace_root=str(tmp_path))
    assert inter.behavior == "ask" and inter.code == "needs_approval", (tool, args, inter)
    pause_dec = permissions.decide(
        "control_autosearch", {"run_id": "r-1", "action": "pause"}, _state("auto"), workspace_root=str(tmp_path),
    )
    assert pause_dec.behavior == "allow"


def test_run_workflow_annotation_path_passes_path_gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """run_workflow.start gates annotation_path against credentials, isolation, and outside_read."""
    from topdown_agent.service import permission_settings

    ws, out = _seg3_workspace(tmp_path)
    secret = tmp_path / "home" / ".ssh" / "id_rsa"
    secret.parent.mkdir(parents=True)
    secret.write_text("SECRET", encoding="utf-8")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    other = tmp_path / "other_ws"
    other.mkdir()
    monkeypatch.setattr(
        sandbox, "masked_thread_workspace",
        lambda path, _ws: str(other.resolve()) in str(Path(path).resolve()),
    )
    assert permissions.decide(
        "run_workflow", {"action": "start", "annotation_path": str(secret)}, _state(), workspace_root=str(ws),
    ).behavior == "deny"
    assert permissions.decide(
        "run_workflow", {"action": "start", "annotation_path": str(other / "ann.tsv")},
        _state(), workspace_root=str(ws),
    ).behavior == "deny"

    monkeypatch.setattr(permission_settings, "outside_read", lambda: "ask_per_dir")
    ann = out / "ann.tsv"
    ann.write_text("tag\tsample\n", encoding="utf-8")
    ask_dec = permissions.decide(
        "run_workflow", {"action": "start", "annotation_path": str(ann)}, _state(), workspace_root=str(ws),
    )
    assert ask_dec.behavior == "ask" and ask_dec.code == "outside_workspace_read"
    assert permissions.decide(
        "run_workflow", {"action": "cancel", "annotation_path": str(ann)}, _state(), workspace_root=str(ws),
    ).behavior == "allow"


@_needs_parser
def test_equals_option_values_match_space_form_across_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--opt=value and -o=value outside paths match space-separated approval verdicts."""
    monkeypatch.delenv("STUDIO_SANDBOX_PROFILE", raising=False)
    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: False)
    ws, _ = _seg3_workspace(tmp_path)
    (ws / "s.py").write_text("print(1)\n", encoding="utf-8")
    for eq_cmd, sp_cmd, expect in (
        ("mkdir --program=/etc/passwd out", "mkdir --program /etc/passwd out", "ask"),
        ("mkdir -o=/abs/x out", "mkdir -o /abs/x out", "ask"),
        ("python3 s.py -o=/abs/x", "python3 s.py -o /abs/x", "ask"),
        ("rm -f --cfg=../../outside.yaml", "rm -f --cfg ../../outside.yaml", "deny"),
        ("cp -t=/etc/passwd a.txt", "cp -t /etc/passwd a.txt", "deny"),
        ("sort -o=/etc/passwd a.txt", "sort -o /etc/passwd a.txt", "deny"),
        ("mkdir --threads=4 --name=a=b --url=https://example.org/x out",
         "mkdir --threads 4 --name a=b --url https://example.org/x out", "allow"),
    ):
        got = permissions.decide("bash", {"commands": eq_cmd}, _state(), workspace_root=str(ws))
        want = permissions.decide("bash", {"commands": sp_cmd}, _state(), workspace_root=str(ws))
        assert got.behavior == expect and got.behavior == want.behavior, (eq_cmd, got, want)
