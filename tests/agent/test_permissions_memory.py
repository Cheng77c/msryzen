import pytest
from topdown_agent.agent.permissions import decide


def _args(p): return {"file_path": p}


def test_memory_write_denied_for_file_tools(tmp_path, monkeypatch):
    monkeypatch.setenv("STUDIO_MEMORY_DIR", str(tmp_path / "m"))
    (tmp_path / "m").mkdir()
    d = decide("edit_file", _args(str(tmp_path / "m" / "pref.md")),
               {}, workspace_root=str(tmp_path / "ws"))
    assert d.behavior == "deny" and "USE_MEMORY_TOOL" in d.reason


def test_memory_delete_denied_for_file_delete_and_asks_for_memory_tool(tmp_path, monkeypatch):
    monkeypatch.setenv("STUDIO_MEMORY_DIR", str(tmp_path / "m"))
    (tmp_path / "m").mkdir()
    d = decide("file_delete", _args(str(tmp_path / "m" / "old.md")),
               {}, workspace_root=str(tmp_path / "ws"))
    assert d.behavior == "deny" and "USE_MEMORY_TOOL" in d.reason
    md = decide("memory", {"op": "delete", "scope": "user", "name": "old.md"},
                _st(), workspace_root=str(tmp_path / "ws"))
    assert md.behavior == "ask"


# ── 批准记忆的形状（M8 §4）────────────────────────────────────────────────

from topdown_agent.agent import bash_rules as _bash_rules

_needs_parser = pytest.mark.skipif(
    not _bash_rules._parser_available(),
    reason="需要 tree_sitter + tree_sitter_bash（requirements.txt 已声明）")


def _st(**kw):
    base = {"approval_mode": "auto",
            "approved_categories": [], "elevated_paths": []}
    base.update(kw)
    return base


def test_the_category_says_what_granularity_was_approved():
    """形状换成 tool: / op:（§4.1）；粒度没变，批准 op 不等于批准整个工具。"""
    d = decide("manage_autosearch", {}, _st(), workspace_root=None)
    assert d.behavior == "ask" and d.category == "tool:manage_autosearch"
    d = decide("control_autosearch", {"run_id": "r", "action": "abort"},
               _st(approval_mode="interactive"), workspace_root=None)
    assert d.behavior == "ask" and d.category == "op:control_autosearch.abort"


def test_old_threads_keep_their_grants():
    """旧线程记的是 risk:<key>；读到旧字符串按旧语义处理，不回写、不迁移。"""
    assert decide("manage_autosearch", {}, _st(approved_categories=["risk:manage_autosearch"]),
                  workspace_root=None).behavior == "allow"
    assert decide("control_autosearch", {"run_id": "r", "action": "abort"},
                  _st(approval_mode="interactive",
                      approved_categories=["risk:control_autosearch.abort"]),
                  workspace_root=None).behavior == "allow"
    # 旧的工具级授权仍然不覆盖它的高危 op
    assert decide("control_autosearch", {"run_id": "r", "action": "abort"},
                  _st(approval_mode="interactive",
                      approved_categories=["risk:control_autosearch"]),
                  workspace_root=None).behavior == "ask"


def test_a_path_grant_covers_the_subtree(tmp_path):
    ws = str(tmp_path / "ws")
    outside = tmp_path / "data"
    d = decide("write_file", {"file_path": str(outside / "a.txt"), "text": "x"},
               _st(), workspace_root=ws)
    # 写授权按目录记（2026-10）：批准写 data/a.txt 记住的是 data/
    assert d.behavior == "ask" and d.category == f"path:{outside}"
    # 批准一个目录后，它底下的文件不再逐个问
    granted = _st(approved_categories=[f"path:{outside}"])
    assert decide("write_file", {"file_path": str(outside / "b" / "c.txt"), "text": "x"},
                  granted, workspace_root=ws).behavior == "allow"
    # 旧形状同样认
    legacy = _st(approved_categories=[f"fs_elevation:{outside}"])
    assert decide("write_file", {"file_path": str(outside / "b" / "c.txt"), "text": "x"},
                  legacy, workspace_root=ws).behavior == "allow"


@_needs_parser
def test_prefix_grant_does_not_cover_a_second_command(tmp_path):
    """路线图判据「按前缀 / 文件记忆」：批准 `git status` 之后，
    `git status && rm -rf build` 里的 rm 仍然要问。"""
    ws = str(tmp_path)
    granted = _st(approved_categories=["bash:git-read:git status"])
    d = decide("bash", {"commands": "git status && rm -rf build"}, granted, workspace_root=ws)
    assert d.behavior == "ask"
    assert d.category == "bash:rm:rm"


@_needs_parser
def test_every_command_covered_means_no_question(tmp_path):
    ws = str(tmp_path)
    granted = _st(approved_categories=["bash:rm:rm", "bash:package-install:pip"])
    import topdown_agent.agent.bash_rules as br
    # pip 需要出网；本测试只关心覆盖判定，把出网档固定成已配置
    orig = br.network_profile
    br.network_profile = lambda: "proxied"
    try:
        d = decide("bash", {"commands": "rm -rf build && pip install requests"},
                   granted, workspace_root=ws)
        assert d.behavior == "allow"
        # 少一个前缀就仍然要问
        partial = _st(approved_categories=["bash:rm:rm"])
        assert decide("bash", {"commands": "rm -rf build && pip install requests"},
                      partial, workspace_root=ws).behavior == "ask"
    finally:
        br.network_profile = orig


@_needs_parser
def test_a_prefix_grant_does_not_stretch_to_another_subcommand(tmp_path):
    ws = str(tmp_path)
    granted = _st(approved_categories=["bash:git-read:git status"])
    assert decide("bash", {"commands": "git status --short"}, granted,
                  workspace_root=ws).behavior == "allow"
    # git log 是同一条规则的另一个前缀，没被批准过
    d = decide("bash", {"commands": "git log"}, granted, workspace_root=ws)
    assert d.behavior == "allow"    # git-read 本来就自动放行，不靠授权
    # Destructive git still asks in auto; ordinary git-write asks in interactive.
    d_dest = decide("bash", {"commands": "git reset --hard"}, granted, workspace_root=ws)
    assert d_dest.behavior == "ask" and d_dest.category == "bash:git-destructive:git"
    d_inter = decide(
        "bash", {"commands": "git commit -m x"},
        _st(approval_mode="interactive", approved_categories=["bash:git-read:git status"]),
        workspace_root=ws,
    )
    assert d_inter.behavior == "ask" and d_inter.category == "bash:git-write:git"


def test_preset_dual_root_mutations_are_denied_with_use_preset_workflow(tmp_path, monkeypatch):
    """X16: workspace and global preset roots reject direct file tool writes and deletes."""
    ws = tmp_path / "ws"
    ws.mkdir()
    global_root = tmp_path / "state-presets"
    global_root.mkdir()
    monkeypatch.setenv("STUDIO_PRESETS_DIR", str(global_root))

    ws_dec = decide("write_file", {"file_path": ".msryzen/presets/p.yaml", "text": "x"},
                    _st(), workspace_root=str(ws))
    assert ws_dec.behavior == "deny" and "USE_PRESET_WORKFLOW" in ws_dec.reason

    gl_dec = decide("file_delete", {"file_path": str(global_root / "p.yaml")},
                    _st(), workspace_root=None)
    assert gl_dec.behavior == "deny" and "USE_PRESET_WORKFLOW" in gl_dec.reason


def test_save_template_never_remembers_session_approval_in_single_or_mixed_batch():
    """X14 and X19: every save_template call asks with category=None regardless of prior grants."""
    first = decide("edit_workflow", {"ops": [{"op": "save_template", "template_id": "p1"}]},
                   _st(), workspace_root=None)
    assert first.behavior == "ask" and first.category is None and first.code == "every_call"

    mixed = decide(
        "edit_workflow",
        {"ops": [{"op": "remove_step", "step_id": "s1"}, {"op": "save_template", "template_id": "p2"}]},
        _st(approved_categories=["op:edit_workflow.remove_step", "op:edit_workflow.save_template"]),
        workspace_root=None,
    )
    assert mixed.behavior == "ask" and mixed.category is None and mixed.code == "every_call"
