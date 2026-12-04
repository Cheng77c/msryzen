from topdown_agent.agent.permissions import decide, PermissionDecision


def _state(mode="interactive", **kw):
    base = {"approval_mode": mode,
            "approved_categories": [], "elevated_paths": []}
    base.update(kw); return base


def test_in_scope_relative_read_allowed_auto(tmp_path):
    ws = str(tmp_path)
    d = decide("read_file", {"file_path": "results/a.txt"}, _state("auto"), workspace_root=ws)
    assert d.behavior == "allow"


def test_in_scope_absolute_read_allowed(tmp_path):
    ws = str(tmp_path)
    d = decide("read_file", {"file_path": f"{ws}/a.txt"}, _state("auto"), workspace_root=ws)
    assert d.behavior == "allow"


def test_out_of_scope_write_asks_even_in_auto(tmp_path):
    ws = str(tmp_path)
    d = decide("write_file", {"file_path": "/etc/passwd", "text": "x"},
               _state("auto"), workspace_root=ws)
    assert d.behavior == "ask"
    assert d.category.startswith("path:")


def test_parent_escape_asks(tmp_path):
    # 2026-10 读写分层：项目外的读默认放行（以前这里断言 ask），但 `..` 穿出去
    # 落到敏感位置照样拒绝——安全断言从「问」收紧成「拒」。
    ws = str(tmp_path / "ws")
    d = decide("read_file", {"file_path": "../../etc/shadow"}, _state("auto"), workspace_root=ws)
    assert d.behavior == "deny"
    d = decide("read_file", {"file_path": "../ref/db.fasta"}, _state("auto"), workspace_root=ws)
    assert d.behavior == "allow"
    # 写穿出去仍然要申请
    d = decide("write_file", {"file_path": "../ref/x.txt", "text": "x"}, _state("auto"),
               workspace_root=ws)
    assert d.behavior == "ask" and d.code == "outside_workspace"


def test_copy_with_out_of_scope_dest_asks(tmp_path):
    ws = str(tmp_path)
    d = decide("copy_file", {"source_path": "a.txt", "destination_path": "/tmp/evil"},
               _state("auto"), workspace_root=ws)
    assert d.behavior == "ask"


def test_elevated_path_allows_out_of_scope(tmp_path):
    ws = str(tmp_path)
    d = decide("write_file", {"file_path": "/data/out.txt", "text": "x"},
               _state("auto", approved_categories=["fs_elevation:/data/out.txt"]),
               workspace_root=ws)
    assert d.behavior == "allow"


def test_destructive_remove_step_asks_in_auto(tmp_path):
    """Removing a step is medium risk: allowed in auto mode and still gated in interactive mode."""
    d_auto = decide("edit_workflow", {"ops": [{"op": "remove_step", "step_id": "s1"}]},
                    _state("auto"), workspace_root=str(tmp_path))
    assert d_auto.behavior == "allow"
    d_inter = decide("edit_workflow", {"ops": [{"op": "remove_step", "step_id": "s1"}]},
                     _state("interactive"), workspace_root=str(tmp_path))
    assert d_inter.behavior == "ask"
    assert d_inter.category == "op:edit_workflow.remove_step"


def test_unregistered_tool_asks(tmp_path):
    """未登记策略的工具默认询问（M8 §2.1）。

    以前默认放行：一个没人给它定过级别的工具——新加的、名字拼错的、将来从工具包
    动态装进来的——在任何人看见它之前就已经能跑了。
    """
    d = decide("submit_msfragger", {"input_paths": ["x"]},
               _state("auto"), workspace_root=str(tmp_path))
    assert d.behavior == "ask"
    assert d.category == "tool:submit_msfragger"
    # interactive 也一样，这不是 mode × risk 的一档
    assert decide("submit_msfragger", {}, _state("interactive"),
                  workspace_root=str(tmp_path)).behavior == "ask"


def test_unregistered_tool_allowed_once_approved(tmp_path):
    d = decide("submit_msfragger", {"input_paths": ["x"]},
               _state("auto", approved_categories=["tool:submit_msfragger"]),
               workspace_root=str(tmp_path))
    assert d.behavior == "allow"


def test_approved_category_remembered(tmp_path):
    """旧线程里写的是 risk:<key>，读到仍按旧语义认（只读兼容，不回写）。"""
    d = decide("submit_msfragger", {"input_paths": ["x"]},
               _state("interactive", approved_categories=["risk:submit_msfragger"]),
               workspace_root=str(tmp_path))
    assert d.behavior == "allow"


def test_low_risk_allowed_in_interactive(tmp_path):
    d = decide("load_skill", {"query": "x"},
               _state("interactive"), workspace_root=str(tmp_path))
    assert d.behavior == "allow"


def test_no_workspace_root_skips_boundary(tmp_path):
    # workspace_root=None 时 boundary 检查跳过（不崩）
    d = decide("read_file", {"file_path": "/etc/passwd"}, _state("auto"), workspace_root=None)
    assert d.behavior == "allow"


# ── Workspace file destinations ─────────────────────────────────────────────

def _ws_with_data(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "analysis").mkdir()
    return str(tmp_path)


def test_creating_a_file_in_data_is_allowed(tmp_path):
    ws = _ws_with_data(tmp_path)
    d = decide("write_file", {"file_path": "data/msgfplus_tmt6_mods.txt", "text": "x"},
               _state("auto"), workspace_root=ws)
    assert d.behavior == "allow"


def test_writing_anywhere_else_in_the_workspace_does_not_interrupt(tmp_path):
    """生成物的正当落点——分析目录、工具包草稿、工作区根上的报告——一次都不打断。"""
    ws = _ws_with_data(tmp_path)
    for path in ("analysis/notes.md", "toolpacks/msgf/manifest.yaml",
                 "analysis_report.html", "database/decoy.fasta"):
        d = decide("write_file", {"file_path": path, "text": "x"},
                   _state("auto"), workspace_root=ws)
        assert d.behavior == "allow", path


def test_overwriting_a_destination_requires_approval(tmp_path):
    ws = _ws_with_data(tmp_path)
    (tmp_path / "data/x.txt").write_text("original")
    for tool, args in (
        ("edit_file", {"file_path": "data/x.txt", "old_string": "a", "new_string": "b"}),
        ("copy_file", {"source_path": "analysis/x.txt", "destination_path": "data/x.txt"}),
        ("move_file", {"source_path": "analysis/x.txt", "destination_path": "data/x.txt"}),
    ):
        d = decide(tool, args, _state("auto"), workspace_root=ws)
        assert d.behavior == "ask", tool
        assert d.code == "overwrite_file", tool


def test_copying_out_of_the_data_directory_is_not_gated(tmp_path):
    """判的是目的地。把客户数据读出来加工是这个产品要做的事。"""
    ws = _ws_with_data(tmp_path)
    d = decide("copy_file", {"source_path": "data/a.mzML",
                             "destination_path": "analysis/a.mzML"},
               _state("auto"), workspace_root=ws)
    assert d.behavior == "allow"


def test_reading_the_data_directory_is_never_gated(tmp_path):
    """门是给写开的：读客户的数据正是它被放进来的目的。"""
    ws = _ws_with_data(tmp_path)
    for tool, args in (("read_file", {"file_path": "data/a.mzML"}),
                       ("list_directory", {"dir_path": "data"}),
                       ("file_search", {"dir_path": "data", "pattern": "*.mzML"})):
        assert decide(tool, args, _state("auto"),
                      workspace_root=ws).behavior == "allow", tool


def test_remembered_overwrite_covers_the_same_destination(tmp_path):
    ws = _ws_with_data(tmp_path)
    (tmp_path / "data/another.txt").write_text("original")
    granted = _state("auto", approved_categories=["overwrite:data/another.txt"])
    d = decide("write_file", {"file_path": "data/another.txt", "text": "x"},
               granted, workspace_root=ws)
    assert d.behavior == "allow"


def test_a_similarly_named_path_is_not_the_data_directory(tmp_path):
    """前缀撞名不算：按路径段比，不按字符串前缀。"""
    ws = _ws_with_data(tmp_path)
    for path in ("database/decoy.fasta", "metadata.json", "data_summary.tsv"):
        assert decide("write_file", {"file_path": path, "text": "x"},
                      _state("auto"), workspace_root=ws).behavior == "allow", path
