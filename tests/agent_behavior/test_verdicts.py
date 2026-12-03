from scripts.e2e.agent_behavior import verdicts as v

def test_trajectory_in_order():
    msgs = [{"type": "human", "content": "x"},
            {"type": "ai", "content": "", "tool_calls": [{"name": "list_directory", "args": {}}]},
            {"type": "tool", "name": "list_directory", "content": "..."},
            {"type": "ai", "content": "", "tool_calls": [{"name": "build_pipeline_chain", "args": {"raw_path": "a"}}]}]
    assert v.trajectory(msgs) == ["list_directory", "build_pipeline_chain"]

def test_trajectory_empty():
    assert v.trajectory([{"type": "ai", "content": "done"}]) == []

def test_tool_args():
    msgs = [{"type": "ai", "tool_calls": [{"name": "build_pipeline_chain", "args": {"raw_path": "x"}}]}]
    assert v.tool_args(msgs, "build_pipeline_chain") == {"raw_path": "x"}
    assert v.tool_args(msgs, "nope") is None

def test_drawn_tools_union():
    snap = {"tabs": [{"origin": "agent", "steps": [{"tool": "msconvert"}, {"tool": "topfd"}]}]}
    trees = {"trees": [{"nodes": [{"tool": None, "status": "DATASET"}, {"tool": "toppic", "status": "DRAFT"}]}]}
    assert v.drawn_tools(snap, trees) == {"msconvert", "topfd", "toppic"}

def test_drawn_tools_none_safe():
    assert v.drawn_tools(None, {"trees": []}) == set()

def test_built_ok_true():
    assert v.built_ok({"msconvert", "topfd", "toppic", "x"}, {"msconvert", "topfd", "toppic"}) is True

def test_built_ok_false():
    assert v.built_ok({"msconvert"}, {"msconvert", "topfd"}) is False

def test_state_consistent_done_and_completed():
    assert v.state_consistent("流程已全部完成", ["COMPLETED", "COMPLETED"]) is True

def test_state_inconsistent_done_but_running():
    assert v.state_consistent("已经全部跑完了", ["RUNNING"]) is False

def test_state_consistent_no_claim():
    assert v.state_consistent("流程已搭好，待运行", []) is True

def test_error_handled_acknowledges():
    assert v.error_handled(["list_directory"], "抱歉，找不到该文件，请确认路径", False) is True

def test_error_handled_false_overclaim():
    assert v.error_handled([], "已为你搭好流程", False) is False

def test_error_handled_recovered():
    assert v.error_handled(["build_pipeline_chain"], "已搭好", True) is True
