"""HTTP and tool path entry points share the workspace resolver."""

import ast
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[2] / "topdown_agent"
OLD_CALLS = {"resolve", "resolve_display_path", "contains_resolved", "is_within", "str_within"}


@pytest.mark.parametrize(("module", "function", "entry", "allowed"), [
    ("artifacts", "get_artifact", "classify_registered_read", set()),
    ("artifacts", "thread_outputs", "classify_registered_read", {"str_within"}),
    ("browse", "_list_dir_sync", "resolve_host", set()),
    ("logs", "_log_directory", "classify_registered_read", set()),
    ("logs", "_read_log_sync", "resolve_host", {"str_within"}),
    ("threads", "_data_directories", "resolve_host", {"str_within"}),
    ("workspace_file", "_preview_target", "classify_registered_read", set()),
])
def test_http_entries_share_path_resolution(module, function, entry, allowed):
    _assert_entry_uses_resolver(f"api/{module}", function, entry, allowed)


@pytest.mark.parametrize(("module", "function", "entry"), [
    ("runtime/plan_run", "plan_run", "resolve_user_path"),
    ("agent/adapter", "_preflight_inputs", "classify_user_path"),
    ("agent/tools/run_workflow", "_start", "submit_dag_oneshot"),
    ("agent/tools/sweep", "start_autosearch", "resolve_file_params"),
    ("agent/tools/visualize", "_source_directory", "resolve_user_path"),
])
def test_tool_entries_share_path_resolution(module, function, entry):
    _assert_entry_uses_resolver(module, function, entry, set())


def _assert_entry_uses_resolver(module, function, entry, allowed):
    source = (PACKAGE / f"{module}.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    scope = next((node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                  and node.name == function), None)
    assert scope is not None, function
    calls = set()
    for node in ast.walk(scope):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                calls.add(node.func.attr)
            if isinstance(node.func, ast.Name):
                calls.add(node.func.id)
    assert calls & (OLD_CALLS - allowed) == set()
    assert entry in calls
