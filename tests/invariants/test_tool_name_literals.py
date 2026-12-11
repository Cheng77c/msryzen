"""Generic modules do not branch on a registered tool's name (L2b §5.3, CLAUDE D6)."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]


def _checker():
    path = REPO / "ci" / "check_tool_name_literals.py"
    spec = importlib.util.spec_from_file_location("check_tool_name_literals", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


CHECK = _checker()


def test_no_module_uses_more_tool_names_than_its_baseline():
    _found, over = CHECK.check(REPO)
    assert over == []


def test_the_baseline_names_no_file_that_is_already_clean():
    found, _over = CHECK.check(REPO)
    used = {v.path for v in found}
    assert sorted(set(CHECK.BASELINE) - used) == []


def test_the_baseline_is_empty():
    assert CHECK.BASELINE == {}


@pytest.mark.parametrize("source, context", [
    ('def f(tool):\n    return tool == "toppic"\n', "comparison"),
    ('def f(tool):\n    return tool in ("topfd", "flashdeconv")\n', "comparison"),
    ('TABLE = {"toppic": 1}\n', "dict key"),
    ('def f(t):\n    return t["toppic"]\n', "subscript"),
    ('NAMES = frozenset({"msconvert"})\n', "set member"),
    ('def f(t):\n    return t.get("diann")\n', "key argument"),
    ('_TOOLS = ("ionquant", "labelquant")\ndef f(tool):\n    return tool in _TOOLS\n',
     "membership table"),
    ('def f(tool):\n    match tool:\n        case "toppic":\n            return 1\n', "case pattern"),
    ('def f(tool):\n    return tool.startswith(("toppic", "topfd"))\n', "name prefix"),
    ('ROWS = (Row("m", ("diann",)),)\n', "table member"),
])
def test_a_tool_name_used_as_a_branch_is_found(source, context):
    found = CHECK.violations_in(source, "service/x.py", CHECK.tool_names(REPO))
    assert found and {v.context for v in found} == {context}


@pytest.mark.parametrize("source", [
    'LABEL = "toppic"\n',                               # a value, not a branch
    'def f(spec):\n    return spec.name == other\n',
    'def f(tool):\n    return tool == "not-a-tool"\n',
    'ORDER = ("topfd", "toppic")\n',                    # never compared against
])
def test_a_tool_name_that_is_not_a_branch_is_not_found(source):
    assert CHECK.violations_in(source, "service/x.py", CHECK.tool_names(REPO)) == []


def test_a_new_use_in_a_clean_file_fails_the_check(tmp_path):
    """T-5: the check turns red on a file that starts branching on a tool name."""
    pkg = tmp_path / "topdown_agent"
    (pkg / "service").mkdir(parents=True)
    meta = tmp_path / "packs" / "toppic-suite" / "1.0" / "tools" / "toppic" / "meta.yml"
    meta.parent.mkdir(parents=True)
    meta.write_text("id: toppic\n")
    (pkg / "service" / "fresh.py").write_text('def f(tool):\n    return tool == "toppic"\n')
    for top in ("runtime", "templates", "agent"):
        (pkg / top).mkdir()
    _found, over = CHECK.check(tmp_path)
    assert over == ["topdown_agent/service/fresh.py: 1 tool-name uses, baseline allows 0"]
