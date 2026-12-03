"""Backend text that reaches the UI is English (B23 / P7).

The tool palette and settings showed "MSFragger（闭式搜索）" in an English
session: label and summary come straight from TOOL_DISPLAY. Binding reasons and
the required-output failure message reach the inspector and the run status.
A Chinese UI maps tool names (stable ids) to its own dictionary.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from topdown_agent.service import binding
from topdown_agent.service.claiming import judge
from topdown_agent.service.specs import TOOL_SPECS, ToolSpec

CJK = re.compile(r"[　-〿一-鿿＀-￯]")


@pytest.mark.parametrize("name", sorted(n for n, s in TOOL_SPECS.items()
                                        if s.origin == "builtin"))
def test_shipped_tool_label_summary_and_params_are_english(name: str) -> None:
    """In-tree tools and the repo's own toolpacks (sage, decoy-database) all
    reach the palette; their parameter text reaches the params form."""
    spec = TOOL_SPECS[name]
    assert not CJK.search(spec.label + spec.summary), (spec.label, spec.summary)
    chinese = {p: d.description for p, d in spec.param_defs.items()
               if CJK.search(d.description or "")}
    assert chinese == {}, chinese


def test_msfragger_closed_label() -> None:
    assert TOOL_SPECS["msfragger-closed"].label == "MSFragger (closed search)"


def test_binding_module_has_no_cjk_string_literals() -> None:
    tree = ast.parse(Path(binding.__file__).read_text(encoding="utf-8"))
    docstrings = {id(n.body[0].value) for n in ast.walk(tree)
                  if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef))
                  and n.body and isinstance(n.body[0], ast.Expr)
                  and isinstance(n.body[0].value, ast.Constant)}
    literals = [n.value for n in ast.walk(tree)
                if isinstance(n, ast.Constant) and isinstance(n.value, str)
                and id(n) not in docstrings and CJK.search(n.value)]
    joined = [n for n in ast.walk(tree) if isinstance(n, ast.JoinedStr)
              and any(isinstance(v, ast.Constant) and CJK.search(str(v.value)) for v in n.values)]
    assert literals == [] and joined == []


def test_binding_reason_reads_in_english() -> None:
    slot = SimpleNamespace(type="fasta", as_="param:database_path")
    upstream = SimpleNamespace(source="db", distance=1, type="fasta.decoy")
    assert binding._reason(slot, upstream) == (
        "passed as param database_path; fasta.decoy from direct upstream db "
        "satisfies slot type fasta")


def test_missing_required_output_message_is_english(tmp_path: Path) -> None:
    from topdown_agent.service.specs import OutputDecl
    spec = ToolSpec(
        name="fake", default_binary="x", version="0", supported_input_extensions=(),
        param_defs={}, expected_output_patterns=("*.out",),
        build_command=lambda *a: [],
            hooks={"parse_progress": lambda *a: None, "validate_inputs": lambda *a: None},
            outputs=(OutputDecl("*.out", required=True),),
    )
    verdict = judge(spec, 0, (), tmp_path)
    assert verdict.message == "fake is missing required outputs: *.out"
