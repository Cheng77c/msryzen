"""E1 (L2 §4.5): no module under ``topdown_agent/agent/`` produces an old failure shape.

Old shapes: ``"Error: ..."`` text, a hand-written ``{"ok": False, ...}`` or ``dict(ok=False, ...)``
(the flat envelope is built only inside ``tools/_shared.error_envelope``), ``_make_error_envelope(...)``,
and a failure reported through ``_make_envelope`` with ``ok`` False (by keyword or position); the
only such envelope kept is a run's outcome (``run_result``, ``conversion_result``), which reports on
the run, not the call.

Text is read through constant folding: a string constant, the leading constant of an f-string, and
``+`` of those. Not detected: text assembled from variables, ``%`` / ``.format`` / ``join``, or
returned by a helper; those are left to review.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
AGENT = ROOT / "topdown_agent" / "agent"
#: (file relative to AGENT, function) where the envelope dict itself is built.
CONSTRUCTOR = ("tools/_shared.py", "error_envelope")
RUN_OUTCOMES = frozenset({"run_result", "conversion_result"})


def _is_false(node: ast.AST | None) -> bool:
    return isinstance(node, ast.Constant) and node.value is False


def _text_head(node: ast.AST) -> str | None:
    """The known leading text of a string expression, folded over ``+``."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return str(node.values[0].value) if node.values and isinstance(node.values[0], ast.Constant) else ""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _text_head(node.left)
        if left is None:
            return None
        return left if len(left) >= len("Error:") else left + (_text_head(node.right) or "")
    return None


def _call_name(node: ast.Call) -> str:
    f = node.func
    return f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ""


def _argument(node: ast.Call, name: str, position: int) -> ast.AST | None:
    by_name = next((k.value for k in node.keywords if k.arg == name), None)
    return by_name if by_name is not None or len(node.args) <= position else node.args[position]


def _envelope_failure(node: ast.Call) -> bool:
    """A ``_make_envelope`` with ``ok`` False that is not a run's outcome."""
    kind = _argument(node, "kind", 1)
    return _is_false(_argument(node, "ok", 0)) and not (
        isinstance(kind, ast.Constant) and kind.value in RUN_OUTCOMES)


def _ok_false_dict(node: ast.AST) -> bool:
    if isinstance(node, ast.Dict):
        return any(isinstance(k, ast.Constant) and k.value == "ok" and _is_false(v)
                   for k, v in zip(node.keys, node.values, strict=True))
    return isinstance(node, ast.Call) and _call_name(node) == "dict" and _is_false(_argument(node, "ok", 99))


def _node_violation(node: ast.AST) -> str | None:
    head = _text_head(node)
    if head is not None and head.startswith("Error:"):
        return "'Error:' text"
    if _ok_false_dict(node):
        return "hand-written {'ok': False} dict"
    if isinstance(node, ast.Call):
        name = _call_name(node)
        if name == "_make_error_envelope":
            return "_make_error_envelope call"
        if name == "_make_envelope" and _envelope_failure(node):
            return "_make_envelope(ok=False) failure"
    return None


def violations(source: str, rel: str) -> list[str]:
    """Every old failure shape in one module, as ``rel:line: what``."""
    tree = ast.parse(source)
    exempt: set[int] = set()
    for fn in ast.walk(tree):
        if isinstance(fn, ast.FunctionDef) and (rel, fn.name) == CONSTRUCTOR:
            exempt.update(id(n) for n in ast.walk(fn))
    return [f"{rel}:{node.lineno}: {what}" for node in ast.walk(tree)
            if id(node) not in exempt and (what := _node_violation(node))]


def _modules() -> list[tuple[str, str]]:
    out = []
    for path in sorted(AGENT.rglob("*.py")):
        out.append((path.relative_to(AGENT).as_posix(), path.read_text(encoding="utf-8")))
    return out


def test_no_module_produces_an_old_failure_shape() -> None:
    found = [v for rel, src in _modules() for v in violations(src, rel)]
    assert not found, "\n".join(found)


def test_the_scan_covers_the_tool_modules() -> None:
    rels = {rel for rel, _ in _modules()}
    assert {"graph.py", "approval.py", "tools/file_ops.py", "tools/run_workflow.py", "tools/_shared.py"} <= rels


@pytest.mark.parametrize("planted", [
    'def f():\n    return "Error: x"\n',
    'def f(p):\n    return f"Error: {p} missing"\n',
    'import json\ndef f():\n    return json.dumps({"ok": False, "error": "boom"})\n',
    'def f():\n    return _make_error_envelope("X", "m")\n',
    'def f():\n    return dict(ok=False, error="x")\n',
    'def f():\n    return _make_envelope(False, "artifact")\n',
    'def f():\n    return "Error" + ": x"\n',
    'def f(p):\n    return "Err" + "or: " + p\n',
])
def test_a_planted_old_shape_is_caught(planted: str) -> None:
    assert violations(planted, "tools/planted.py")


def test_a_failure_through_make_envelope_is_caught_outside_tools_too() -> None:
    assert violations('def g():\n    return _make_envelope(ok=False, kind="notice")\n', "run_wake.py")


def test_a_run_outcome_and_the_constructor_are_not_flagged() -> None:
    src = ('def g():\n    return _make_envelope(ok=False, kind="run_result", status="FAILED")\n'
           'def error_envelope(code):\n    return {"ok": False, "error_code": code}\n')
    assert violations(src, "tools/_shared.py") == []
    outcomes = ('def g():\n    return _make_envelope(False, "run_result")\n'
                'def h():\n    return _make_envelope(ok=False, kind="conversion_result")\n')
    assert violations(outcomes, "run_wake.py") == []
    assert violations('def g():\n    return _make_envelope(ok=False, kind="artifact")\n', "tools/x.py")
