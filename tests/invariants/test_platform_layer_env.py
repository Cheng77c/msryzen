"""Enforce TID251 boundary invariants where ``ruff.toml`` uses per-file ignores.

``ruff.toml`` exempts ``topdown_agent/platform_layer/**`` and
``topdown_agent/config/settings.py`` from ``TID251`` so each side may access
its intended APIs (OS modules in ``platform_layer``, env vars in ``settings``).
This module enforces the inverse rules via AST:

1. ``topdown_agent/platform_layer/`` adds no new ``os.environ`` / ``os.getenv``.
2. ``topdown_agent/config/settings.py`` imports none of the 8 banned OS modules.
"""
from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path
from typing import NamedTuple

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
PKG_DIR = REPO_ROOT / "topdown_agent" / "platform_layer"
SETTINGS_PATH = REPO_ROOT / "topdown_agent" / "config" / "settings.py"
ENV_NAMES = frozenset({"environ", "environb", "getenv", "getenvb"})
BANNED_OS_MODULES = frozenset({"fcntl", "resource", "termios", "pty", "pwd", "grp", "msvcrt", "winreg"})

#: Grandfathered env accesses keyed by ``(relative_path, scope, api) -> count``.
BASELINE: dict[tuple[str, str, str], int] = {
    ("__init__.py", "windows_required_env", "os.environ"): 1,
    ("proc.py", "supervisor_command", "os.environ"): 2,
    ("winlaunch.py", "Launcher.run", "os.environ"): 1,
}


class EnvHit(NamedTuple):
    """Single direct environment-variable access found by AST traversal."""

    rel_path: str
    line: int
    scope: str
    api: str


def _os_aliases(tree: ast.AST) -> tuple[set[str], dict[str, str]]:
    os_names: set[str] = set()
    direct_env: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            os_names.update(a.asname or "os" for a in node.names if a.name == "os")
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module == "os":
            direct_env.update(
                (a.asname or a.name, f"os.{a.name}") for a in node.names if a.name in ENV_NAMES
            )
    return os_names, direct_env


class _EnvVisitor(ast.NodeVisitor):
    """Traverse every AST expression and compound statement while tracking scope."""

    def __init__(self, rel_path: str, os_names: set[str], direct_env: dict[str, str]) -> None:
        self._rel_path = rel_path
        self._os_names = os_names
        self._direct_env = direct_env
        self._scopes: list[str] = ["<module>"]
        self.hits: list[EnvHit] = []

    @property
    def _scope(self) -> str:
        return ".".join(self._scopes[1:]) if len(self._scopes) > 1 else "<module>"

    def _visit_all(self, nodes: list[ast.AST] | list[ast.expr] | list[ast.stmt] | list[ast.keyword]) -> None:
        for child in nodes:
            self.visit(child)

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self._visit_all(node.decorator_list)
        self._visit_all(getattr(node, "type_params", []))
        self.visit(node.args)
        if node.returns is not None:
            self.visit(node.returns)
        self._scopes.append(node.name)
        self._visit_all(node.body)
        self._scopes.pop()

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._visit_all(node.decorator_list)
        self._visit_all(getattr(node, "type_params", []))
        self._visit_all(node.bases)
        self._visit_all(node.keywords)
        self._scopes.append(node.name)
        self._visit_all(node.body)
        self._scopes.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level == 0 and node.module == "os":
            for alias in node.names:
                if alias.name in ENV_NAMES:
                    self.hits.append(EnvHit(self._rel_path, node.lineno, self._scope, f"from os import {alias.name}"))

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if isinstance(node.value, ast.Name) and node.value.id in self._os_names and node.attr in ENV_NAMES:
            self.hits.append(EnvHit(self._rel_path, node.lineno, self._scope, f"os.{node.attr}"))
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in self._direct_env and isinstance(node.ctx, ast.Load):
            self.hits.append(EnvHit(self._rel_path, node.lineno, self._scope, self._direct_env[node.id]))
        self.generic_visit(node)


def find_env_accesses(pkg_dir: Path) -> list[EnvHit]:
    """Return every ``os.environ`` / ``os.getenv`` access under ``pkg_dir``."""
    hits: list[EnvHit] = []
    for py_file in sorted(pkg_dir.rglob("*.py")):
        rel_path = py_file.relative_to(pkg_dir).as_posix()
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        os_names, direct_env = _os_aliases(tree)
        visitor = _EnvVisitor(rel_path, os_names, direct_env)
        visitor.visit(tree)
        hits.extend(visitor.hits)
    return hits


def check_platform_layer_env(
    pkg_dir: Path,
    baseline: dict[tuple[str, str, str], int] | None = None,
) -> tuple[list[str], list[str]]:
    """Return ``(unexpected, stale)`` env-access diagnostics against ``baseline``."""
    expected = BASELINE if baseline is None else baseline
    counts = Counter((h.rel_path, h.scope, h.api) for h in find_env_accesses(pkg_dir))
    unexpected: list[str] = []
    stale: list[str] = []
    for key in sorted(set(counts) | set(expected)):
        actual_n = counts.get(key, 0)
        exp_n = expected.get(key, 0)
        rel_path, scope, api = key
        if actual_n > exp_n:
            unexpected.append(f"{rel_path}::{scope} {api} actual={actual_n} allowed={exp_n}")
        elif actual_n < exp_n:
            stale.append(f"{rel_path}::{scope} {api} actual={actual_n} baseline={exp_n}")
    return unexpected, stale


def find_banned_os_imports(py_file: Path) -> list[str]:
    """Return any direct import of a banned OS module inside ``py_file``."""
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            hits.extend(
                f"{py_file.name}:{node.lineno}: import {a.name}"
                for a in node.names
                if a.name.split(".")[0] in BANNED_OS_MODULES
            )
        elif (
            isinstance(node, ast.ImportFrom)
            and node.level == 0
            and node.module
            and node.module.split(".")[0] in BANNED_OS_MODULES
        ):
            hits.append(f"{py_file.name}:{node.lineno}: from {node.module} import ...")
    return hits


def test_platform_layer_has_no_new_env_access() -> None:
    """Platform layer matches the exact grandfathered env-access baseline."""
    unexpected, stale = check_platform_layer_env(PKG_DIR)
    assert unexpected == [], f"New os.environ/os.getenv access in platform_layer: {unexpected}"
    assert stale == [], f"Stale baseline entries (shrink BASELINE): {stale}"


def test_config_settings_has_no_banned_os_imports() -> None:
    """settings.py is exempted from TID251 only for env config, never for OS modules."""
    assert find_banned_os_imports(SETTINGS_PATH) == []


@pytest.mark.parametrize("mod", sorted(BANNED_OS_MODULES))
def test_banned_os_import_in_settings_is_rejected(tmp_path: Path, mod: str) -> None:
    """T-5: adding a banned OS import to settings.py fails the AST invariant."""
    fake_settings = tmp_path / "settings.py"
    fake_settings.write_text(f"import {mod}\n\n_ = {mod}\n", encoding="utf-8")
    assert len(find_banned_os_imports(fake_settings)) == 1


@pytest.mark.parametrize(
    "snippet",
    [
        'import os\ndef read_it():\n    return os.environ["HOME"]\n',
        'import os\ndef read_it():\n    return os.getenv("HOME")\n',
        'import os as _os\ndef read_it():\n    return _o.environ.get("HOME")\n'.replace("_o.", "_os."),
        'from os import environ\ndef read_it():\n    return environ.get("HOME")\n',
        'from os import getenv\ndef read_it():\n    return getenv("HOME")\n',
        'import os\ndef read_it():\n    try:\n        pass\n    except OSError:\n        return os.environ["A"]\n',
        'import os\ndef read_it():\n    try:\n        pass\n    except* OSError:\n        return os.getenv("A")\n',
        (
            'import os\ndef read_it():\n    try:\n        pass\n'
            '    except OSError:\n        from os import environ\n        return environ\n'
        ),
        'import os\ndef read_it(x):\n    match x:\n        case _:\n            return os.environ["A"]\n',
        'import os\ndef read_it(a=os.getenv("A")):\n    return a\n',
        'import os\ndef read_it(*, a=os.environ.get("A")):\n    return a\n',
        'import os\ndef dec(x):\n    return x\n@dec(os.getenv("A"))\ndef read_it():\n    return None\n',
        'import os\ndef read_it(a: os.environ.__class__) -> None:\n    return None\n',
        'import os\ndef read_it() -> os.environ.__class__:\n    return None\n',
        'import os\nclass C(dict if os.getenv("A") else object):\n    pass\n',
        'import os\nclass C(metaclass=type, kw=os.getenv("A")):\n    pass\n',
        'import os\ndef dec(x):\n    return x\n@dec(os.environ.get("A"))\nclass C:\n    pass\n',
    ],
)
def test_new_os_environ_and_getenv_are_rejected(tmp_path: Path, snippet: str) -> None:
    """T-5: adding os.environ or os.getenv anywhere in platform_layer fails the check."""
    pkg = tmp_path / "platform_layer"
    pkg.mkdir()
    (pkg / "sample.py").write_text(snippet, encoding="utf-8")
    unexpected, _stale = check_platform_layer_env(pkg, baseline={})
    assert unexpected, f"Expected violation for:\n{snippet}"


def test_stale_baseline_entry_is_flagged(tmp_path: Path) -> None:
    """Removing a grandfathered env access surfaces as stale so the baseline shrinks."""
    pkg = tmp_path / "platform_layer"
    pkg.mkdir()
    (pkg / "clean.py").write_text("def noop():\n    return None\n", encoding="utf-8")
    _unexpected, stale = check_platform_layer_env(
        pkg,
        baseline={("clean.py", "noop", "os.environ"): 1},
    )
    assert stale == ["clean.py::noop os.environ actual=0 baseline=1"]
