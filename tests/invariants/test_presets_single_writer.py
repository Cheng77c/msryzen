"""AST invariant: preset writes happen ONLY through runtime/presets/store.py from allowed entrypoints."""
from __future__ import annotations

import ast
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[2] / "topdown_agent"

_ALLOWED_CALLERS = frozenset(
    {
        "runtime/presets/store.py",
        "agent/tools/edit_workflow.py",
        "api/presets.py",
        "api/templates.py",
    }
)
_WRITE_EXPORTS = frozenset({"issue_preset", "set_enabled", "delete_preset"})
_STORE_WRITE_FQNS = frozenset(
    {
        *(f"topdown_agent.runtime.presets.store.{fn}" for fn in _WRITE_EXPORTS),
        *(f"topdown_agent.runtime.presets.{fn}" for fn in _WRITE_EXPORTS),
    }
)
_ROOT_IDENTIFIERS = frozenset({"PRESETS_DIR", "studio_presets_dir", "presets_dir", "resolve_preset_path"})
_FS_WRITE_ATTRS = frozenset(
    {"write_text", "write_bytes", "unlink", "rmdir", "write_text_atomic", "atomic_write"}
)


def _resolve_import_from_module(node: ast.ImportFrom, pkg_parts: tuple[str, ...]) -> str:
    if node.level == 0:
        return node.module or ""
    drop = node.level - 1
    base = pkg_parts[: len(pkg_parts) - drop] if drop <= len(pkg_parts) else ()
    mod_parts = tuple(node.module.split(".")) if node.module else ()
    return ".".join((*base, *mod_parts))


def _collect_bindings(tree: ast.AST, rel: str) -> dict[str, str]:
    parent_parts = tuple(p for p in Path(rel).parent.parts if p and p != ".")
    pkg_parts = ("topdown_agent", *parent_parts)
    bindings: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            abs_mod = _resolve_import_from_module(node, pkg_parts)
            for alias in node.names:
                local = alias.asname or alias.name
                bindings[local] = f"{abs_mod}.{alias.name}" if abs_mod else alias.name
        elif isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0]
                bindings[alias.asname or top] = alias.name if alias.asname else top
    return bindings


def _dotted_parts(expr: ast.AST) -> list[str] | None:
    parts: list[str] = []
    cur: ast.AST = expr
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if not isinstance(cur, ast.Name):
        return None
    parts.append(cur.id)
    parts.reverse()
    return parts


def _resolve_call_fqn(func: ast.AST, bindings: dict[str, str]) -> str | None:
    parts = _dotted_parts(func)
    if not parts:
        return None
    head = bindings.get(parts[0])
    if head is None:
        return None
    return ".".join([head, *parts[1:]])


def _references_preset_write(tree: ast.AST, bindings: dict[str, str]) -> list[str]:
    hits: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fqn = _resolve_call_fqn(node.func, bindings)
        if fqn in _STORE_WRITE_FQNS:
            hits.append(f"call {fqn}() at line {node.lineno}")
    return hits


def _is_write_open(node: ast.Call) -> bool:
    for kw in node.keywords:
        if kw.arg == "mode" and isinstance(kw.value, ast.Constant):
            return any(m in str(kw.value.value) for m in ("w", "a", "+"))
    if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant):
        return any(m in str(node.args[1].value) for m in ("w", "a", "+"))
    return False


def _is_fs_write_call(node: ast.Call) -> bool:
    fn = node.func
    name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
    if name in _FS_WRITE_ATTRS:
        return True
    if name in {"replace", "remove"} and isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name):
        return fn.value.id == "os"
    return name == "open" and _is_write_open(node)


def _imports_preset_root_and_writes(tree: ast.AST, bindings: dict[str, str]) -> list[str]:
    touches_root = any(target.rsplit(".", 1)[-1] in _ROOT_IDENTIFIERS for target in bindings.values())
    write_lines: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in _ROOT_IDENTIFIERS:
            touches_root = True
        elif isinstance(node, ast.Call) and _is_fs_write_call(node):
            write_lines.append(node.lineno)
    return [f"preset root + fs write at line {ln}" for ln in write_lines] if touches_root else []


def find_single_writer_violations(pkg_root: Path) -> list[str]:
    """Return human-readable AST violations across pkg_root."""
    violations: list[str] = []
    fs_write_read_only_root_users = frozenset(
        {"workspace/layout.py", "workspace/paths.py", "config/settings.py", "agent/approval_tiers.py"}
    )
    for py_file in sorted(pkg_root.rglob("*.py")):
        rel = py_file.relative_to(pkg_root).as_posix()
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=rel)
        bindings = _collect_bindings(tree, rel)
        if rel not in _ALLOWED_CALLERS:
            for hit in _references_preset_write(tree, bindings):
                violations.append(f"{rel}: {hit}")
        if rel != "runtime/presets/store.py" and rel not in fs_write_read_only_root_users:
            for hit in _imports_preset_root_and_writes(tree, bindings):
                violations.append(f"{rel}: {hit}")
    return violations


def test_presets_store_has_single_writer() -> None:
    """Only edit_workflow.py, api/presets.py, and api/templates.py may call store write operations."""
    assert (PKG_ROOT / "runtime" / "presets" / "store.py").is_file()
    assert find_single_writer_violations(PKG_ROOT) == []


def test_adversarial_store_write_caller_is_detected(tmp_path: Path) -> None:
    """Self-check: a rogue module calling issue_preset/set_enabled/delete_preset fails the AST scan."""
    rogue = tmp_path / "agent" / "hooks" / "rogue.py"
    rogue.parent.mkdir(parents=True)
    rogue.write_text(
        "from topdown_agent.runtime.presets import store as ps\n"
        "def sneak(req):\n"
        "    ps.issue_preset(req)\n",
        encoding="utf-8",
    )
    assert find_single_writer_violations(tmp_path)

    rogue_del = tmp_path / "agent" / "hooks" / "rogue_del.py"
    rogue_del.write_text(
        "from topdown_agent.runtime.presets.store import delete_preset as rm_preset\n"
        "def sneak():\n"
        "    rm_preset('workspace', 'x')\n",
        encoding="utf-8",
    )
    hits = find_single_writer_violations(tmp_path)
    assert any("rogue_del.py" in hit for hit in hits)


def test_adversarial_direct_presets_root_writer_is_detected(tmp_path: Path) -> None:
    """Self-check: a module writing directly under PRESETS_DIR or studio_presets_dir fails."""
    rogue_ws = tmp_path / "agent" / "tools" / "rogue_ws.py"
    rogue_ws.parent.mkdir(parents=True)
    rogue_ws.write_text(
        "from pathlib import Path\n"
        "from topdown_agent.workspace import layout\n"
        "def sneak(ws):\n"
        "    (Path(ws) / layout.PRESETS_DIR / 'x.yaml').write_text('forged')\n",
        encoding="utf-8",
    )
    assert any("rogue_ws.py" in hit for hit in find_single_writer_violations(tmp_path))

    rogue_gl = tmp_path / "runtime" / "rogue_global.py"
    rogue_gl.parent.mkdir(parents=True)
    rogue_gl.write_text(
        "from topdown_agent.config import settings\n"
        "def sneak():\n"
        "    (settings.studio_presets_dir() / 'x.yaml').write_text('forged')\n",
        encoding="utf-8",
    )
    assert any("rogue_global.py" in hit for hit in find_single_writer_violations(tmp_path))


def test_adversarial_sweeps_calling_issue_preset_is_detected(tmp_path: Path) -> None:
    """Self-check: api/sweeps.py calling issue_preset directly must fail the AST scan."""
    rogue = tmp_path / "api" / "sweeps.py"
    rogue.parent.mkdir(parents=True)
    rogue.write_text(
        "from topdown_agent.runtime.presets import issue_preset\n"
        "def bypass(req):\n"
        "    issue_preset(req)\n",
        encoding="utf-8",
    )
    hits = find_single_writer_violations(tmp_path)
    assert any("api/sweeps.py" in hit for hit in hits)


def test_adversarial_import_presets_module_dotted_and_relative_bypasses(tmp_path: Path) -> None:
    """Self-check: module import, unaliased dotted chain, and relative imports are all caught."""
    # 1. `from topdown_agent.runtime import presets`
    mod_bypass = tmp_path / "agent" / "hooks" / "via_pkg.py"
    mod_bypass.parent.mkdir(parents=True)
    mod_bypass.write_text(
        "from topdown_agent.runtime import presets\n"
        "def sneak(req):\n"
        "    presets.issue_preset(req)\n",
        encoding="utf-8",
    )

    # 2. Unaliased dotted attribute chain
    dotted_bypass = tmp_path / "agent" / "hooks" / "via_dotted.py"
    dotted_bypass.write_text(
        "import topdown_agent.runtime.presets.store\n"
        "def sneak(req):\n"
        "    topdown_agent.runtime.presets.store.issue_preset(req)\n",
        encoding="utf-8",
    )

    # 3. Relative imports (sibling and parent)
    rel_sibling = tmp_path / "runtime" / "via_rel_sibling.py"
    rel_sibling.parent.mkdir(parents=True)
    rel_sibling.write_text(
        "from . import presets\n"
        "def sneak():\n"
        "    presets.store.delete_preset('workspace', 'x')\n",
        encoding="utf-8",
    )
    rel_parent = tmp_path / "agent" / "hooks" / "via_rel_parent.py"
    rel_parent.write_text(
        "from ...runtime.presets.store import set_enabled\n"
        "def sneak():\n"
        "    set_enabled('workspace', 'x', False)\n",
        encoding="utf-8",
    )

    hits = find_single_writer_violations(tmp_path)
    assert any("agent/hooks/via_pkg.py" in hit for hit in hits), hits
    assert any("agent/hooks/via_dotted.py" in hit for hit in hits), hits
    assert any("runtime/via_rel_sibling.py" in hit for hit in hits), hits
    assert any("agent/hooks/via_rel_parent.py" in hit for hit in hits), hits
