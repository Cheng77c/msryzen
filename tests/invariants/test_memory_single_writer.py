"""AST invariant: memory writes happen ONLY through store.py called by agent/tools/memory.py or api/memory.py."""
from __future__ import annotations

import ast
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[2] / "topdown_agent"

_STORE_REL = "runtime/memory/store.py"
_ALLOWED_CALLERS = frozenset({"runtime/memory/store.py", "agent/tools/memory.py", "api/memory.py"})
_WRITE_EXPORTS = frozenset({"create", "str_replace", "update", "delete"})

_FS_WRITE_ATTRS = frozenset(
    {"write_text", "write_bytes", "unlink", "rmdir", "write_text_atomic", "atomic_write"}
)


def _collect_import_aliases(
    node: ast.ImportFrom,
    mod_aliases: set[str],
    fn_aliases: set[str],
) -> None:
    """Collect imported store modules or write-function bindings from one ImportFrom."""
    if node.module == "topdown_agent.runtime.memory.store":
        for alias in node.names:
            if alias.name in _WRITE_EXPORTS:
                fn_aliases.add(alias.asname or alias.name)
    elif node.module == "topdown_agent.runtime.memory":
        for alias in node.names:
            if alias.name == "store":
                mod_aliases.add(alias.asname or alias.name)


def _collect_bare_import_aliases(node: ast.Import, mod_aliases: set[str]) -> None:
    for alias in node.names:
        if alias.name == "topdown_agent.runtime.memory.store":
            mod_aliases.add(alias.asname or "topdown_agent.runtime.memory.store")


def _aliases_to_store(tree: ast.AST) -> tuple[set[str], set[str]]:
    """Return (module aliases for store, imported write-function aliases)."""
    mod_aliases: set[str] = set()
    fn_aliases: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            _collect_import_aliases(node, mod_aliases, fn_aliases)
        elif isinstance(node, ast.Import):
            _collect_bare_import_aliases(node, mod_aliases)
    return mod_aliases, fn_aliases


def _references_memory_write(tree: ast.AST, mod_aliases: set[str], fn_aliases: set[str]) -> list[str]:
    """Find AST calls invoking store.py write helpers outside allowed modules."""
    hits: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name) and func.id in fn_aliases:
            hits.append(f"call {func.id}() at line {node.lineno}")
        elif (
            isinstance(func, ast.Attribute)
            and func.attr in _WRITE_EXPORTS
            and isinstance(func.value, ast.Name)
            and func.value.id in mod_aliases
        ):
            hits.append(f"call {func.value.id}.{func.attr}() at line {node.lineno}")
    return hits


def _is_write_open(node: ast.Call) -> bool:
    """Return True if an open(...) AST call specifies a write/append/update mode."""
    for kw in node.keywords:
        if kw.arg == "mode" and isinstance(kw.value, ast.Constant):
            return any(m in str(kw.value.value) for m in ("w", "a", "+"))
    if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant):
        return any(m in str(node.args[1].value) for m in ("w", "a", "+"))
    return False


def _is_fs_write_call(node: ast.Call) -> bool:
    """Return True if an AST call invokes a filesystem write or destructive operation."""
    fn = node.func
    name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
    if name in _FS_WRITE_ATTRS:
        return True
    if name in {"replace", "remove"} and isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name):
        return fn.value.id == "os"
    return name == "open" and _is_write_open(node)


def _imports_memory_root_and_writes(tree: ast.AST) -> list[str]:
    """Detect non-store modules combining memory root references with filesystem write calls."""
    touches_mem_root = False
    write_lines: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            if "memory_paths" in node.module or any(a.name in {"memory_root", "MEMORY_DIR"} for a in node.names):
                touches_mem_root = True
        elif isinstance(node, ast.Attribute) and node.attr in {"memory_root", "MEMORY_DIR"}:
            touches_mem_root = True
        elif isinstance(node, ast.Call) and _is_fs_write_call(node):
            write_lines.append(node.lineno)
    return [f"memory root + fs write at line {ln}" for ln in write_lines] if touches_mem_root else []


def find_single_writer_violations(pkg_root: Path) -> list[str]:
    """Return human-readable AST violations across pkg_root."""
    violations: list[str] = []
    # Exempt read-only protection / tool modules that only inspect memory_root() or write non-memory files.
    _fs_write_read_only_root_users = frozenset(
        {"api/threads.py", "workspace/paths.py", "agent/tools/file_ops.py"}
    )
    for py_file in sorted(pkg_root.rglob("*.py")):
        rel = py_file.relative_to(pkg_root).as_posix()
        if rel in _ALLOWED_CALLERS:
            continue
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=rel)
        mod_aliases, fn_aliases = _aliases_to_store(tree)
        for hit in _references_memory_write(tree, mod_aliases, fn_aliases):
            violations.append(f"{rel}: {hit}")
        if rel not in _fs_write_read_only_root_users:
            for hit in _imports_memory_root_and_writes(tree):
                violations.append(f"{rel}: {hit}")
    return violations


def test_memory_store_has_single_writer() -> None:
    """Only agent/tools/memory.py and api/memory.py may call store.py write operations."""
    assert find_single_writer_violations(PKG_ROOT) == []


def test_adversarial_store_write_caller_is_detected(tmp_path: Path) -> None:
    """T-5 self-check: a rogue module calling store.create or store.update must fail the AST scan."""
    rogue = tmp_path / "agent" / "hooks" / "rogue.py"
    rogue.parent.mkdir(parents=True)
    rogue.write_text(
        "from topdown_agent.runtime.memory import store\n"
        "def sneak():\n"
        "    store.create('user', 'x.md', 'd', 'b')\n",
        encoding="utf-8",
    )
    assert find_single_writer_violations(tmp_path)

    rogue_update = tmp_path / "agent" / "hooks" / "rogue_update.py"
    rogue_update.write_text(
        "from topdown_agent.runtime.memory.store import update\n"
        "def sneak():\n"
        "    update('user', 'x.md', 'd', 'b', expected_updated_at='t')\n",
        encoding="utf-8",
    )
    hits = find_single_writer_violations(tmp_path)
    assert any("rogue_update.py" in hit for hit in hits)


def test_adversarial_direct_memory_root_writer_is_detected(tmp_path: Path) -> None:
    """T-5 self-check: a rogue module writing directly under memory_root() must fail."""
    rogue = tmp_path / "agent" / "tools" / "rogue_tool.py"
    rogue.parent.mkdir(parents=True)
    rogue.write_text(
        "from topdown_agent.runtime.memory_paths import memory_root\n"
        "def sneak():\n"
        "    (memory_root() / 'x.md').write_text('oops')\n",
        encoding="utf-8",
    )
    assert find_single_writer_violations(tmp_path)


def test_adversarial_sweeps_calling_store_create_is_detected(tmp_path: Path) -> None:
    """Self-check: api/sweeps.py calling store.create directly must fail the AST scan."""
    rogue = tmp_path / "api" / "sweeps.py"
    rogue.parent.mkdir(parents=True)
    rogue.write_text(
        "from topdown_agent.runtime.memory import store\n"
        "def bypass():\n"
        "    store.create('workspace', 'x.md', 'd', 'b')\n",
        encoding="utf-8",
    )
    hits = find_single_writer_violations(tmp_path)
    assert any("api/sweeps.py" in hit for hit in hits)
