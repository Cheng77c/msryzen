"""Every ``module.name`` reference to a first-party module names something that module defines.

A name that moves between modules leaves callers that go through the old module failing
only at call time with AttributeError. The gate picks tests by directory, so callers in
another package are not run when the module that lost the name changes; this static sweep
runs on every gate and finds them wherever they live.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import cast

REPO_ROOT = Path(__file__).resolve().parents[2]
SCAN_DIRS = ("topdown_agent", "scripts")
FIRST_PARTY = "topdown_agent"
MODULE_DUNDERS = frozenset({"__file__", "__name__", "__path__", "__doc__", "__spec__", "__dict__", "__package__"})
_SCOPE_TYPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
_FUNC_TYPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
_COMP_TYPES = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
_COMPOUND_TYPES = (
    ast.If, ast.Try, ast.TryStar, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith, ast.Match,
)


@dataclass(frozen=True)
class StaleRef:
    path: str
    line: int
    module: str
    name: str


def _module_file(root: Path, dotted: str, cache: dict[str, Path | None] | None = None) -> Path | None:
    if cache is not None and dotted in cache:
        return cache[dotted]
    base = root.joinpath(*dotted.split("."))
    found: Path | None = None
    for cand in (base.with_suffix(".py"), base / "__init__.py"):
        if cand.is_file():
            found = cand
            break
    if cache is not None:
        cache[dotted] = found
    return found


def _store_names(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}


def _pattern_names(pattern: ast.pattern) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(pattern):
        if isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name is not None:
            names.add(node.name)
        elif isinstance(node, ast.MatchMapping) and node.rest is not None:
            names.add(node.rest)
    return names


def _header_bindings(node: ast.stmt) -> set[str]:
    if isinstance(node, (ast.For, ast.AsyncFor)):
        return _store_names(node.target)
    if isinstance(node, (ast.With, ast.AsyncWith)):
        return {
            name
            for item in node.items
            if item.optional_vars is not None
            for name in _store_names(item.optional_vars)
        }
    if isinstance(node, (ast.Try, ast.TryStar)):
        return {h.name for h in node.handlers if h.name}
    if isinstance(node, ast.Match):
        return {name for case in node.cases for name in _pattern_names(case.pattern)}
    return set()


def _nested_stmts(node: ast.stmt) -> list[ast.stmt]:
    if isinstance(node, ast.Match):
        return [s for case in node.cases for s in case.body]
    nested = [s for field in ("body", "orelse", "finalbody") for s in getattr(node, field, [])]
    nested += [s for h in getattr(node, "handlers", []) for s in h.body]
    return nested


def _global_bindings(scope: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> set[str]:
    """Module names declared ``global`` and bound inside a function, class, or nested scope."""
    declared: set[str] = set()
    bound: set[str] = set()
    nested: list[ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef] = []
    stack: list[ast.AST] = list(scope.body)
    while stack:
        node = stack.pop()
        if isinstance(node, _SCOPE_TYPES):
            bound.add(node.name)
            nested.append(node)
            continue
        if isinstance(node, ast.Lambda):
            continue
        if isinstance(node, ast.Global):
            declared.update(node.names)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            bound.add(node.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            bound.update((a.asname or a.name).split(".")[0] for a in node.names)
        elif isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name is not None:
            bound.add(node.name)
        elif isinstance(node, ast.MatchMapping) and node.rest is not None:
            bound.add(node.rest)
        elif isinstance(node, ast.ExceptHandler) and node.name is not None:
            bound.add(node.name)
        elif isinstance(node, ast.TypeAlias):
            bound.add(node.name.id)
        stack.extend(ast.iter_child_nodes(node))
    result = declared & bound
    for child in nested:
        result |= _global_bindings(child)
    return result


def _bound_names(body: list[ast.stmt], *, check_globals: bool = True) -> set[str] | None:
    """Top-level names a module defines; None when it resolves names dynamically."""
    names: set[str] = set()
    for node in body:
        if isinstance(node, _SCOPE_TYPES):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "__getattr__":
                return None
            names.add(node.name)
            if check_globals:
                names |= _global_bindings(node)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            if any(a.name == "*" for a in node.names):
                return None
            names.update((a.asname or a.name).split(".")[0] for a in node.names)
        elif isinstance(node, ast.TypeAlias):
            names.add(node.name.id)
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                names |= _store_names(target)
        elif isinstance(node, _COMPOUND_TYPES):
            names |= _header_bindings(node)
            inner = _bound_names(_nested_stmts(node), check_globals=check_globals)
            if inner is None:
                return None
            names |= inner
    return names


def _exports(
    root: Path,
    dotted: str,
    cache: dict[str, set[str] | None],
    bound_by_path: dict[Path, set[str] | None],
    file_cache: dict[str, Path | None],
) -> set[str] | None:
    if dotted not in cache:
        path = _module_file(root, dotted, file_cache)
        if path is None:
            names: set[str] | None = None
        elif path in bound_by_path:
            names = bound_by_path[path]
        else:
            source = path.read_text(encoding="utf-8")
            names = _bound_names(ast.parse(source).body, check_globals="global" in source)
        if names is not None and path is not None and path.name == "__init__.py":
            siblings = {p.stem for p in path.parent.iterdir() if p.suffix == ".py" or (p / "__init__.py").is_file()}
            names = names | siblings
        cache[dotted] = names
    return cache[dotted]


def _from_import_aliases(root: Path, node: ast.ImportFrom, file_cache: dict[str, Path | None]) -> dict[str, str]:
    aliases: dict[str, str] = {}
    for alias in node.names:
        dotted = f"{node.module}.{alias.name}"
        if _module_file(root, dotted, file_cache) is not None:
            aliases[alias.asname or alias.name] = dotted
    return aliases


def _module_aliases(root: Path, body: list[ast.stmt], file_cache: dict[str, Path | None]) -> dict[str, str]:
    aliases: dict[str, str] = {}
    stack: list[ast.stmt] = list(reversed(body))
    while stack:
        node = stack.pop()
        if isinstance(node, ast.ImportFrom) and node.level == 0 and (node.module or "").startswith(FIRST_PARTY):
            aliases.update(_from_import_aliases(root, node, file_cache))
        elif isinstance(node, ast.Import):
            aliases.update({a.asname: a.name for a in node.names if a.asname and a.name.startswith(FIRST_PARTY)})
        elif isinstance(node, (*_SCOPE_TYPES, *_COMPOUND_TYPES)):
            stack.extend(reversed(_nested_stmts(node)))
    return aliases


def _all_params(args: ast.arguments) -> tuple[ast.arg, ...]:
    return tuple(a for a in (*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg) if a is not None)


def _param_names(args: ast.arguments, alias_keys: set[str]) -> set[str]:
    return {a.arg for a in _all_params(args) if a.arg in alias_keys}


def _push_enclosing_exprs(node: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda, stack: list[ast.AST]) -> None:
    if not isinstance(node, ast.Lambda):
        stack.extend((*node.decorator_list, *node.type_params))
        if node.returns is not None:
            stack.append(node.returns)
        stack.extend(a.annotation for a in _all_params(node.args) if a.annotation is not None)
    stack.extend(node.args.defaults)
    stack.extend(d for d in node.args.kw_defaults if d is not None)


def _comp_inner(node: ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp) -> list[ast.AST]:
    first = node.generators[0]
    parts: list[ast.AST] = [first.target, *first.ifs, *node.generators[1:]]
    parts.extend((node.key, node.value) if isinstance(node, ast.DictComp) else (node.elt,))
    return parts


def _attr_ref(node: ast.Attribute, alias_keys: set[str]) -> ast.Attribute | None:
    if isinstance(node.value, ast.Name) and node.value.id in alias_keys:
        return node
    return None


def _scan_scope(nodes: list[ast.AST], alias_keys: set[str]) -> tuple[list[ast.Attribute], set[str]]:
    refs: list[ast.Attribute] = []
    bound: set[str] = set()
    stack = list(nodes)
    while stack:
        node = stack.pop()
        if isinstance(node, ast.Attribute):
            if isinstance(node.ctx, ast.Load) and (ref := _attr_ref(node, alias_keys)) is not None:
                refs.append(ref)
            stack.append(node.value)
        elif isinstance(node, ast.AugAssign):
            if isinstance(node.target, ast.Attribute) and (ref := _attr_ref(node.target, alias_keys)) is not None:
                refs.append(ref)
            stack.extend((node.target.value if isinstance(node.target, ast.Attribute) else node.target, node.value))
        elif isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Store) and node.id in alias_keys:
                bound.add(node.id)
        elif isinstance(node, _FUNC_TYPES):
            _push_enclosing_exprs(node, stack)
            body = [node.body] if isinstance(node, ast.Lambda) else node.body
            sub_refs, sub_bound = _scan_scope(body, alias_keys)
            sub_bound |= _param_names(node.args, alias_keys)
            refs.extend(r for r in sub_refs if cast(ast.Name, r.value).id not in sub_bound)
        elif isinstance(node, _COMP_TYPES):
            stack.append(node.generators[0].iter)
            sub_refs, sub_bound = _scan_scope(_comp_inner(node), alias_keys)
            refs.extend(r for r in sub_refs if cast(ast.Name, r.value).id not in sub_bound)
        elif isinstance(node, ast.ClassDef):
            if node.name in alias_keys:
                bound.add(node.name)
            stack.extend((*node.bases, *node.keywords, *node.decorator_list, *node.type_params))
            sub_refs, _ = _scan_scope(node.body, alias_keys)
            refs.extend(sub_refs)
        else:
            stack.extend(ast.iter_child_nodes(node))
    return refs, bound


def _alias_refs(tree: ast.Module, aliases: dict[str, str]) -> list[ast.Attribute]:
    refs, _ = _scan_scope(list(tree.body), set(aliases))
    refs.sort(key=lambda r: (r.lineno, r.col_offset))
    return refs


def stale_refs(root: Path, files: list[Path]) -> list[StaleRef]:
    cache: dict[str, set[str] | None] = {}
    bound_by_path: dict[Path, set[str] | None] = {}
    file_cache: dict[str, Path | None] = {}
    pending: list[tuple[Path, dict[str, str], list[ast.Attribute]]] = []
    first_party_root = root / FIRST_PARTY
    for path in files:
        source = path.read_text(encoding="utf-8")
        if FIRST_PARTY not in source or "import" not in source:
            continue
        tree = ast.parse(source)
        if path.is_relative_to(first_party_root):
            bound_by_path[path] = _bound_names(tree.body, check_globals="global" in source)
        aliases = _module_aliases(root, tree.body, file_cache)
        if aliases and (refs := _alias_refs(tree, aliases)):
            pending.append((path, aliases, refs))
    return [
        StaleRef(path.relative_to(root).as_posix(), ref.lineno, aliases[cast(ast.Name, ref.value).id], ref.attr)
        for path, aliases, refs in pending
        for ref in refs
        if (exported := _exports(root, aliases[cast(ast.Name, ref.value).id], cache, bound_by_path, file_cache))
        is not None
        and ref.attr not in exported
        and ref.attr not in MODULE_DUNDERS
    ]


def _scanned_files() -> list[Path]:
    return [p for d in SCAN_DIRS for p in sorted((REPO_ROOT / d).rglob("*.py"))]


def test_first_party_module_attribute_refs_resolve() -> None:
    assert stale_refs(REPO_ROOT, _scanned_files()) == []


def test_name_moved_to_another_module_is_reported_at_the_stale_caller(tmp_path: Path) -> None:
    pkg = tmp_path / FIRST_PARTY / "launcher"
    pkg.mkdir(parents=True)
    (tmp_path / FIRST_PARTY / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "old_home.py").write_text("from .new_home import helper as _h\n\ndef kept():\n    return 1\n", "utf-8")
    (pkg / "new_home.py").write_text("def helper():\n    return 2\n", encoding="utf-8")
    caller = tmp_path / FIRST_PARTY / "caller.py"
    caller.write_text(
        "from topdown_agent.launcher import old_home\n\n"
        "def f(x):\n    return old_home.kept() + old_home.helper()\n\n"
        "def g(old_home):\n    return old_home.anything\n",
        encoding="utf-8",
    )
    expected = StaleRef("topdown_agent/caller.py", 4, f"{FIRST_PARTY}.launcher.old_home", "helper")
    assert stale_refs(tmp_path, [caller]) == [expected]


def test_attribute_store_is_not_reported_as_a_stale_read(tmp_path: Path) -> None:
    pkg = tmp_path / FIRST_PARTY / "pkg"
    pkg.mkdir(parents=True)
    (tmp_path / FIRST_PARTY / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "target.py").write_text("def kept():\n    return 1\n", encoding="utf-8")
    caller = tmp_path / FIRST_PARTY / "caller.py"
    caller.write_text(
        "from topdown_agent.pkg import target\n\n"
        "def patch():\n    target.kept_patch = 1\n    return target.kept() + target.missing\n",
        encoding="utf-8",
    )
    expected = StaleRef("topdown_agent/caller.py", 5, f"{FIRST_PARTY}.pkg.target", "missing")
    assert stale_refs(tmp_path, [caller]) == [expected]


def test_global_and_compound_statement_bindings_resolve(tmp_path: Path) -> None:
    pkg = tmp_path / FIRST_PARTY / "pkg"
    pkg.mkdir(parents=True)
    (tmp_path / FIRST_PARTY / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "target.py").write_text(
        "def init():\n"
        "    global FROM_GLOBAL, UNBOUND_GLOBAL\n"
        "    FROM_GLOBAL = 1\n"
        "    return UNBOUND_GLOBAL\n\n"
        "for FROM_FOR in (1,):\n"
        "    FROM_FOR_BODY = FROM_FOR\n\n"
        "while False:\n"
        "    FROM_WHILE = 1\n\n"
        "with object() as FROM_WITH:\n"
        "    FROM_WITH_BODY = FROM_WITH\n\n"
        "match 1:\n"
        "    case FROM_MATCH:\n"
        "        FROM_MATCH_BODY = FROM_MATCH\n",
        encoding="utf-8",
    )
    caller = tmp_path / FIRST_PARTY / "caller.py"
    caller.write_text(
        "from topdown_agent.pkg import target\n\n"
        "VALS = (\n"
        "    target.FROM_GLOBAL,\n"
        "    target.FROM_FOR,\n"
        "    target.FROM_FOR_BODY,\n"
        "    target.FROM_WHILE,\n"
        "    target.FROM_WITH,\n"
        "    target.FROM_WITH_BODY,\n"
        "    target.FROM_MATCH,\n"
        "    target.FROM_MATCH_BODY,\n"
        "    target.UNBOUND_GLOBAL,\n"
        ")\n",
        encoding="utf-8",
    )
    expected = StaleRef("topdown_agent/caller.py", 12, f"{FIRST_PARTY}.pkg.target", "UNBOUND_GLOBAL")
    assert stale_refs(tmp_path, [caller]) == [expected]


def test_stale_refs_in_annotations_and_type_params_are_reported(tmp_path: Path) -> None:
    pkg = tmp_path / FIRST_PARTY / "pkg"
    pkg.mkdir(parents=True)
    (tmp_path / FIRST_PARTY / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "target.py").write_text("class Kept:\n    pass\n", encoding="utf-8")
    caller = tmp_path / FIRST_PARTY / "caller.py"
    caller.write_text(
        "from topdown_agent.pkg import target\n\n"
        "def f[T: target.missing_fn_tparam](\n"
        "    a: target.missing_pos,\n"
        "    /,\n"
        "    b: target.missing_arg,\n"
        "    *args: target.missing_vararg,\n"
        "    c: target.missing_kwonly,\n"
        "    **kwargs: target.missing_kwarg,\n"
        ") -> target.Kept:\n"
        "    return target.Kept()\n\n"
        "def g(x: target.missing_with_param_shadow, target=None):\n"
        "    return target.ignored\n\n"
        "class C[U: target.missing_cls_tparam]:\n"
        "    pass\n\n"
        "type Alias[V: target.missing_alias_tparam] = target.missing_alias_val\n",
        encoding="utf-8",
    )
    mod = f"{FIRST_PARTY}.pkg.target"
    assert stale_refs(tmp_path, [caller]) == [
        StaleRef("topdown_agent/caller.py", 3, mod, "missing_fn_tparam"),
        StaleRef("topdown_agent/caller.py", 4, mod, "missing_pos"),
        StaleRef("topdown_agent/caller.py", 6, mod, "missing_arg"),
        StaleRef("topdown_agent/caller.py", 7, mod, "missing_vararg"),
        StaleRef("topdown_agent/caller.py", 8, mod, "missing_kwonly"),
        StaleRef("topdown_agent/caller.py", 9, mod, "missing_kwarg"),
        StaleRef("topdown_agent/caller.py", 13, mod, "missing_with_param_shadow"),
        StaleRef("topdown_agent/caller.py", 16, mod, "missing_cls_tparam"),
        StaleRef("topdown_agent/caller.py", 19, mod, "missing_alias_tparam"),
        StaleRef("topdown_agent/caller.py", 19, mod, "missing_alias_val"),
    ]


def test_augassign_attribute_target_is_reported_as_stale_read(tmp_path: Path) -> None:
    pkg = tmp_path / FIRST_PARTY / "pkg"
    pkg.mkdir(parents=True)
    (tmp_path / FIRST_PARTY / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "target.py").write_text("count = 0\n", encoding="utf-8")
    caller = tmp_path / FIRST_PARTY / "caller.py"
    caller.write_text(
        "from topdown_agent.pkg import target\n\n"
        "target.count += 1\n"
        "target.missing += 1\n\n"
        "def f(target):\n"
        "    target.ignored += 1\n",
        encoding="utf-8",
    )
    expected = StaleRef("topdown_agent/caller.py", 4, f"{FIRST_PARTY}.pkg.target", "missing")
    assert stale_refs(tmp_path, [caller]) == [expected]


def test_comprehension_target_does_not_shadow_outer_function_refs(tmp_path: Path) -> None:
    pkg = tmp_path / FIRST_PARTY / "pkg"
    pkg.mkdir(parents=True)
    (tmp_path / FIRST_PARTY / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "target.py").write_text("items = [1]\n\ndef kept():\n    return 1\n", encoding="utf-8")
    caller = tmp_path / FIRST_PARTY / "caller.py"
    caller.write_text(
        "from topdown_agent.pkg import target\n\n"
        "def f():\n"
        "    xs = [target.ignored for target in target.items]\n"
        "    ys = [y for target in target.missing_iter]\n"
        "    return target.kept() + target.missing_after + len(xs) + len(ys)\n",
        encoding="utf-8",
    )
    mod = f"{FIRST_PARTY}.pkg.target"
    assert stale_refs(tmp_path, [caller]) == [
        StaleRef("topdown_agent/caller.py", 5, mod, "missing_iter"),
        StaleRef("topdown_agent/caller.py", 6, mod, "missing_after"),
    ]
