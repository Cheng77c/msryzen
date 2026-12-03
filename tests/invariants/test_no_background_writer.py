"""L11 §6: no background writer behind a hook.

Injectors and observers registered in ``agent/hooks`` run around a turn, outside the
permission gate: nothing the user approves stands between them and the files they touch.
A model given tools there is a writer nobody asked for, so none may exist.

The scan is an AST walk, not a text search. It starts at every module in ``agent/hooks``
and follows imports (module level and inside functions) into every ``topdown_agent``
subpackage except ``agent`` and ``api``; a module of those two that a hook imports
directly is scanned too, but not followed. In every module reached it reports a call that
builds a tool-using model: ``create_agent``, ``create_react_agent``, ``create_deep_agent``,
``.bind_tools``, or ``get_model`` given ``tools``, also under an imported alias. A call
inside a function that itself implements one of these (a factory, a lazy wrapper) is
plumbing, not a construction site, and is not reported.

Limits, stated: an ``agent``/``api`` module reached only through another module is not
seen (the main model's own wiring in ``agent/graph.py`` sits on that side), a builder
reached through a variable rather than a name is not recognised, and neither is a
sub-agent built without one of these calls.

``PENDING`` lists a file that still holds such a call, with the reason. A new hit turns
the test red, and so does an entry that no longer matches (delete the line).
"""
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PKG = "topdown_agent"
HOOKS = "topdown_agent.agent.hooks"
NOT_FOLLOWED = ("topdown_agent.agent", "topdown_agent.api")
BUILDERS = frozenset({"create_agent", "create_react_agent", "create_deep_agent", "bind_tools"})
FACTORY = "get_model"

#: file (relative to the repository root) -> why it is still here.
PENDING: dict[str, str] = {}


def _module_file(root: Path, name: str) -> Path | None:
    base = root.joinpath(*name.split("."))
    if (base / "__init__.py").is_file():
        return base / "__init__.py"
    if base.with_suffix(".py").is_file():
        return base.with_suffix(".py")
    return None


def _module_name(root: Path, path: Path) -> str:
    parts = list(path.relative_to(root).with_suffix("").parts)
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _imported(root: Path, path: Path, tree: ast.AST) -> set[str]:
    """Every ``topdown_agent`` module (or ``module.name``) this file imports, anywhere in it."""
    me = _module_name(root, path)
    package = me if path.name == "__init__.py" else me.rpartition(".")[0]
    out: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                parts = package.split(".")
                base = parts[: len(parts) - node.level + 1]
                module = ".".join(base + ([node.module] if node.module else []))
            else:
                module = node.module or ""
            out.add(module)
            out.update(f"{module}.{alias.name}" for alias in node.names)
    return {m for m in out if m == PKG or m.startswith(PKG + ".")}


def _aliases(tree: ast.AST) -> dict[str, str]:
    """``{local name: imported name}`` for ``from m import name as local``."""
    return {alias.asname: alias.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
            for alias in node.names if alias.asname}


def _builds_with_tools(call: ast.Call, aliases: dict[str, str]) -> bool:
    func = call.func
    name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
    name = aliases.get(name, name) if isinstance(func, ast.Name) else name
    if name in BUILDERS:
        return True
    return name == FACTORY and any(
        k.arg == "tools" and not (isinstance(k.value, ast.Constant) and k.value.value is None)
        for k in call.keywords)


def _builder_calls(tree: ast.AST) -> list[int]:
    aliases = _aliases(tree)
    plumbing: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in BUILDERS | {FACTORY}:
            plumbing.update(id(n) for n in ast.walk(node))
    return sorted(node.lineno for node in ast.walk(tree)
                  if isinstance(node, ast.Call) and id(node) not in plumbing
                  and _builds_with_tools(node, aliases))


def _followed(name: str) -> bool:
    return name.startswith(HOOKS) or not name.startswith(NOT_FOLLOWED)


def background_builders(root: Path) -> dict[str, list[int]]:
    """``{file: [line, ...]}`` of tool-using model builds reachable from a hook."""
    hooks_dir = root / PKG / "agent" / "hooks"
    todo = [(p, True) for p in sorted(hooks_dir.glob("*.py"))]
    seen: set[Path] = set()
    found: dict[str, list[int]] = {}
    while todo:
        path, follow = todo.pop()
        if path in seen:
            continue
        seen.add(path)
        tree = ast.parse(path.read_text(encoding="utf-8"))
        hits = _builder_calls(tree)
        if hits:
            found[path.relative_to(root).as_posix()] = hits
        if not follow:
            continue
        in_hooks = path.parent == hooks_dir
        for name in _imported(root, path, tree):
            target = _module_file(root, name)
            followed = _followed(name)
            if target is not None and target not in seen and (followed or in_hooks):
                todo.append((target, followed))
    return found


def _tree(tmp_path: Path, files: dict[str, str]) -> Path:
    for rel, text in {"topdown_agent/__init__.py": "", "topdown_agent/agent/__init__.py": "",
                      "topdown_agent/agent/hooks/__init__.py": "",
                      "topdown_agent/runtime/__init__.py": "", **files}.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return tmp_path


ADVERSARIAL = {
    "builds in the hook": {
        "topdown_agent/agent/hooks/review.py":
            "from langchain.agents import create_agent\n"
            "async def observe(ctx):\n    create_agent(ctx.bg_model, [], system_prompt='')\n",
    },
    "binds tools two modules away": {
        "topdown_agent/agent/hooks/review.py":
            "from topdown_agent.runtime import review\n"
            "async def observe(ctx):\n    await review.maybe_spawn(ctx)\n",
        "topdown_agent/runtime/review/__init__.py": "from .nudge import maybe_spawn\n",
        "topdown_agent/runtime/review/nudge.py":
            "async def maybe_spawn(ctx):\n    from .subagent import run\n    await run(ctx)\n",
        "topdown_agent/runtime/review/subagent.py":
            "async def run(ctx):\n    chain = ctx.bg_model.bind_tools(TOOLS)\n",
    },
    "imports inside the function": {
        "topdown_agent/agent/hooks/review.py":
            "async def observe(ctx):\n"
            "    from topdown_agent.runtime.writer import spawn\n    await spawn(ctx)\n",
        "topdown_agent/runtime/writer.py":
            "from langgraph.prebuilt import create_react_agent\n"
            "async def spawn(ctx):\n    create_react_agent(ctx.bg_model, tools=[])\n",
    },
    "relative import from the hooks package": {
        "topdown_agent/agent/hooks/review.py":
            "from . import _spawn\nasync def observe(ctx):\n    await _spawn.go(ctx)\n",
        "topdown_agent/agent/hooks/_spawn.py":
            "async def go(ctx):\n    ctx.bg_model.bind_tools([])\n",
    },
    "a model factory given tools": {
        "topdown_agent/agent/hooks/review.py":
            "from topdown_agent.models import get_model\n"
            "async def observe(ctx):\n    await get_model('aux', tools=TOOLS).ainvoke([])\n",
        "topdown_agent/models/__init__.py": "def get_model(role, *, tools=None):\n    return role\n",
    },
    "an aliased builder": {
        "topdown_agent/agent/hooks/review.py":
            "from langchain.agents import create_agent as make\n"
            "from topdown_agent.models import get_model as gm\n"
            "async def observe(ctx):\n    make(gm('aux'), [])\n",
        "topdown_agent/models/__init__.py": "def get_model(role, *, tools=None):\n    return role\n",
    },
    "hooks to runtime to another package": {
        "topdown_agent/agent/hooks/review.py":
            "from topdown_agent.runtime import review\n"
            "async def observe(ctx):\n    await review.go(ctx)\n",
        "topdown_agent/runtime/review.py":
            "from topdown_agent.service.reviewer import spawn\n"
            "async def go(ctx):\n    await spawn(ctx)\n",
        "topdown_agent/service/__init__.py": "",
        "topdown_agent/service/reviewer.py":
            "from topdown_agent import models\n"
            "async def spawn(ctx):\n    models.get_model('aux', tools=TOOLS)\n",
        "topdown_agent/models/__init__.py": "def get_model(role, *, tools=None):\n    return role\n",
    },
}

INNOCENT = {
    "a title from the cheap model": {
        "topdown_agent/agent/hooks/title.py":
            "async def observe(ctx):\n    await ctx.bg_model.ainvoke([])\n",
    },
    "a model factory without tools": {
        "topdown_agent/agent/hooks/title.py":
            "from topdown_agent.models import get_model\n"
            "async def observe(ctx):\n    get_model('aux'); get_model('aux', tools=None)\n",
        "topdown_agent/models/__init__.py": "def get_model(role, *, tools=None):\n    return role\n",
    },
    "a builder no hook reaches": {
        "topdown_agent/agent/hooks/title.py": "async def observe(ctx):\n    return None\n",
        "topdown_agent/runtime/elsewhere.py": "def f(m):\n    return m.bind_tools([])\n",
    },
}


def test_the_scan_finds_every_way_of_hiding_a_writer(tmp_path: Path) -> None:
    missed = [name for i, (name, files) in enumerate(ADVERSARIAL.items())
              if not background_builders(_tree(tmp_path / f"a{i}", files))]
    assert missed == [], f"the scan does not see: {missed}"


def test_the_scan_leaves_tool_free_hooks_alone(tmp_path: Path) -> None:
    flagged = {name: background_builders(_tree(tmp_path / f"i{i}", files))
               for i, (name, files) in enumerate(INNOCENT.items())}
    assert {k: v for k, v in flagged.items() if v} == {}


def test_no_hook_reaches_a_tool_using_model() -> None:
    found = background_builders(ROOT)
    new = {f: lines for f, lines in found.items() if f not in PENDING}
    assert new == {}, (
        "a hook reaches a model given tools (a background writer outside the permission "
        f"gate, L11 §6): {new}")


def test_every_pending_entry_is_still_needed() -> None:
    found = background_builders(ROOT)
    stale = sorted(f for f in PENDING if f not in found)
    assert stale == [], f"no longer reached from a hook, delete from PENDING: {stale}"
