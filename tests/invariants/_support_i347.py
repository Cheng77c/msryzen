"""Shared stubs for the I3, I4 and I7 invariant modules (T-INV-2).

I3 / I4 run every tool of the registry (`TOOL_SPECS`) through the REAL
`run_tool_process` with the REAL spec; only the program is replaced (`build_command`
returns a one-step python plan), so the judge, the output claim, the failure words and
the exit-code notes are the product's own. Tools are taken from the registry, so a new
tool is picked up by the parametrization with no edit here.
"""
from __future__ import annotations

import contextlib
import dataclasses
import os
import shlex
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import yaml

from topdown_agent.platform_layer import proc
from topdown_agent.service import claiming, packs, runner, toolsandbox
from topdown_agent.service.execution import launch
from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service.stepplan import StepPlan
from topdown_agent.service.stepplan import run as step


def _sandbox_temp_root() -> str | None:
    """Return a resolved writable temp directory outside /dev (excluding /dev/shm)."""
    shm = os.path.realpath("/dev/shm")
    for cand in (tempfile.gettempdir(), "/tmp", "/var/tmp"):
        if not cand or not os.path.isdir(cand) or not os.access(cand, os.W_OK):
            continue
        real = os.path.realpath(cand)
        if real in ("/dev", shm) or real.startswith(("/dev/", shm + os.sep)):
            continue
        return real
    return None


@contextlib.contextmanager
def scratch(prefix: str, *, sandbox_safe: bool = False):
    """A temporary directory removed by exact path afterwards.

    Uses tmpfs (/dev/shm) for fsync-heavy DB fixtures unless ``sandbox_safe=True``,
    which picks a resolved directory outside /dev so bwrap output-root validation accepts it.
    """
    if sandbox_safe:
        root = _sandbox_temp_root()
    else:
        root = "/dev/shm" if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else None
    path = os.path.realpath(tempfile.mkdtemp(prefix=f"inv-{prefix}-", dir=root))
    try:
        yield Path(path)
    finally:
        shutil.rmtree(path, ignore_errors=True)


def tool_names() -> list[str]:
    return sorted(TOOL_SPECS)


def cfg() -> ToolServiceConfig:
    return ToolServiceConfig(heartbeat_interval=0.05, log_flush_interval=0.05, kill_grace_seconds=1.0)


def decls(spec: Any):
    return claiming._decls(spec)


def has_required(spec: Any) -> bool:
    return any(d.required for d in decls(spec)) or bool(getattr(spec, "required_any", ()))


def _instance(pattern: str) -> str:
    """A concrete relative path a glob pattern matches."""
    rel = pattern.replace("*", "x").replace("?", "x")
    assert claiming._hit(rel, pattern), (rel, pattern)
    return rel


def required_files(spec: Any) -> list[str]:
    """One concrete file per required declaration; the first pattern of each `required_any` group."""
    files = [_instance(d.pattern) for d in decls(spec) if d.required]
    files += [_instance(group[0]) for group in (getattr(spec, "required_any", ()) or ())]
    return files


# Content a product may need to pass the checks a few tools run on their own output
# (msconvert: an mzML / mzXML must end with its closing tags; peptideprophet: an
# interact file must hold at least one scored PSM).
PRODUCT_TEXT = ("product\n<peptideprophet_result probability=\"0.99\"/>\n"
                "</indexedmzML>\n</mzML>\n</mzXML>\n")


def writes_code(out: Path, files: list[str], *, text: str = PRODUCT_TEXT) -> str:
    """Python source that writes `files` (relative to `out`) with `text`."""
    return (
        "import os\n"
        f"for rel in {files!r}:\n"
        f"    p = os.path.join({str(out)!r}, rel)\n"
        "    os.makedirs(os.path.dirname(p), exist_ok=True)\n"
        f"    open(p, 'w').write({text!r})\n"
    )


def sh_writes(out: Path, files: list[str], *, text: str = PRODUCT_TEXT) -> str:
    """POSIX shell snippet that writes `files` (relative to `out`) with `text`."""
    lines: list[str] = []
    dirs = sorted({str((out / rel).parent) for rel in files})
    if dirs:
        lines.append("mkdir -p " + " ".join(shlex.quote(d) for d in dirs))
    for rel in files:
        dest = shlex.quote(str(out / rel))
        lines.append(f"printf %s {shlex.quote(text)} > {dest}" if text else f": > {dest}")
    return "\n".join(lines) + "\n"


def stub_spec(spec: Any, code: str):
    """The real spec whose program is replaced by `python -c code`."""
    plan = StepPlan((step([sys.executable, "-c", code]),))
    return dataclasses.replace(spec, build_command=lambda params, inputs, out: plan)


def sh_spec(spec: Any, argv: list[str]):
    """The real spec whose program is replaced by a lightweight POSIX command."""
    plan = StepPlan((step(argv),))
    return dataclasses.replace(spec, build_command=lambda params, inputs, out: plan)


def no_sandbox(monkeypatch) -> None:
    """Toolpack and wrapper tools would start under bwrap with a binary that is not there;
    the stub is not the tool, so the sandbox choice is irrelevant to the verdict."""
    monkeypatch.setattr(toolsandbox, "should_sandbox", lambda spec: (False, "invariant stub"))
    monkeypatch.setattr(toolsandbox, "script_sandbox_status", lambda: (False, "invariant stub"))


def synthetic_wrapper_spec(root: Path, *, tool_id: str = "synthetic-wrapper") -> Any:
    """Build and load a synthetic builtin ``run.form: wrapper`` ToolSpec under ``root``."""
    packs_root = root / "packs"
    suite_id = f"{tool_id}-suite"
    suite_dir = packs_root / suite_id / "1.0.0"
    tool_dir = suite_dir / "tools" / tool_id
    (tool_dir / "scripts").mkdir(parents=True, exist_ok=True)
    suite_doc = {
        "pack_schema": 1,
        "id": suite_id,
        "version": "1.0.0",
        "pack_rev": 1,
        "license": {"spdx": "MIT", "redistributable": True},
        "platforms": {"linux-64": {"source": "link"}, "win-64": {"source": "link"}},
        "requires_types": ["_formats>=1"],
    }
    meta_doc = {
        "id": tool_id,
        "label": "Synthetic Wrapper",
        "summary": "Synthetic wrapper-form tool for invariant fixture verification",
        "family": ["top-down", "convert"],
        "binary": {"program": "python3"},
        "supported_input_extensions": [".mzML"],
        "inputs": [{"role": "spectra", "type": "mzml", "extensions": [".mzML"]}],
        "outputs": [{"pattern": "out.tsv", "type": "file", "required": True}],
        "params": [
            {"name": "threads", "type": "int", "default": 1, "core": True, "min": 1, "description": "Threads"},
        ],
        "run": {"form": "wrapper", "script": "scripts/run.py"},
    }
    (suite_dir / "suite.yml").write_text(yaml.safe_dump(suite_doc, sort_keys=False), encoding="utf-8")
    (tool_dir / "meta.yml").write_text(yaml.safe_dump(meta_doc, sort_keys=False), encoding="utf-8")
    (tool_dir / "scripts" / "run.py").write_text("print('placeholder')\n", encoding="utf-8")
    loaded = packs.load_suite(suite_dir, origin="builtin", strict=True, platform="linux-64", packs_root=packs_root)
    spec = loaded[tool_id]
    assert toolsandbox.is_wrapper_pack(spec), f"expected wrapper pack for {tool_id}"
    return spec


UNKNOWN_EXIT_MARK = "INV_UNKNOWN_EXIT"      # in the stub's source: the exit code is hidden for this run


class _UnknownExit:
    """Delegates to the real process handle but reports the exit code as unknown."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    async def wait(self, *a: Any, **kw: Any):
        outcome = await self._inner.wait(*a, **kw)
        return dataclasses.replace(outcome, exit_code=None)


def unknown_exit_codes(monkeypatch) -> None:
    """Runs whose stub source carries UNKNOWN_EXIT_MARK get a handle that cannot tell the exit code."""
    real = launch._spawn_step

    async def spawn(argv: Any, *a: Any, **kw: Any):
        handle, reader, cleanup = await real(argv, *a, **kw)
        if any(UNKNOWN_EXIT_MARK in str(x) for x in argv):
            handle = _UnknownExit(handle)
        return handle, reader, cleanup

    monkeypatch.setattr(launch, "_spawn_step", spawn)


async def run(spec: Any, out: Path, code: str, run_id: str = "r1"):
    out.mkdir(parents=True, exist_ok=True)
    return await runner.run_tool_process(
        stub_spec(spec, code), (), out, {"binary_path": "python", "run_id": run_id}, cfg())


async def run_sh(
    spec: Any, out: Path, argv: list[str], *, pre: list[str] | tuple[str, ...] = (), run_id: str = "r1",
    supervised: bool = False,
):
    out.mkdir(parents=True, exist_ok=True)
    for rel in pre:
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        (out / rel).write_text(PRODUCT_TEXT)
    orig = proc._supervised_platform
    if not supervised:
        proc._supervised_platform = lambda: False
    try:
        return await runner.run_tool_process(
            sh_spec(spec, argv), (), out, {"binary_path": argv[0], "run_id": run_id}, cfg())
    finally:
        proc._supervised_platform = orig


# ── I7: graph-document writers ───────────────────────────────────────────────

import copy
import inspect
import re

PANEL = "bottom-up"
TID = "t-i7"
CLOSED_AT = "2026-10-03T08:00:00+00:00"
STORE_WRITE_METHODS = ("save_graph_doc", "save_draft_dag_snapshot",
                       "delete_draft_dag_snapshot", "update_graph_tab", "patch_graph_doc")


def tab(tab_id: str, **extra: Any) -> dict:
    return {"tab_id": tab_id, "panel": PANEL, "title": tab_id, "origin": "user",
            "steps": [{"step_id": "keep", "tool": "msconvert", "params": {}}],
            "edges": [], "positions": {}, "runs": [], "selection": [], **extra}


def doc_of(*tabs: dict, active: str = "tab-A") -> dict:
    return {"schema_version": 3, "active_tab_id": active,
            "panel_active": {"top-down": None, PANEL: active}, "tabs": list(tabs),
            "updated_at": "2026-10-03T00:00:00+00:00"}


def seed_open() -> dict:
    """The user's thread: tab A (active, with an agent_undo to restore) and tab B."""
    a = tab("tab-A", agent_undo={"steps": [], "edges": [], "selection": []})
    return doc_of(a, tab("tab-B"))


def seed_closed() -> dict:
    """B was closed before anyone else wrote."""
    return doc_of(tab("tab-A", agent_undo={"steps": [], "edges": [], "selection": []}),
                  tab("tab-B", closed_at=CLOSED_AT))


async def interfere(store: Any, real_save: Any) -> None:
    """The user, in another window: closes B, opens C and makes it the active tab.
    Written without a version, straight to the store (it is the user's own write)."""
    doc = copy.deepcopy(await store.get_graph_doc(TID))
    for t in doc["tabs"]:
        if t["tab_id"] == "tab-B":
            t["closed_at"] = CLOSED_AT
    doc["tabs"].append(tab("tab-C"))
    doc["active_tab_id"] = "tab-C"
    doc["panel_active"][PANEL] = "tab-C"
    await real_save(TID, doc)


def hook_first_write(store: Any, real_save: Any, interferer: Any) -> None:
    """Run `interferer` once, right before the first graph-document write any entry makes:
    the entry has read the document by then, so what it writes is built on a stale one."""
    state = {"done": False}
    for name in STORE_WRITE_METHODS:
        original = getattr(store, name)

        def wrap(original=original):
            async def wrapped(*a: Any, **kw: Any):
                if not state["done"]:
                    state["done"] = True
                    await interferer()
                return await original(*a, **kw)
            return wrapped
        setattr(store, name, wrap())


def _called_names(src: str) -> set[str]:
    return set(re.findall(r"([A-Za-z_][A-Za-z_0-9]*)\s*\(", src))


def writes_graph_doc(fn: Any, writers: set[str], *, module_globals: dict | None = None,
                     siblings: dict[str, Any] | None = None, depth: int = 2) -> bool:
    """Whether `fn`'s source (and the module-level / same-class functions it calls, `depth` hops)
    names a store method that writes a graph document."""
    try:
        src = inspect.getsource(fn)
    except (OSError, TypeError):
        return False
    if any(re.search(rf"\b{w}\b", src) for w in writers):
        return True
    if depth == 0:
        return False
    g = module_globals if module_globals is not None else getattr(fn, "__globals__", {})
    for name in _called_names(src):
        target = (siblings or {}).get(name) or g.get(name)
        if inspect.isfunction(target) and target is not fn and writes_graph_doc(
                target, writers, module_globals=getattr(target, "__globals__", g),
                siblings=siblings, depth=depth - 1):
            return True
    return False


def api_routes(routes: Any, prefix: str = "") -> list[tuple[str, Any]]:
    """Every APIRoute under `routes` as (full path, route), following included routers
    (FastAPI keeps them lazily in `_IncludedRouter` objects, `app.routes` alone shows none)."""
    out: list[tuple[str, Any]] = []
    for r in routes:
        inner = getattr(r, "original_router", None)
        if inner is not None:
            ctx = getattr(r, "include_context", None)
            out += api_routes(inner.routes, prefix + (getattr(ctx, "prefix", "") or ""))
        elif hasattr(r, "endpoint") and hasattr(r, "methods"):
            out.append((prefix + r.path, r))
    return out
