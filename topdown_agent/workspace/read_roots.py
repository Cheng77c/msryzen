"""Read roots shared by the filesystem picker, logs, and approval display."""
from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import UUID

from topdown_agent.config import settings as settings_mod
from topdown_agent.config.settings import studio_workspace
from topdown_agent.path_bounds import str_within
from topdown_agent.runtime.state_db import get_thread_store, state_dir

if TYPE_CHECKING:
    from topdown_agent.runtime.demo_presets import DemoConfig

_Setting = Callable[[str], str | None]


async def read_root_sources() -> tuple[Path, dict[str, str], list[Path]]:
    """Return the existing read roots grouped by their source."""
    ts = get_thread_store()
    await ts.initialize()
    workspace = studio_workspace()
    workspaces = await ts.list_workspaces()
    projects = [Path(p["path"]) for p in await ts.list_projects() if p.get("path")]
    return workspace, workspaces, projects


def thread_identity(value: str) -> str:
    """Canonicalize UUID thread identifiers for demo comparisons."""
    try:
        return str(UUID(value))
    except (ValueError, AttributeError, TypeError):
        return value


async def example_ids() -> set[str]:
    """Load the thread identifiers of configured demo examples."""
    from topdown_agent.runtime import demo_presets

    config = await asyncio.to_thread(demo_presets.load_config)
    if config is None:
        raise demo_presets.DemoConfigError("Demo configuration is unavailable")
    return {thread_identity(preset["thread_id"]) for preset in config.presets
            if preset.get("kind") == "example"}

def demo_path_allowed(target: Path, demo_roots: tuple[list[Path], list[Path]]) -> bool:
    """Check an already resolved path against the demo session and shared roots."""
    roots, other_workspaces = demo_roots
    path = str(target)
    return (not any(str_within(str(other), path) or str_within(path, str(other))
                    for other in other_workspaces)
            and any(str_within(str(root), path) for root in roots))


class DemoSessionUnavailable(ValueError):
    """Raised when the demo listing session itself is missing or uninitialized."""


async def demo_read_roots(thread_id: object, setting: _Setting) -> tuple[list[Path], list[Path]]:
    """Use the shared read-root sources, excluding other ordinary sessions."""
    from topdown_agent.runtime import demo_presets

    if not isinstance(thread_id, str) or not thread_id.strip():
        raise DemoSessionUnavailable("session is unavailable")
    thread_id = thread_identity(thread_id)
    examples = await example_ids()
    store = get_thread_store()
    await store.initialize()
    thread = await store.get_thread(thread_id)
    if thread is None:
        raise DemoSessionUnavailable("session is unavailable")
    sources = await read_root_sources()
    config = await asyncio.to_thread(demo_presets.load_config)
    if config is None:
        raise demo_presets.DemoConfigError("demo configuration is unavailable")

    return await asyncio.to_thread(
        _resolved_roots, thread_id, thread.workspace_root, sources, config, examples, setting,
    )


def _private_directories(state: Path, deployment: Path, setting: _Setting) -> list[Path]:
    from topdown_agent.runtime.memory_paths import memory_root

    private = [memory_root().expanduser().resolve(),
               (state / "secrets" / "models").resolve(),
               (state / "config" / "models.yaml").resolve(),
               (Path.home() / ".config" / "tool_service").resolve()]
    if state != deployment:
        private.append(state)
    if templates := setting("TOPDOWN_TEMPLATES_DIR"):
        private.append(Path(templates).expanduser().resolve())
    if env_dir := settings_mod.tool_service_config_env_dir():
        private.append(env_dir)
    return private


def _resolved_roots(
    thread_id: str, own_workspace: str, sources: tuple[Path, dict[str, str], list[Path]],
    config: DemoConfig, examples: set[str], setting: _Setting,
) -> tuple[list[Path], list[Path]]:
    from topdown_agent.runtime import demo_presets

    workspace, workspaces, projects = sources
    resolved = [(thread_identity(tid), Path(path).expanduser().resolve()) for tid, path in workspaces.items() if path]
    private = [path for tid, path in resolved if tid not in examples]
    others = [path for tid, path in resolved if tid not in examples and tid != thread_id]
    deployment = workspace.expanduser().resolve()
    state = state_dir().expanduser().resolve()
    if not (filename := setting("STUDIO_DEMO_PRESETS")):
        raise demo_presets.DemoConfigError("demo configuration is unavailable")
    preset_file = Path(filename).expanduser().resolve()
    protected = [deployment, demo_presets.managed_root(config).resolve(), state,
                 preset_file, Path(__file__).resolve().parents[2],
                 *settings_mod.protected_tool_service_paths()]
    private_dirs = _private_directories(state, deployment, setting)

    candidates = [path for tid, path in resolved if tid in examples]
    candidates.extend(Path(p["workspace"]) for p in config.presets if p.get("workspace"))
    if default := setting("TOPDOWN_BROWSE_DEFAULT"):
        candidates.append(Path(default))
    candidates.extend(p for p in projects
                      if not str_within(str(deployment), str(p.expanduser().resolve()))
                      and not str_within(str(preset_file.parent), str(p.expanduser().resolve())))
    shared_private = private_dirs + private
    roots = []
    for candidate in candidates:
        root = candidate.expanduser().resolve()
        if _safe_root(root, protected, shared_private):
            roots.append(root)
    if own_workspace and _safe_root(own := Path(own_workspace).expanduser().resolve(), protected, private_dirs):
        roots.append(own)
    return roots, others


def _safe_root(root: Path, protected: list[Path], private: list[Path]) -> bool:
    return (not any(str_within(str(root), str(p)) for p in protected)
            and not any(str_within(str(root), str(p)) or str_within(str(p), str(root)) for p in private))
