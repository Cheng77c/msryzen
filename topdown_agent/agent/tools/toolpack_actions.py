"""link, scaffold, verify and remove (05-tool-packs §6.3).

link and remove change what the platform runs, so the approval card shows the full
path and sha256 first (D8-5); scaffold writes only the workspace draft folder and
verify only reads or runs the pack in the tool sandbox.
"""
from __future__ import annotations

import asyncio
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from langchain_core.runnables import RunnableConfig

from topdown_agent import path_bounds
from topdown_agent.agent.tools._shared import _make_envelope, error_envelope, own_message
from topdown_agent.agent.tools.file_ops import _resolve_workspace
from topdown_agent.agent.tools.toolpack_catalog import (
    ResolvedPack,
    find_help_snapshot,
    resolve_pack_target,
    tools_root,
)
from topdown_agent.agent.tools.toolpack_link import LinkError, ProgramFile, link_tools_sync, validate_program_file
from topdown_agent.service import (
    beneath_io,
    bounded_walk,
    pack_verification,
    tool_settings,
    tool_status,
    toolpacks,
    user_packs,
)
from topdown_agent.service.packs import loader as pack_loader
from topdown_agent.service.specs import TOOL_SPECS

_SAFE_ID_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
_SAFE_VER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]{0,63}$")
_TODO = "TODO(subagent):"
#: Set only by the integrate_tool sub-agent run (never from model arguments): the suite whose draft
#: folder that run created empty before it started, so scaffold may fill exactly that folder.
SUBAGENT_DRAFT_KEY = "integrate_draft_suite"
_NEXT_CATALOG = "Call register_toolpack(action='catalog') to list registered packs."


async def _registry_root(adapter: Any, config: RunnableConfig | None) -> tuple[Any, Path | None]:
    from topdown_agent.agent.tools import toolpack

    ws = await _resolve_workspace(adapter, config)
    return ws, await asyncio.to_thread(toolpack._session_registry, config, Path(ws.root))


@dataclass(frozen=True, slots=True)
class LinkTarget:
    """What a link would record: the tools and the program, both checked."""

    pack: ResolvedPack
    specs: tuple[Any, ...]
    program: ProgramFile
    root: Path | None


async def prepare_link(adapter: Any, config: RunnableConfig | None, args: Any) -> LinkTarget | dict[str, Any]:
    """Check a link request without running the program (shared with the approval card)."""
    if not (args.suite or args.tool) or not args.program_path:
        return error_envelope("INVALID_ARGS", "link needs suite or tool, and program_path.",
                              "Pass tool='<tool id>' and program_path='<absolute path of the program>'.",
                              field="program_path")
    try:
        program = await bounded_walk.to_thread(validate_program_file, args.program_path)
        ws, root = await _registry_root(adapter, config)
    except (LinkError, ValueError) as exc:
        return error_envelope(getattr(exc, "code", "PATH_OUT_OF_SCOPE"), own_message(exc),
                              "Name the real program file by its absolute path, without links or '..'.",
                              field="program_path")
    pack = await bounded_walk.to_thread(resolve_pack_target, Path(ws.root), suite=args.suite, tool=args.tool,
                                        version=args.version)
    if pack is None:
        return error_envelope("TOOLPACK_NOT_FOUND", f"No registered pack matches {(args.tool or args.suite)!r}.",
                              _NEXT_CATALOG, field="suite")
    return LinkTarget(pack, pack.tool_specs, program, root)


async def action_link(adapter: Any, config: RunnableConfig | None, args: Any) -> dict[str, Any]:
    """Record the approved program for the pack's tools after the declared version check."""
    target = await prepare_link(adapter, config, args)
    if isinstance(target, dict):
        return target
    try:
        pairs = [(spec, target.program) for spec in target.specs]
        linked = await bounded_walk.to_thread(link_tools_sync, pairs, root=target.root,
                                              service=getattr(adapter, "_svc", None))
    except LinkError as exc:
        return error_envelope(exc.code, own_message(exc),
                              exc.next_step or "Confirm the program matches this pack, then retry.",
                              field="program_path", data={"path": str(target.program.path),
                                                          "sha256": target.program.sha256})
    return _make_envelope(
        ok=True, kind="toolpack_linked",
        message=f"Linked {', '.join(t.tool for t in linked)} to {target.program.path}.",
        data={"suite_id": target.pack.suite_id, "version": target.pack.version, "sha256": target.program.sha256,
              "tools": [{"tool": t.tool, "path": t.path, "version": t.version, "trust_state": t.trust_state}
                        for t in linked]},
    )


def _scaffold_docs(suite_id: str, version: str, program: str) -> dict[str, Any]:
    suite = {"pack_schema": 1, "id": suite_id, "version": version, "pack_rev": 1,
             "license": {"spdx": "proprietary", "redistributable": False},
             "platforms": {pack_loader.host_platform(): {"source": "link"}},
             "probe": {"files": [Path(program).name]}}
    meta = {"id": suite_id, "label": suite_id, "summary": f"{_TODO} say what {suite_id} does",
            "family": ["utility"], "binary": {"program": program},
            "supported_input_extensions": [".txt"],
            "inputs": [{"role": "input", "extensions": [".txt"], "required": True}],
            "outputs": [{"pattern": "*", "required": True}],
            "params": [{"name": "threads", "type": "int", "default": 1, "min": 1, "core": True,
                        "description": f"{_TODO} describe this parameter"}],
            "run": {"kind": "steps", "steps": {"inputs": {"input": {"suffixes": [".txt"], "required": True}},
                                               "steps": [{"args": ["binary", "input:input", "output_dir"]}]}}}
    return {"suite.yml": suite, f"tools/{suite_id}/meta.yml": meta}


def _write_scaffold(ws_root: Path, suite_id: str, version: str, program: str, *, own_empty: bool) -> dict[str, Any]:
    root = Path(os.path.realpath(ws_root))
    draft = f"{toolpacks.WORKSPACE_SUBDIR}/{suite_id}"
    target = root / draft
    if path_bounds.is_link_or_junction(target) or (
            target.exists() and not (own_empty and target.is_dir() and not any(target.iterdir()))):
        raise FileExistsError(f"{draft} already exists; edit that draft instead")
    files = {f"{draft}/{version}/{rel}": yaml.safe_dump(doc, sort_keys=False, allow_unicode=True)
             for rel, doc in _scaffold_docs(suite_id, version, program).items()}
    files[f"{draft}/{version}/skills/{suite_id}/SKILL.md"] = f"# {suite_id}\n\n{_TODO} when to use it.\n"
    with beneath_io.anchor_scope(root):
        for rel, text in files.items():
            beneath_io.write_text_atomic(root, rel, text, mode=0o644, mkdir_parents=True)
    return {"suite_id": suite_id, "version": version, "draft_path": draft, "files": sorted(files),
            "to_confirm": ["license", "family", "inputs", "outputs", "params", "run", "summary", "SKILL.md"]}


async def action_scaffold(adapter: Any, config: RunnableConfig | None, args: Any) -> dict[str, Any]:
    """Draft skeleton under .msryzen/toolpacks/<suite>; every guessed field is marked to confirm."""
    suite_id, version = (args.suite or "").strip(), (args.version or "0.1.0").strip()
    if not _SAFE_ID_RE.match(suite_id) or not _SAFE_VER_RE.match(version) or ".." in version or suite_id in TOOL_SPECS:
        return error_envelope("INVALID_ARGS", f"scaffold needs a new lowercase suite id and a version "
                              f"(got {suite_id!r}, {version!r}).", "Pass suite='my-tool', version='1.0'.",
                              field="suite")
    ws = await _resolve_workspace(adapter, config)
    program = (args.program_path or suite_id).strip()
    own_empty = ((config or {}).get("configurable") or {}).get(SUBAGENT_DRAFT_KEY) == suite_id
    try:
        data = await bounded_walk.to_thread(_write_scaffold, Path(ws.root), suite_id, version, program,
                                            own_empty=own_empty)
    except FileExistsError as exc:
        return error_envelope("TOOLPACK_DRAFT_EXISTS", str(exc), "Edit the existing draft.", field="suite")
    except (OSError, beneath_io.BeneathPathError) as exc:
        return error_envelope("PATH_OUT_OF_SCOPE", own_message(exc), "Tell the user the draft folder is unusable.")
    return _make_envelope(ok=True, kind="toolpack_scaffolded", data=data,
                          message=f"Drafted {data['draft_path']}; every {_TODO} and guessed field needs "
                                  f"confirming before check and register.")


def _verify_installed(ws_root: Path, service: Any | None, args: Any) -> dict[str, Any] | None:
    pack = resolve_pack_target(ws_root, suite=args.suite, tool=args.tool, version=args.version)
    if pack is None:
        return None
    digest = pack_verification.digest_tree(pack.suite_dir) if pack.suite_dir is not None else None
    states = ({s.name: tool_status.status(s, service).state for s in pack.tool_specs}
              if callable(getattr(service, "locate", None)) else {})
    snapshots = {s.name: find_help_snapshot(pack, s.name) for s in pack.tool_specs}
    return {"suite_id": pack.suite_id, "version": pack.version, "pack_key": pack.pack_key, "origin": pack.origin,
            "sha256": digest, "states": states,
            "help_snapshots": {n: {"present": t is not None, "sha256": h, "path": p}
                               for n, (t, h, p) in snapshots.items()}}


async def action_verify(adapter: Any, config: RunnableConfig | None, args: Any) -> dict[str, Any]:
    """A draft: the full check (validation and sandboxed example run). A registered pack:
    its digest, per-tool state and stored --help snapshots."""
    from topdown_agent.agent.tools import toolpack_check

    if args.path.strip():
        return await toolpack_check.check_toolpack(adapter, config, args.path)
    if not (args.suite or args.tool):
        return error_envelope("INVALID_ARGS", "verify needs path (a draft) or suite/tool (a registered pack).",
                              "Pass path='.msryzen/toolpacks/<name>' or suite='<suite id>'.", field="path")
    ws = await _resolve_workspace(adapter, config)
    data = await bounded_walk.to_thread(_verify_installed, Path(ws.root), getattr(adapter, "_svc", None), args)
    if data is None:
        return error_envelope("TOOLPACK_NOT_FOUND", f"No registered pack matches {(args.suite or args.tool)!r}.",
                              _NEXT_CATALOG, field="suite")
    return _make_envelope(ok=True, kind="toolpack_verified", data=data,
                          message=f"{data['suite_id']}@{data['version']}: digest and states read.")


@dataclass(frozen=True, slots=True)
class RemoveTarget:
    """A user or session pack version that may be removed (never a built-in one)."""

    suite_id: str
    version: str
    tool_names: tuple[str, ...]
    installed_dir: Path
    acquired_dir: Path | None
    root: Path | None
    sha256: str


def _builtin_refusal(key: str) -> dict[str, Any]:
    return error_envelope("TOOLPACK_BUILTIN_READ_ONLY", f"Built-in pack {key!r} cannot be removed.",
                          "Only packs the user registered can be removed; the user can switch a built-in "
                          "tool off in settings.", field="suite")


def _remove_target_sync(ws_root: Path, root: Path | None, args: Any) -> RemoveTarget | dict[str, Any]:
    key = (args.suite or args.tool or "").strip()
    pack = resolve_pack_target(ws_root, suite=args.suite, tool=args.tool, version=args.version)
    if key in TOOL_SPECS or (pack is not None and (pack.origin == "builtin"
                                                   or any(s.name in TOOL_SPECS for s in pack.tool_specs))):
        return _builtin_refusal(key)
    packs_dir = tool_settings.user_packs_dir(root)
    installed = pack.suite_dir if pack is not None else None
    if installed is None or path_bounds.is_link_or_junction(installed) \
            or not path_bounds.is_within_nofollow(packs_dir, installed):
        return error_envelope("TOOLPACK_NOT_FOUND", f"No removable user pack matches {key!r}.", _NEXT_CATALOG,
                              field="suite")
    acquired = None if _used_elsewhere(ws_root, root, pack.suite_id, pack.version, installed) \
        else _acquired_dir(pack.suite_id, pack.version)
    return RemoveTarget(pack.suite_id, pack.version, tuple(s.name for s in pack.tool_specs), installed,
                        acquired, root, pack_verification.digest_tree(installed) or "")


def _acquired_dir(suite_id: str, version: str) -> Path | None:
    """The program acquired for suite@version, when every component beneath the tools root is a real dir."""
    acq_root = tools_root()
    if acq_root is None:
        return None
    try:
        rel = "/".join(beneath_io.split_rel(f"{suite_id}/{version}"))
        os.close(beneath_io.open_dir(acq_root, rel))
    except (OSError, beneath_io.BeneathPathError):
        return None
    return acq_root / rel


def _used_elsewhere(ws_root: Path, root: Path | None, suite_id: str, version: str, installed: Path) -> bool:
    """True when a pack of the same suite@version in another scope still relies on the acquired program."""
    scopes = {tool_settings.user_packs_dir(None),
              tool_settings.user_packs_dir(ws_root.resolve() / tool_settings.REGISTRY_DIRNAME)}
    if root is not None:
        scopes.add(tool_settings.user_packs_dir(root))
    mine = os.path.realpath(installed)
    return any(os.path.realpath(other) != mine and (other / "suite.yml").is_file()
               for other in (packs / suite_id / version for packs in scopes))


async def check_remove_target(adapter: Any, config: RunnableConfig | None, args: Any) -> RemoveTarget | dict:
    """A removable target that no active run uses, or the refusal."""
    from topdown_agent.agent.tools import toolpack

    if not (args.suite or args.tool):
        return error_envelope("INVALID_ARGS", "remove needs suite or tool.", "Pass suite='<suite id>'.",
                              field="suite")
    try:
        ws, root = await _registry_root(adapter, config)
    except ValueError as exc:
        return error_envelope("PATH_OUT_OF_SCOPE", own_message(exc), "Tell the user the registry is unavailable.")
    target = await bounded_walk.to_thread(_remove_target_sync, Path(ws.root), root, args)
    if isinstance(target, dict):
        return target
    for name in target.tool_names:
        if (in_use := await toolpack._active_run_error(adapter, config, name, root)) is not None:
            return in_use
    return target


async def action_remove(adapter: Any, config: RunnableConfig | None, args: Any) -> dict[str, Any]:
    """Delete the approved user pack version and the program acquired for it."""
    target = await check_remove_target(adapter, config, args)
    if isinstance(target, dict):
        return target
    await asyncio.to_thread(user_packs.remove, target.tool_names[0], root=target.root,
                            target_dir=target.installed_dir)
    if target.acquired_dir is not None and (acq_root := tools_root()) is not None:
        await asyncio.to_thread(path_bounds.safe_rmtree, target.acquired_dir, [acq_root])
    tool_status.invalidate()
    return _make_envelope(
        ok=True, kind="toolpack_removed",
        message=f"Removed {target.suite_id}@{target.version}; runs that used it stay readable.",
        data={"suite_id": target.suite_id, "version": target.version, "tools": list(target.tool_names),
              "path": str(target.installed_dir), "sha256": target.sha256,
              "acquired_removed": target.acquired_dir is not None},
    )
