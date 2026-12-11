"""Input staging (including ``place: real``) and cleanup stage for tool execution."""
from __future__ import annotations

import errno
import os
import re
import shutil
import stat
import uuid
from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from topdown_agent.path_bounds import is_within_nofollow
from topdown_agent.workspace.names import name_key

from .. import beneath_io, bounded_walk, sandbox, staging, toolsandbox_mounts
from ..models import ToolResult
from . import results
from .context import RunContext, _inventory_thread
from .staging_io import (
    _COPY_CHUNK_BYTES,
    StagedNameClash,
    StagingCancelled,
    _alias_anchor_for,
    _cancelled,
    _drop_stale,
    _find_existing,
    _prepare_inputs,
    _same_file,
    _staged_copies_changed,
    _staging_name,
)
from .staging_io import (
    _clean_staged as _clean_staged,
)


@dataclass(frozen=True, slots=True)
class _RealSource:
    src: Path
    real_src: Path
    fd: int
    st: os.stat_result


@dataclass(frozen=True, slots=True)
class _RealDest:
    output_root: Path
    target: Path
    parent_fd: int
    leaf: str


@dataclass(frozen=True, slots=True)
class _ParamStageItem:
    param_name: str
    is_list: bool
    entries: tuple[tuple[Path, str | None], ...]


@dataclass(frozen=True, slots=True)
class _ParamStageHooks:
    claim: Callable[[str, Path], None]
    record: Callable[[Path, Path, str], None]
    staged_by_key: dict[str, Path]
    cancel: Any
    ledger: Any


def _open_real_source(src: Path) -> _RealSource:
    try:
        real_src = Path(os.path.realpath(src, strict=True))
        lstat = os.lstat(real_src)
    except FileNotFoundError as exc:
        raise staging.RemovalRefused(
            f"real staging failed for {src.name!r}: source does not exist ({src})",
        ) from exc
    if stat.S_ISDIR(lstat.st_mode):
        return _RealSource(src=src, real_src=real_src, fd=-1, st=lstat)
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_BINARY", 0)
    )
    src_fd = os.open(os.fspath(real_src), flags)
    try:
        st = os.fstat(src_fd)
    except BaseException:
        os.close(src_fd)
        raise
    if not stat.S_ISREG(st.st_mode):
        os.close(src_fd)
        raise staging.RemovalRefused(
            f"real staging refused for {src.name!r}: source is not a regular file or directory ({src})",
        )
    return _RealSource(src=src, real_src=real_src, fd=src_fd, st=st)


def _write_chunks_to_fd(src_fd: int, dst_fd: int, *, src_name: str, cancel: Any) -> None:
    os.lseek(src_fd, 0, os.SEEK_SET)
    while chunk := os.read(src_fd, _COPY_CHUNK_BYTES):
        if _cancelled(cancel):
            raise StagingCancelled(f"cancelled while copying {src_name}")
        view, written = memoryview(chunk), 0
        while written < len(view):
            written += os.write(dst_fd, view[written:])


def _copy_real_into_dir_fd(source: _RealSource, dest: _RealDest, cancel: Any) -> None:
    tmp_name = f".real-{uuid.uuid4().hex[:12]}.tmp"
    out_fd = beneath_io.open_file(dest.parent_fd, tmp_name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    tmp_path = dest.target.with_name(tmp_name)
    tmp_ledger = staging.manifest_of(dest.output_root, tmp_path, kind="copy")
    try:
        _write_chunks_to_fd(source.fd, out_fd, src_name=source.src.name, cancel=cancel)
        _apply_fd_stat(out_fd, source.st)
    except BaseException as exc:
        os.close(out_fd)
        staging.discard(tmp_path, exc, root=dest.output_root, sources=(source.src,), manifest=tmp_ledger)
        raise
    os.close(out_fd)
    try:
        staging.remove_staged(
            dest.target, output_root=dest.output_root, sources=(source.src,),
            manifest={}, replace_with=tmp_path, replacement_kind="copy",
        )
    except BaseException as exc:
        staging.discard(tmp_path, exc, root=dest.output_root, sources=(source.src,), manifest=tmp_ledger)
        raise
    staging.note_method("copy")


def _place_real_regular_file(source: _RealSource, dest: _RealDest, cancel: Any) -> str:
    """Place an independent real file via ``clone -> copy`` (never hardlink or symlink, preserving I01)."""
    if not _cancelled(cancel) and staging.clone_into_dir_fd(
        source.fd, dest.parent_fd, dest.target,
        src_st=source.st, output_root=dest.output_root, src_path=source.src,
    ):
        return "cow"
    staging.check_space([source.real_src], dest.target.parent)
    try:
        _copy_real_into_dir_fd(source, dest, cancel)
    except StagingCancelled:
        raise
    except (OSError, shutil.Error) as exc:
        cause = exc.__cause__ if isinstance(exc, staging.RemovalRefused) and isinstance(exc.__cause__, OSError) else exc
        if staging.is_out_of_space(cause):
            raise staging.StagingNoSpace(
                f"real staging failed for {source.src.name!r} into {dest.output_root}: "
                f"out of disk space while copying ({cause}); free disk space or use a larger volume",
            ) from exc
        err_no = cause.errno if isinstance(cause, OSError) and cause.errno is not None else errno.EIO
        raise OSError(
            err_no,
            f"real staging failed for {source.src.name!r} into {dest.output_root} (copy failed: {cause}); "
            "free disk space or place input and output on the same volume",
        ) from exc
    return "copy"


def _apply_fd_stat(out_fd: int, src_st: os.stat_result) -> None:
    with suppress(OSError, AttributeError):
        os.fchmod(out_fd, stat.S_IMODE(src_st.st_mode) | stat.S_IWUSR)
    if os.utime in os.supports_fd:
        with suppress(OSError):
            os.utime(out_fd, ns=(src_st.st_atime_ns, src_st.st_mtime_ns))


def _copy_child_file_into_fd(
    src_file: Path, dst_dir_fd: int, child_target: Path, *, dest: _RealDest, src_root_path: Path, cancel: Any,
) -> None:
    child = _open_real_source(src_file)
    try:
        if child.fd < 0:
            raise staging.RemovalRefused(f"real staging refused for {src_file.name!r}: expected regular file")
        if not _cancelled(cancel) and staging.clone_into_dir_fd(
            child.fd, dst_dir_fd, child_target,
            src_st=child.st, output_root=dest.output_root, src_path=src_root_path,
        ):
            return
        out_fd = beneath_io.open_file(dst_dir_fd, child_target.name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            _write_chunks_to_fd(child.fd, out_fd, src_name=src_file.name, cancel=cancel)
            _apply_fd_stat(out_fd, child.st)
        finally:
            os.close(out_fd)
    finally:
        if child.fd >= 0:
            os.close(child.fd)


def _walk_copy_dir_fd(source: _RealSource, dest: _RealDest, root_dst_fd: int, cancel: Any) -> None:
    dir_fds: dict[str, int] = {".": root_dst_fd}
    try:
        for dp, subdirs, files in bounded_walk.walk(source.real_src, followlinks=True):
            rel = os.path.relpath(dp, source.real_src).replace(os.sep, "/")
            cur_fd = dir_fds[rel]
            cur_path = dest.target if rel == "." else dest.target / rel
            for sub in subdirs:
                sub_rel = sub if rel == "." else f"{rel}/{sub}"
                beneath_io.mkdir_child(cur_fd, sub)
                dir_fds[sub_rel] = beneath_io.open_dir(cur_fd, sub)
            for fname in files:
                _copy_child_file_into_fd(
                    Path(dp) / fname, cur_fd, cur_path / fname,
                    dest=dest, src_root_path=source.src, cancel=cancel,
                )
    finally:
        for key, fd in dir_fds.items():
            if key != ".":
                os.close(fd)


def _copy_real_dir_into_parent_fd(source: _RealSource, dest: _RealDest, cancel: Any) -> None:
    """Copy a directory input anchored on pinned ``dest.parent_fd`` without path-based mkdir/copytree."""
    staging.check_space([source.real_src], dest.target.parent)
    beneath_io.mkdir_child(dest.parent_fd, dest.leaf)
    ledger = staging.manifest_of(dest.output_root, dest.target)
    root_dst_fd = -1
    try:
        root_dst_fd = beneath_io.open_dir(dest.parent_fd, dest.leaf)
        _walk_copy_dir_fd(source, dest, root_dst_fd, cancel)
    except BaseException as exc:
        if root_dst_fd >= 0:
            os.close(root_dst_fd)
            root_dst_fd = -1
        staging.discard(dest.target, exc, root=dest.output_root, sources=(source.src,), manifest=ledger)
        if staging.is_out_of_space(exc):
            raise staging.StagingNoSpace(
                f"real staging failed for {source.src.name!r} into {dest.output_root}: "
                f"out of disk space while copying directory ({exc}); free disk space and retry",
            ) from exc
        raise
    finally:
        if root_dst_fd >= 0:
            os.close(root_dst_fd)
    staging.note_method("copy")


def _check_existing_real_target(src: Path, dest: _RealDest, ledger: Any) -> Path | None:
    try:
        leaf_st = beneath_io.stat_entry(dest.parent_fd, dest.leaf, follow=False)
    except FileNotFoundError:
        leaf_st = None
    if leaf_st is not None and (stat.S_ISLNK(leaf_st.st_mode) or staging._link(dest.target)):
        raise staging.RemovalRefused(
            f"real staging refused for {dest.leaf!r}: destination {dest.target} is a pre-existing symlink; "
            "remove it or use a clean output directory",
        )
    existing = _find_existing(dest.target)
    if existing is None:
        return None
    if staging._link(existing):
        raise staging.RemovalRefused(
            f"real staging refused for {dest.leaf!r}: destination {existing} is a pre-existing symlink; "
            "remove it or use a clean output directory",
        )
    if staging.is_source_itself(src, existing):
        return existing
    _drop_stale(src, dest.output_root, existing, ledger)
    return None


def _open_real_dest(src: Path, output_root: Path, name: str | None, *, allow_private: bool = False) -> _RealDest:
    eff_name = name if allow_private and name else _staging_name(src, name)
    target = output_root / eff_name
    try:
        rel = beneath_io.rel_from_path(output_root, target, allow_root=False)
        parts = beneath_io.split_rel(rel)
    except beneath_io.BeneathPathError as exc:
        raise staging.RemovalRefused(
            f"real staging refused for {src.name!r}: target {target} escapes {output_root} ({exc})",
        ) from exc
    if (reserved := staging.reserved_output_dir(parts, allow_staging_inputs=allow_private)) is not None:
        raise staging.RemovalRefused(
            f"real staging refused for {src.name!r}: target {target} enters platform-reserved directory {reserved!r}",
        )
    parent_rel = "/".join(parts[:-1]) if len(parts) > 1 else "."
    leaf = parts[-1]
    alias_out = _alias_anchor_for(output_root)
    try:
        parent_fd = beneath_io.open_dir(
            alias_out or output_root, parent_rel, mkdir_parents=parent_rel != ".", anchor=alias_out,
        )
    except beneath_io.BeneathPathError as exc:
        raise staging.RemovalRefused(
            f"real staging refused for {leaf!r}: pre-existing symlink or unsafe directory under {output_root} "
            f"({exc}); remove the symlink or use a clean output directory",
        ) from exc
    return _RealDest(output_root=output_root, target=target, parent_fd=parent_fd, leaf=leaf)


def stage_real_input(
    src: Path,
    output_root: Path,
    *,
    name: str | None = None,
    name_kind: str = "default",
    cancel: Any = None,
    ledger: Any = None,
) -> tuple[Path, str]:
    """Stage *src* under *output_root* as an independent real file (clone -> copy) via ``beneath_io``."""
    if name_kind == "staged_as" and name is not None:
        from ..declarative import check_output_name

        check_output_name(name, "staged_as")
    dest = _open_real_dest(src, output_root, name, allow_private=name_kind == "private")
    source: _RealSource | None = None
    try:
        in_place = _check_existing_real_target(src, dest, ledger)
        if in_place is not None:
            return in_place, "in_place"
        source = _open_real_source(src)
        if source.fd < 0:
            _copy_real_dir_into_parent_fd(source, dest, cancel)
            return dest.target, "copy"
        kind = _place_real_regular_file(source, dest, cancel)
        out_st = beneath_io.stat_entry(dest.parent_fd, dest.leaf, follow=False)
        if stat.S_ISLNK(out_st.st_mode):
            raise staging.RemovalRefused(
                f"real staging failed for {dest.leaf!r}: staged target is unexpectedly a symlink",
            )
        return dest.target, kind
    finally:
        if source is not None and source.fd >= 0:
            os.close(source.fd)
        os.close(dest.parent_fd)


def _resolve_param_path(raw: Any, param_name: str, workspace_root: str | Path | None) -> Path:
    if not isinstance(raw, (str, Path)):
        raise staging.RemovalRefused(
            f"real staging refused for param {param_name!r}: expected path string, got {type(raw).__name__}",
        )
    text = str(raw).strip()
    if "\x00" in text or ".." in re.split(r"[\\/]", text):
        raise staging.RemovalRefused(
            f"real staging refused for param {param_name!r}: path contains unsafe traversal segment",
        )
    candidate = Path(text)
    if candidate.is_absolute():
        return candidate
    if workspace_root is None:
        raise staging.RemovalRefused(
            f"real staging refused for param {param_name!r}: relative path {text!r} requires a workspace root",
        )
    try:
        rel_parts = beneath_io.split_rel(text)
    except beneath_io.BeneathPathError as exc:
        raise staging.RemovalRefused(
            f"real staging refused for param {param_name!r}: invalid relative path {text!r} ({exc})",
        ) from exc
    return Path(workspace_root).joinpath(*rel_parts)


def _allowed_param_roots(workspace_root: str | Path | None, policy: Any) -> tuple[Path, ...]:
    ep = policy.exec_policy
    roots: list[Path] = []
    for raw in (workspace_root, ep.own_ws_real, *policy.registered_roots, *ep.extra_exec):
        if raw:
            roots.append(Path(str(raw)))
    if ep.ws_root:
        roots.extend(Path(ep.ws_root) / shared for shared in sandbox.THREAD_WORKSPACE_SHARED)
    return tuple(dict.fromkeys(roots))


def _param_beneath_root_nofollow(root: Path, src: Path) -> bool:
    try:
        rel = beneath_io.rel_from_path(root, src, allow_root=False)
        st = beneath_io.stat_entry(root, rel, follow=False)
    except (beneath_io.BeneathPathError, OSError):
        return False
    return not stat.S_ISLNK(st.st_mode) and not staging._link(src)


def validate_param_sources(
    param_sources: list[Path],
    output_root: Path,
    workspace_root: str | Path | None,
) -> None:
    """Validate ``as: param:*`` ``place: real`` sources against workspace/registered roots with no-follow."""
    if not param_sources:
        return
    try:
        policy = toolsandbox_mounts.build_host_policy(workspace_root, output_root=output_root)
        own_ws = policy.exec_policy.own_ws_real
        if own_ws is None:
            return
        allowed_roots = _allowed_param_roots(workspace_root, policy)
        for src in param_sources:
            if not any(_param_beneath_root_nofollow(root, src) for root in allowed_roots):
                raise staging.RemovalRefused(
                    "real staging refused for param source: path is outside allowed workspace/registered roots "
                    "or traverses a symlink",
                )
            if os.path.isdir(src):
                toolsandbox_mounts.validate_host_tree_reads(src, policy)
            toolsandbox_mounts.validate_host_read_path(src, policy, output_root=own_ws)
    except toolsandbox_mounts.ProgramLocationRefused as exc:
        raise staging.RemovalRefused(str(exc)) from exc


def claim_in_output_inputs(
    prepared: list[Path],
    staged_indexes: set[int],
    output_root: Path,
    claim: Callable[[str, Path], None],
    staged_by_key: dict[str, Path],
) -> None:
    """Reserve names of non-staged positional inputs (e.g. ``place: path``) sitting inside ``output_root``."""
    for idx, src in enumerate(prepared):
        if idx not in staged_indexes and src.parent == output_root:
            claim(src.name, src)
            staged_by_key[name_key(src.name)] = src


def collect_real_param_slots(
    spec: Any,
    runtime_params: Mapping[str, Any] | None,
    workspace_root: str | Path | None,
) -> tuple[list[_ParamStageItem], list[Path]]:
    """Collect active ``as: param:*`` slots declaring ``place: real`` and their resolved source paths."""
    if not runtime_params:
        return [], []
    items: list[_ParamStageItem] = []
    sources: list[Path] = []
    for slot in getattr(spec, "inputs", ()) or ():
        as_val = getattr(slot, "as_", None)
        if not (isinstance(as_val, str) and as_val.startswith("param:") and getattr(slot, "place", None) == "real"):
            continue
        param_name = as_val.split(":", 1)[1].strip()
        raw = runtime_params.get(param_name)
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            continue
        is_list = isinstance(raw, (list, tuple))
        raw_vals = [v for v in raw if v is not None and (not isinstance(v, str) or v.strip())] if is_list else [raw]
        if not raw_vals:
            continue
        stage_as = getattr(slot, "stage_as", None)
        entries = tuple((_resolve_param_path(v, param_name, workspace_root), stage_as) for v in raw_vals)
        items.append(_ParamStageItem(param_name=param_name, is_list=is_list, entries=entries))
        sources.extend(src for src, _ in entries)
    return items, sources


def _stage_one_param_entry(
    src: Path, stage_as: str | None, output_root: Path, hooks: _ParamStageHooks,
) -> Path:
    if _cancelled(hooks.cancel):
        raise StagingCancelled(f"cancelled before staging {src.name}")
    if stage_as is not None:
        from ..declarative import check_output_name

        check_output_name(stage_as, "stage_as")
        if (reserved := staging.reserved_output_dir(stage_as)) is not None:
            raise staging.RemovalRefused(
                f"stage_as {stage_as!r} enters platform-reserved directory {reserved!r}",
            )
        if not is_within_nofollow(output_root, output_root / stage_as, allow_root=False):
            raise staging.RemovalRefused(f"stage_as {stage_as!r} escapes {output_root} or traverses a symlink")
    name = stage_as or src.name
    hooks.claim(name, src)
    key = name_key(name)
    if key in hooks.staged_by_key and _same_file(src, hooks.staged_by_key[key]):
        existing = hooks.staged_by_key[key]
        if staging._link(existing):
            raise staging.RemovalRefused(
                f"real staging refused for {name!r}: {existing} was already staged as a symlink by another slot; "
                "declare place: 'real' on both slots or use a distinct stage_as name",
            )
        return existing
    if src.parent == output_root and not staging._link(src) and (stage_as is None or stage_as == src.name):
        hooks.staged_by_key[key] = src
        return src
    staged_path, kind = stage_real_input(src, output_root, name=name, cancel=hooks.cancel, ledger=hooks.ledger)
    hooks.staged_by_key[key] = staged_path
    if kind != "in_place" and not staging.is_source_itself(src, staged_path):
        hooks.ledger.add(src, staged_path, kind=kind)
        hooks.record(src, staged_path, "real")
    return staged_path


def stage_real_param_slots(
    items: list[_ParamStageItem], output_root: Path, hooks: _ParamStageHooks,
) -> dict[str, Any]:
    """Stage collected ``as: param:*`` ``place: real`` entries and return pending param value updates."""
    updates: dict[str, Any] = {}
    for item in items:
        staged_list = [_stage_one_param_entry(src, stage_as, output_root, hooks) for src, stage_as in item.entries]
        updates[item.param_name] = [str(p) for p in staged_list] if item.is_list else str(staged_list[0])
    return updates


async def prepare_step_inputs(ctx: RunContext) -> ToolResult | None:
    """Stage declared inputs into the step directory."""
    cfg = ctx.cfg
    run_id = str(ctx.runtime_params.get("run_id") or "") or None
    ws_root = ctx.runtime_params.get("_workspace_root")
    try:
        ctx.prepared_inputs, ctx.staged_inputs = await _inventory_thread(
            lambda: beneath_io.call_with_anchor(
                ws_root, _prepare_inputs,
                cfg.spec, cfg.input_specs, cfg.output_root,
                cfg.cancel_requested, run_id=run_id, src_before=cfg.src_before,
                workspace_root=ws_root, runtime_params=ctx.runtime_params,
            )
        )
        ctx.staged_param_overrides = dict(getattr(ctx.staged_inputs, "param_overrides", ()))
    except (StagedNameClash, staging.StagingNoSpace, beneath_io.BeneathPathError, OSError) as exc:
        return results.staging_error(ctx, exc)
    except StagingCancelled as exc:
        return await results.cancelled(ctx, during_staging=True, reason=str(exc) or None)
    return None


def _read_changed_copies(ctx: RunContext) -> list[str]:
    run_id = str(ctx.runtime_params.get("run_id") or "")
    ws_root = ctx.runtime_params.get("_workspace_root")
    return list(dict.fromkeys(_staged_copies_changed(ctx.cfg.output_root, run_id, workspace_root=ws_root)))


async def cleanup_staged(ctx: RunContext) -> None:
    """Record any rewritten staged copies and remove staged inputs."""
    cleanup_errors = ctx.execution.setdefault("staging_cleanup_errors", [])
    with suppress(Exception):
        ctx.execution["staged_copies_changed"] = await _inventory_thread(_read_changed_copies, ctx)
    if ctx.staged_inputs is not None:
        await _inventory_thread(_clean_staged, ctx.staged_inputs, cleanup_errors, keep=ctx.claimed_outputs)
