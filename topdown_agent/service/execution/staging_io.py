"""Input staging I/O and command preview helpers for tool execution."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
from contextlib import suppress
from contextvars import ContextVar
from pathlib import Path
from typing import Any

from topdown_agent.path_bounds import is_within_nofollow, str_within
from topdown_agent.runtime import run_records
from topdown_agent.runtime.models import InputSpec, InputType
from topdown_agent.workspace.names import name_key

from .. import beneath_io, input_integrity, staging, toolsandbox_mounts
from ..specs import InputRole, ToolSpec


class _StagedPaths(list):
    """The paths one run staged, with the ledger ``staging.remove_staged`` needs to delete them:
    where they sit, the sources they were made from, and how each was built. A source that
    already stands in the staging place (in place) is never added, so it is never cleaned up."""

    def __init__(self, output_root: Path) -> None:
        super().__init__()
        self.output_root = Path(output_root)
        self.manifest: dict[str, dict[str, Any]] = {}
        self.sources: list[Path] = []
        self.param_overrides: dict[str, Any] = {}

    def add(self, src: Path, target: Path, *, kind: str | None = None) -> None:
        if staging.is_source_itself(src, target):
            return
        eff_kind = kind or _staged_kind(src, target)
        self.append(target)
        self.sources.append(src)
        self.manifest.update(staging.manifest_of(self.output_root, target, kind=eff_kind))
        staging.register_created(src, target, eff_kind)

    def delete(self, path: Path) -> None:
        staging.remove_staged(path, output_root=self.output_root, sources=self.sources, manifest=self.manifest)


def _staged_kind(src: Path, target: Path) -> str:
    """How ``target`` was built from ``src``: symlink, hardlink or copy (a clone counts as a copy)."""
    if target.is_symlink():
        return "symlink"
    with suppress(OSError):
        if target.is_file() and target.lstat().st_nlink > 1 and os.path.samefile(src, target):
            return "hardlink"
    return "copy"


def _clean_staged(
    staged: _StagedPaths,
    errors: list[str] | None = None,
    *,
    keep: set[Path] | tuple[Path, ...] = (),
) -> None:
    kept = {os.path.abspath(p) for p in keep}
    failures = []
    for path in reversed(staged):
        if os.path.abspath(path) in kept:
            continue
        try:
            staged.delete(path)
        except OSError as exc:
            failures.append(f"{path}: {exc}")
    if failures:
        if errors is None:
            raise OSError("staging cleanup failed: " + "; ".join(failures))
        errors.extend(failures)


def _drop_stale(src: Path, output_root: Path, existing: Path, ledger: "_StagedPaths | None") -> None:
    manifest = {**staging.created_manifest(output_root), **(ledger.manifest if ledger is not None else {})}
    sources = ledger.sources if ledger is not None else [src]
    staging.remove_leftover(existing, *sources, root=output_root, manifest=manifest)


class StagingCancelled(Exception):
    """A cancel arrived while inputs were being staged.

    Staging runs to completion before the tool is even spawned, and the run's
    cancel flag was only read by the loop that watches the child process — so
    a cancel during a 37 GB copy took effect a quarter of an hour later, once
    every byte had been copied and then deleted again. Raised from the staging
    thread; the partial copies are already gone when it surfaces.
    """


#: Chunk size for a cancellable copy. Big enough that the per-chunk check costs
#: nothing on a 2 GB spectrum file, small enough that a cancel lands in well
#: under a second on any disk that is not already the bottleneck.
_COPY_CHUNK_BYTES = 32 * 1024 * 1024


def _cancelled(cancel: "asyncio.Event | None") -> bool:
    """Read the run's cancel flag from the staging thread.

    ``asyncio.Event.is_set`` is a plain attribute read, so it is safe to call
    off the loop; nothing here awaits it.
    """
    return cancel is not None and cancel.is_set()


_ALIAS_OUTPUT_ROOT: ContextVar[tuple[Path, str] | None] = ContextVar("_alias_output_root", default=None)


def _alias_anchor_for(output_root: Path | None) -> str | None:
    if (
        output_root is not None
        and not staging._link(output_root)
        and output_root.is_dir()
        and not beneath_io._has_platform_anchor(output_root)
    ):
        return beneath_io._posix_realpath(output_root)
    return None


def _open_staging_target(target: Path) -> int:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if (ctx := _ALIAS_OUTPUT_ROOT.get()) is None:
        return beneath_io.open_file(target.parent, target.name, flags, 0o600)
    out_root, real_out = ctx
    try:
        rel = beneath_io.rel_from_path(out_root, target)
    except beneath_io.BeneathPathError:
        return beneath_io.open_file(target.parent, target.name, flags, 0o600)
    with beneath_io.open_root(real_out, anchor=real_out) as rfd:
        return beneath_io.open_file(rfd, rel, flags, 0o600)


def _copy_file_in_chunks(src: Path, target: Path, cancel: "asyncio.Event | None") -> None:
    """``shutil.copy2`` that also answers the cancel flag between chunks.

    A volume that can clone the file (reflink) does that instead: no bytes are copied.
    """
    if not _cancelled(cancel) and staging.try_clone(src, target):
        return
    with src.open("rb") as fh_in, os.fdopen(_open_staging_target(target), "xb") as fh_out:
        while chunk := fh_in.read(_COPY_CHUNK_BYTES):
            if _cancelled(cancel):
                raise StagingCancelled(f"cancelled while copying {src.name}")
            fh_out.write(chunk)
    shutil.copystat(src, target, follow_symlinks=False)
    staging.writable_copy(target)
    staging.note_method("copy")


def _copy_input_impl(src: Path, target: Path, cancel: "asyncio.Event | None" = None, *,
                     checked: bool = False) -> Path:
    if not checked:
        staging.check_space([src], target.parent)
    if src.is_dir():
        staging.copy_directory(src, target, copy_function=lambda s, d: _copy_file_in_chunks(Path(s), Path(d), cancel))
        return target
    import tempfile
    hold = Path(tempfile.mkdtemp(prefix=".copy-", dir=target.parent))
    ledger = staging.manifest_of(target.parent, hold)
    try:
        _copy_file_in_chunks(src, hold / "data", cancel)
        staging.remove_staged(
            target, output_root=target.parent, sources=(src,), manifest={}, replace_with=hold / "data",
        )
    except BaseException as exc:
        staging.discard(hold, exc, root=target.parent, sources=(src,), manifest=ledger)
        if staging.is_out_of_space(exc):
            raise staging.StagingNoSpace(f"复制 {src.name} 时磁盘空间用尽：{exc}") from exc
        raise
    staging.discard(hold, root=target.parent, sources=(src,), manifest=ledger)
    staging.register_created(src, target, "copy")
    return target


def _copy_input(src: Path, target: Path, cancel: "asyncio.Event | None" = None, *,
                checked: bool = False, output_root: Path | None = None) -> Path:
    """Copy a spectrum input, which may be a Bruker ``.d`` **directory**.

    ``shutil.copy2`` raises ``IsADirectoryError`` on a directory, so a `.d`
    could never be staged before this split existed.

    A copy asks the disk first (``checked`` says the caller already did) and, however it
    fails, leaves nothing of itself behind; a full disk is ``StagingNoSpace``.
    """
    real_out = _alias_anchor_for(output_root)
    if real_out is None or output_root is None:
        return _copy_input_impl(src, target, cancel, checked=checked)
    token = _ALIAS_OUTPUT_ROOT.set((output_root, real_out))
    try:
        return _copy_input_impl(src, target, cancel, checked=checked)
    finally:
        _ALIAS_OUTPUT_ROOT.reset(token)


class StagedNameClash(FileExistsError):
    """Two different files want one name in a node's directory."""


def _staging_name(src: Path, declared: str | None) -> str:
    """The one naming rule for a staged input, shared by both staging paths
    and by ``preview_inputs``: the name its ``InputSpec.staged_as`` declares,
    else the source's own file name."""
    return declared or src.name


def _same_file(a: Path, b: Path) -> bool:
    """Two input paths naming one file (a source against another source)."""
    if a == b:
        return True
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def _find_existing(target: Path) -> Path | None:
    """Return an existing entry matching ``target.name`` in ``target.parent`` by ``name_key``."""
    if os.path.lexists(target):
        return target
    key = name_key(target.name)
    with suppress(OSError):
        for entry in os.listdir(target.parent):
            if name_key(entry) == key:
                return target.parent / entry
    return None


def _clash(name: str, src: Path, other: str) -> StagedNameClash:
    return StagedNameClash(
        f"two inputs stage to the same name '{name}': {other} and {src}. "
        "Each input needs its own file name in the step's directory; rename one of them.")


def _match_input_slot(spec: ToolSpec, ispec: InputSpec) -> InputRole | None:
    """Best-matching declared input slot for ``ispec``, by longest matching extension."""
    slots = getattr(spec, "inputs", ()) or ()
    if not slots:
        return None
    name = Path(ispec.path).name.lower()
    best: tuple[int, bool, InputRole] | None = None
    for slot in slots:
        if (slot.as_ or "").startswith("param:"):
            continue
        matched = [len(ext) for ext in slot.extensions if name.endswith(ext.lower())]
        if not matched:
            continue
        score = (max(matched), bool(ispec.format and slot.type == ispec.format))
        if best is None or score > best[:2]:
            best = (*score, slot)
    if best is not None:
        return best[2]
    open_slots = [s for s in slots if not s.extensions and not s.as_]
    return open_slots[0] if len(open_slots) == 1 and len(slots) == 1 else None


def _input_placement(spec: ToolSpec, ispec: InputSpec) -> tuple[str, str | None]:
    """Return ``(placement, effective_copy_reason)`` with ``placement`` in ``link | copy | real | path``."""
    slot = _match_input_slot(spec, ispec)
    slot_reason = slot.copy_reason if slot is not None else None
    slot_place = slot.place if slot is not None else "link"
    reason = slot_reason or getattr(spec, "copy_reason", None)
    if (
        (slot is not None and (slot_place == "copy" or slot_reason in ("modifies_inputs", "resolves_links")))
        or getattr(spec, "modifies_inputs", False)
        or getattr(spec, "copy_reason", None) in ("modifies_inputs", "resolves_links")
    ):
        return "copy", reason
    if slot is not None and slot_place == "real":
        return "real", reason
    if getattr(spec, "keeps_input_directories", False) or slot_place == "path":
        return "path", reason
    return "link", reason


def _plan_staging(
    spec: ToolSpec,
    input_specs: tuple[InputSpec, ...],
    output_root: Path,
) -> tuple[list[str], list[str | None], set[int], set[int], dict[int, str]]:
    """Compute per-input placement, reasons, staged indexes, copy indexes, and clash subdirs."""
    decided = [_input_placement(spec, ispec) for ispec in input_specs]
    placements = [p for p, _ in decided]
    reasons = [r for _, r in decided]
    staged_indexes = {i for i, p in enumerate(placements) if p != "path"}
    copy_indexes = {i for i, p in enumerate(placements) if p == "copy"}
    own_dirs = _same_name_subdirs(spec, input_specs, staged_indexes, output_root, copy_indexes)
    return placements, reasons, staged_indexes, copy_indexes, own_dirs


def _assign_subdir_keys(dirs: list[Path], taken: set[str]) -> dict[Path, str]:
    base = {d: d.name if d.name not in ("", ".", "..") else "input" for d in dirs}
    keys: dict[Path, str] = {}
    for d in dirs:                      # every distinct name goes to the first directory bearing it
        if name_key(base[d]) not in taken:
            taken.add(name_key(base[d]))
            keys[d] = base[d]
    for d in dirs:                      # repeated names: the first free _n
        if d not in keys:
            n = 2
            while name_key(f"{base[d]}_{n}") in taken:
                n += 1
            keys[d] = f"{base[d]}_{n}"
            taken.add(name_key(keys[d]))
    return keys


def _same_name_subdirs(spec: ToolSpec, input_specs: tuple[InputSpec, ...], staged_indexes: set[int],
                       output_root: Path, copy_indexes: set[int]) -> dict[int, str]:
    """Inputs staged under their own file name that share it with a different file.

    Only an input without an explicit output-dir requirement is moved: one the tool asks to
    have staged (``staged_input_indexes``, ``writes_beside_inputs``) is staged directly into the
    node directory so products named after it land there, so two of those with one name are
    still refused; so are the inputs of a tool that reads what lies beside them
    (``keeps_input_directories``: e.g. tools reading sibling ``.meta``).
    Returns ``{input index: "<key>/<own name>"}`` (relative to ``.staging-inputs``) for each
    undeclared input from a source directory that takes part in such a clash. The key is that
    directory's own name (TMT-Integrator names an experiment after it); every distinct name is
    given to its first directory, a repeated one gets ``_2``, ``_3`` skipping every name already
    given or held by an input isolated from the node directory. Inputs from one directory stay
    together and a rerun with the same inputs lands in the same place. A declared name
    (``staged_as``) and an input already in place keep their spot; two of those that clash are
    still refused. Shared by ``_prepare_inputs`` and ``preview_inputs``. Touches nothing.
    """
    asked = set(spec.staged_input_indexes) | {
        i for i in range(len(input_specs))
        if _input_placement(spec, input_specs[i])[1] == "writes_beside_inputs"
    }
    keep_dirs = getattr(spec, "keeps_input_directories", False)
    taken: set[str] = set()     # portable name keys: a copied input inside the node dir is isolated
    occupants: dict[str, list[tuple[int, Path, bool]]] = {}     # portable key -> (index, src, movable)
    for i, ispec in enumerate(input_specs):
        src = Path(ispec.path)
        name = _staging_name(src, ispec.staged_as)
        is_copy = i in copy_indexes
        if is_copy and src != output_root and str_within(str(output_root), str(src)):
            taken.add(name_key(Path(name).parts[0]))     # to .staging-inputs/<name>
        if i in staged_indexes:
            in_place = src.parent == output_root and not is_copy
            movable = not ispec.staged_as and not in_place and i not in asked and not keep_dirs
        elif ispec.staged_as:
            movable = False
        else:
            continue
        occupants.setdefault(name_key(name), []).append((i, src, movable))
    clashing: set[Path] = set()
    for group in occupants.values():
        first = group[0][1]
        if any(not _same_file(first, src) for _, src, _ in group[1:]):
            clashing.update(src.parent for _, src, movable in group if movable)
    moved = sorted((m for g in occupants.values() for m in g if m[2] and m[1].parent in clashing),
                   key=lambda m: m[0])
    dirs = list(dict.fromkeys(src.parent for _, src, _ in moved))       # input order
    keys = _assign_subdir_keys(dirs, taken)
    return {i: f"{keys[src.parent]}/{src.name}" for i, src, _ in moved}


def _stage_input_path(src: Path, output_root: Path, *,
                      staging_mode: str = "link", cancel: "asyncio.Event | None" = None,
                      name: str | None = None, ledger: "_StagedPaths | None" = None) -> Path:
    """Stage ``src`` into ``output_root`` under ``name`` (default: its own name).

    Naming rule (shared with ``_stage_with_name`` and ``preview_inputs``): the
    declared ``staged_as`` if there is one, else the source file name. A name
    occupied by an unowned old item is freed by preserving that entry under
    .staging-legacy. Source entries, aliases and ancestors are never moved.
    Only a creation ledger permits deletion/replacement; current-run name
    clashes are rejected by _prepare_inputs before entering this function.

    ``staging_mode`` is "copy" for an independent copy of the bytes or "link"
    for default symlink (or CoW clone) placement.
    """
    true_copy = staging_mode == "copy"
    name = name if name and name.startswith(".staging-inputs/") else _staging_name(src, name)
    target = output_root / name
    if not is_within_nofollow(output_root, target, allow_root=False):
        raise staging.RemovalRefused(f"{target} escapes {output_root}")
    existing = _find_existing(target)
    if existing is not None:
        if staging.is_source_itself(src, existing):
            return existing
        manifest = {**staging.created_manifest(output_root), **(ledger.manifest if ledger is not None else {})}
        if true_copy and not src.is_dir() and staging._ledger_key(output_root, existing) in manifest:
            return staging.replace_staged(
                existing, src,
                lambda t: _copy_input(src, t, cancel, checked=True, output_root=output_root),
                output_root=output_root, manifest=manifest,
            )
        _drop_stale(src, output_root, existing, ledger)
    if os.path.lexists(target):
        raise FileExistsError(f"staged input already exists: {target}")
    if true_copy:
        return _copy_input(src, target, cancel, checked=True, output_root=output_root)
    if not src.is_dir() and staging.try_clone(src, target):
        staging.register_created(src, target, "cow")
        return target           # copy-on-write beats a link, a hard link and a byte copy alike
    # Read-only source (e.g. read-only dataset mount): copy rather than
    # symlink for two reasons:
    # 1. Tools writing siblings beside the input follow a symlink to the
    #    read-only target and fail with EROFS even though symlink() succeeds.
    # 2. Bruker `.d` directories contain SQLite and large binary files whose
    #    random seeks are orders of magnitude slower over FUSE object mounts
    #    than copying sequentially to local storage first.
    if not os.access(src.parent, os.W_OK):
        return _copy_input(src, target, cancel, output_root=output_root)
    try:
        staging.link_or_copy(src, target, mode="link")
    except OSError:
        _copy_input(src, target, output_root=output_root)
    return target


def _stage_with_name(
    src: Path,
    output_root: Path,
    name: str,
    *,
    staging_mode: str = "link",
    cancel: asyncio.Event | None = None,
    ledger: _StagedPaths | None = None,
) -> Path:
    """Link src into output_root under a specific name (not src.name).

    Uses _stage_input_path for the same ownership, preservation and source
    protection rules; this entry additionally validates the declared name.

    The name comes from a declaration or from the client's draft, so it is
    held inside output_root before anything is linked there.
    """
    from ..declarative import check_output_name, DeclarationError
    check_output_name(name, "staged_as")
    if not is_within_nofollow(output_root, output_root / name, allow_root=False):
        raise DeclarationError(f"staged_as {name!r} resolves outside {output_root}")
    return _stage_input_path(src, output_root, name=name,
                             staging_mode=staging_mode,
                             cancel=cancel, ledger=ledger)


_STAGED_MANIFEST = "staged-{run_id}.json"


def _staged_entry(src: Path, target: Path) -> dict[str, Any]:
    """One manifest line: what went into the node directory, from where, and how."""
    st = target.lstat()
    if target.is_symlink():
        return {"path": target.name, "kind": "symlink", "source": str(src),
                "device": st.st_dev, "inode": st.st_ino}
    entry: dict[str, Any] = {"path": target.name, "source": str(src),
                             "kind": "copy", "size": st.st_size, "mtime_ns": st.st_mtime_ns,
                             "device": st.st_dev, "inode": st.st_ino}
    with suppress(OSError):
        if st.st_nlink > 1 and os.path.samefile(src, target):
            entry["kind"] = "hardlink"      # size and mtime stay: the check when the source is gone
    if target.is_dir() and not staging._link(target):
        entry["children"] = staging._directory_inventory(target)
    return entry


def _still_what_was_staged(entry: dict[str, Any], target: Path) -> bool:
    """Whether ``target`` is still the thing the manifest ``entry`` registered.

    Symlink: still a link, to the registered source. Hard link: still the same
    file as its source; with the source gone, still the recorded size and mtime.
    Copy: the recorded size and mtime. Anything not provable (an old manifest
    without the fields) counts as changed: it is kept, never deleted.
    """
    if staging._link(target):
        return True  # Only the directory entry is removed, even when dangling.
    if entry.get("kind") == "hardlink" and isinstance(entry.get("source"), str):
        try:
            if os.path.samefile(target, entry["source"]):
                return True
        except FileNotFoundError:
            pass
    return staging.matches_created(entry, target)


def _write_staged_manifest(output_root: Path, run_id: str, entries: list[dict[str, Any]],
                           workspace_root: str | Path | None = None) -> None:
    try:
        toolsandbox_mounts.write_host_run_json(
            output_root, _STAGED_MANIFEST.format(run_id=run_id),
            {"run_id": run_id, "entries": entries}, workspace_root=workspace_root, validate_dir=False,
        )
    except (OSError, TypeError, ValueError, toolsandbox_mounts.ProgramLocationRefused):
        logging.getLogger(__name__).warning("staged manifest not written for %s", output_root, exc_info=True)


def _staged_copies_changed(output_root: Path, run_id: str, workspace_root: str | Path | None = None) -> list[str]:
    """The copies this run staged (method copy or cow) that are no longer what was staged."""
    if not run_id:
        return []
    try:
        rel = f"{run_records.RUN_SUBDIR}/{_STAGED_MANIFEST.format(run_id=run_id)}"
        data = json.loads(beneath_io.call_with_anchor(workspace_root, beneath_io.read_text, output_root, rel))
    except (OSError, ValueError):
        return []
    entries = data.get("entries") if isinstance(data, dict) else None
    return input_integrity.copies_changed(
        output_root, [e for e in entries if isinstance(e, dict)] if isinstance(entries, list) else [])


def _reap_stale_staging(output_root: Path, run_id: str, sources=(),
                        workspace_root: str | Path | None = None) -> dict[str, str]:
    """Remove what a run that never got to clean up left staged here.

    Reads the staging manifests of OTHER runs in ``<node>/.run/`` and removes only
    the paths they list: a link is removed as a link (never the file it points
    to), a copy only while its size and mtime are still what was recorded. A
    copy that changed, or anything not listed, stays; the returned
    ``{name: reason}`` says why, and staging then refuses that name.
    """
    skipped: dict[str, str] = {}
    mine = _STAGED_MANIFEST.format(run_id=run_id)
    try:
        dir_entries = beneath_io.call_with_anchor(
            workspace_root, beneath_io.listdir, output_root, run_records.RUN_SUBDIR,
        )
    except FileNotFoundError:
        return skipped
    except beneath_io.BeneathPathError as exc:
        raise toolsandbox_mounts.ProgramLocationRefused("output target refused: symlink in .run") from exc
    for dir_entry in sorted(dir_entries, key=lambda e: e.name):
        if not (dir_entry.name.startswith("staged-") and dir_entry.name.endswith(".json")):
            continue
        if dir_entry.name == mine:
            continue
        if dir_entry.is_symlink():
            raise toolsandbox_mounts.ProgramLocationRefused("output target refused: symlink in .run")
        try:
            rel_s = f"{run_records.RUN_SUBDIR}/{dir_entry.name}"
            entries = json.loads(beneath_io.call_with_anchor(
                workspace_root, beneath_io.read_text, output_root, rel_s)).get("entries", [])
        except (OSError, ValueError):
            entries = []
        for entry in entries:
            name = entry.get("path")
            if not isinstance(name, str) or not name or Path(name).name != name:
                continue
            target = output_root / name
            try:
                target.lstat()
            except FileNotFoundError:
                continue
            try:
                if _still_what_was_staged(entry, target):
                    # a link is removed as a link, never its target; this run's ledger is the earlier run's list
                    srcs = list(sources) + [e["source"] for e in entries if isinstance(e.get("source"), str)]
                    staging.remove_staged(target, output_root=output_root, sources=srcs,
                                          manifest={e["path"]: e for e in entries
                                                    if isinstance(e.get("path"), str)})
                else:
                    skipped[name] = (f"'{name}' was staged by an earlier run (from {entry.get('source')}) "
                                     "but has been changed since, so it was not removed")
            except OSError:
                raise
        # Keep historical ledgers: neither reading a JSON file nor its name proves creation.
    return skipped


def _validate_staging_sources(
    sources: list[Path],
    output_root: Path,
    workspace_root: str | Path | None,
) -> None:
    """Validate staging sources before inspecting sizes, creating directories, or copying."""
    try:
        policy = toolsandbox_mounts.build_host_policy(workspace_root, output_root=output_root)
        if policy.exec_policy.own_ws_real is None:
            return
        for src in sources:
            if os.path.isdir(src):
                toolsandbox_mounts.validate_host_tree_reads(src, policy)
            else:
                toolsandbox_mounts.validate_host_read_path(src, policy)
    except toolsandbox_mounts.ProgramLocationRefused as exc:
        raise staging.RemovalRefused(str(exc)) from exc


def _prepare_inputs(
    spec: ToolSpec,
    input_specs: tuple[InputSpec, ...],
    output_root: Path,
    cancel: "asyncio.Event | None" = None,
    run_id: str | None = None,
    **opts: Any,
) -> tuple[tuple[Path, ...], list[Path]]:
    """Stage positional and ``as: param:*`` ``place: real`` inputs into ``output_root``."""
    src_before: dict[str, Any] | None = opts.pop("src_before", None)
    workspace_root: str | Path | None = opts.pop("workspace_root", None)
    runtime_params: dict[str, Any] | None = opts.pop("runtime_params", None)
    if opts:
        raise TypeError(f"_prepare_inputs() got unexpected keyword argument(s): {', '.join(sorted(opts))}")
    if workspace_root is not None and workspace_root not in beneath_io._ACTIVE_ANCHOR.get():
        return beneath_io.call_with_anchor(
            workspace_root, _prepare_inputs, spec, input_specs, output_root, cancel, run_id,
            src_before=src_before, workspace_root=workspace_root, runtime_params=runtime_params,
        )
    from . import stage as _stage

    param_items, param_sources = _stage.collect_real_param_slots(spec, runtime_params, workspace_root)
    staged = _StagedPaths(output_root)
    entries: list[dict[str, Any]] = []
    pos_sources = [Path(i.path) for i in input_specs]
    staged.sources = pos_sources + param_sources
    _validate_staging_sources(pos_sources, output_root, workspace_root)
    _stage.validate_param_sources(param_sources, output_root, workspace_root)
    skipped = _reap_stale_staging(output_root, run_id, staged.sources, workspace_root) if run_id else {}
    staging.take_method()

    def record(src: Path, target: Path, item_mode: str) -> None:
        # After every item, so a kill half-way still lists what it had staged.
        if run_id:
            entry = _staged_entry(src, target)
            entry["path"] = staging._ledger_key(output_root, target)
            # How the bytes got there: used when comparing the staged file against its source.
            method = {"symlink": "symlink", "hardlink": "hardlink"}.get(entry["kind"]) \
                or staging.take_method() or "copy"
            entries.append({**entry, "staging": item_mode, "method": method,
                            # The source as it was before anything was staged.
                            **({"src_before": src_before.get(str(src))} if src_before else {})})
            _write_staged_manifest(output_root, run_id, entries, workspace_root)

    claimed: dict[str, Path] = {}       # portable staged name -> the source that took it

    def claim(name: str, src: Path) -> None:
        other = claimed.setdefault(name_key(name), src)
        if not _same_file(src, other):
            raise _clash(name, src, str(other))

    def isolated_name(src: Path, name: str, *, is_copy: bool) -> str:
        if not is_copy or not staging.is_source_itself(src, output_root / name):
            return name
        return private_name(name)

    def private_name(name: str) -> str:
        from ..declarative import check_output_name
        check_output_name(name, "staged_as")
        private = output_root / ".staging-inputs"
        if staging._link(private) or not is_within_nofollow(output_root, private / name):
            raise staging.RemovalRefused(f"private staging directory is a link or escapes {output_root}: {private}")
        if private.exists():
            staging._protect(private, staged.sources, "copy", moving=True)
        try:
            rel_parent = "/".join((".staging-inputs", *Path(name).parts[:-1]))
            real_out = _alias_anchor_for(output_root)
            beneath_io.mkdir_p(
                real_out if real_out is not None else output_root,
                rel_parent,
                anchor=real_out,
            )
        except beneath_io.BeneathPathError as exc:
            raise staging.RemovalRefused(f"private staging parent is a link: {exc}") from exc
        return str(Path(".staging-inputs") / name)

    prepared = [Path(s.path) for s in input_specs]
    placements, reasons, staged_indexes, copy_indexes, own_dirs = _plan_staging(
        spec, input_specs, output_root,
    )
    explicit_indexes = set(spec.staged_input_indexes) | {
        i for i, reason in enumerate(reasons) if reason == "writes_beside_inputs"
    }
    pending = [prepared[i] for i in sorted(copy_indexes) if i < len(prepared)]

    staged_by_key: dict[str, Path] = {}
    param_updates: dict[str, Any] = {}
    try:
        _stage.claim_in_output_inputs(prepared, staged_indexes, output_root, claim, staged_by_key)
        for index in sorted(staged_indexes):
            if index >= len(prepared):
                continue
            src = prepared[index]
            item_mode = placements[index]
            is_copy = item_mode == "copy"
            if src.parent == output_root and not is_copy and not (item_mode == "real" and staging._link(src)):
                claim(src.name, src)
                staged_by_key[name_key(src.name)] = src
                continue
            has_declared_name = bool(input_specs[index].staged_as) and index not in own_dirs
            if has_declared_name and index not in explicit_indexes and not src.exists():
                continue
            if _cancelled(cancel):
                raise StagingCancelled(f"cancelled before staging {src.name}")
            if index in own_dirs:
                name = private_name(own_dirs[index])
                claim(name, src)
            else:
                name = _staging_name(src, input_specs[index].staged_as)
                claim(name, src)
                name = isolated_name(src, name, is_copy=is_copy)
                claim(name, src)
            if is_copy:
                staging.check_space(pending, output_root)
                pending.remove(src) if src in pending else None
            is_declared = has_declared_name and name == input_specs[index].staged_as
            real_kind: str | None = None
            if item_mode == "real":
                kind_tag = "private" if index in own_dirs else ("staged_as" if is_declared else "default")
                staged_path, real_kind = _stage.stage_real_input(
                    src, output_root, name=name, name_kind=kind_tag, cancel=cancel, ledger=staged,
                )
            elif is_declared:
                staged_path = _stage_with_name(src, output_root, name, staging_mode=item_mode, cancel=cancel, ledger=staged)
            else:
                staged_path = _stage_input_path(src, output_root, staging_mode=item_mode, cancel=cancel, name=name, ledger=staged)
            prepared[index] = staged_path
            staged_by_key[name_key(name)] = staged_path
            if real_kind == "in_place" or staging.is_source_itself(src, staged_path):
                continue
            staged.add(src, staged_path, kind=real_kind)
            record(src, staged_path, item_mode)
        if param_items:
            hooks = _stage._ParamStageHooks(claim, record, staged_by_key, cancel, staged)
            param_updates = _stage.stage_real_param_slots(param_items, output_root, hooks)
    except StagedNameClash as exc:
        failures = []
        _clean_staged(staged, failures)
        for failure in failures:
            exc.add_note(failure)
        why = next((r for n, r in skipped.items() if f"'{n}'" in str(exc)), None)
        if why:
            raise StagedNameClash(f"{exc} ({why})") from None
        raise
    except (StagingCancelled, staging.StagingNoSpace, OSError, shutil.Error) as exc:
        failures = []
        _clean_staged(staged, failures)
        for failure in failures:
            exc.add_note(failure)
        if not isinstance(exc, (StagingCancelled, staging.StagingNoSpace)) and staging.is_out_of_space(exc):
            raise staging.StagingNoSpace(f"暂存输入时磁盘空间用尽，已清掉已复制的部分：{exc}") from exc
        raise

    staged.param_overrides = param_updates
    return tuple(prepared), staged


def preview_inputs(
    spec: ToolSpec,
    input_files: tuple[Path | InputSpec, ...],
    output_root: Path,
) -> tuple[Path, ...]:
    """Return the paths as they would appear after staging (for command preview)."""
    input_specs = tuple(
        item if isinstance(item, InputSpec) else InputSpec(
            path=str(item),
            input_type=InputType.PRIMARY,
            name=Path(item).name,
        )
        for item in input_files
    )
    prepared = [Path(s.path) for s in input_specs]
    placements, _reasons, indexes, copy_indexes, own_dirs = _plan_staging(
        spec, input_specs, output_root,
    )
    for index in sorted(indexes):
        if index >= len(prepared):
            continue
        src = prepared[index]
        is_copy = index in copy_indexes
        if index in own_dirs:
            prepared[index] = output_root / ".staging-inputs" / own_dirs[index]
            continue
        if src.parent == output_root and not is_copy:
            continue
        name = _staging_name(src, input_specs[index].staged_as)
        if is_copy and staging.is_source_itself(src, output_root / name):
            prepared[index] = output_root / ".staging-inputs" / name
        else:
            prepared[index] = output_root / name
    return tuple(prepared)


def staged_name_clashes(
    spec: ToolSpec,
    input_files: tuple[Path | InputSpec, ...],
    output_root: Path,
) -> list[str]:
    """Inputs that staging would put under one path in ``output_root``, as
    readable lines; empty when none. Touches nothing: it is the check
    ``_prepare_inputs`` would fail on, asked before a run is submitted."""
    sources = [Path(i.path) if isinstance(i, InputSpec) else Path(i) for i in input_files]
    planned = preview_inputs(spec, input_files, output_root)
    taken: dict[str, Path] = {}
    clashes: list[str] = []
    for src, target in zip(sources, planned):
        if target == src or not is_within_nofollow(output_root, target, allow_root=False):
            continue
        if not str_within(str(output_root), str(target)):
            continue
        rel = "/".join(target.parts[len(output_root.parts):])
        other = taken.setdefault(name_key(rel), src)
        if not _same_file(src, other):
            clashes.append(f"{other} and {src} would both be staged as '{rel}'")
    return clashes
