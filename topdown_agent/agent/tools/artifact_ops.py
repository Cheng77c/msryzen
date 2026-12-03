"""Artifact registration tools."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import mimetypes
import os
import re
import tarfile
import zipfile
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from langchain_core.runnables.config import ensure_config
from langchain_core.tools import BaseTool

from topdown_agent.agent.tools._shared import (
    Field,
    StableStructuredTool,
    ToolArgsSchema,
    _json,
    _make_envelope,
    exception_to_error,
    tool_error,
)
from topdown_agent.agent.tools.file_ops import _path_refused
from topdown_agent.common.atomic import commit_atomic, write_text_atomic
from topdown_agent.path_bounds import is_within
from topdown_agent.runtime.artifact_local_refs import (
    format_local_asset_notice,
    local_asset_notice_from_path,
)
from topdown_agent.runtime.artifact_store import KNOWN_KINDS, ArtifactRecord, ArtifactStore
from topdown_agent.runtime.state_db import get_artifact_store
from topdown_agent.service.staging import StagingNoSpace, check_space, copy_file
from topdown_agent.workspace import WorkspaceError, WorkspaceNotSelectedError, layout, ledger
from topdown_agent.workspace.paths import PathContext, resolve_user_path

_NEXT_WORKSPACE_FILE = "Pass the workspace-relative path of an existing file; list_directory shows what is there."
_NEXT_REGENERATE = "Edit or regenerate the bound workspace file and call create_artifact with the same path."

ArtifactKind = Literal["code", "html", "image", "markdown", "svg", "table", "text"]

#: The `v<n>-` a previous version already carries. Naming v3 after v2's FILE
#: nested one prefix per edit: four edits of one report produced
#: `v5-v4-v3-v2-final_analysis_report.html`.
_VERSION_PREFIX = re.compile(r"^v\d+-")

#: What to append to the edit_artifact message per `ArtifactStore.sync_source`
#: status. `already` and `unbound` add nothing: an artifact with no binding —
#: every artifact registered before migration 016 — must read exactly as it did
#: before B11.
_SYNC_MESSAGES = {
    "synced": " The workspace file was updated to match.",
    "missing": " The bound workspace file no longer exists; it was not recreated.",
    "diverged": (
        " The bound workspace file was changed outside this artifact; "
        "it was left unchanged. To publish the updated workspace file as the next "
        "artifact version (v2, v3, ...), call create_artifact with the same workspace path."
    ),
    "outside": (
        " The bound workspace file is no longer inside the workspace; "
        "it was left unchanged."
    ),
    "symlink": (
        " The bound workspace file is a symbolic link; "
        "it was left unchanged."
    ),
    "failed": " The bound workspace file could not be written.",
}

_EDIT_LOCKS: dict[str, asyncio.Lock] = {}


_NON_BINDING_DIRS = (layout.PRODUCT_DIR,)


def _has_live_bound_source(latest: ArtifactRecord, ws_root: Path) -> bool:
    if latest.source_state != "bound" or not latest.source_path:
        return False
    from topdown_agent.repos.artifacts import validate_writeback_target

    reason, resolved = validate_writeback_target(ws_root, latest.source_path)
    if reason is not None or resolved is None:
        return False
    return resolved.is_file()


async def _resolve_context(adapter: Any, config: dict) -> PathContext:
    """Resolve the current conversation's workspace and registered roots."""
    thread_id = str(config.get("configurable", {}).get("thread_id") or "")
    if not thread_id:
        raise WorkspaceNotSelectedError("No workspace is selected for this conversation")
    return await adapter.path_context(thread_id)


def _normal_file_mode() -> int:
    """Return normal file creation permissions permitted by the process umask."""
    try:
        for line in Path("/proc/self/status").read_text(encoding="ascii").splitlines():
            if line.startswith("Umask:"):
                return 0o666 & ~int(line.split()[1], 8)
    except (OSError, ValueError, IndexError):
        pass
    return 0o644


def _copy_snapshot(source: Path, target: Path) -> tuple[str, int]:
    """Copy a file into an immutable snapshot path after verifying free space."""
    target.parent.mkdir(parents=True, exist_ok=True)
    check_space((source,), target.parent)
    tmp = target.parent / f".{target.name}.{uuid4().hex}.tmp"
    try:
        copy_file(source, tmp)
        os.chmod(tmp, _normal_file_mode())
        commit_atomic(tmp, target)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)
        raise
    return _file_digest(target), target.stat().st_size


async def _write_snapshot_copy(
    source: Path, target: Path, raw_path: str
) -> tuple[tuple[str, int] | None, str | None]:
    try:
        return await asyncio.to_thread(_copy_snapshot, source, target), None
    except StagingNoSpace:
        return None, tool_error(
            "STAGING_NO_SPACE",
            "Insufficient free disk space to store the artifact snapshot.",
            "Free up disk space in the workspace volume and try again.",
        )
    except OSError as exc:
        return None, exception_to_error(exc, "create_artifact", {"path": raw_path})


def _write_text_snapshot(target: Path, updated: str) -> tuple[str, int]:
    write_text_atomic(target, updated, mode=0o666)
    return _file_digest(target), target.stat().st_size


def _source_binding(resolved: Path, root: Path) -> tuple[bool, Path | None, str]:
    """Decide snapshot provenance and whether source edits should bind."""
    is_snapshot = is_within(root / layout.ARTIFACTS_DIR, resolved)
    bindable = is_within(root, resolved) and not any(
        is_within(root / rel, resolved) for rel in _NON_BINDING_DIRS
    )
    return is_snapshot, None if is_snapshot else resolved, "bound" if bindable else "none"


async def _provenance_for(
    resolved: Path, root: Path, configurable: dict, store: ArtifactStore
) -> str:
    configured_output = configurable.get("run_output_dir")
    if configured_output:
        output_root = Path(str(configured_output)).resolve()
        if (
            output_root != root
            and is_within(root, output_root)
            and is_within(output_root, resolved)
        ):
            return "tool"
    if _was_written_during_run(resolved, configurable):
        return "tool"
    return "tool" if await store.is_tool_output(resolved) else "external"


def _ambiguous_next_step(too_broad: bool, has_bound_source: bool) -> str:
    if too_broad:
        return (
            "Include 3-5 lines of unique surrounding context, or rewrite the "
            "bound workspace file and call create_artifact with the same path "
            "to publish a new version."
            if has_bound_source
            else "Include 3-5 lines of unique surrounding context."
        )
    return (
        "Include 3-5 lines of context, set replace_all=true for "
        "intentional multi-spot edits, or rewrite the bound workspace "
        "file and call create_artifact with the same path to publish a "
        "new version."
        if has_bound_source
        else "Include 3-5 lines of context, or set replace_all=true for "
        "intentional multi-spot edits."
    )


def _broad_next_step(has_bound_source: bool) -> str:
    return (
        "Rewrite the bound workspace file completely and call "
        "create_artifact with the same path to publish a new version "
        "(v2, v3, ...), or pass a unique multi-line old_string with "
        "replace_all=false."
        if has_bound_source
        else "Pass a unique multi-line old_string with "
        "replace_all=false, or write a new workspace file and publish it "
        "with create_artifact."
    )


def _edit_lock(artifact_id: str) -> asyncio.Lock:
    lock = _EDIT_LOCKS.get(artifact_id)
    if lock is None:
        lock = _EDIT_LOCKS[artifact_id] = asyncio.Lock()
    return lock


class CreateArtifactSchema(ToolArgsSchema):
    path: str = Field(description="Path to a file inside the current workspace.")
    title: str = Field(description="Human-readable artifact title.")
    kind: ArtifactKind | None = Field(
        default=None,
        description=(
            "Declared viewer kind. Omit to infer it from the file extension."
        ),
    )
    config: dict | None = Field(default=None, description="Viewer configuration.")


class EditArtifactSchema(ToolArgsSchema):
    artifact_id: str = Field(description="Artifact identifier to edit.")
    old_string: str = Field(
        description=(
            "Exact text to replace. Include 3-5 lines of surrounding context "
            "so the match is unique."
        )
    )
    new_string: str = Field(description="Replacement text.")
    replace_all: bool = Field(
        default=False,
        description="Replace every match instead of requiring one unique match.",
    )


_KINDS_BY_SUFFIX = {
    ".md": "markdown",
    ".markdown": "markdown",
    ".csv": "table",
    ".tsv": "table",
    ".tab": "table",
    ".png": "image",
    ".jpg": "image",
    ".jpeg": "image",
    ".gif": "image",
    ".webp": "image",
    ".html": "html",
    ".htm": "html",
    ".svg": "svg",
    ".txt": "text",
    ".py": "code",
    ".js": "code",
    ".ts": "code",
    ".tsx": "code",
    ".jsx": "code",
    ".json": "code",
    ".yaml": "code",
    ".yml": "code",
    ".sh": "code",
}


def _infer_kind(path: Path, mime: str | None) -> str | None:
    suffix_kind = _KINDS_BY_SUFFIX.get(path.suffix.lower())
    if suffix_kind is not None:
        return suffix_kind
    if path.name.lower() in {"dockerfile", "makefile"}:
        return "code"
    if mime and mime.startswith("image/"):
        return "image"
    if mime == "text/markdown":
        return "markdown"
    if mime and mime.startswith("text/"):
        return "text"
    return None


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _empty_content_notice(path: Path) -> str:
    """A reminder for a registered file with nothing in it; never a refusal."""
    try:
        if path.stat().st_size == 0:
            return " Notice: the registered file is empty (0 bytes)."
        entries = files = 0
        if zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as archive:
                infos = archive.infolist()
            entries = len(infos)
            files = sum(1 for info in infos if not info.is_dir())
        elif tarfile.is_tarfile(path):
            with tarfile.open(path) as archive:
                for member in archive:
                    entries += 1
                    if member.isfile():
                        files = 1
                        break
        else:
            return ""
    except (OSError, zipfile.BadZipFile, tarfile.TarError, EOFError):
        return ""
    if files == 0:
        return f" Notice: the archive contains no files (entries: {entries})."
    return ""


def _registration_notices(path: Path, artifact_kind: str | None) -> str:
    """Combined non-blocking registration notices for empty artifacts and local asset refs."""
    return _empty_content_notice(path) + local_asset_notice_from_path(
        path, artifact_kind
    )


# thread_id -> request start (ms) of the run that began the current user turn.
# A turn is not one request: an approval interrupt and its resume are separate
# requests, so a report written before the interrupt predates the request that
# later registers it and was refused as "not generated in this run".
_TURN_START_MS: dict[str, int] = {}


def note_turn_start(configurable: dict) -> int | None:
    """Record and return a fresh turn's start for the session checkpoint."""
    thread_id = str(configurable.get("thread_id") or "")
    raw = configurable.get("__request_start_time_ms__")
    _TURN_START_MS.pop(thread_id, None)
    try:
        started = int(raw)
    except (TypeError, ValueError):
        return None
    if not thread_id or isinstance(raw, bool) or started <= 0:
        return None
    _TURN_START_MS[thread_id] = started
    return started


def _was_written_during_run(path: Path, configurable: dict) -> bool:
    """Best-effort proof that the current turn produced or replaced *path*."""
    raw_started_ms = configurable.get("__request_start_time_ms__")
    if raw_started_ms is None:
        return False
    # The executor supplies the checkpoint value even when it is None, so an
    # older process-local entry cannot extend a fresh turn without a timestamp.
    turn_start = configurable.get(
        "__user_turn_start_time_ms__",
        _TURN_START_MS.get(str(configurable.get("thread_id") or "")),
    )
    if turn_start is not None:
        try:
            raw_started_ms = min(int(raw_started_ms), turn_start)
        except (TypeError, ValueError):
            return False
    try:
        # The request timestamp only has millisecond precision. Treat the
        # entire start millisecond as ambiguous so a pre-existing file written
        # earlier in that same millisecond cannot gain executable provenance.
        first_unambiguous_ns = (int(raw_started_ms) + 1) * 1_000_000
    except (TypeError, ValueError):
        return False
    try:
        return path.stat().st_mtime_ns >= first_unambiguous_ns
    except OSError:
        return False


def build_artifact_tools(
    adapter, *, artifact_store: ArtifactStore | None = None
) -> list[BaseTool]:
    """Build artifact registration tools."""

    async def create_artifact(
        path: str,
        title: str,
        kind: ArtifactKind | None = None,
        config: dict | None = None,
    ) -> str:
        del config
        runtime_config = ensure_config()
        try:
            ctx = await _resolve_context(adapter, runtime_config)
            resolved_entry = await resolve_user_path(path, ctx, purpose="read")
        except WorkspaceError as exc:
            return _path_refused(exc, field="path", next_step=_NEXT_WORKSPACE_FILE)
        resolved = resolved_entry.host
        if not await asyncio.to_thread(resolved.is_file):
            return tool_error(
                "NOT_A_FILE",
                f"Artifact path is not an existing file: {path}",
                _NEXT_WORKSPACE_FILE,
                field="path",
            )

        mime, _ = mimetypes.guess_type(resolved.name)
        artifact_kind = kind if kind is not None else _infer_kind(resolved, mime)
        if artifact_kind is not None and artifact_kind not in KNOWN_KINDS:
            return tool_error(
                "INVALID_ARGUMENT",
                f"Unknown artifact kind: {artifact_kind}",
                f"Pass kind as one of {', '.join(sorted(KNOWN_KINDS))}, or omit it.",
                field="kind",
            )
        notice = await asyncio.to_thread(_registration_notices, resolved, artifact_kind)
        configurable = runtime_config.get("configurable", {})
        store = artifact_store or get_artifact_store()
        provenance = await _provenance_for(resolved, ctx.root, configurable, store)
        is_snapshot, source_path, source_state = _source_binding(resolved, ctx.root)
        existing = None if is_snapshot else await store.find_by_source(ctx.thread_id, resolved)
        current = await asyncio.to_thread(_file_digest, resolved) if existing is not None else None
        if (existing is None or current != existing.sha256) and artifact_kind == "html" and provenance != "tool":
            return tool_error(
                "HTML_NOT_FROM_THIS_RUN",
                "Interactive HTML must be generated and validated during the current run before it can be registered.",
                "Regenerate a self-contained HTML file in this run, or publish a static image/table instead.",
                field="path",
            )
        base_name = _VERSION_PREFIX.sub("", resolved.name)
        if existing is not None:
            if current == existing.sha256:
                # Nothing new was registered; the receipt says so and is no progress.
                return _json(_make_envelope(
                    ok=True, kind="artifact",
                    message=(f"Artifact is unchanged (still version {existing.version}); "
                             "nothing was registered again. The user sees it as a card in the chat; "
                             "do not add a link to it in your reply.") + notice,
                    data={**existing.descriptor(), "unchanged": True},
                ))
            target = ctx.root / layout.ARTIFACTS_DIR / existing.artifact_id / f"v{existing.version + 1}-{base_name}"
            written, err = await _write_snapshot_copy(resolved, target, path)
            if err is not None:
                return err
            digest, size = written
            record = await store.add_version(existing.artifact_id, path=target, sha256=digest, bytes=size)
            return _json(_make_envelope(
                ok=True, kind="artifact",
                message=(f"Updated artifact, now version {record.version}. "
                         "The user sees it as a card in the chat; do not add a link to it in your reply.") + notice,
                data=record.descriptor(),
            ))
        artifact_id = uuid4().hex
        snapshot = ctx.root / layout.ARTIFACTS_DIR / artifact_id / f"v1-{base_name}"
        written, err = await _write_snapshot_copy(resolved, snapshot, path)
        if err is not None:
            return err
        digest, size = written
        record = await store.register(
            thread_id=ctx.thread_id, title=title, kind=artifact_kind, mime=mime,
            path=snapshot, sha256=digest, bytes=size, provenance=provenance,
            artifact_id=artifact_id, source_path=source_path, source_state=source_state,
        )
        return _json(_make_envelope(
            ok=True, kind="artifact",
            # The chat renders this as a card under the reply; a link the model
            # writes as well duplicates it (preview card already shows "Open the report").
            message=(f"Registered artifact version {record.version}. "
                     "The user sees it as a card in the chat; do not add a link to it in your reply.") + notice,
            data=record.descriptor(),
        ))

    async def edit_artifact(
        artifact_id: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,
    ) -> str:
        # Serialise edits to one artifact. Two concurrent calls would each read
        # the bound workspace file, each judge it in sync, and each write it —
        # and the second INSERT would collide on (artifact_id, version).
        async with _edit_lock(artifact_id):
            return await _edit_artifact(
                artifact_id, old_string, new_string, replace_all
            )

    async def _edit_artifact(
        artifact_id: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,
    ) -> str:
        runtime_config = ensure_config()
        thread_id = str(runtime_config.get("configurable", {}).get("thread_id") or "")
        store = artifact_store or get_artifact_store()
        latest = await store.get(artifact_id)
        if latest is None or latest.thread_id != thread_id:
            return tool_error("ARTIFACT_NOT_FOUND", "Artifact not found.",
                              "Use an artifact_id returned by create_artifact in this conversation.",
                              field="artifact_id")
        try:
            content = await asyncio.to_thread(
                Path(latest.path).read_text, encoding="utf-8"
            )
        except (OSError, UnicodeError):
            return tool_error("NOT_TEXT", "Artifact cannot be read as UTF-8 text, so it cannot be edited.",
                              _NEXT_REGENERATE)
        matches = content.count(old_string)
        if matches == 0:
            return tool_error("NO_MATCH", "old_string did not match the current artifact.",
                              "Copy old_string exactly from the current artifact text, then send the edit again.",
                              field="old_string")
        if not old_string:
            return tool_error("INVALID_ARGUMENT", "old_string must not be empty.",
                              "Pass the exact text to replace, with 3-5 lines of context.", field="old_string")
        core = old_string.strip()
        # Preserve tab delimiters (e.g. "\tNA\t" TSV cells) once non-whitespace exists,
        # while catching pure-whitespace strings via `not core`.
        effective = old_string.strip(" \r\n")
        too_broad = (
            (not core and matches > 5)
            or (len(effective) <= 2 and matches > 5)
            or (len(effective) < 4 and effective.isalnum() and matches > 20)
        )
        try:
            ctx = await _resolve_context(adapter, runtime_config)
        except WorkspaceError as exc:
            return _path_refused(exc)
        if matches > 1 and not replace_all:
            has_bound_source = await asyncio.to_thread(_has_live_bound_source, latest, ctx.root)
            return tool_error(
                "AMBIGUOUS_MATCH",
                f"old_string matched {matches} places.",
                _ambiguous_next_step(too_broad, has_bound_source),
                field="old_string",
            )
        if replace_all and too_broad:
            has_bound_source = await asyncio.to_thread(_has_live_bound_source, latest, ctx.root)
            return tool_error(
                "MATCH_TOO_BROAD",
                f"Refusing replace_all=true: old_string ({len(old_string)} chars) "
                f"is too broad for {matches} matches across the artifact.",
                _broad_next_step(has_bound_source),
                field="old_string",
            )
        updated = content.replace(old_string, new_string, -1 if replace_all else 1)
        version = latest.version + 1
        target = (
            ctx.root
            / layout.ARTIFACTS_DIR
            / artifact_id
            / f"v{version}-{_VERSION_PREFIX.sub('', Path(latest.path).name)}"
        )
        digest, byte_count = await asyncio.to_thread(_write_text_snapshot, target, updated)
        record = await store.add_version(artifact_id, path=target, sha256=digest, bytes=byte_count)
        # Snapshot first, version row second, workspace file last. A crash at
        # any point leaves the workspace file holding some version this
        # artifact published, which is what sync_source needs to recognise it
        # as ours and finish the job on the next edit.
        status = await store.sync_source(artifact_id, workspace_root=ctx.root)
        if status == "synced" and record.source_path:
            await asyncio.to_thread(
                ledger.record_file_write, ctx.root, ctx.thread_id, Path(record.source_path), "edit_artifact"
            )
        notice = await asyncio.to_thread(
            format_local_asset_notice, updated, latest.kind
        )
        return _json(
            _make_envelope(
                ok=True,
                kind="artifact",
                message=(
                    f"Created artifact version {record.version}."
                    f"{_SYNC_MESSAGES.get(status, '')}"
                    f"{notice}"
                ),
                data=record.descriptor(),
            )
        )

    return [
        StableStructuredTool.from_function(
            coroutine=create_artifact,
            name="create_artifact",
            description=(
                "Register a complete and validated workspace file as a durable artifact "
                "(document, table, visualization, code, configuration, or self-contained HTML; "
                "not limited to experiment analysis). "
                "Not for: scratch drafts, partial/unchanged outputs, chat summaries (use show_result), "
                "or MS spectra/proteoform views (use visualize). "
                "Do not publish scratch files; pre-existing external HTML is rejected unless generated in this run. "
                "Re-calling on the same workspace path creates v2+ cleanly; do not re-register unchanged files."
            ),
            args_schema=CreateArtifactSchema,
        ),
        StableStructuredTool.from_function(
            coroutine=edit_artifact,
            name="edit_artifact",
            description=(
                "Edit a text artifact by unique find-and-replace (3-5 lines context in old_string), "
                "creating a new version and syncing its workspace file when aligned. "
                "Not for: broad rewrites or updated HTML/reports "
                "(update the file and call create_artifact with the same path)."
            ),
            args_schema=EditArtifactSchema,
        ),
    ]
