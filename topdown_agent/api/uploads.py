"""Receive whole files or 5 MB parts through the uploads endpoint.

With a selected conversation workspace, files and temporary parts live in its
``uploads`` directory. Without one, ordinary deployments retain UPLOAD_DIR or
STUDIO_WORKSPACE/uploads. Demo deployments require a workspace and apply
per-file, per-session, concurrency, and remaining-disk limits.
"""
from __future__ import annotations

import asyncio
import errno
import json
import os
import re
import secrets
import shutil
import stat
import time
import uuid
from pathlib import Path

from fastapi import APIRouter, File, Form, Query, Request, UploadFile
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from starlette.formparsers import MultiPartException, MultiPartParser

from topdown_agent.config.settings import studio_workspace
from topdown_agent.data_kinds import upload_extensions
from topdown_agent.path_bounds import PathBoundsError, check_ident, is_device_name, resolve_within
from topdown_agent.workspace import upload_partials

class _BodyTooLarge(Exception):
    pass


class _UploadFormParser(MultiPartParser):
    """Remember a completed ID field even if a later part is interrupted."""

    upload_id: str | None = None

    def on_part_end(self) -> None:
        super().on_part_end()
        if self.items and self.items[-1][0] == "uploadId" and isinstance(self.items[-1][1], str):
            self.upload_id = self.items[-1][1]


class _UploadRoute(APIRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()

        async def guarded(request: Request):
            if request.method != "POST":
                return await handler(request)
            demo = bool(os.environ.get("STUDIO_DEMO_PRESETS"))
            workspace = await _selected_upload_root(request.query_params.get("thread_id"), demo)
            if isinstance(workspace, JSONResponse):
                return workspace
            upload_id = request.query_params.get("uploadId")
            request_ids = {upload_id} if upload_id else set()
            parser = None
            marker = None
            heartbeat = None
            succeeded = False
            try:
                if demo:
                    length = request.headers.get("content-length")
                    if length is not None:
                        try:
                            if int(length) < 0:
                                raise ValueError
                            if int(length) > DEMO_REQUEST_LIMIT:
                                return _request_limit_response()
                        except ValueError:
                            return JSONResponse({"error": "Invalid Content-Length"}, status_code=400)
                    marker = await asyncio.to_thread(_start_receiving, workspace)
                    heartbeat = asyncio.create_task(_receiving_heartbeat(marker))
                    receive = request._receive
                    received = 0

                    async def limited_receive():
                        nonlocal received
                        message = await receive()
                        received += len(message.get("body", b""))
                        if received > DEMO_REQUEST_LIMIT:
                            raise _BodyTooLarge
                        return message

                    request._receive = limited_receive
                if request.headers.get("content-type", "").lower().startswith("multipart/form-data"):
                    parser = _UploadFormParser(request.headers, request.stream())
                    request._form = await parser.parse()
                else:
                    await request.form()
                form_id = request._form.get("uploadId") if request._form is not None else None
                if isinstance(form_id, str) and form_id:
                    request_ids.add(form_id)
                    if upload_id and upload_id != form_id:
                        return JSONResponse({"error": "Upload IDs do not match"}, status_code=400)
                    upload_id = form_id
                if marker:
                    await asyncio.to_thread(_finish_receiving, workspace, marker, upload_id)
                    marker = None
                response = await handler(request)
                succeeded = response.status_code < 400
                return response
            except _BodyTooLarge:
                return _request_limit_response()
            except MultiPartException as exc:
                return JSONResponse({"detail": exc.message}, status_code=400)
            finally:
                if parser and parser.upload_id:
                    request_ids.add(parser.upload_id)
                if heartbeat:
                    heartbeat.cancel()
                if marker:
                    await asyncio.shield(asyncio.to_thread(_finish_receiving, workspace, marker, None))
                if not succeeded:
                    for failed_id in sorted(request_ids):
                        await asyncio.shield(asyncio.to_thread(_cancel_upload, workspace, failed_id, demo))
                if request._form is not None:
                    await request.close()

        return guarded


router = APIRouter(route_class=_UploadRoute)


ALLOWED_EXTENSIONS = upload_extensions()   # from schemas/data-kinds.json


def _upload_root() -> Path:
    override = os.environ.get("UPLOAD_DIR")
    if override:
        return Path(override)
    return studio_workspace() / "uploads"


# One path component. ext4 caps it at 255 bytes, NTFS at 255 UTF-16 units; a
# UTF-8 byte count is never smaller than the unit count, so bytes satisfy both.
_MAX_FILENAME_LEN = 255

# What no supported file system accepts in a name: Windows-reserved punctuation
# and control characters. Everything else (CJK, spaces, ...) is the user's name.
_UNSAFE_NAME_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def _sanitize_filename(name: str) -> str:
    """Strip directory components (either separator) and the characters no
    file system takes; keep the rest of the name, Unicode included."""
    base = name.replace("\\", "/").rsplit("/", 1)[-1]
    return _UNSAFE_NAME_RE.sub("_", base).rstrip(" .") or "unknown"


def _find_existing(directory: Path, name: str) -> Path | None:
    """The file in ``directory`` that ``name`` would collide with — compared
    case-insensitively, since Windows and macOS treat those names as one."""
    if not directory.is_dir():
        return None
    want = name.casefold()
    for entry in directory.iterdir():
        if entry.name.casefold() == want:
            return entry
    return None


class _PartialMismatch(Exception):
    pass


def _merge_chunks(tmp_dir: Path, final_dir: Path, safe: str, total: int) -> Path | None:
    """Merge the chunks into ``final_dir/safe``. None when that name is already
    taken: the create is an exclusive-create (``xb``), so a concurrent upload
    cannot slip in between a check and the write, and nothing is overwritten."""
    final_dir.mkdir(parents=True, exist_ok=True)
    if _find_existing(final_dir, safe) is not None:
        return None
    dest_path = final_dir / safe
    try:
        with dest_path.open("xb") as out:
            for i in range(total):
                part_path = tmp_dir / f"chunk-{i:05d}"
                flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
                try:
                    descriptor = os.open(part_path, flags)
                except OSError as exc:
                    raise _PartialMismatch from exc
                with os.fdopen(descriptor, "rb") as part:
                    info = os.fstat(part.fileno())
                    identity = (info.st_dev, info.st_ino)
                    key = f"{tmp_dir.name}:{i:05d}"
                    if (not upload_partials.registered_partial(tmp_dir.parent.parent, key, identity)
                            or not upload_partials.partial_matches(part, part_path, identity, info.st_size)):
                        raise _PartialMismatch
                    shutil.copyfileobj(part, out, length=1024 * 1024)
                    if not upload_partials.partial_matches(part, part_path, identity, info.st_size):
                        raise _PartialMismatch
    except FileExistsError:
        return None
    except BaseException:
        dest_path.unlink(missing_ok=True)
        raise
    return dest_path


def _store_single(workspace: Path, safe: str, payload: bytes) -> tuple[int, dict]:
    # Every single-shot upload gets a directory of its own, so the same name
    # twice lands twice and never overwrites.
    try:
        dest_dir = resolve_within(workspace, workspace / uuid.uuid4().hex[:8], "upload directory")
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_path = resolve_within(dest_dir, dest_dir / safe, "upload file")
    except PathBoundsError as exc:
        return 400, {"error": str(exc)}
    try:
        with dest_path.open("xb") as out:
            out.write(payload)
    except FileExistsError:
        return 409, {"error": "A file with this name already exists."}
    return 200, {"path": str(dest_path), "filename": safe, "size_bytes": len(payload)}


def _store_chunk(workspace: Path, uploadId: str, chunk: int, total: int,
                 safe: str, payload: bytes) -> tuple[int, dict]:
    try:
        check_ident(uploadId, "uploadId")
    except PathBoundsError as exc:
        return 400, {"error": str(exc)}
    upload_partials.cleanup_orphan_registrations()
    with upload_partials.capacity_lock(workspace):
        return _store_chunk_locked(workspace, uploadId, chunk, total, safe, payload)


def _write_opened_chunk(
    workspace: Path, part_path: Path, key: str, descriptor: int, payload: bytes, state: list[str],
) -> tuple[int, dict] | None:
    with os.fdopen(descriptor, "wb") as part:
        info = os.fstat(part.fileno())
        identity = (info.st_dev, info.st_ino)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            return 400, {"error": "分块文件身份不一致。 / The chunk file identity is inconsistent."}
        try:
            upload_partials.register_partial(workspace, key, identity)
        except FileExistsError:
            if upload_partials.partial_matches(part, part_path, identity, 0):
                state[0] = "unlink"
            return 409, {"error": "分块登记已存在。 / The chunk registration already exists."}
        except BaseException:
            if upload_partials.partial_matches(part, part_path, identity, 0):
                state[0] = "unlink"
            raise
        try:
            part.write(payload)
            part.flush()
            if not upload_partials.partial_matches(part, part_path, identity, len(payload)):
                state[0] = "cleanup"
                return 400, {"error": "分块文件身份不一致。 / The chunk file identity is inconsistent."}
        except BaseException:
            state[0] = "cleanup"
            raise
    return None


def _write_registered_chunk(
    workspace: Path, part_path: Path, uploadId: str, key: str, descriptor: int, payload: bytes,
) -> tuple[int, dict] | None:
    state = [""]
    try:
        return _write_opened_chunk(workspace, part_path, key, descriptor, payload, state)
    finally:
        if state[0] == "unlink":
            part_path.unlink(missing_ok=True)
        elif state[0] == "cleanup":
            upload_partials.cleanup_normal_chunks(workspace, uploadId)


def _store_chunk_locked(workspace: Path, uploadId: str, chunk: int, total: int,
                        safe: str, payload: bytes) -> tuple[int, dict]:
    try:
        check_ident(uploadId, "uploadId")
        tmp_dir = resolve_within(workspace, workspace / ".chunks" / uploadId, "chunk dir")
        final_dir = resolve_within(workspace, workspace / uploadId, "upload dir")
    except PathBoundsError as exc:
        return 400, {"error": str(exc)}

    tmp_dir.mkdir(parents=True, exist_ok=True)
    part_path = tmp_dir / f"chunk-{chunk:05d}"
    key = f"{uploadId}:{chunk:05d}"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    try:
        descriptor = os.open(part_path, flags, 0o600)
    except FileExistsError:
        return 400, {"error": "分块文件已存在。 / The chunk file already exists."}
    if (err := _write_registered_chunk(workspace, part_path, uploadId, key, descriptor, payload)) is not None:
        return err

    # Any chunk may arrive first; merge only after all directory entries exist.
    if not all(os.path.lexists(tmp_dir / f"chunk-{i:05d}") for i in range(total)):
        return 200, {"uploadId": uploadId, "chunk": chunk, "received": True}

    # Last chunk — merge in order. A name already taken in this upload is a
    # conflict the caller settles (another name or a new uploadId); never
    # overwritten, never silently renamed.
    try:
        dest_path = _merge_chunks(tmp_dir, final_dir, safe, total)
    except (PathBoundsError, _PartialMismatch) as exc:
        upload_partials.cleanup_normal_chunks(workspace, uploadId)
        return 400, {"error": str(exc) or "分块文件身份不一致。 / The chunk file identity is inconsistent."}
    except BaseException:
        upload_partials.cleanup_normal_chunks(workspace, uploadId)
        raise
    if dest_path is None:
        upload_partials.cleanup_normal_chunks(workspace, uploadId)
        return 409, {"error": f"A file named {safe!r} already exists in this upload",
                     "code": "filename_conflict", "filename": safe, "uploadId": uploadId}
    size = dest_path.stat().st_size
    upload_partials.cleanup_normal_chunks(workspace, uploadId)
    return 200, {"path": str(dest_path), "filename": safe, "size_bytes": size, "uploadId": uploadId}


async def _stored(store, *args) -> JSONResponse:
    """Run a store function off the loop; a disk refusal becomes a written error."""
    try:
        status, body = await asyncio.to_thread(store, *args)
    except OSError as exc:
        if exc.errno == errno.ENAMETOOLONG:
            return JSONResponse({"error": "文件名或其存放路径超出文件系统允许的长度，请缩短文件名后重新上传。"}, status_code=400)
        return JSONResponse({"error": f"文件写入失败（{exc.strerror or '磁盘错误'}），请检查磁盘空间后重试。"},
                            status_code=500)
    return JSONResponse(body, status_code=status)


DEMO_FILE_LIMIT = 2 * 1024**3
DEMO_SESSION_LIMIT = 10 * 1024**3
DEMO_DISK_RESERVE = 10 * 1024**3
DEMO_CONCURRENT_LIMIT = 3
# A 5 MiB browser chunk plus room for multipart headers and fields.
DEMO_REQUEST_LIMIT = 6 * 1024**2


def _request_limit_response() -> JSONResponse:
    return JSONResponse({"error": "请求体超过单块上限。 / The request exceeds the chunk limit.",
                         "code": "upload_request_size"}, status_code=413)


def _start_receiving(root: Path) -> Path:
    with upload_partials.capacity_lock(root):
        chunks = resolve_within(root, root / ".chunks", "chunk directory")
        chunks.mkdir(exist_ok=True)
        marker = chunks / f".receiving-{uuid.uuid4().hex}"
        with marker.open("xb"):
            pass
        return marker


async def _receiving_heartbeat(marker: Path) -> None:
    while True:
        await asyncio.sleep(60)
        try:
            await asyncio.to_thread(os.utime, marker, None)
        except FileNotFoundError:
            return


def _finish_receiving(root: Path, marker: Path, upload_id: str | None) -> None:
    with upload_partials.capacity_lock(root):
        if upload_id:
            try:
                check_ident(upload_id, "uploadId")
                partial = resolve_within(root, root / ".chunks" / upload_id, "chunk directory")
                if partial.is_dir() and not partial.is_symlink():
                    os.utime(partial, None)
            except (PathBoundsError, FileNotFoundError):
                pass
        marker.unlink(missing_ok=True)


def _capacity_error(kind: str) -> tuple[int, dict]:
    messages = {
        "file": "单个文件不得超过 2 GB。 / Each file must not exceed 2 GB.",
        "session": "本会话上传文件总量不得超过 10 GB。 / Uploads in this session must not exceed 10 GB in total.",
        "concurrent": "本会话同时进行的上传不得超过 3 个。 / No more than 3 uploads may be in progress in this session.",
        "disk": "上传后磁盘剩余空间必须不少于 10 GB。 / At least 10 GB of disk space must remain after upload.",
        "declared": "已接收文件大小超过声明大小。 / The received file size exceeds its declared size.",
    }
    return (429 if kind == "concurrent" else 413), {"error": messages[kind], "code": "upload_" + kind}


def _demo_store(root: Path, safe: str, source, chunk: int | None,
                total: int | None, upload_id: str | None, declared: int | None) -> tuple[int, dict]:
    """Check capacity and write one part while holding the workspace lock."""
    source.seek(0, os.SEEK_END)
    part_size = source.tell()
    source.seek(0)
    upload_partials.cleanup_orphan_registrations()
    with upload_partials.capacity_lock(root):
        chunks_root = resolve_within(root, root / ".chunks", "chunk directory")
        chunks_root.mkdir(exist_ok=True)
        now = time.time()
        entries = list(chunks_root.iterdir())
        receiving = any(entry.name.startswith(".receiving-") and not entry.is_symlink()
                        and now - entry.stat().st_mtime <= upload_partials.DEMO_PARTIAL_TTL for entry in entries)
        for entry in entries:
            if entry.is_symlink():
                continue
            if now - entry.stat().st_mtime > upload_partials.DEMO_PARTIAL_TTL:
                if entry.name.startswith(".receiving-") and entry.is_file():
                    entry.unlink()
                elif not receiving and entry.is_dir():
                    shutil.rmtree(entry)
                    upload_partials.forget_partial(root, entry.name)
                elif not receiving and entry.name.startswith(".cancelled-"):
                    entry.unlink()
        active = [p for p in chunks_root.iterdir() if p.is_dir() and not p.is_symlink()]
        chunked = chunk is not None and total is not None
        if chunked:
            if not upload_id:
                return 400, {"error": "Missing uploadId"}
            try:
                check_ident(upload_id, "uploadId")
                tmp_dir = resolve_within(root, chunks_root / upload_id, "chunk directory")
                final_dir = resolve_within(root, root / upload_id, "upload directory")
                cancelled = resolve_within(root, chunks_root / f".cancelled-{upload_id}", "cancellation marker")
                if cancelled.exists():
                    return 409, {"error": "上传已取消。 / The upload was cancelled."}
            except PathBoundsError as exc:
                return 400, {"error": str(exc)}
        else:
            tmp_dir = None
            final_dir = resolve_within(root, root / uuid.uuid4().hex[:8], "upload directory")

        def refuse(kind: str) -> tuple[int, dict]:
            if tmp_dir is not None and tmp_dir in active:
                shutil.rmtree(tmp_dir)
            return _capacity_error(kind)

        if chunked and (chunk < 0 or total <= 0 or chunk >= total or declared is None or declared < 0):
            if tmp_dir in active:
                shutil.rmtree(tmp_dir)
            return 400, {"error": "分块信息或声明大小无效。 / Invalid chunk information or declared size."}
        if (tmp_dir is None or tmp_dir not in active) and len(active) >= DEMO_CONCURRENT_LIMIT:
            return _capacity_error("concurrent")
        if part_size > DEMO_FILE_LIMIT or (declared is not None and declared > DEMO_FILE_LIMIT):
            return refuse("file")
        if not chunked and declared is not None and declared != part_size:
            return 400, {"error": "文件实际大小与声明大小不一致。 / The received size does not match the declared size."}

        metadata = None
        if tmp_dir is not None and tmp_dir in active:
            metadata_path = resolve_within(tmp_dir, tmp_dir / "metadata.json", "upload metadata")
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata["name"] != safe or metadata["total"] != total or metadata["declared"] != declared or metadata["next"] != chunk:
                shutil.rmtree(tmp_dir)
                return 400, {"error": "分块信息与先前请求不一致。 / Chunk information differs from the previous request."}
        elif chunked and chunk != 0:
            return 400, {"error": "The first chunk is missing."}
        current = metadata["received"] if metadata else 0
        if current + part_size > DEMO_FILE_LIMIT:
            return refuse("file")
        if declared is not None and current + part_size > declared:
            return refuse("declared")

        # Count completed files and reserve each partial upload's declared total.
        committed = 0
        for parent, dirs, files in os.walk(root, followlinks=False):
            dirs[:] = [d for d in dirs if d != ".chunks" and not (Path(parent) / d).is_symlink()]
            for name in files:
                path = Path(parent) / name
                if name != ".capacity-lock" and not path.is_symlink():
                    committed += path.stat().st_size
        reserved = 0
        remaining_disk = 0
        for entry in active:
            metadata_path = resolve_within(entry, entry / "metadata.json", "upload metadata")
            meta = json.loads(metadata_path.read_text(encoding="utf-8"))
            reserved += meta["declared"]
            if entry != tmp_dir:
                remaining_disk += meta["declared"] - meta["received"]
        projected = committed + reserved + (0 if metadata else (declared if chunked else part_size))
        if projected > DEMO_SESSION_LIMIT:
            return refuse("session")
        # Completed parts are already included in disk_usage; reserve the rest.
        disk_needed = remaining_disk + (declared - current if chunked else part_size)
        if shutil.disk_usage(root).free - disk_needed < DEMO_DISK_RESERVE:
            return refuse("disk")
        if chunked:
            assert tmp_dir is not None and declared is not None
            if chunk + 1 == total and current + part_size != declared:
                if tmp_dir in active:
                    shutil.rmtree(tmp_dir)
                return 400, {"error": "文件实际大小与声明大小不一致。 / The received size does not match the declared size."}
            if metadata is None:
                try:
                    tmp_dir.mkdir(exist_ok=False)
                except FileExistsError:
                    return 400, {"error": "分块目录已存在。 / The partial directory already exists."}
            discard_partial = False
            try:
                staging = tmp_dir / "file.part"
                if staging.is_symlink():
                    shutil.rmtree(tmp_dir, ignore_errors=True)
                    return 400, {"error": "分块文件位置无效。 / The partial file location is invalid."}
                part_path = resolve_within(tmp_dir, staging, "partial file")
                identity = (metadata.get("device"), metadata.get("inode")) if metadata else None
                flags = os.O_RDWR | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
                if metadata is None:
                    flags |= os.O_CREAT | os.O_EXCL
                try:
                    descriptor = os.open(part_path, flags, 0o600)
                except OSError as exc:
                    shutil.rmtree(tmp_dir, ignore_errors=True)
                    if exc.errno == errno.ENOSPC:
                        return _capacity_error("disk")
                    return 400, {"error": "分块文件不可用。 / The partial file is unavailable."}
                with os.fdopen(descriptor, "r+b") as out:
                    if identity is None:
                        created = os.fstat(out.fileno())
                        identity = (created.st_dev, created.st_ino)
                        try:
                            upload_partials.register_partial(root, upload_id, identity)
                        except FileExistsError:
                            discard_partial = True
                            return 400, {"error": "分块登记已存在。 / The partial registration already exists."}
                    if (not upload_partials.registered_partial(root, upload_id, identity)
                            or not upload_partials.partial_matches(out, part_path, identity, current)):
                        discard_partial = True
                        return 400, {"error": "分块文件身份不一致。 / The partial file identity is inconsistent."}
                    out.seek(0, os.SEEK_END)
                    shutil.copyfileobj(source, out, length=1024 * 1024)
                    out.flush()
                    if not upload_partials.partial_matches(out, part_path, identity, current + part_size):
                        discard_partial = True
                        return 400, {"error": "分块文件身份不一致。 / The partial file identity is inconsistent."}
                    if chunk + 1 < total:
                        metadata_path = resolve_within(tmp_dir, tmp_dir / "metadata.json", "upload metadata")
                        metadata_path.write_text(json.dumps({"name": safe, "total": total,
                            "declared": declared, "received": current + part_size, "next": chunk + 1,
                            "device": identity[0], "inode": identity[1]}), encoding="utf-8")
                        os.utime(tmp_dir, None)
                        return 200, {"uploadId": upload_id, "chunk": chunk, "received": True}
                    final_dir.mkdir(parents=True, exist_ok=True)
                    if _find_existing(final_dir, safe) is not None:
                        return 409, {"error": f"A file named {safe!r} already exists in this upload", "code": "filename_conflict"}
                    dest = resolve_within(final_dir, final_dir / safe, "upload file")
                    try:
                        os.link(part_path, dest, follow_symlinks=False)
                    except FileExistsError:
                        return 409, {"error": f"A file named {safe!r} already exists in this upload", "code": "filename_conflict"}
                    except OSError as exc:
                        if exc.errno not in (errno.EPERM, errno.EACCES, errno.EXDEV, errno.ENOTSUP, errno.ENOSYS, errno.EINVAL):
                            raise
                        if not upload_partials.partial_matches(out, part_path, identity, current + part_size):
                            return 400, {"error": "分块文件身份不一致。 / The partial file identity is inconsistent."}
                        if shutil.disk_usage(root).free - remaining_disk - declared < DEMO_DISK_RESERVE:
                            return _capacity_error("disk")
                        try:
                            out.seek(0)
                            with dest.open("xb") as target:
                                shutil.copyfileobj(out, target, length=1024 * 1024)
                        except FileExistsError:
                            return 409, {"error": f"A file named {safe!r} already exists in this upload", "code": "filename_conflict"}
                        except BaseException:
                            dest.unlink(missing_ok=True)
                            raise
                        if not upload_partials.partial_matches(out, part_path, identity, current + part_size):
                            dest.unlink(missing_ok=True)
                            return 400, {"error": "分块文件身份不一致。 / The partial file identity is inconsistent."}
                    else:
                        if not (upload_partials.partial_matches(out, part_path, identity, current + part_size, 2)
                                and upload_partials.partial_matches(out, dest, identity, current + part_size, 2)):
                            dest.unlink(missing_ok=True)
                            return 400, {"error": "分块文件身份不一致。 / The partial file identity is inconsistent."}
                return 200, {"path": str(dest), "filename": safe, "size_bytes": current + part_size, "uploadId": upload_id}
            except OSError as exc:
                discard_partial = True
                shutil.rmtree(tmp_dir, ignore_errors=True)
                if exc.errno == errno.ENOSPC:
                    return _capacity_error("disk")
                raise
            except BaseException:
                discard_partial = True
                shutil.rmtree(tmp_dir, ignore_errors=True)
                raise
            finally:
                if chunk + 1 == total or discard_partial:
                    shutil.rmtree(tmp_dir, ignore_errors=True)
                    upload_partials.forget_partial(root, upload_id)
        final_dir.mkdir()
        dest = final_dir / safe
        try:
            with dest.open("xb") as out:
                shutil.copyfileobj(source, out, length=1024 * 1024)
        except OSError as exc:
            dest.unlink(missing_ok=True)
            if exc.errno == errno.ENOSPC:
                return _capacity_error("disk")
            raise
        except BaseException:
            dest.unlink(missing_ok=True)
            raise
        return 200, {"path": str(dest), "filename": safe, "size_bytes": part_size}


async def _selected_upload_root(thread_id: str | None, demo: bool) -> Path | JSONResponse:
    if demo and not thread_id:
        return JSONResponse({"error": "开始会话后可上传文件。 / Start a session before uploading files."}, status_code=400)
    if thread_id:
        from topdown_agent.api.deps import get_thread_store
        store = get_thread_store()
        await store.initialize()
        record = await store.get_thread(thread_id)
        if record and record.workspace_root:
            try:
                return await asyncio.to_thread(resolve_within, record.workspace_root,
                                               Path(record.workspace_root) / "uploads", "upload directory")
            except (PathBoundsError, OSError, RuntimeError) as exc:
                return JSONResponse({"error": str(exc)}, status_code=400)
        if demo:
            return JSONResponse({"error": "会话工作区不可用。 / The session workspace is unavailable."}, status_code=400)
    return _upload_root()


def _cancel_upload(root: Path, upload_id: str, demo: bool) -> tuple[int, dict]:
    try:
        check_ident(upload_id, "uploadId")
        if demo:
            with upload_partials.capacity_lock(root):
                chunks = resolve_within(root, root / ".chunks", "chunk directory")
                chunks.mkdir(exist_ok=True)
                partial = resolve_within(root, chunks / upload_id, "chunk directory")
                marker = resolve_within(root, chunks / f".cancelled-{upload_id}", "cancellation marker")
                marker.touch()
                if partial.is_dir():
                    shutil.rmtree(partial)
                upload_partials.forget_partial(root, upload_id)
        else:
            resolve_within(root, root / ".chunks" / upload_id, "chunk directory")
            if root.is_dir():
                with upload_partials.capacity_lock(root):
                    upload_partials.cleanup_normal_chunks(root, upload_id)
            else:
                upload_partials.cleanup_normal_chunks(root, upload_id)
    except PathBoundsError as exc:
        return 400, {"error": str(exc)}
    return 200, {"cancelled": True}


@router.delete("/uploads")
async def cancel_upload(uploadId: str = Query(...), thread_id: str | None = Query(None)) -> JSONResponse:
    demo = bool(os.environ.get("STUDIO_DEMO_PRESETS"))
    workspace = await _selected_upload_root(thread_id, demo)
    if isinstance(workspace, JSONResponse):
        return workspace
    return await _stored(_cancel_upload, workspace, uploadId, demo)


@router.post("/uploads")
async def upload(
    file: UploadFile = File(...),
    filename: str | None = Form(None),
    chunk: int | None = Form(None),
    totalChunks: int | None = Form(None),
    uploadId: str | None = Form(None),
    totalSize: int | None = Form(None),
    thread_id: str | None = Query(None),
) -> JSONResponse:
    """Receive a file (whole) or a chunk; merge on last chunk."""
    name = filename or file.filename or "unknown"
    safe = _sanitize_filename(name)
    if len(safe.encode("utf-8")) > _MAX_FILENAME_LEN:
        return JSONResponse(
            {"error": f"文件名过长：文件名按 UTF-8 字节计算，上限为 {_MAX_FILENAME_LEN} 字节"
                      "（一个汉字占 3 字节，约 85 个汉字）。请缩短文件名后重新上传。"},
            status_code=400)
    if is_device_name(os.path.basename(name.replace("\\", "/"))):
        return JSONResponse({"error": "filename is a reserved device name"}, status_code=400)
    ext = Path(name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        return JSONResponse({"error": f"Unsupported file type: {ext}. Allowed: {sorted(ALLOWED_EXTENSIONS)}"}, status_code=400)

    demo = bool(os.environ.get("STUDIO_DEMO_PRESETS"))
    workspace = await _selected_upload_root(thread_id, demo)
    if isinstance(workspace, JSONResponse):
        return workspace

    if chunk == 0 and not uploadId:
        uploadId = secrets.token_hex(8)
    if demo:
        try:
            return await _stored(_demo_store, workspace, safe, file.file, chunk, totalChunks, uploadId, totalSize)
        except PathBoundsError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
    payload = await file.read()
    if chunk is None or totalChunks is None:
        return await _stored(_store_single, workspace, safe, payload)
    if not uploadId:
        return JSONResponse({"error": "Missing uploadId"}, status_code=400)
    return await _stored(_store_chunk, workspace, uploadId, chunk, totalChunks, safe, payload)
