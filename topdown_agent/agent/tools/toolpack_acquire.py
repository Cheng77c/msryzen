"""acquire: after approval the platform downloads or imports a pack's program as a background task.

The model never downloads anything itself (05-tool-packs §6.4). The worker verifies
the declared sha256 before anything reaches the tools root, unpacks into a staging
directory beside it and moves the finished directory into place in one rename, so a
failure leaves no half-installed version. A ``manual`` source pauses the task in
``awaiting_user`` (case ③) until the user provides the file or links the program.
"""
from __future__ import annotations

import hashlib
import re
import shutil
import tempfile
import threading
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from langchain_core.runnables import RunnableConfig

from topdown_agent import platform_layer
from topdown_agent.agent.tools._shared import _make_envelope, error_envelope
from topdown_agent.agent.tools.file_ops import _resolve_workspace
from topdown_agent.agent.tools.toolpack_approval import stale_against_approval
from topdown_agent.agent.tools.toolpack_catalog import I18N_KEYS, build_plan_sync, tools_root
from topdown_agent.agent.tools.toolpack_link import LinkError, copy_program_file, validate_program_file
from topdown_agent.launcher import offline_packs
from topdown_agent.launcher.restricted_acquire import AcquireError
from topdown_agent.platform_layer import file_lock
from topdown_agent.repos.tool_tasks import AWAITING_USER
from topdown_agent.runtime.tool_tasks import ToolTaskContext, ToolTaskManager, get_tool_task_manager
from topdown_agent.service import bounded_walk, sac, tool_status, tool_supply

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_FILE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]{0,200}$")
_CHUNK = 1 << 20
_DOWNLOAD_TIMEOUT_S = 60.0
_TERMINAL = frozenset({"completed", "failed", "cancelled"})
_CLAIMS: set[str] = set()
_CLAIMS_LOCK = threading.Lock()
MANUAL_DOWNLOAD = "manual_download"
_NEXT_PLAN = "Call register_toolpack(action='plan', suite=...) and follow its next_action."


def task_manager() -> ToolTaskManager:
    """The process task manager (tests substitute one bound to a temporary database)."""
    return get_tool_task_manager()


def _open_download_stream(url: str) -> Any:
    """Open the declared download; reached only inside an approved acquisition worker."""
    return urllib.request.urlopen(urllib.request.Request(url, method="GET"), timeout=_DOWNLOAD_TIMEOUT_S)


@dataclass(frozen=True, slots=True)
class AcquireWork:
    """Everything the worker needs, fixed at submission (and shown on the approval card)."""

    suite_id: str
    version: str
    source: str
    tools_root: Path
    sha256: str | None
    url: str | None = None
    file_name: str | None = None
    archive_path: str | None = None
    terms_url: str | None = None
    instructions: str | None = None
    payload_sha256: str | None = None
    suite_sha256: str | None = None
    host_platform: str | None = None

    @property
    def target(self) -> str:
        return f"{self.suite_id}@{self.version}"


def _fail(code: str, message: str, next_step: str) -> AcquireError:
    return AcquireError(code, message, next_step=next_step)


def _await_manual_file(work: AcquireWork, ctx: ToolTaskContext) -> None:
    ctx.request_user_action(
        reason=MANUAL_DOWNLOAD, message=I18N_KEYS["task_awaiting_user"],
        payload={"suite_id": work.suite_id, "version": work.version, "expected_file": work.file_name,
                 "expected_sha256": work.sha256, "download_url": work.url, "license_url": work.terms_url,
                 "instructions": work.instructions},
        next_step=("The user downloads the file after accepting the license; then resume with "
                   "action='acquire', task_id and archive_path, or link the installed program."),
        official_url=work.url, license_url=work.terms_url,
    )


def _download(work: AcquireWork, dest: Path, ctx: ToolTaskContext) -> None:
    ctx.set_stage("downloading", f"Downloading {work.target}")
    done = 0
    with _open_download_stream(str(work.url)) as resp, dest.open("wb") as out:
        while chunk := resp.read(_CHUNK):
            ctx.check_cancelled()
            out.write(chunk)
            done += len(chunk)
            ctx.report_progress(done, None)


def _copy_archive(work: AcquireWork, dest: Path, ctx: ToolTaskContext) -> str:
    """Copy the user's file through its checked descriptor; only the copy is hashed and unpacked."""
    ctx.set_stage("verifying", f"Reading the provided file for {work.target}")
    try:
        return copy_program_file(work.archive_path, dest, "archive_path").sha256
    except LinkError as exc:
        raise _fail(exc.code, str(exc), "Provide the real downloaded file by its absolute path.") from exc


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stage_pack(work: AcquireWork, pack: Path, ctx: ToolTaskContext) -> str:
    """Fetch the declared file into ``pack/env``, verify it and unpack it to ``pack/payload``."""
    env = pack / "env"
    env.mkdir(parents=True)
    file_path = env / str(work.file_name)
    (_copy_archive if work.archive_path else _download)(work, file_path, ctx)
    ctx.set_stage("verifying", f"Verifying sha256 for {work.target}")
    actual = _sha256_file(file_path)
    if actual != work.sha256:
        raise _fail("SHA256_MISMATCH", f"sha256 of {work.file_name} is {actual}, the pack declares {work.sha256}.",
                    "Nothing was installed. Obtain the file again from the declared source and retry.")
    ctx.set_stage("extracting", f"Unpacking {work.target}")
    offline_packs._unpack_fetch_payloads(pack)
    return actual


def _refuse_present(work: AcquireWork) -> Path:
    dest = work.tools_root / work.suite_id / work.version
    if dest.exists() or dest.is_symlink():
        raise _fail("TOOLPACK_ALREADY_ACQUIRED", f"{work.target} is already present at {dest}.",
                    "Use the installed copy; remove it first to acquire it again.")
    return dest


def _verify_fetch_payload_files(staged_pack: Path, meta: Mapping[str, Any], work: AcquireWork) -> None:
    suite_path = staged_pack / "suite.yml"
    suite_ok = (
        bool(work.suite_sha256)
        and str(meta.get("suite_sha256") or "").lower() == work.suite_sha256
        and not suite_path.is_symlink()
        and suite_path.is_file()
        and _sha256_file(suite_path) == work.suite_sha256
    )
    if not suite_ok:
        raise offline_packs.OfflineImportError(
            f"Offline pack suite.yml for {work.target} does not match the registered pack.",
            error_code="OFFLINE_PACK_REJECTED",
            next_step="Nothing was installed; obtain an offline pack built from the registered suite.",
        )
    env_files = meta.get("env_files")
    payload_path = staged_pack / "env" / str(work.file_name)
    valid_list = (
        isinstance(env_files, list)
        and len(env_files) == 1
        and isinstance(env_files[0], Mapping)
        and env_files[0].get("path") == work.file_name
        and str(env_files[0].get("sha256") or "").lower() == work.payload_sha256
    )
    if not valid_list or payload_path.is_symlink() or not payload_path.is_file():
        raise offline_packs.OfflineImportError(
            f"Offline pack payload for {work.target} does not match declared file "
            f"{work.file_name} ({work.payload_sha256}).",
            error_code="SHA256_MISMATCH",
            next_step="Nothing was installed; obtain an offline pack built from the declared fetch source.",
        )
    if (actual := _sha256_file(payload_path)) != work.payload_sha256:
        raise offline_packs.OfflineImportError(
            f"sha256 of {work.file_name} inside offline pack is {actual}, the pack declares {work.payload_sha256}.",
            error_code="SHA256_MISMATCH",
            next_step="Nothing was installed; obtain an intact offline pack.",
        )


def _verify_offline_pack_before_unpack(
    staged_pack: Path,
    meta: Mapping[str, Any],
    work: AcquireWork,
) -> None:
    """Verify approved identity and (for fetch suites) registered suite.yml + payload sha256 before unpack/SAC."""
    got_id, got_ver = str(meta.get("id") or ""), str(meta.get("version") or "")
    if (got_id, got_ver) != (work.suite_id, work.version):
        raise offline_packs.OfflineImportError(
            f"The archive holds {got_id}@{got_ver}, not the approved {work.target}.",
            error_code="OFFLINE_PACK_MISMATCH",
            next_step="Nothing was installed; obtain the offline pack of the approved version.",
        )
    if not work.payload_sha256:
        return
    if meta.get("backend") != "fetch":
        raise offline_packs.OfflineImportError(
            f"Offline pack for {work.target} has backend {meta.get('backend')!r}, expected 'fetch'.",
            error_code="OFFLINE_PACK_REJECTED",
            next_step="Nothing was installed; obtain a fetch offline pack for this suite.",
        )
    if work.host_platform and meta.get("platform") != work.host_platform:
        raise offline_packs.OfflineImportError(
            f"Offline pack for {work.target} targets {meta.get('platform')!r}, not {work.host_platform!r}.",
            error_code="OFFLINE_PACK_MISMATCH",
            next_step="Nothing was installed; obtain the offline pack for this platform.",
        )
    _verify_fetch_payload_files(staged_pack, meta, work)


def _import_offline_pack(work: AcquireWork, ctx: ToolTaskContext) -> dict[str, Any]:
    """Unpack into a private root, keep it only if the archive is the approved suite@version."""
    dest = _refuse_present(work)
    ctx.set_stage("verifying", f"Verifying the offline pack for {work.target}")
    stage = Path(tempfile.mkdtemp(dir=work.tools_root, prefix=".acquire-stage-"))
    try:
        try:
            # The archive is copied once, through the descriptor that was checked, into the private
            # stage; that copy is hashed against the approved sha256 and is the only file unpacked.
            (stage / "in").mkdir()
            copy = stage / "in" / Path(str(work.archive_path)).name
            if (got := copy_program_file(work.archive_path, copy, "archive_path").sha256) != work.sha256:
                raise _fail("SHA256_MISMATCH", f"sha256 of {copy.name} is {got}, the approved one is {work.sha256}.",
                            "Nothing was installed; the file changed after approval. Acquire it again.")
            ctx.set_stage("extracting", f"Importing {work.target}")
            res = offline_packs.import_offline_pack(
                copy,
                tools_root=stage / "root",
                expected_sha256=work.sha256,
                staging=True,
                before_unpack=lambda staged, meta: _verify_offline_pack_before_unpack(staged, meta, work),
            )
        except (LinkError, offline_packs.OfflineImportError) as exc:
            code = getattr(exc, "error_code", None) or "OFFLINE_PACK_REJECTED"
            next_step = getattr(exc, "next_step", None) or "Nothing was installed; obtain an intact offline pack."
            raise _fail(code, str(exc), next_step) from exc
        if (res.suite_id, res.version) != (work.suite_id, work.version):
            raise _fail("OFFLINE_PACK_MISMATCH", f"The archive holds {res.suite_id}@{res.version}, not the approved "
                        f"{work.target}.", "Nothing was installed; obtain the offline pack of the approved version.")
        staged_pack = stage / "root" / work.suite_id / work.version
        ctx.set_stage("reloading", f"Installing {work.target}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        staged_pack.rename(dest)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    tool_supply.changed()
    tool_status.invalidate()
    return {"suite_id": work.suite_id, "version": work.version, "install_dir": str(dest),
            "sha256": work.sha256, "source": work.source, "status": "imported"}


def _install_locked(work: AcquireWork, ctx: ToolTaskContext) -> dict[str, Any]:
    if work.source == "offline_pack":
        return _import_offline_pack(work, ctx)
    dest = _refuse_present(work)
    stage = Path(tempfile.mkdtemp(dir=work.tools_root, prefix=".acquire-stage-"))
    try:
        actual = _stage_pack(work, stage / "pack", ctx)
        try:
            sac.preflight_import([stage / "pack"], label=work.target)
        except sac.SacPreflightError as exc:
            raise _fail(exc.error_code, str(exc), exc.next_step) from exc
        ctx.set_stage("reloading", f"Installing {work.target}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        (stage / "pack").rename(dest)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    tool_supply.changed()
    tool_status.invalidate()
    return {"suite_id": work.suite_id, "version": work.version, "install_dir": str(dest),
            "sha256": actual, "source": work.source}


def run_acquire_worker(work: AcquireWork, ctx: ToolTaskContext) -> dict[str, Any]:
    """Background body: pause for the user, or verify and install under a per-version lock."""
    ctx.check_cancelled()
    if platform_layer.is_elevated_windows_process():
        raise _fail(
            offline_packs.ELEVATED_IMPORT_ERROR_CODE,
            offline_packs.ELEVATED_IMPORT_MESSAGE,
            offline_packs.ELEVATED_IMPORT_NEXT_STEP,
        )
    if work.source == "manual" and not work.archive_path:
        _await_manual_file(work, ctx)
    work.tools_root.mkdir(parents=True, exist_ok=True)
    try:
        with file_lock.exclusive(work.tools_root / f".acquire-{work.target}.lock", timeout=0.0):
            return _install_locked(work, ctx)
    except file_lock.LockTimeout as exc:
        raise _fail("ACQUIRE_IN_PROGRESS", f"Another acquisition of {work.target} is running.",
                    "Wait for it to finish.") from exc


def _declared_fetch_target(plan: dict[str, Any]) -> tuple[str, str] | dict[str, Any]:
    sha = str(plan.get("sha256") or "")
    name = str(plan.get("file") or Path(str(plan.get("url") or "").split("?", 1)[0]).name)
    if not _HEX64_RE.fullmatch(sha) or not _FILE_RE.fullmatch(name):
        return error_envelope("SHA256_NOT_DECLARED", f"{plan['suite_id']} declares no sha256 and file name "
                              "to verify against, so nothing can be acquired.", "Link an installed program instead.")
    return sha, name


def _offline_pack_work(plan: dict[str, Any], args: Any, root: Path) -> AcquireWork | dict[str, Any]:
    name = Path(str(args.archive_path)).name
    if not (name.startswith(f"{plan['suite_id']}@{plan['version']}-") and name.endswith(".tar.zst")):
        return error_envelope("OFFLINE_PACK_MISMATCH",
                              f"{name} is not an offline pack of {plan['suite_id']}@{plan['version']}.",
                              "Provide <suite>@<version>-<platform>.tar.zst.", field="archive_path")
    payload_sha: str | None = None
    payload_file: str | None = None
    suite_sha: str | None = None
    if plan.get("declared_source") == "fetch":
        declared = _declared_fetch_target(plan)
        if isinstance(declared, dict):
            return declared
        payload_sha, payload_file = declared
        raw_suite_sha = str(plan.get("suite_sha256") or "").lower()
        if not _HEX64_RE.fullmatch(raw_suite_sha):
            return error_envelope("SHA256_NOT_DECLARED", f"{plan['suite_id']} has no readable suite.yml digest.",
                                  "Link an installed program instead.")
        suite_sha = raw_suite_sha
    return AcquireWork(
        plan["suite_id"], plan["version"], "offline_pack", root, None, file_name=payload_file,
        archive_path=args.archive_path, payload_sha256=payload_sha, suite_sha256=suite_sha,
        host_platform=plan.get("host_platform"),
    )


def _work_from_plan(plan: dict[str, Any], args: Any) -> AcquireWork | dict[str, Any]:
    """The work a plan allows, or the refusal; every refusal happens before any task exists."""
    source, root = str(plan["source"]), tools_root()
    if root is None:
        return error_envelope("NO_TOOLS_ROOT", "This installation has no tools directory configured.",
                              "Tell the user acquisition is unavailable here; link an installed program instead.")
    if source == "offline_pack":
        return _offline_pack_work(plan, args, root)
    if source == "link":
        return error_envelope("ACQUIRE_NOT_DECLARED", f"{plan['suite_id']} declares no download for this platform.",
                              "Find the installed program with action='detect', then action='link'.")
    if source in ("pixi", "build"):
        return error_envelope("OFFLINE_PACK_REQUIRED", f"{plan['suite_id']} is installed from an offline pack.",
                              "Ask the user for the offline pack file and pass it as archive_path.")
    declared = _declared_fetch_target(plan)
    if isinstance(declared, dict):
        return declared
    sha, name = declared
    url = plan.get("url")
    if source == "fetch" and not args.archive_path and not str(url or "").startswith("https://"):
        return error_envelope("INVALID_URL", f"{plan['suite_id']} declares no https download.", _NEXT_PLAN)
    return AcquireWork(plan["suite_id"], plan["version"], source, root, sha, url, name,
                       args.archive_path, plan.get("terms_url"), plan.get("instructions"))


async def prepare_acquire(adapter: Any, config: RunnableConfig | None, args: Any) -> AcquireWork | dict[str, Any]:
    """Resolve and check an acquisition without touching the network (shared with the approval card)."""
    if platform_layer.is_elevated_windows_process():
        return error_envelope(
            offline_packs.ELEVATED_IMPORT_ERROR_CODE,
            offline_packs.ELEVATED_IMPORT_MESSAGE,
            offline_packs.ELEVATED_IMPORT_NEXT_STEP,
        )
    if not (args.suite or args.tool):
        return error_envelope("INVALID_ARGS", "acquire needs suite or tool.", "Pass suite='<suite id>'.",
                              field="suite")
    ws = await _resolve_workspace(adapter, config)
    plan = await bounded_walk.to_thread(build_plan_sync, Path(ws.root), args)
    if not plan["found"]:
        return error_envelope("TOOLPACK_NOT_FOUND", f"No registered pack matches {plan['suite_id']!r}.",
                              "Draft a pack for a new tool with action='scaffold'.", field="suite")
    work = _work_from_plan(plan, args)
    if isinstance(work, AcquireWork) and work.source == "offline_pack":
        try:
            file = await bounded_walk.to_thread(validate_program_file, work.archive_path, "archive_path")
        except LinkError as exc:
            return error_envelope(exc.code, str(exc), "Name the real offline pack file by its absolute path.",
                                  field="archive_path")
        work = replace(work, sha256=file.sha256)
    return work


async def in_flight(mgr: ToolTaskManager, target: str) -> Any | None:
    return next((t for t in await mgr.list_tasks_async()
                 if t.kind == "pack_acquire" and target in t.targets and t.status not in _TERMINAL), None)


def claim(target: str) -> bool:
    with _CLAIMS_LOCK:
        if target in _CLAIMS:
            return False
        _CLAIMS.add(target)
        return True


def release(target: str) -> None:
    with _CLAIMS_LOCK:
        _CLAIMS.discard(target)


def _resumable(busy: Any, task_id: str, thread_id: str | None) -> bool:
    """Only this thread's own acquisition that waits for a manual download resumes from here."""
    return (busy is not None and busy.task_id == task_id and busy.status == AWAITING_USER
            and busy.awaiting_reason == MANUAL_DOWNLOAD and bool(thread_id) and busy.thread_id == thread_id)


async def _start(mgr: ToolTaskManager, work: AcquireWork, args: Any, config: RunnableConfig | None) -> Any:
    busy = await in_flight(mgr, work.target)
    cfg = (config or {}).get("configurable") or {}
    thread_id = str(cfg.get("thread_id") or "") or None
    if args.task_id:
        if not _resumable(busy, args.task_id, thread_id):
            return error_envelope("TASK_NOT_RESUMABLE", f"Task {args.task_id!r} is not this conversation's "
                                  f"acquisition of {work.target} waiting for a download.",
                                  "Start a new acquisition without task_id.", field="task_id")
        return await mgr.resume_async(args.task_id, lambda ctx: run_acquire_worker(work, ctx))
    if busy is not None:
        return error_envelope("ACQUIRE_IN_PROGRESS", f"Acquisition of {work.target} is already {busy.status}.",
                              "Wait for that task; resume a waiting one with task_id.",
                              data={"task_id": busy.task_id, "status": busy.status})
    return await mgr.submit_async(
        "pack_acquire", (work.target,), lambda ctx: run_acquire_worker(work, ctx),
        message=f"Queued acquisition of {work.target}",
        thread_id=thread_id, request_id=str(cfg.get("request_id") or "") or None,
    )


async def action_acquire(adapter: Any, config: RunnableConfig | None, args: Any) -> dict[str, Any]:
    """Submit (or resume) the approved acquisition; at most one task per suite@version."""
    work = await prepare_acquire(adapter, config, args)
    if isinstance(work, dict):
        return work
    target_dir = str(work.tools_root / work.suite_id / work.version)
    if (stale := stale_against_approval({"toolpack_sha256": work.sha256 or "", "toolpack_target": target_dir})):
        return stale
    if not claim(work.target):
        return error_envelope("ACQUIRE_IN_PROGRESS", f"Acquisition of {work.target} is being submitted.",
                              "Wait for that task.")
    try:
        snap = await _start(task_manager(), work, args, config)
    finally:
        release(work.target)
    if isinstance(snap, dict):
        return snap
    return _make_envelope(
        ok=True, kind="toolpack_acquire_submitted",
        message=f"Acquisition task {snap.task_id} for {work.target} is {snap.status}; a notice follows when it "
                f"completes, fails or needs the user.",
        data={"task_id": snap.task_id, "status": snap.status, "target": work.target, "source": work.source,
              "sha256": work.sha256, "target_dir": target_dir},
    )
