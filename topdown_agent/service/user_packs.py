"""Packs a user registers from a local folder (tool management design §2.4).

A picked folder is inspected read-only, optionally run once on its own example,
then copied into the registry's `toolpacks/<name>` (`tool_settings.user_packs_dir`) through a
`<name>.tmp-*` staging directory and one rename. The registry admits these packs
by the workspace-pack rules (toolpacks.load_user_pack); inspection reports the
same rules up front, in words a user reads.

`register` is that whole sequence, shared by the settings page's REST endpoint
and the agent's register_toolpack tool.

Sync file IO except `smoke` and `register`: call through asyncio.to_thread from async code.
"""
from __future__ import annotations

from . import bounded_walk

import asyncio
import dataclasses
import os
import re
import shutil
import stat
import subprocess
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal


from topdown_agent import wine_display
from topdown_agent.path_bounds import is_link_or_junction, is_within
from topdown_agent.platform_layer import fs
from topdown_agent.runtime import run_records

from . import (
    declarative, pack_verification, registry, tool_catalog, tool_settings, tool_status, tooldefs,
    toolpacks, toolsandbox,
)
from .pack_check import EXAMPLE_PROBE_KEYS, SMOKE_SKIPPED, SmokeResult, smoke_run
from .specs import TOOL_SPECS

NO_SERVICE = "执行服务没有就绪，跳过示例试跑"

def _bound_bilingual_errors(
    zh_list: list[str],
    en_list: list[str],
    *,
    base_overflow: int = 0,
) -> tuple[list[str], list[str]]:
    """Apply bounded count and character limits while keeping (zh, en) aligned 1-to-1."""
    max_errors = declarative.MAX_STATIC_ERRORS
    max_chars = declarative.MAX_STATIC_ERROR_CHARS
    pairs = list(dict.fromkeys((str(z), str(e)) for z, e in zip(zh_list, en_list) if z or e))
    base_extra = max(0, int(base_overflow))
    if not pairs:
        if base_extra:
            return [f"……（另有 {base_extra} 条错误已省略）"], [f"... (+{base_extra} more error(s) omitted)"]
        return [], []
    if len(pairs) <= max_errors and not base_extra:
        if (sum(len(z) for z, _ in pairs) <= max_chars
                and sum(len(e) for _, e in pairs) <= max_chars):
            return [z for z, _ in pairs], [e for _, e in pairs]
    if len(pairs) == 1 and not base_extra:
        z, e = pairs[0]
        clip = " ... [truncated]"
        z_out = z if len(z) <= max_chars else z[: max(0, max_chars - len(clip))] + clip
        e_out = e if len(e) <= max_chars else e[: max(0, max_chars - len(clip))] + clip
        return [z_out], [e_out]

    kept_zh: list[str] = []
    kept_en: list[str] = []
    zh_used = 0
    en_used = 0
    max_items = max(1, max_errors - 1)
    for idx, (z, e) in enumerate(pairs):
        if len(kept_zh) >= max_items:
            break
        remaining = len(pairs) - (idx + 1) + base_extra
        zh_note = f"……（另有 {remaining} 条错误已省略）" if remaining else ""
        en_note = f"... (+{remaining} more error(s) omitted)" if remaining else ""
        if (zh_used + len(z) + len(zh_note) <= max_chars
                and en_used + len(e) + len(en_note) <= max_chars):
            kept_zh.append(z)
            kept_en.append(e)
            zh_used += len(z)
            en_used += len(e)
            continue
        if not kept_zh:
            rem0 = len(pairs) - 1 + base_extra
            zn0 = f"……（另有 {rem0} 条错误已省略）"
            en0 = f"... (+{rem0} more error(s) omitted)"
            clip = " ... [truncated]"
            zr = max(0, max_chars - len(zn0) - len(clip))
            er = max(0, max_chars - len(en0) - len(clip))
            kept_zh.append(z[:zr] + clip if zr else z[: max(0, max_chars - len(zn0))])
            kept_en.append(e[:er] + clip if er else e[: max(0, max_chars - len(en0))])
        break

    overflow = base_extra + len(pairs) - len(kept_zh)
    if overflow > 0:
        kept_zh.append(f"……（另有 {overflow} 条错误已省略）")
        kept_en.append(f"... (+{overflow} more error(s) omitted)")
    return kept_zh, kept_en


@dataclass(frozen=True)
class Inspection:
    report: dict[str, Any]       # the body of POST /api/tools/packs/inspect
    spec: Any | None             # the loaded declaration, when it loaded
    conflict: str | None = None  # the name-clash error, kept apart: it answers 409, not 400
    # The same errors in English, one for one, for the agent: the report's
    # Chinese strings are the settings page's contract and stay as they are.
    errors_en: tuple[str, ...] = ()
    warnings_en: tuple[str, ...] = ()


def _is_exec_or_lib(rel: Path, st: os.stat_result) -> bool:
    name = rel.name.lower()
    return bool(st.st_mode & 0o111) or name.endswith(".so") or ".so." in name or "lib" in rel.parts


def _scan_pack_tree(src: Path, report: dict[str, Any]) -> tuple[list[str], list[str]]:
    links: list[str] = []
    hardlinks: list[str] = []
    for dirpath, dirnames, filenames in bounded_walk.walk(src):
        for entry in (Path(dirpath) / n for n in [*dirnames, *filenames]):
            rel = entry.relative_to(src)
            if entry.is_symlink():
                links.append(str(rel))
                continue
            if not entry.is_file():
                continue
            st = entry.lstat()
            report["size_bytes"] += st.st_size
            if stat.S_ISREG(st.st_mode) and st.st_nlink > 1 and _is_exec_or_lib(rel, st):
                hardlinks.append(str(rel))
    return links, hardlinks


def _resolve_manifest_exe(prog: str, pack_root: Path) -> str | None:
    if os.path.isabs(prog):
        return prog
    if os.sep in prog or (os.altsep and os.altsep in prog):
        return os.path.join(str(pack_root), prog)
    return shutil.which(prog)


def _one_program_error(prog: str, pack_root: Path, pack_arg: Path | None, dotdot: bool) -> tuple[str, str] | None:
    if not dotdot and ".." in re.split(r"[\\/]", prog):
        return f"工具程序路径不能包含 '..'：{prog}", f"tool program path {prog!r} must not contain '..'"
    if not (exe := _resolve_manifest_exe(prog, pack_root)):
        return None
    try:
        toolsandbox.check_program(exe, pack_root=pack_arg)
        return None
    except toolsandbox.ProgramLocationRefused as exc:
        return f"工具程序位于沙箱不允许的目录，不能在沙箱中运行：{exc}", str(exc)


def _program_location_errors(
    binary: str, launcher: str | None, pack_root: Path, *, check_pack: bool = True, allow_dotdot: bool = False,
) -> list[tuple[str, str]]:
    from .sandbox import SandboxConfigError

    pack_arg = pack_root if check_pack else None
    try:
        with toolsandbox.picked_pack_scope(pack_root):
            if check_pack:
                toolsandbox.check_program("", pack_root=pack_arg)
            return [e for p in dict.fromkeys(x for x in (binary, launcher) if x)
                    if (e := _one_program_error(p, pack_root, pack_arg, allow_dotdot)) is not None]
    except (toolsandbox.ProgramLocationRefused, SandboxConfigError) as exc:
        return [(f"工具包路径无效：{exc}", str(exc))]


def _check_inspect_programs(spec: Any, locate: registry.Locator, src: Path, fail: Any) -> None:
    for zh, en in _program_location_errors(*locate(spec), src):
        fail(zh, en)


def inspect(path: str, locate: registry.Locator, *, root: Path | None = None,
            allow_replace: bool = False) -> Inspection:
    """Everything wrong with a folder as a user pack, and what it declares. Copies nothing."""
    errors: list[str] = []
    errors_en: list[str] = []
    warnings: list[str] = []
    warnings_en: list[str] = []

    def fail(zh: str, en: str) -> None:
        errors.append(zh)
        errors_en.append(en)

    report: dict[str, Any] = {
        "ok": False, "errors": errors, "warnings": warnings, "name": None,
        "label": None, "version": None, "summary": None, "family": [],
        "params_count": 0, "inputs": [], "outputs": [],
        # `verified: True` on this failure path on purpose: the pack did not
        # load, so there is no program to be uncertain about — that is a
        # checked answer, not an unknown one. Only check_environment reports
        # `verified: False`, and only when it cannot see what actually runs.
        "availability": {"available": False, "verified": True, "reasons": []},
        "has_example": False, "size_bytes": 0,
    }
    registry_root = root if root is not None else tool_settings.registry_root()
    if registry_root.exists() and not registry_root.is_dir():
        fail(f"工具注册目录 {registry_root} 不是文件夹；请先关闭工作区的运行中终端，"
             "若文件仍在，请移动或重命名后重试。原文件内容不会被修改。",
             f"Tool registry {registry_root} is not a directory. Close running workspace "
             "terminals, then move or rename the file if it remains and retry. "
             "Its contents were not changed.")
        return Inspection(report, None, errors_en=tuple(errors_en))
    raw_src = Path(path.rstrip("/\\") or path)
    if not raw_src.is_absolute() or not raw_src.is_dir():
        fail(f"「{path}」不是文件夹（需要本地文件夹的绝对路径）",
             f"{path} is not a folder (an absolute path to a local folder is required)")
        return Inspection(report, None, errors_en=tuple(errors_en))
    src = raw_src.resolve()
    if is_link_or_junction(raw_src) or ".." in re.split(r"[\\/]", path) or os.path.normpath(str(raw_src)) != str(src):
        fail("工具包路径不能是符号链接或包含 '..'", "tool pack folder must not be a symlink or contain '..'")
        return Inspection(report, None, errors_en=tuple(errors_en))
    links, hardlinks = _scan_pack_tree(src, report)
    report["has_example"] = (src / "example" / "example.yaml").is_file()
    if hardlinks:
        fail(f"工具包里不能包含硬链接（会把包外的文件带进来）：{'、'.join(sorted(hardlinks))}。",
             f"a tool pack may not contain hardlinks (st_nlink > 1): {', '.join(sorted(hardlinks))}.")
    if links:
        # A tool built from source trips this with its own build products: a
        # versioned `.so` link is what every C project leaves behind. The rule
        # stays (a link is a reference to something that was never reviewed),
        # so the message must say where the build tree belongs instead —
        # otherwise it reads as "this tool cannot be packaged at all".
        fail(f"工具包里不能有符号链接（会把包外的文件带进来）：{'、'.join(sorted(links))}。"
             f"从源码编译的工具，构建依赖与中间产物放在 `analysis/build-<工具名>/`，"
             f"包里只放最终可执行文件——`.so` 的版本号软链是编译产物，不该进包。",
             f"a tool pack may not contain symbolic links: {', '.join(sorted(links))}. "
             f"For a tool built from source, put build dependencies and intermediate "
             f"artefacts in `analysis/build-<tool>/`; the pack holds only the finished "
             f"executable — a versioned `.so` link is a build product, not part of it.")
    if not (src / tooldefs.FILENAME).is_file():
        fail("文件夹里没有 tool.yaml", "the folder has no tool.yaml")
        return Inspection(report, None, errors_en=tuple(errors_en))
    hooks, misplaced = toolpacks.python_file_violations(src)
    if hooks:
        # Stop before loading the declaration: nothing in this folder is ever imported.
        fail(f"工具包里不能有 hooks.py（找到 {'、'.join(hooks)}）："
             f"注册的工具只能在 tool.yaml 的 run: 里声明怎么运行",
             f"a tool pack may not contain hooks.py (found {', '.join(hooks)}); "
             f"declare how the tool runs in the run: section of tool.yaml instead")
        return Inspection(report, None, errors_en=tuple(errors_en))
    if misplaced:
        # Same cause: third-party source trees carry their own .py files
        # (expat ships udiffer.py). They are build inputs, not this pack's code.
        fail(f"Python 文件只能放在 scripts/ 下（找到 {'、'.join(misplaced)}）。"
             f"第三方源码自带的 .py 属于构建依赖，放在 `analysis/build-<工具名>/`，"
             f"包里只放最终可执行文件，不要把依赖树一起装进来。",
             f"Python files may only sit under scripts/ (found {', '.join(misplaced)}). "
             f"The .py files a third-party source tree carries are build dependencies: "
             f"put them in `analysis/build-<tool>/`; the pack holds only the finished "
             f"executable, never the dependency tree.")
    spec = None
    extra_overflow = 0
    try:
        spec = tooldefs.load(src, origin="user", strict=True)   # the draft check's rules (P5)
    except toolpacks.ToolpackError as exc:
        extra_overflow += max(0, int(getattr(exc, "overflow", 0) or 0))
        zh_for = getattr(exc, "zh", {})
        for err in getattr(exc, "errors", None) or (str(exc),):
            if err in zh_for:
                fail(zh_for[err], err)
            else:
                fail(f"tool.yaml 没通过校验：{err}", f"tool.yaml failed validation: {err}")
    if spec is None:
        kept_zh, kept_en = _bound_bilingual_errors(errors, errors_en, base_overflow=extra_overflow)
        report["errors"][:] = kept_zh
        return Inspection(report, None, errors_en=tuple(kept_en), warnings_en=tuple(warnings_en))
    # Where the program lives decides whether the tool sandbox may bind it at
    # all; a pack whose every run would be refused is not registered.
    _check_inspect_programs(spec, locate, src, fail)

    described = tool_catalog.describe(spec, locate)
    avail = registry.availability(spec, locate)
    report.update(
        name=spec.name, label=described["label"], version=spec.version, summary=spec.summary,
        family=list(spec.family), params_count=len(spec.param_defs),
        inputs=described["inputs"], outputs=described["outputs"],
        availability={"available": avail.available, "verified": avail.verified,
                      "reasons": list(avail.reasons)},
    )
    conflict = None
    if spec.name in TOOL_SPECS or (
        not allow_replace and (tool_settings.user_packs_dir(root) / spec.name).exists()
    ):
        conflict = f"与已有工具「{spec.name}」重名"
        fail(conflict, f"a tool named {spec.name!r} is already registered")
    kept_zh, kept_en = _bound_bilingual_errors(errors, errors_en)
    report["errors"][:] = kept_zh
    report["ok"] = not errors
    return Inspection(report, spec, conflict, tuple(kept_en), tuple(warnings_en))


class _InWorkspace:
    """`service`, with every submit pointed at `workspace`."""

    def __init__(self, service: Any, workspace: Path) -> None:
        self._service, self._workspace = service, str(workspace)
        self.runs: list[tuple[str, str | None]] = []

    async def submit(self, *args: Any, **kwargs: Any) -> Any:
        submit_kw = {"workspace": self._workspace, **kwargs}
        if getattr(self._service, "supports_receipt_gate", False):
            submit_kw["receipt_gate"] = True
        handle = await self._service.submit(*args, **submit_kw)
        gate = getattr(handle, "receipt_gate", None)
        token = getattr(handle, "receipt_token", None)
        if gate is not None:
            gate.set()
        run_id = getattr(handle, "run_id", None)
        if run_id:
            self.runs.append((str(run_id), str(token) if token else None))
        return handle


def _read_verified_result(
    smoke_dir: Path,
    run_id: str | None,
    receipt_token: str | None,
    smoke_ok: bool | None,
) -> dict[str, Any]:
    if not run_id:
        return {}
    rec_path = run_records.result_record_path(smoke_dir, run_id)
    if is_link_or_junction(rec_path):
        return {}
    if os.path.lexists(rec_path) and not stat.S_ISREG(os.lstat(rec_path).st_mode):
        return {}
    state, record, _why = run_records.read_result_record(smoke_dir, run_id, receipt_token)
    if state != "ok" or not isinstance(record, dict):
        return {}
    if receipt_token is None and smoke_ok is False and record.get("status") != "failed":
        return {}
    return record


def _build_smoke_run_docs(
    smoke_dir: Path,
    spec: Any,
    result: SmokeResult,
    *,
    run_id: str | None = None,
    receipt_token: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    res_body = _read_verified_result(smoke_dir, run_id, receipt_token, result.ok)
    meta_exec = ((res_body.get("metadata") or {}).get("execution")) if isinstance(res_body, dict) else {}
    meta_exec = meta_exec if isinstance(meta_exec, dict) else {}
    effective_run_id = res_body.get("run_id") or meta_exec.get("run_id") or run_id or None
    smoke_exit = getattr(result, "exit_code", None)
    exit_code = smoke_exit if smoke_exit is not None else res_body.get("exit_code")
    terminal_status = "COMPLETED" if result.ok is True else "FAILED"
    argv = list(meta_exec.get("argv") or ())
    obs = dict(meta_exec.get("observation") or {})
    exec_facts = dict(meta_exec.get("facts") or {})
    probe_keys = set(EXAMPLE_PROBE_KEYS)
    combined_facts = {**exec_facts, **{k: v for k, v in (result.facts or {}).items() if k not in probe_keys}}
    execution = {
        "job_id": effective_run_id, "run_id": effective_run_id, "tool": spec.name,
        "argv": argv, "observation": obs, "facts": combined_facts,
    }
    status_doc = {
        "job_id": effective_run_id, "run_id": effective_run_id,
        "status": terminal_status, "exit_code": exit_code,
        "error_code": res_body.get("error_code"),
        "error_message": res_body.get("error_message") or ("; ".join(result.reasons) if result.ok is False else None),
        "started_at": res_body.get("started_at"), "finished_at": res_body.get("finished_at"),
    }
    return execution, status_doc


class SmokeRecordError(ValueError):
    """Raised when a smoke run's .run directory is unsafe to read or copy."""


def _copy_regular_file_nofollow(src_file: Path, dst_file: Path) -> None:
    from . import beneath_io
    try:
        beneath_io.copy_into_beneath(
            src_file, dst_file.parent, dst_file.name, follow_src=False, mode=0o600,
        )
    except (beneath_io.BeneathPathError, FileNotFoundError):
        return


def _copy_regular_tree_nofollow(src_dir: Path, dst_dir: Path, *, seen: set[tuple[int, int]] | None = None) -> None:
    from . import beneath_io
    if is_link_or_junction(src_dir) or not os.path.lexists(src_dir):
        return
    dir_st = os.lstat(src_dir)
    if not stat.S_ISDIR(dir_st.st_mode):
        return
    visited = seen if seen is not None else set()
    identity = (dir_st.st_dev, dir_st.st_ino)
    if identity in visited:
        return
    visited.add(identity)
    try:
        beneath_io.ensure_root_dir(dst_dir)
        entries = beneath_io.listdir(src_dir, ".")
    except beneath_io.BeneathPathError as exc:
        raise SmokeRecordError(f"Refused destination '{dst_dir.name}': symbolic links are not allowed.") from exc
    for entry in entries:
        entry_path = src_dir / entry.name
        if entry.is_symlink() or is_link_or_junction(entry_path):
            continue
        st = entry.stat(follow_symlinks=False)
        if stat.S_ISDIR(st.st_mode):
            try:
                beneath_io.mkdir_p(dst_dir, entry.name)
            except beneath_io.BeneathPathError as exc:
                raise SmokeRecordError(f"Refused directory '{entry.name}': symbolic links are not allowed.") from exc
            _copy_regular_tree_nofollow(entry_path, dst_dir / entry.name, seen=visited)
        elif stat.S_ISREG(st.st_mode):
            _copy_regular_file_nofollow(entry_path, dst_dir / entry.name)


def _validate_smoke_run_dir(smoke_dir: Path, record_dir: Path) -> None:
    from . import beneath_io
    for candidate, label in ((smoke_dir, "smoke directory"), (record_dir, "destination directory")):
        try:
            beneath_io.ensure_root_dir(candidate)
            dfd = beneath_io.open_dir(candidate, ".run", mkdir_parents=False)
        except FileNotFoundError:
            continue
        except beneath_io.BeneathPathError as exc:
            raise SmokeRecordError(f"Refused {label}: symbolic links are not allowed.") from exc
        else:
            os.close(dfd)


def _write_smoke_run_records(smoke_dir: Path, record_dir: Path, spec: Any, result: Any,
                             *, run_id: str | None = None, receipt_token: str | None = None) -> None:
    from . import toolsandbox_host
    _validate_smoke_run_dir(smoke_dir, record_dir)
    execution, status_doc = _build_smoke_run_docs(smoke_dir, spec, result, run_id=run_id, receipt_token=receipt_token)
    toolsandbox_host.write_host_final_records(smoke_dir, execution, status_doc)


def _persist_smoke_records(work: Path, spec: Any, result: SmokeResult, record_dir: Path,
                           *, run_id: str | None = None, receipt_token: str | None = None) -> None:
    smoke_dirs = sorted(p for p in work.glob(f"smoke-{spec.name}-*") if p.is_dir() and not is_link_or_junction(p))
    smoke_dir = smoke_dirs[0] if smoke_dirs else (work / "smoke-fallback")
    _write_smoke_run_records(smoke_dir, record_dir, spec, result, run_id=run_id, receipt_token=receipt_token)
    src_run = run_records.run_dir(smoke_dir)
    if not is_link_or_junction(src_run) and src_run.is_dir():
        _copy_regular_tree_nofollow(src_run, run_records.run_dir(record_dir))


async def smoke(spec: Any, path: str, service: Any,
                on_snapshot: Any = None, *, record_dir: Path | None = None) -> SmokeResult:
    """Run the picked folder's example once, before anything is copied in.

    The service resolves a tool by name and this pack is not registered yet, so
    the run goes through a throwaway workspace holding a copy of the folder —
    the path service.submit already has for a pack nobody reviewed (sandboxed,
    its directory mounted read-only). The copy and the run directory go afterwards.

    `on_snapshot` is called with that copy while it still exists. It is here
    because the copy is the thing the verdict is actually about, and it is
    deleted in the `finally` below before the caller ever sees it — `install`
    then copies the *source* again, so a caller that fingerprinted the source
    afterwards could describe bytes that were never run. A callback rather than
    a new return value or a field on SmokeResult: the whole-object comparison
    in test_pack_smoke.py and the `_smoke` helper there both pin the current
    shape, and the only caller in the product is `register` below.
    """
    # fs.mkdtemp: on Windows a restricted-token tool must be able to write in it.
    work = Path(await asyncio.to_thread(fs.mkdtemp, prefix=f"pack-smoke-{spec.name}-"))
    try:
        pack = work / toolpacks.WORKSPACE_SUBDIR / spec.name
        await asyncio.to_thread(
            lambda: shutil.copytree(Path(path).resolve(), pack, symlinks=True))
        if on_snapshot is not None:
            await asyncio.to_thread(on_snapshot, pack)
        # The run resolves this copy as a workspace pack (sandboxed whatever the deployment
        # switch says), so the probe must judge the sandbox from that origin, not "user".
        svc_in_ws = _InWorkspace(service, work)
        with toolpacks.smoke_workspace(work):
            result = await smoke_run(
                dataclasses.replace(spec, origin="workspace"), pack / "example",
                service=svc_in_ws, work_root=work,
            )
        if record_dir is not None and result.ok is not None:
            run_id, receipt_token = svc_in_ws.runs[-1] if svc_in_ws.runs else (None, None)
            try:
                await asyncio.to_thread(_persist_smoke_records, work, spec, result, record_dir,
                                        run_id=run_id, receipt_token=receipt_token)
            except SmokeRecordError as exc:
                return SmokeResult(False, (*result.reasons, str(exc)), result.output_files, result.facts)
        return result
    finally:
        await asyncio.to_thread(shutil.rmtree, work, True)


#: An interpreter is probed with an empty program; anything else with `--version`.
_PYTHON_NAME = re.compile(r"python[0-9.]*")
#: wine's own refusals to start a program (no prefix, a missing DLL, not a Windows
#: program), plus PyInstaller bootloader extraction/loader refusals under a
#: read-only prefix: the program never ran, whatever the exit code says.
_WINE_DID_NOT_START = re.compile(
    r"^wine: (chdir to|could not|failed to|cannot|'[^']*' is not owned by you)|ShellExecuteEx failed|Bad EXE format"
    r"|Could not create temporary directory!|Failed to extract\b|Failed to load (?:dynlib/dll|Python DLL)",
    re.M,
)
PROBE_TIMEOUT_S = 60
#: How much of the probe's own output the receipt carries, from the end.
_PROBE_TAIL = 1500
_TIMEOUT_TAIL_LINES = 20


def _wine_target(spec: Any, binary: str, launcher: str | None) -> str | None:
    """The `.exe` a wine pack starts, when the declaration names one; else None."""
    if launcher:
        if toolpacks.runtime_kind(launcher) != "wine":
            return None
        target = binary if os.path.isabs(binary) else shutil.which(binary)
    elif toolpacks.runtime_kind(binary) == "wine":
        pieces = tuple(getattr(spec, "invocation", ()) or ())
        target = pieces[1] if len(pieces) > 1 else None
    else:
        return None
    if not target or not target.lower().endswith(".exe") or not os.path.isabs(target):
        return None
    return target if os.path.isfile(target) else None


def _probe_location_error(binary: str, launcher: str | None, pack_root: Path, check_pack: bool,
                          wine: bool = False) -> str | None:
    errs = _program_location_errors(binary, launcher, pack_root, check_pack=check_pack, allow_dotdot=True)
    if errs:
        return errs[0][1]
    return toolsandbox.missing_wine_prefix_message() if wine else None


def _run_probe_argv(
    argv: list[str], out: Path, probe_ctx: tuple[tuple[str | None, str | None], Path | None, tuple[str, ...], bool],
) -> subprocess.CompletedProcess[str]:
    programs, pack_root, extra_ro, wine = probe_ctx
    toolsandbox.verify_launch_mounts(argv, programs=programs, pack_root=pack_root, wine=wine,
                                     mounts=(extra_ro, (), None))
    return subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace",
                          timeout=PROBE_TIMEOUT_S, cwd=out)


def _classify_probe_output(
    r: subprocess.CompletedProcess[str], interpreter: bool, wine_exe: str | None,
) -> tuple[bool | None, str]:
    raw = r.stdout + r.stderr
    text = raw[-_PROBE_TAIL:]
    if interpreter:
        return r.returncode == 0, text
    if (r.returncode in (126, 127) or text.lstrip().startswith("bwrap:")
            or "error while loading shared libraries" in text
            or "Exec format error" in text
            or (wine_exe is not None and _WINE_DID_NOT_START.search(raw))):
        return False, text
    return (True if r.returncode == 0 else None), text


def _probe_extra_ro(pack_root: Path, exe: str) -> tuple[str, ...]:
    if (pack_root / tooldefs.FILENAME).is_file() or is_within(pack_root, exe):
        return (str(pack_root),)
    return ()


def startup_probe(spec: Any, path: str, locate: registry.Locator) -> dict[str, Any]:
    """Start the pack's program once in the tool sandbox, for a pack with no example.

    Without an example nothing ran at registration, and a pack whose program
    cannot even start inside the sandbox registered as if all were well — the
    first run in a workflow was where it was found. This is the cheapest run
    that answers "does it start where it will run": an interpreter is asked
    to run nothing (`-c "import sys"`, so a missing standard library fails
    here), any other program is asked for `--version`.

    `ok` is True or False only when the probe ran. For a non-interpreter only
    "could not start" (exit 126/127, a loader or sandbox error, a wrong executable
    format) is a failure and only exit 0 is a pass: plenty of programs answer
    `--version` with a non-zero exit and still run, so any other exit is None with
    `version_unknown` (not applicable or unknown, neither failed nor passed).
    A pass is not a verdict about the tool's behaviour and is not recorded as one.
    """
    binary, launcher = locate(spec)
    raw_pack = Path(path.rstrip("/\\") or path)
    pack_root = raw_pack.resolve()
    skipped = {"ran": False, "ok": None}
    wine_exe = _wine_target(spec, binary, launcher)
    exe = wine_exe if wine_exe is not None else (_resolve_manifest_exe(binary, pack_root) or "")
    extra_ro = _probe_extra_ro(pack_root, exe)
    if (loc_err := _probe_location_error(binary, launcher, raw_pack, bool(extra_ro), wine_exe is not None)) is not None:
        return {"ran": False, "ok": False, "command": [launcher or binary], "exit_code": None, "output": loc_err}
    if launcher and wine_exe is None:
        return {**skipped, "reason": f"declares launcher {launcher!r}; no start-up check is made"}
    if not toolsandbox.available():
        return {**skipped, "reason": "the tool sandbox is not available on this host"}
    if not exe or not os.path.isfile(exe):
        return {**skipped, "reason": f"program {binary!r} was not found"}
    interpreter = wine_exe is None and _PYTHON_NAME.fullmatch(os.path.basename(exe)) is not None
    command = ([launcher or binary, exe, "--version"] if wine_exe is not None
               else ([exe, "-c", "import sys"] if interpreter else [exe, "--version"]))
    wine = wine_exe is not None or toolsandbox.wine_runtime(spec)
    display_warning = ([wine_display.MISSING_DISPLAY_WARNING]
                       if wine and not toolsandbox.display_launcher() else [])

    def receipt(value: dict[str, Any]) -> dict[str, Any]:
        return {**value, **({"warnings": display_warning} if display_warning else {})}

    out = Path(tempfile.mkdtemp(prefix=f"pack-probe-{spec.name}-"))
    try:
        try:
            with toolsandbox.picked_pack_scope(raw_pack):
                argv = toolsandbox.build_argv(command, output_root=out, binary=exe, launcher=launcher,
                                              extra_ro=extra_ro, pack_root=raw_pack if extra_ro else None, wine=wine)
                r = _run_probe_argv(argv, out, ((exe, launcher), raw_pack if extra_ro else None, extra_ro, wine))
        except toolsandbox.ProgramLocationRefused as exc:
            return receipt({"ran": False, "ok": False, "command": command, "exit_code": None, "output": str(exc)})
        except subprocess.TimeoutExpired as exc:
            got = "".join(b.decode("utf-8", "replace") if isinstance(b, bytes) else (b or "")
                          for b in (exc.stdout, exc.stderr))
            tail = "\n".join(got.strip().splitlines()[-_TIMEOUT_TAIL_LINES:])
            msg = f"did not exit within {PROBE_TIMEOUT_S} s" + (f"; last output: {tail[-_PROBE_TAIL:]}" if tail else "")
            return receipt({"ran": True, "ok": None, "command": command, "exit_code": None, "output": msg})
    finally:
        shutil.rmtree(out, ignore_errors=True)
    ok, text = _classify_probe_output(r, interpreter, wine_exe)
    return receipt({"ran": True, "ok": ok, "command": command, "exit_code": r.returncode, "output": text,
                    **({"version_unknown": True} if ok is None else {})})


def install(path: str, name: str, *, root: Path | None = None, replace: bool = False) -> None:
    """Copy an inspected folder in as `<name>`: stage beside it, then atomic swap."""
    from . import beneath_io

    packs = tool_settings.user_packs_dir(root)
    beneath_io.ensure_root_dir(packs)
    target = packs / name
    staging = packs / f"{name}.tmp-{uuid.uuid4().hex[:8]}"
    backup = packs / f".{name}.bak-{uuid.uuid4().hex[:8]}"
    moved_old = False
    try:
        # A link is copied as a link, never what it points at (inspect refused links already).
        shutil.copytree(Path(path).resolve(), staging, symlinks=True)
        if replace and (target.exists() or is_link_or_junction(target)):
            os.rename(target, backup)
            moved_old = True
        os.rename(staging, target)
        tool_status.invalidate()
    except BaseException:
        if moved_old and not target.exists() and backup.exists():
            try:
                os.rename(backup, target)
                tool_status.invalidate()
            except OSError:
                pass
        shutil.rmtree(staging, ignore_errors=True)
        raise
    if moved_old:
        shutil.rmtree(backup, ignore_errors=True)


@dataclass(frozen=True)
class Registration:
    """How one `register` call ended.

    ``invalid`` / ``conflict``: inspection refused the folder (``conflict`` is the
    name clash alone). ``smoke_failed``: the example ran and failed. Only
    ``registered`` copied anything; then ``tool`` is the installed tool as
    /api/tools lists it, ``enabled`` included.
    """
    outcome: Literal["registered", "invalid", "conflict", "smoke_failed"]
    inspection: Inspection
    # `ok` is false only for an example that ran and failed; `ran` says whether it ran.
    smoke: dict[str, Any]
    tool: dict[str, Any] | None = None


async def register(path: str, locate: registry.Locator, *, run_example: bool,
                   service: Any | None, probe_start: bool = False,
                   root: Path | None = None, replace: bool = False) -> Registration:
    """Inspect, optionally run the example, then copy the folder in as a user pack.

    `probe_start`: with no example to run, start the program once in the tool
    sandbox instead (`startup_probe`). A failed start is recorded as a failed
    verification of the installed pack; a pass records nothing.
    """
    found = await asyncio.to_thread(inspect, path, locate, root=root, allow_replace=replace)
    # `ok` is the verdict of a run that happened. When no run happens there is
    # no verdict, and True would give "verified good" and "never tried" the
    # same value — measured: a pack with no `example/example.yaml` returned
    # `{"ran": false, "ok": true}` and installed on the strength of a check
    # that never executed. None keeps "not verified" tellable from "verified".
    # Safe to change: `_smoke_for_agent` branches on `ran`, the HTTP layer on
    # `outcome`; nothing tests `ok` for truthiness.
    smoke_report: dict[str, Any] = {"ran": False, "ok": None, "reasons": []}
    # Fingerprint of the copy the example actually ran on, taken while that copy
    # still exists. Declared out here rather than inside the branch below: when
    # no example runs the branch never executes, and a name defined only there
    # would be a NameError at the record-writing step.
    digest_a: str | None = None
    errors = found.report["errors"]
    if [e for e in errors if e is not found.conflict]:
        return Registration("invalid", found, smoke_report)
    if found.conflict is not None:
        return Registration("conflict", found, smoke_report)

    spec = found.spec
    if run_example and not found.report["has_example"]:
        smoke_report["reasons"] = [SMOKE_SKIPPED]
        if probe_start:
            start = await asyncio.to_thread(startup_probe, spec, path, locate)
            smoke_report["probe"] = start
            if start["ok"] is False:
                smoke_report["ok"] = False
    elif run_example and service is None:
        smoke_report["reasons"] = [NO_SERVICE]
    elif run_example:
        def _fingerprint(copy: Path) -> None:
            nonlocal digest_a
            digest_a = pack_verification.digest_tree(copy)

        result = await smoke(spec, path, service, _fingerprint)
        # `ran` is derived from the verdict, not asserted alongside it. Two
        # reasons. It can be wrong as an assertion: `smoke_run` reaches its own
        # skip branch when the example goes missing between `inspect` and the
        # run, and a hardcoded True would report a run that never happened.
        # And `ok is False` rather than `not ok`: None means "never ran", and
        # `not None` is True, so the loose test would refuse to register a pack
        # for a run it never made.
        smoke_report = {"ran": result.ok is not None, "ok": result.ok,
                        "reasons": list(result.reasons), "facts": result.facts}
        if result.ok is False:
            return Registration("smoke_failed", found, smoke_report)

    await asyncio.to_thread(install, path, spec.name, root=root, replace=replace)
    will_record_verification = smoke_report["ran"] or smoke_report.get("probe", {}).get("ok") is False
    if replace and not will_record_verification:
        await asyncio.to_thread(pack_verification.forget, spec.name, root=root)
    if smoke_report.get("probe", {}).get("ok") is False:
        # The program did not start in the sandbox. Probed on the draft, which is
        # what `install` just copied; its digest is the installed tree's.
        where = tool_settings.user_packs_dir(root) / spec.name
        await asyncio.to_thread(
            pack_verification.record, spec.name, state="failed",
            digest=await asyncio.to_thread(pack_verification.digest_tree, where),
            install_path=str(where),
            reasons=(f"start-up check failed: {smoke_report['probe']['output']}",), root=root)
    if smoke_report["ran"]:
        # What a real run proved, about the bytes it ran on. `install` copies the
        # source a second time, so the installed tree is not necessarily the tree
        # that was tested — recording the source's fingerprint here would describe
        # bytes nobody executed. Binding to the copy's digest instead means a
        # later read recomputes the installed tree and compares: equal, and the
        # verdict is about what is installed; different, and there is no verdict.
        await asyncio.to_thread(
            pack_verification.record, spec.name,
            state="passed" if smoke_report["ok"] else "failed",
            digest=digest_a,
            install_path=str(tool_settings.user_packs_dir(root) / spec.name),
            reasons=tuple(smoke_report["reasons"]),
            root=root,
        )
    view = await asyncio.to_thread(registry.view, tool_settings.registry_workspace(root) if root else None)
    installed = view.tools.get(spec.name) or view.disabled[spec.name]
    tool = await asyncio.to_thread(tool_catalog.describe, installed, locate)
    return Registration("registered", found, smoke_report,
                        {**tool, "enabled": spec.name in view.tools})


def remove(name: str, *, root: Path | None = None) -> None:
    """Delete a user pack and forget its switch.

    Renamed out of the registry's scan first, so it never reads as half-deleted.
    """
    packs = tool_settings.user_packs_dir(root)
    trash = packs / f"{name}.tmp-{uuid.uuid4().hex[:8]}"
    os.rename(packs / name, trash)
    try:
        shutil.rmtree(trash)
        tool_settings.set_enabled(name, True, root=root)
        # And forget what a run once proved about the bytes that used to be here.
        # Registration refuses a name that is already installed, so removing is the
        # only way to reuse one — which makes this the single reachable path by
        # which a later pack could inherit an earlier pack's verdict.
        pack_verification.forget(name, root=root)
    finally:
        tool_status.invalidate()
