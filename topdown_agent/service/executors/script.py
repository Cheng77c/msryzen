"""Wrapper-script executor (``run.form: wrapper``) registered in ``EXECUTORS``.

Pack wrapper scripts are never imported into the platform process: this module
validates pack containment and shell LF endings at load time, renders closed
argument placeholders into ``[interpreter, script_path, *args]``, and hands
sandboxing off to the shared ``toolsandbox`` helper invoked by ``launch.py``.
"""
from __future__ import annotations

import contextlib
import errno
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from topdown_agent import platform_layer
from topdown_agent.common.atomic import write_text_atomic
from topdown_agent.path_bounds import is_link_or_junction, is_within

from .. import checks, hookkit, jvm_heap, sandbox, toolsandbox
from ..declarative import DeclarationError
from ..models import ExecutionError, InputError, ParamError
from ..packs import golden_pins
from . import script_support

_PLACEHOLDER_RE = re.compile(r"\{([^{}]+)\}")
_ENV_TOKEN_RE = re.compile(r"^MSRYZEN_[A-Z0-9_]+$")
DEFAULT_DRY_RUN_TIMEOUT_SECONDS = 30.0
_MAX_DRY_RUN_JSON_BYTES = 4 * 1024 * 1024
_MAX_SNAPSHOT_FILE_BYTES = 4 * 1024 * 1024
_DRY_RUN_FLAG = "--dry-run"
_DRY_RUN_PREFIX = ".msryzen-dryrun-"
_VALIDATE_FLAG = "--validate"
_VALIDATE_TMP_PREFIX = ".msryzen-validate-"
_CONTEXT_FLAG = "--context"
_CONTEXT_FILENAME = ".msryzen-wrapper-context.json"
_CONTEXT_PREFIX = ".msryzen-context-"
_INTERNAL_PARAM_KEYS = frozenset({"binary_path", "launcher_path", "run_id"})
_CLEAN_DIRECT_ENV: dict[str, str] = {
    "PATH": "/usr/local/bin:/usr/bin:/bin",
    "LANG": "C.UTF-8",
    "LC_ALL": "C.UTF-8",
}


class WrapperDryRunTimeoutError(ExecutionError, TimeoutError):
    """Raised when a wrapper script exceeds its dry-run timeout."""


@dataclass(frozen=True, slots=True)
class WrapperDryRunResult:
    """Structured inner command plan returned by wrapper dry-run execution."""

    inner_argv: tuple[str, ...]
    env: dict[str, str]
    files: dict[str, str]
    layout: tuple[str, ...] = ()
    steps: tuple[dict[str, Any], ...] = ()
    kind: str | None = None


@dataclass(frozen=True, slots=True)
class WrapperDeclaration:
    """Validated wrapper-script declaration bound to a pack directory."""

    script_path: Path
    pack_root: Path
    interpreter_name: str
    args: tuple[str, ...]
    validate: bool = False
    mount_siblings: tuple[tuple[str, tuple[str, ...]], ...] = ()


def _parse_validate_flag(tool_name: str, run: Mapping[str, Any]) -> bool:
    raw = run.get("validate", False)
    if not isinstance(raw, bool):
        raise DeclarationError(f"{tool_name}: run.validate must be a boolean")
    return raw


def validate_wrapper(
    suite_dir: Path,
    tool_dir: Path,
    tool_name: str,
    run: Mapping[str, Any],
) -> WrapperDeclaration:
    """Validate script path containment, interpreter allowlist, and shell LF endings."""
    if not isinstance(run, Mapping) or run.get("form") != "wrapper":
        raise DeclarationError(f"{tool_name}: expected run.form='wrapper'")
    rel = run.get("script")
    if not isinstance(rel, str) or not rel:
        raise DeclarationError(f"{tool_name}: run.script must be a non-empty relative path")
    rel_path = Path(rel)
    if rel_path.is_absolute() or ".." in rel_path.parts:
        raise DeclarationError(f"{tool_name}: run.script {rel!r} must stay relative inside the pack")
    pack_root = suite_dir.resolve()
    tool_cand = tool_dir / rel_path
    candidate = tool_cand if (tool_cand.exists() or tool_cand.is_symlink()) else (suite_dir / rel_path)
    resolved = candidate.resolve()
    if not is_within(pack_root, resolved) or not resolved.is_file():
        raise DeclarationError(
            f"{tool_name}: run.script {rel!r} must resolve to an existing file inside {pack_root}",
        )
    interp_name = "python3" if run.get("interpreter") is None else str(run["interpreter"])
    if interp_name not in toolsandbox.SCRIPT_INTERPRETERS:
        raise DeclarationError(
            f"{tool_name}: unsupported run.interpreter {interp_name!r}; "
            f"allowed: {list(toolsandbox.SCRIPT_INTERPRETERS)}",
        )
    if (lf_err := toolsandbox.check_shell_script_lf(resolved, interp_name)) is not None:
        raise DeclarationError(f"{tool_name}: {lf_err}")
    raw_args = run.get("args") or ()
    script_support.parse_mount_roots(tool_name, run.get("mount_roots"))
    return WrapperDeclaration(
        script_path=resolved,
        pack_root=pack_root,
        interpreter_name=interp_name,
        args=tuple(str(a) for a in raw_args),
        validate=_parse_validate_flag(tool_name, run),
        mount_siblings=script_support.parse_mount_siblings(tool_name, run.get("mount_siblings")),
    )


def _param_value(spec: Any, params: Mapping[str, Any], name: str) -> str:
    if name in params and params[name] is not None:
        return str(params[name])
    pdef = getattr(spec, "param_defs", {}).get(name)
    if pdef is not None and pdef.default is not None:
        return str(pdef.default)
    raise ParamError(f"{spec.name}: run.args requires parameter {name!r}, which is unset")


def _declared_roles(spec: Any) -> set[str]:
    return {
        r
        for s in getattr(spec, "inputs", ())
        if (r := getattr(s, "role", None)) and not checks.is_param_slot(s)
    }


def _json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _build_context_payload(
    spec: Any,
    params: Mapping[str, Any],
    inputs: tuple[Path, ...],
    output_dir: Path,
    by_role: Mapping[str, tuple[Path, ...]],
) -> dict[str, Any]:
    full_params: dict[str, Any] = {
        name: pdef.default for name, pdef in getattr(spec, "param_defs", {}).items()
    }
    for key, val in params.items():
        if key.startswith("_") or key in _INTERNAL_PARAM_KEYS:
            continue
        full_params[key] = val
    ws_raw = params.get("_workspace_root")
    resolve = script_support.make_input_resolver(spec, params, output_dir)
    sibs = script_support.wrapper_siblings_by_role(
        spec, script_support.mount_siblings_for_spec(spec), inputs, output_dir, resolve,
    )
    return golden_pins.finalize_context_payload(spec, {
        "tool_id": str(getattr(spec, "name", "")),
        "params": _json_safe(full_params),
        "inputs": {role: [str(p) for p in paths] for role, paths in by_role.items()},
        "all_inputs": [str(p) for p in inputs],
        "output_dir": str(output_dir),
        "binary": str(params.get("binary_path") or getattr(spec, "default_binary", "") or ""),
        "launcher": toolsandbox.resolve_wrapper_launcher(spec, params),
        "roots": toolsandbox.wrapper_mounted_resources(spec)[1],
        "workspace_root": str(ws_raw) if ws_raw else None,
        "staged_sources": script_support.collect_staged_sources(output_dir, inputs, resolve=resolve),
        "mounted_siblings": {role: [str(p) for p in paths] for role, paths in sibs.items()},
        "validated_inputs": script_support.collect_validated_inputs(inputs, resolve),
    })


def _needs_context(decl: WrapperDeclaration) -> bool:
    return (not decl.args) or any("{context}" in tok for tok in decl.args)


@dataclass(frozen=True, slots=True)
class _RenderCtx:
    spec: Any
    params: Mapping[str, Any]
    by_role: Mapping[str, tuple[Path, ...]]
    output_dir: Path
    context_path: Path | None = None


def _resolve_scalar_expr(expr: str, raw_token: str, rctx: _RenderCtx, declared: set[str]) -> str:
    spec = rctx.spec
    simple = {
        "output_dir": lambda: str(rctx.output_dir),
        "binary": lambda: str(rctx.params.get("binary_path") or spec.default_binary),
        "launcher": lambda: toolsandbox.resolve_wrapper_launcher(spec, rctx.params) or "",
    }
    if expr in simple:
        return simple[expr]()
    if expr == "context" and rctx.context_path is not None:
        return str(rctx.context_path)
    if expr.startswith("param:"):
        return _param_value(spec, rctx.params, expr[6:])
    if expr.startswith("input:"):
        role = expr[6:]
        if role not in declared:
            raise DeclarationError(f"{spec.name}: run.args references undeclared input role {role!r}")
        matched = rctx.by_role.get(role, ())
        if not matched:
            raise InputError(f"{spec.name}: no input matched role {role!r}")
        return str(matched[0])
    if _ENV_TOKEN_RE.match(expr):
        return raw_token
    raise DeclarationError(f"{spec.name}: unsupported run.args placeholder {{{expr}}}")


def _render_scalar_token(token: str, rctx: _RenderCtx) -> str:
    declared = _declared_roles(rctx.spec)
    return _PLACEHOLDER_RE.sub(lambda m: _resolve_scalar_expr(m.group(1), m.group(0), rctx, declared), token)


def _write_context_if_needed(
    spec: Any,
    params: Mapping[str, Any],
    inputs: tuple[Path, ...],
    output_dir: Path,
    by_role: Mapping[str, tuple[Path, ...]],
    context_path: Path | None,
) -> Path:
    ctx_file = context_path or (output_dir / _CONTEXT_FILENAME)
    if hookkit.previewing():
        return ctx_file
    safe_out = script_support.ensure_safe_output_dir(output_dir, params.get("_workspace_root"))
    ctx_file = context_path or (safe_out / _CONTEXT_FILENAME)
    if is_link_or_junction(str(ctx_file)):
        raise toolsandbox.ProgramLocationRefused(f"wrapper context path refused: symlink ({ctx_file})")
    payload = _build_context_payload(spec, params, inputs, safe_out, by_role)
    write_text_atomic(ctx_file, json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False))
    return ctx_file


def render_wrapper_command(
    decl: WrapperDeclaration,
    spec: Any,
    params: Mapping[str, Any],
    inputs: tuple[Path, ...],
    output_dir: Path,
    *,
    context_path: Path | None = None,
) -> list[str]:
    """Render ``[interpreter, script_path, *args]`` (or ``--context <json>``) after containment checks."""
    resolved = decl.script_path.resolve()
    if not is_within(decl.pack_root, resolved) or not resolved.is_file():
        raise ExecutionError(
            f"{spec.name}: wrapper script {decl.script_path.name!r} no longer resolves inside {decl.pack_root}",
        )
    interp, err = toolsandbox.resolve_script_interpreter(decl.interpreter_name)
    if interp is None:
        raise ExecutionError(f"{spec.name}: {err}")
    if not hookkit.previewing():
        inputs = script_support.align_inputs_for_spec(
            spec, params, inputs, output_dir, ensure_safe_out=_needs_context(decl),
        )
    by_role = script_support.bind_wrapper_inputs(spec, inputs)
    ctx_file: Path | None = None
    if _needs_context(decl):
        ctx_file = _write_context_if_needed(spec, params, inputs, output_dir, by_role, context_path)
        if not decl.args:
            return [interp, str(resolved), _CONTEXT_FLAG, str(ctx_file)]
    declared = _declared_roles(spec)
    rctx = _RenderCtx(spec=spec, params=params, by_role=by_role, output_dir=output_dir, context_path=ctx_file)
    argv: list[str] = [interp, str(resolved)]
    for token in decl.args:
        if token == "{inputs}":
            argv.extend(str(p) for p in inputs)
        elif token.startswith("{inputs:") and token.endswith("}"):
            role = token[8:-1]
            if role not in declared:
                raise DeclarationError(f"{spec.name}: run.args references undeclared input role {role!r}")
            argv.extend(str(p) for p in by_role.get(role, ()))
        else:
            argv.append(_render_scalar_token(token, rctx))
    return argv


def build_callbacks(
    manifest_dir: Path | None,
    name: str,
    adapter: Any,
    spec: Callable[[], Any] | None = None,
    *,
    validate: bool = False,
    staged_roles: Any = (),
) -> dict[str, Any]:
    """Executor registry entry for ``run.form: wrapper`` packs."""
    del validate, staged_roles
    if manifest_dir is None or not isinstance(adapter, Mapping):
        raise DeclarationError(f"{name}: wrapper executor requires pack directory and run declaration")
    tool_dir = Path(adapter["tool_dir"]) if "tool_dir" in adapter else Path(manifest_dir)
    run_decl = adapter.get("run") if "run" in adapter else adapter
    if not isinstance(run_decl, Mapping):
        raise DeclarationError(f"{name}: wrapper run declaration must be a mapping")
    decl = validate_wrapper(Path(manifest_dir), tool_dir, name, run_decl)

    def build_command(params: dict[str, Any], inputs: tuple[Path, ...], output_dir: Path) -> list[str]:
        active_spec = spec() if spec is not None else None
        if active_spec is None:
            raise ExecutionError(f"{name}: wrapper executor requires bound ToolSpec")
        return render_wrapper_command(decl, active_spec, params, inputs, output_dir)

    return {"build_command": build_command}


def _wrapper_decl_from_spec(spec: Any) -> WrapperDeclaration:
    if not toolsandbox.is_wrapper_pack(spec):
        raise DeclarationError(f"{getattr(spec, 'name', spec)!r}: spec is not a run.form='wrapper' pack")
    pack = spec.pack
    return validate_wrapper(pack.suite_dir, pack.tool_dir, spec.name, pack.meta["run"])


def wrapper_sandbox_inputs(
    spec: Any,
    inputs: Sequence[Path],
    params: Mapping[str, Any],
    output_dir: Path,
) -> tuple[Path, ...]:
    """Return positional inputs plus usable ``as: param:*`` paths and ``run.mount_siblings``."""
    if not toolsandbox.is_wrapper_pack(spec):
        return tuple(inputs)
    decl = _wrapper_decl_from_spec(spec)
    resolve = script_support.make_input_resolver(spec, params, output_dir)
    return script_support.wrapper_sandbox_inputs(spec, decl.mount_siblings, inputs, params, output_dir, resolve)


def _normalize_rel_path(raw: str, *, is_dir: bool) -> str:
    if not raw or raw.startswith(("/", "\\")) or "\\" in raw or PurePosixPath(raw).is_absolute():
        raise ExecutionError(f"wrapper dry-run emitted invalid relative path {raw!r}")
    if len(raw) >= 2 and raw[1] == ":":
        raise ExecutionError(f"wrapper dry-run emitted invalid relative path {raw!r}")
    clean = raw
    while clean.startswith("./"):
        clean = clean.removeprefix("./")
    clean = clean.rstrip("/")
    parts = PurePosixPath(clean).parts
    if not clean or clean == "." or ".." in parts:
        raise ExecutionError(f"wrapper dry-run emitted invalid relative path {raw!r}")
    return f"{clean}/" if is_dir else clean


def _parse_steps(name: str, payload: Mapping[str, Any]) -> tuple[tuple[str, ...], tuple[dict[str, Any], ...]]:
    raw_steps = payload.get("steps")
    if raw_steps is not None:
        if not isinstance(raw_steps, Sequence) or isinstance(raw_steps, (str, bytes)) or not raw_steps:
            raise ExecutionError(f"{name}: wrapper dry-run 'steps' must be a non-empty list")
        steps = tuple(dict(s) for s in raw_steps if isinstance(s, Mapping))
        if len(steps) != len(raw_steps):
            raise ExecutionError(f"{name}: wrapper dry-run 'steps' entries must be mappings")
        first_run = next((s["run"] for s in steps if isinstance(s.get("run"), Sequence) and s["run"]), None)
        if first_run is None or isinstance(first_run, (str, bytes)):
            raise ExecutionError(f"{name}: wrapper dry-run 'steps' must contain a non-empty 'run' argv")
        return tuple(str(a) for a in first_run), steps
    raw_argv = payload.get("inner_argv") if "inner_argv" in payload else payload.get("argv")
    if not isinstance(raw_argv, Sequence) or isinstance(raw_argv, (str, bytes)) or not raw_argv:
        raise ExecutionError(f"{name}: wrapper dry-run JSON must contain non-empty 'inner_argv' or 'steps'")
    inner = tuple(str(a) for a in raw_argv)
    return inner, ({"run": list(inner)},)


def _parse_env(name: str, payload: Mapping[str, Any], heap_env: Mapping[str, str]) -> dict[str, str]:
    raw_env = payload.get("env")
    if raw_env is None:
        return dict(sorted(heap_env.items()))
    if not isinstance(raw_env, Mapping):
        raise ExecutionError(f"{name}: wrapper dry-run 'env' must be a mapping")
    merged = {**heap_env, **{str(k): str(v) for k, v in raw_env.items()}}
    return dict(sorted(merged.items()))


def _parse_files_and_layout(name: str, payload: Mapping[str, Any]) -> tuple[dict[str, str], set[str]]:
    files: dict[str, str] = {}
    layout_dirs: set[str] = set()
    raw_files = payload.get("files")
    if raw_files is not None:
        if not isinstance(raw_files, Mapping):
            raise ExecutionError(f"{name}: wrapper dry-run 'files' must be a mapping")
        for key, val in raw_files.items():
            key_s = str(key)
            is_dir = key_s.endswith("/")
            norm = _normalize_rel_path(key_s, is_dir=is_dir)
            if is_dir:
                layout_dirs.add(norm)
                files[norm] = "<dir>"
            else:
                files[norm] = val.decode("utf-8", errors="replace") if isinstance(val, bytes) else str(val)
    raw_layout = payload.get("layout") if "layout" in payload else payload.get("dirs")
    if raw_layout is not None:
        if not isinstance(raw_layout, Sequence) or isinstance(raw_layout, (str, bytes)):
            raise ExecutionError(f"{name}: wrapper dry-run 'layout'/'dirs' must be a list of relative paths")
        for entry in raw_layout:
            norm = _normalize_rel_path(str(entry), is_dir=True)
            layout_dirs.add(norm)
            files.setdefault(norm, "<dir>")
    return files, layout_dirs


def _read_regular_file_nofollow(path: Path, *, max_bytes: int) -> tuple[bytes | None, str | None]:
    try:
        lst = os.lstat(path)
    except FileNotFoundError:
        return None, "missing"
    if stat.S_ISLNK(lst.st_mode):
        return None, "symlink"
    if not stat.S_ISREG(lst.st_mode):
        return None, "special"
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_BINARY", 0)
    )
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            return None, "symlink"
        if exc.errno == errno.ENOENT:
            return None, "missing"
        raise
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            os.close(fd)
            return None, "special"
        with os.fdopen(fd, "rb") as fh:
            data = fh.read(max_bytes + 1)
    except BaseException:
        with contextlib.suppress(OSError):
            os.close(fd)
        raise
    if len(data) > max_bytes:
        return None, "too_large"
    return data, None


def _record_snapshot_file(full: Path, rel: str, entries: dict[str, str]) -> None:
    try:
        lst = os.lstat(full)
    except OSError:
        return
    if stat.S_ISLNK(lst.st_mode):
        entries[rel] = "-> " + os.readlink(full)
        return
    if not stat.S_ISREG(lst.st_mode):
        return
    data, err = _read_regular_file_nofollow(full, max_bytes=_MAX_SNAPSHOT_FILE_BYTES)
    if err == "too_large":
        raise ExecutionError(
            f"wrapper dry-run generated file {rel!r} exceeds {_MAX_SNAPSHOT_FILE_BYTES} bytes",
        )
    if data is not None:
        entries[rel] = data.decode("utf-8", errors="replace")


def _snapshot_output_tree(output_dir: Path, ignore_names: frozenset[str]) -> tuple[dict[str, str], set[str]]:
    entries: dict[str, str] = {}
    dirs: set[str] = set()
    for root_str, dirnames, filenames in os.walk(output_dir, topdown=True, followlinks=False):
        cur_dir = Path(root_str)
        kept_dirs: list[str] = []
        for dname in sorted(dirnames):
            full_dir = cur_dir / dname
            rel = full_dir.relative_to(output_dir).as_posix()
            if full_dir.is_symlink():
                entries[rel] = "-> " + os.readlink(full_dir)
                continue
            dir_key = f"{rel}/"
            dirs.add(dir_key)
            entries[dir_key] = "<dir>"
            kept_dirs.append(dname)
        dirnames[:] = kept_dirs
        for fname in sorted(filenames):
            if fname in ignore_names and cur_dir == output_dir:
                continue
            full_file = cur_dir / fname
            _record_snapshot_file(full_file, full_file.relative_to(output_dir).as_posix(), entries)
    return entries, dirs


def _merge_disk_changes(
    declared_files: dict[str, str],
    declared_dirs: set[str],
    before: tuple[dict[str, str], set[str]],
    after: tuple[dict[str, str], set[str]],
) -> tuple[dict[str, str], tuple[str, ...]]:
    merged_files = dict(declared_files)
    merged_dirs = set(declared_dirs)
    for key, val in after[0].items():
        if before[0].get(key) != val and key not in merged_files:
            merged_files[key] = val
    for dir_key in after[1] - before[1]:
        merged_dirs.add(dir_key)
        merged_files.setdefault(dir_key, "<dir>")
    return dict(sorted(merged_files.items())), tuple(sorted(merged_dirs))


def _kill_proc_tree(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is not None:
        return
    if not platform_layer.IS_WINDOWS:
        with contextlib.suppress(OSError):
            os.killpg(proc.pid, signal.SIGKILL)
            return
    proc.kill()


def _run_wrapper_subprocess(
    name: str,
    argv: list[str],
    *,
    cwd: Path,
    env: dict[str, str] | None,
    timeout_seconds: float,
    mode: str = "dry-run",
) -> None:
    kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "cwd": str(cwd),
        **({"env": env} if env is not None else {}),
        **({} if platform_layer.IS_WINDOWS else {"start_new_session": True}),
    }
    proc = subprocess.Popen(argv, **kwargs)
    try:
        _out, err_b = proc.communicate(timeout=timeout_seconds)
    except subprocess.TimeoutExpired as exc:
        _kill_proc_tree(proc)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=2.0)
        raise WrapperDryRunTimeoutError(
            f"{name}: wrapper {mode} timed out after {timeout_seconds:g}s",
        ) from exc
    if proc.returncode != 0:
        if (mapped := script_support.parse_wrapper_error(proc.returncode, err_b or b"")) is not None:
            raise mapped
        err_text = (err_b or b"").decode("utf-8", errors="replace").strip()[:400]
        detail = f": {err_text}" if err_text else ""
        raise ExecutionError(
            f"{name}: wrapper {mode} exited with code {proc.returncode}{detail}",
            exit_code=proc.returncode,
            log_tail=err_text,
        )


def _prepare_wrapper_exec(
    spec: Any,
    cmd: list[str],
    out_dir: Path,
    inputs: tuple[Path, ...],
    heap_env: Mapping[str, str],
    params: Mapping[str, Any],
) -> tuple[list[str], dict[str, str] | None]:
    explicit_ws = params.get("_workspace_root")
    workspace_root = explicit_ws or golden_pins.active_dry_run_mount_root(spec)
    sbx_params = params if explicit_ws or workspace_root is None else {**params, "_workspace_root": workspace_root}
    pack_root, extra_ro, use_picked = toolsandbox.resolve_wrapper_sandbox_scope(spec, workspace_root)
    sbx_inputs = wrapper_sandbox_inputs(spec, inputs, sbx_params, out_dir)
    binary = script_support.preview_program(str(params.get("binary_path") or ""), pack_root, use_picked)
    launcher = script_support.preview_program(toolsandbox.resolve_wrapper_launcher(spec, params), pack_root, use_picked)
    plan = toolsandbox.prepare_script_sandbox(
        toolsandbox.ScriptSandboxRequest(
            command=cmd,
            origin=str(getattr(spec, "origin", "builtin")),
            output_root=out_dir,
            inputs=sbx_inputs,
            extra_ro=extra_ro,
            pack_root=pack_root,
            workspace_root=workspace_root,
            binary=binary or (cmd[0] if cmd else None),
            launcher=launcher,
            use_picked_pack_scope=use_picked,
        ),
    )
    if plan.argv is None:
        msg = plan.error_message or toolsandbox.script_sandbox_unavailable_message()
        if plan.error_code == "SANDBOX_UNAVAILABLE":
            raise toolsandbox.SandboxUnavailable(msg)
        if plan.error_code == "TOOL_LOCATION_REFUSED":
            raise toolsandbox.ProgramLocationRefused(msg)
        if plan.error_code == "SANDBOX_CONFIG_ERROR":
            raise sandbox.SandboxConfigError(msg)
        raise ExecutionError(f"{spec.name}: {msg}")
    if plan.sandboxed:
        return toolsandbox.inject_bwrap_env(plan.argv, heap_env), None
    return plan.argv, script_support.wrapper_script_env({**_CLEAN_DIRECT_ENV, **heap_env})


def _load_dry_run_payload(name: str, json_out: Path) -> Mapping[str, Any]:
    try:
        data, err = _read_regular_file_nofollow(json_out, max_bytes=_MAX_DRY_RUN_JSON_BYTES)
    except OSError as exc:
        raise ExecutionError(f"{name}: cannot read wrapper dry-run JSON: {exc}") from exc
    if err == "missing":
        raise ExecutionError(f"{name}: wrapper dry-run did not write JSON output")
    if err == "symlink":
        raise ExecutionError(f"{name}: wrapper dry-run JSON output must not be a symlink")
    if err == "special":
        raise ExecutionError(f"{name}: wrapper dry-run JSON output must be a regular file")
    if err == "too_large":
        raise ExecutionError(f"{name}: wrapper dry-run JSON output exceeds {_MAX_DRY_RUN_JSON_BYTES} bytes")
    assert data is not None
    try:
        payload = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ExecutionError(f"{name}: wrapper dry-run produced invalid JSON: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise ExecutionError(f"{name}: wrapper dry-run JSON root must be an object")
    return payload


def _mk_temp_json(prefix: str, out_path: Path) -> Path:
    fd, tmp_name = tempfile.mkstemp(prefix=prefix, suffix=".json", dir=out_path)
    os.close(fd)
    return Path(tmp_name)


def _cleanup_temp_paths(paths: Sequence[Path | None]) -> None:
    for tmp_path in paths:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink()


def _cleanup_bwrap_dot_run(out_path: Path, existed_before: bool) -> None:
    if existed_before:
        return
    dot_run = out_path / ".run"
    if dot_run.is_dir() and not dot_run.is_symlink():
        with contextlib.suppress(OSError):
            dot_run.rmdir()


def validate_wrapper_inputs(
    spec: Any,
    inputs: Sequence[Path],
    params: Mapping[str, Any],
    *,
    timeout_seconds: float = DEFAULT_DRY_RUN_TIMEOUT_SECONDS,
) -> None:
    """Invoke a wrapper declaring ``run.validate: true`` with ``--validate --context`` in the sandbox."""
    decl = _wrapper_decl_from_spec(spec)
    if not decl.validate:
        return
    resolved = decl.script_path.resolve()
    if not is_within(decl.pack_root, resolved) or not resolved.is_file():
        raise ExecutionError(
            f"{spec.name}: wrapper script {decl.script_path.name!r} no longer resolves inside {decl.pack_root}",
        )
    interp, err = toolsandbox.resolve_script_interpreter(decl.interpreter_name)
    if interp is None:
        raise ExecutionError(f"{spec.name}: {err}")
    inputs_tuple = tuple(Path(p) for p in inputs)
    tmp_dir = Path(tempfile.mkdtemp(prefix=_VALIDATE_TMP_PREFIX)).resolve()
    try:
        inputs_tuple = script_support.align_inputs_for_spec(spec, params, inputs_tuple, tmp_dir)
        by_role = script_support.bind_wrapper_inputs(spec, inputs_tuple)
        ctx_file = tmp_dir / _CONTEXT_FILENAME
        payload = _build_context_payload(spec, params, inputs_tuple, tmp_dir, by_role)
        write_text_atomic(ctx_file, json.dumps(payload, sort_keys=True, ensure_ascii=False))
        val_cmd = [interp, str(resolved), _VALIDATE_FLAG, _CONTEXT_FLAG, str(ctx_file)]
        exec_argv, proc_env = _prepare_wrapper_exec(spec, val_cmd, tmp_dir, inputs_tuple, {}, params)
        _run_wrapper_subprocess(
            spec.name, exec_argv, cwd=tmp_dir, env=proc_env, timeout_seconds=timeout_seconds, mode="validate",
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def dry_run(
    spec: Any,
    params: Mapping[str, Any],
    inputs: Sequence[Path],
    output_dir: Path,
    *,
    available_mem_bytes: int | None = None,
    timeout_seconds: float = DEFAULT_DRY_RUN_TIMEOUT_SECONDS,
) -> WrapperDryRunResult:
    """Dry-run a ``run.form: wrapper`` script out-of-process without launching its inner binary."""
    decl = _wrapper_decl_from_spec(spec)
    inputs_tuple = tuple(Path(p) for p in inputs)
    out_path = script_support.ensure_safe_output_dir(Path(output_dir), params.get("_workspace_root"))
    dot_run_existed = (out_path / ".run").exists()
    heap_plan = jvm_heap.evaluate_spec_jvm_heap(spec, params, inputs_tuple, total_mem_bytes=available_mem_bytes)
    recorded_heap_env, proc_heap_env = jvm_heap.heap_plan_envs(heap_plan)
    json_out = _mk_temp_json(_DRY_RUN_PREFIX, out_path)
    ctx_out = _mk_temp_json(_CONTEXT_PREFIX, out_path) if _needs_context(decl) else None
    ignore_names = frozenset(p.name for p in (json_out, ctx_out) if p is not None)
    try:
        with golden_pins.dry_run_context_scope():
            base_cmd = render_wrapper_command(decl, spec, params, inputs_tuple, out_path, context_path=ctx_out)
            rendered_cmd = (
                jvm_heap.substitute_heap_tokens(
                    base_cmd, heap_plan.env_var, heap_plan.planned_mb, max_heap_mb=heap_plan.max_planned_mb)
                if heap_plan is not None else list(base_cmd)
            )
            before = _snapshot_output_tree(out_path, ignore_names)
            exec_argv, proc_env = _prepare_wrapper_exec(
                spec,
                [*rendered_cmd, _DRY_RUN_FLAG, str(json_out)],
                out_path,
                inputs_tuple,
                proc_heap_env,
                params,
            )
        _run_wrapper_subprocess(spec.name, exec_argv, cwd=out_path, env=proc_env, timeout_seconds=timeout_seconds)
        payload = _load_dry_run_payload(spec.name, json_out)
        _cleanup_bwrap_dot_run(out_path, dot_run_existed)
        after = _snapshot_output_tree(out_path, ignore_names)
    finally:
        _cleanup_temp_paths((json_out, ctx_out))
        _cleanup_bwrap_dot_run(out_path, dot_run_existed)
    inner_argv, steps = _parse_steps(spec.name, payload)
    env = _parse_env(spec.name, payload, recorded_heap_env)
    declared_files, declared_dirs = _parse_files_and_layout(spec.name, payload)
    files, layout = _merge_disk_changes(declared_files, declared_dirs, before, after)
    raw_kind = payload.get("kind")
    return WrapperDryRunResult(
        inner_argv=inner_argv,
        env=env,
        files=files,
        layout=layout,
        steps=steps,
        kind=str(raw_kind) if raw_kind is not None else None,
    )
