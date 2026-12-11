"""Sandboxed L4 check-script runner split out of ``result_checks.l4`` (Q1)."""
from __future__ import annotations

import contextlib
import json
import os
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, BinaryIO

from topdown_agent import path_bounds, platform_layer

from .. import toolsandbox
from .models import CheckStatus, L4CheckResult, L4Input, L4Limits, l4_res, resolve_pack_check_file

_CLEAN_ENV: dict[str, str] = {"PATH": "/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8"}


def _kill_proc_tree(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is not None:
        return
    if not platform_layer.IS_WINDOWS:
        with contextlib.suppress(OSError):
            os.killpg(proc.pid, signal.SIGKILL)
            return
    proc.kill()


def _read_bounded_stream(
    stream: BinaryIO | None, cap: int, kill_proc: subprocess.Popen[bytes] | None,
    out: list[bytes], overflow: list[bool],
) -> None:
    if stream is None:
        return
    total = 0
    try:
        while chunk := stream.read(8192):
            if total <= cap:
                out.append(chunk[: min(len(chunk), cap + 1 - total)])
            total += len(chunk)
            if total <= cap:
                continue
            overflow.append(True)
            if kill_proc is not None:
                _kill_proc_tree(kill_proc)
                break
    except OSError:
        return


def _write_stdin_async(stream: BinaryIO | None, payload: bytes) -> None:
    if stream is not None:
        with contextlib.suppress(BrokenPipeError, OSError):
            stream.write(payload)
        with contextlib.suppress(OSError):
            stream.close()


def _exec_script_subprocess(
    argv: list[str], payload: bytes, *, cwd: Path, timeout_s: float, limits: L4Limits, env: dict[str, str] | None,
) -> tuple[int | None, bytes, bytes, bool, bool]:
    """Run ``argv`` with non-blocking stdin feed, bounded capture, and timeout enforcement."""
    kw: dict[str, Any] = {
        "stdin": subprocess.PIPE, "stdout": subprocess.PIPE, "stderr": subprocess.PIPE, "cwd": str(cwd),
        **({"env": env} if env is not None else {}),
        **({} if platform_layer.IS_WINDOWS else {"start_new_session": True}),
    }
    proc = subprocess.Popen(argv, **kw)
    out_buf, err_buf, out_over, err_over = [], [], [], []
    out_args = (proc.stdout, limits.max_script_stdout_bytes, proc, out_buf, out_over)
    err_args = (proc.stderr, limits.max_script_stderr_bytes, None, err_buf, err_over)
    threads = [
        threading.Thread(target=_write_stdin_async, args=(proc.stdin, payload), daemon=True),
        threading.Thread(target=_read_bounded_stream, args=out_args, daemon=True),
        threading.Thread(target=_read_bounded_stream, args=err_args, daemon=True),
    ]
    for t in threads:
        t.start()
    timed_out, rc = False, None
    try:
        rc = proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        _kill_proc_tree(proc)
        try:
            rc = proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            with contextlib.suppress(subprocess.TimeoutExpired):
                rc = proc.wait(timeout=5.0)
        timed_out = True
    join_budget = 2.0 if timed_out else max(10.0, timeout_s)
    join_deadline = time.monotonic() + join_budget
    for t in threads:
        t.join(timeout=max(0.0, join_deadline - time.monotonic()))
    return rc, b"".join(out_buf), b"".join(err_buf), bool(out_over), timed_out


def _build_script_sandbox_plan(
    interp: str, script_path: Path, scratch_dir: Path, inp: L4Input, *, stage_dir: Path | None, ctx_path: Path,
) -> toolsandbox.ScriptSandboxPlan:
    """Delegate L4 check script sandboxing to the shared ``toolsandbox`` helper."""
    effective = script_path
    if stage_dir is not None:
        effective = stage_dir / script_path.name
        shutil.copyfile(script_path, effective)
        os.chmod(effective, 0o444)
    ro_inputs = [effective, ctx_path, *([inp.output_root] if inp.output_root.exists() else ())]
    if (
        inp.log_file is not None and (log_p := Path(inp.log_file)).exists()
        and not path_bounds.is_within(inp.output_root, log_p)
    ):
        ro_inputs.append(log_p)
    origin = str(getattr(inp.spec, "origin", "builtin"))
    return toolsandbox.prepare_script_sandbox(
        toolsandbox.ScriptSandboxRequest(
            command=[interp, str(effective), "--context", str(ctx_path)],
            origin=origin,
            output_root=scratch_dir,
            inputs=tuple(ro_inputs),
            workspace_root=inp.workspace_root,
            binary=interp,
            kind="check script",
        ),
    )


def _prepare_script_argv(
    cid: str, interp: str, script_path: Path, dirs: tuple[Path, Path, Path], inp: L4Input,
) -> tuple[list[str] | None, dict[str, str] | None, L4CheckResult | None]:
    scratch_dir, stage_dir, ctx_path = dirs
    origin, target = str(getattr(inp.spec, "origin", "builtin")), str(script_path)
    direct = ([interp, target, "--context", str(ctx_path)], _CLEAN_ENV, None)
    plan = _build_script_sandbox_plan(interp, script_path, scratch_dir, inp, stage_dir=None, ctx_path=ctx_path)
    if plan.argv is not None:
        return (plan.argv, None, None) if plan.sandboxed else direct
    if origin != "builtin":
        msg = (
            plan.error_message
            if plan.error_code == "SANDBOX_UNAVAILABLE" and plan.error_message
            else f"sandbox refused check script: {plan.error_message}"
        )
        return None, None, l4_res(cid, CheckStatus.FAILED, msg, target=target)
    if plan.error_code == "TOOL_LOCATION_REFUSED":
        # Official packs in the source tree may sit under protected source roots; stage read-only copy.
        staged = _build_script_sandbox_plan(
            interp, script_path, scratch_dir, inp, stage_dir=stage_dir, ctx_path=ctx_path,
        )
        if staged.argv is not None and staged.sandboxed:
            return staged.argv, None, None
    return direct


def _parse_script_json(cid: str, raw: bytes, target: str) -> L4CheckResult:
    try:
        obj = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        return l4_res(cid, CheckStatus.FAILED, f"check script produced invalid JSON output: {exc}", target=target)
    if not isinstance(obj, dict):
        return l4_res(cid, CheckStatus.FAILED, "check script JSON output must be an object", target=target)
    raw_st, ok_flag = obj.get("status"), obj.get("ok")
    status = (
        next((s for s in CheckStatus if s.value == raw_st.lower()), None) if isinstance(raw_st, str)
        else (CheckStatus.PASSED if ok_flag else CheckStatus.FAILED) if isinstance(ok_flag, bool) else None
    )
    if status is None:
        return l4_res(cid, CheckStatus.FAILED, "script JSON missing valid 'status' or boolean 'ok'", target=target)
    facts_raw = obj.get("facts")
    if facts_raw is not None and not isinstance(facts_raw, dict):
        return l4_res(cid, CheckStatus.FAILED, "check script JSON 'facts' must be an object", target=target)
    res_target = str(obj["target"]) if isinstance(obj.get("target"), str) else target
    facts = facts_raw if (status is CheckStatus.PASSED and isinstance(facts_raw, dict)) else {}
    return l4_res(cid, status, str(obj.get("reason") or status.value), target=res_target, facts=facts)


def run_script_check(decl: Mapping[str, Any], inp: L4Input) -> L4CheckResult:
    """Execute one declared L4 ``kind: script`` check inside the shared tool sandbox."""
    cid, pack = str(decl["id"]), getattr(inp.spec, "pack", None)
    if pack is None:
        return l4_res(cid, CheckStatus.FAILED, "script check requires pack metadata")
    script_path, err = resolve_pack_check_file(pack.suite_dir, str(decl["script"]))
    if err is not None or script_path is None:
        return l4_res(cid, CheckStatus.FAILED, err or "invalid check script path", target=str(decl["script"]))
    interp_name = str(decl.get("interpreter") or "python3")
    interp, interp_err = toolsandbox.resolve_script_interpreter(interp_name)
    if interp is None:
        return l4_res(cid, CheckStatus.FAILED, interp_err or f"unsupported script interpreter {interp_name!r}")
    if (lf_err := toolsandbox.check_shell_script_lf(script_path, interp_name)) is not None:
        return l4_res(cid, CheckStatus.FAILED, lf_err, target=str(script_path))
    max_t = inp.limits.max_script_timeout_seconds
    timeout_s = min(float(decl.get("timeout_seconds", max_t)), max_t)
    payload = json.dumps({
        "check_id": cid, "tool_id": str(getattr(inp.spec, "name", "")), "output_root": str(inp.output_root),
        "output_files": list(inp.output_files), "log_file": str(inp.log_file) if inp.log_file else None,
        "params": dict(inp.params),
    }).encode("utf-8")
    with tempfile.TemporaryDirectory(prefix="msryzen-l4-work-") as work_s, tempfile.TemporaryDirectory(
        prefix="msryzen-l4-stage-",
    ) as stg_s:
        ctx_path = Path(stg_s) / "l4_context.json"
        ctx_path.write_bytes(payload)
        os.chmod(ctx_path, 0o444)
        argv, env, blocked = _prepare_script_argv(cid, interp, script_path, (Path(work_s), Path(stg_s), ctx_path), inp)
        if blocked is not None or argv is None:
            return blocked or l4_res(cid, CheckStatus.FAILED, "unable to prepare script sandbox")
        rc, out_b, err_b, overflow, timed_out = _exec_script_subprocess(
            argv, payload, cwd=Path(work_s), timeout_s=timeout_s, limits=inp.limits, env=env,
        )
    target = str(script_path)
    if overflow:
        msg = f"script stdout exceeded {inp.limits.max_script_stdout_bytes} byte limit"
        return l4_res(cid, CheckStatus.FAILED, msg, target=target)
    if timed_out:
        return l4_res(cid, CheckStatus.FAILED, f"check script timed out after {timeout_s:g}s", target=target)
    if rc != 0:
        err_msg = err_b.decode("utf-8", errors="replace").strip()[:200]
        detail = f": {err_msg}" if err_msg else ""
        return l4_res(cid, CheckStatus.FAILED, f"check script exited with code {rc}{detail}", target=target)
    return _parse_script_json(cid, out_b, target)
