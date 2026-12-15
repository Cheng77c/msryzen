"""The agent's `bash` tool — sandboxed shell execution.

Interface shape follows langchain_community's ShellInput (commands: str|list),
but the executor is our own: that implementation is sync-only (blockbuster
would reject it inside our async graph), has no cwd, no configurable timeout,
no output cap, and swallows stderr into None.

Everything that touches the filesystem goes through asyncio.to_thread. The
sandbox helpers are ordinary synchronous functions — `check_sandbox` alone
reaches os.access via shutil.which, and cleanup calls os.rmdir/os.remove, all
of which blockbuster wraps. This project has already shipped three of these
(compact's mkdir, submit's getcwd, execute's access); none of them are worth
re-learning here.
"""
from __future__ import annotations

from topdown_agent.service import bounded_walk

import ast
import asyncio
import hashlib
import os
import re
import shlex
import stat
import time
import uuid
from contextlib import suppress
from enum import Enum
from pathlib import Path
from typing import Any

from topdown_agent import platform_layer
from topdown_agent.platform_layer import process_ops
from topdown_agent.agent import bash_rules, bash_targets, inplace_guard
from topdown_agent.agent.tools import _winshell
from topdown_agent.path_bounds import is_within
from topdown_agent.runtime import table_overwrite_notice
from topdown_agent.service.limits import (
    build_prlimit_prefix,
    files_cut_at_size_limit,
    files_written_since,
    prlimit_available,
    resolve_limits,
    size_limit_note,
    stopped_writing_note,
)
from topdown_agent.service.sandbox import (
    DEFAULT_DENY_WRITE,
    SandboxConfigError,
    SandboxUnavailable,
    build_bwrap_argv,
    build_direct_argv,
    check_sandbox,
    close_demo_mount_fds,
    default_deny_read,
    fresh_proc_mountable,
    is_desktop,
    lease_mount_points,
    lease_tmp_mount_points,
    network_allowed,
    plan_with_mount_cleanup,
    pin_demo_mounts,
    spawn_args,
    package_dir,
    prepare_demo_package_dir,
    prepare_empty_dir,
    require_demo_writable_mounts,
    release_mount_points,
    shell_writable_mounts,
    thread_workspace_root,
    validate_demo_mount_plan,
)
from topdown_agent.workspace.layout import bash_output_dir, scratch_tmp_path

DEFAULT_TIMEOUT_S = 120
MAX_OUTPUT_BYTES = 100_000
# Hard ceiling on what one command may produce. Past this the command is killed:
# 8 MB is already far beyond what paging through with read_file can serve, and
# the alternative — reading on and discarding the middle — hides a runaway loop
# instead of reporting it. A command with genuinely large output should redirect
# it to a file itself.
MAX_CAPTURE_BYTES = 8 * 1024 * 1024
_CHUNK_BYTES = 64 * 1024
_REAP_TIMEOUT_S = 10

# bwrap isolates the filesystem, not the machine: a runaway loop pins a core and
# a runaway redirect fills the disk. cpu_seconds is generous relative to the
# 120s wall clock because CPU time is summed across the whole process tree.
# rss_percent is carried for parity with the tool runner's config shape but is
# NOT enforced here — memory is the runner's RSS watchdog's job, and this path
# has no watchdog (see the report; a candidate for the tool-wiring task).
_BASH_LIMITS_DEFAULT = {"cpu_seconds": 600, "fsize_gb": 8, "rss_percent": 50}
_ORIG_BASH_LIMITS_DEFAULT = dict(_BASH_LIMITS_DEFAULT)
_SPILL_PREVIEW_CHARS = 600
_FOOTER_OK = "[Command succeeded with exit code 0]"
_MAX_REWRITE_CHECK_BYTES = 2 * 1024 * 1024
_MAX_REWRITE_CANDIDATES = 16
_MAX_NOOP_REPORT_PATHS = 5
_HEREDOC_RE = re.compile(r"<<(-?)\s*(?:(['\"])([A-Za-z_][A-Za-z0-9_]*)\2|([A-Za-z_][A-Za-z0-9_]*))")
_PY_PROG_RE = re.compile(r"^python(?:\d+(?:\.\d+)*)?(?:\.exe)?$")
_REWRITE_HINT_RE = re.compile(r"\b(?:python|(?:g?(?:sed|awk)|perl|ruby|sort|mv)\b)", re.IGNORECASE)
_NEXT_SANDBOX = "Nothing ran. Fix what the message names if it is in the workspace, else tell the user."
_NEXT_DEMO_PLAN = "Nothing ran. Tell the user this session could not be cleared to run the command."
_NEXT_TIMEOUT = "Check what it already wrote, then run it again with a larger max_runtime_s or split the work."
_NEXT_LOCAL_PACKAGE = "Fix the cause shown in data.output (missing components are listed at its end), then retry."
_SANDBOX_FAILED = "The sandbox could not be prepared: {}"
_TIMEOUT = "The command timed out after {}s and was stopped."
_OFFLINE_ON_DESKTOP = "Offline local package operations need network isolation, which the desktop profile lacks."


def _spill(text: str, workspace: str, thread_id: str | None = None) -> str:
    """Persist oversized output and return a head/tail preview + the path.

    A DIA report or a `find` over a run directory is tens of thousands of lines;
    pasting that into the conversation costs more context than the whole task.
    The full text stays on disk inside the workspace, where read_file can page
    through it — the path is workspace-relative because that is what read_file
    takes, and it matches the sandboxed shell's cwd.
    """
    head, tail = text[:_SPILL_PREVIEW_CHARS], text[-_SPILL_PREVIEW_CHARS:]
    preview = f"{head}\n... [output truncated: {len(text)} chars total] ...\n{tail}\n"

    if not thread_id:
        return f"{preview}The rest could not be saved to disk: missing thread id."
    try:
        out_dir = bash_output_dir(workspace, str(thread_id))
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{uuid.uuid4().hex[:12]}.log"
        path.write_text(text, encoding="utf-8")
    except (OSError, ValueError) as exc:
        # A full disk (this project has lost files to EDQUOT), a read-only
        # workspace, or the name squatted by a file. The agent still gets its
        # output and a reason; raising here would abort the turn instead.
        return f"{preview}The rest could not be saved to disk: {own_message(exc)}"
    rel = os.path.relpath(path, workspace)
    return (
        f"{preview}Full output saved to {rel} — use read_file with offset/limit "
        "to page through it."
    )


class _Reason(Enum):
    """Why capture stopped."""

    EOF = "eof"            # the command finished on its own
    TIMEOUT = "timeout"    # wall-clock budget spent
    OVERFLOW = "overflow"  # byte budget spent


async def _capture(proc, timeout_s: int) -> tuple[bytes, _Reason]:
    """Read the merged output stream under a byte budget and a deadline.

    `communicate()` cannot be used here. It buffers the whole stream before any
    cap applies, so `yes` reached 2.5 GB RSS in five seconds — the 100KB limit
    protects the context window, not the process. Reading in chunks bounds
    memory at the budget, and pipe backpressure throttles the writer for free:
    measured 22 MB peak against 1.3 GB for communicate() on the same command.
    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s
    chunks: list[bytes] = []
    total = 0
    while True:
        if total > MAX_CAPTURE_BYTES:
            return b"".join(chunks), _Reason.OVERFLOW
        remaining = deadline - loop.time()
        if remaining <= 0:
            return b"".join(chunks), _Reason.TIMEOUT
        try:
            chunk = await asyncio.wait_for(
                proc.stdout.read(_CHUNK_BYTES), timeout=remaining
            )
        except asyncio.TimeoutError:
            return b"".join(chunks), _Reason.TIMEOUT
        if not chunk:
            return b"".join(chunks), _Reason.EOF
        chunks.append(chunk)
        total += len(chunk)


async def _reap(proc) -> None:
    """Collect the exit status of a command whose output already hit EOF."""
    with suppress(asyncio.TimeoutError):
        await asyncio.wait_for(proc.wait(), timeout=_REAP_TIMEOUT_S)


async def _terminate(proc) -> None:
    """Kill a command that overran, and make sure it is actually reaped.

    Draining to EOF after the kill is not optional: asyncio's `Process.wait()`
    does not complete while the stdout pipe is still connected, so the obvious
    `proc.kill(); await proc.wait()` deadlocks — measured, it never returned.
    Every wait here is bounded so this function cannot become the new hang.
    """
    if getattr(proc, "returncode", None) is None:
        pid = getattr(proc, "pid", None)
        if isinstance(pid, int) and pid > 0:
            process_ops.kill_process_group(pid, leader_only=True)
        with suppress(ProcessLookupError):
            proc.kill()
    with suppress(asyncio.TimeoutError):
        await asyncio.wait_for(_drain(proc), timeout=_REAP_TIMEOUT_S)
    await _reap(proc)


async def _drain(proc) -> None:
    while await proc.stdout.read(_CHUNK_BYTES):
        pass


def _split_shell_events(
    line: str,
    initial_prev_op: str | None = None,
    paren_kinds: list[str] | None = None,
) -> tuple[list[tuple[str, str, str | None, str | None]], str | None]:
    """Split one logical shell line into ``(kind, text, prev_op, next_op)`` events outside quotes."""
    events: list[tuple[str, str, str | None, str | None]] = []
    buf: list[str] = []
    if paren_kinds is None:
        paren_kinds = []
    in_sq = False
    in_dq = False
    escaped = False
    pending_prev = initial_prev_op
    i = 0
    n = len(line)

    def _flush_stmt(next_op: str | None) -> None:
        nonlocal pending_prev
        seg = "".join(buf).strip()
        buf.clear()
        if seg:
            events.append(("stmt", seg, pending_prev, next_op))
        pending_prev = next_op

    while i < n:
        ch = line[i]
        if escaped:
            buf.append(ch)
            escaped = False
            i += 1
            continue
        if ch == "\\" and not in_sq:
            buf.append(ch)
            escaped = True
            i += 1
            continue
        if ch == "'" and not in_dq:
            in_sq = not in_sq
            buf.append(ch)
            i += 1
            continue
        if ch == '"' and not in_sq:
            in_dq = not in_dq
            buf.append(ch)
            i += 1
            continue
        if not in_sq and not in_dq:
            if ch == "(":
                prefix = "".join(buf).strip()
                if "expr" not in paren_kinds and prefix in ("", "then", "else", "elif", "do", "{"):
                    if prefix:
                        events.append(("stmt", prefix, pending_prev, ";"))
                        buf.clear()
                        pending_prev = None
                    events.append(("open", "", pending_prev, None))
                    paren_kinds.append("sub")
                    pending_prev = None
                else:
                    paren_kinds.append("expr")
                    buf.append(ch)
                i += 1
                continue
            if ch == ")" and paren_kinds:
                if paren_kinds.pop() == "sub":
                    _flush_stmt(None)
                    events.append(("close", "", None, None))
                    pending_prev = None
                else:
                    buf.append(ch)
                i += 1
                continue
            if "expr" not in paren_kinds:
                two = line[i : i + 2]
                if two in ("&&", "||", "|&"):
                    _flush_stmt(two)
                    i += 2
                    continue
                if ch in ";|&":
                    _flush_stmt(ch)
                    i += 1
                    continue
        buf.append(ch)
        i += 1

    trailing_op = pending_prev if not "".join(buf).strip() else None
    _flush_stmt(None)
    return events, trailing_op


def _unquoted_heredoc_markers(line: str) -> list[tuple[str, bool]]:
    """Find ``<<DELIM`` heredoc markers outside single/double quotes on a shell line."""
    markers: list[tuple[str, bool]] = []
    in_sq = False
    in_dq = False
    escaped = False
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if escaped:
            escaped = False
            i += 1
            continue
        if ch == "\\" and not in_sq:
            escaped = True
            i += 1
            continue
        if ch == "'" and not in_dq:
            in_sq = not in_sq
        elif ch == '"' and not in_sq:
            in_dq = not in_dq
        elif not in_sq and not in_dq and line[i : i + 2] == "<<" and (i + 2 >= n or line[i + 2] != "<"):
            m = _HEREDOC_RE.match(line, i)
            if m:
                strip_tabs = bool(m.group(1))
                delim = m.group(3) or m.group(4) or ""
                if delim:
                    markers.append((delim, strip_tabs))
                i = m.end()
                continue
        i += 1
    return markers


def _read_logical_header(lines: list[str], start: int) -> tuple[str, int]:
    """Read one logical shell header line across open quotes and backslash line continuations."""
    chunks: list[str] = []
    in_sq = False
    in_dq = False
    i = start
    while i < len(lines):
        line = lines[i]
        i += 1
        escaped = False
        for ch in line:
            if escaped:
                escaped = False
                continue
            if ch == "\\" and not in_sq:
                escaped = True
                continue
            if ch == "'" and not in_dq:
                in_sq = not in_sq
            elif ch == '"' and not in_sq:
                in_dq = not in_dq
        if escaped and not in_sq:
            chunks.append(line[:-1])
            continue
        chunks.append(line)
        if not in_sq and not in_dq:
            return "".join(chunks), i
        chunks.append("\n")
    return "".join(chunks), i


def _iter_shell_statements(command: str) -> list[tuple[str, str, str | None, str | None, list[str]]]:
    """Return ``(kind, statement_text, prev_op, next_op, attached_heredoc_bodies)`` for *command*."""
    lines = command.splitlines()
    out: list[tuple[str, str, str | None, str | None, list[str]]] = []
    i = 0
    prev_line_op: str | None = None
    paren_kinds: list[str] = []
    while i < len(lines):
        header, i = _read_logical_header(lines, i)
        markers = _unquoted_heredoc_markers(header)
        bodies: list[str] = []
        for delim, strip_tabs in markers:
            body_lines: list[str] = []
            while i < len(lines):
                cand = lines[i]
                i += 1
                check = cand.lstrip("\t") if strip_tabs else cand
                if check.rstrip("\r") == delim:
                    break
                body_lines.append(cand)
            bodies.append("\n".join(body_lines))
        events, trailing_op = _split_shell_events(
            header, initial_prev_op=prev_line_op, paren_kinds=paren_kinds
        )
        stmt_indices = [idx for idx, ev in enumerate(events) if ev[0] == "stmt"]
        last_stmt_idx = stmt_indices[-1] if stmt_indices else -1
        for idx, (kind, seg, prev_op, next_op) in enumerate(events):
            attached = (
                bodies
                if kind == "stmt" and (idx == last_stmt_idx or "<<-" in seg or "<<" in seg)
                else []
            )
            out.append((kind, seg, prev_op, next_op, attached))
        prev_line_op = trailing_op if trailing_op in ("&&", "||", "|", "|&") else "\n"
    return out


def _python_ast_rewrite_targets(code: str) -> set[str]:
    """Return path literals targeted for in-place read+write by an inline Python snippet."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return set()

    env: dict[str, set[str]] = {}

    def _resolve_paths(node: ast.AST) -> set[str]:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return {node.value}
        if isinstance(node, ast.Name):
            return set(env.get(node.id, ()))
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            vals: set[str] = set()
            for elt in node.elts:
                vals.update(_resolve_paths(elt))
            return vals
        if isinstance(node, ast.Call):
            fn = node.func
            fn_name = fn.id if isinstance(fn, ast.Name) else fn.attr if isinstance(fn, ast.Attribute) else ""
            if fn_name == "Path" and node.args:
                return _resolve_paths(node.args[0])
        return set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            vals = _resolve_paths(node.value)
            if vals:
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        env.setdefault(tgt.id, set()).update(vals)
        elif isinstance(node, ast.AnnAssign) and node.value and isinstance(node.target, ast.Name):
            vals = _resolve_paths(node.value)
            if vals:
                env.setdefault(node.target.id, set()).update(vals)
        elif isinstance(node, ast.For) and isinstance(node.target, ast.Name):
            vals = _resolve_paths(node.iter)
            if vals:
                env.setdefault(node.target.id, set()).update(vals)

    reads: set[str] = set()
    writes: set[str] = set()
    in_place: set[str] = set()

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        if isinstance(fn, ast.Name) and fn.id == "open":
            target_arg = node.args[0] if node.args else next((kw.value for kw in node.keywords if kw.arg == "file"), None)
            if target_arg is None:
                continue
            mode_arg = node.args[1] if len(node.args) > 1 else next((kw.value for kw in node.keywords if kw.arg == "mode"), None)
            mode = mode_arg.value if isinstance(mode_arg, ast.Constant) and isinstance(mode_arg.value, str) else "r"
            paths = _resolve_paths(target_arg)
            if "w" in mode or "x" in mode:
                # Truncating/exclusive open wipes existing contents before any read on this handle.
                writes.update(paths)
            elif "+" in mode:
                reads.update(paths)
                writes.update(paths)
            elif "a" not in mode:
                reads.update(paths)
        elif isinstance(fn, ast.Attribute):
            if fn.attr in {"read_text", "read_bytes"}:
                reads.update(_resolve_paths(fn.value))
            elif fn.attr in {"write_text", "write_bytes"}:
                writes.update(_resolve_paths(fn.value))
            elif fn.attr in {"input", "FileInput"} and isinstance(fn.value, ast.Name) and fn.value.id == "fileinput":
                inplace_kw = next((kw.value for kw in node.keywords if kw.arg == "inplace"), None)
                if isinstance(inplace_kw, ast.Constant) and bool(inplace_kw.value):
                    files_arg = node.args[0] if node.args else next((kw.value for kw in node.keywords if kw.arg == "files"), None)
                    if files_arg is not None:
                        in_place.update(_resolve_paths(files_arg))
            elif fn.attr == "replace" and isinstance(fn.value, ast.Name) and fn.value.id == "os" and len(node.args) >= 2 or fn.attr == "move" and isinstance(fn.value, ast.Name) and fn.value.id == "shutil" and len(node.args) >= 2:
                writes.update(_resolve_paths(node.args[1]))
    return in_place | (reads & writes)


def _cli_inplace_operands(prog: str, args: list[str]) -> set[str]:
    """Return file operands explicitly targeted for in-place modification by CLI flags."""
    return inplace_guard.cli_inplace_operands(prog, args)


def _extract_redirect_writes(stmt: str) -> tuple[str, list[str]]:
    """Strip unquoted output/heredoc redirects from *stmt* and return output redirect targets."""
    redirects: list[str] = []
    out: list[str] = []
    in_sq = False
    in_dq = False
    escaped = False
    i = 0
    n = len(stmt)
    while i < n:
        ch = stmt[i]
        if escaped:
            out.append(ch)
            escaped = False
            i += 1
            continue
        if ch == "\\" and not in_sq:
            out.append(ch)
            escaped = True
            i += 1
            continue
        if ch == "'" and not in_dq:
            in_sq = not in_sq
            out.append(ch)
            i += 1
            continue
        if ch == '"' and not in_sq:
            in_dq = not in_dq
            out.append(ch)
            i += 1
            continue
        if not in_sq and not in_dq:
            m = re.match(r"(\d*)(>>?|<<-?)", stmt[i:])
            if m and (i == 0 or stmt[i - 1].isspace() or stmt[i - 1] in ";&|"):
                op = m.group(2)
                j = i + m.end()
                if stmt[j : j + 1] == "&":
                    while j < n and not stmt[j].isspace():
                        j += 1
                    out.append(" ")
                    i = j
                    continue
                while j < n and stmt[j].isspace():
                    j += 1
                tok_chars: list[str] = []
                tsq = tdq = tesc = False
                while j < n:
                    c = stmt[j]
                    if tesc:
                        tok_chars.append(c)
                        tesc = False
                    elif c == "\\" and not tsq:
                        tesc = True
                    elif c == "'" and not tdq:
                        tsq = not tsq
                    elif c == '"' and not tsq:
                        tdq = not tdq
                    elif not tsq and not tdq and c.isspace():
                        break
                    else:
                        tok_chars.append(c)
                    j += 1
                target = "".join(tok_chars)
                if op.startswith(">") and target:
                    redirects.append(target)
                out.append(" ")
                i = j
                continue
        out.append(ch)
        i += 1
    return "".join(out), redirects


def _resolve_existing_file(raw: str, cur_dir: Path, ws_root: Path) -> Path | None:
    if not raw or "$" in raw or raw == "-":
        return None
    for base in ([cur_dir, ws_root] if cur_dir != ws_root else [ws_root]):
        cand = Path(raw) if Path(raw).is_absolute() else (base / raw)
        if not is_within(ws_root, cand):
            continue
        try:
            resolved = cand.resolve()
            st = resolved.stat()
        except OSError:
            continue
        if stat.S_ISREG(st.st_mode) and st.st_size <= _MAX_REWRITE_CHECK_BYTES:
            return resolved
    return None


def _extract_inplace_rewrite_candidates(command: str, workspace: str) -> list[Path]:
    """Identify existing workspace files demonstrably targeted for an in-place rewrite."""
    if not command or not _REWRITE_HINT_RE.search(command):
        return []
    ws_root = Path(workspace).resolve()
    base_dir = ws_root
    cur_dir = ws_root
    subshell_stack: list[tuple[str, Path, Path, str | None]] = []
    ctrl_stack: list[tuple[str, Path, Path]] = []
    candidates: list[Path] = []
    seen_cand: set[Path] = set()
    prior_inputs: set[Path] = set()
    redirect_targets: set[Path] = set()

    def _add(raw: str) -> None:
        resolved = _resolve_existing_file(raw, cur_dir, ws_root)
        if resolved is not None and resolved not in seen_cand and len(candidates) < _MAX_REWRITE_CANDIDATES:
            seen_cand.add(resolved)
            candidates.append(resolved)

    for kind, stmt, prev_op, next_op, heredocs in _iter_shell_statements(command):
        if kind == "open":
            if prev_op != "&&":
                cur_dir = base_dir
            subshell_stack.append(("sub", base_dir, cur_dir, prev_op))
            base_dir = cur_dir
            continue
        if kind == "close":
            if subshell_stack and subshell_stack[-1][0] == "sub":
                _, base_dir, cur_dir, _ = subshell_stack.pop()
            continue
        if prev_op != "&&":
            cur_dir = base_dir

        cleaned, redirs = _extract_redirect_writes(stmt)
        for r in redirs:
            cand = Path(r) if Path(r).is_absolute() else (cur_dir / r)
            if is_within(ws_root, cand):
                with suppress(OSError):
                    redirect_targets.add(cand.resolve())
        try:
            tokens = shlex.split(cleaned, posix=True)
        except ValueError:
            tokens = [
                t[1:-1] if len(t) >= 2 and t[0] == t[-1] and t[0] in ("'", '"') else t
                for t in cleaned.split()
            ]
        while tokens:
            head = tokens[0]
            if head == "{":
                subshell_stack.append(("brace", base_dir, cur_dir, prev_op))
                tokens.pop(0)
            elif head == "if":
                ctrl_stack.append(("if", base_dir, cur_dir))
                tokens.pop(0)
            elif head in {"elif", "else"}:
                if ctrl_stack and ctrl_stack[-1][0] == "if":
                    _, base_dir, cur_dir = ctrl_stack[-1]
                tokens.pop(0)
            elif head in {"while", "until", "for", "select"}:
                ctrl_stack.append(("loop", base_dir, cur_dir))
                tokens.pop(0)
            elif head == "case":
                ctrl_stack.append(("case", base_dir, cur_dir))
                tokens.clear()
            elif head in {"then", "do"}:
                tokens.pop(0)
            elif head == "fi":
                if ctrl_stack and ctrl_stack[-1][0] == "if":
                    _, base_dir, cur_dir = ctrl_stack.pop()
                tokens.pop(0)
            elif head == "done":
                if ctrl_stack and ctrl_stack[-1][0] == "loop":
                    _, base_dir, cur_dir = ctrl_stack.pop()
                tokens.pop(0)
            elif head == "esac":
                if ctrl_stack and ctrl_stack[-1][0] == "case":
                    _, base_dir, cur_dir = ctrl_stack.pop()
                tokens.pop(0)
            elif head == "}":
                if subshell_stack and subshell_stack[-1][0] == "brace":
                    _, s_base, s_cur, enter_op = subshell_stack.pop()
                    if enter_op in {"&&", "||", "|", "|&"} or next_op in {"|", "|&", "&"}:
                        base_dir, cur_dir = s_base, s_cur
                tokens.pop(0)
            else:
                break
        while tokens and ("=" in tokens[0] and not tokens[0].startswith("-") or tokens[0] in {"env", "command"}):
            tokens.pop(0)
        if not tokens:
            continue
        prog = Path(tokens[0]).name.lower().removesuffix(".exe")
        args = tokens[1:]

        if prog == "cd" and args:
            if next_op not in {"|", "|&", "&"}:
                tgt = args[0]
                cand_dir = ws_root if tgt == "~" else (Path(tgt) if Path(tgt).is_absolute() else cur_dir / tgt)
                if is_within(ws_root, cand_dir):
                    with suppress(OSError):
                        resolved_dir = cand_dir.resolve()
                        if resolved_dir.is_dir():
                            cur_dir = resolved_dir
                            if prev_op in (None, ";", "\n"):
                                base_dir = resolved_dir
            continue

        if _PY_PROG_RE.match(prog):
            inline_blocks: list[str] = []
            i = 0
            saw_dash = False
            script_file = False
            while i < len(args):
                tok = args[i]
                if tok == "-c" and i + 1 < len(args):
                    inline_blocks.append(args[i + 1])
                    i += 2
                    continue
                if tok == "-":
                    saw_dash = True
                elif not tok.startswith("-"):
                    script_file = True
                i += 1
            if (saw_dash or not script_file) and heredocs:
                inline_blocks.extend(heredocs)
            for code in inline_blocks:
                for raw in _python_ast_rewrite_targets(code):
                    _add(raw)
        elif prog in {"sed", "gsed", "awk", "gawk", "perl", "ruby", "sort"}:
            for raw in _cli_inplace_operands(prog, args):
                _add(raw)
            if prog in {"perl", "ruby"} and not _cli_inplace_operands(prog, args):
                for idx, tok in enumerate(args):
                    if tok in {"-e", "-E"} and idx + 1 < len(args):
                        code = args[idx + 1]
                        if re.search(r">\s*|open\s*\(", code):
                            for q in re.findall(r"""['"]([^'"]+)['"]""", code):
                                if code.count(q) >= 2:
                                    _add(q)
        elif prog == "mv":
            non_opts = [t for t in args if not t.startswith("-")]
            if len(non_opts) >= 2:
                src_raw, dst_raw = non_opts[-2], non_opts[-1]
                src_cand = Path(src_raw) if Path(src_raw).is_absolute() else (cur_dir / src_raw)
                dst_res = _resolve_existing_file(dst_raw, cur_dir, ws_root)
                with suppress(OSError):
                    src_res = src_cand.resolve()
                    if dst_res is not None and src_res != dst_res and src_res in redirect_targets and dst_res in prior_inputs:
                        _add(dst_raw)

        for tok in args:
            if tok and not tok.startswith("-"):
                res = _resolve_existing_file(tok, cur_dir, ws_root)
                if res is not None:
                    prior_inputs.add(res)

    return candidates


def _snapshot_rewrite_candidates(command: str, workspace: str) -> dict[Path, tuple[int, int, int, int, str]]:
    """Record pre-execution metadata and sha256 for in-place rewrite candidates."""
    snap: dict[Path, tuple[int, int, int, int, str]] = {}
    for p in _extract_inplace_rewrite_candidates(command, workspace):
        try:
            st = p.stat()
            if not stat.S_ISREG(st.st_mode) or st.st_size > _MAX_REWRITE_CHECK_BYTES:
                continue
            digest = hashlib.sha256(p.read_bytes()).hexdigest()
            snap[p] = (st.st_ino, st.st_mtime_ns, st.st_ctime_ns, st.st_size, digest)
        except OSError:
            continue
    return snap


def _insert_note_before_exit0(out: str, note: str) -> str:
    """Insert a non-blocking bracketed notice immediately before the exit-0 footer."""
    if not note:
        return out
    trimmed = out.rstrip()
    if trimmed == _FOOTER_OK:
        return f"{note}\n{_FOOTER_OK}"
    suffix = f"\n{_FOOTER_OK}"
    if trimmed.endswith(suffix):
        return f"{trimmed[:-len(suffix)]}\n{note}{suffix}"
    return out


def _attach_noop_rewrite_note(
    out: str, snapshot: dict[Path, tuple[int, int, int, int, str]], workspace: str
) -> str:
    """Append a deterministic non-blocking note before exit-0 footer if an in-place rewrite changed 0 bytes."""
    ws_root = Path(workspace).resolve()
    noop: list[str] = []
    for p, (b_ino, b_mtime, b_ctime, b_size, b_sha) in snapshot.items():
        try:
            st = p.stat()
            if not stat.S_ISREG(st.st_mode) or st.st_size != b_size:
                continue
            if st.st_ino == b_ino and st.st_mtime_ns == b_mtime and st.st_ctime_ns == b_ctime:
                continue
            if hashlib.sha256(p.read_bytes()).hexdigest() != b_sha:
                continue
            noop.append(os.path.relpath(p, ws_root).replace(os.sep, "/"))
        except OSError:
            continue
    if not noop:
        return out
    shown = ", ".join(noop[:_MAX_NOOP_REPORT_PATHS])
    if len(noop) > _MAX_NOOP_REPORT_PATHS:
        shown += f" (+{len(noop) - _MAX_NOOP_REPORT_PATHS} more)"
    note = (
        f"[Note: {shown} rewritten in-place during this command with identical content (0 bytes changed); "
        "verify the replacement pattern or inputs before continuing. / "
        f"提示：本次命令已原位重写 {shown}，但内容哈希未变化（0 字节变动）；请核对匹配模式或输入后再继续。]"
    )
    return _insert_note_before_exit0(out, note)


def _snapshot_pre_exec(
    command: str, workspace: str
) -> tuple[dict[Path, tuple[int, int, int, int, str]], dict[Path, table_overwrite_notice.TableSnapshot]]:
    return (
        _snapshot_rewrite_candidates(command, workspace),
        table_overwrite_notice.snapshot_workspace_table_headers(command, workspace),
    )


def _attach_post_exec_notes(
    out: str,
    rewrite_snap: dict[Path, tuple[int, int, int, int, str]],
    table_snap: dict[Path, table_overwrite_notice.TableSnapshot],
    workspace: str,
) -> str:
    if rewrite_snap:
        out = _attach_noop_rewrite_note(out, rewrite_snap, workspace)
    if table_snap:
        losses = table_overwrite_notice.collect_overwritten_column_losses(table_snap, workspace)
        if losses:
            out = _insert_note_before_exit0(
                out, table_overwrite_notice.format_table_column_loss_notice(losses)
            )
    return out


async def run_sandboxed(
    command: str, *, workspace: str, timeout_s: int = DEFAULT_TIMEOUT_S, thread_id: str | None = None
) -> str:
    """Run *command* rooted at *workspace*, in this profile. Never raises.

    `sandbox` builds a bwrap argv; `desktop` runs the command as an ordinary
    child of this process (service/sandbox.py documents what the two share —
    the environment whitelist, the bash rules, the working directory).

    A tool-level failure (nothing ran, or the command timed out) comes back as a
    failure receipt rather than an exception: the agent can only react to what it reads.
    """
    rewrite_snap, table_snap = await asyncio.to_thread(_snapshot_pre_exec, command, workspace)
    out = await _run_sandboxed_exec(command, workspace=workspace, timeout_s=timeout_s, thread_id=thread_id)
    if (rewrite_snap or table_snap) and out.rstrip().endswith(_FOOTER_OK):
        out = await asyncio.to_thread(
            _attach_post_exec_notes, out, rewrite_snap, table_snap, workspace
        )
    return out


async def _prepare_exec_env(command: str, workspace: str, thread_id: str | None) -> dict[str, object] | str:
    """Resolve profile, demo plan, and sandbox mounts for a shell invocation."""
    desktop = is_desktop() or platform_layer.IS_WINDOWS
    from topdown_agent.service.sandbox import require_demo_execution_plan, session_package_dir

    try:
        demo_plan = require_demo_execution_plan(workspace)
    except SandboxConfigError as exc:
        return tool_error("DEMO_PLAN_REQUIRED", own_message(exc), _NEXT_DEMO_PLAN)
    if demo_plan and (platform_layer.IS_WINDOWS or desktop):
        return tool_error("SANDBOX_REQUIRED", "A demo-approved command requires the sandbox.", _NEXT_DEMO_PLAN)
    if (platform_layer.IS_WINDOWS or desktop) and bash_rules.has_offline_package_operation(command):
        return tool_error("SANDBOX_REQUIRED", _OFFLINE_ON_DESKTOP, "Use the sandbox profile for this offline command.")
    if desktop:
        return {"desktop": True, "workspace": workspace, "thread_id": thread_id}
    try:
        bwrap, empty_dir = await asyncio.to_thread(check_sandbox), await prepare_empty_dir()
        allow_w, tmp_dir, pkg_dir = await asyncio.to_thread(
            shell_writable_mounts, workspace, package_dir(), session_package_dir, thread_id=thread_id)
        await asyncio.to_thread(require_demo_writable_mounts, workspace, allow_w, tmp_dir, pkg_dir)
        if demo_plan:
            await asyncio.to_thread(validate_demo_mount_plan, demo_plan, workspace,
                                    package_dir(), session_package_dir, thread_id=thread_id)
            workspace = demo_plan["workspace"]
            allow_w, tmp_dir, pkg_dir = demo_plan["allow_write"], demo_plan["tmp_dir"], demo_plan["package_dir"]
        if pkg_dir is not None:
            fn = prepare_demo_package_dir if demo_plan else os.makedirs
            arg = demo_plan if demo_plan else os.path.join(pkg_dir, "R")
            await asyncio.to_thread(fn, arg, **({} if demo_plan else {"exist_ok": True}))
    except SandboxUnavailable as exc:
        return tool_error("SANDBOX_UNAVAILABLE", own_message(exc), _NEXT_SANDBOX)
    except (SandboxConfigError, OSError) as exc:
        msg = exc.strerror or exc if isinstance(exc, OSError) and not demo_plan else own_message(exc)
        return tool_error("SANDBOX_UNAVAILABLE", str(msg), _NEXT_SANDBOX)
    return {"desktop": False, "workspace": workspace, "thread_id": thread_id, "demo_plan": demo_plan, "bwrap": bwrap,
            "empty_dir": empty_dir, "deny_write": list(DEFAULT_DENY_WRITE), "allow_write": allow_w, "tmp_dir": tmp_dir,
            "pkg_dir": pkg_dir}


def _build_bwrap_plan(command: str, env: dict[str, object]) -> tuple[list[str], Any]:
    """Build sandbox bwrap argv and leased mount points synchronously."""
    from topdown_agent.service.sandbox import session_package_dir

    ws, tid, demo_plan = str(env["workspace"]), env["thread_id"], env["demo_plan"]
    allow_w, tmp_dir, pkg_dir = env["allow_write"], env["tmp_dir"], env["pkg_dir"]
    deny_w, bwrap, empty_dir = env["deny_write"], str(env["bwrap"]), str(env["empty_dir"])
    if demo_plan and (is_desktop() or platform_layer.IS_WINDOWS):
        raise SandboxConfigError("a demo-approved command requires the sandbox")
    require_demo_writable_mounts(ws, allow_w, tmp_dir, pkg_dir)
    mp = lease_mount_points(allow_write=allow_w, deny_write=deny_w, package_dir=pkg_dir, tmp_dir=tmp_dir)
    try:
        if demo_plan:
            validate_demo_mount_plan(demo_plan, ws, package_dir(), session_package_dir, thread_id=tid)
            mp = pin_demo_mounts(demo_plan, mp)
        argv = build_bwrap_argv(
            bwrap=bwrap, command=command, allow_write=allow_w, deny_read=default_deny_read(), deny_write=deny_w,
            cwd=ws, unshare_pid=True, fresh_proc=fresh_proc_mountable(bwrap), package_dir=pkg_dir,
            empty_dir=empty_dir, tmp_dir=tmp_dir, thread_workspace_root=thread_workspace_root(),
            allow_network=network_allowed() and not bash_rules.has_offline_package_operation(command),
            **({"bind_fds": mp.fds} if demo_plan else {}),
        )
        if demo_plan:
            validate_demo_mount_plan(demo_plan, ws, package_dir(), session_package_dir, thread_id=tid)
        lease_tmp_mount_points(mp, argv, tmp_dir=tmp_dir, allow_write=allow_w, package_dir=pkg_dir)
    except BaseException:
        release_mount_points(mp)
        raise
    return argv, mp


async def _build_exec_attempt(command: str, env: dict[str, object]) -> tuple[list[str], Any, dict] | str:
    """Build (argv, mount_points, outcome) for a single execution attempt."""
    outcome: dict = {"started": True, "command": command, "thread_id": env["thread_id"]}
    if platform_layer.IS_WINDOWS:
        return [], [], outcome      # winlaunch builds the command line itself (`_winshell.spawn`)
    if env["desktop"]:
        return build_direct_argv(command=command, cwd=str(env["workspace"])), [], outcome
    try:
        argv, mp = await plan_with_mount_cleanup(lambda: _build_bwrap_plan(command, env), inventory=True)
    except (SandboxConfigError, OSError) as exc:
        return tool_error("SANDBOX_UNAVAILABLE", own_message(exc), _NEXT_SANDBOX)
    try:
        if _is_bwrap(argv):
            r_fd, w_fd = _status_pipe()
            outcome.update(status_r=r_fd, status_w=w_fd)
            argv = _with_status_fd(argv, w_fd)
    except BaseException as exc:
        _close_status(outcome)
        await asyncio.to_thread(release_mount_points, mp)
        if isinstance(exc, OSError):
            return tool_error("SANDBOX_UNAVAILABLE", _SANDBOX_FAILED.format(exc.strerror or exc), _NEXT_SANDBOX)
        raise
    return argv, mp, outcome


async def _run_sandboxed_exec(
    command: str, *, workspace: str, timeout_s: int = DEFAULT_TIMEOUT_S, thread_id: str | None = None
) -> str:
    """The execution behind :func:`run_sandboxed`, without the post-run notes."""
    env = await _prepare_exec_env(command, workspace, thread_id)
    if isinstance(env, str):
        return env
    ws_eff = str(env["workspace"])
    if platform_layer.IS_WINDOWS:
        return await _run_windows(command, workspace=ws_eff, timeout_s=timeout_s, thread_id=thread_id)
    for delay_s in (0.005, 0.015, 0.030, None):
        built = await _build_exec_attempt(command, env)
        if isinstance(built, str):
            return built
        argv, mount_points, outcome = built
        try:
            out = await _execute(argv, mount_points, workspace=ws_eff, timeout_s=timeout_s, outcome=outcome)
        except OSError as exc:
            return tool_error("SANDBOX_UNAVAILABLE", _SANDBOX_FAILED.format(exc.strerror or exc), _NEXT_SANDBOX)
        finally:
            _close_status(outcome)
            if mount_points or getattr(mount_points, "fds", None) or getattr(mount_points, "parents", None):
                await asyncio.to_thread(release_mount_points, mount_points)
        head = out.lstrip()[:300]
        if env["desktop"] or delay_s is None or not (
            not outcome["started"] and head.startswith(_MOUNT_POINT_RACE) and "Read-only file system" in head
        ):
            return out
        await asyncio.sleep(delay_s)
    return ""


def _status_pipe() -> tuple[int, int]:
    """The pipe bwrap reports on. Its write end must stay clear of the descriptor the
    seccomp wrapper pins (`9<filter` replaces whatever is there, and the report never
    comes), so it is moved above it."""
    from topdown_agent.platform_layer import fd as fd_helpers
    from topdown_agent.service import seccomp

    read_end, write_end = os.pipe()
    try:
        if write_end <= seccomp.SECCOMP_FD:
            moved = fd_helpers.dup_fd_above(write_end, seccomp.SECCOMP_FD + 1, cloexec=True)
            os.close(write_end)
            write_end = moved
    except BaseException:
        os.close(read_end)
        os.close(write_end)
        raise
    return read_end, write_end


def _is_bwrap(argv: list[str]) -> bool:
    from topdown_agent.service import seccomp
    inner = seccomp.detach(argv)
    return bool(inner) and os.path.basename(inner[0]).startswith("bwrap")


def _with_status_fd(argv: list[str], fd: int) -> list[str]:
    """``--json-status-fd`` placed right after the bwrap binary (inside the shell wrapper
    seccomp may have put around it)."""
    from topdown_agent.service import seccomp
    at = len(argv) - len(seccomp.detach(argv)) + 1
    return [*argv[:at], "--json-status-fd", str(fd), *argv[at:]]


#: What bwrap says when a mount point it was told to cover disappeared before it got there.
_MOUNT_POINT_RACE = "bwrap: Can't create file"


async def _render_exec_output(
    raw: bytes, reason: _Reason, rc: int | None, *, workspace: str, timeout_s: int, meta: dict[str, Any],
) -> str:
    """Format process output with failure notes, resource notes, and timeout receipt."""
    outcome, cpu_limit_s, fsize_bytes, started = (
        meta.get("outcome"), meta.get("cpu_limit_s"), meta.get("fsize_bytes"), float(meta.get("started") or 0.0),
    )
    rendered = await _render(raw, reason, rc, workspace=workspace, timeout_s=timeout_s,
                             thread_id=(outcome or {}).get("thread_id"))
    if rc:
        from topdown_agent.service.local_packages import failure_note
        rendered += failure_note((outcome or {}).get("command", ""), raw.decode("utf-8", errors="replace"))
    if cpu_limit_s is not None and reason is not _Reason.TIMEOUT and rc in _CPU_LIMIT_EXIT_CODES:
        rendered += "\n" + _cpu_limit_note(cpu_limit_s)
    from topdown_agent.service.limits import inventory_note
    if fsize_bytes is not None:
        cut = await bounded_walk.to_thread(files_cut_at_size_limit, workspace, fsize_bytes, started)
        rendered += "\n" + inventory_note(cut) if inventory_note(cut) else ""
        rendered += ("\n" + size_limit_note(cut, fsize_bytes, workspace)) if cut else ""
    if reason is _Reason.TIMEOUT:
        written = await bounded_walk.to_thread(files_written_since, workspace, started)
        rendered += "\n" + inventory_note(written) if inventory_note(written) else ""
        rendered += ("\n" + stopped_writing_note(written, workspace)) if written else ""
        return tool_error("TIMEOUT", _TIMEOUT.format(timeout_s), _NEXT_TIMEOUT, retryable=True,
                          data={"notes": rendered.strip()} if rendered.strip() else None)
    return rendered


async def _execute(
    argv: list[str], mount_points: list[str], *, workspace: str, timeout_s: int,
    outcome: dict | None = None,
) -> str:
    """Run a prepared argv under the resource quotas; capture and render it."""
    started = time.time()
    fsize_bytes: int | None = None
    cpu_limit_s: int | None = None
    try:
        if await asyncio.to_thread(prlimit_available):
            limits = resolve_limits("bash", _BASH_LIMITS_DEFAULT, None)
            argv = build_prlimit_prefix(limits) + argv
            fsize_bytes = limits.fsize_bytes
            cpu_limit_s = limits.cpu_seconds

        try:
            spawn_argv, spawn_env = spawn_args(argv)
            proc = await asyncio.create_subprocess_exec(
                *spawn_argv, env=spawn_env,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
                pass_fds=((*((outcome["status_w"],) if outcome and "status_w" in outcome else ()),
                           *getattr(mount_points, "fds", {}).values())),
                **process_ops.new_session_kwargs(),
            )
        except OSError as exc:  # EMFILE, ENOMEM, a binary that just vanished
            _close_status(outcome)
            return tool_error("SANDBOX_UNAVAILABLE", _SANDBOX_FAILED.format(exc.strerror or exc), _NEXT_SANDBOX)
        if outcome and "status_w" in outcome:
            os.close(outcome.pop("status_w"))
        try:
            raw, reason = await _capture(proc, timeout_s)
            if reason is _Reason.EOF:
                await _reap(proc)
            else:
                await _terminate(proc)
        finally:
            if proc.returncode is None:  # nothing below may leave it running
                await _terminate(proc)
            if outcome and "status_r" in outcome:
                outcome["started"] = _read_started(outcome.pop("status_r"))
    finally:
        _close_status(outcome)
        await asyncio.to_thread(release_mount_points, mount_points)

    return await _render_exec_output(
        raw, reason, proc.returncode, workspace=workspace, timeout_s=timeout_s,
        meta={"outcome": outcome, "cpu_limit_s": cpu_limit_s, "fsize_bytes": fsize_bytes, "started": started},
    )


#: SIGXCPU (24) is the soft CPU limit: -24 as Python reports a signal death, 152 (128 + 24)
#: as a shell or bwrap hands it on.
_CPU_LIMIT_EXIT_CODES = (152, -24)


def _cpu_limit_note(limit_s: int) -> str:
    """Why a command died with a bare 152 / -24 (CPU time limit is separate from max_runtime_s)."""
    return (f"[Terminated for exceeding the CPU time limit of {limit_s} s for one process (exit code 152 / -24 is "
            "that signal). The limit cannot be raised from this tool and a longer max_runtime_s does not change it: "
            "split the work into smaller batches, one command per batch, or run the parts as separate parallel "
            "processes in the same foreground command with `&` and `wait`, each with its own limit. A platform "
            "analysis tool (deconvolution, a search engine, conversion) does not belong here at all: run it as a "
            "workflow step with run_workflow, which gives it its own resources.]")


def _close_status(outcome: dict | None) -> None:
    for key in ("status_r", "status_w"):
        if outcome and key in outcome:
            with suppress(OSError):
                os.close(outcome.pop(key))


def _read_started(fd: int) -> bool:
    """Whether bwrap reported that it started the command (its status document has a child-pid)."""
    data = b""
    try:
        os.set_blocking(fd, False)
        while chunk := os.read(fd, 4096):
            data += chunk
    except (BlockingIOError, OSError):
        pass
    finally:
        with suppress(OSError):
            os.close(fd)
    return b"child-pid" in data


async def _render(raw: bytes, reason: _Reason, code: int | None, *, workspace: str,
                  timeout_s: int, thread_id: str | None = None) -> str:
    """What the agent reads back: the output (spilled when large) and a footer."""
    if reason is _Reason.TIMEOUT:
        return ""  # the caller reports the timeout, with what the command left behind

    text = raw.decode("utf-8", errors="replace")
    if len(raw) > MAX_OUTPUT_BYTES:
        # to_thread for the same reason as everything else here: _spill calls
        # os.mkdir and writes a file, both blocking.
        text = await asyncio.to_thread(_spill, text, workspace, thread_id)
    if reason is _Reason.OVERFLOW:
        return (
            f"{text}\n[Command terminated after exceeding the "
            f"{MAX_CAPTURE_BYTES}-byte output limit — redirect it to a file and "
            "read that instead]"
        )
    footer = (
        "[Command succeeded with exit code 0]"
        if code == 0
        else f"[Command failed with exit code {code}]"
    )
    return f"{text}\n{footer}" if text else footer


async def _run_windows(command: str, *, workspace: str, timeout_s: int, thread_id: str | None = None) -> str:
    """One command on native Windows, output budget, spill and footer as on POSIX."""
    started = time.time()
    try:
        proc = await _winshell.spawn(command, workspace, _BASH_LIMITS_DEFAULT.get("rss_percent"))
    except (OSError, RuntimeError) as exc:
        return _winshell.spawn_error(exc)
    try:
        raw, reason = await _capture(proc, timeout_s)
        await (_reap(proc) if reason is _Reason.EOF else _terminate(proc))
    finally:
        if proc.returncode is None:
            await _terminate(proc)
    return await _render_exec_output(
        raw, reason, proc.returncode, workspace=workspace, timeout_s=timeout_s,
        meta={"outcome": {"command": command, "thread_id": thread_id}, "started": started})


def _egress_note(output: str) -> str:
    """出网代理不可用时给模型补一句——只在识别到桥的那个回答时。

    桥把原因同时写进响应头和 body，但命令通常只拿到其中一半：`curl -sI` 只有头，
    `curl -s` 只有 body。B35 里 agent 拿到的是一个光秃秃的 502，读成了「外网不可
    达」，转头在本机满机器找程序，最后以「先决条件缺失」收工——它被派去测的下载
    能力一次都没测到，而结论看上去却像是「网络不通」。
    """
    from topdown_agent.service import netproxy

    note = netproxy.egress_failure_note(output)
    return f"\n[Network: {note}]" if note else ""


def _missing_program_note(commands: str, output: str) -> str:
    """jq 不在本环境里：命令失败时补一句能用的读法。只在输出里真有 jq 的缺失回答时才加。

    `|| echo …` 一类回退写法常把这条报错吞掉（trace 里一次读不到 facts 被当成"没有 facts"），
    所以同时看命令里是否调用了 jq，而不只看输出。
    """
    if re.search(r"jq: (command )?not found", output) or (
            re.search(r"(^|[\s|;&(])jq\s", commands) and "command not found" in output):
        return ("\n[jq is not installed here. Read JSON with python3: "
                "python3 -c \"import json,sys; d=json.load(open(sys.argv[1])); print(d['key'])\" <file>. "
                "An empty result from a command that used jq may be this failure, not an empty file.]")
    return ""


def _tar_owner_note(commands: str, output: str) -> str:
    """tar 解包时对所有者报错（沙箱内以 root 身份运行，改属主不被允许）：提示一个可用的选项。

    只在命令里真有 tar、输出里真有这条报错、且命令还没带该选项时才出现；命令本身不改。
    """
    if ("Cannot change ownership" in output
            and re.search(r"(^|[\s|;&(])tar\s", commands)
            and "--no-same-owner" not in commands):
        return ("\n[tar could not set the archive's file owners here. The files are "
                "usually extracted anyway; add --no-same-owner to the tar command to "
                "silence it.]")
    return ""


def _rule_note(commands: str, workspace: str, *, human_approved: bool = True) -> str:
    """把前缀引擎的拆分结果附在返回值末尾——仅在人工批准放行且判过 allow 以外的时候。

    这条命令是被逐条判过才由用户批准执行的（gate 已经问过用户）。模型看得见「哪一条命中了
    哪条规则」，下一次才可能自己挑一个不需要打断用户的写法；而对未中断用户的自动放行
    （allow 或 demo/目标模式自动批准）一个字都不加，避免把自动放行误读为仍需人工审批。
    """
    if not human_approved:
        return ""
    from topdown_agent.agent import bash_rules

    verdict = bash_rules.evaluate(commands, workspace_root=workspace)
    if verdict.decision == "allow":
        return ""
    parts = [f"{c.text} → {c.rule_id}({c.decision})" for c in verdict.commands
             if c.decision != "allow"]
    if not parts:
        return f"\n[Permission rules: {verdict.reason}]"
    return "\n[Permission rules: " + "; ".join(parts) + "]"


# ── background launches that die at once ───────────────────────────────────
#: How long a background launch is watched before the receipt is written.
BACKGROUND_PROBE_S = 3
_BG_QUOTED = re.compile(r"\"(?:[^\"\\]|\\.)*\"|'[^']*'")
_BG_NOT_AMP = re.compile(r"&&|&>>?|>&\d*|<&\d*|\|&")
_BG_PROBE_MARK = "@@bgprobe"
_BG_PROBE_LINE = re.compile(rf"^{_BG_PROBE_MARK} pid=(\d+) (running|exited) code=(\d*)$", re.M)
_BG_LOG = re.compile(r"(?:&>>?|(?<![0-9&])>>?|2>>?)\s*([^\s&|;<>()]+)")
_BG_PIDFILE = re.compile(r"\$!\s*>>?\s*([^\s&|;<>()]+)")


def is_background_launch(commands: str) -> bool:
    """Whether the command starts a job with an ``&`` (quotes and redirects like
    ``&&``, ``2>&1``, ``&>`` do not count)."""
    return "&" in _BG_NOT_AMP.sub(" ", _BG_QUOTED.sub("''", commands))


#: What may follow the last ``&`` of a launch whose job is still the one to look at: reading its pid.
_BG_TAIL_OK = re.compile(r"^\s*(?:echo\s+\$!.*|printf\s.*\$!.*|cat\s+\S+|disown.*)$")


def launches_job_last(commands: str) -> bool:
    """The command ends with the launch of a background job: the last ``&`` is the end of the last
    statement, or only statements that report its pid follow it. ``x & y``, ``a & b & wait`` and
    ``(...) & echo`` are not."""
    plain = _BG_NOT_AMP.sub(" ", _BG_QUOTED.sub("''", commands))
    plain = re.sub(r"(?m)^\s*#.*$", "", plain)
    if "&" not in plain:
        return False
    tail = plain[plain.rindex("&") + 1:]
    stmts = [t for t in re.split(r"[;\n]+|\s&&\s", tail) if t.strip()]
    return all(_BG_TAIL_OK.match(t) for t in stmts)


def with_background_probe(commands: str) -> str:
    """The command followed by a short look at the job its last ``&`` started, with the
    command's own exit status kept. Only for a command that ends with that launch."""
    if not launches_job_last(commands):
        return commands
    n = BACKGROUND_PROBE_S
    return (f"{commands}\n__ta_rc=$?; __ta_pid=$!; if [ -n \"$__ta_pid\" ]; then sleep {n}; "
            f"if kill -0 \"$__ta_pid\" 2>/dev/null; then echo \"{_BG_PROBE_MARK} pid=$__ta_pid running code=\"; "
            f"else wait \"$__ta_pid\" 2>/dev/null; __ta_c=$?; echo \"{_BG_PROBE_MARK} pid=$__ta_pid exited code=$__ta_c\"; fi; fi; "
            "exit $__ta_rc")


def launch_files(commands: str) -> tuple[str, str]:
    """(output file, pid file) a background launch writes to, as written in the command; "" if none."""
    plain = _BG_QUOTED.sub("''", commands)
    pidfile = (_BG_PIDFILE.findall(plain) or [""])[-1]
    logs = [p for p in _BG_LOG.findall(plain) if p != pidfile and not p.startswith(("/dev/", "&"))]
    return (logs[0] if logs else ""), pidfile


def _log_tail(log: str, workspace: str, sandboxed: bool, thread_id: str | None = None) -> str:
    """The last lines of the output file, when it is inside the workspace."""
    if not log:
        return ""
    root = Path(workspace).resolve()
    candidates = [root / log]
    if sandboxed and (cand := scratch_tmp_path(root, thread_id, log)):
        candidates.insert(0, cand)
    for cand in candidates:
        try:
            cand = cand.resolve()
            cand.relative_to(root)
            if cand.is_file():
                with open(cand, "rb") as fh:
                    fh.seek(max(0, cand.stat().st_size - 4096))
                    lines = fh.read().decode("utf-8", errors="replace").splitlines()
                return "\n".join(line[:200] for line in lines[-5:])
        except (OSError, ValueError):
            continue
    return ""


#: Said in the sandbox, where a background job ends with the command that started it.
_SANDBOX_JOBS = ("Set run_in_background=true on this tool for long jobs, or split them over several calls; "
                 "a registered tool can run through run_workflow.")
_SUBAGENT_JOBS = (
    "Run only minimal example/ subsets in foreground bash, or stop via submit_result if blocked."
)


def _sandbox_job_hint(sandboxed: bool, in_subagent: bool | None = None) -> str:
    """Return sandbox background-job guidance, omitting run_in_background hints in subagents."""
    if not sandboxed:
        return ""
    from topdown_agent.service import sandbox_subagent

    is_sub = sandbox_subagent.current_scope() is not None if in_subagent is None else in_subagent
    return _SUBAGENT_JOBS if is_sub else _SANDBOX_JOBS


def background_report(commands: str, out: str, *, workspace: str, sandboxed: bool,
                      thread_id: str | None = None, in_subagent: bool | None = None) -> str:
    """Replace the probe line in the output with what it found: still running; finished normally
    (exit code 0); or exited with another code, with the end of its log."""
    found = _BG_PROBE_LINE.search(out)
    if not found:
        return out
    pid, state, code = found.groups()
    hint_text = _sandbox_job_hint(sandboxed, in_subagent)
    tail_hint = (" " + hint_text) if hint_text else ""
    if state == "running":
        text = f"[Background process {pid} was still running {BACKGROUND_PROBE_S}s after launch."
        text += (" In this sandbox it ends when this command returns. " + hint_text) if hint_text else ""
        text += "]"
    elif code == "0":
        text = f"[Background process {pid} finished normally within {BACKGROUND_PROBE_S}s of launch (exit code 0); it is not running.{tail_hint}]"
    else:
        log = launch_files(commands)[0]
        tail = _log_tail(log, workspace, sandboxed, thread_id=thread_id)
        text = (f"[Background process {pid} exited within {BACKGROUND_PROBE_S}s of launch (exit code {code or 'unknown'}); "
                "it is not running and will produce no more output."
                + (f" Log: {log}" + (f", last lines:\n{tail}\n" if tail else ".") if log else "")
                + " Fix the cause shown there, then start it again or use another approach." + tail_hint + "]")
    return out.replace(found.group(0), text)


# ── LLM-visible tool ────────────────────────────────────────────────────────

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool

from topdown_agent.agent.tools._shared import (
    Field,
    StableStructuredTool,
    ToolArgsSchema,
    ToolOptionalInt,
    own_message,
    tool_error,
)
from topdown_agent.agent.tools.file_ops import _resolve_workspace


class BashSchema(ToolArgsSchema):
    commands: str = Field(description="要执行的 shell 命令。工作目录锁定在当前 workspace。")
    max_runtime_s: ToolOptionalInt = Field(
        default=None, ge=1, description="可选最大运行秒数；不传则不限，超时终止进程组。")
    run_in_background: bool = Field(
        default=False, description="设为 true 时立即转入后台并返回收据，不等待前台阈值。")


_ORIG_EXECUTE = _execute
_ORIG_RUN_SANDBOXED = run_sandboxed


async def _make_bash_attempt(command: str, env: dict[str, object], timeout_s: int):
    from topdown_agent.runtime.background import BashAttempt
    built = await _build_exec_attempt(command, env)
    if isinstance(built, str):
        raise RuntimeError(built)
    argv, mp, outcome = built
    fsize, cpu_s = None, None
    if not platform_layer.IS_WINDOWS and await asyncio.to_thread(prlimit_available):
        cfg = (dict(_BASH_LIMITS_DEFAULT) if dict(_BASH_LIMITS_DEFAULT) != _ORIG_BASH_LIMITS_DEFAULT
               else {k: v for k, v in _BASH_LIMITS_DEFAULT.items() if k != "cpu_seconds"})
        lim = resolve_limits("bash", cfg, None)
        argv, fsize, cpu_s = build_prlimit_prefix(lim) + argv, lim.fsize_bytes, lim.cpu_seconds
    s_argv, s_env = spawn_args(argv)
    pass_fds = (*((outcome["status_w"],) if "status_w" in outcome else ()), *getattr(mp, "fds", {}).values())
    return BashAttempt(
        argv=argv, mount_points=mp, outcome=outcome, spawn_argv=s_argv, spawn_env=s_env, pass_fds=pass_fds,
        fsize_bytes=fsize, cpu_limit_s=cpu_s, max_capture_bytes=MAX_CAPTURE_BYTES, mount_race_prefix=_MOUNT_POINT_RACE,
        on_release_mounts=release_mount_points, on_close_status=_close_status, on_close_demo_fds=close_demo_mount_fds,
        on_read_started=lambda o: _read_started(o.pop("status_r")),
        on_render=lambda raw, r, rc, cl, to_s, st: _render_exec_output(
            raw, _Reason.TIMEOUT if r == "timeout" else (_Reason.OVERFLOW if r == "overflow" else _Reason.EOF), rc,
            workspace=str(env["workspace"]), timeout_s=(int(to_s) or timeout_s) if r == "timeout" else timeout_s,
            meta={"outcome": outcome, "cpu_limit_s": cl, "fsize_bytes": fsize, "started": st},
        ),
    )


async def start_bash_job(
    command: str, *, workspace: str, thread_id: str | None = None,
    timeout_s: int = DEFAULT_TIMEOUT_S, store: Any = None,
):
    """Start a takeover-capable bash job on the running event loop thread."""
    from topdown_agent.runtime import background as bg
    from topdown_agent.runtime.store import JobStore
    resolved = bg._resolve_store(store if isinstance(store, JobStore) else None)
    env = await _prepare_exec_env(command, workspace, thread_id)
    if isinstance(env, str):
        return bg.StaticResultJob(lambda: asyncio.sleep(0, result=env))
    ws_eff = str(env["workspace"])
    rss = _BASH_LIMITS_DEFAULT.get("rss_percent")

    async def spawn_exec(*args, **kw):
        if platform_layer.IS_WINDOWS:
            return await _winshell.spawn(command, ws_eff, rss)
        return await asyncio.create_subprocess_exec(*args, **kw)

    try:
        return await bg.BashTakeoverJob.spawn(
            lambda: _make_bash_attempt(command, env, timeout_s), workspace=ws_eff,
            run_id=f"bash-{uuid.uuid4().hex[:16]}", store=resolved, spawn_exec=spawn_exec,
        )
    except (OSError, RuntimeError) as exc:
        if platform_layer.IS_WINDOWS:
            err = _winshell.spawn_error(exc)
        else:
            err = (tool_error("SANDBOX_UNAVAILABLE", _SANDBOX_FAILED.format(exc.strerror or exc), _NEXT_SANDBOX)
                   if isinstance(exc, OSError) else str(exc))
        return bg.StaticResultJob(lambda: asyncio.sleep(0, result=err))


async def _check_demo_gate(thread_id: Any, human_approved: bool) -> str | None:
    if not thread_id:
        return None
    from topdown_agent.agent import goal
    from topdown_agent.service.sandbox import DEMO_CONFINED_EXECUTION
    demo = await asyncio.to_thread(goal.is_demo, str(thread_id))
    if demo is None and not human_approved:
        return tool_error("SESSION_IDENTITY_UNAVAILABLE", "Session identity is unavailable.", _NEXT_DEMO_PLAN)
    if demo and not human_approved and not isinstance(DEMO_CONFINED_EXECUTION.get(), dict):
        return tool_error("DEMO_PLAN_REQUIRED", "A demo session needs an approved mount plan.", _NEXT_DEMO_PLAN)
    return None


async def _run_with_customer_guard(
    runner: Any, commands: str, ws_root: str | Path, thread_id: str | None, timeout_s: int,
) -> tuple[str, inplace_guard.CustomerChangeReport | None]:
    cust_snap = (
        await asyncio.to_thread(inplace_guard.snapshot_customer_files, ws_root, thread_id)
        if inplace_guard.uses_script_interpreter(commands) else None
    )
    out = await bash_targets.run_with_ledger(
        runner, with_background_probe, commands, ws_root, thread_id, timeout_s)
    if cust_snap is None:
        return out, None
    report = await asyncio.to_thread(inplace_guard.detect_customer_changes, cust_snap, thread_id)
    return out, report


def _bash_wait_policy(
    max_runtime_s: int | None, run_in_background: bool, in_subagent: bool, bg_mod: Any, threshold_s: float,
) -> tuple[int, Any]:
    """Force foreground waits inside subagent scope while preserving parent WaitPolicy outside."""
    runner_timeout_s = max_runtime_s if max_runtime_s is not None else DEFAULT_TIMEOUT_S
    if in_subagent:
        limit = float(runner_timeout_s)
        return runner_timeout_s, bg_mod.WaitPolicy(mode="auto", threshold_s=limit + 1.0, exec_timeout_s=limit)
    exec_timeout = float(max_runtime_s) if max_runtime_s is not None else None
    mode = "background_now" if run_in_background else "auto"
    return runner_timeout_s, bg_mod.WaitPolicy(mode=mode, threshold_s=threshold_s, exec_timeout_s=exec_timeout)


async def _invoke_bash(
    adapter: Any, commands: str, max_runtime_s: int | None, run_in_background: bool, config: RunnableConfig | None,
) -> str:
    """Execute the `bash` tool through ``run_or_background``."""
    from topdown_agent.agent import goal_ledger, run_wake
    from topdown_agent.agent.tools._shared import _emit, _json
    from topdown_agent.config import settings
    from topdown_agent.runtime import background as bg
    from topdown_agent.runtime.store import JobStore
    from topdown_agent.service import sandbox_subagent
    from topdown_agent.service.sandbox import HUMAN_APPROVED_EXECUTION
    ws = await _resolve_workspace(adapter, config)
    human_approved, cfg = HUMAN_APPROVED_EXECUTION.get(), (config or {}).get("configurable", {})
    thread_id, in_subagent = cfg.get("thread_id"), sandbox_subagent.current_scope() is not None
    if (gate_err := await _check_demo_gate(thread_id, human_approved)) is not None:
        return gate_err
    if in_subagent and run_in_background:
        return tool_error(
            "SUBAGENT_BASH_BACKGROUND_FORBIDDEN", "Background bash is disabled inside the integrate_tool sub-agent.",
            "Re-run bash in the foreground with a minimal example/ subset.", field="run_in_background",
        )
    if run_in_background and (refusal := await goal_ledger.compute_launch_refusal(config, "bash")) is not None:
        return _json(refusal)
    runner_timeout_s, policy = _bash_wait_policy(
        max_runtime_s, run_in_background, in_subagent, bg, settings.background_threshold_s(),
    )
    ctx = bg.ToolCtx(thread_id=str(thread_id or ""), request_id=str(cfg.get("request_id") or ""),
                     segment_id=str(cfg.get("segment_id") or ""), tool_call_id=str(cfg.get("tool_call_id") or ""))
    store = c if isinstance(c := getattr(getattr(adapter, "_jm", None), "_store", None), JobStore) else None
    async def _run_takeover(cmd: str, *, workspace: str, timeout_s: int, thread_id: str | None = None) -> str:
        rew_snap, tbl_snap = await asyncio.to_thread(_snapshot_pre_exec, cmd, workspace)
        res = await bg.run_or_background(
            lambda: start_bash_job(cmd, workspace=workspace, thread_id=thread_id, timeout_s=timeout_s, store=store),
            policy, ctx=ctx, store=store, emit=_emit, wake_available=run_wake.available)
        if isinstance(res, bg.BackgroundReceipt):
            return res.to_json()
        out_val = str(res.value)
        if (rew_snap or tbl_snap) and out_val.rstrip().endswith(_FOOTER_OK):
            return await asyncio.to_thread(_attach_post_exec_notes, out_val, rew_snap, tbl_snap, workspace)
        return out_val

    patched = run_sandboxed is not _ORIG_RUN_SANDBOXED or _execute is not _ORIG_EXECUTE
    out, report = await _run_with_customer_guard(
        run_sandboxed if patched else _run_takeover, commands, ws.root, thread_id, runner_timeout_s)
    if out.startswith('{"') and out.endswith("}"):
        return inplace_guard.attach_bash_receipt_note(out, report)
    out = background_report(commands, out, workspace=str(ws.root), thread_id=thread_id,
                            sandboxed=not (is_desktop() or platform_layer.IS_WINDOWS), in_subagent=in_subagent)
    out = inplace_guard.attach_bash_receipt_note(out, report)
    text = (out + _egress_note(out) + _missing_program_note(commands, out) + _tar_owner_note(commands, out)
            + _rule_note(commands, str(ws.root), human_approved=human_approved))
    if (bash_rules.has_offline_package_operation(commands)
            and out.rstrip().rsplit("\n", 1)[-1] != "[Command succeeded with exit code 0]"):
        return tool_error("LOCAL_PACKAGE_FAILED", "The offline local package operation did not succeed.",
                          _NEXT_LOCAL_PACKAGE, data=inplace_guard.local_package_error_data(text, report))
    return text

def build_bash_tools(adapter) -> list[BaseTool]:
    """Build the sandboxed `bash` tool."""
    async def bash(commands: str, max_runtime_s: int | None = None,
                   run_in_background: bool = False, config: RunnableConfig = None) -> str:
        return await _invoke_bash(adapter, commands, max_runtime_s, run_in_background, config)

    # Read once, when the tool is built: the deployment's switch, not a guess.
    # The system prompt already tells the agent it may pip-install a missing
    # package; this sentence must not contradict what the sandbox will do.
    # Windows has no sandbox profile at all: it is the desktop case (bash_rules.unsandboxed).
    on_machine = is_desktop() or platform_layer.IS_WINDOWS
    network_note = (
        "Commands use this machine's own network connection."
        if on_machine
        else "Network access is enabled in this deployment."
        if network_allowed()
        else "The command has no network access."
    )
    # Same rule for where the command runs. On a desktop deployment there is no
    # filesystem sandbox, and a description that claims one is a description the
    # model reasons from — it would read a permission refusal as a sandbox
    # boundary and stop looking for the real cause.
    where = (
        "on this machine, with the current workspace as the working directory"
        if on_machine
        else "inside the current workspace, in a filesystem sandbox"
    )

    return [
        StableStructuredTool.from_function(
            coroutine=bash,
            name="bash",
            description=(
                f"Run a shell command {where}. "
                "Use for analysis scripts you have written with write_file, inspecting data files "
                "(head/wc/cut), or bundled skill scripts; search the tool catalogue first so "
                "registered tools run sandboxed and keep a run record. Read JSON files pointed to by "
                "tool `next` fields with python3 json or cat (jq is not available on every image). "
                "Overwriting an existing customer file asks for approval. Returns stdout/stderr plus "
                "exit code; large output goes to a file for read_file. "
                + network_note
            ),
            args_schema=BashSchema,
        )
    ]
