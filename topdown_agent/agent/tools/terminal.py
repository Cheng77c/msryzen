"""`terminal` — a shell session with an ID that stays open across tool calls.

`bash` runs one command and is gone, which makes every program that expects to
be *talked to* unusable: a database shell, a REPL, an installer that asks a
question, anything whose next input depends on what it just printed. This tool
keeps such a program running behind a PTY and lets the agent write to its stdin
and read what came back, one tool call at a time.

Three details decide the shape of everything below.

**A PTY, not pipes.** Interactive programs check `isatty` and turn line editing,
prompts and echo off when they see a pipe. The session therefore runs against a
pseudo-terminal; the sandbox's `--new-session` means it is not a *controlling*
terminal, so job control is unavailable (bash says so on startup) and there is
no Ctrl-C — ending a session is `close`, which kills the tree.

**The parent holds the slave end open for the session's whole life.** Otherwise
the master returns EIO the moment the command exits, and on Linux that arrives
*instead of* the output still sitting in the buffer — measured: the last two
lines of a `bash -c 'echo …; exit'` session were lost. Holding the slave means
the master never errors, and the command's exit is observed through the process
rather than through the terminal.

**Output is drained continuously and kept head-and-tail.** A PTY buffer is a
few dozen KB; a session nobody drains blocks its own command as soon as it
prints too much. A background task reads it as it arrives into a bounded buffer,
so a runaway loop costs a fixed amount of memory and the command keeps running.

**Per-line gating boundary on ``write``.** In non-demo sandboxed mode, each
``action=write`` payload is screened line by line by the bash rule table before
reaching the PTY. Because an interactive shell keeps prior session state, line-by-line
screening cannot prevent multiline/heredoc continuation across calls, shell
aliases, or relative-path drift after a prior ``cd``.
"""
from __future__ import annotations

import asyncio
import contextlib
import os
import struct
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Literal

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool

from topdown_agent.agent import bash_rules, inplace_guard
from topdown_agent.agent.tools._schema_validation import PRESERVE_BLANK_STRING
from topdown_agent.agent.tools._shared import (
    Field,
    StableStructuredTool,
    ToolArgsSchema,
    ToolOptionalInt,
    ToolOptionalStr,
    exception_to_error,
    own_message,
    tool_error,
)
from topdown_agent.agent.tools.file_ops import _resolve_workspace
from topdown_agent.path_bounds import PathBoundsError, check_ident
from topdown_agent.service import kernel_host, sandbox
from topdown_agent.workspace import WorkspaceNotSelectedError

#: Sessions are processes. A thread that wants a fifth one has almost certainly
#: forgotten to close the first four.
MAX_SESSIONS_PER_THREAD = 4
#: An abandoned session is an idle process holding a PTY; half an hour is long
#: enough for "the agent is thinking" and short enough not to accumulate.
SESSION_IDLE_SECONDS = 1800
#: How long one read waits for anything at all …
DEFAULT_READ_TIMEOUT_S = 10
#: … and how long it then waits for the output to stop growing. Terminals do
#: not say "done", so quiet is the only end-of-answer signal there is.
QUIET_SECONDS = 0.4
#: Per read, as elsewhere: enough to see how something started and how it ended.
HEAD_CHARS = 4096
TAIL_CHARS = 4096
#: Wide and tall, because readline redraws its line to fit and an 80-column
#: default turns every long command into a mess of backspaces in the transcript.
WINSIZE_ROWS = 50
WINSIZE_COLS = 200
#: Same shape as the kernel's, and for the same reasons (see kernel_host).
TERMINAL_LIMITS_DEFAULT = {"cpu_seconds": 3600, "fsize_gb": 8, "rss_percent": 50}

_ACTIONS = ("open", "write", "read", "close")

#: D134. On the desktop profile there is no sandbox behind a session, and a
#: `write` cannot be judged line by line reliably: what a line does depends on
#: what earlier lines set up (cd, alias, functions, variables, an open
#: here-doc or quote), and most sessions are not bash at all (a REPL, a
#: database shell), so every line would be opaque anyway. The tool is
#: therefore not registered there (agent/tools/__init__.py), and refused here
#: in case it was built before the profile was switched.
DESKTOP_REFUSAL = tool_error(
    "TOOL_DISABLED", "The terminal tool is disabled on the desktop profile: there is no sandbox, and lines "
    "written into an interactive session cannot be checked one by one.",
    "Use bash for commands and python_kernel for Python.")
#: Texts of the tool-level failures; what a session prints is its result, not a failure.
_NEXT_DEMO_PLAN = "Nothing ran. Tell the user this session could not be cleared to use the terminal."
_NEXT_SANDBOX = "Nothing started. Fix what the message names if it is in the workspace, else tell the user."
_NEXT_OPEN = "Open a new session with action=open."
_NEXT_ACTION = f"Use one of: {', '.join(_ACTIONS)}."
_NEXT_COMMAND = "Name the program to run in command, for example bash or python3 -i."
_NEXT_TEXT = "Send the line to write in text."
_NEXT_DENIED = "Open the session with a command the bash rules allow."
_NEXT_LIMIT = "Close one with action=close, then open again."
_NO_PLAN = "A demo session needs an approved mount plan."
_SESSION_NO_PLAN = "The terminal session has no approved mount plan."
_NO_SESSION = ("No terminal session {!r}: it was closed, reclaimed after idling, or belongs to another "
               "conversation.")
_WRITE_FAILED = "Writing to session {} failed: {}"
_DENIED = "The bash rules refuse this command, and so does the terminal: {}"
_LIMIT = "This conversation already has {} terminal sessions, the limit is {}."
_SPAWN_FAILED = "Cannot start the terminal session: {}"
_STREAM_LIMIT = 4 * 1024 * 1024


class _HeadTail:
    """A bounded transcript: the first N chars, the last N, and how many fell
    out in between. Cheap to feed — no per-character work."""

    def __init__(self, head: int = HEAD_CHARS, tail: int = TAIL_CHARS):
        self._head_cap, self._tail_cap = head, tail
        self.head = ""
        self.tail = ""
        self.total = 0

    def feed(self, text: str) -> None:
        self.total += len(text)
        room = self._head_cap - len(self.head)
        if room > 0:
            self.head += text[:room]
            text = text[room:]
        if text:
            self.tail = (self.tail + text)[-self._tail_cap:]

    def take(self) -> str:
        dropped = self.total - len(self.head) - len(self.tail)
        text = self.head if dropped <= 0 else (
            f"{self.head}\n... [中间 {dropped} 字符已省略] ...\n")
        text += self.tail
        self.head = self.tail = ""
        self.total = 0
        return text


@dataclass
class _Session:
    session_id: str
    command: str
    workspace: str
    proc: asyncio.subprocess.Process
    master_fd: int
    slave_fd: int
    transport: asyncio.ReadTransport
    mount_points: list[str]
    buffer: _HeadTail = field(default_factory=_HeadTail)
    updated: asyncio.Event = field(default_factory=asyncio.Event)
    drain_task: asyncio.Task | None = None
    last_used: float = field(default_factory=time.monotonic)
    demo_plan: dict | None = None
    human_approved: bool = False

    @property
    def running(self) -> bool:
        return self.proc.returncode is None


# thread_id → {session_id → session}. Sessions are per thread because a
# workspace is: a session opened in one conversation must not be writable from
# another, and the ids are handed to the model, which will reuse a stale one.
_sessions: dict[str, dict[str, _Session]] = {}
_registry_lock = asyncio.Lock()


def _make_pty() -> tuple[int, int]:
    # POSIX only, imported here so the module imports on Windows — where the
    # tool is not registered at all (agent/tools/__init__.py).
    import fcntl
    import pty
    import termios

    master, slave = pty.openpty()
    try:
        fcntl.ioctl(slave, termios.TIOCSWINSZ,
                    struct.pack("HHHH", WINSIZE_ROWS, WINSIZE_COLS, 0, 0))
    except BaseException:
        os.close(master)
        os.close(slave)
        raise
    return master, slave


async def _create_with_cancel_cleanup(coroutine, cleanup):
    task = asyncio.create_task(coroutine)
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                continue
            except Exception:
                break
        if not task.cancelled():
            try:
                result = task.result()
            except BaseException:
                pass
            else:
                await cleanup(result)
        raise


async def _release_mounts(mount_points):
    task = asyncio.create_task(asyncio.to_thread(kernel_host.release_mount_points, mount_points))
    try:
        await asyncio.shield(task)
    except asyncio.CancelledError:
        while not task.done():
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.shield(task)
        task.result()
        raise


async def _spawn(command: str, workspace: str, thread_id: str | None = None) -> _Session:
    argv, mount_points = await kernel_host.build_sandbox_argv(
        f"exec {command}", workspace=workspace, limits_key="terminal",
        limits_default=TERMINAL_LIMITS_DEFAULT,
        **({"thread_id": thread_id} if thread_id else {}),
    )
    master = slave = None
    proc = transport = master_file = None

    async def close_pty(pair):
        for fd in pair:
            with contextlib.suppress(OSError):
                os.close(fd)

    try:
        master, slave = await _create_with_cancel_cleanup(asyncio.to_thread(_make_pty), close_pty)
        spawn_argv, spawn_env = sandbox.spawn_args(argv)
        proc = await _create_with_cancel_cleanup(
            asyncio.create_subprocess_exec(
                *spawn_argv, env=spawn_env, stdin=slave, stdout=slave, stderr=slave,
                start_new_session=True, pass_fds=tuple(getattr(mount_points, "fds", {}).values())),
            kernel_host.kill_process_tree,
        )
        sandbox.close_demo_mount_fds(mount_points)
        reader = asyncio.StreamReader(limit=_STREAM_LIMIT)
        master_file = os.fdopen(master, "rb", 0)
        transport, _ = await asyncio.get_running_loop().connect_read_pipe(
            lambda: asyncio.StreamReaderProtocol(reader), master_file)
        session = _Session(
            session_id=f"t-{uuid.uuid4().hex[:8]}", command=command, workspace=workspace,
            proc=proc, master_fd=master, slave_fd=slave, transport=transport,
            mount_points=mount_points, demo_plan=sandbox.DEMO_CONFINED_EXECUTION.get(),
            human_approved=sandbox.HUMAN_APPROVED_EXECUTION.get(),
        )
        session.drain_task = asyncio.create_task(_drain(session, reader))
        return session
    except BaseException:
        try:
            if proc is not None:
                with contextlib.suppress(Exception):
                    await kernel_host.kill_process_tree(proc)
        finally:
            with contextlib.suppress(OSError, RuntimeError):
                if transport is not None:
                    transport.close()
                elif master_file is not None:
                    master_file.close()
                elif master is not None:
                    os.close(master)
            if slave is not None:
                with contextlib.suppress(OSError):
                    os.close(slave)
            await _release_mounts(mount_points)
        raise


async def _drain(session: _Session, reader: asyncio.StreamReader) -> None:
    """Move the PTY's output into the session's bounded buffer as it arrives."""
    while True:
        try:
            chunk = await reader.read(65536)
        except (OSError, asyncio.CancelledError):
            return
        if not chunk:                      # only when the master itself closed
            session.updated.set()
            return
        session.buffer.feed(chunk.decode("utf-8", "replace"))
        session.updated.set()


async def _settle(session: _Session, *, timeout: float) -> None:
    """Wait for output, then for it to stop — bounded by *timeout* overall."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while True:
        remaining = deadline - loop.time()
        if remaining <= 0:
            return
        # A quiet period ends a turn; but an exited command will never produce
        # one more byte, so waiting out the whole budget for it is dead time.
        settled = session.buffer.total > 0 or not session.running
        wait = min(QUIET_SECONDS, remaining) if settled else remaining
        session.updated.clear()
        try:
            await asyncio.wait_for(session.updated.wait(), wait)
        except asyncio.TimeoutError:
            return


async def _close_session(session: _Session) -> None:
    try:
        if session.drain_task is not None:
            session.drain_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await session.drain_task
        await kernel_host.kill_process_tree(session.proc)
    finally:
        with contextlib.suppress(OSError, RuntimeError):
            session.transport.close()          # closes the master fd it owns
        with contextlib.suppress(OSError):
            os.close(session.slave_fd)
        if session.mount_points:
            await _release_mounts(session.mount_points)
            session.mount_points = []


async def _reclaim_idle() -> None:
    now = time.monotonic()
    for thread_id, sessions in list(_sessions.items()):
        for session_id, session in list(sessions.items()):
            if now - session.last_used >= SESSION_IDLE_SECONDS:
                sessions.pop(session_id, None)
                await _close_session(session)
        if not sessions:
            _sessions.pop(thread_id, None)


async def shutdown_all() -> None:
    """Close every session (test teardown, server shutdown)."""
    async with _registry_lock:
        sessions = [s for group in _sessions.values() for s in group.values()]
        _sessions.clear()
    for session in sessions:
        await _close_session(session)


def _exit_note(session: _Session) -> str:
    if session.running:
        return ""
    return f"[会话 {session.session_id} 中的命令已退出，退出码 {session.proc.returncode}]"


def _render(session: _Session, prefix: str) -> str:
    parts = [prefix, session.buffer.take().rstrip("\r\n"), _exit_note(session)]
    return "\n".join(p for p in parts if p)


# ── the tool ────────────────────────────────────────────────────────────────


class TerminalSchema(ToolArgsSchema):
    action: Literal["open", "write", "read", "close"] = Field(
        description="open = 起一个会话；write = 向它的 stdin 写一行；"
                    "read = 取新输出；close = 结束会话并回收进程。")
    command: ToolOptionalStr = Field(
        default=None,
        description="action=open 时要运行的命令，例如 bash、python3 -i、sqlite3 x.db。")
    session_id: ToolOptionalStr = Field(
        default=None, description="action 为 write / read / close 时的会话 ID。")
    text: Annotated[ToolOptionalStr, PRESERVE_BLANK_STRING] = Field(
        default=None,
        description="action=write 时写入 stdin 的内容；没有换行会自动补一个。"
                    "非 demo 下会按单行过规则与覆盖检查（跨调用续行、alias 或先 cd 后的相对路径无法拦全）。")
    timeout_s: ToolOptionalInt = Field(
        default=None,
        description=f"等待输出的秒数，默认 {DEFAULT_READ_TIMEOUT_S}；"
                    "输出停止 0.4 秒即视为本轮结束。")


def _require_thread_id(config: RunnableConfig | None) -> tuple[str | None, str | None]:
    """Validate the configured thread_id without falling back to a shared default."""
    thread_id = (config or {}).get("configurable", {}).get("thread_id")
    if not thread_id:
        return None, exception_to_error(WorkspaceNotSelectedError("Missing thread id"), "terminal")
    try:
        return check_ident(str(thread_id), "thread id"), None
    except PathBoundsError as exc:
        return None, tool_error("INVALID_ARGUMENT", str(exc), "Use a valid conversation ID.")


async def _validate_demo_plan(plan: dict, ws_root: str, thread_id: str) -> None:
    await asyncio.to_thread(
        sandbox.validate_demo_mount_plan, plan, ws_root, sandbox.package_dir(), thread_id=thread_id
    )


_TERMINAL_DESCRIPTION = (
    "An interactive shell session that stays open between calls, in "
    "the same filesystem sandbox as bash. Use it for programs that "
    "have to be talked to — a REPL, a database shell, an installer "
    "that asks questions — where the next input depends on what was "
    "just printed. One-off commands, file-scanning/parsing scripts, or "
    "batch heredocs belong in bash rather than a stateful TTY session; "
    "anything whose output feeds a later step belongs in run_workflow. open returns "
    "a session id; write sends a line and returns what came back; "
    "read waits for more; close ends the session and its processes. "
    "There is no job control and no Ctrl-C: close is how a session ends. "
    "Output is kept head and tail only. Note: write gates input line by line, "
    "so multiline continuation, shell aliases, or cd path drift cannot be caught."
)


def session_command(thread_id: str | None, session_id: str | None) -> str | None:
    """Return the command string of an open terminal session, if present."""
    if not thread_id or not session_id:
        return None
    session = (_sessions.get(thread_id) or {}).get(session_id)
    return getattr(session, "command", None) if session is not None else None


async def _do_write(
    session: _Session, ws_root: Path, thread_id: str, text: str | None, wait: float,
) -> str:
    if text is None:
        return tool_error("INVALID_ARGUMENT", "action=write needs the text argument.", _NEXT_TEXT, field="text")
    if not session.running:
        return _render(session, f"[terminal {session.session_id}]")
    track_cust = (
        inplace_guard.is_interactive_interpreter_command(getattr(session, "command", None))
        or inplace_guard.uses_script_interpreter(text)
    )
    snap = await asyncio.to_thread(inplace_guard.snapshot_customer_files, ws_root, thread_id) if track_cust else None
    payload = text if text.endswith("\n") else text + "\n"
    try:
        await asyncio.to_thread(os.write, session.master_fd, payload.encode("utf-8"))
    except OSError as exc:
        return tool_error(
            "SESSION_WRITE_FAILED",
            _WRITE_FAILED.format(session.session_id, exc.strerror or exc),
            "Read the session to see whether it ended, or open a new one.",
        )
    await _settle(session, timeout=wait)
    rendered = _render(session, f"[terminal {session.session_id}]")
    if snap is not None:
        report = await asyncio.to_thread(inplace_guard.detect_customer_changes, snap, thread_id)
        return inplace_guard.append_receipt_note(rendered, report)
    return rendered


def build_terminal_tools(adapter) -> list[BaseTool]:
    """Build the interactive terminal-session tool."""

    async def terminal(
        action: str,
        command: str | None = None,
        session_id: str | None = None,
        text: str | None = None,
        timeout_s: int | None = None,
        config: RunnableConfig = None,
    ) -> str:
        if bash_rules.unsandboxed():
            return DESKTOP_REFUSAL
        if action not in _ACTIONS:
            return tool_error("INVALID_ARGUMENT", f"Unknown action {action!r}.", _NEXT_ACTION, field="action")
        ws = await _resolve_workspace(adapter, config)
        thread_id, err = _require_thread_id(config)
        if err is not None:
            return err
        wait = float(timeout_s or DEFAULT_READ_TIMEOUT_S)
        from topdown_agent.agent import goal
        demo = await asyncio.to_thread(goal.is_demo, thread_id)
        human_approved = sandbox.HUMAN_APPROVED_EXECUTION.get()
        if demo is None and not human_approved:
            return tool_error("SESSION_IDENTITY_UNAVAILABLE", "Session identity is unavailable.", _NEXT_DEMO_PLAN)
        if action in {"open", "write"}:
            plan = sandbox.DEMO_CONFINED_EXECUTION.get()
            if demo and not human_approved and (not isinstance(plan, dict) or not plan):
                return tool_error("DEMO_PLAN_REQUIRED", _NO_PLAN, _NEXT_DEMO_PLAN)
            if plan is not None:
                try:
                    await _validate_demo_plan(plan, str(ws.root), thread_id)
                except (sandbox.SandboxConfigError, OSError, ValueError, KeyError) as exc:
                    return tool_error("DEMO_PLAN_REQUIRED", own_message(exc), _NEXT_DEMO_PLAN)

        if action == "open":
            return await _do_open(thread_id, str(ws.root), command, wait)

        async with _registry_lock:
            session = (_sessions.get(thread_id) or {}).get(session_id or "")
        if session is None:
            return tool_error("SESSION_NOT_FOUND", _NO_SESSION.format(session_id), _NEXT_OPEN, field="session_id")
        if demo:
            session_plan = getattr(session, "demo_plan", None)
            if not isinstance(session_plan, dict) or not session_plan:
                if not (human_approved or getattr(session, "human_approved", False)):
                    return tool_error("DEMO_PLAN_REQUIRED", _SESSION_NO_PLAN, _NEXT_DEMO_PLAN)
            else:
                try:
                    await _validate_demo_plan(session_plan, str(ws.root), thread_id)
                except (sandbox.SandboxConfigError, OSError, ValueError, KeyError) as exc:
                    return tool_error("DEMO_PLAN_REQUIRED", own_message(exc), _NEXT_DEMO_PLAN)
        session.last_used = time.monotonic()

        if action == "close":
            async with _registry_lock:
                _sessions.get(thread_id, {}).pop(session.session_id, None)
            code = session.proc.returncode
            await _close_session(session)
            tail = session.buffer.take().rstrip("\r\n")
            head = (f"[terminal {session.session_id} 已关闭"
                    f"（退出码 {code if code is not None else '被终止'}）]")
            return f"{head}\n{tail}" if tail else head

        if action == "write":
            return await _do_write(session, ws.root, thread_id, text, wait)

        # read
        await _settle(session, timeout=wait)
        return _render(session, f"[terminal {session.session_id}]")

    async def _do_open(thread_id: str, workspace: str,
                       command: str | None, wait: float) -> str:
        if not command or not command.strip():
            return tool_error("INVALID_ARGUMENT", "action=open needs the command argument.", _NEXT_COMMAND,
                              field="command", example={"action": "open", "command": "python3 -i"})
        # The same prefix rules `bash` is judged by. The permission gate only
        # sees "terminal.open", so without this a command the rules forbid
        # outright would be one approval click away instead of refused.
        verdict = bash_rules.evaluate(command, workspace_root=workspace)
        if verdict.decision == "deny":
            denied = [c for c in verdict.commands if c.decision == "deny"]
            why = "; ".join(f"{c.text} → {c.rule_id}: {c.reason or c.justification}"
                            for c in denied) or verdict.reason
            return tool_error("PERMISSION_DENIED", _DENIED.format(why), _NEXT_DENIED, field="command")

        async with _registry_lock:
            await _reclaim_idle()
            sessions = _sessions.setdefault(thread_id, {})
            # A session whose command exited still holds its slot on purpose:
            # its last output has not necessarily been read yet, and reaping it
            # here would make that output vanish between two tool calls.
            if len(sessions) >= MAX_SESSIONS_PER_THREAD:
                return tool_error("SESSION_LIMIT", _LIMIT.format(len(sessions), MAX_SESSIONS_PER_THREAD), _NEXT_LIMIT)
            try:
                session = await _spawn(command, workspace, thread_id=thread_id)
            except kernel_host.SandboxSpawnError as exc:
                return tool_error("SANDBOX_UNAVAILABLE", own_message(exc), _NEXT_SANDBOX)
            except OSError as exc:
                return tool_error("SANDBOX_UNAVAILABLE", _SPAWN_FAILED.format(exc.strerror or exc), _NEXT_SANDBOX)
            sessions[session.session_id] = session

        try:
            await _settle(session, timeout=wait)
        except BaseException:
            async with _registry_lock:
                _sessions.get(thread_id, {}).pop(session.session_id, None)
            await _close_session(session)
            raise
        return _render(session, f"[terminal {session.session_id} 已启动: {command}]")

    return [
        StableStructuredTool.from_function(
            coroutine=terminal,
            name="terminal",
            description=_TERMINAL_DESCRIPTION,
            args_schema=TerminalSchema,
        )
    ]
