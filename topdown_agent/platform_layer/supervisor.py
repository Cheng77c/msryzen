"""supervisor: the Linux/POSIX counterpart of winlaunch, for one TASK.

Run as ``python -I supervisor.py`` (standard library only, so any interpreter
runs it). The backend starts it as the outermost process of a task::

    supervisor.py --control-fd C --status-fd S --env-file F --grace SEC
                  [--rlimit NAME=SOFT[:HARD] ...] [--result FILE] -- <prlimit ... [bwrap ...] tool argv>

Layout. The supervisor owns a session of its own (the backend starts it with
``start_new_session``). The tool chain is started in a *second* session, so
two groups exist: the supervisor's (``pgid == supervisor pid``) and the tool's
(``pgid == tool pid``). Resource limits (``--rlimit``, the no-prlimit fallback)
are applied in the tool's child between fork and exec, never to the supervisor.
"The tree" is the tool's group. A descendant that leaves it (``setsid``, double
fork: wine's wineserver, explorer.exe, services.exe do — measured) is *not*
ended, by design: runs share one WINEPREFIX, hence one wineserver, so ending
the one a run happened to start would break concurrent runs. They are what
they were before this supervisor existed; wineserver ends itself when idle.

Control channel (``--control-fd``): the backend holds the only write end.
``cancel`` or ``cancel <reason>`` + newline ends the tool tree: SIGTERM to the
group, ``--grace`` seconds, then SIGKILL; the supervisor reports only once
nothing of the tree is left. EOF means the backend is gone: SIGKILL at once,
wait until the tree is clear, report ``parent_lost`` (to nobody, usually) and
exit. SIGTERM, SIGINT and SIGHUP to the supervisor are a ``cancel``: it never
exits before the tree is clear (SIGKILL aside). EOF wins a tie with the tool's
own exit that has not been collected yet.

Status channel (``--status-fd``), one JSON object per line:

``started``  supervisor_pid, tool_pid, tool_pgid, supervisor_start_ticks,
             tool_start_ticks (``/proc/<pid>/stat`` field 22), clk_tck, boot_id,
             pid_ns, tool_pid_ns (inode of ``/proc/<pid>/ns/pid``), tool_sid
``result``   reason (exited | cancelled | limit:* | parent_lost | spawn_failed),
             wait_status (the raw ``waitpid`` status of the tool), exit_code,
             signal, wall_seconds, tree_cleared, killed_pids (group members left
             after the tool and killed), error

``--result FILE`` also writes the result there (temp file, fsync, rename): it
survives the backend, which is what ``parent_lost`` is for.

The standard streams are the tool's own: the supervisor starts the tool with
them and replaces its own copies by /dev/null, so EOF on a pipe or a pty is
exactly "the tree is done".
"""
from __future__ import annotations

import contextlib
import json
import os
import secrets
import select
import signal
import stat
import subprocess
import sys
import time

EXITED, CANCELLED, PARENT_LOST, SPAWN_FAILED = "exited", "cancelled", "parent_lost", "spawn_failed"
_CLEAR_DEADLINE_S = 10.0
_TICK_S = 0.02

_RLIMITS = {"core": "RLIMIT_CORE", "cpu": "RLIMIT_CPU", "fsize": "RLIMIT_FSIZE", "nproc": "RLIMIT_NPROC"}


def _parse(argv: list[str]) -> dict:
    o: dict = {"rlimits": [], "grace": 10.0}
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--":
            o["argv"] = argv[i + 1:]
            return o
        if a == "--rlimit":
            name, _, spec = argv[i + 1].partition("=")
            soft, _, hard = spec.partition(":")
            o["rlimits"].append((name, int(soft), int(hard or soft)))
        elif a in ("--control-fd", "--status-fd"):
            o[a[2:].replace("-", "_")] = int(argv[i + 1])
        elif a == "--grace":
            o["grace"] = float(argv[i + 1])
        elif a == "--graceful-exit":
            o["graceful_exit"] = argv[i + 1] == "1"
        elif a == "--sandbox-status-token":
            o["sandbox_status_token"] = argv[i + 1]
        elif a == "--result":
            o["result_path"] = argv[i + 1]
        elif a == "--env-file":
            o["env_file"] = argv[i + 1]
        else:
            raise SystemExit(f"supervisor: unknown option {a}")
        i += 2
    raise SystemExit("supervisor: no command after --")


def _proc_table() -> dict[int, tuple[int, int, str]]:
    """pid -> (ppid, pgrp, state) for every process."""
    table = {}
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            with open(f"/proc/{name}/stat", "rb") as fh:
                rest = fh.read().rsplit(b")", 1)[1].split()
        except OSError:
            continue
        table[int(name)] = (int(rest[1]), int(rest[2]), rest[0].decode())
    return table


def _start_ticks(pid: int) -> int | None:
    try:
        with open(f"/proc/{pid}/stat", "rb") as fh:
            return int(fh.read().rsplit(b")", 1)[1].split()[19])
    except (OSError, ValueError, IndexError):
        return None


def _pid_ns(pid) -> int | None:
    """Inode of the pid namespace (``/proc/<pid>/ns/pid``): pids mean nothing across it."""
    try:
        return os.stat(f"/proc/{pid}/ns/pid").st_ino
    except OSError:
        return None


def _boot_id() -> str | None:
    try:
        with open("/proc/sys/kernel/random/boot_id", encoding="ascii") as fh:
            return fh.read().strip()
    except OSError:
        return None


def _write_tmp_json_at(dir_fd: int, tmp_name: str, res: dict) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(tmp_name, flags, 0o600, dir_fd=dir_fd)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(res, fh)
        fh.flush()
        os.fsync(fh.fileno())


def _write_result_file(path: str, res: dict) -> None:
    parent, name = os.path.dirname(path) or ".", os.path.basename(path)
    if not name:
        return
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0)
    if os.path.basename(parent) == ".run":
        out_dir = os.path.dirname(parent) or "."
        out_fd = os.open(out_dir, dir_flags)
        try:
            dir_fd = os.open(".run", dir_flags, dir_fd=out_fd)
        finally:
            os.close(out_fd)
    else:
        dir_fd = os.open(parent, dir_flags)
    tmp_name = f".{name}.{secrets.token_hex(6)}.tmp"
    try:
        try:
            st = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
            if stat.S_ISLNK(st.st_mode):
                raise PermissionError("result target refused: symlink")
        except FileNotFoundError:
            pass
        _write_tmp_json_at(dir_fd, tmp_name, res)
        os.replace(tmp_name, name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        os.fsync(dir_fd)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name, dir_fd=dir_fd)
        raise
    finally:
        os.close(dir_fd)


class Supervisor:
    def __init__(self, o: dict) -> None:
        self.o = o
        self.me = os.getpid()
        self.started = time.monotonic()
        self.tool_pid = 0
        self.tool_status: int | None = None
        self.sandbox_status_fd: int | None = None
        self.killed: set[int] = set()
        self.signalled = False
        self.die_signal: int | None = None

    # status channel -------------------------------------------------------
    def emit(self, obj: dict) -> None:
        try:
            os.write(self.o["status_fd"], (json.dumps(obj) + "\n").encode())
        except (OSError, KeyError):
            pass

    def finish(self, reason: str, cleared: bool, error: str | None = None) -> int:
        st = self.tool_status
        res: dict = {"event": "result", "reason": reason, "wait_status": st,
                     "exit_code": None, "signal": None, "tree_cleared": cleared,
                     "killed_pids": sorted(self.killed),
                     "wall_seconds": round(time.monotonic() - self.started, 3)}
        if st is not None:
            if os.WIFSIGNALED(st):
                res["signal"] = os.WTERMSIG(st)
                res["exit_code"] = -os.WTERMSIG(st)
            else:
                res["exit_code"] = os.WEXITSTATUS(st)
        if error:
            res["error"] = error
        path = self.o.get("result_path")
        if path:
            try:
                _write_result_file(path, res)
            except OSError:
                pass
        self.emit(res)
        if reason == SPAWN_FAILED:
            return 127
        # like winlaunch: the tool's own exit code; killed by a signal -> die by it (-n for the backend)
        if st is not None and os.WIFSIGNALED(st):
            self.die_signal = os.WTERMSIG(st)
        return res["exit_code"] if res["exit_code"] is not None and res["exit_code"] >= 0 else 1

    # the tree -------------------------------------------------------------
    def reap(self) -> None:
        """Collect every exited child; the tool's raw status is kept."""
        while True:
            try:
                pid, st = os.waitpid(-1, os.WNOHANG)
            except ChildProcessError:
                return
            if pid == 0:
                return
            if pid == self.tool_pid:
                self.tool_status = st

    def _group(self) -> set[int]:
        """Live (non-zombie) members of the tool's group."""
        return {p for p, (_, pg, st) in _proc_table().items() if pg == self.tool_pid and st != "Z"}

    def tree_cleared(self) -> bool:
        self.reap()
        return self.tool_status is not None and not self._group()

    def kill_tree(self) -> None:
        group = self._group()
        try:
            os.killpg(self.tool_pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        self.killed.update(group - {self.tool_pid})

    def clear(self) -> bool:
        """SIGKILL until nothing of the tree is left (bounded)."""
        deadline = time.monotonic() + _CLEAR_DEADLINE_S
        while time.monotonic() < deadline:
            if self.tree_cleared():
                return True
            self.kill_tree()
            time.sleep(_TICK_S)
        return self.tree_cleared()

    def terminate(self, grace: float) -> bool:
        """SIGTERM the group, wait ``grace``, then SIGKILL; True when the tree is clear."""
        if grace > 0:
            try:
                os.killpg(self.tool_pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass
            deadline = time.monotonic() + grace
            while time.monotonic() < deadline:
                if self.tree_cleared():
                    return True
                time.sleep(_TICK_S)
        return self.clear()

    # main -------------------------------------------------------------------
    def spawn(self) -> str | None:
        o = self.o
        with open(o["env_file"], encoding="utf-8") as fh:
            env = json.load(fh)
        rlimits = o["rlimits"]

        def child() -> None:
            os.setsid()
            if rlimits:
                import resource
                for name, soft, hard in rlimits:
                    resource.setrlimit(getattr(resource, _RLIMITS[name]), (soft, hard))

        argv = list(o["argv"])
        writer = None
        token = o.get("sandbox_status_token")
        if token:
            try:
                index = argv.index(token)
            except ValueError:
                return "sandbox status channel was not configured"
            self.sandbox_status_fd, writer = os.pipe()
            if writer == 9:
                duplicate = os.dup(writer)
                os.close(writer)
                writer = duplicate
            os.set_blocking(self.sandbox_status_fd, False)
            argv[index] = str(writer)
        try:
            self.popen = subprocess.Popen(argv, env=env, preexec_fn=child,
                                          pass_fds=(writer,) if writer is not None else ())
        except OSError as exc:
            if self.sandbox_status_fd is not None:
                os.close(self.sandbox_status_fd)
                self.sandbox_status_fd = None
            return f"cannot start {o['argv'][0]}: {exc}"
        finally:
            if writer is not None:
                os.close(writer)
        self.tool_pid = self.popen.pid
        return None

    def run(self) -> int:
        o = self.o
        try:
            import resource
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        except (ImportError, ValueError, OSError):
            pass
        wake_r, wake_w = os.pipe()
        os.set_blocking(wake_w, False)
        signal.set_wakeup_fd(wake_w)

        def on_signal(signum, frame):
            self.signalled = True
        for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(s, on_signal)
        signal.signal(signal.SIGCHLD, lambda *_: None)

        error = self.spawn()
        if error:
            return self.finish(SPAWN_FAILED, True, error)
        self.emit({"event": "started", "supervisor_pid": self.me, "tool_pid": self.tool_pid,
                   "tool_pgid": self.tool_pid, "supervisor_start_ticks": _start_ticks(self.me),
                   "tool_start_ticks": _start_ticks(self.tool_pid),
                   "clk_tck": os.sysconf("SC_CLK_TCK"), "boot_id": _boot_id(),
                   "pid_ns": _pid_ns("self"), "tool_pid_ns": _pid_ns(self.tool_pid),
                   "tool_sid": self.tool_pid})
        # the standard streams are the tool's now; EOF must not wait for us
        devnull = os.open(os.devnull, os.O_RDWR)
        for fd in (0, 1, 2):
            os.dup2(devnull, fd)
        os.close(devnull)

        ctl = o["control_fd"]
        try:
            reason = self._loop(ctl, wake_r)
        except Exception as exc:                    # never leave the tool without a supervisor
            reason, error = "supervisor_error", f"{type(exc).__name__}: {exc}"
        if self.sandbox_status_fd is not None:
            try:
                raw_status = os.read(self.sandbox_status_fd, 32)
            except BlockingIOError:
                raw_status = b""
            finally:
                os.close(self.sandbox_status_fd)
            if reason == EXITED and raw_status.isdigit():
                status = int(raw_status)
                if os.WIFEXITED(status) or os.WIFSIGNALED(status):
                    self.tool_status = status
        if reason == EXITED:
            cleared = self.terminate(o["grace"]) if o.get("graceful_exit") else self.clear()
        elif reason in (PARENT_LOST, "supervisor_error"):
            cleared = self.clear()
        else:
            cleared = self.terminate(o["grace"])
        return self.finish(reason, cleared, error)

    def _loop(self, ctl: int, wake_r: int) -> str:
        buf = b""
        reason: str | None = None
        poller = select.poll()      # not select(): fd numbers inherited from the backend may be >= 1024
        poller.register(ctl, select.POLLIN | select.POLLHUP | select.POLLERR)
        poller.register(wake_r, select.POLLIN)
        while reason is None:
            ready = dict(poller.poll(1000))
            if ctl in ready:
                chunk = os.read(ctl, 4096)
                if not chunk:
                    reason = PARENT_LOST            # EOF wins a tie with the tool's exit
                    break
                buf += chunk
                *lines, buf = buf.split(b"\n")
                for line in lines:
                    word, _, why = line.decode(errors="replace").strip().partition(" ")
                    if word == "cancel":
                        reason = why or CANCELLED
                        break
                if reason is not None:
                    break
            if wake_r in ready:
                os.read(wake_r, 4096)
            if self.signalled:
                reason = CANCELLED
                break
            self.reap()
            if self.tool_status is not None:
                reason = EXITED
        return reason


def main(argv: list[str] | None = None) -> int:
    sup = Supervisor(_parse(sys.argv[1:] if argv is None else argv))
    code = sup.run()
    if sup.die_signal:
        try:
            if sup.die_signal != signal.SIGKILL:
                signal.signal(sup.die_signal, signal.SIG_DFL)
            os.kill(os.getpid(), sup.die_signal)
            time.sleep(1)
        except (OSError, ValueError):
            pass
        code = 128 + sup.die_signal
    return code


if __name__ == "__main__":
    sys.exit(main())
