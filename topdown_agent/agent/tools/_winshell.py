"""bash on native Windows: the bundled Git Bash as a TASK of winlaunch."""
from __future__ import annotations

import asyncio

from topdown_agent.agent.tools._availability import NEXT_UNAVAILABLE
from topdown_agent.agent.tools._shared import own_message, tool_error
from topdown_agent.config import settings
from topdown_agent.platform_layer import proc, proc_windows
from topdown_agent.runtime import task_lifecycle
from topdown_agent.service import gitbash, kernel_host
from topdown_agent.service.limits import resolve_limits

REAP_TIMEOUT_S = 10
_NEXT_START_FAILED = ("Nothing ran. If the command line is very long, write the script to a file in the "
                      "workspace and run that file; otherwise fix what the message names and retry.")
_NEXT_IN_WORKSPACE = ("Nothing ran. bash cannot run in this workspace while its Git Bash lies inside it, where "
                      "a command could replace it; use another tool for this step, and tell the user to point "
                      "STUDIO_GIT_ROOT at a Git Bash outside the workspace or open a different workspace folder.")


class WinProc:
    """What the capture and takeover code reads of a subprocess, over a winlaunch handle.

    No pid: there is no process group to signal, the Job holds the tree, and
    `kill` ends all of it.
    """
    pid = None

    def __init__(self, handle) -> None:
        self._handle, self.stdout, self._stopper = handle, handle.stdout, None

    @property
    def returncode(self) -> int | None:
        return self._handle.returncode

    async def wait(self) -> int | None:
        # A command may close its output and keep running (`exec >log 2>&1; sleep 99999`):
        # past the reap deadline the tree is ended instead of waited for. The caller's own
        # reap deadline is as long and cancels this wait, so a cancelled wait ends it too.
        try:
            await asyncio.wait_for(asyncio.shield(self._handle.wait()), timeout=REAP_TIMEOUT_S)
        except TimeoutError:
            await self._handle.stop()
        except asyncio.CancelledError:
            if self.returncode is None:
                self.kill()
                task_lifecycle.track(self._stopper)
            raise
        if self._stopper is not None:
            await self._stopper
        return self.returncode

    def kill(self) -> None:
        self._stopper = asyncio.ensure_future(self._handle.stop())


async def spawn(command: str, workspace: str, rss_percent: float | None) -> WinProc:
    """One command in Git Bash under the Job and restricted token of winlaunch.

    Straight to the Windows launcher: only it reads an exact command line (Git Bash parses its own).
    """
    shim = await asyncio.to_thread(gitbash.python3_shim_dir, str(settings.studio_state_dir()))
    shell = gitbash.shell_spawn(command, cwd=workspace, path_dirs=[kernel_host.venv_python_dir()],
                                own_dirs=[shim] if shim else [])
    # Memory and wall clock only, as on Linux: the Job's CPU seconds are summed over every thread.
    limits = resolve_limits("bash", {"rss_percent": rss_percent}, None)
    opts = proc_windows.WindowsSpawnOptions(
        env=shell.env, cwd=workspace, limits=limits, stdin=proc.DEVNULL, stdout=proc.PIPE, stderr=proc.STDOUT,
        command_line=shell.command_line)
    return WinProc(await proc_windows.spawn_windows(proc.Kind.TASK, [shell.executable], opts))


def spawn_error(exc: BaseException) -> str:
    """Only a missing Git Bash means "use another tool"; any other start failure is about this command."""
    if isinstance(exc, gitbash.ShellInWorkspace):
        return tool_error("SHELL_IN_WORKSPACE", f"bash cannot start: {exc}.", _NEXT_IN_WORKSPACE)
    if (why := gitbash.shell_problem()) is not None:
        return tool_error("SHELL_UNAVAILABLE", f"bash cannot start: {why}.", NEXT_UNAVAILABLE)
    return tool_error("SHELL_START_FAILED", f"bash could not start this command: {own_message(exc)}.",
                      _NEXT_START_FAILED)
