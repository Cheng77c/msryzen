"""Which shell tools this machine can run, and the hints that may name them."""
from __future__ import annotations

import functools

NEXT_UNAVAILABLE = "Nothing ran. This tool is unavailable on this machine; tell the user, and use another tool."


@functools.cache
def unavailable_shell_tools() -> dict[str, str]:
    """Tools this machine cannot run, by name, with the reason (Windows without a usable
    Git Bash or runtime python.exe; always empty elsewhere). Decided once per process, like the
    tool list it filters."""
    from topdown_agent.service import gitbash, kernel_host

    shell = gitbash.shell_problem()
    # web_fetch runs its fetch script through bash (web.py, bash_ops.run_sandboxed).
    found = {"bash": shell, "web_fetch": shell and f"it runs through bash: {shell}",
             "python_kernel": kernel_host.kernel_problem()}
    return {name: why for name, why in found.items() if why is not None}


def offered(actions: list[str]) -> list[str]:
    """Drop the actions naming a tool this machine does not offer."""
    gone = unavailable_shell_tools()
    return [a for a in actions if a not in gone] if gone else actions
