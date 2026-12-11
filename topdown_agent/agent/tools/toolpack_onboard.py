"""register_toolpack: one tool, the generic onboarding actions of 05-tool-packs §6.3 as `action`.

Every action is tool-agnostic; how to acquire, detect and test a tool is read from its
pack. acquire, link, register, remove and reopen ask the user on every call
(permissions.py); the others only read, draft in the workspace, or run in the sandbox.
"""
from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any, Literal

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool

from topdown_agent.agent.tools._shared import (
    Field,
    StableStructuredTool,
    ToolArgsSchema,
    _json,
    exception_to_error,
    tool_error,
)

Action = Literal["catalog", "help", "plan", "acquire", "detect", "link", "scaffold", "verify", "register",
                 "remove", "check", "reopen"]

_DESCRIPTION = (
    "Bring external programs into the platform as tool packs, one action per call. Read-only: catalog, "
    "help, plan, detect; use help instead of running a tool in bash. Drafts live in "
    ".msryzen/toolpacks/<suite>: scaffold creates one; check validates and test-runs a draft, while verify "
    "also reports a registered pack's digest and state. After the user approves: acquire, link, register, "
    "remove, reopen. The platform itself downloads, verifies and installs programs; never do so in bash. "
    "To draft a new tool, load the `tool-integration` skill and delegate via task(profile='integrate_tool', ...)."
)
_ACTION_HELP = (
    "catalog: registered packs and their state. help: a registered tool's stored --help and parameters, or "
    "probe a local program_path inside the tool sandbox. "
    "plan: how a pack is obtained here (source, license, what the user must do); no network. "
    "detect: search for installed programs without running them. scaffold: create a draft with TODO markers. "
    "check: lint, validate and test-run a draft in the tool sandbox without installing it. verify: the same "
    "for a draft; for a registered pack, its digest, state and --help snapshot. acquire: the platform downloads "
    "or imports the program, verifies its sha256 and unpacks it as a background task; a notice follows. "
    "link: point a pack's tools at an installed program. register: install a checked draft. remove: delete a "
    "user pack version. reopen: move a registered user pack back into the workspace for rework."
)


_PATH_MAX = 4096
_ID_MAX = 200


class RegisterToolpackSchema(ToolArgsSchema):
    action: Action = Field(default="register", description=_ACTION_HELP)
    path: str = Field(default="", max_length=_PATH_MAX,
                      description="Draft folder in the workspace, usually .msryzen/toolpacks/<name> "
                                  "(check, register, reopen, verify of a draft).")
    suite: str | None = Field(default=None, max_length=_ID_MAX,
                              description="Suite id (catalog filter, help, plan, acquire, detect, link, scaffold, "
                                          "verify, remove).")
    tool: str | None = Field(default=None, max_length=_ID_MAX, description="Tool id, instead of suite.")
    version: str | None = Field(default=None, max_length=_ID_MAX,
                                description="Suite version; the registered one when omitted.")
    program_path: str | None = Field(default=None, max_length=_PATH_MAX,
                                     description="Absolute path of an installed program (link; help: probe "
                                                 "--help/version in tool sandbox; scaffold: the program the "
                                                 "draft runs).")
    archive_path: str | None = Field(default=None, max_length=_PATH_MAX,
                                     description="Absolute path of a file the user obtained (acquire: offline "
                                                 "pack or the declared download).")
    scan_dir: str | None = Field(default=None, max_length=_PATH_MAX,
                                 description="detect: search only this absolute directory.")
    task_id: str | None = Field(default=None, max_length=_ID_MAX,
                                description="acquire: resume this task that waits for the user.")
    replace: bool = Field(default=False, description="register: overwrite the user's pack of the same name "
                                                     "after all checks pass.")


Handler = Callable[[Any, RunnableConfig | None, RegisterToolpackSchema], Awaitable[dict[str, Any]]]


def _handlers() -> dict[str, Handler]:
    from topdown_agent.agent.tools import toolpack, toolpack_acquire, toolpack_actions, toolpack_catalog, toolpack_check

    async def _check(adapter: Any, config: RunnableConfig | None, a: RegisterToolpackSchema) -> dict[str, Any]:
        return await toolpack_check.check_toolpack(adapter, config, a.path, replace=a.replace)

    async def _register(adapter: Any, config: RunnableConfig | None, a: RegisterToolpackSchema) -> dict[str, Any]:
        return await toolpack._register(adapter, config, a.path, replace=a.replace)

    async def _reopen(adapter: Any, config: RunnableConfig | None, a: RegisterToolpackSchema) -> dict[str, Any]:
        return await toolpack._reopen(adapter, config, a.path)

    return {
        "catalog": toolpack_catalog.action_catalog, "help": toolpack_catalog.action_help,
        "plan": toolpack_catalog.action_plan, "detect": toolpack_catalog.action_detect,
        "acquire": toolpack_acquire.action_acquire, "link": toolpack_actions.action_link,
        "scaffold": toolpack_actions.action_scaffold, "verify": toolpack_actions.action_verify,
        "remove": toolpack_actions.action_remove, "check": _check, "register": _register, "reopen": _reopen,
    }


#: Approved actions whose card is rebuilt and compared before they run; acquire compares inside
#: action_acquire, against the very sha256 the worker then verifies.
_RECHECKED = frozenset({"link", "register", "remove", "reopen"})


def build_register_toolpack_tool(adapter: Any) -> BaseTool:
    """The single `register_toolpack` tool; `action` selects the onboarding step."""

    async def register_toolpack(config: RunnableConfig = None, **kwargs: Any) -> str:
        from topdown_agent.agent.tools import toolpack_approval

        args = RegisterToolpackSchema.model_validate(kwargs)
        if args.action == "reopen" and args.replace:
            return tool_error("INVALID_ARGS", "replace=true cannot be combined with action='reopen'.",
                              "Send action='reopen' without replace, or action='register' with replace=true.",
                              field="replace")
        try:
            if args.action in _RECHECKED and (stale := await toolpack_approval.recheck_approved(
                    adapter, config, args)) is not None:
                return _json(stale)
            return _json(await _handlers()[args.action](adapter, config, args))
        except Exception as exc:  # noqa: BLE001 — isolation point: one failed action becomes an error envelope
            return exception_to_error(exc, "register_toolpack", {"action": args.action, "path": args.path})

    return StableStructuredTool.from_function(
        coroutine=register_toolpack, name="register_toolpack", description=_DESCRIPTION,
        args_schema=RegisterToolpackSchema,
    )
