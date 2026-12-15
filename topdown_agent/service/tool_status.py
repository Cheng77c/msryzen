"""Whether a tool can run here — the one place that answers it.

Five entries used to answer this separately (the tool list, the template
list, preflight, submit, the agent's catalogue), and four of them carried
their own "no service? fall back to `registry.default_locator`" line. That
fallback does not read tool_service.toml and does not know `launcher = wine`,
so it reported tools missing that the product runs fine.

`ToolService.locate` is the product's answer to "where is this program", and
this module refuses to work without it: no service is an error, never a
quiet fallback. `registry.default_locator` stays only for checks made before
a pack is registered (service/user_packs.py), where there is nothing else to
look at.

States
  ok          the program is there
  missing     the program (or its launcher) is not there
  broken      there is a program but it cannot be used: no Java / .NET 8, a
              version outside the supported range, a license that is not valid
              (service/tool_supply.py says which, in the reason)
  unverified  the check could not see the program that actually runs
  unconfirmed Windows: the program is there but nobody confirmed it yet (the trust gate
              refuses it at preview and run, and says so here too)
  disabled    switched off in settings (viewable, not runnable)

Only `missing`, `broken`, `unconfirmed` and `disabled` stop a run on their own; `unverified`
is shown, not enforced (never a false missing), unless no program was located at all (only the
default name is known, reason code DETECTION_PENDING while the scan has not produced a result,
PROGRAM_NOT_LOCATED once it did): such a run cannot start, so submission refuses it
(`blocks_submit`) while the state stays `unverified`.
"""
from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Mapping

from . import registry, sac, tool_settings, tool_supply, trust
from .pack_check import Availability

OK, MISSING, UNVERIFIED, DISABLED, BROKEN, UNCONFIRMED = (
    "ok", "missing", "unverified", "disabled", "broken", "unconfirmed")

#: States that make a tool (and so a template step) unable to run.
BLOCKING = frozenset({MISSING, DISABLED, BROKEN, UNCONFIRMED})

#: How long a probe result may be reused by `revision` (the dag-tab status
#: poll calls it every few seconds). Settings changes drop it at once.
_TTL_SECONDS = 60.0


class ToolStatusError(RuntimeError):
    """No ToolService to ask: the answer would be a guess, so there is none."""


@dataclass(frozen=True, slots=True)
class ToolStatus:
    tool: str
    state: str
    available: bool
    verified: bool
    reason: str | None
    #: Where the program comes from: bundled / installed / configured / missing /
    #: broken / disabled (service/tool_supply.py). None when the locator carries no source.
    source: str | None = None
    #: BLOCKED_BY_SMART_APP_CONTROL and the like; None for an ordinary reason.
    reason_code: str | None = None
    #: A hint on a tool that can run (Smart App Control may affect it); not a reason.
    note: str | None = None
    #: False when no program was found to start (only the default name is known).
    located: bool = True

    @property
    def blocks_run(self) -> bool:
        return self.state in BLOCKING

    @property
    def blocks_submit(self) -> bool:
        """A run cannot start: blocked, or the program is still only a default name nobody located.

        `unverified` alone does not stop a run (the program may be there and merely unreadable
        to the check), but one that was never located is certain to fail at its first step.
        """
        return self.blocks_run or not self.located

    def as_issue(self) -> dict[str, str | bool | None]:
        issue: dict[str, str | bool | None] = {
            "tool": self.tool, "state": self.state, "reason": self.reason, "source": self.source,
            "blocks_submit": self.blocks_submit}
        if self.reason_code:
            issue["reason_code"] = self.reason_code
        return issue

    def reason_with_code(self) -> str | None:
        """The reason as a refusal quotes it, with the code when there is one."""
        if self.reason and self.reason_code:
            return f"{self.reason}（原因码：{self.reason_code}）"
        return self.reason


def locator(service: Any) -> registry.Locator:
    """`ToolService.locate`, or an error. Never `registry.default_locator`."""
    locate = getattr(service, "locate", None)
    if not callable(locate):
        raise ToolStatusError("tool availability needs the running ToolService")
    return locate


def pack_locator(service: Any) -> registry.Locator:
    """The locator for checking a pack that is not registered yet.

    The one place `registry.default_locator` is allowed: inspecting or
    registering a folder happens before the pack is a tool, and may happen with
    no execution service wired (the smoke run is then skipped, with a reason).
    With a service its `locate` still applies. Never use this to answer "can
    this registered tool run" — that is `locator`, which has no fallback.
    """
    locate = getattr(service, "locate", None)
    return locate if callable(locate) else registry.default_locator


def availability(spec: Any, locate: registry.Locator) -> Availability:
    return registry.availability(spec, locate)


def _state(a: Availability) -> str:
    if a.available:
        return OK
    if a.state in (BROKEN, UNCONFIRMED):
        return a.state
    return MISSING if a.verified else UNVERIFIED


def from_availability(spec: Any, a: Availability) -> ToolStatus:
    return ToolStatus(spec.name, _state(a), a.available, a.verified,
                      "；".join(a.reasons) or None, a.source, a.reason_code, a.note, a.located)


def status(spec: Any, service: Any, *, enabled: bool = True) -> ToolStatus:
    """One tool, probed now."""
    if not enabled:
        return ToolStatus(spec.name, DISABLED, False, True, tool_settings.disabled_message(spec),
                          DISABLED)
    return from_availability(spec, availability(spec, locator(service)))


def status_for_view(view: registry.RegistryView, service: Any,
                    only: Any = None) -> dict[str, ToolStatus]:
    """Every tool in the view, switched-off ones included; `only` (names) narrows it."""
    keep = None if only is None else set(only)
    return {
        **{n: status(s, service, enabled=False) for n, s in view.disabled.items()
           if keep is None or n in keep},
        **{n: status(s, service) for n, s in view.tools.items()
           if keep is None or n in keep},
    }


def blocking(statuses: Mapping[str, ToolStatus], tools: Any) -> dict[str, ToolStatus]:
    """The statuses among `tools` (names) that submission refuses, by tool."""
    return {t: statuses[t] for t in dict.fromkeys(tools)
            if t in statuses and statuses[t].blocks_submit}


def unavailable_among(tools: Any, statuses: Mapping[str, ToolStatus]) -> list[dict[str, str | bool | None]]:
    """`[{tool, state, reason}]` for each distinct tool in `tools` that is not `ok`.

    A tool the registry does not know at all reads as `missing`: a template
    that names it cannot run here either.
    """
    out: list[dict[str, str | bool | None]] = []
    for name in dict.fromkeys(tools):
        st = statuses.get(name)
        if st is None:
            out.append({"tool": name, "state": MISSING, "reason": f"工具 {name} 不存在", "blocks_submit": True})
        elif st.state != OK:
            out.append(st.as_issue())
    return out


def runnable(unavailable: list[dict[str, str | bool | None]]) -> bool:
    """A graph is unrunnable when any of its tools would be refused at submission (`blocks_submit`)."""
    return not any(u["blocks_submit"] for u in unavailable)


# ── what the agent is told every turn ────────────────────────────────────

UNAVAILABLE_MAX_ITEMS = 20       # tools named in the per-turn block
UNAVAILABLE_ITEM_CHARS = 140     # one line, reason cut here
UNAVAILABLE_BLOCK_CHARS = 2400   # the whole block (headline and tail included)

_UNAVAILABLE_HEAD = ("## 本机不可用的工具\n"
                     "下面的工具现在不能运行（括号里是状态，后面是原因）。用户要用其中之一时，"
                     "如实说明缺的是哪个、原因是什么，给出可用的替代方案或安装指引，不要说它不存在；"
                     "装好后让用户在设置里重新检测，下一轮即可使用。\n")


SETTINGS_WARNING_CHARS = 400     # the one line about a damaged settings file, cut here


def _settings_warning() -> str:
    """One line when the settings file could not be read and defaults apply ("" when fine).

    Without it the agent would tell the user a tool is available that they had switched off.
    """
    try:
        why = tool_settings.problem()
    except Exception:  # noqa: BLE001 — a failed read of the warning must not break the turn
        return ""
    if not why:
        return ""
    why = " ".join(why.split())
    if len(why) > SETTINGS_WARNING_CHARS:
        why = why[:SETTINGS_WARNING_CHARS - 1] + "…"
    return f"\n## 工具设置异常\n{why}"


def cached_status(spec: Any, service: Any) -> ToolStatus:
    """`status`, but reusing the probe cache `revision` uses (a per-turn caller)."""
    return from_availability(spec, _cached(spec, locator(service)))


def build_unavailable_block(view: registry.RegistryView, service: Any) -> str:
    """The agent's per-turn note of tools that cannot run here ("" when none).

    A dynamic-context block, not part of the static system prompt (whose size is
    guarded separately). It carries its own bounds — at most UNAVAILABLE_MAX_ITEMS
    tools, UNAVAILABLE_ITEM_CHARS per line, UNAVAILABLE_BLOCK_CHARS in all — so a
    package with fifty tools cut away cannot grow the prompt: the rest is counted,
    and `find_tools` lists any of them with its state and reason.
    """
    warning = _settings_warning()
    rows: list[tuple[str, ToolStatus]] = []
    for n, spec in sorted(view.disabled.items()):
        rows.append((n, status(spec, service, enabled=False)))
    for n, spec in sorted(view.tools.items()):
        st = cached_status(spec, service)
        if st.blocks_submit:
            rows.append((n, st))
    hints = [f"- {n}：{(st.note or '').replace(chr(10), ' ')[:160]}"
             for n, spec in sorted(view.tools.items())
             for st in [cached_status(spec, service)]
             if st.note and not st.blocks_submit]
    hint_block = ("\n## 可能受影响的工具\n这些工具仍可使用，但它们目录下有文件被智能应用控制拒绝过；"
                  "运行失败时先考虑这一点。\n" + "\n".join(hints[:8])) if hints else ""
    # Over the limit the hint section shrinks to a count first; the unavailable rows and the way out stay.
    hint_short = f"\n## 可能受影响的工具\n另有 {len(hints)} 个工具可能受影响（目录下有文件被智能应用控制拒绝过），用 find_tools 查看。" if hints else ""
    if not rows:
        out = hint_block + warning
        if len(out) > UNAVAILABLE_BLOCK_CHARS:
            out = hint_short + warning
        return out.strip("\n")
    lines = []
    blocked = False
    for n, st in rows:
        if st.reason_code == sac.ERROR_CODE:
            # What happened and which file, per tool; the way out is said once, whole, below.
            reason = sac.block_summary((st.reason or "").replace("\n", " "))
            lines.append(f"- {n}（{st.state}，{st.reason_code}）：{reason}")
            blocked = True
            continue
        reason = (st.reason or "").replace("\n", " ")
        if len(reason) > UNAVAILABLE_ITEM_CHARS:
            reason = reason[:UNAVAILABLE_ITEM_CHARS - 1] + "…"
        lines.append(f"- {n}（{st.state}）：{reason}")
    lines = lines[:UNAVAILABLE_MAX_ITEMS]
    advice = f"\n{sac.ERROR_CODE} 的处理办法（原文，向用户转述时不要删减）：{sac.HANDLING}" if blocked else ""

    def render(shown: list[str], hint: str) -> str:
        rest = len(rows) - len(shown)
        tail = f"\n另有 {rest} 个不可用工具未列出，用 find_tools 搜索可看到各自的状态与原因。" if rest else ""
        return _UNAVAILABLE_HEAD + "\n".join(shown) + tail + advice + hint + warning

    if len(render(lines, hint_block)) > UNAVAILABLE_BLOCK_CHARS:
        hint_block = hint_short
    while lines and len(render(lines, hint_block)) > UNAVAILABLE_BLOCK_CHARS:
        lines.pop()                          # the limit is on the whole block, tail and warning included
    return render(lines, hint_block)


# ── the revision ─────────────────────────────────────────────────────────────

_lock = threading.Lock()
_cache: dict[tuple, tuple[float, Availability]] = {}
_epoch = 0


def epoch() -> int:
    """In-memory invalidation token for the registry polling cache."""
    with _lock:
        return _epoch


def invalidate() -> None:
    """Forget cached probes (tool settings or packs changed)."""
    global _epoch
    with _lock:
        _epoch += 1
        _cache.clear()


def _file_id(path: str) -> tuple[int, int] | None:
    try:
        st = os.stat(path)
    except OSError:
        return None
    return st.st_size, st.st_mtime_ns


def _cached(spec: Any, locate: registry.Locator) -> Availability:
    binary, launcher = locate(spec)
    # The supply generation is in the key: a detection or a settings change moves it, so
    # an answer from before is never found again. The epoch guards the other order: a probe
    # that started before an invalidate() and ended after it must not be written back.
    # The trust revision is in it too (a confirmation or a revocation changes what the gate
    # answers), and so is the program file's size and time (a replaced file is another program).
    key = (spec.name, binary, launcher, os.environ.get("PATH"), _file_id(binary),
           tool_supply.generation(), trust.revision())
    now = time.monotonic()
    with _lock:
        hit = _cache.get(key)
        if hit is not None and now - hit[0] < _TTL_SECONDS:
            return hit[1]
        epoch = _epoch
    a = registry.availability(spec, locate)
    with _lock:
        if epoch == _epoch:
            _cache[key] = (now, a)
    return a


def supply_info(spec: Any, service: Any | None) -> dict[str, Any] | None:
    """The program a tool runs, for display: its path as `ToolService.supply` names it
    (the same value the path endpoints answer with), the version and where that came from,
    and, for the three license-bound tools only, the confirmation. None without a service.
    Sync: reads the settings file."""
    supply = getattr(service, "supply", None)
    if not callable(supply):
        return None
    sup = supply(spec)
    lic = None
    if spec.name in tool_supply.LICENSED:
        entry = tool_settings.read_licenses().get(spec.name) or {}
        problem = tool_supply.license_problem(spec.name)
        # The gate asks for a license only of a program the customer brought (installed /
        # configured, or refused for exactly that reason); a bundled one is never asked.
        asked = sup.state in (tool_supply.INSTALLED, tool_supply.CONFIGURED) or (
            sup.state == tool_supply.BROKEN and problem is not None and sup.reason == problem)
        lic = {"required": asked, "confirmed": bool(entry.get("confirmed")),
               "expires": entry.get("expires"), "problem": problem if asked else None}
    # missing / unverified: `binary` is only the command name it would look for, not a program in use
    in_use = sup.state not in (tool_supply.MISSING, tool_supply.UNVERIFIED)
    return {"path": sup.binary if in_use else None, "version": sup.version,
            "version_source": sup.version_source, "license": lic}


def revision(view: registry.RegistryView, service: Any | None) -> str:
    """`registry.revision` plus each tool's availability, so installing a tool
    changes the revision and the palette refetches. Without a service (or one
    that cannot locate) the plain registry revision is returned: it makes no
    availability claim, and a status poll must not fail over it."""
    if service is None or not callable(getattr(service, "locate", None)):
        return registry.revision(view)      # a poll must not fail for want of a service
    locate = locator(service)
    # The source is part of the token: a tool that turns from bundled to
    # installed is the same `ok` to the palette but not the same to the settings
    # page. The generation moves on every detection and every path change.
    tokens = {}
    for n, s in view.tools.items():
        a = _cached(s, locate)
        info = supply_info(s, service)
        tokens[n] = f"{_state(a)}:{a.source}:{json.dumps(info, sort_keys=True, default=str)}"
    tokens["#supply"] = str(tool_supply.generation())
    return registry.revision(view, tokens)
