"""Agent 的网页工具：抓取一页（``web_fetch``）、搜一次（``web_search``）。

抓取的判决与沙箱命令在 ``service/web_fetch.py``；这里是 LLM 看得见的那一层：
解析工作区、把脚本投放进去、交给 bash 沙箱跑、把结果落盘并渲染。

复用 ``bash_ops.run_sandboxed`` 而不是自己再拼一次 bwrap：那条路上的挂载计划、
prlimit 前缀、输出封顶、超时后的 drain-then-reap、以及跑完清理 bwrap 留下的挂载
点，都是踩出来的；复制一份等于把同一条规则维护两遍。

``web_search`` 走的是另一条路，而且是刻意的：它请求的不是模型给的地址，而是
部署自己配的一个服务（SearXNG），模型只贡献 query 字符串。那条路上没有可被
模型指向别处的目标，所以不需要沙箱；而反过来，它**不能**走沙箱的白名单代理——
代理对每个解析出的地址做公网判定，容器网里的 `searxng` 或 `127.0.0.1` 一律
403（netproxy 的刻意设计：一个运维控制的名字不该是通向宿主 loopback 的近路）。
细节与取舍记在轨道报告里。
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import uuid
from pathlib import Path
from urllib.parse import urljoin

import httpx
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool

from topdown_agent.agent.tools._shared import (
    Field,
    StableStructuredTool,
    ToolArgsSchema,
    exception_to_error,
    own_message,
    tool_error,
)
from topdown_agent.agent.tools.bash_ops import run_sandboxed
from topdown_agent.agent.tools.file_ops import _resolve_workspace
from topdown_agent.service import netproxy, sandbox, web_fetch as svc
from topdown_agent.workspace import WorkspaceError, WorkspaceNotSelectedError

#: 部署里那个 SearXNG 实例的根地址，例如 ``http://searxng:8080``。
ENV_SEARXNG_URL = "STUDIO_SEARXNG_URL"

#: 一次最多交给模型几条。再多的价值不抵上下文——搜索是为了拿到该读哪一页。
MAX_RESULTS = 10
SEARCH_TIMEOUT_S = 20
SNIPPET_CHARS = 300

_NO_SEARCH_SERVICE = (
    f"本部署未配置搜索服务。搜索走部署自带的 SearXNG 实例，由 {ENV_SEARXNG_URL} "
    "指向它（例 http://searxng:8080）；当前没有配置。"
)
_NEXT_NO_SEARCH = ("Web search is not available in this deployment; do not retry web_search. Continue from "
                   "existing material, or ask the user for a link and use web_fetch.")

_NOT_INSTALLED = (
    "本部署未安装网页抓取组件。抓取依赖 Crawl4AI，它必须装在独立的 Python 环境里"
    "（见 requirements-web.txt），并由 STUDIO_WEB_FETCH_PYTHON 指向那个解释器；"
    "当前没有配置。"
)
_NEXT_NOT_INSTALLED = ("Web fetching is not installed on this deployment; do not retry web_fetch. Continue "
                       "from existing material, or ask the user to paste the page content.")

#: What to do after each precheck refusal of service.web_fetch, by its code.
_NEXT_PRECHECK = {
    "BAD_URL": "Send the call again with an https:// URL.",
    "NO_EGRESS": ("This deployment has no working egress, so do not retry web_fetch. Continue from existing "
                  "material, or ask the user to paste the page content."),
    "NOT_ALLOWED": "Use a page on an allowlisted host, or ask the user to have the host added to the allowlist.",
}
#: Precheck refusals only a human can resolve: a new host needs someone to authorise it. A missing
#: egress is a capability limit (the model cannot fix it), so it carries no needs_human (L2 §217).
_HUMAN_PRECHECK = frozenset({"NOT_ALLOWED"})
_NEXT_FETCH = ("When the receipt is retryable, call web_fetch again a little later; otherwise try another URL "
               "for the same information, or tell the user the page could not be fetched.")
_NEXT_SEARCH = ("When the receipt is retryable, call web_search again after retry_after_s (or a little later); "
                "otherwise tell the user web search is unavailable and an operator has to check SearXNG.")
_NEXT_SCRATCH = "Tell the user the workspace is not writable (full disk or read-only); web_fetch needs scratch space."

#: A fetch failure that may pass on its own: a timeout or an upstream rate limit.
_TRANSIENT = re.compile(r"timed out|timeout|\b429\b", re.IGNORECASE)


class WebSearchSchema(ToolArgsSchema):
    query: str = Field(description="搜索词。")
    count: int = Field(default=5, description=f"返回几条，最多 {MAX_RESULTS}，默认 5。")


class WebFetchSchema(ToolArgsSchema):
    url: str = Field(description="要抓取的网页地址，必须是 https:// 开头。")
    timeout_s: int = Field(
        default=svc.DEFAULT_TIMEOUT_S, description="超时秒数，默认 90。")


async def _run_fetch_sandboxed(command: str, workspace: str, timeout_s: int, config: RunnableConfig | None) -> str:
    tid = (config or {}).get("configurable", {}).get("thread_id")
    kwargs = {"thread_id": str(tid)} if tid else {}
    return await run_sandboxed(command, workspace=workspace, timeout_s=timeout_s, **kwargs)


def build_web_tools(adapter) -> list[BaseTool]:
    """Build the sandboxed `web_fetch` tool."""

    async def web_fetch(url: str, timeout_s: int = svc.DEFAULT_TIMEOUT_S,
                        config: RunnableConfig = None) -> str:
        try:
            ws = await _resolve_workspace(adapter, config)
        except (WorkspaceError, WorkspaceNotSelectedError) as exc:
            return exception_to_error(exc, "web_fetch", {"url": url})

        profile = await asyncio.to_thread(sandbox.network_profile)
        policy = await asyncio.to_thread(svc.load_policy)
        code, message = svc.precheck(url, profile=profile, policy=policy)
        if code:
            return tool_error(code, message, _NEXT_PRECHECK.get(code, _NEXT_FETCH),
                              needs_human=code in _HUMAN_PRECHECK)

        python = await asyncio.to_thread(svc.fetcher_python)
        if python is None:
            return tool_error("COMPONENT_MISSING", _NOT_INSTALLED, _NEXT_NOT_INSTALLED, retryable=False)

        work = Path(ws.root) / svc.WORK_DIR_NAME / uuid.uuid4().hex[:12]
        script, out_path = work / "fetch.py", work / "out.json"

        def _place() -> None:
            work.mkdir(parents=True, exist_ok=True)
            script.write_text(svc.RUNNER_SOURCE, encoding="utf-8")

        try:
            await asyncio.to_thread(_place)
        except OSError as exc:      # a full disk, a read-only workspace
            return tool_error("WORKSPACE_UNWRITABLE", f"无法准备抓取脚本（{type(exc).__name__}）。", _NEXT_SCRATCH)

        # 桌面档没有沙箱内转发器可指；抓取直接用这台机器的网络出门。
        proxy_url = "" if profile == "direct" else f"http://127.0.0.1:{netproxy.proxy_port()}"
        command = svc.build_command(
            python=python, script=str(script), url=url, out_path=str(out_path),
            proxy_url=proxy_url, home_dir=str(work),
        )
        sandbox_output = await _run_fetch_sandboxed(command, str(ws.root), timeout_s, config)
        result = await asyncio.to_thread(
            svc.parse_result, out_path, sandbox_output=sandbox_output)

        if not result.get("ok"):
            await asyncio.to_thread(_cleanup, work)
            code, why, busy = _fetch_failure(result, sandbox_output, proxy_url, str(ws.root))
            return tool_error(code, f"抓取 {url} 失败：{why}", _NEXT_FETCH, retryable=busy)

        result.setdefault("url", url)
        markdown = str(result.get("markdown") or "")
        saved_rel: str | None = None

        def _save() -> str:
            page = work / "page.md"
            page.write_text(markdown, encoding="utf-8")
            # 脚本和中间结果对模型没有价值，留下只会让下一次 list_directory 更吵。
            for leftover in (script, out_path):
                leftover.unlink(missing_ok=True)
            return str(page.relative_to(ws.root))

        if len(markdown) > svc.HEAD_CHARS + svc.TAIL_CHARS:
            try:
                saved_rel = await asyncio.to_thread(_save)
            except OSError:
                saved_rel = None        # 正文还在手上，截断版照给
        else:
            await asyncio.to_thread(_cleanup, work)

        return svc.render(result, saved_rel=saved_rel)

    async def web_search(query: str, count: int = 5,
                         config: RunnableConfig = None) -> str:
        base = (os.environ.get(ENV_SEARXNG_URL) or "").strip()
        if not base:
            return tool_error("SEARCH_UNAVAILABLE", _NO_SEARCH_SERVICE, _NEXT_NO_SEARCH, retryable=False)

        wanted = max(1, min(int(count), MAX_RESULTS))
        try:
            payload = await _searxng_search(base, query)
        except _SearchUnavailable as exc:
            return tool_error("SEARCH_UNAVAILABLE", own_message(exc), _NEXT_SEARCH, **exc.extra)

        results = payload.get("results")
        if not isinstance(results, list) or not results:
            return f'[web_search "{query}"] 没有结果。'

        lines = [f'[web_search "{query}" — 前 {min(wanted, len(results))} 条]']
        for i, hit in enumerate(results[:wanted], start=1):
            if not isinstance(hit, dict):
                continue
            title = str(hit.get("title") or "(无标题)").strip()
            url = str(hit.get("url") or "").strip()
            snippet = " ".join(str(hit.get("content") or "").split())
            if len(snippet) > SNIPPET_CHARS:
                snippet = snippet[:SNIPPET_CHARS] + "…"
            lines.append(f"{i}. {title}\n   {url}")
            if snippet:
                lines.append(f"   {snippet}")
        lines.append("用 web_fetch 打开其中一条读全文（该域名需在出网白名单内）。")
        return "\n".join(lines)

    return [
        StableStructuredTool.from_function(
            coroutine=web_fetch,
            name="web_fetch",
            description=(
                "Fetch one web page and return it as Markdown. HTTPS only, and "
                "only for hosts on this deployment's egress allowlist — the "
                "fetch runs inside the sandbox and goes out through the "
                "allowlisting proxy. JavaScript is not executed, so a "
                "single-page app may come back nearly empty; prefer a "
                "documentation or article URL. Oversized pages are truncated "
                "head and tail, with the full text saved in the workspace for "
                "read_file to page through."
            ),
            args_schema=WebFetchSchema,
        ),
        StableStructuredTool.from_function(
            coroutine=web_search,
            name="web_search",
            description=(
                "Search the web through this deployment's own SearXNG instance "
                "and return the top hits as title + URL + snippet. Use it to "
                "find which page to read, then read it with web_fetch. Returns "
                "a plain message when the deployment has no search service "
                "configured."
            ),
            args_schema=WebSearchSchema,
        ),
    ]


def _fetch_failure(result: dict, sandbox_output: str, proxy_url: str, root: str) -> tuple[str, str, bool]:
    """``(code, text, retryable)`` of a failed fetch. A sandbox that did not start or timed out answers
    with its own failure receipt, whose code and retryable flag carry over; otherwise the runner's own
    words are quoted, with the server's workspace location cut down to a relative path."""
    try:
        refused = json.loads(sandbox_output or "")
    except ValueError:
        refused = None
    if isinstance(refused, dict) and refused.get("ok") is False and refused.get("error_code"):
        return str(refused["error_code"]), str(refused.get("message") or ""), bool(refused.get("retryable"))
    why = svc.failure_message(result, proxy_url=proxy_url).replace(root, ".")
    return str(result.get("code") or "FETCH_FAILED"), why, bool(_TRANSIENT.search(why))


class _SearchUnavailable(RuntimeError):
    """The search service could not answer — with a reason an operator can act on. ``retryable``
    marks a timeout or a 429, which may pass on its own; ``retry_after_s`` is the wait SearXNG asked for."""

    def __init__(self, message: str, *, retryable: bool = False, retry_after_s: int | None = None) -> None:
        super().__init__(message)
        self.extra = {"retryable": retryable, "retry_after_s": retry_after_s}


async def _searxng_search(base: str, query: str) -> dict:
    """One call to SearXNG's JSON API.

    ``trust_env=False`` is not a detail: SearXNG sits on the deployment's own
    network, and the host commonly exports HTTP_PROXY / ALL_PROXY for its own
    egress. Honouring those would at best fail to connect and at worst hand the
    user's query to a third party.
    """
    url = urljoin(base.rstrip("/") + "/", "search")
    params = {"q": query, "format": "json", "safesearch": "1"}
    try:
        async with httpx.AsyncClient(trust_env=False,
                                     timeout=SEARCH_TIMEOUT_S) as client:
            response = await client.get(url, params=params)
    except httpx.HTTPError as exc:
        raise _SearchUnavailable(
            f"搜索服务不可达：{type(exc).__name__}。",
            retryable=isinstance(exc, httpx.TimeoutException),
        ) from exc

    if response.status_code == 429:
        wait = (response.headers.get("retry-after") or "").strip()
        raise _SearchUnavailable("搜索服务限流（HTTP 429）。", retryable=True,
                                 retry_after_s=int(wait) if wait.isdigit() else None)

    if response.status_code >= 400 or "json" not in (
            response.headers.get("content-type") or ""):
        # SearXNG ships with the json output format OFF; asking for it then gets
        # an HTML error page. Naming the setting saves the operator a long detour.
        raise _SearchUnavailable(
            f"搜索服务返回了非 JSON 响应（HTTP {response.status_code}）。"
            "最常见的原因是那个 SearXNG 实例没有开启 json 输出："
            "在它的 settings.yml 里给 search.formats 加上 json（样例见 "
            "deploy/searxng/settings.yml）。"
        )
    try:
        payload = response.json()
    except ValueError as exc:
        raise _SearchUnavailable("搜索服务返回的 JSON 解析失败。") from exc
    if not isinstance(payload, dict):
        raise _SearchUnavailable("搜索服务返回的 JSON 不是一个对象。")
    return payload


def _cleanup(work: Path) -> None:
    """Remove the scratch directory; leaving it is only noise in the workspace."""
    import shutil
    shutil.rmtree(work, ignore_errors=True)
