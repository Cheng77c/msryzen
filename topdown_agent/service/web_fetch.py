"""Host-side ``web_fetch``: precheck here, network fetch in the sandbox.

Fetching does not run in this process. Model-supplied URLs are untrusted input,
while host loopback hosts the agent server, Postgres, and viewer-TD — requesting
directly here would expose SSRF. The only vetted egress path is the allowlisting
proxy, reachable only from inside the sandbox (both sandboxes pass
``--unshare-net`` and bridge the proxy over a Unix socket). So this module only
validates the URL, prechecks ``[network]`` allowlists, builds the sandbox
command, and truncates returned Markdown to fit model context.

Fetching also runs outside the main Python environment: Crawl4AI depends on
``unclecode-litellm`` and ``cryptography>=50`` (plus browser/ML stacks, see
``requirements-web.txt``), so deployment installs it in a separate virtualenv
pointed to by ``STUDIO_WEB_FETCH_PYTHON``.

The allowlist check here enforces the same rule early using
``netproxy.NetworkPolicy`` so the model receives a clear policy rejection rather
than an opaque sandbox connection error.
"""
from __future__ import annotations

import json
import os
import shlex
from pathlib import Path
from urllib.parse import urlsplit

from topdown_agent.service import limits, netproxy

#: Interpreter of the dedicated venv with Crawl4AI installed; None if unconfigured.
ENV_PYTHON = "STUDIO_WEB_FETCH_PYTHON"

#: Where the workspace keeps the fetch scripts, result JSON and full-page Markdown.
WORK_DIR_NAME = ".web-fetch"

DEFAULT_TIMEOUT_S = 90

# Head/tail character budget for inline page content; full text stays on disk.
HEAD_CHARS = 8_000
TAIL_CHARS = 4_000


def fetcher_python() -> str | None:
    """Return path to the dedicated fetcher interpreter, or None if missing."""
    raw = os.environ.get(ENV_PYTHON, "").strip()
    if not raw:
        return None
    path = os.path.expanduser(raw)
    return path if os.path.exists(path) else None


def load_policy() -> netproxy.NetworkPolicy:
    """Load the deployment ``[network]`` policy; an absent config denies all."""
    path = limits.discover_config_path()
    if path is None:
        return netproxy.NetworkPolicy()
    return netproxy.PolicyFile(path).current()


def precheck(url: str, *, profile: str, policy: netproxy.NetworkPolicy) -> tuple[str, str]:
    """Return ``("", "")`` if allowed, else ``(error_code, model_reason)``.

    Only ``https`` is accepted in both profiles: ``proxied`` only speaks
    ``CONNECT`` (plain ``GET http://...`` returns 405), and ``direct`` omits
    plain HTTP as well to avoid a second parser and policy surface, so the
    rejection must not blame a proxy that does not exist in desktop mode.
    """
    parts = urlsplit(url.strip())
    if parts.scheme != "https" or not parts.hostname:
        return "BAD_URL", (
            f"只接受 https:// 开头的网址（收到 {url!r}）。明文 http 抓取本部署不支持。"
        )
    if profile not in ("proxied", "direct"):
        return "NO_EGRESS", (
            "本部署未配置出网，或出网代理没在运行（socket 文件还在但连不上）："
            "沙箱处于断网档位，没有可用的白名单代理。"
            "需要联网抓取时请管理员按 deploy/SANDBOX-NETWORK.md 检查代理进程与白名单。"
        )
    # ``direct`` is desktop mode: the command runs directly on the host network.
    # The allowlist belongs to the egress proxy; checking it here without a proxy
    # would block addresses the user can already open in their own browser.
    if profile == "proxied":
        allowed, reason = policy.decide(parts.hostname)
        if not allowed:
            return "NOT_ALLOWED", (
                f"{parts.hostname} 不在本部署的出网白名单内（{reason}）。"
                "白名单是 tool_service.toml 的 [network] allow/deny，由管理员维护。"
            )
    return "", ""


# ── Sandbox runner source ─────────────────────────────────────────────────────
#
# Stored as a source string rather than a .py file because
# tests/deploy/test_runtime_dependencies.py AST-scans every .py under
# topdown_agent/ and requires every third-party import to be in requirements.txt.
# A real ``import crawl4ai`` here would force Crawl4AI into main dependencies,
# whereas this script executes only in the separate fetcher virtualenv.
RUNNER_SOURCE = r'''"""在沙箱里抓一页并转成 Markdown。由 service/web_fetch.py 投放。

argv: <url> <out.json> [proxy_url]
判决（协议、白名单、出网档位）已经在宿主侧做完了，这里只负责抓和转。
结果总是写成 out.json，失败也是——沙箱的 stdout 里还混着 Crawl4AI 自己的进度行。
"""
import asyncio
import json
import sys

url = sys.argv[1]
out_path = sys.argv[2]
proxy_url = sys.argv[3] if len(sys.argv) > 3 else ""


def write(payload):
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False)


def die(code, message):
    write({"ok": False, "code": code, "message": str(message)[:2000]})
    raise SystemExit(0)


try:
    from crawl4ai import AsyncWebCrawler, CacheMode, CrawlerRunConfig, HTTPCrawlerConfig
    from crawl4ai.async_crawler_strategy import AsyncHTTPCrawlerStrategy
except Exception as exc:                                    # noqa: BLE001
    die("COMPONENT_MISSING", "Crawl4AI 不可用: %r" % (exc,))


async def main():
    # HTTP 策略而不是默认的 Playwright 策略：沙箱里没有 Chromium，也不该有一个
    # ——浏览器要共享内存、要 /dev、要一整套它自己的沙箱假设。代价是不执行
    # JavaScript，纯 SPA 会只剩壳子，这一点写进了工具说明。
    strategy = AsyncHTTPCrawlerStrategy(browser_config=HTTPCrawlerConfig(method="GET"))
    run_config = CrawlerRunConfig(cache_mode=CacheMode.BYPASS, stream=False)
    if proxy_url:
        # 显式代理，不靠 aiohttp 读环境变量（它默认 trust_env=False，
        # HTTP_PROXY 对它是不存在的）。
        run_config.proxy_config = {"server": proxy_url}
    async with AsyncWebCrawler(crawler_strategy=strategy) as crawler:
        return await crawler.arun(url=url, config=run_config)


try:
    result = asyncio.run(main())
except Exception as exc:                                    # noqa: BLE001
    die("FETCH_FAILED", "%s: %s" % (type(exc).__name__, exc))

markdown = ""
try:
    markdown = str(result.markdown or "")
except Exception:                                           # noqa: BLE001
    markdown = ""

# success=False 但正文在手，是 Crawl4AI 的反爬启发式把短页面判成了拦截
# （实测：216 字节的桩页面，Markdown 完全正确）。丢掉正文比带个警告更糟。
if not markdown.strip() and not result.success:
    die("FETCH_FAILED", result.error_message or "抓取失败，且没有可读正文")

write({
    "ok": True,
    "url": url,
    "markdown": markdown,
    "status_code": getattr(result, "status_code", None),
    "warning": "" if result.success else (result.error_message or ""),
})
'''


def build_command(*, python: str, script: str, url: str, out_path: str,
                  proxy_url: str, home_dir: str) -> str:
    """Shell command run inside the bwrap sandbox.

    Crawl4AI tries ``mkdir ~/.crawl4ai`` on import under read-only HOME, and its
    ``unclecode-litellm`` dependency fetches a remote cost map unless disabled.
    """
    return (
        f"CRAWL4_AI_BASE_DIRECTORY={shlex.quote(home_dir)} "
        f"LITELLM_LOCAL_MODEL_COST_MAP=True "
        f"{shlex.quote(python)} {shlex.quote(script)} {shlex.quote(url)} "
        f"{shlex.quote(out_path)} {shlex.quote(proxy_url)}"
    )


def parse_result(out_path: str | Path, *, sandbox_output: str) -> dict:
    """Read the sandbox output file, falling back to raw sandbox stdout on failure.

    Sandbox stdout is the only signal when bwrap fails to start, times out, or
    the interpreter is missing.
    """
    try:
        data = json.loads(Path(out_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        tail = (sandbox_output or "").strip()[-1500:]
        return {
            "ok": False, "code": "FETCH_FAILED",
            "message": tail or "沙箱没有写回任何结果，也没有任何输出。",
        }
    if not isinstance(data, dict):
        return {"ok": False, "code": "FETCH_FAILED", "message": "结果文件格式不对。"}
    return data


#: Sandbox errors include Crawl4AI tracebacks and snippets; expose only the prefix.
_FAILURE_CHARS = 600


def failure_message(result: dict, *, proxy_url: str) -> str:
    """Translate a sandbox failure into an actionable message for the model.

    Specifically distinguishes proxy 403 responses: since host precheck already
    checked the target URL against the same allowlist, a 403 here usually means
    a 302 redirect to a non-allowlisted domain (Crawl4AI follows redirects),
    avoiding misleading raw proxy URLs in aiohttp errors.
    """
    raw = " ".join(str(result.get("message") or "").split())
    # Proxy process is down: bridge 502 carries X-Sandbox-Egress and body.
    # Handle before the 403/raw branches so it is not misattributed to the target.
    if netproxy.egress_failure_note(raw):
        return (
            "本部署的出网代理没在运行，请求没能离开沙箱。这不是目标站点不可达，"
            "也不是域名被白名单挡住——换个网址或重试都不会有用。"
            f"如实告诉用户「出网代理未运行」。原文：{raw[:_FAILURE_CHARS]}"
        )
    proxy_host = proxy_url.split("//", 1)[-1] if proxy_url else ""
    if proxy_host and "403" in raw and proxy_host in raw:
        return (
            "出网代理拒绝了这次连接（403）：目标主机不在本部署的白名单内。"
            "这一条在出门前已经按白名单判过，所以最可能是页面跳转到了另一个域名。"
            f"原文：{raw[:_FAILURE_CHARS]}"
        )
    return raw[:_FAILURE_CHARS] or "没有更多信息"


def render(result: dict, *, saved_rel: str | None) -> str:
    """Format a fetched Markdown page into a model-readable tool result."""
    url = result.get("url") or ""
    status = result.get("status_code")
    header = f"[web_fetch {url} — HTTP {status}]" if status else f"[web_fetch {url}]"
    warning = (result.get("warning") or "").strip()
    if warning:
        header += f"\n[抓取器警告：{warning}]"

    markdown = str(result.get("markdown") or "")
    if not markdown.strip():
        return f"{header}\n（这一页没有可读正文。）"

    if len(markdown) <= HEAD_CHARS + TAIL_CHARS:
        body = markdown
    else:
        body = (
            markdown[:HEAD_CHARS]
            + f"\n\n... [truncated: 全文 {len(markdown)} 字符，中间略] ...\n\n"
            + markdown[-TAIL_CHARS:]
        )
    if saved_rel:
        body += (
            f"\n\n[全文已保存到 {saved_rel} —— 需要中间部分时用 read_file "
            "带 offset/limit 翻页。]"
        )
    return f"{header}\n{body}"
