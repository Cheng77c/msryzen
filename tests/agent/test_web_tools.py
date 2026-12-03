"""``web_fetch`` 工具层：四条不出门的路径，和一条出门回来的。

沙箱本身不在这里测（m8-b 的 tests/service/test_netproxy.py 已经真跑过 bwrap +
代理桥）；这里替换掉 run_sandboxed，测的是工具在它前后做的事——判决顺序、
脚本投放、结果落盘、清理。
"""
from __future__ import annotations

import json
import shlex
import tomllib
from pathlib import Path
from unittest.mock import Mock

import pytest

from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools import web as web_tools
from topdown_agent.service import netproxy, web_fetch as svc

OPEN_POLICY = netproxy.NetworkPolicy.from_toml(
    tomllib.loads('[network]\nenabled = true\nallow = ["example.com"]\n'))


def _adapter(workspace_root: Path) -> AgentAdapter:
    workspace_root.mkdir(parents=True, exist_ok=True)
    return AgentAdapter(job_manager=Mock(), tool_service=Mock(),
                        workspace_root=workspace_root, resolver=None)


def _tool(workspace_root: Path):
    tools = web_tools.build_web_tools(_adapter(workspace_root))
    return next(t for t in tools if t.name == "web_fetch")


@pytest.fixture
def online(monkeypatch):
    """A deployment that has egress, an allowlist and the fetcher installed."""
    monkeypatch.setattr(web_tools.sandbox, "network_profile", lambda: "proxied")
    monkeypatch.setattr(svc, "load_policy", lambda: OPEN_POLICY)
    monkeypatch.setattr(svc, "fetcher_python", lambda: "/opt/c4a/bin/python")


def _sandbox_writing(payload: dict, *, stdout: str = ""):
    """Stand-in for run_sandboxed that writes what the real runner would."""
    async def fake(command: str, *, workspace: str, timeout_s: int) -> str:
        argv = shlex.split(command)
        out_path = Path(argv[-2])
        if payload is not None:
            out_path.write_text(json.dumps(payload), encoding="utf-8")
        return stdout
    return fake


@pytest.mark.asyncio
async def test_a_deployment_without_the_component_says_so(tmp_path, monkeypatch):
    monkeypatch.setattr(web_tools.sandbox, "network_profile", lambda: "proxied")
    monkeypatch.setattr(svc, "load_policy", lambda: OPEN_POLICY)
    monkeypatch.setattr(svc, "fetcher_python", lambda: None)
    env = json.loads(await _tool(tmp_path / "ws").ainvoke({"url": "https://example.com/x"}))
    assert env["ok"] is False and env["error_code"] == "COMPONENT_MISSING"
    assert "未安装网页抓取组件" in env["message"]
    assert "STUDIO_WEB_FETCH_PYTHON" in env["message"]
    assert "needs_human" not in env and env["next_step"]
    assert "continue without" in env["next_step"] or "do not retry" in env["next_step"]


@pytest.mark.asyncio
async def test_a_deployment_without_egress_says_so(tmp_path, monkeypatch):
    monkeypatch.setattr(web_tools.sandbox, "network_profile", lambda: "off")
    monkeypatch.setattr(svc, "load_policy", lambda: OPEN_POLICY)
    env = json.loads(await _tool(tmp_path / "ws").ainvoke({"url": "https://example.com/x"}))
    assert env["error_code"] == "NO_EGRESS" and "未配置出网" in env["message"]
    assert "needs_human" not in env and env["next_step"]


@pytest.mark.asyncio
async def test_a_host_outside_the_allowlist_is_refused_before_the_sandbox(
        tmp_path, online, monkeypatch):
    called = []
    monkeypatch.setattr(web_tools, "run_sandboxed",
                        lambda *a, **k: called.append(1))
    env = json.loads(await _tool(tmp_path / "ws").ainvoke({"url": "https://github.com/x"}))
    assert env["error_code"] == "NOT_ALLOWED"
    assert "github.com" in env["message"] and "白名单" in env["message"]
    assert env["needs_human"] is True      # only a human can authorise a new host
    assert not called, "拒绝的 URL 不该起沙箱"


@pytest.mark.asyncio
async def test_a_plain_http_url_is_refused(tmp_path, online):
    env = json.loads(await _tool(tmp_path / "ws").ainvoke({"url": "http://example.com/x"}))
    assert env["error_code"] == "BAD_URL" and "https" in env["message"]
    assert "needs_human" not in env and "https://" in env["next_step"]


@pytest.mark.asyncio
async def test_a_short_page_comes_back_whole_and_leaves_nothing_behind(
        tmp_path, online, monkeypatch):
    ws = tmp_path / "ws"
    monkeypatch.setattr(web_tools, "run_sandboxed", _sandbox_writing(
        {"ok": True, "markdown": "# Title\nbody", "status_code": 200,
         "url": "https://example.com/x"}))
    out = await _tool(ws).ainvoke({"url": "https://example.com/x"})
    assert "# Title\nbody" in out
    assert list((ws / svc.WORK_DIR_NAME).glob("*")) == []


@pytest.mark.asyncio
async def test_a_long_page_is_truncated_and_the_full_text_stays_in_the_workspace(
        tmp_path, online, monkeypatch):
    ws = tmp_path / "ws"
    body = "A" * 30_000 + "TAILMARK"
    monkeypatch.setattr(web_tools, "run_sandboxed", _sandbox_writing(
        {"ok": True, "markdown": body, "status_code": 200,
         "url": "https://example.com/x"}))
    out = await _tool(ws).ainvoke({"url": "https://example.com/x"})

    assert len(out) < len(body)
    assert "TAILMARK" in out
    saved = list((ws / svc.WORK_DIR_NAME).rglob("page.md"))
    assert len(saved) == 1
    assert saved[0].read_text(encoding="utf-8") == body
    assert str(saved[0].relative_to(ws)) in out
    # the runner script and the raw result are scratch, not results
    assert not list((ws / svc.WORK_DIR_NAME).rglob("fetch.py"))
    assert not list((ws / svc.WORK_DIR_NAME).rglob("out.json"))


@pytest.mark.asyncio
async def test_a_sandbox_that_writes_nothing_is_reported_with_what_it_printed(
        tmp_path, online, monkeypatch):
    ws = tmp_path / "ws"
    timed_out = json.dumps({"ok": False, "error_code": "TIMEOUT", "retryable": True,
                            "message": "The command timed out after 90s and was stopped.",
                            "next_step": "Narrow the command or run it in the background."})
    monkeypatch.setattr(web_tools, "run_sandboxed", _sandbox_writing(None, stdout=timed_out))
    env = json.loads(await _tool(ws).ainvoke({"url": "https://example.com/x"}))
    assert env["error_code"] == "TIMEOUT" and "timed out" in env["message"]
    assert env["retryable"] is True             # the sandbox's own timeout receipt carries over
    assert env["next_step"] == web_tools._NEXT_FETCH
    assert list((ws / svc.WORK_DIR_NAME).glob("*")) == [], "失败也要收拾干净"


@pytest.mark.asyncio
async def test_a_sandbox_that_prints_plain_text_is_quoted(tmp_path, online, monkeypatch):
    ws = tmp_path / "ws"
    monkeypatch.setattr(web_tools, "run_sandboxed", _sandbox_writing(None, stdout="bwrap: cannot mount"))
    env = json.loads(await _tool(ws).ainvoke({"url": "https://example.com/x"}))
    assert env["error_code"] == "FETCH_FAILED" and "bwrap: cannot mount" in env["message"]
    assert "retryable" not in env


@pytest.mark.asyncio
async def test_a_fetch_refused_by_the_site_is_not_retryable(tmp_path, online, monkeypatch):
    ws = tmp_path / "ws"
    monkeypatch.setattr(web_tools, "run_sandboxed", _sandbox_writing(
        {"ok": False, "code": "FETCH_FAILED", "message": "HTTP client error: 404 Not Found"}))
    env = json.loads(await _tool(ws).ainvoke({"url": "https://example.com/x"}))
    assert env["error_code"] == "FETCH_FAILED" and "404" in env["message"]
    assert "retryable" not in env


@pytest.mark.asyncio
async def test_the_runner_script_is_placed_and_the_proxy_is_pointed_at_the_bridge(
        tmp_path, online, monkeypatch):
    seen: dict = {}

    async def fake(command: str, *, workspace: str, timeout_s: int) -> str:
        argv = shlex.split(command)
        seen["command"] = command
        seen["script"] = Path(argv[-4]).read_text(encoding="utf-8")
        seen["timeout"] = timeout_s
        Path(argv[-2]).write_text(json.dumps(
            {"ok": True, "markdown": "x", "status_code": 200}), encoding="utf-8")
        return ""

    monkeypatch.setattr(web_tools, "run_sandboxed", fake)
    await _tool(tmp_path / "ws").ainvoke({"url": "https://example.com/x",
                                          "timeout_s": 42})
    assert "import crawl4ai" not in seen["script"]   # it imports names, not the pkg
    assert "from crawl4ai import" in seen["script"]
    assert f"http://127.0.0.1:{netproxy.proxy_port()}" in seen["command"]
    assert seen["timeout"] == 42


@pytest.mark.asyncio
async def test_web_fetch_forwards_thread_id_to_sandbox(tmp_path, online, monkeypatch):
    seen: dict = {}

    async def fake(command: str, *, workspace: str, timeout_s: int, thread_id: str | None = None) -> str:
        seen["thread_id"] = thread_id
        Path(shlex.split(command)[-2]).write_text(json.dumps(
            {"ok": True, "markdown": "ok", "status_code": 200}), encoding="utf-8")
        return ""

    monkeypatch.setattr(web_tools, "run_sandboxed", fake)
    await _tool(tmp_path / "ws").ainvoke(
        {"url": "https://example.com/x"},
        {"configurable": {"thread_id": "web-t1"}},
    )
    assert seen["thread_id"] == "web-t1"


# ── web_search ──────────────────────────────────────────────────────────────
# SearXNG 是本机 compose 里的一个独立服务，本机没有 Docker daemon 起不了它，
# 所以这里用一个线程里的 stub HTTP 服务顶替它的 JSON 接口——要验的本来也是我们
# 这一侧：端点怎么拼、结果怎么读、它答非所问时说什么。

import http.server
import socketserver
import threading
import urllib.parse


class _SearxStub:
    """A stand-in for SearXNG's `/search?format=json`. Yields (url, seen)."""

    def __init__(self, payload: bytes, *, status: int = 200,
                 content_type: str = "application/json", headers: dict | None = None):
        seen: list[dict] = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                parsed = urllib.parse.urlsplit(self.path)
                seen.append({"path": parsed.path,
                             "query": urllib.parse.parse_qs(parsed.query),
                             "headers": dict(self.headers)})
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(payload)))
                for name, value in (headers or {}).items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *a):
                pass

        self._server = socketserver.TCPServer(("127.0.0.1", 0), Handler)
        self.port = self._server.server_address[1]
        self.seen = seen
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._server.shutdown()
        self._server.server_close()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"


def _search_tool(workspace_root: Path):
    tools = web_tools.build_web_tools(_adapter(workspace_root))
    return next(t for t in tools if t.name == "web_search")


_HITS = json.dumps({
    "query": "top-down proteomics",
    "number_of_results": 2,
    "results": [
        {"title": "Top-down proteomics", "url": "https://example.com/a",
         "content": "An overview of top-down proteomics.", "engine": "duckduckgo"},
        {"title": "Proteoform", "url": "https://example.com/b",
         "content": "B" * 2_000, "engine": "wikipedia"},
    ],
}).encode()


@pytest.mark.asyncio
async def test_a_deployment_without_a_search_service_says_so(tmp_path, monkeypatch):
    monkeypatch.delenv(web_tools.ENV_SEARXNG_URL, raising=False)
    env = json.loads(await _search_tool(tmp_path / "ws").ainvoke({"query": "x"}))
    assert env["ok"] is False and env["error_code"] == "SEARCH_UNAVAILABLE"
    assert "未配置搜索服务" in env["message"]
    assert web_tools.ENV_SEARXNG_URL in env["message"]
    assert "needs_human" not in env and env["next_step"]


@pytest.mark.asyncio
async def test_results_come_back_numbered_with_url_and_snippet(tmp_path, monkeypatch):
    with _SearxStub(_HITS) as stub:
        monkeypatch.setenv(web_tools.ENV_SEARXNG_URL, stub.url)
        out = await _search_tool(tmp_path / "ws").ainvoke(
            {"query": "top-down proteomics"})

    assert "1. Top-down proteomics" in out
    assert "https://example.com/a" in out
    assert "An overview of top-down proteomics." in out
    assert "2. Proteoform" in out
    # one long snippet must not eat the whole result list
    assert len(out) < 4_000
    assert stub.seen[0]["path"] == "/search"
    assert stub.seen[0]["query"]["q"] == ["top-down proteomics"]
    assert stub.seen[0]["query"]["format"] == ["json"]


@pytest.mark.asyncio
async def test_the_number_of_results_is_capped_by_the_caller_and_by_us(
        tmp_path, monkeypatch):
    many = json.dumps({"results": [
        {"title": f"t{i}", "url": f"https://example.com/{i}", "content": "c"}
        for i in range(50)]}).encode()
    with _SearxStub(many) as stub:
        monkeypatch.setenv(web_tools.ENV_SEARXNG_URL, stub.url)
        out = await _search_tool(tmp_path / "ws").ainvoke({"query": "x", "count": 3})
        assert out.count("https://example.com/") == 3
        out = await _search_tool(tmp_path / "ws").ainvoke({"query": "x", "count": 999})
        assert out.count("https://example.com/") == web_tools.MAX_RESULTS


@pytest.mark.asyncio
async def test_no_hits_is_said_plainly_rather_than_returned_as_an_empty_string(
        tmp_path, monkeypatch):
    with _SearxStub(json.dumps({"results": []}).encode()) as stub:
        monkeypatch.setenv(web_tools.ENV_SEARXNG_URL, stub.url)
        out = await _search_tool(tmp_path / "ws").ainvoke({"query": "zzz"})
    assert "没有结果" in out


@pytest.mark.asyncio
async def test_html_instead_of_json_is_named_as_the_missing_setting(
        tmp_path, monkeypatch):
    """SearXNG ships with `json` off. Left to itself the client would report a
    parse error, and the operator would go looking in the wrong place."""
    with _SearxStub(b"<html>403</html>", status=403, content_type="text/html") as stub:
        monkeypatch.setenv(web_tools.ENV_SEARXNG_URL, stub.url)
        env = json.loads(await _search_tool(tmp_path / "ws").ainvoke({"query": "x"}))
    assert env["error_code"] == "SEARCH_UNAVAILABLE"
    assert "json" in env["message"] and "formats" in env["message"]
    assert "retryable" not in env


@pytest.mark.asyncio
async def test_a_rate_limited_search_is_retryable_after_the_wait_it_names(tmp_path, monkeypatch):
    with _SearxStub(b"slow down", status=429, content_type="text/plain",
                    headers={"Retry-After": "7"}) as stub:
        monkeypatch.setenv(web_tools.ENV_SEARXNG_URL, stub.url)
        env = json.loads(await _search_tool(tmp_path / "ws").ainvoke({"query": "x"}))
    assert env["error_code"] == "SEARCH_UNAVAILABLE" and "429" in env["message"]
    assert env["retryable"] is True and env["retry_after_s"] == 7


@pytest.mark.asyncio
async def test_a_service_that_is_not_there_is_reported_as_unreachable(
        tmp_path, monkeypatch):
    # port 1 on loopback: nothing listens, connection refused immediately
    monkeypatch.setenv(web_tools.ENV_SEARXNG_URL, "http://127.0.0.1:1")
    env = json.loads(await _search_tool(tmp_path / "ws").ainvoke({"query": "x"}))
    assert env["error_code"] == "SEARCH_UNAVAILABLE" and "搜索服务不可达" in env["message"]
    assert "retryable" not in env           # a refused connection does not clear by waiting


@pytest.mark.asyncio
async def test_the_search_client_ignores_the_hosts_proxy_environment(
        tmp_path, monkeypatch):
    """SearXNG is a service on the deployment's own network. Sending its traffic
    through whatever HTTP_PROXY the host exports would either fail or leak the
    query to a third party."""
    with _SearxStub(_HITS) as stub:
        monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
        monkeypatch.setenv("ALL_PROXY", "socks5://127.0.0.1:1")
        monkeypatch.setenv(web_tools.ENV_SEARXNG_URL, stub.url)
        out = await _search_tool(tmp_path / "ws").ainvoke({"query": "x"})
    assert "https://example.com/a" in out


@pytest.mark.asyncio
async def test_the_fetch_command_is_handed_a_networked_sandbox(
        tmp_path, online, monkeypatch):
    """守住一条会静默失效的耦合。

    `web_fetch` 借 bash 的沙箱出门，而 bash 今天是整档开网的
    （`bash_ops.run_sandboxed` 传 `allow_network=network_allowed()`）。m8-b 报告
    §3.6 留了一个接缝：合并 m8-a 之后那一行会变成
    `network_allowed() and bash_rules.needs_network(command)`。届时这条抓取命令会
    被判成「不需要网络」——实测 `needs_network` 对它返回 False，因为它长得就是一条
    普通的 `python script.py`——沙箱不接代理桥，抓取只会得到一个连不上的错误，
    而且没有任何一层会说出真正的原因。

    这条断言今天绿；那一行一改就红，红在正确的位置上。修法是让抓取显式声明出网
    意图（给 run_sandboxed 加一个 network 参数），不是给 bash 规则开一条「任何
    python 脚本都可以出网」的口子。
    """
    from topdown_agent.agent.tools import bash_ops

    seen: dict = {}

    def fake_build_bwrap_argv(**kwargs):
        seen.update(kwargs)
        return ["/bin/true"]

    monkeypatch.setenv("STUDIO_SANDBOX_ALLOW_NETWORK", "1")
    monkeypatch.setattr(bash_ops, "check_sandbox", lambda: "/bin/true")
    monkeypatch.setattr(bash_ops, "build_bwrap_argv", fake_build_bwrap_argv)

    await _tool(tmp_path / "ws").ainvoke({"url": "https://example.com/x"})

    assert seen, "run_sandboxed 没有走到组装 argv 这一步"
    assert seen["allow_network"] is True
