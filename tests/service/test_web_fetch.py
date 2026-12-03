"""``web_fetch`` 的判决层：哪些 URL 根本不该出门，以及沙箱回来的话怎么读。

抓取本身在沙箱里、在另一个解释器里（见 ``service/web_fetch`` 的模块注释），所以
这里测的是它两侧的东西：出门前的四道判决（协议、部署有没有出网、白名单、IP
字面量），和回来之后把一页 Markdown 压成模型读得下的长度。真跑 Crawl4AI 的那
一条在文件末尾，缺解释器时跳过 —— 本仓库的环境里**不能**装 Crawl4AI（它的
``unclecode-litellm`` 会覆盖顶层 ``litellm``），所以默认就是跳过。
"""
from __future__ import annotations

import json
import os
import subprocess
import tomllib
from pathlib import Path

import pytest

from topdown_agent.service import netproxy, web_fetch


def _policy(body: str) -> netproxy.NetworkPolicy:
    return netproxy.NetworkPolicy.from_toml(tomllib.loads(body))


OPEN_POLICY = (
    '[network]\nenabled = true\n'
    'allow = ["example.com", "*.example.org"]\ndeny = ["evil.example.com"]\n'
)


class TestPrecheck:
    def test_an_allowlisted_https_url_passes(self):
        code, _ = web_fetch.precheck(
            "https://example.com/a/b", profile="proxied", policy=_policy(OPEN_POLICY))
        assert code == ""

    def test_a_wildcard_covers_subdomains_only(self):
        pol = _policy(OPEN_POLICY)
        assert web_fetch.precheck(
            "https://docs.example.org/x", profile="proxied", policy=pol)[0] == ""
        # apex is not covered by `*.example.org` — netproxy's rule, restated here
        # so the early refusal and the proxy cannot drift apart.
        assert web_fetch.precheck(
            "https://example.org/x", profile="proxied", policy=pol)[0] == "NOT_ALLOWED"

    def test_a_desktop_deployment_has_no_allowlist_to_check(self):
        """白名单是那个出网代理的策略面。桌面档没有代理——抓取走的是用户自己
        机器的网络——照判会拦掉用户在自己浏览器里打得开的地址。"""
        pol = _policy(OPEN_POLICY)
        assert web_fetch.precheck(
            "https://not-on-the-list.example.net/x",
            profile="direct", policy=pol)[0] == ""
        # 被白名单显式 deny 的那一条同样不再拦：deny 也是代理的策略面。
        assert web_fetch.precheck(
            "https://evil.example.com/x", profile="direct", policy=pol)[0] == ""
        # 协议那一道与档位无关，仍然在。
        assert web_fetch.precheck(
            "http://example.com/", profile="direct", policy=pol)[0] == "BAD_URL"

    def test_an_unrecognised_profile_is_treated_as_no_egress(self):
        """新增档位时的失败方向：认不出来就是没有出网，不是随便放行。"""
        for profile in ("", "off", "desktop", "whatever"):
            assert web_fetch.precheck(
                "https://example.com/", profile=profile,
                policy=_policy(OPEN_POLICY))[0] == "NO_EGRESS"

    def test_plain_http_is_refused_because_the_proxy_only_speaks_connect(self):
        code, msg = web_fetch.precheck(
            "http://example.com/", profile="proxied", policy=_policy(OPEN_POLICY))
        assert code == "BAD_URL"
        assert "https" in msg

    @pytest.mark.parametrize("url", ["file:///etc/passwd", "ftp://example.com/x",
                                     "javascript:alert(1)", "not a url", ""])
    def test_a_url_that_is_not_https_is_refused(self, url):
        code, _ = web_fetch.precheck(
            url, profile="proxied", policy=_policy(OPEN_POLICY))
        assert code == "BAD_URL"

    def test_a_deployment_with_no_egress_says_so_rather_than_failing_in_the_sandbox(self):
        code, msg = web_fetch.precheck(
            "https://example.com/", profile="off", policy=_policy(OPEN_POLICY))
        assert code == "NO_EGRESS"
        assert "出网" in msg

    def test_deny_beats_allow(self):
        code, msg = web_fetch.precheck(
            "https://evil.example.com/", profile="proxied", policy=_policy(OPEN_POLICY))
        assert code == "NOT_ALLOWED"
        assert "evil.example.com" in msg

    def test_a_host_that_is_not_listed_is_refused_and_named(self):
        code, msg = web_fetch.precheck(
            "https://github.com/x", profile="proxied", policy=_policy(OPEN_POLICY))
        assert code == "NOT_ALLOWED"
        assert "github.com" in msg

    def test_an_ip_literal_is_refused_even_when_the_policy_lists_it(self):
        """The allowlist is a list of names; a literal is how a caller asks to
        skip the name check — including 127.0.0.1 and the cloud metadata IP."""
        pol = _policy('[network]\nenabled = true\nallow = ["169.254.169.254"]\n')
        for url in ("https://169.254.169.254/latest/meta-data/",
                    "https://127.0.0.1:8000/threads"):
            assert web_fetch.precheck(url, profile="proxied", policy=pol)[0] == "NOT_ALLOWED"

    def test_a_disabled_policy_refuses_everything(self):
        pol = _policy('[network]\nenabled = false\nallow = ["example.com"]\n')
        code, msg = web_fetch.precheck("https://example.com/", profile="proxied", policy=pol)
        assert code == "NOT_ALLOWED"
        assert "example.com" in msg

    def test_the_host_is_taken_from_the_url_not_from_anything_the_caller_says(self):
        """`https://example.com@evil.invalid/` is evil.invalid, not example.com."""
        code, msg = web_fetch.precheck(
            "https://example.com@evil.invalid/", profile="proxied",
            policy=_policy(OPEN_POLICY))
        assert code == "NOT_ALLOWED"
        assert "evil.invalid" in msg


class TestFetcherPython:
    def test_an_unset_interpreter_reads_as_not_installed(self, monkeypatch):
        monkeypatch.delenv(web_fetch.ENV_PYTHON, raising=False)
        assert web_fetch.fetcher_python() is None

    def test_a_path_that_is_not_there_reads_as_not_installed(self, monkeypatch, tmp_path):
        monkeypatch.setenv(web_fetch.ENV_PYTHON, str(tmp_path / "nope"))
        assert web_fetch.fetcher_python() is None

    def test_a_real_interpreter_is_returned(self, monkeypatch):
        import sys
        monkeypatch.setenv(web_fetch.ENV_PYTHON, sys.executable)
        assert web_fetch.fetcher_python() == sys.executable


class TestBuildCommand:
    def test_the_url_reaches_the_runner_as_one_quoted_argument(self):
        cmd = web_fetch.build_command(
            python="/opt/c4a/bin/python", script="/w/.web-fetch/1/fetch.py",
            url="https://example.com/a;rm -rf /", out_path="/w/.web-fetch/1/out.json",
            proxy_url="http://127.0.0.1:3128", home_dir="/w/.web-fetch/1")
        # One argument, not a second command: the `;` has to survive inside the
        # quotes rather than end the shell word the runner is invoked with.
        assert "'https://example.com/a;rm -rf /'" in cmd
        assert cmd.count("rm -rf") == 1

    def test_the_runner_is_pointed_away_from_the_home_directory_and_the_network(self):
        """Two ways an import alone can break a sandboxed run: Crawl4AI mkdirs
        `~/.crawl4ai` (HOME is read-only under bwrap) and litellm — pulled in by
        Crawl4AI — fetches a model-cost map on import, which the allowlist has no
        reason to carry."""
        cmd = web_fetch.build_command(
            python="/p", script="/s", url="https://example.com/",
            out_path="/o.json", proxy_url="http://127.0.0.1:3128", home_dir="/h")
        assert "CRAWL4_AI_BASE_DIRECTORY=/h" in cmd
        assert "LITELLM_LOCAL_MODEL_COST_MAP=True" in cmd


class TestParseResult:
    def test_a_well_formed_result_comes_back_as_it_was_written(self, tmp_path):
        out = tmp_path / "out.json"
        out.write_text(json.dumps({"ok": True, "markdown": "# hi", "status_code": 200}))
        got = web_fetch.parse_result(out, sandbox_output="")
        assert got["ok"] is True and got["markdown"] == "# hi"

    def test_a_missing_result_file_reports_the_sandbox_output(self, tmp_path):
        got = web_fetch.parse_result(tmp_path / "gone.json",
                                     sandbox_output="Error: command timed out after 90s")
        assert got["ok"] is False
        assert got["code"] == "FETCH_FAILED"
        assert "timed out" in got["message"]

    def test_a_truncated_result_file_does_not_raise(self, tmp_path):
        out = tmp_path / "out.json"
        out.write_text('{"ok": true, "markdown": "# hi"')   # killed mid-write
        got = web_fetch.parse_result(out, sandbox_output="")
        assert got["ok"] is False and got["code"] == "FETCH_FAILED"


class TestRender:
    def test_a_short_page_is_returned_whole(self):
        text = web_fetch.render({"ok": True, "markdown": "# Title\nbody",
                                 "status_code": 200, "url": "https://example.com/"},
                                saved_rel=None)
        assert "# Title\nbody" in text
        assert "truncated" not in text

    def test_a_long_page_keeps_its_head_and_its_tail_and_names_the_file(self):
        body = "A" * 40_000 + "TAILMARK"
        text = web_fetch.render({"ok": True, "markdown": body, "status_code": 200,
                                 "url": "https://example.com/"},
                                saved_rel=".web-fetch/ab/page.md")
        assert len(text) < 30_000
        assert text.startswith("[web_fetch https://example.com/ — HTTP 200]")
        assert "TAILMARK" in text                      # the tail survives
        assert ".web-fetch/ab/page.md" in text
        assert "read_file" in text

    def test_a_page_whose_markdown_is_empty_says_so_instead_of_returning_nothing(self):
        text = web_fetch.render({"ok": True, "markdown": "   ", "status_code": 204,
                                 "url": "https://example.com/"}, saved_rel=None)
        assert "没有可读正文" in text

    def test_a_blocked_page_still_shows_what_came_back(self):
        """Crawl4AI's anti-bot heuristic calls a short page a block. Measured on a
        216-byte stub page: `success=False` while the Markdown was correct. The
        warning is worth showing; discarding the text is not."""
        text = web_fetch.render({"ok": True, "markdown": "# Hello", "status_code": 200,
                                 "url": "https://example.com/",
                                 "warning": "Blocked by anti-bot protection"},
                                saved_rel=None)
        assert "# Hello" in text and "anti-bot" in text


# ── the runner, against a real Crawl4AI ─────────────────────────────────────
# Needs an interpreter that has Crawl4AI, which this repository's environment
# deliberately does not (see requirements-web.txt). Point STUDIO_WEB_FETCH_PYTHON
# at one to run it.
_C4A = os.environ.get(web_fetch.ENV_PYTHON, "")
needs_crawl4ai = pytest.mark.skipif(
    not (_C4A and Path(_C4A).exists()),
    reason=f"set {web_fetch.ENV_PYTHON} to an interpreter that has Crawl4AI",
)


@needs_crawl4ai
class TestRunnerAgainstRealCrawl4ai:
    def _run(self, tmp_path: Path, url: str, proxy: str = "") -> dict:
        """The runner passes no judgement — that is `precheck`'s job on the
        host — so a `file://` URL is a legitimate way to exercise it without
        putting a network in the test."""
        script = tmp_path / "fetch.py"
        script.write_text(web_fetch.RUNNER_SOURCE, encoding="utf-8")
        out = tmp_path / "out.json"
        cmd = web_fetch.build_command(
            python=_C4A, script=str(script), url=url, out_path=str(out),
            proxy_url=proxy, home_dir=str(tmp_path))
        subprocess.run(["/bin/sh", "-c", cmd], capture_output=True, text=True, timeout=300)
        return web_fetch.parse_result(out, sandbox_output="")

    def test_a_local_page_comes_back_as_markdown(self, tmp_path):
        """No proxy, no sandbox — just the runner and a page on disk, so a broken
        runner is told apart from a broken sandbox."""
        page = tmp_path / "page.html"
        page.write_text(
            "<html><head><title>T</title></head><body><h1>Heading</h1>"
            "<p>para with <a href='https://example.com'>link</a></p>"
            "<ul><li>alpha</li></ul><script>var x=1</script></body></html>",
            encoding="utf-8")
        got = self._run(tmp_path, page.as_uri())
        assert got["ok"] is True, got
        assert "# Heading" in got["markdown"]
        assert "alpha" in got["markdown"]
        assert "var x=1" not in got["markdown"]        # script is dropped

    def test_an_unreachable_host_comes_back_as_a_readable_failure(self, tmp_path):
        got = self._run(tmp_path, "https://no-such-host.invalid/")
        assert got["ok"] is False
        assert got["code"] == "FETCH_FAILED"
        assert got["message"]


class TestFailureMessage:
    def test_a_proxy_403_is_translated_instead_of_read_as_our_proxy_breaking(self):
        """What aiohttp actually says, measured end to end through the bridge:
        `403, message='Forbidden', url='http://127.0.0.1:3128'` — which reads as
        "the local proxy is broken" rather than "that host is not allowed"."""
        raw = ("HTTPCrawlerError: HTTP client error: 403, message='Forbidden', "
               "url='http://127.0.0.1:3128'\n  Code context:\n 2813  ...")
        message = web_fetch.failure_message(
            {"ok": False, "code": "FETCH_FAILED", "message": raw},
            proxy_url="http://127.0.0.1:3128")
        assert "不在本部署的白名单内" in message
        assert "跳转" in message                      # names the likely cause

    def test_any_other_failure_is_passed_through_bounded(self):
        message = web_fetch.failure_message(
            {"message": "ConnectionTimeoutError: " + "x" * 5_000},
            proxy_url="http://127.0.0.1:3128")
        assert message.startswith("ConnectionTimeoutError")
        assert len(message) <= web_fetch._FAILURE_CHARS

    def test_a_403_from_the_origin_itself_is_not_mistaken_for_the_proxy(self):
        """A site that answers 403 on its own says so without naming the proxy."""
        message = web_fetch.failure_message(
            {"message": "HTTPStatusError: 403 from https://example.com/private"},
            proxy_url="http://127.0.0.1:3128")
        assert "白名单" not in message

    def test_an_empty_message_still_says_something(self):
        assert web_fetch.failure_message({}, proxy_url="") == "没有更多信息"
