"""UniProt 上游报错要把正文带回来，4xx 不算可重试（B4）。

案例①里 agent 用了不存在的字段名 `cc_complex`，UniProt 回 400，正文写明
`Invalid fields parameter value 'cc_complex'`；产品把这行丢了，只把
`str(HTTPError)`（状态码 + URL）交给模型，还一律标 `retryable=True`。于是
agent 连猜了 `feature_transit_peptide` / `feature` / `comment_function` 六次
400，始终拿不到位置注释，却在报告里写“依据 UniProt 位置注释”。
"""
from __future__ import annotations


import json
from types import SimpleNamespace

import pytest
import requests

from topdown_agent.agent.tools.meta import build_meta_tools
from topdown_agent.uniprot import service as uniprot_service
from topdown_agent.uniprot.exceptions import UniProtUpstreamError


def _response(status: int, body: str, url: str = "https://rest.uniprot.org/uniprotkb/search") -> requests.Response:
    resp = requests.Response()
    resp.status_code = status
    resp.url = url
    resp._content = body.encode()
    resp.headers["Content-Type"] = "application/json"
    return resp


def _tool(name: str):
    tools = build_meta_tools(SimpleNamespace())
    return next(t for t in tools if t.name == name)


class TestTheServiceKeepsTheBody:
    def test_a_400_carries_the_reason_and_its_status(self, monkeypatch):
        body = '{"messages":["Invalid fields parameter value \'cc_complex\'"]}'
        monkeypatch.setattr(uniprot_service, "_execute_search_request",
                            lambda prepared: _response(400, body))

        with pytest.raises(UniProtUpstreamError) as caught:
            uniprot_service.search_proteins("gene:COX8B", fields=["cc_complex"])

        assert "cc_complex" in str(caught.value)
        assert caught.value.status_code == 400

    def test_a_long_body_is_truncated(self, monkeypatch):
        monkeypatch.setattr(uniprot_service, "_execute_search_request",
                            lambda prepared: _response(400, "x" * 5000))

        with pytest.raises(UniProtUpstreamError) as caught:
            uniprot_service.search_proteins("gene:COX8B")

        assert len(str(caught.value)) < 1000

    def test_a_503_is_still_reported_with_its_status(self, monkeypatch):
        monkeypatch.setattr(uniprot_service, "_execute_search_request",
                            lambda prepared: _response(503, "upstream down"))

        with pytest.raises(UniProtUpstreamError) as caught:
            uniprot_service.search_proteins("gene:COX8B")

        assert caught.value.status_code == 503


class TestTheToolGradesRetryability:
    async def test_a_4xx_is_not_retryable_and_shows_the_body(self, monkeypatch):
        def boom(**kwargs):
            raise UniProtUpstreamError(
                "UniProt search failed: 400 … — Invalid fields parameter value 'cc_complex'",
                status_code=400)

        monkeypatch.setattr(uniprot_service, "search_proteins", boom)
        env = json.loads(await _tool("uniprot_search").ainvoke({"query": "gene:COX8B"}))

        assert env["ok"] is False and env["error_code"] == "UNIPROT_SEARCH_ERROR"
        assert "cc_complex" in env["message"]
        assert env["next_step"]
        assert "retryable" not in env

    async def test_a_5xx_is_not_marked_retryable(self, monkeypatch):
        """Only a rate limit or a timeout is known to pass by waiting."""
        def boom(**kwargs):
            raise UniProtUpstreamError("UniProt search failed: 503", status_code=503)

        monkeypatch.setattr(uniprot_service, "search_proteins", boom)
        env = json.loads(await _tool("uniprot_search").ainvoke({"query": "gene:COX8B"}))

        assert env["error_code"] == "UNIPROT_SEARCH_ERROR" and "retryable" not in env

    async def test_a_rate_limit_is_retryable_after_the_wait_uniprot_names(self, monkeypatch):
        def boom(**kwargs):
            limited = requests.HTTPError(response=_response(429, "slow down"))
            limited.response.headers["Retry-After"] = "12"
            raise UniProtUpstreamError("UniProt search failed: 429", status_code=429) from limited

        monkeypatch.setattr(uniprot_service, "search_proteins", boom)
        env = json.loads(await _tool("uniprot_search").ainvoke({"query": "gene:COX8B"}))

        assert env["retryable"] is True and env["retry_after_s"] == 12

    async def test_a_timeout_is_retryable(self, monkeypatch):
        def boom(**kwargs):
            raise UniProtUpstreamError("UniProt search failed: timeout") from requests.ReadTimeout("read timed out")

        monkeypatch.setattr(uniprot_service, "search_proteins", boom)
        env = json.loads(await _tool("uniprot_search").ainvoke({"query": "gene:COX8B"}))

        assert env["retryable"] is True and "retry_after_s" not in env

    async def test_a_refused_connection_is_not_marked_retryable(self, monkeypatch):
        def boom(**kwargs):
            raise UniProtUpstreamError("UniProt search failed: refused") from requests.ConnectionError("refused")

        monkeypatch.setattr(uniprot_service, "search_proteins", boom)
        env = json.loads(await _tool("uniprot_search").ainvoke({"query": "gene:COX8B"}))

        assert env["ok"] is False and "retryable" not in env

    async def test_an_unexpected_error_does_not_leak_its_text(self, monkeypatch):
        def boom(**kwargs):
            raise RuntimeError("/srv/secret/path exploded")

        monkeypatch.setattr(uniprot_service, "search_proteins", boom)
        env = json.loads(await _tool("uniprot_search").ainvoke({"query": "gene:COX8B"}))

        assert env["error_code"] == "INTERNAL_ERROR" and "/srv/secret" not in env["message"]

    async def test_fetch_grades_the_same_way(self, monkeypatch):
        def boom(**kwargs):
            raise UniProtUpstreamError("UniProt fetch failed: 400 bad field",
                                       status_code=400)

        monkeypatch.setattr(uniprot_service, "fetch_proteins", boom)
        env = json.loads(await _tool("uniprot_fetch").ainvoke({"ids": ["P62988"]}))

        assert env["error_code"] == "UNIPROT_FETCH_ERROR" and "retryable" not in env


class TestTheFieldsDescriptionNamesPositionalFields:
    def test_it_lists_the_ft_fields_the_agent_kept_guessing(self):
        desc = _tool("uniprot_search").args_schema.model_fields["fields"].description
        for name in ("ft_transit", "ft_chain", "ft_signal"):
            assert name in desc
