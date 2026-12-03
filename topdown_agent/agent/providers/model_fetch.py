"""List a provider's models over HTTP (docs/design/model-providers.md §5).

Bounded (15 s, 4 MB, 10 pages / 2000 models) and redirect-free so the key never
leaves the configured host. ``FetchError`` carries at most a status code; no
upstream text is kept anywhere.
"""
from __future__ import annotations

import asyncio
import json
import re

import httpx

from topdown_agent.agent.providers.catalog import FAMILY_DEFAULT_URL, in_catalog, model_caps

TIMEOUT, TOTAL_TIMEOUT, MAX_BYTES, MAX_PAGES, MAX_MODELS = 15, 40, 4 * 1024 * 1024, 10, 2000
_NON_CHAT = re.compile(r"embed|rerank|tts|whisper|image|moderation|audio|realtime|transcri|speech", re.I)


class FetchError(Exception):
    def __init__(self, status_code: int | None = None):
        super().__init__()  # deliberately no message
        self.status_code = status_code


def normalize_base_url(family: str, url: str) -> str:
    """Drop a stray trailing ``/models`` and duplicated version segments."""
    url = url.strip().rstrip("/")
    url = re.sub(r"/models$", "", url).rstrip("/")
    if family == "openai":
        url = re.sub(r"(/v1)(?:/v1)+$", r"\1", url)
    elif family == "anthropic":
        url = re.sub(r"(?:/v1)+$", "", url)
    else:
        url = re.sub(r"(?:/v1beta|/v1)+$", "", url)
    return url


def _headers(family: str, key: str) -> dict:
    if family == "anthropic":
        return {"x-api-key": key, "anthropic-version": "2023-06-01"}
    if family == "gemini":
        return {"x-goog-api-key": key}
    return {"Authorization": f"Bearer {key}"} if key else {}


async def _get_json(client: httpx.AsyncClient, url: str, headers: dict, params: dict) -> dict:
    try:
        async with client.stream("GET", url, headers=headers, params=params) as response:
            if response.status_code != 200:  # 3xx included: redirects are never followed
                raise FetchError(response.status_code)
            body = bytearray()
            async for chunk in response.aiter_bytes():
                body += chunk
                if len(body) > MAX_BYTES:
                    raise FetchError()
    except httpx.HTTPError:
        raise FetchError() from None
    try:
        data = json.loads(body)
    except ValueError:
        raise FetchError() from None
    if not isinstance(data, dict):
        raise FetchError()
    return data


async def fetch_models(family: str, base_url: str, key: str, *, preset: str = "",
                       transport: httpx.AsyncBaseTransport | None = None) -> list[dict]:
    """Candidates ``{id, name, chat, in_catalog, tool_call, vision, reasoning, context_window}``."""
    base = normalize_base_url(family, base_url) or FAMILY_DEFAULT_URL[family]
    url = base + {"openai": "/models", "anthropic": "/v1/models", "gemini": "/v1beta/models"}[family]
    headers, rows, page = _headers(family, key), [], {}
    try:
        async with asyncio.timeout(TOTAL_TIMEOUT):  # TIMEOUT is per read; this bounds the whole pagination
            async with httpx.AsyncClient(timeout=TIMEOUT, follow_redirects=False, transport=transport) as client:
                for _ in range(MAX_PAGES):
                    data = await _get_json(client, url, headers, page)
                    if family == "openai":
                        rows += [(m.get("id"), m.get("id")) for m in data.get("data") or [] if isinstance(m, dict)]
                        break
                    if family == "anthropic":
                        items = data.get("data") or []
                        rows += [(m.get("id"), m.get("display_name")) for m in items if isinstance(m, dict)]
                        if not (data.get("has_more") and data.get("last_id")):
                            break
                        page = {"limit": 100, "after_id": data["last_id"]}
                    else:
                        rows += [(m["name"].removeprefix("models/"), m.get("displayName"))
                                 for m in data.get("models") or []
                                 if isinstance(m, dict) and isinstance(m.get("name"), str)
                                 and "generateContent" in (m.get("supportedGenerationMethods") or [])]
                        if not data.get("nextPageToken"):
                            break
                        page = {"pageSize": 100, "pageToken": data["nextPageToken"]}
                    if len(rows) >= MAX_MODELS:
                        break
    except TimeoutError:
        raise FetchError() from None
    out, seen = [], set()
    for model_id, name in rows[:MAX_MODELS]:
        if not isinstance(model_id, str) or not model_id or model_id in seen or len(model_id) > 200:
            continue
        seen.add(model_id)
        known = in_catalog(preset, model_id)
        out.append(dict(id=model_id, name=name if isinstance(name, str) and name else model_id,
                        chat=known or not _NON_CHAT.search(model_id), in_catalog=known,
                        **model_caps(preset, model_id)))
    return out
