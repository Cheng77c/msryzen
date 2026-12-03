"""Preset providers and the bundled models.dev catalog (docs/design/model-providers.md §4).

Capabilities are looked up under the preset's own catalog entry only; there is
no cross-provider inference by model name. Unknown -> ``None``, never ``False``.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

FAMILY_DEFAULT_URL = {"openai": "https://api.openai.com/v1", "anthropic": "https://api.anthropic.com",
                      "gemini": "https://generativelanguage.googleapis.com"}
RECOMMENDED = 3
# (id, name, family, default base url (None = catalog's), needs_key, icon)
_PRESETS = [
    ("deepseek", "DeepSeek", "openai", None, True, "deepseek"),
    ("alibaba-cn", "阿里百炼", "openai", None, True, "bailian"),
    ("moonshotai-cn", "Kimi", "openai", None, True, "kimi"),
    ("zhipuai", "智谱", "openai", None, True, "zhipu"),
    ("siliconflow-cn", "硅基流动", "openai", None, True, "siliconcloud"),
    ("volcengine", "火山方舟", "openai", None, True, "volcengine"),
    ("stepfun", "阶跃星辰", "openai", None, True, "stepfun"),
    ("minimax-cn", "MiniMax", "anthropic", None, True, "minimax"),
    ("openai", "OpenAI", "openai", None, True, "openai"),
    ("anthropic", "Anthropic", "anthropic", None, True, "anthropic"),
    ("google", "Google Gemini", "gemini", None, True, "gemini"),
    ("openrouter", "OpenRouter", "openai", None, True, "openrouter"),
    ("ollama", "Ollama（本地）", "openai", "http://127.0.0.1:11434/v1", False, "ollama"),
    ("custom-openai", "自定义（OpenAI 兼容）", "openai", "", True, ""),
    ("custom-anthropic", "自定义（Anthropic 兼容）", "anthropic", "", True, ""),
]


@lru_cache(maxsize=1)
def catalog() -> dict:
    return json.loads((Path(__file__).with_name("catalog.json")).read_text("utf-8"))


def presets() -> list[dict]:
    providers = catalog()["providers"]
    out = []
    for pid, name, family, base, needs_key, icon in _PRESETS:
        entry = providers.get(pid)
        out.append(dict(id=pid, name=name, family=family,
                        base_url=base if base is not None else entry["api"] if entry else "",
                        needs_key=needs_key, icon=icon, doc=entry["doc"] if entry else "",
                        models=[dict(m) for m in entry["models"]] if entry else []))
    return out


def preset(preset_id: str) -> dict | None:
    return next((p for p in presets() if p["id"] == preset_id), None)


def model_caps(preset_id: str, model_id: str) -> dict:
    """Catalog capabilities for exactly this preset and model id; all ``None`` when absent."""
    entry = catalog()["providers"].get(preset_id)
    m = next((m for m in entry["models"] if m["id"] == model_id), None) if entry else None
    return dict(tool_call=m["tool_call"] if m else None, vision=m["vision"] if m else None,
                reasoning=m["reasoning"] if m else None, context_window=m["context"] if m else None)


def in_catalog(preset_id: str, model_id: str) -> bool:
    entry = catalog()["providers"].get(preset_id)
    return bool(entry) and any(m["id"] == model_id for m in entry["models"])


def catalog_model(m: dict) -> dict:
    """A catalog row in the store's model shape (``source: catalog``)."""
    return dict(id=m["id"], name=m["name"], enabled=True, source="catalog", tool_call=m["tool_call"],
                vision=m["vision"], reasoning=m["reasoning"], context_window=m["context"])


def recommended(preset_id: str) -> list[dict]:
    """Newest ``RECOMMENDED`` tool-calling catalog models, enabled by default on a new provider."""
    entry = catalog()["providers"].get(preset_id)
    rows = sorted((m for m in entry["models"] if m["tool_call"]) if entry else (),
                  key=lambda m: (m["release_date"], m["id"]), reverse=True)
    return [catalog_model(m) for m in rows[:RECOMMENDED]]
