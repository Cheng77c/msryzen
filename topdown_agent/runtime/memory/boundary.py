"""Boundary guard keeping ops / dev / infrastructure notes out of memory (L11)."""
from __future__ import annotations

import re

_WORD_BOUNDARY_TERMS: tuple[str, ...] = (
    "wine",
    ".net",
    "dotnet",
    "pkill",
)

_SUBSTRING_INFRA_TERMS: tuple[str, ...] = (
    "onnxruntime",
    "libonnxruntime",
    "runpath",
    "ld_library_path",
    "patchelf",
    "telemetry",
    "google-analytics",
    "sinkhole",
    "/etc/hosts",
    "graftcp",
    "langgraph dev",
    "edquot",
    "studio_db_path",
    "node_modules",
    "turbopack",
    "webpack",
    "htpasswd",
    "bind mount",
)

# Shared term tuple reused by prompt instructions, tool descriptions, and guards.
_INFRA_TERMS: tuple[str, ...] = _SUBSTRING_INFRA_TERMS + _WORD_BOUNDARY_TERMS
INFRA_TERMS_SUMMARY = ", ".join(_INFRA_TERMS)
_SUBSTRING_RE = re.compile("|".join(re.escape(t) for t in _SUBSTRING_INFRA_TERMS), re.IGNORECASE)
_BOUNDARY_RE = re.compile(
    r"(?<!\w)(?:" + "|".join(re.escape(t) for t in _WORD_BOUNDARY_TERMS) + r")(?!\w)",
    re.IGNORECASE,
)

DEV_INFRA_EXCLUSION_PROMPT = (
    "## 硬边界：运维/开发/基础设施内容永不入记忆\n"
    "以下类别属于**开发与部署问题**，归 repo 的 AGENTS.md / 配置，"
    "绝不可写入记忆，发现这类内容直接丢弃。\n"
    f"禁止词表：{INFRA_TERMS_SUMMARY}\n"
    "只保留**领域知识**（参数/指标/物种/PTM/实验室偏好/项目分析决策）。"
)


def is_dev_infra_content(text: str) -> bool:
    """Return True if *text* looks like ops/dev/infrastructure content."""
    if not text or not text.strip():
        return False
    return _SUBSTRING_RE.search(text) is not None or _BOUNDARY_RE.search(text) is not None


__all__ = ["DEV_INFRA_EXCLUSION_PROMPT", "INFRA_TERMS_SUMMARY", "is_dev_infra_content"]
