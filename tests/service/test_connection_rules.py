"""后端连线白名单 + loader 校验挂钩。

AC-1（核心不变量）：白名单必须接受全部 templates/official/** 里两端都是 BU 工具
的边，否则会把官方模板自带连线判为非法。后端测试直接遍历真实模板（比前端硬编码
边列表更彻底），并端到端验证 loader.validate() 不误伤任何官方模板。
"""
from __future__ import annotations


from pathlib import Path

import pytest
import yaml

from topdown_agent.service.connection_rules import (
    BU_TOOLS,
    both_are_bu_tools,
    is_connection_allowed,
)
from topdown_agent.templates.loader import TemplateValidationError, validate

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
OFFICIAL = REPO_ROOT / "templates" / "official"


def _official_yamls() -> list[Path]:
    return sorted(OFFICIAL.rglob("*.yaml"))


def _edges_with_tools(doc: dict) -> list[tuple[str, str]]:
    """Return [(from_tool, to_tool)] for every edge in a template doc."""
    tool_of = {s["step_id"]: s["tool"] for s in (doc.get("steps") or [])
               if isinstance(s, dict) and "step_id" in s and "tool" in s}
    out: list[tuple[str, str]] = []
    for e in doc.get("edges") or []:
        if not isinstance(e, dict):
            continue
        src = e.get("from") or e.get("src")
        dst = e.get("to") or e.get("dst")
        if src in tool_of and dst in tool_of:
            out.append((tool_of[src], tool_of[dst]))
    return out


# ── AC-1: 白名单 ⊇ 官方模板观测边 ──────────────────────────────────────────

def test_official_templates_exist() -> None:
    assert _official_yamls(), f"no official templates under {OFFICIAL}"


def test_whitelist_accepts_all_official_bu_edges() -> None:
    """每条两端都是 BU 工具的官方模板边都必须被白名单接受。"""
    violations: list[str] = []
    for path in _official_yamls():
        doc = yaml.safe_load(path.read_text())
        if not isinstance(doc, dict):
            continue
        for ft, tt in _edges_with_tools(doc):
            if both_are_bu_tools(ft, tt) and not is_connection_allowed(ft, tt):
                violations.append(f"{path.name}: {ft} → {tt}")
    assert not violations, "白名单漏掉官方模板边:\n" + "\n".join(sorted(set(violations)))


def test_loader_accepts_every_official_template() -> None:
    """端到端：loader.validate() 不因连线规则误伤任何官方模板。"""
    failed: list[str] = []
    for path in _official_yamls():
        doc = yaml.safe_load(path.read_text())
        if not isinstance(doc, dict):
            continue
        try:
            validate(doc, origin="official")
        except TemplateValidationError as exc:
            if "connection rules" in str(exc):
                failed.append(f"{path.name}: {exc}")
    assert not failed, "连线校验误伤官方模板:\n" + "\n".join(failed)


# ── 白名单语义 ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("ft,tt", [
    ("msconvert", "msfragger-closed"),
    ("msfragger-closed", "msbooster"),
    ("msbooster", "percolator"),
    ("percolator", "percolator-to-pepxml"),
    ("peptideprophet", "proteinprophet"),
    ("iprophet", "proteinprophet"),
    ("diaumpire", "msfragger-closed"),
    ("philosopher-report", "ionquant"),
])
def test_allowed_edges(ft: str, tt: str) -> None:
    assert is_connection_allowed(ft, tt)


@pytest.mark.parametrize("ft,tt", [
    ("msconvert", "tmtintegrator"),
    ("diann", "philosopher-database"),
    ("msfragger-closed", "ionquant"),
    ("proteinprophet", "philosopher-report"),  # O3：proteinprophet 终端
    ("proteinprophet", "ionquant"),
])
def test_rejected_edges(ft: str, tt: str) -> None:
    assert not is_connection_allowed(ft, tt)


def test_bu_tools_covers_palette() -> None:
    # sanity：白名单出现的所有工具都在 BU_TOOLS 内
    seen = set(BU_CONNECTION_KEYS()) | BU_CONNECTION_VALUES()
    assert seen <= BU_TOOLS


def BU_CONNECTION_KEYS():
    from topdown_agent.service.connection_rules import BU_CONNECTION_RULES
    return set(BU_CONNECTION_RULES.keys())


def BU_CONNECTION_VALUES():
    from topdown_agent.service.connection_rules import BU_CONNECTION_RULES
    out: set[str] = set()
    for v in BU_CONNECTION_RULES.values():
        out |= set(v)
    return out


# ── loader 端到端：非法 BU 边被拒、top-down 边放行 ──────────────────────────

def _bu_doc(edges: list[dict]) -> dict:
    return {
        "id": "t", "label": "t", "description": "t",
        "steps": [
            {"step_id": "c", "tool": "msconvert"},
            {"step_id": "q", "tool": "tmtintegrator"},
            {"step_id": "s", "tool": "msfragger-closed"},
        ],
        "edges": edges,
    }


def test_loader_rejects_illegal_bu_edge() -> None:
    with pytest.raises(TemplateValidationError, match="connection rules"):
        validate(_bu_doc([{"from": "c", "to": "q"}]))  # msconvert → tmtintegrator 非法


def test_loader_accepts_legal_bu_edge() -> None:
    validate(_bu_doc([{"from": "c", "to": "s"}]))  # msconvert → msfragger-closed 合法


def test_maxquant_is_bu_tool_and_terminal():
    from topdown_agent.service.connection_rules import (
        BU_TOOLS, is_connection_allowed,
    )
    assert "maxquant" in BU_TOOLS
    assert is_connection_allowed("msconvert", "maxquant")
    assert not is_connection_allowed("maxquant", "proteinprophet")
    assert not is_connection_allowed("maxquant", "ionquant")
