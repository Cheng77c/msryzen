"""Availability and presentation policy for workflow templates."""
from __future__ import annotations


# Keep these templates in the migration corpus for parity/regression evidence,
# but never advertise or execute them as runnable presets.
UNSUPPORTED_TEMPLATE_REASONS: dict[str, str] = {
    "fp-glyco-n-dia": (
        "Upstream FragPipe workflow contradiction: DIA forces a standard "
        "search while the workflow also requests labile Y ions."
    ),
    "fp-tmt10-ubiquitination-k-tmt-plus-ubiq": (
        "该模板尚未在泛素富集数据上验证通过：K+114.0429 位点级定量依赖定位步骤，"
        "而上游 FragPipe 工作流不含该步骤；定位结果缺失时 TMT-Integrator 无法继续。"
        "请改用 TMT16 对应模板。"
    ),
    "fp-glyco-o-dia-hcd": (
        "算力需求超出桌面机能力（A100 128 核上仍超过 8 小时）。"
    ),
    "fp-glyco-o-dia-opair": (
        "算力需求超出桌面机能力（A100 128 核上仍超过 8 小时）。"
    ),
}


# Runtime hints for runnable long templates (none now: the two glyco-o-dia
# templates that carried one are unsupported, DEC-044).
TEMPLATE_RUNTIME_HINTS: dict[str, dict[str, str]] = {}


# Requirements learned from the two remaining data-boundary migrations. They
# are enforced when a named template is submitted with dataset_context.
TEMPLATE_DATA_REQUIREMENTS: dict[str, dict[str, object]] = {
    "fp-chemprot-pal": {
        "experiment": "PAL",
        "high_resolution_ms2": True,
        "ms2_analyzer": "Orbitrap",
    },
    "fp-nonspecific-hla-tmt10": {
        "labeling_prefixes": ["tmt"],
    },
}


def unsupported_reason(template_id: str) -> str | None:
    return UNSUPPORTED_TEMPLATE_REASONS.get(template_id)
