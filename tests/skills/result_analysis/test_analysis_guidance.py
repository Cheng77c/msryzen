"""Check that the analysis card gives the model the required methodology."""

import re
from pathlib import Path

import pytest

from topdown_agent.runtime import skills

SKILLS = Path(__file__).resolve().parents[3] / "topdown_agent" / "skills"


def _guidance_lines(card: str, section: str = "结果怎么解读") -> list[str]:
    found = skills.discover()
    directory = found[card].dir if card in found else SKILLS / card
    markdown = (directory / "SKILL.md").read_text(encoding="utf-8")
    body = markdown.partition(f"## {section}\n")[2].partition("\n## ")[0]
    references = re.findall(r"references/[\w-]+\.md", body)
    return body.splitlines() + [
        line
        for reference in references
        for line in (directory / reference).read_text(encoding="utf-8").splitlines()
    ]


def _has_concepts(card: str, concepts: tuple[str, ...], section: str = "结果怎么解读") -> bool:
    return any(
        all(re.search(term, line, re.IGNORECASE) for term in concepts)
        for line in _guidance_lines(card, section)
    )


@pytest.mark.parametrize(
    "concepts",
    [
        pytest.param((r"\bR\b", r"仅|只有", r"\blimma\b", r"方差调节|方差收缩"), id="limma-only"),
        pytest.param((r"Python", r"处理|统计", r"作图|绘图", r"pandas|scipy"), id="python-analysis-and-plots"),
        pytest.param((r"缺包|缺少.+包", r"自行|自装", r"pip install", r"install\.packages", r"跨会话"), id="install"),
        pytest.param((r"网络", r"如实|明确", r"不反复|别重试|不重试"), id="offline"),
        pytest.param((r"校正", r"全部(?:受检|被检验)特征", r"筛后|过滤后"), id="unfiltered-test-family"),
        pytest.param((r"校正", r"原始\s*p", r"相同|相等|一致", r"失败", r"修复"), id="unchanged-p-values"),
        pytest.param((r"校正", r"全空|整列为空", r"失败", r"修复"), id="empty-adjusted-column"),
    ],
)
def test_analysis_environment_and_correction_rules(concepts: tuple[str, ...]) -> None:
    assert _has_concepts("result-analysis", concepts), concepts


@pytest.mark.parametrize("card", ["result-analysis", "tool:toppic", "tool:topfd", "flashdeconv"])
@pytest.mark.parametrize(
    "concepts",
    [
        pytest.param((r"回答前|答复前|尚未确认", r"仅解释|只解释|只说明", r"假设", r"参数"), id="no-steering"),
        pytest.param((r"已(?:经)?(?:说明|描述|交代)", r"样本", r"直接用|沿用|复用"), id="reuse-context"),
        pytest.param((r"不知道|不清楚|不关心", r"条件化|按.*条件", r"结论|判断"), id="conditional-result"),
    ],
)
def test_context_questions_respect_existing_answers(card: str, concepts: tuple[str, ...]) -> None:
    assert _has_concepts(card, concepts), (card, concepts)


def test_toppic_single_low_prsm_does_not_justify_failure_or_cutoff_change() -> None:
    assert _has_concepts(
        "tool:toppic", (r"prsm_pass_count", r"单(?:项|个|值|独|样本)|仅凭", r"偏低|低", r"失败", r"放宽", r"cutoff"),
    )


@pytest.mark.parametrize(
    ("card", "concepts"),
    [
        pytest.param("result-analysis", (r"运行阈值", r"用户.{0,8}阈值", r"不一致|不同", r"说明|报出"),
                     id="threshold-mismatch"),
        pytest.param(
            "result-analysis",
            (r"evalue_cutoff", r"(?:1\s*%|百分之一)\s*FDR", r"未估计|未估算|未计算", r"0\s*个"),
            id="analysis-evalue-scope",
        ),
        pytest.param("tool:toppic", (r"evalue_cutoff", r"1\s*%\s*FDR", r"未估计|未估算|未计算", r"0\s*个"),
                     id="toppic-evalue-scope"),
        pytest.param("result-analysis", (r"Percolator", r"Philosopher", r"差异|分歧", r"样本.{0,6}(?:小|少)|样本量"),
                     id="divergent-fdr-routes"),
        pytest.param("mspathfindert", (r"小.{0,3}FASTA", r"Q.?值|q.?value", r"失败|不稳", r"IcTarget", r"置信"),
                     id="small-fasta-with-targets"),
        pytest.param("result-analysis", (r"passed", r"(?:禁止|不得|不)(?:手写|编造)", r"退出码|exit_code"),
                     id="no-handwritten-passed"),
        pytest.param("result-analysis", (r"回执", r"复用", r"重(?:新|跑)", r"(?:不|禁止|不得).{0,4}(?:报|写|算|计)"),
                     id="reused-steps"),
    ],
)
def test_card_reports_threshold_and_execution_provenance(card: str, concepts: tuple[str, ...]) -> None:
    assert _has_concepts(card, concepts), (card, concepts)


@pytest.mark.parametrize(
    ("section", "concepts"),
    [
        pytest.param("何时使用", (r"同一次|已完成", r"多(?:个)?实验"), id="analysis-scope"),
        pytest.param("调用哪个脚本", (r"比较|对照", r"归一化", r"核对|匹配"), id="comparable-normalization"),
        pytest.param("结果怎么解读", (r"metadata\.analysis", r"上下游", r"知识卡|工具卡"), id="evidence-and-neighbors"),
        pytest.param("结果怎么解读", (r"表头|空表", r"数.{0,4}数据行|计算.{0,4}数据行", r"夹具", r"证明范围"),
                     id="empty-export-and-fixture"),
        pytest.param("结果怎么解读", (r"鉴定率", r"input_spectra\.count", r"FDR", r"核对办法|核对方法"),
                     id="low-id-db-and-input-denominator"),
        pytest.param("结果怎么解读", (r"Philosopher", r"\bpsm\b", r"Percolator", r"target_at_q"), id="fdr-facts"),
        pytest.param("结果怎么解读", (r"\bTDC\b", r"诱饵", r"打分|评分", r"算法"), id="why-manual-tdc-differs"),
        pytest.param("结果怎么解读", (r"AnalysisResult", r"\baxis\b", r"\brole\b", r"组织|分组"), id="analysis-axes"),
        pytest.param("结果怎么解读", (r"无.{0,8}分析器", r"权威.{0,6}(?:表|文件)", r"无法.{0,4}解析", r"领域\s*QC"),
                     id="qc-adapter-fallback"),
        pytest.param("结果怎么解读", (r"对称差|差集", r"空", r"增减|增加|减少", r"明细|逐项"),
                     id="coverage-needs-set-evidence"),
        pytest.param("结果怎么解读", (r"前后", r"丰度", r"四分位距|缺失率|变异系数"), id="quantify-filtering-effects"),
        pytest.param("结果怎么解读", (r"一次|单一", r"可复现", r"旧中间表", r"更新|清理"),
                     id="reproduce-and-retire-stale-tables"),
        pytest.param("结果怎么解读", (r"channels\.nonmissing", r"整表", r"自算|另算", r"逐(?:数|个)|每个"),
                     id="channel-and-sample-table"),
        pytest.param("结果怎么解读", (r"事实", r"解释", r"假设", r"限制|局限", r"区分"), id="evidence-vs-hypotheses"),
        pytest.param("结果怎么解读", (r"内部", r"UUID|绝对路径", r"面向用户|回复", r"可读|相对路径"),
                     id="user-visible-identifiers"),
        pytest.param("结果怎么解读", (r"回答后|答复后|确认后", r"重新(?:判断|判定)|重判"),
                     id="reevaluate-with-context"),
        pytest.param("结果怎么解读", (r"prsm_unmod_ratio", r"真核", r"保守|受限", r"ptm", r"配对"),
                     id="ptm-protocol-context"),
    ],
)
def test_result_analysis_preserves_evidence_discipline(section: str, concepts: tuple[str, ...]) -> None:
    assert _has_concepts("result-analysis", concepts, section), concepts


@pytest.mark.parametrize(
    ("card", "concepts"),
    [
        pytest.param("tool:toppic", (r"proteoform_pass_count", r"PrSM", r"Proteoform ID", r"蛋白形式表", r"去重"),
                     id="two-proteoform-count-definitions"),
        pytest.param("tool:toppic", (r"protein_pass_count", r"(?:除以|/)", r"FASTA", r"覆盖"),
                     id="protein-coverage-by-library-size"),
        pytest.param("tool:toppic", (r"proteoform_per_prsm_ratio", r"同一张|同一份", r"倒数", r"谱图"),
                     id="proteoform-redundancy-denominator"),
        pytest.param("tool:toppic", (r"prsm_evalue_summary", r"分位", r"空间", r"配对"),
                     id="evalue-summary-and-cutoff"),
        pytest.param("tool:toppic", (r"avg_proteoforms_per_protein", r"通过", r"去重", r"N\s*端切"),
                     id="proteoform-diversity"),
        pytest.param("tool:toppic", (r"precursor_correction_mean_ppm", r"Adjusted precursor mass", r"1e6|10\^6",
                                r"两条|至少\s*2"), id="precursor-ppm"),
        pytest.param("tool:toppic", (r"经验\s*FDR", r"逐级|walk.down", r"前体窗口", r"竞争"), id="independent-fdr"),
        pytest.param(
            "tool:toppic", (r"lookup_table", r"配对", r"基线|历史", r"指标.{0,3}关系"), id="protocol-baseline",
        ),
        pytest.param("tool:toppic", (r"PTM", r"param-suggester", r"歧义", r"时间"), id="ptm-parameter-specialist"),
        pytest.param("tool:topfd", (r"feature_linked_ratio", r"Fraction_feature_score", r"Spectrum_ID", r"mzML",
                               r"不报|缺失|未定义"), id="feature-linkage-denominator"),
        pytest.param("tool:topfd", (r"feature_dynamic_range_p95_p5", r"p95\s*/\s*p5", r"背景|上下文"),
                     id="dynamic-range-as-context"),
        pytest.param("tool:topfd", (r"peaks_per_spectrum_summary", r"分位", r"\bBU\b|bottom.up|自下而上"),
                     id="top-down-peak-counts"),
        pytest.param("tool:topfd", (r"feature_rt_span_minutes", r"峰顶", r"最大.{0,5}最小", r"梯度"), id="rt-span"),
        pytest.param(
            "tool:topfd", (r"empty_block_ratio", r"下游", r"优先", r"峰", r"cutoff|阈值"), id="upstream-first",
        ),
        pytest.param(
            "tool:topfd", (r"EnvCNN", r"\b0\b", r"信噪", r"减少空块|空块.{0,5}(?:降|减|少)", r"噪声"), id="loose-topfd",
        ),
        pytest.param(
            "tool:topfd", (r"native", r"抗体", r"复合物", r"截断", r"配对", r"param-suggester"), id="topfd-limits",
        ),
        pytest.param(
            "tool:topfd", (r"mzML", r"元数据", r"缺失|有误", r"采集", r"无法|不能"), id="activation-metadata",
        ),
        pytest.param("tool:topfd", (r"FAIMS", r"元数据", r"谱图数", r"envelope"), id="faims-context"),
        pytest.param("tool:topfd", (r"ONNX", r"启动", r"127", r"use_msdeconv"), id="onnx-startup"),
        pytest.param("flashdeconv", (r"反卷积.{0,8}正常", r"FASTA", r"PTM", r"重跑|放宽"), id="flashdeconv-diagnosis"),
        pytest.param("flashdeconv", (r"native", r"抗体", r"质量", r"电荷", r"截断", r"配对"), id="flashdeconv-limits"),
        pytest.param("flashdeconv", (r"TopFD", r"单跑|单次|未配对", r"优劣|排名", r"配对"), id="no-engine-ranking"),
        pytest.param("flashdeconv", (r"阈值", r"覆盖.{0,6}(?:升|高|增)", r"空块.{0,5}(?:降|减|少)", r"噪声"),
                     id="loose-flashdeconv"),
        pytest.param("mspathfindert", (r"IcTda", r"IcTarget", r"0\.01", r"QValue.{0,8}为空"), id="input-scope"),
        pytest.param("mspathfindert", (r"ProteinName", r"去重", r"除以|/", r"FASTA"), id="normalize-by-fasta"),
        pytest.param("mspathfindert", (r"SpecEValue", r"全表|所有", r"非空", r"通过", r"MatchedFragments"),
                     id="score-populations"),
        pytest.param("mspathfindert", (r"precursor_charge_summary", r"正电荷", r"肽段", r"仪器"), id="charge-context"),
        pytest.param("mspathfindert", (r"sequence_coverage_median", r"End", r"Start", r"ProteinLength", r"片段化"),
                     id="sequence-coverage-denominator"),
        pytest.param("mspathfindert", (r"top_modifications", r"通过", r"分号", r"频次"), id="modification-population"),
        pytest.param("deliverables", (r"报告", r"主要可视化|核心图", r"精炼表格|摘要表", r"主次|顺序"),
                     id="delivery-priority"),
        pytest.param("deliverables", (r"可交互|交互", r"搜索", r"筛选", r"悬停", r"阈值"),
                     id="interactive-when-appropriate"),
        pytest.param("deliverables", (r"后台", r"终态|完成", r"主表", r"重(?:生|跑|新)", r"占位", r"旧数字"),
                     id="refresh-report-from-terminal-run"),
        pytest.param("deliverables", (r"非空", r"可解析", r"登记"), id="validate-finished-file"),
    ],
)
def test_tool_cards_preserve_metric_and_delivery_interpretation(card: str, concepts: tuple[str, ...]) -> None:
    assert _has_concepts(card, concepts), (card, concepts)


def test_mspathfindert_top_pic_absolute_scores_are_not_comparable() -> None:
    assert _has_concepts(
        "mspathfindert", (r"TopPIC", r"计分", r"绝对", r"不可|不能|各自"), section="何时使用",
    )
