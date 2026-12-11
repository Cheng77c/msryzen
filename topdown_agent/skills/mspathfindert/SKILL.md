---
name: mspathfindert
description: >-
  解读 tool:mspathfindert 的 IcTopDown 搜索结果和 FDR 口径，联查 tool:pbfgen、tool:promex 和搜索协议。
metadata:
  pack: topdown
  card-type: knowledge
  index-line: "tool:mspathfindert 的 PrSM、蛋白与 FDR 置信度解读"
  tool: "mspathfindert"
  sources: "tool:mspathfindert 结果表；IcTopDown 分析指标；design/L5-design.md §5.2"
  last-updated: "2026-11-20"
---

# tool:mspathfindert 知识卡

## 何时使用

- 解读 IcTopDown 流程（tool:pbfgen → tool:promex → tool:mspathfindert）的鉴定指标或调查搜索参数。
- tool:toppic 与 IcTopDown 的输入格式、计分和置信度各有口径，绝对鉴定数不可直接横比。跨引擎解释按各自工具卡核对证据。

## 调用哪个脚本

- 加载 `result-analysis` 获取路径，运行 `result-analysis/scripts/metrics_table.py --run-dir <运行组目录>` 汇总同一步骤的样本证据。
- `run_history` 可用时查询本工作区样本和搜索协议相近的历史运行。

## 结果怎么解读

### 指标

- `prsm_pass_count` 优先取 IcTda 表中 `QValue` 不超过运行阈值（默认 0.01）的 PrSM 行。仅有 IcTarget 时统计 `QValue` 为空的目标行。
- `unique_proteins_pass` 按通过行的 `ProteinName` 去重。比较覆盖时用它除以 FASTA 蛋白数，并说明样本、通过口径和协议。
- `fdr_status` 按产物标记 `target_decoy_merged` 或 `target_only`，零数据行标记 `no_results`。以实有 Q 值和目标–诱饵证据判断 FDR。target-only 结果用于探索。
- `speceval_summary` 取全表正 `SpecEValue` 的分位摘要，`qvalue_median` 取非空 Q 值的中位数。`probability_median` 和 `matched_fragments_median` 取通过行的 `Probability` 与 `#MatchedFragments` 中位数，结合 FDR 状态判读。
- `ms1_features_per_prsm_median` 是通过 PrSM 的 `Ms1Features` 中位数。值偏低提示关联的 tool:promex 前体 feature 支持较弱，可能降低召回。
- `precursor_charge_summary` 统计结果表全部有效正电荷。显著偏低时核查肽段污染及仪器采集设置。
- `sequence_coverage_median` 取通过行的 `(End - Start + 1) / ProteinLength` 的中位数，要求三个字段有效且蛋白长度为正。结合片段化质量解释匹配深度。
- `top_modifications` 按分号拆解通过行的 `Modifications`，取每项首词作为修饰名，按频次给出前几项。用作解释背景。

### 搜索协议

- Wine/Mono 下 Target+Decoy 可能挂起。确认日志进展和 target 产物后，可用 `tda=0` 完成目标搜索，并说明该结果缺少目标–诱饵 FDR。
- 小 FASTA 用 `tda=1` 时 Q 值估计失败或不稳，仍要查看 IcTarget 表。实有的 target 命中可用于探索，单独说明缺少目标–诱饵置信度。
- 鉴定偏少时联合 tool:promex、样本类型和库选择看匹配证据。参数影响需在当前输入上做配对运行。

## 失败码含义

指标表的失败与样本不足警告按 `result-analysis` 解释。tool:mspathfindert 的置信度从 `fdr_status`、产物与参数判断。
