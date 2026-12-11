---
name: flashdeconv
description: >-
  解读 tool:flashdeconv 反卷积结果与参数，在同等输入和下游协议下比较 tool:flashdeconv 与 tool:topfd。
metadata:
  pack: topdown
  card-type: knowledge
  index-line: "tool:flashdeconv 反卷积指标与设置，与 tool:topfd 的配对对照"
  tool: "flashdeconv"
  sources: "topdown_agent/analysis/msalign.py、feature.py；tool:flashdeconv 工具参数与输出"
  last-updated: "2026-11-20"
---

# tool:flashdeconv 知识卡

## 何时使用

- 解读 tool:flashdeconv 作为反卷积步骤的结果，或比较它与 tool:topfd 在当前样本的效果。
- 解释共享的 msalign 与 feature 指标时参考 `tool:topfd`，各引擎的参数按各自的协议核对。

## 调用哪个脚本

- 加载 `result-analysis` 获取路径，运行 `result-analysis/scripts/metrics_table.py --run-dir <运行组目录>` 汇总本次各样本的比较参照。
- `run_history` 可用时查询本工作区的可比运行。

## 结果怎么解读

- msalign 和 feature 指标定义见 `tool:topfd` 的“指标”段。先查 `deconv_coverage`、`empty_block_ratio` 和下游鉴定，再结合每谱图峰数与 feature 关联。样本类型与采集设置影响基准，单值偏低要结合上下游判断。
- 覆盖低、空块多并伴随峰少或下游鉴定偏低时，先配对核查反卷积，避免反复重跑 tool:toppic 放宽阈值。反卷积正常而鉴定仍低时查搜索协议、FASTA 与 PTM。
- 比较 tool:flashdeconv 与 tool:topfd 时固定样本、FASTA、鉴定口径和其他步骤。核对两边实际质量、电荷、信噪或打分设置。配对证据只支持当前条件下的差异，单跑不足以判断引擎优劣。
- 宽松信噪或零分数阈值可能使覆盖升高、空块减少并保留更多噪声 envelope。阈值效应用同一样本配对验证。FAIMS 改变谱图数和 envelope，依据 mzML 元数据将其与非 FAIMS 分开。
- 默认质量与电荷范围适用常见变性蛋白。native MS、抗体或大型复合物超出上限时，反卷积截断可能降低下游鉴定。核实样本后配对验证上限，具体值由 param-suggester 给出。
- 用户已说明样本就直接用，仍需确认时只问能区分原因的条件。回答前只解释假设，暂缓参数建议。用户不知道时给出条件化结论。

## 失败码含义

指标表的失败与样本不足警告按 `result-analysis` 解释。检查样本可比性和下游证据后再使用标记。
