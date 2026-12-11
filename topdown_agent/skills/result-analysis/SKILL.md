---
name: result-analysis
description: >-
  为已完成的实验给出有证据的解读和比较。当用户点击 Analyze、要求解读、QC、比较、总结或在运行结束后分析时加载。完整分析与收尾默认交付单一自包含 HTML 报告（analysis_report.html），状态、单问或失败解释只在对话里回答。
metadata:
  pack: platform
  card-type: procedure
  index-line: "已完成实验的解读与比较：Analyze、QC、FDR 计数、样本指标与证据"
  last-updated: "2026-11-20"
  sources: "design/L5-skills-scripting.md §4.1、design/L5-design.md §5–6；作业 facts 与分析记录"
  scripts.fdr_count.py.result-params: "--spectrum-col, --score-col, --score-direction, --decoy-col, --decoy-values, --protein-col, --decoy-prefix, --decoy-regex, --peptide-col, --protein-sep, --protein-rule, --accession, --fdr, --no-plus-one, --scope, --sep"
  scripts.compare_results.py.result-params: "--a, --b, --key-col, --protein-col, --mass-col, --mass-tol-da, --pass-col, --threshold"
  scripts.metrics_table.py.result-params: "--run-dir, --metrics"
compatibility: "Python 3.12；fdr_count.py 需要 pandas、numpy"
---

# 实验结果解读

## 何时使用

- 点击已完成节点的 Analyze，或要求分析、QC、比较、汇总已完成的单步、流程、多个实验或 sweep。
- 要求跑完再分析时，等运行到终态，确认哪些步骤或样本复用、失败或被排除。
- 只查进度、确认状态、解释单个指标或简短确认在对话里直接回答，不出报告。运行失败时先定位失败步骤与输入，按可验证证据说明原因。

## 调用哪个脚本

用 `bash` 调脚本，完整参数见 `--help`。

| 做什么 | 调用 | 产出 |
| --- | --- | --- |
| 核对范围与口径 | 先读步骤事实与摘要、日志和上下游证据，按需加载工具知识卡 | 输入计数、运行参数、警告、产物与指标 |
| 目标–诱饵过滤或给定 FDR 下的计数 | 先用平台已有工具（tool:percolator、philosopher 或引擎 q 值列），再用 `scripts/fdr_count.py` 的 `inspect` 和 `count`。仅在均不适用时自写，每个谱图只留得分最优一条并说明口径 | 谱图、肽段与蛋白计数，阈值、诱饵规则与作用范围 |
| 比较两次搜索 | `scripts/compare_results.py`，传对照 A、候选 B、键、蛋白、质量列与 Da 容差；未过滤表另传阈值列和上界 | 五类匹配计数及明细，两侧过滤后蛋白差集 |
| 样本参照；比较同工具多次运行 | `scripts/metrics_table.py --run-dir <运行组目录>`，按需传 `--metrics` | 每步骤的样本宽表、中位数、MAD、稳健 z 和离群标记 |

选相符范围与阈值；比较前核对样本、协议、库、计数层级和归一化。对照用完整 PrSM/PSM 表可确认谱图旧命中，代表行表仅支持聚类结论。

## 结果怎么解读

### 先核实运行与口径

- 证据收集、分析器与交付核对见 `references/evidence-and-reporting.md`。
- 日志里的有效输入、参数回显和处理计数能证明工具处理了什么。零输入、输入不符和只有表头的结果只支持相应的运行事实。成功运行不等于生物学可信。
- 鉴定极少时先核对蛋白库与样品是否匹配。查 `database.header_examples`、`database.records`、`input_spectra.count`，再看实验条件与参数。
- 运行或 facts 的警示须转述给用户，报零也说明影响。称结果“真实”“可靠”前读日志与告警，核实训练不足、回退默认或鉴定率异常。口径矛盾据实说明，标题和建议受证据约束。
- FDR 取 `fdr_filtered` 工具计数（tool:percolator 看 `psm_fdr.target_at_q`，Philosopher 看 `psm`）。核对运行阈值（`psm_fdr.q_threshold` 或 `fdr`）与用户所问阈值，不一致时如实说明，不要把运行阈值下的数当成用户问的阈值下的数。汇报方法与层级。`all_hits` 为全部命中。
- `evalue_cutoff` 为 E 值截断，无百分之一 FDR 保证。Q 值列 `-` 指未估计，非 0 个通过。
- 错误率与诱饵数说明出处。筛选产物无诱饵时注明所用文件与置信度限制，不自拼表格当作筛选结果。
- tool:percolator 与 tool:peptideprophet+Philosopher 差异大时说明方法与原因；样本量小可致前者训练不稳（后者仍可给通过数），必要时用大样本复核。
- 默认只数 `Protein` 列的去重蛋白并写明所用列名。`Mapped Proteins` 是共享肽段的其他映射，不要用 `Mapped Proteins` 替换 `Protein`。如需 `Protein` 与 `Mapped Proteins` 的并集，把两个数并列并注明口径。
- 建库产物里的事实读回执和 facts，不去反推生成规则。按回执标复用步骤或样本，不报重跑。大表按条件查询，不反复分页通读。
- 读过且没有变化的结果表直接复用。同口径计数用一次脚本算完，不追查工具内部实现，用户问或审计需复算时按该任务核对。
- 头条用工具或 facts 权威值（含已核实的零）。自己算出的 TDC q 值或计数与工具不一致时，并列两边数值、方法与口径并说明取舍；原因已知时如实记录后交付，停止无止境的交叉核验。
- 失败或被拒的方案不报数，中途与终答只解释原因。终答列出生效的非默认参数、取值和来源（用户指定、任务要求或分析判断）及改动理由，自算数字若是估计要注明，不只留在中途消息里。

### 比较与归因

- 匹配、覆盖变化与定量对照见“比较结果与定量交付”。
- Philosopher 鉴定表 `Delta Mass` 为观测减计算质量，未做同位素峰校正，引用前须注明；其余表按导出工具定义判读。
- `deconv_coverage` 单值偏低时结合样本、上下游与 `metrics_table.py` 分布判断，可用 `run_history` 查同类运行；跨样本/协议分开解释，参数因果用配对对照。
- 偏离分布时先核样本、采集和协议，只问最能区分原因的一两个问题。回答前只解释假设，暂缓参数建议。回答后重新判断。
- 用户已说明样本就直接用，正常指标直接解读；用户不知道或不关心时给条件化结论并结束追问。
- 真核样本的 `prsm_unmod_ratio` 偏高时核对保守的 PTM 搜索设置，按 `ptm` 卡选择配对验证协议。
- 统计前先读 `references/analysis-environment.md`（含 Python/R 边界与多重检验校正规则）。

### 交付

- 完整分析、端到端收尾或目标结案默认加载 `deliverables`，用 `render_report.py` 渲染或按其约定生成一份自包含 HTML 报告（`analysis_report.html`：叙述、内联 SVG 图与表格）并用 `create_artifact` 登记，不以 Markdown 作最终报告（md 可作中间草稿）；状态查询、单个指标、失败解释与简短确认仍在对话里回答。
- 结论追溯到指标、结果行或文件，区分事实、解释、假设和限制。
- 记录与单文件检查用实有作业 ID、`.run/execution.json` 的 `argv` 与退出码 `observation.exit_code`，不得手写 passed。面向用户用可读名称与相对路径，内部工具名、UUID、库记录与绝对路径仅作核对。
- 从 `channels.nonmissing` 逐通道、逐样本抄整表；另算亦由脚本出整表，逐数核对。正文、图与表统一取同一次计算。
- 中间脚本和中间表写到独立分析目录，不写进客户的原始数据目录。
- 答完即止，只有用户要求时才继续。用户问失败原因时不适用，先核对失败步骤的输入文件是否存在、完整及其关键计数，再定位输入、工具或参数问题。

## 失败码含义

数据错退 1 输出 JSON，用法错退 2（见 `--help`）。`TOO_FEW_SAMPLES` 为警告（少于 3 个有效值省略离群标记）；MAD 为零时稳健 z 未定义。

| 码 | 来自 | 含义 | 下一步 |
| --- | --- | --- | --- |
| `FILE_NOT_FOUND` | `fdr_count.py`、`compare_results.py` | 找不到结果表 | 检查文件路径 |
| `COLUMN_NOT_FOUND` | `fdr_count.py`、`compare_results.py` | 指定列不存在，见 `field` | 核对表头 |
| `NO_DECOYS` | `fdr_count.py` | 估计范围内无诱饵命中 | 核对是否搜索诱饵以及诱饵规则 |
| `UNSUPPORTED_FORMAT` | `fdr_count.py`、`compare_results.py` | 表无法读取或分数、质量、阈值列数值非法 | 核对表格式、分隔符与列的数值 |
| `KEY_NOT_UNIQUE` | `compare_results.py` | 同一结果表中键重复 | 明确每个键的代表行 |
| `EMPTY_TABLE` | `compare_results.py` | 表缺少可用数据行 | 核对导出表 |
| `NO_FACTS_FOUND` | `metrics_table.py` | 运行组没有可读的步骤 facts | 确认运行组与步骤已完成 |
| `FACTS_SCHEMA_UNKNOWN` | `metrics_table.py` | facts 结构不可读或版本不支持 | 使用本平台生成的 `schema: 2` 记录 |
| `OUT_PATH_OUTSIDE_WORKSPACE` | `fdr_count.py`、`compare_results.py`、`metrics_table.py` | 输出路径越界（含 `--json` 和 `--psm-out`） | 使用工作区相对路径或 `/tmp` |
| `OUTPUT_WRITE_FAILED` | `fdr_count.py`、`compare_results.py`、`metrics_table.py` | 无法写入输出文件 | 检查目标与父目录 |
