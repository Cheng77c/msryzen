---
name: autosearch
description: >-
  AutoSearch 的闭环 SOP：六阶段是什么、怎么启动与监控、什么时候纠偏、什么时候中止、
  终态报告怎么读、结果口径（confirmation_runs>1 时 PFM 是均值±std）、向用户汇报的措辞纪律。
  当用户说 AutoSearch / 自动调参 / 自动优化参数 / "跑一晚上把参数调到最好"，或上下文里出现
  `## 进行中的 AutoSearch` 块、要你解读某次 AutoSearch 的进度或结局时读此 skill。
allowed-tools: [start_autosearch, inspect_autosearch, control_autosearch, manage_autosearch, edit_workflow, run_workflow, uniprot_search, list_directory]
metadata:
  pack: topdown
  card-type: knowledge
  index-line: "AutoSearch 自动调参闭环：六阶段、启动与监控、纠偏中止、终态报告与汇报口径"
  tool: "autosearch"
  last-updated: "2026-11-22"
  sources: "design/L5-skills-scripting.md §4.5; topdown_agent/agent/tools/sweep.py"
---

# AutoSearch：六阶段闭环

## 何时使用

- AutoSearch 是独立后台闭环（**Gap → Hypothesize → Design → Acquire → Execute → Reflect**），在固定 1% target-decoy FDR 下最大化 proteoform 数（PFM 是「@1% FDR 的真计数」，非 EVALUE），关闭对话也继续；模型读诊断与提候选，Acquire/Reflect 由同批谱图配对统计判定。
- **适用**：自动调参、优化参数或提升 1% FDR 下 PFM；或上下文出现 `## 进行中的 AutoSearch` 块需跟进进度、纠偏、控制或解读终态报告。
- **不适用**：固定参数搜索或格式转换（用工作流）；普通运行结果解读或质量诊断（用 `result-analysis`/`ms-parameter-diagnosis`）；bottom-up 搜索或差异分析。

## 调用哪个脚本

本卡无自属脚本，通过以下平台工具驱动运行，启动前先用工作流与 UniProt 工具检查输入：

|动作|调用|时机与核心参数|
|---|---|---|
|原始谱图转码|`edit_workflow` + `run_workflow`（`tool:msconvert`）|含 `.raw`/`.d`/`.wiff` 时必须先转为 `.mzML`；前置条件优先 `wait=True`，否则唤醒后核验 `.mzML` 存在且非空|
|准备 FASTA 库|`uniprot_search` / `list_directory`|未给 FASTA 先查工作区 `.fasta`/`.fa`；缺库且物种明确下 reviewed Swiss-Prot（`reviewed:true`，人源 `organism_id:9606`、大肠杆菌 `83333`、酵母 `559292`、小鼠 `10090`）并说明来源与条目数；物种不明先转 `.mzML` 再请用户上传|
|启动运行|`start_autosearch`|`dataset_path` 给 `*_ms2.msalign` 调 tool:toppic；`mzml_path` 给 `.mzML` 调 tool:topfd/联合（只给 mzML 默认联合）；`fasta_path` 必填。多数据集按 FIFO 排队不耗墙钟；给总时长按份分配并带 `budget_from_user=True`（如 24h 三份设 `max_wall_clock_hours=8, budget_from_user=True`）。预算：用户给了时长就按用户的，没给按完成基线加至少两轮、当天交付设，一般不超过 6 小时|
|查询进度/报告|`inspect_autosearch`|只读。`view='status'` 查进度；`view='report'` 在 COMPLETED/ABORTED 后首选拉取；`view='list'` 列运行；`view='scratch'` 看反思；`view='trace'`（`kind='cycles'/'cycle'/'hypothesis'/'log'`）传 `ref` 下钻|
|运行控制|`control_autosearch`|`action='pause'` 下轮暂停；`'resume'`（可选 `max_cycles`）续跑；`'abort'` 不可恢复中止；`'finish'` 结束探索并做留出验证；`'steer'` 传 `directive` 纠偏（非阻塞，下轮生效并说明理由）|
|清理记录|`manage_autosearch`|`action='delete'` 软删运行记录（软删，产物保留；删除会经审批确认）|

- **监控规则**：**绝不轮询空转**，拿到 `run_id` 即交还控制；靠 `## 进行中的 AutoSearch` 块与 `allowed_actions` 感知后续。预算仅上限；已结束运行不能延长，需更多探索须另起一次。依赖未完运行不登记 placeholder，唤醒后再完整登记。
- **中止判断**：`comparability_uncertain=true`（FDR 异常）持续或明显跑偏无法挽救时用 `abort`，并讲明白暂停可恢复、中止不可恢复。

## 结果怎么解读

### 报告摘要 `summary` 与通用口径

- 终态首选 `inspect_autosearch(view='report')`，回执内建 `summary`：`decision`（`tuned`/`default`/`unverified`/`none`）、`final_full_pfm`、`heldout`（`baseline`/`incumbent`/`paired`/`resolvable`）、`comparable_to_full`、`caveats`。
- `comparable_to_full` 为 `true` 仅表示 `decision` 为 `tuned`/`default`、已有全量 `final_full_pfm` 且未标 `comparability_uncertain`，可作全量比较；`false` 不可直比。
- 默认留出验证：在一半谱图选参，过程计数约全量一半；holdout 下 `goal` 阈值作用在选参半区，填 `goal_value` 须按选参半区规模估计。有不同候选才在另一半配对，赢了采纳（`tuned`），否则保留默认（`default`）。
- 停在 `depth_gate` 属保护而非失败；tool:topfd 伴随同位素错配上升标 `suspect_gain` 勿当确定改进；`confirmation_runs > 1` 时 PFM 为均值±std（`pfm_std`），勿与单跑全量直比；报增益须注明同为 1% FDR。

### 结果目录读法

读某次运行的 `results.json`（或报告里 results）汇总结论时，字段含义与顺序如下：

- `decision`（在 `verification` 下）：先读它。`tuned` 表示采纳调参后配置，`default` 表示保留默认参数（`reason` 写明原因），`unverified` 表示未及验证仍保留默认，`none` 表示没有基线。汇总多个运行时先按它分组计数，再谈数字。
- `final_full_pfm`（在 `verification` 下，顶层 `final.pfm` 同值）：采纳配置在全量谱图上的 PFM。汇总表里「最终结果」一列取它；`decision` 为 `default` 时它就是默认参数的全量计数，但出现 `final_skipped` 时（含 `default` 而墙钟不足的情形）没有全量这一列，不要自行拿别的列顶替。
- `baseline_heldout` / `incumbent_heldout`：默认与调参最优配置在留出半区上的 PFM，两者在同一半区同批谱图配对比较（`heldout_paired`、`heldout_resolvable`）。
- `baseline_selection` / `incumbent_selection`：默认与最优配置在选参半区上的 PFM。*_selection 与 best_metric_values 属选参半区，不是结果，不得写成「优化后结果」或「默认 vs 优化」对照，也不得与全量同列比大小。
- `unverified` 与 `none` 不跑全量，没有 `final_full_pfm` 这一列（`unverified` 仅 `final_skipped`，顶层 `final` 为空）：汇报必须如实写明「未验证（原因见 reason）」或「无基线」，参数仍为默认，不得把选参半区的提升写成结论。
- 没有留出配对时没有可比的调参收益，如实说明。`default` 且没有不同的入选候选时保留默认是确定的结论，无需留出配对，不称验证未完成；有不同入选候选且留出配对完成时按配对证据与 `decision` 汇报；`verification` 为空、验证失败或配对不全时，说明验证未完成及原因。
- `finalized` 只表示终态结果已就绪，不代表验证成功。未到终态可用 `finish` 收尾（暂停时先恢复）；终态不能补做，需验证可另起运行。
- `decision` 为 `tuned` 时 results 里没有默认配置的全量计数；做全量层面的默认对照须另跑一次默认配置全量搜索，留出配对只能说明调参有没有收益。
- `validation=none` 时各 selection 计数统计在全部谱图上，而非选参半区；顶层 `final` 的 `status` 不为 ok 时 `final.pfm` 为空，不要拿别的列补。
- **只读本次运行真实产物并核对 `adopted_config`**：汇总前确认读本次 `outputs_dir` 终态产物与存在的 `result_tsv`（`final.result_tsv`、`verification.final_full_result_tsv`、`verification.default_full_result_tsv`），不用硬编码旧目录或旧计数；比较时标明分割与过滤口径（`selection`、`heldout`、`full`），禁混用。仅当用户问参数或对比时依 `adopted_config` 与默认配置做自然语言对照（不堆砌配置表）；`decision` 为 `default` 时写明仍保留默认值且最终采纳等同默认配置，不把未采纳选参最优值写成已采纳配置。

### 低深度 / 单细胞数据集 SOP

常规数据保持默认留出验证与深度门；仅停在 `depth_gate` 或明确属单细胞/超微量输入（如毛细管电泳–单细胞自上而下蛋白质组数据）时使用：

- 默认 `validation="holdout"` 50/50 拆谱，留出半区要求 McNemar `p_gain <= 0.10`（`ADOPT_HELDOUT_P`，至少 `+4/-0`），仅降 `depth_gate` 仍难通过。
- 启用 `validation="none"`, `depth_gate=0` 前须说明过拟合风险：不拆留出半区，低基线（`< 20` PFM）门槛降至 `p_gain <= 0.50`（`low_depth_exploratory=true`），可能含噪声；有 `.mzML` 优先 `mode="joint"` 调 tool:topfd 低信噪比旋钮（`ms_one_sn_ratio`、`ms_two_sn_ratio`、`ecscore_cutoff`、`env_cnn_cutoff`、`precursor_window`）。
- 多针平行重复时仅在 1 针探索 `depth_gate=0, validation="none"`，固定参数后在其余针独立验证；全库诱饵压制极低计数时改用子蛋白组 FASTA。

- v2 `program`：`param_tuning/ptm_discovery/truncation_profiling/sav_mutation/deep_characterization`（`variant_table_path`）；证据查 `evidence`/`world_state`。

### 对用户措辞

- 汇报与配置确认只用自然语言，不露工具名、`run_id`、`allowed_actions` 或 `max_cycles=2` 类参数表；仅在用户主动问参数怎么设时点名参数、给数值并完整列出 schema 中的全部字段。

## 失败码含义

本卡无自属脚本，失败码来自 AutoSearch 平台工具回执：

### 平台动作

|码|含义|下一步|
|---|---|---|
|`INPUT_NEEDS_CONVERSION`|`start_autosearch` 收到 `.raw`/`.d`/`.wiff` 等原始谱图|先 `edit_workflow` + `run_workflow`（`tool:msconvert`, `wait=True`）转 `.mzML`；`tool:toppic` 再传 `dataset_path`（`.msalign`）或改 `mzml_path`|
|`FASTA_PATH_NOT_FASTA`|`fasta_path` 为空、非 FASTA 后缀或无 `>` 头|查工作区库或 `uniprot_search` 下 reviewed Swiss-Prot FASTA（物种不明先转 `.mzML` 再请用户上传）|
|`BUDGET_TOO_SHORT`|预算短于历史基线加一轮耗时且未设 `budget_from_user=True`|按建议最小 `max_wall_clock_hours` 提高预算，或仅在用户限定时长时设 `budget_from_user=True`|
|`SAMPLES_UNCONFIRMED`|引用了待确认样本清单中的样本|让用户在样本清单界面确认后再启动|
|`INPUT_REFUSED`|`fixed_params` 含受保护或不可读路径|改用当前工作区内可读文件|
|`RUN_ALREADY_ENDED`|对已结束（COMPLETED/ABORTED）的 run 调 `pause`/`abort`/`finish`|用 `inspect_autosearch(view='report')` 读终态；需更多探索另起运行|
|`NOT_FOUND`|`run_id` 或 `hypothesis_id` 不存在|用 `inspect_autosearch(view='list')` 或 `view='report'` 查有效 ID|
|`INVALID_ARGUMENT`|参数校验或状态流转不合法（如模式与后缀不符、对非暂停态调 `resume`）|核对模式、字段名与后缀，或先查 run 状态|
