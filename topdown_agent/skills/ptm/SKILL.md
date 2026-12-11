---
name: ptm
description: >-
  PTM 协议选型规则、场景关键词→scenario 的分派表与优先级、mass shift(Δmass)解读纪律、跨工具关联。
  当用户问翻译后修饰、质量偏移含义（"+80 是什么"）、tool:toppic 协议(num_shift/fixed_mod)怎么配，
  或样本涉及组蛋白 / 磷酸化 / 抗体 native MS / 疾病样本等 PTM 场景时读此 skill。
allowed-tools: [ptm_lookup]
metadata:
  pack: topdown
  card-type: knowledge
  index-line: "Top-down PTM 协议选型、场景关键词到 scenario 的分派、质量偏移（Δmass）解读、tool:toppic 协议配置"
  tool: "ptm"
  last-updated: "2026-11-22"
  sources: "topdown_agent/skills/ptm/dictionary.json; topdown_agent/runtime/ptm_loader.py; tool:toppic 用户手册与领域文献共识"
---

# PTM 知识卡

## 何时使用

- 适用：用户询问翻译后修饰、Δmass 含义（如 `+80` 是什么）或 tool:toppic 协议（`num_shift`、`fixed_mod`、`variable_ptm_*`）怎么配；样本涉及组蛋白、磷酸化、抗体 native MS 或疾病等 PTM 场景；结果出现偏高未修饰比例或高频意外质量偏移。
- 不适用：Bottom-up 富集位点定量请加载 `bio-proteomics-ptm-analysis`；无特殊 PTM 需求的管线选择先看 `pipeline-routing`。

## 调用哪个脚本

本卡无独立脚本，确定性字典反查与协议推荐调用平台工具 `ptm_lookup`：

| 做什么 | 调用 | 产出 |
| --- | --- | --- |
| 按场景获取 tool:toppic PTM 协议 | `ptm_lookup(op='protocol', scenario=…, output_path=…)` | 推荐参数、`variable_ptm_file_content`（传 `output_path` 可直接落盘修饰表）与 caveats |
| 按 Δmass 反查候选 PTM | `ptm_lookup(op='by_mass', delta_mass=…, tolerance_ppm=5, residue=?, n_term=?)` | 按 ppm 排序的候选列表与 `ambiguity_with` 歧义提示 |

## 结果怎么解读

### 场景识别与协议推荐

结构化字典 `dictionary.json` 收录 17 条 top-down 主流 PTM 及歧义对，覆盖 6 个 `scenario`（新兴修饰如 lactyl / succinyl / SUMO / citrullination 等不在 v1 字典内）。**前置触发**：用户消息命中下表关键词且场景明确时直接调 `ptm_lookup(op='protocol', scenario=…)`；未声明场景先追问，FASTA 仅含 histone 或抗体序列时主动建议对应 scenario：

| scenario 参数 | 触发关键词（中/英，部分匹配即可） |
| --- | --- |
| `histone` | histone / 组蛋白 / H3 / H4 / H2A / H2B |
| `phospho` | phospho / 磷酸化 / phosphoproteomics / 磷蛋白 / STY 修饰 |
| `antibody_biopharma` | antibody / 抗体 / mAb / biopharma / 生物制药 / native MS |
| `bacteria_archaea_standard` | bacteria / 细菌 / archaea / 古菌 / 微生物 standard proteome |
| `eukaryote_standard` | eukaryote / 真核 / yeast / human standard / mammalian standard proteome |
| `disease_state` | disease state / 疾病 / 癌症 / cancer / 神经退行 / Alzheimer / 病理样本 |

- **多关键词命中时，scenario 优先级**：`histone > phospho > antibody_biopharma > disease_state > eukaryote_standard > bacteria_archaea_standard`（更具体的协议覆盖更通用的）。
- 调用时传 `output_path` 可直接把五字段修饰表物化到工作区文件并赋给 `variable_ptm_file_name`；仅查看 `variable_ptm_file_content` 时也须写入文件后传路径，不要把文本内容直接当路径传入。

### 质量偏移解读与字段关联

- **后置触发与反查纪律（强制）**：用户问“+X Da 是什么”、贴出 `unexpected_modification_mass` 或某质量偏移高频出现时，必调 `ptm_lookup(op='by_mass', …)`，不要靠记忆回答。未确认残基或场景时**不要给单一 PTM 断言**；多候选时并列展示并**强制声明歧义**（`ambiguity_with`）。
- `ptm_lookup(op='by_mass')` 只是质量匹配假设，**不是 ID 证据**；真证据在 tool:toppic 的 E-value 与残基定位（`unexpected_modification_position`）。
- 常见同质量歧义：
  - `+42`：K-acetyl（+42.0106）与 K-trimethyl（+42.0470）差 0.036 Da，质量精度 < 10 ppm 才可区分；N 端乙酰化与 K 位点也同质量。
  - `+80`：Y 残基上 sulfation（+79.9568）与 phospho（+79.9663）差 0.0095 Da（< 1 ppm 才可分），常规精度下 mass 不可分，须靠生物学上下文剪枝。
  - `+14`：K-methyl 与 R-methyl 同质量（也可能是亚硝化等产物），残基定位是区分依据；`+0.984` 为 N/Q deamidation 与 R citrullination 同质量，同样按残基区分。
- `prsm_unmod_ratio` / `proteoform_unmod_ratio` 在真核样本中偏高（或 `avg_proteoforms_per_protein` 偏低）时，怀疑当前用了 `-s 1` + 无 `var_ptm` 的保守协议屏蔽了 PTM 复杂度，可用 `ptm_lookup(op='protocol', …)` 做协议层 paired rerun 对照。
- 细菌样本出现大量 unexpected shift 常源于多样 N 端 fMet 切割形式（保留 fMet / 切 Met / 信号肽切割等），不等同于高 PTM 多样性。

### 跨工具关联与协议约束

- **先看 tool:topfd `mz_error`**：反卷积质量精度偏低（`mz_error` p95 > 10 ppm）时，`unexpected_modification_mass` 会发生 ±0.05 Da 漂移，acetyl / trimethyl 无法区分；先解决反卷积质量精度再做 PTM 假设。
- **搜索空间与上游联动**：从 `-s 1` 切到 `-s 2 + variable_ptm` 后可成对检查上游 tool:topfd 信噪设置（如适当放宽 `ms_two_sn_ratio`）以评估弱信号进入下游的影响。
- **`num_shift >= 1` 时必须保留 tool:topfd feature 输入**：设 `no_topfd_feature=true` 存在崩溃风险。
- **`variable_ptm_num` 上界**：tool:toppic 默认 3，各 scenario 推荐 1–6（histone 最多 6）；可变修饰越多，运行时间、解释歧义与 E-value 显著性门槛越高，须配对验证收益。
- **`mass_error_tolerance`**：按场景收紧，避免同质量候选爆炸：`phospho` ≤5 ppm（`antibody_biopharma` 区分 deamidation 与 citrullination 须 < 5 ppm），`histone` 5–10 ppm。
- **`fixed_mod` 与前处理协议绑定**：标准还原烷基化样本用 `fixed_mod=C57`；histone（通常不还原烷基化）、抗体 native MS（须保留二硫键）及 non-reducing 样本用 `fixed_mod=None`；用户手动覆盖 `fixed_mod`（例如手动加 `C57`）时，先反问样本前处理协议。
- **反模式**：盲开全量 `variable_ptm` 会令搜索空间爆炸、耗尽 `num_shift` 配额，应按 scenario 裁剪；仅凭质量匹配候选修改 FASTA 或写论文结论属于过度解读。
