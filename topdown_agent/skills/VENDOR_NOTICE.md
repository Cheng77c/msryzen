# 第三方 skill 来源与改动记录

本目录下的 skill 分两类：项目自有（`tool:toppic` / `tool:topfd` / `tool:flashdeconv` /
`tool:mspathfindert` / `ptm` / `result-analysis`），以及从上游 vendor 进来的。
后者逐一列在下面，含许可证、取用版本、以及**我们做了哪些修改**。

每个 vendored skill 目录内保留一份上游 `LICENSE`。

下表登记 frontmatter 中相对上游变更的 `metadata` 键。`tests/runtime/test_skills_spec.py`
逐卡核对上游通用条目和本卡条目，两者共同覆盖该卡相对上游变更的键。

| 上游或卡名 | 键 | 改动 |
|---|---|---|
| GPTomics/bioSkills | `index-line` | 新增：一句用途，供「Available Skills」索引使用 |
| GPTomics/bioSkills | `pack` | 新增：索引中的分组，取 `bottomup` |
| GPTomics/bioSkills | `tool-type` | 由顶层 `tool_type` 移入 `metadata`（Agent Skills 规范只允许六个顶层键），取值不变 |
| GPTomics/bioSkills | `primary-tool` | 由顶层 `primary_tool` 移入 `metadata`，理由同上，取值不变 |
| K-Dense-AI/scientific-agent-skills | `index-line` | 新增：同上 |
| K-Dense-AI/scientific-agent-skills | `pack` | 新增：索引中的分组，取 `stats` |
| statistical-analysis | `card-type` | 新增：`vendored`，启用脚本入口检查 |
| statistical-analysis | `scripts.check_assumptions.py.result-params` | 新增：声明输入表、列名和显著性水平 |
| statistical-power | `card-type` | 新增：`vendored`，启用脚本入口检查 |
| statistical-power | `scripts.power.py.result-params` | 新增：声明检验、效应量、显著性水平、组数、目标功效和样本量 |
| bio-proteomics-differential-abundance | `card-type` | 新增：`vendored`，启用脚本入口检查 |
| bio-proteomics-differential-abundance | `scripts.differential_abundance.py.result-params` | 新增：声明矩阵、分组列和最小观测数 |
| bio-proteomics-differential-abundance | `scripts.limma_analysis.R.result-params` | 新增：声明矩阵、分组列和最小观测数 |

顶层 `compatibility` 登记了 bioSkills 九张卡的运行依赖。差异分析卡补记 limma
稳健拟合所需的 statmod，`statistical-analysis` 补记假设检查入口所需的 Python 包。

---

## GPTomics/bioSkills

- 来源：https://github.com/GPTomics/bioSkills
- 许可证：**MIT**（Copyright (c) 2026 GPTomics）
- 取用版本：`d91ed3d`（2026-08-15）
- 上游状态：**已归档**。README 声明结构仍然有效、鼓励 fork 自行维护。
  MIT 授权不受归档影响，但上游不再修 bug —— 本目录内的副本由本项目维护。

取用：`proteomics/` 全部 9 份。

未取用的部分及原因：

- `data-visualization/`（volcano / heatmaps / sequence-logos 等）、
  `differential-expression/de-results`、`pathway-analysis/`、
  `workflows/proteomics-pipeline` —— 示例脚本依赖 DESeq2 / EnhancedVolcano /
  ComplexHeatmap / ggseqlogo / ggplot2 等 R 与 Bioconductor 包，本部署的 R 环境
  只有 `limma`（实测 33 个包，连 ggplot2 都没有），照搬进来是跑不了的死路。
  可视化改用下面 K-Dense 的 `scientific-visualization`（matplotlib/seaborn 栈）。
- `expression-matrix/normalization` —— **一度取用后撤除**。它讲的是 RNA-seq
  count matrix 的归一化（TMM / RLE / TPM / FPKM / VST / 单细胞 scran），
  与蛋白组的归一化是两回事；留着会诱导 agent 对质谱数据套 TPM/DESeq2 的思路。
  当初选它的理由是「Python 依赖全部满足」——**只核了依赖没核领域**，
  这是筛选标准里的漏洞，记在这里以免重犯。

修改：

1. **目录名改为 frontmatter 的 `name`**（如 `proteomics/differential-abundance`
   → `bio-proteomics-differential-abundance`）。本项目 loader 要求二者一致，
   原样拷入会被全部拒收。
2. **`examples/` 改名 `scripts/`**。本项目只发现 `scripts/` / `references/` /
   `assets/` 三个资源目录（Agent Skills 规范），放在 `examples/` 里的脚本
   路径不会被暴露给 LLM。
3. DEqMS / proDA / msqrob2 / MSstats 均未安装——
   **推理可移植，R 工具调用不可**；Python 示例脚本是可直接运行的那一半。
4. `bio-proteomics-differential-abundance`：上游把火山图与富集分析路由到
   `data-visualization/` 与 `pathway-analysis/go-enrichment`，这两份都没有取用，
   路由指向不存在的 skill。改为指向 `scientific-visualization`，并在 SKILL.md 补一节
   「Functional enrichment」：离线、用工作区提供的注释文件做过表达分析，背景取本次
   检测到的全部蛋白。
5. **上游每份自带的 `usage-guide.md` 移到 `references/usage-guide.md`**，内容未改。
   放在 skill 根目录时它不属于任何资源目录，模型看不到；移入后随其他参考文件
   一起列出，按需读取。
6. `bio-proteomics-differential-abundance` 为 `differential_abundance.py` 和 `limma_analysis.R`
   增加矩阵命令行入口、BH 校正检查和 TSV 输出。limma 与最小倍数检验的示例移至
   `references/deqms-proda-workflows.md`。

## K-Dense-AI/scientific-agent-skills

- 来源：https://github.com/K-Dense-AI/scientific-agent-skills
- 许可证：仓库 **MIT**（Copyright © K-Dense Inc. 2025）。
  **例外：`statsmodels` 一份的 frontmatter 声明 `BSD-3-Clause`**，需保留其版权声明。
- 取用版本：`1e5eeff`（2026-09-02）

取用：`scientific-visualization` / `statistical-analysis` / `statistical-power` /
`statsmodels`。这四份不涉领域，是统计方法学、功效规划、建模诊断与出版级作图，
BU 与 TD 两个面板都用得上。

未取用：`pathway-enrichment` —— **一度取用后撤除**。功能富集本身对蛋白组是
相关的，但这一份的语境是基因表达（PyDESeq2 / Scanpy / CRISPR 筛选，实测质谱
相关词仅 3 次、RNA-seq 相关词 11 次），且依赖 Enrichr / g:Profiler / MSigDB
联网下载，断网沙箱里还需预先备好本地 GMT。本项目的取舍是只引入质谱本行的
领域 skill；将来若要做富集，宜按蛋白组语境自写，而不是套用基因表达的那套。

修改：

1. **裁掉每份尾部的 `## Citing Scientific Agent Skills` 段（各 17 行）**。
   该段指示 agent 把论文写进用户成果的引用列表、并联网 fetch arXiv 记录：
   前者对本产品的用户不适用，后者在默认断网的沙箱里是一条做不到的指令。
   MIT 不以引用为许可条件，删除合规；出处与论文引用改记在本文件（见下），
   供人查阅而不是当作给 agent 的行为指令。
2. `statistical-analysis` 新增 `check_assumptions.py`，调用原有假设检查函数。
   `assumption_checks.py` 把 Matplotlib 初始化移到绘图路径，表格检查保持技能目录只读。
   假设检查、检验、贝叶斯分析和功效分析的长示例分别移至
   `references/assumptions_and_diagnostics.md`、`references/test_selection_guide.md`、
   `references/bayesian_statistics.md` 和 `references/effect_sizes_and_power.md`。
3. `statistical-power` 的 `power.py` 新增 `solve` 命令。闭式求解和模拟的长示例分别移至
   `references/closed_form_recipes.md` 和 `references/simulation_based_power.md`。

若本项目的成果实质用到了这批 skill，学术引用为：

> Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. (2026).
> Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents.
> arXiv:2609.00065. https://doi.org/10.48550/arXiv.2609.00065

---

## 依赖现状（决定哪些能真跑）

沙箱内 Python 3.12 已预装：pandas / numpy / scipy / statsmodels / scikit-learn /
seaborn / matplotlib / plotly / pyteomics / pyopenms / networkx。
R 只有 `limma`。

- bioSkills 的 9 份：Python 示例脚本依赖全部满足，已在沙箱内**离线实跑通过**。
- K-Dense 的 `statistical-analysis` / `statistical-power` 用到 `pingouin`，
  `bio-proteomics-spectral-libraries` 的正文用到 `koinapy`（需连 Koina 在线服务，
  断网时不可用）。两者已装入系统环境。
- `statistical-analysis` 有一段贝叶斯内容需要 `pymc` + `arviz`，**装不了**：
  它们要求 numpy ≥ 2，而 `tool:easypqp`（本项目在用的 tool spec）把 numpy 钉死在
  1.26.4。实测 numpy 2.3.5 下 scipy / pyopenms / pandas / sklearn 的 C 扩展
  都还能 import，所以拦路的不是 ABI 而是 tool:easypqp 这条硬约束。

## 收录判据

只收**质谱蛋白组学本行**的领域 skill，加上领域中立的统计与作图方法学。
判断一份该不该收，问的是「**它解决的问题在本项目里存不存在**」：
RNA-seq 归一化不存在（我们没有 count matrix）；基因语境的富集分析也不按
它那套做。依赖是否满足只是必要条件，不是充分条件。
