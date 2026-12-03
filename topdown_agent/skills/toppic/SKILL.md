---
name: toppic
description: >-
  解读 TopPIC 鉴定指标，核对 PrSM、蛋白形式和蛋白的计数口径与样本共有数，并检查上游反卷积和搜索协议能否解释结果差异。
metadata:
  pack: topdown
  card-type: knowledge
  index-line: "TopPIC 的 PrSM、蛋白形式及蛋白计数，关联 TopFD 与搜索协议"
  tool: "toppic"
  sources: "topdown_agent/analysis/prsm.py、proteoform.py；TopPIC 结果表与参数前言"
  last-updated: "2026-11-20"
  scripts.count_proteoforms.py.result-params: "--tables"
compatibility: "Python 3.12"
---

# TopPIC 知识卡

## 何时使用

- 解读 TopPIC 鉴定数、样本间共有数或搜索协议差异。
- 针对鉴定偏低同时核对上游 TopFD 等反卷积步骤。其他搜索引擎的计分与文件口径查对应知识卡。

## 调用哪个脚本

| 做什么 | 调用 | 产出 |
| --- | --- | --- |
| 核查蛋白形式、蛋白数和样本共有数 | `scripts/count_proteoforms.py --tables <各样本的 *_toppic_proteoform_single.tsv>` | 各样本计数、蛋白形式与蛋白两层共有数 |
| 建立本次样本参照 | 加载 `result-analysis` 获取路径，运行 `result-analysis/scripts/metrics_table.py --run-dir <运行组目录>` | 按步骤汇总的样本指标 |
| 查工作区历史 | `run_history` 可用时查询协议和样本类型相近的运行 | 当前工作区的比较对象 |

## 结果怎么解读

### 计数与阈值

- `identifications.count` 对应 PrSM 表的谱图匹配，`proteoforms.count` 对应蛋白形式表的行数，`proteoforms.proteins` 对应去重的蛋白登录号。按用户所问的层级报数。
- Q 值列均为 `-` 时脚本给出 `evalue_cutoff`。这是 E 值截断，无 1% FDR 保证。占位符表示未估计 Q 值，不能解读为 0 个通过。直接数 E 值结果表的行，跳过两列 Q 值。其他情况脚本给出 `as_exported`，阈值及是否为 `fdr_filtered` 以 facts 和导出前言为准。
- 跨样本蛋白形式按 `(Protein accession, Proteoform)` 比较，蛋白按 accession 比较。各文件的 `Proteoform ID` 只在文件内有效。单样本蛋白形式用行数，共有数用交集。

### 指标

- `prsm_pass_count` 是按参数前言中的类型和上界通过谱图层 E 值或 Q 值截断的目标 PrSM 数。比较时同时报该值、FASTA 蛋白库大小及 `prsm_per_kdb_protein`（每千库蛋白的 PrSM 数）。
- `proteoform_pass_count` 在 PrSM 表用通过谱图层和蛋白形式层阈值的 `Proteoform ID` 去重，在蛋白形式表用通过阈值的目标数据行数。
- `protein_pass_count` 按通过谱图层阈值的目标 PrSM 的登录号去重。对比覆盖率时用该计数除以 FASTA 蛋白数。
- `proteoform_per_prsm_ratio` 取同一张 PrSM 表同一筛选口径的蛋白形式数／PrSM 数。倒数是每个蛋白形式匹配到的谱图数，用来解释谱图冗余。
- `avg_proteoforms_per_protein` 用蛋白形式表通过行数除以去重的通过登录号数。N 端切割也可产生多个形式，搜索空间和这一比例都需结合证据才能解释 PTM 多样性。
- `prsm_evalue_summary` 给通过的 PrSM 的 E 值分位数（p5/p25/p50/p75/p95）。可用来判断是否还有调整阈值的空间，实际影响需配对运行验证。
- `prsm_unmod_ratio` 与 `proteoform_unmod_ratio` 是通过行里 `# Unexpected modifications` 为 0 的比例，例如被计为意外修饰的 N 端乙酰化不在分子里。对应 `*_multi_mod_ratio` 的分子是至少两处意外修饰的通过行，`-s 1` 下恒为零。只在同等 `-s` 与 PTM 协议下比较。
- `precursor_correction_mean_ppm` 与 `precursor_correction_std_ppm` 对通过的 PrSM 计算 `(Adjusted precursor mass - Precursor mass) / Precursor mass * 1e6` 后取均值与样本标准差。正值代表向上修正，标准差至少需要两条。

### 诊断与协议

- 单凭单样本 `prsm_pass_count` 偏低，不判失败也不放宽 cutoff。先比较 `prsm_per_kdb_protein`、库大小和上游指标。若 `deconv_coverage` 偏低且 `empty_block_ratio` 偏高，优先在反卷积侧验证。上游正常时核对 FASTA 物种与样本、库规模与是否 reviewed、质量容差、`-s` 和可变修饰设置。
- 用户已说明样本或库就沿用。仍需确认时只问最能区分原因的条件，回答前只解释假设，暂缓参数建议。用户不知道时按不同样本或库条件给结论。
- 前体修正均值在多个样本同向偏离零时核查仪器质量校准。标准差大伴随低鉴定时核对共隔离与单同位素质量选择。约 5 ppm 的偏移或离散度可作为核查线索，并结合本次样本和采集规格复核。
- 鉴定量正常而未修饰比例偏高时，先看保守的 `-s` 与可变修饰搜索空间。扩大 PTM 搜索空间用成对分支，说明运行时间和解释歧义，具体参数值由 param-suggester 根据样本给出。
- 阈值、质量容差、`-s` 或允许的形式改变后，历史基线不再直接可比，只看同一运行的指标关系或在相同样本上配对重跑。参数因果和 `lookup_table` 的效果均用配对运行验证。
- 需要独立 FDR 验证时可用 E 值筛选后在外部按阈值逐级评估经验 FDR，例如使用跨物种对照。避开 EVALUE 模式下的内置 reversed-decoy FDR，目标与诱饵质量可能在同一前体窗口内竞争并压低通过数。

## 失败码含义

| 码 | 来自 | 含义 | 下一步 |
| --- | --- | --- | --- |
| `FILE_NOT_FOUND` | `count_proteoforms.py` | 找不到蛋白形式结果表 | 检查导出路径 |
| `HEADER_NOT_FOUND` | `count_proteoforms.py` | 缺少可读的 TopPIC 表头 | 核对以 `Data file name` 开头的一行及蛋白列 |
| `EMPTY_TABLE` | `count_proteoforms.py` | 没有完整的蛋白形式数据行 | 核对导出数据与筛选口径 |

样本指标表的失败参照 `result-analysis`。
