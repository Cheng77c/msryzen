---
name: topdown-intact-mass-isoforms
description: "Quantify known proteins' isoforms and modified forms in top-down MS1 data: isoform ratios (paralogs or splice variants that switch between conditions), modification fraction per protein (e.g. phosphorylation), and how to establish identity by accurate intact mass plus known processing. First choice: targeted extracted ion chromatogram (EIC) quantification from the mzML (targeted_eic.py; targets come from this data's own MS/MS identifications, or are enumerated as processing/PTM forms from a FASTA) -- it measures low-abundance forms that whole-run feature detection misses. Secondary: matching deconvolved feature tables (proteoform_match.py). 已知蛋白的同工型/修饰形式定量：同工型比例、修饰占比、按精确质量+已知加工定身份；首选靶向 EIC（目标取自本批数据的 MS/MS 鉴定或按 FASTA 枚举），特征表匹配作补充。"
compatibility: "targeted_eic.py 需要 numpy、pyteomics/pyopenms（标准分析环境已含）；proteoform_match.py 仅需 Python 标准库。"
metadata:
  pack: topdown
  card-type: procedure
  index-line: "top-down MS1（mzML）已知蛋白同工型与修饰占比定量：首选靶向 EIC（targeted_eic.py），不必整批特征检测；特征表匹配补充"
  tool-type: "script"
  primary-tool: "targeted_eic.py"
  scripts.targeted_eic.py.result-params: "--ppm, --charges, --isotopes, --rt-window, --min-pattern, --min-scans, --charge-select, --max-phospho, --max-oxidation"
  scripts.targeted_eic.py.context-dependent: "--genes"
  scripts.proteoform_match.py.result-params: "--ppm, --isotope-errors, --max-phospho, --min-mass"
---

## 何时使用

- **适用**：蛋白身份已由 MS/MS 搜库或文献确立，需要在每个样本中定量同源异构体/剪接体比例或修饰占比（未修饰、单/多磷酸化等）时加载；MS/MS 覆盖不全不否定已知大蛋白的身份，应首选原始 MS1 靶向 EIC 定量，仅作补充探索时做特征表匹配。
- **不适用**：未知蛋白从头发现、未确立身份的全局差异组学，或仅做全运行 MS1/MS2 常规质量评估而不定量特定已知形式时。

## 调用哪个脚本

首选 `scripts/targeted_eic.py`（全参数、导出表列名与 `--export-traces` 字段细节见 `--help`），目标来源顺序：1）本批鉴定整理为 `--forms`；2）FASTA 按 `--genes` 枚举；3）已知形式表 `--reference`。同工型切换常只在 MS/MS 中碎到一方：定目标时须将已鉴定蛋白的同家族成员（同源基因、剪接体）一并加入，按同一判据定量，未检出时写明依据。可用 `scripts/proteoform_match.py` 对去卷积特征表作补充核对。

```bash
python <本技能目录>/scripts/targeted_eic.py --mzml raw/*.mzML --fasta db/<fasta> \
  --genes <基因1>,<基因2> --jobs 4 --export-traces traces/ --out eic.tsv --summary eic_summary.tsv
python <本技能目录>/scripts/proteoform_match.py --fasta db.fasta --genes <基因1>,<基因2> \
  --features sample*.tsv --ppm 20 --isotope-errors 2 --out matches.tsv --summary summary.tsv
```

**耗时与并行（先估再跑）**：耗时随「文件数 × ⌈目标数 / --block⌉」增长，每块重读一次文件。先用单个文件试跑计时，再外推全量；多个文件可在一条前台 bash 命令里用 `&` 加 `wait` 并行处理，跑完再合并结果（如 `python <脚本> --mzml a.mzML --out a.tsv --summary a_summary.tsv & python <脚本> --mzml b.mzML --out b.tsv --summary b_summary.tsv & wait`）；给足 timeout_s（默认 120 s，工具没有上限），也可以拆成多次调用。单个进程有 CPU 时间上限，长作业务必分批或并行。

- 多文件优先用 `--jobs N`（按文件分片并导出与单核一致）；需原始迹线时加 `--export-traces DIR` 输出 `eic_traces.tsv` 与 `raw_spectra.tsv`（列名及 `charge` 聚合行过滤说明见 `--help`）。
- 组间比较须保持 `--charges`、`--isotopes`、`--rt-window` 一致（`--rt-window` 仅用于已知洗脱窗，非文件采样范围）。

## 结果怎么解读

- **检出判据与定量**：检出须同时满足同位素包络与最少扫描数，不可只凭 AUC>0 判出；多目标在同一 RT 窗、同向变化须与总离子流或内参对照后再下结论。蛋白内比较形式占比，样本间比比例不比绝对 AUC；特征匹配与靶向 EIC 的结果不要混比。
- **损坏/截断容错**：单谱解码错跳过并记入 stderr 与 `.read_report.tsv`（`spectra_skipped`、`first_error`、`status` 为 `ok`/`partial`/`truncated`/`unreadable`），`proteoform_match.py` 另在 stderr 汇报 `±7/9/11/13 Da` 机会匹配率与 `ambiguous_with`。

### 汇报时写明

- MS1 定量依据、MS/MS 或文献身份依据、容差/同位素误差/修饰参数、机会匹配率与歧义处理，以及 `.read_report.tsv` 中的跳过或截断统计（未检出≠0）。

## 失败码含义

| 码 | 来自 | 含义 | 下一步 |
|---|---|---|---|
| `FORMS_INVALID` | `targeted_eic.py` | `--forms` / `--reference` 缺失、重复 `label` 或未知 `nterm` | 按 `field` 与 `--help` 核对输入表字段 |
| `ACCESSION_NOT_IN_FASTA` | `targeted_eic.py` | `--forms` 中的 accession 不在 FASTA 内 | 核对 UniProt accession 或更换 `--fasta` |
| `TARGET_ID_DUPLICATE` | `targeted_eic.py` | 目标 `target_id` 重复 | 为 `--reference` 每行提供唯一 `target_id` |
| `NO_TARGETS` | `targeted_eic.py`, `proteoform_match.py` | 缺少目标参数或 FASTA 无匹配条目 | 检查 `--genes`/`--fasta`/`--forms`/`--reference` |
| `MZML_INVALID` | `targeted_eic.py` | 全部 mzML 截断或无可读 MS1 谱 | 查看 `.read_report.tsv` 后替换损坏文件 |
| `FEATURES_INVALID` | `proteoform_match.py` | 特征表缺失或缺乏质量/强度列 | 传入含单同位素质量与强度列的 TSV/CSV |
