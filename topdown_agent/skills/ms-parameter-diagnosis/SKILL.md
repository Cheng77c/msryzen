---
name: ms-parameter-diagnosis
description: >-
  离线质谱采集参数统计判别与下一针优化方案生成（Top-Down 与 Bottom-Up 通用）。当用户询问“为什么鉴定数上不去”“质谱采集参数有什么问题”“下一针怎么调 Max IT / AGC / 隔离窗口 / 碎裂能量 NCE / 分辨率 / 动态排除”，或同时给出 .mzML 与去卷积/搜库产物及方法参数请求诊断时加载。通过扫描级二进制谱图与结果表跨表非参数统计，输出免重采软件补救建议与下一针质谱方法优化表。
compatibility: "diagnose_ms_acquisition.py 仅依赖 Python 3 标准库，无需联网或外部仪器连接。"
allowed-tools: bash read_file write_file list_directory file_search
metadata:
  pack: topdown
  card-type: procedure
  index-line: "质谱采集参数统计诊断与下一针优化方案：扫描级 IIT/PIF/残留前体/分辨率/动态排除五维判别（diagnose_ms_acquisition.py）"
  tool-type: "script"
  primary-tool: "diagnose_ms_acquisition.py"
  last-updated: "2026-11-23"
  sources: "project_ms_acquisition_statistical_diagnosis"
---

## 何时使用

- **适用**：用户提供 `.mzML`（可配合 tool:topfd / tool:flashdeconv / tool:toppic 产物或 `psm.tsv`）与采集方法参数，需要统计定位鉴定率或碎片覆盖受限是源于采集参数还是搜库设置，并形成下一针优化方案。
- **不适用**：仅有纯 MS1 运行（不含二级谱会返回 `NO_MS2_SCANS`），或仅需查看搜库 FDR 与蛋白覆盖率而无需质谱采集参数诊断时。

## 调用哪个脚本

调用 `scripts/diagnose_ms_acquisition.py`（见 `--help`）。输出默认写入 `/tmp/ms-parameter-diagnosis`；需要随工作区保留时将 `--out-dir` 指向工作区内结果目录（勿写进原始数据目录）。

```bash
python <本技能目录>/scripts/diagnose_ms_acquisition.py \
  --mzml <path/to/sample.mzML> \
  --run-dir <path/to/search_dir> \
  --method-json <path/to/method.json> \
  --out-dir <path/to/out_dir>
```

1. 未设 `--run-dir` 时，脚本按样本前缀自动匹配下游结果文件；跨目录时显式传入 `--msalign`、`--ms2-feature`、`--ms1-feature`、`--prsm-tsv`、`--proteoform-tsv` 或 `--psm-tsv`。
2. 支持 `--method '<JSON>'` 或 `--method-json <file>` 传入声明参数（如 `<instrument>`、`<separation_mode>`、`<ms2_max_it_ms>`、`<isolation_width_mz>`），由脚本与 mzML 扫描头实测值逐项对账。
3. 默认同时生成 `ms_diagnosis.json`、`ms_diagnosis_report.md` 与 `ms_diagnosis_report.html`（可用 `--no-html` 跳过 HTML）。

## 结果怎么解读

脚本 stdout 仅输出单个 JSON 回执（`json_report`、`markdown_report`、`html_report`、`axes_status`）。读取 `ms_diagnosis.json` 或 `ms_diagnosis_report.md` 后按实测数字汇报；交付报告时优先用 `create_artifact` 登记 `ms_diagnosis_report.html`：

- 五个诊断轴（`ion_accumulation`、`isolation_window`、`fragmentation_energy`、`resolution_and_calibration`、`dynamic_exclusion_and_sampling`）各自给出 `status`、`diagnosis`、`metrics`、`mechanism` 与 `evidence`（引用到的 `metrics` 字段名）。
- 先核对实测扫描数、队列统计（`identified` / `unidentified_deconv` / `empty_or_sparse`）与 `warnings`（自动发现下游表缺列时仅作警告并继续输出），严格区分实测统计与机制解释。
- 按分析需要可整理免重采离线软件参数调整（`software_remediations`）与下一针采集调整建议（`next_injection_plan`）。

## 失败码含义

| 码 | 含义 | 下一步 |
|---|---|---|
| `MZML_NOT_FOUND` | 指定的 `.mzML` 文件不存在 | 核对 `--mzml` 路径后重跑 |
| `MZML_UNREADABLE` | `.mzML` XML 结构损坏或无法解码 | 检查原始转换文件完整性 |
| `NO_MS2_SCANS` | `.mzML` 中 MS2 谱图数为 0 | 改用包含二级谱的 DDA/DIA 运行文件 |
| `METHOD_JSON_INVALID` | `--method` 或 `--method-json` 格式/数值类型非法 | 按 `field` 修正为合法 JSON 对象 |
| `RESULT_TABLE_UNREADABLE` | 显式传入的下游结果表缺失或缺少必需列 | 检查对应 `--*-tsv`/`--msalign` 路径与列名 |
| `OUT_PATH_OUTSIDE_WORKSPACE` | `--out-dir` 超出工作区与 `/tmp` | 改为工作区内子目录或 `/tmp` 下路径 |
| `OUTPUT_PATH_CONFLICT` | 输出文件名与输入文件路径冲突 | 更换独立的 `--out-dir` 目录 |
