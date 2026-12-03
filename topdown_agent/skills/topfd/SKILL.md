---
name: topfd
description: >-
  解读 TopFD 反卷积的覆盖率、空谱图块和 feature 关联，用样本内外的证据判断上游对 TopPIC 鉴定的影响。
metadata:
  pack: topdown
  card-type: knowledge
  index-line: "TopFD 反卷积指标与参数解读，定位 TopPIC 低鉴定的上游原因"
  tool: "topfd"
  sources: "topdown_agent/analysis/msalign.py、feature.py；TopFD 工具参数与输出"
  last-updated: "2026-11-20"
---

# TopFD 知识卡

## 何时使用

- 解读 TopFD 的反卷积、feature 数与质量，或追查 TopPIC 低鉴定的上游原因。
- 单独解读原始采集质量时优先看 mzML 的采集证据。有其他反卷积引擎时查对应卡的协议差异。

## 调用哪个脚本

- 加载 `result-analysis` 获取路径，运行 `result-analysis/scripts/metrics_table.py --run-dir <运行组目录>`，得到本次运行的样本间参照。
- `run_history` 可用时查询当前工作区样本和协议相近的历史运行。

## 结果怎么解读

### 指标

- `deconv_coverage` 为带峰的 MS2 反卷积块数除以输入 MS2 数。分母优先取 mzML 的 MS2 计数，缺失时取 msalign 的 `Number of MS/MS scans`。
- `empty_block_ratio` 为未产出峰的反卷积块占比，和 coverage 放在一起看。
- `feature_linked_ratio` 为 `Fraction_feature_score` 有效（排除占位值 −1000）的 `Spectrum_ID` 去重数除以 mzML 的 MS2 数。没有 mzML 分母时不报该指标。比例偏低提示下游可用的前体上下文减少。
- `feature_dynamic_range_p95_p5` 为正 feature 强度的 p95/p5，受样本制备和仪器影响。用作背景，质量判断需结合其他信号。
- `feature_total_rows` 是 MS2 与 feature 关联表的数据行数，结合关联率和下游 PrSM 判读。
- `peaks_per_spectrum_summary` 取非空块峰数的分位摘要（p5/p25/p50/p75/p95）。中位数很低（如低于 5）时查反卷积过严或信噪低，中位数很高（如超过 200）时查共隔离或阈值过宽。用同类 top-down 数据做参照，避免套用 BU 的峰密度经验。
- `feature_rt_span_minutes` 取有效 feature 峰顶时间最大值减最小值。远小于 mzML 梯度时查上样、洗脱和冲洗时段，以及样本是否集中在窄时间窗。结合下游鉴定估计影响。

### 诊断与协议

- `deconv_coverage` 受样本类型影响。单值偏低时同时看 `empty_block_ratio`、下游鉴定数和同类型样本参照。比较前核对 mzML 元数据中的 FAIMS，分离方式会改变谱图数和 envelope，FAIMS 与非 FAIMS 分开解释。
- 覆盖低并见 `empty_block_ratio` 偏高、下游鉴定偏低或每谱图峰偏少时，优先配对核查反卷积，先别反复调整 TopPIC 的阈值。反卷积证据正常时核对搜索协议、FASTA 和 PTM 设置。参数因果用同一样本配对运行验证。
- 高召回设置如 MS/MS 信噪阈值为 1、EnvCNN 分数阈值为 0，可能提高覆盖率、减少空块并保留更多噪声 envelope。阈值收紧后用本次样本的配对结果判断影响。
- 默认 `max_charge=30`、单同位素质量上限 50 kDa，适用常见变性蛋白。native MS、抗体或大型复合物可能被上下限截断，继而影响鉴定。核实样本后检查电荷和质量分布并做配对验证，具体候选值由 param-suggester 给出。
- 用户已说明样本就直接用，仍有必要时才确认样本。回答前只解释截断等假设，暂缓参数建议。用户不知道时给出条件化结论。
- 优先读取 mzML 的活化方式，元数据缺失或确认有误时才手动指定。实际采集问题无法靠调反卷积参数补偿。
- ONNX Runtime 在程序启动时加载，缺少 `libonnxruntime.so` 时可在日志看到退出码 127。`use_msdeconv=true` 也需要该库，使用已安装依赖的环境。

## 失败码含义

指标表的失败与样本不足警告按 `result-analysis` 解释。先检查当前运行组的步骤 facts，再判断可比较的样本范围。
