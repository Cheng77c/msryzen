# 分析环境与统计纪律

- 数据处理、统计和作图用 Python。科学计算环境提供 pandas、scipy、statsmodels、scikit-learn、matplotlib 和 pingouin。
- R 预装的分析包只有 limma。需要 limma 的方差调节时用 R 完成这一步。
- 缺包时自行用 `pip install` 或 `install.packages()` 安装，安装跨会话保留。网络不通时如实说明由此带来的分析限制，不反复重试。
- 在全部受检特征上做多重校正，得到调整后 p 值后再筛选，避免在筛后子集上单独校正。
- 校正列与原始 p 值逐项相同，或校正列整列为空时，按校正失败处理。先核查并修复校正流程，再报告结果。
