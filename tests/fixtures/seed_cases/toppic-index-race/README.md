# TopPIC 并发索引竞争 — 实测归档

**日期**：2026-09-09 · **相关设计**：`docs/design/tool-integration-channel-v2.md` §0.2 / §5.4

## 这是什么

TopPIC 多进程并发搜同一份 FASTA 时会抢建索引（`<fasta>_idx/`）。本目录归档的是**实测复现**的产物与条件。

## 重要：它不是一个"假成功"样本

设计文档初稿把它当作"本项目唯一带已知真值的假成功样本"（rc=0 + 产物齐全 + 鉴定数 3 而真值 14），并计划用它定 G6 的验收口径。**实测推翻了这个定位**：

| 检验 | 结果 |
|---|---|
| 2026-08-06 那次的原始坏产物 | **灭失**。本机 1198 份 TopPIC 产物零命中；产出它的 jubao `~/tdrun/` 已删除 |
| 并发冷索引复现 | 本机 4 进程 + jubao 8 进程，**12/12 全部响亮失败**（rc=139 SIGSEGV / rc=134 SIGABRT），零产物 |
| 中毒索引后的单跑 | **确定性** SIGSEGV（截断型 4 分片、过量型 151 分片均如此） |
| **残缺索引会不会被静默使用** | **不会**。手工构造"结构合法但缺分片"的索引，TopPIC 明确报错退出：`Fasta file ..._target_31 does not exist` |

结论：**所归因的静默机制在 TopPIC 1.8.1 上不成立**。豌豆那次 3 vs 14 确实发生过，但真因未知。

因此这些产物**不可用作 G6（成功判据有效性）的语料**——它们是响亮失败，现有 runner 的 `NON_ZERO_EXIT` 早就能抓。

## 它现在的用途

**P2.2 通用并发探针的回归用例**（v2 §5.4）。稳定复现的现象指向一条**跨工具契约**：

> 工具是否持有**共享可写状态**？TopPIC 的 `<fasta>_idx/`、MSFragger 的 `fragger.params`、MaxQuant 的 mqpar 是同一类问题。

探针要做的是自动检出这一点（冷启动下跑 N 并发，全失败或结果发散即判需串行），**不依赖任何 TopPIC 专属知识**。本目录提供该探针的已知正确答案。

## 文件

| 路径 | 内容 |
|---|---|
| `reference/healthy_prsm.tsv` | 健康产物。组蛋白 panel（60 蛋白）+ 150 谱图，`Number of identified PrSMs: 14`。由 4 次错峰 0.15 s 的独立运行**一致**得出 |
| `reference/healthy_index_manifest.txt` | 健康索引的 21 个分片及大小 |
| `repro/poisoned_index/` | 竞争后残留的**中毒索引**：仅 4 个文件（健康应 21），其中 `_target_decoy` 与 `_target_decoy_0` 为 **0 字节**。把它放到 fasta 旁即可**确定性**触发 SIGSEGV |
| `repro/race.sh` | 冷/热索引对照实验。`race.sh <N> cold\|warm` |
| `repro/stagger.sh` | 亚秒级错峰启动实验。`stagger.sh <延迟秒> <N> <谱图数>` |

## 复现要点

- **触发条件**：N 个进程**同时**（间隔 ≈ 0 s）启动，共享同一 FASTA 路径，索引冷启动 → 100% 失败
- **不触发**：间隔 ≥ 0.15 s 错峰 → 4/4 成功，计数一致，索引完整（组蛋白 panel 的索引构建 < 0.15 s）
- **窗口宽度取决于库大小**：人类全库 13.7 MB → 122 分片 / 67 MB，索引构建约 9 s；组蛋白 panel 14.7 KB → 21 分片，< 1 s
- **生产中的修复**已存在：`specs.py:1992` 的 `staged_input_indexes=(0,1) + copy_staged_inputs=True` 让 FASTA 索引落在独立可写位置

## 顺带测得的环境事实

- **NFS 比本地盘慢约 100×**（读同一份 67 MB 索引：3546 ms vs 36 ms）。大库真跑必须在本地盘做
- TopPIC 把 `Number of identified PrSMs/proteoforms/proteins` 与 `Start time`/`End time` **写进产物文件头**——观测向量的计数与耗时对 TopPIC 有权威来源，零真跑即可读出
