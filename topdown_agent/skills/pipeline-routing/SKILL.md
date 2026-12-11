---
name: pipeline-routing
description: >-
  Top-down 三条管线（tool:toppic 默认 / tool:toppic+tool:flashdeconv / Informed Proteomics）的步骤与中间格式、
  选管线的四步决策、功能词→工具分派表。首次遇到 TD 功能请求（转换/去卷积/鉴定/完整分析）时读此 skill。
metadata:
  pack: topdown
  card-type: knowledge
  index-line: "Top-down 三条管线（tool:toppic、tool:toppic+tool:flashdeconv、Informed Proteomics）的选择与功能词分派"
  tool: "pipeline-routing"
  last-updated: "2026-11-22"
  sources: "docs/design/tool-layer-unification.md; design/L5-skills-scripting.md §5"
---

# TD 管线路由

## 何时使用

- 适用：首次遇到 Top-down 功能请求（数据转换、去卷积、数据库鉴定或完整分析）时，先确定管线归属再选择步骤工具。
- 不适用：Bottom-up 或通用统计任务请加载对应技能卡；同一会话中已锁定管线、仅在现有步骤上调参重跑时无需重读本卡。

## 调用哪个脚本

本卡无独立脚本，选定管线与工具后通过工作流工具构图并提交：

| 做什么 | 调用 | 产出 |
| --- | --- | --- |
| 搭单步并运行 | `edit_workflow(ops=[{op:'add_step', tool:<分派工具>, ...}])`，再 `run_workflow(action='start', scope='single', step_id=…)` | 单步构图与运行句柄 |
| 搭整条管线并运行 | 一次 `edit_workflow` 按顺序添加并连接该管线全部步骤，再 `run_workflow(action='start', scope='all')` | 完整管线构图与运行句柄 |

## 结果怎么解读

### 三条并行管线与跨管线限制

系统暴露三条互相独立的分析管线，其中间格式互不兼容，**严禁跨管线混接**：

| 管线 | 步骤 | 中间产物 | 适用场景 |
| --- | --- | --- | --- |
| **tool:toppic**（默认） | `tool:msconvert → tool:topfd → tool:toppic` | `.mzML → .msalign + .feature → _toppic_prsm.tsv` | 标准 Top-Down Orbitrap，可视化齐全 |
| **tool:toppic + tool:flashdeconv 变体** | `tool:msconvert → tool:flashdeconv → tool:toppic` | `.mzML → .msalign + .feature → _toppic_prsm.tsv` | NativeMS / Q-TOF / 大型 proteoform / RNA |
| **Informed Proteomics** | `tool:pbfgen → tool:promex → tool:mspathfindert` | `.raw/.mzML → .pbf → .ms1ft → _IcTda.tsv + .mzid` | PNNL 工具栈、独立第二意见 |

- `.msalign` 不能喂给 `tool:mspathfindert`，`.pbf` / `.ms1ft` 不能喂给 `tool:toppic`；交互可视化仅支持 tool:toppic 链路输出。检测到跨管线请求时先向用户反问确认，不硬接。

### 管线选择四步决策

同一中英文功能词在不同管线对应不同工具，务必**先定管线、再选工具**：

- **第一步：管线关键词锁定（优先生效）**——扫描用户当前消息关键词，命中即锁定对应管线：

| 关键词（中/英） | 锁定管线 |
| --- | --- |
| FlashDeconv / OpenMS / FLASH / NativeMS / Q-TOF / RNA / 大型 proteoform | tool:toppic + tool:flashdeconv 变体 |
| Informed Proteomics / IP 管线 / PNNL / PbfGen / ProMex / MSPathFinderT / .pbf / .ms1ft / MSPF | Informed Proteomics 管线 |
| TopPIC / TopFD / msalign | tool:toppic 管线（默认） |

- **第二步：谱系推断**（未命中关键词时）：查看 `[context: user selected node ...]` 标记或流程树中最近一次提交/结果节点的工具归属（`tool:msconvert`/`tool:topfd`/`tool:toppic` → tool:toppic；`tool:flashdeconv` → tool:flashdeconv 变体；`tool:pbfgen`/`tool:promex`/`tool:mspathfindert` → Informed Proteomics）。
- **第三步：冷启动默认**：前两步均无信号时，默认走 **tool:toppic 管线**。
- **第四步：单次反问例外**：仅当第 1、2 步均无信号且用户在本线程首次提出「完整分析 / complete analysis / 跑全流程 / 一键分析」时，反问一次：「可走 TopPIC（默认，可视化齐全）或 Informed Proteomics。回复"用 IP"切换，否则按 TopPIC 跑。」同一线程之后不再重复询问；其他模糊功能词（数据转换 / 去卷积 / 鉴定）不反问，直接按已锁定或默认管线执行。

### 功能词到工具分派

| 用户说法（中文/英文） | tool:toppic 管线 | tool:toppic + tool:flashdeconv 变体 | Informed Proteomics 管线 |
| --- | --- | --- | --- |
| 数据转换 / 转 mzML / convert / preprocess | `tool:msconvert` | `tool:msconvert` | `tool:pbfgen` |
| 去卷积 / feature 检测 / deconvolution / feature detection | `tool:topfd` | `tool:flashdeconv` | `tool:promex` |
| 鉴定 / 搜索数据库 / 找蛋白 / identify / search | `tool:toppic` | `tool:toppic` | `tool:mspathfindert` |
| 完整分析 / complete analysis / 跑全流程 / 一键 | `tool:msconvert→tool:topfd→tool:toppic` | `tool:msconvert→tool:flashdeconv→tool:toppic` | `tool:pbfgen→tool:promex→tool:mspathfindert` |

- 各工具的参数名、默认值与取值范围以其自身 schema 为准，不得跨管线混抄参数。
