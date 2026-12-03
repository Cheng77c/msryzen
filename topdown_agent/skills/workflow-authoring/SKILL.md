---
name: workflow-authoring
description: >-
  搭建、修改与运行分析工作流的做法：一个任务一个工作 tab、每次编辑后先读预检、输入槽的接线与绑定来源、改参数用分叉对比、有模板先载入模板、运行范围的选择，以及运行记录的布局。要用 edit_workflow 搭或改流程、用 run_workflow 跑流程、或要从运行记录里取路径与结果时加载。
metadata:
  pack: platform
  card-type: knowledge
  index-line: "搭建、改、跑工作流的做法：工作 tab、预检、接线与绑定、改参分叉、模板、多样本、运行范围与运行记录"
  last-updated: "2026-11-19"
  sources: "design/L5-design.md §7.3; topdown_agent/agent/prompts.py 工具使用指南; edit_workflow、run_workflow 与 bash 的工具描述"
---

# 搭建、修改与运行工作流

## 何时使用

- 要用 `edit_workflow` 搭一条新流程、修改已有流程，或用 `run_workflow` 启动、停止运行。
- 要换参数重跑某一步、从某一步往后重跑，或对比几组参数。
- 要从运行记录里取某一步的输出路径、生效参数或结果事实。
- 不适用：选哪条 Top-down 管线与哪个工具，先读 `pipeline-routing`；逐样本扇出与样本清单，读 `sample-manifest`。本卡只写搭建与运行的做法，不复制这两张卡的内容。

## 调用哪个脚本

本卡没有脚本，入口是三个平台工具加 `bash`：

| 做什么 | 调用 | 产出 |
|---|---|---|
| 找工具、查参数 schema、列模板 | `find_tools(op='search' / 'describe' / 'templates')` | 候选工具、完整参数与输入输出、模板清单 |
| 搭和改流程 | `edit_workflow(ops=[…])` | 应用后的步骤与连线，以及每次都返回的预检 |
| 跑和停 | `run_workflow(action='start' / 'cancel')` | `job_group_id` 等运行句柄 |
| 看运行状态与结果 | `bash` 读 `.run/` 下的记录 | 状态、argv 与生效参数、结果事实 |

设参数前用 `find_tools(op='describe', tool=…)` 查该工具的 schema；本会话已查过的不必重查。写错的键会被拒绝。格式转换步骤的 `filters` 参数默认包含质心化（`peakPicking`），除非用户要求否则保留默认，修改时须告知用户。

## 结果怎么解读

### 一个任务一个工作 tab

- 省略 `tab_id` 即接着改你上次编辑的那个 tab；修正失败的流程就在它上面原地改，旧运行记录不丢。
- 只有真正并行的另一条方案才传 `new_tab=true`（可加 `title`）。
- 用户自己建的 tab，只有传它的 `tab_id` 才会被改；"把定量换成 X""去掉 Y"这类改他的图的要求，必须传他的 `tab_id`。用户改过名的 tab 标题不会被覆盖。
- 一次给一批 ops，按顺序应用，要么全部成功、要么一个都不改；出错时回执指明第几个操作、哪个字段错了。

### 先读预检

每次 `edit_workflow` 都返回预检：每个输入槽由哪个上游步骤填、绑定覆盖了哪些参数、运行时自动补哪些依赖、还差哪些必需输入。搭完先读预检，缺输入或接线不对就当轮修好，不带错去跑。预检里只有 warning 不挡运行。

### 接线与绑定来源

- 接线以工具声明的输入类型自动绑定为主；要指定来源时用 `bind_input`。
- `source` 可为 `workflow.raw`、`workflow.fasta`、`<step_id>` 或 `<step_id>.<后缀>`；`role` 必须是该工具声明的输入槽名，从 `describe` 读取。
- 输入路径只取自三处：用户在对话里给的路径、流程树里节点的 `output_files`、运行记录里读到的路径。不把原始数据当下游步骤的输入，不凭记忆写路径。

### 改参数与分叉重跑

- 先看流程树：节点已有 `output_files` 就直接用。
- `fork_step` 复制一步改参数，它继承同样的上游，两组参数可以并排比较，原运行不受影响；再用 `run_workflow(action='start', scope='single', step_id=<分叉步>)` 只跑它。
- 要重跑某步及其下游，用 `scope='from'`，复用上游已完成的产物。
- 对比多组参数且每组要带完整下游时，用 `clone_tab` 复制整个 tab，`fork_step` 只复制一步、不带下游。

### 有模板先用模板

- 用户没点名模板、但要做整条分析时，先 `find_tools(op='templates')` 看有没有现成模板。
- 用户点名模板时，先用 `find_tools(op='templates')` 查到确切的 `template_id`，再 `edit_workflow(ops=[{op:'load_template', template_id: …}])` 把整份模板载入工作 tab，它原样带上步骤、参数、连线与输入绑定。不要按步骤名自己重搭，那会接错线。
- 载入后各步的 `step_id` 以返回的 steps 为准；模板的选用细节见 `references/templates.md`。
- 用户要的是分析结果而不只是搭流程时：`edit_workflow` 返回 `ready_to_run` 为真，就在同一轮 `run_workflow`，不停下让用户点运行。
- 多个样品用同一份流程时，一次传全部文件（每个文件各跑一次），不为每个样品复制一套步骤；要逐样本扇出或按实验分组时读 `sample-manifest`。

### 运行范围

- `action='start'`：`scope='all'` 跑整图；`'from'` 从某步往后跑；`'single'` 只跑那一步；`'to_target'` 跑那一步和它上游的全部。除 `all` 外都要给 `step_id`。
- `datasets` 传输入文件路径（相对项目文件夹或绝对路径），蛋白库按扩展名识别；省略则沿用该 tab 已挂的数据集。同位素标记定量流程还要传通道到样本的注释文件，参数见 `run_workflow` 的 schema。
- `action='cancel'`：停一个节点（`target='node'`）或整组运行（`target='job_group'`）。不要用 `bash` 杀进程。

### 运行记录

- 运行组目录下的 `.run/run.json` 列出各步及其 `node_id` 与 `output_dir`；步骤目录名会被缩短，输出目录从这里读，不要猜。
- 每步的 `status.json`（状态与进度）、`execution.json`（argv、生效参数、观测数据）、`facts.json`（机械算出的结果事实）在该步目录的 `.run/` 下；各文件的字段见 `references/run-records.md`。
- 用 `cat` 或 python3 的 `json` 模块读；只要几个字段时只取这几个字段，读过的文件不整份重读。
