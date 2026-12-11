---
name: tool-integration
description: >-
  客户请求把工具接入为平台工具（导入离线包、链接本机已装程序、引导下载许可软件、为新工具起草包）、
  工具跑不起来、或需返修已注册工具参数与适配时加载。通过 task(profile='integrate_tool') 委派子 agent
  通过平台动作完成探查、起草与 check 校验；需批准的获取、链接与注册由你发起 register_toolpack 交确认卡确认。
compatibility: "平台内置工具接入动作与工具沙箱（Linux 需 bubblewrap）"
metadata:
  pack: platform
  card-type: procedure
  script-invocation: "platform"
  index-line: "把新工具接入为平台工具：导入离线包、链接已装程序、引导下载或起草新包（委派子 agent，需批准的操作由你发起）；已接入工具的返修"
  tool: "tool-integration"
  last-updated: "2026-12-10"
  sources: "docs/design/05-tool-packs.md, docs/design/tool-integration-channel-v2.md"
---

## 何时使用

- 接入未集成的质谱/生信工具（导入离线包、链接已装程序、引导下载、起草新包），或返修已注册包参数与运行问题；平台已可用工具按常规流程处理。
- 委派给子 agent：用 `task(profile='integrate_tool', tool_name=..., instruction=...)`（`tool_name` 仅小写字母、数字与非首尾连字符）；返修已注册工具先 `register_toolpack(action='reopen', path=...)` 退回草稿再委派，或注册传 `replace=True`，不另起名。
- `instruction` 须自成一体（子 agent 看不到本轮对话），写明程序来源/路径、域内用途、输入输出与参数含义；要求决定搜索结果的设置必须是参数（标 `effect: result`），而非写死在默认资源里。
- 边界与批次：绝不为客户工具写 `hooks.py`；声明式表达不了就停下如实报告。每次只调用单个 `integrate_tool`，`单独成批调用`，勿与他工具混发；转后台后等唤醒，不轮询。

## 调用哪个脚本

探查至试跑均由 `integrate_tool` 子 agent 通过平台动作（`register_toolpack`）完成；父 agent 只按下面顺序推进：

1. 返修起点：仅当修改已注册工具包时，先 `register_toolpack(action='reopen', path=...)` 迁回 `.msryzen/toolpacks/<name>`。
2. 委派构建：`task(profile='integrate_tool', tool_name='<kebab-name>', instruction='...')`，等返回 `subagent_result`（超 120s 自动转后台，唤醒拿同构结果）。
3. 发起注册：仅当 `data.status == 'ready_to_register'` 且 `check` / `smoke` 通过时，立即调用 `register_toolpack(path=register_args['path'])`（覆盖已注册同名包用 `replace=True`）。
4. 发起获取或链接：`needs_confirmation` 时逐条原样调用 `proposed_calls` 中的 `register_toolpack`，由用户在确认卡上批准。

- 推进节奏：多工具独立推进，通过一个立即调用 `register_toolpack`，不要攒到最后或子步骤间汇报。

### 参数文件型工具输入槽范式

- 数据文件须声明为 `inputs` 槽，`params` 仅放标量（沙箱只挂系统/包/`inputs`/输出，`/tmp` 为空 tmpfs，`params` 路径不进沙箱）。
- 参数文件型工具：库槽设 `config_only: true`（不进命令行，进模板与规格），`run.config.fields` 用 `from: "input:<role>"`，`example/example.yaml` 按槽提供；仅校验不进命令/配置/规格的槽设 `validate_only: true`：
```yaml
run:
  kind: argv
  argv: {inputs: [{role: spectra, extensions: [.mzML]}, {role: database, extensions: [.fasta], config_only: true}]}
  config: {filename: tool.params, flag: -P, format: keyvalue, template: tool.params.template,
    fields: [{key: database_name, from: "input:database"}, {key: threads, from: "param:threads"}]}
```

## 结果怎么解读

- 先看 `subagent_result` 的 `data.status`、`pack_path`、`check`、`smoke`（`{exit_code, products, processed, verdict}`）、`exposed_params`、`lint_warnings`、`example_sources`、`questions`、`parent_actions`、`proposed_calls`、`note`、`next`、`record_dir`、`rounds`、`stopped_by`：
  - `ready_to_register`：核对 `check.ready_to_register=true` 与 `smoke` 的 `verdict`、`exit_code`（及 `products`、`processed`），引用 `check`/`smoke` 数字向用户简述暴露参数与示例来源后立即发起 `register_toolpack`。
  - `needs_user`：按 `questions`/`note` 追问缺口（许可、程序、未知参数），获答可重调 `integrate_tool` 续跑。
  - `needs_parent`：逐项执行 `parent_actions`，完成后按上限重调 `integrate_tool`。
  - `needs_confirmation`：按第 4 步发起；`acquire` 后台运行并通知结果。需用户下载时转告说明，拿到文件后带 `task_id` 与 `archive_path` 重发 `acquire`，或装好后续派提议 `link`；完成后 `action='verify'` 核对。
  - `cannot_integrate`：停下如实汇报卡点（分可获取性与可运行性或声明式表达不了），不再委派，需细节请用户在界面查看 `record_dir`。
  - `partial`：`suite.yml/meta.yml` 缺或 `check` 未过，按 3 次上限续派 `integrate_tool` 补全（禁自用 `bash` 集成或提前 `register_toolpack`）；超限报进度、`check`/`smoke` 与缺口。
- 原文隔离：父对话只依据结构化回执的结论、失败原因与下一步建议（`next`）行事，不读 `transcript`、`subagents/*.jsonl` 或 `record_dir` 下探测原文（`help.txt`、`tool.ini`）；需细节请用户在界面查看；草稿说明须用自己的话改写，不得保留探测原文。
- 停下找人：(1) 拿不到程序或只有安装器；(2) 声明式表达不了；(3) 发起注册等确认卡确认（注册成功前不说「集成已完成」；被拒停下问用户、不换参数重试；通过后自动删草稿即自动删掉工作区草稿，失败则手动删；备选「设置」→「工具管理」→「＋ 注册工具」后删草稿）。
- 汇报纪律：绝不声称做过没做过的核查——「已核实」须有平台 `check` 或 `integration_record.jsonl`（由平台产出，不得编造）；报告归因要分清是谁做的，自己修的不算人工干预，避免虚报自动化程度。

## 失败码含义

### 平台动作

| 码 | 来自 | 含义 | 下一步 |
|---|---|---|---|
| `BATCH_CONFLICT` / `SANDBOX_UNAVAILABLE` | 门禁 / `register_toolpack` | 同批混调他工具或工具沙箱不可用 | 单独成批重调；Linux 按提示安装/启用 bubblewrap |
| `SUBAGENT_FAILED` / `SUBAGENT_LIMIT` / `INTEGRATION_IN_PROGRESS` | `task` | 子 agent 异常、同工具达 3 次上限或并发中 | 看 `data.note`；达上限后向用户汇报，并发先等完成 |
| `INVALID_NAME` / `PATH_OUT_OF_SCOPE` | `task` / `register_toolpack` | 工具名非 kebab-case 或路径越界 | 改小写 kebab 名或改工作区内路径 |
| `TOOLPACK_INVALID` / `TOOLPACK_NAME_TAKEN` / `TOOLPACK_IN_USE` | `register_toolpack` | 清单错误、重名或正被使用 | 转交 `integrate_tool` 修草稿、传 `replace=True` 或等运行结束 |
| `TOOLPACK_START_FAILED` / `EXAMPLE_RUN_FAILED` / `TRIAL_RUN_REQUIRED` | `register_toolpack` | 启动/示例失败或缺少试跑记录 | 重调 `integrate_tool` 完成 `check` 与试跑 |
| `WRITES_BESIDE_INPUTS` / `MODIFIES_INPUTS` | `check` (`example.warnings`) | 旁写或改输入文件 | 通知子 agent 配 `staging` 副本规则 |
