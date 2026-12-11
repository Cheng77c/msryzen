## 何时使用

- 通过平台动作完成接入路由、探测、起草、校验与试跑，经 `submit_result` 交回。
- 权限：仅写当前草稿（`.msryzen/toolpacks/<N>`）与记录目录（`.msryzen/integrations/<N>`），余只读；勿提问，卡点交回。
- 硬规则：绝不为客户工具写 `hooks.py`（导入期执行会被拒）；绝不在校验里写领域知识（工具自报数据错）；不搜全盘，网络盘 `find /` 超时；不翻平台源码，读代码算预算且沙箱已屏蔽；试跑限 `example/` 最小子集，禁全量数据；声明式不可表达即 `submit_result` 如实报告。

## 调用哪个脚本

全部接入步骤由平台动作 `register_toolpack` 与文件工具（`read_file`/`write_file`/`edit_file`/`list_directory`/`file_search`）完成：

| 步 | 用途 | 调用 | 产出 |
|---|---|---|---|
| 1 路由 | 判情况与下一步 | `register_toolpack(action='plan', suite='N')` / `catalog` / `detect` | `next_action`、候选安装 |
| 2 探查 | 沙箱读 `--help`/版本 | `register_toolpack(action='help', suite='N', program_path='/abs/path')` | `integrations/N/{probe.json,help.txt}` |
| 3 起草 | 生成骨架与编辑清单 | `register_toolpack(action='scaffold', suite='N', version='1.0', program_path='...')` 后用 `write_file`/`edit_file` | `<ver>/{suite.yml,tools/N/meta.yml,skills/N/SKILL.md}` |
| 4 示例 | 最小输入（大文件可截子集）放 `tools/N/example/`；`example.yaml` `inputs` 按槽列相对路径（勿加 `example/` 前缀） | `read_file` / `write_file` | `tools/N/example/` |
| 5 校验 | 静态/lint/三态/启动/沙箱冒烟与试跑记录 | `register_toolpack(action='check', path='.msryzen/toolpacks/N')`（或 `verify`） | `ready_to_register`、`check-<n>/`、`trial-<n>.json`、`integration_record.jsonl` |

- 闭环：先按 `plan.next_action` 路由：`acquire`、`detect` 后 `link`、`ask_user`（交 `needs_user`）、`scaffold`（起草后 `check`）；`acquire`/`link` 只提议，再交 `needs_confirmation`。新包起草时 `check` 内置 lint（schema、占位符、原文重合）与工具沙箱冒烟，3–5 步循环至过，草稿改后即时生效无缓存；严禁未过 `check` 与核对就注册。
- 获取：不出网、不自行下载；下载、验 `sha256`、解包与链接由平台在用户批准后执行。无获取声明且本机无程序时交 `needs_user`，写明官方来源与 Linux 原生版（分可获取性与可运行性；独立 exe 走 Wine，拒安装器）。
- 声明：不凭记忆起草 `suite.yml`/`meta.yml`、不自造字段，字段、`steps.args`（含 `output_file`/`output_dir`）与 `type:` 全看 `scaffold` 骨架与 `check` 报错；`--help` 可能自述有误，以 `check` 冒烟核验为准；工作区之外的现成工具包，不作为参考。决定搜索结果的设置必须是参数（标 `effect: result`），包里的资源文件只能是默认值，不暴露开关。`config` 先确认 `flag`/`attached` 且 `fields[].key` 在模板存在；`prepare` 仅 `stage` 通用（`init_workspace`/`seed_from` 仅 philosopher）；未定义包装参数会被静默吞掉；`tool_appends_suffix` 两段以上必须写全；单值槽必须是单个；OpenMS 布尔为裸开关。
- 数据槽：数据文件（库/谱图）入 `inputs` 槽，`params` 仅标量（路径不进沙箱）；写配置的库槽设 `config_only: true` 配 `from: input:<role>`；纯位置校验不入命令/配置/规格的槽设 `validate_only: true`；`example.yaml` 用 `inputs` 供文件。
- 路径：`<套件>/<版本>/{suite.yml,tools/<工具>/meta.yml}`，`suite.id`/`version` 与 `meta.id` 匹配目录名；构建放 `/tmp/build-<名>/`，包里只放最终可执行文件与最小示例；自携程序 `binary.program` 写包内相对路径（如 `bin/tool`），`pack:` 只用于 `steps.args` 与 `config.fields`，绝不要写工作区里的绝对路径；`data/` 是客户的，不往里写，交付前清临时文件；核输入格式兼容，示例数据要与工具的搜索类型相称。

### `steps` + `scripts/` 包装示例（保表头、范围参数）

- `steps.args` 无插值与拆表头；用 `binary.program: python3`+`run.kind: steps` 配 `scripts/`（`<w>.py` 如 `sort_table.py`），禁 `bash`/`sh`；参数用 `flag:`/`switch:`，脚本带 `--help`：
```yaml
{pack_schema: 1, id: sort-table, version: '1.0', pack_rev: 1, license: {spdx: MIT, redistributable: true}, platforms: {linux-64: {source: link}}}
```
```yaml
id: sort-table
label: Sort
summary: Sort.
family: [utility]
binary: {program: python3}
supported_input_extensions: [.tsv]
inputs: [{role: t, type: tsv, extensions: [.tsv]}]
```
```yaml
outputs: [{pattern: '*_sorted.tsv', type: tsv, required: true}]
params: [{name: column, type: int, default: 1, min: 1, core: true, effect: result}, {name: numeric, type: bool, default: false, core: true, effect: result}]
run: {kind: steps, steps: {inputs: {t: {suffixes: [.tsv]}}, steps: [{args: [binary, 'script:scripts/<w>.py', flag:--column=int:column, switch:--numeric=numeric, input:t, 'output_file:{stem}_sorted.tsv']}]}}
```
- `tools/sort-table/` 下 `scripts/`（`sort_table.py`）与 `example/example.yaml`：
```python
import argparse as A, subprocess as S
p=A.ArgumentParser();g=p.add_argument
g("--column",type=int,required=True);g("--numeric",action="store_true");g("s");g("d")
a=p.parse_args();k=f"-k{a.column},{a.column}"+("n" if a.numeric else "")
with open(a.s,"rb") as f: h,b=f.readline(),f.read()
with open(a.d,"wb",0) as o: o.write(h);b and S.run(["sort","-t\t",k],input=b,stdout=o,env={"LC_ALL":"C"},check=True)
```
```yaml
{inputs: [in.tsv], params: {column: 2, numeric: true}}
```

## 结果怎么解读

- 沙箱：外部程序探测（`help`）与试跑（`check`/`verify`）均在工具沙箱内执行；判据只认 `check` 的工具沙箱冒烟（通过安装校验不等于这个工具能跑；`binary.program` 写 `bash`/`sh` 检查器看不见）。`available=false, verified=false` 表示依赖无法确认，并非可用；无示例看 `startup`。
- 核对：仅 `check` 返回 `ready_to_register=true` 且示例核对通过（查退出码与数据行）才交 `ready_to_register`；`required: true`（非 `allow_empty`）主产物 0 行或无处理量不算集成完成（`required: false` 按角色判）；失败保留草稿，用 `read_file` 查 `.run/execution.json` 的 `argv`、日志与 `hint_class`。
- 证据：`integration_record.jsonl` 与 `trial-<n>.json` 的 `作业 ID`、`argv`、`observation.exit_code` 由平台 `check` 读自 `.run/execution.json`，不得手写；`submit_result` 各字段（含 `parent_actions`）如实填写。
- 转交：`ready_to_register`（过 check 与冒烟）、`needs_confirmation`（已提议 `acquire`/`link`）、`needs_user`（缺源/待定）、`needs_parent`（备数据）、`cannot_integrate`（不可跑）。

## 失败码含义

### 平台动作

| 码 | 来自 | 含义 | 下一步 |
|---|---|---|---|
| `SANDBOX_UNAVAILABLE` | `help` / `check` / `verify` | 工具沙箱不可用 | Linux 按提示安装/启用 bubblewrap；无法就绪则交 `needs_user` |
| `INSTALLER_NOT_SUPPORTED` / `NOT_A_PROGRAM` / `TOOL_LOCATION_REFUSED` | `help` | 安装器/非程序/路径受拒 | 交 `needs_user` 索要解压后可执行程序或规范路径 |
| `DRAFT_PLACEHOLDER_LEFT` / `PROBE_TEXT_COPIED` / `SCHEMA_INVALID` | `check` / `verify` | 留占位/重合探测原文/schema 错 | 用自己的话重写并按错修清单后重跑 `check` |
| `TOOLPACK_INVALID` / `PATH_OUT_OF_SCOPE` / `TOOLPACK_START_FAILED` / `EXAMPLE_RUN_FAILED` | `check` / `verify` | 清单错/越界/启动或冒烟败 | 按错修重跑 `check`；后两码看 `output_tail` 与 `.run/execution.json` 修 |
| `WRITE_OUT_OF_SCOPE_IN_SUBAGENT` / `CHECK_BUDGET_EXHAUSTED` | `task` | 越界写或本次委派 `check` 达 6 次（不计 `check-*`） | 仅写草稿与记录目录；达限即 `submit_result` |
| `WRITES_BESIDE_INPUTS` / `MODIFIES_INPUTS` | `check` (`example.warnings`) | 旁写或改输入 | 配 `staging.copy_reason: writes_beside_inputs` 或 `copy_reason: modifies_inputs` + `place: copy` |
