## 何时使用

- 沙箱内探查、起草、自查、备示例、校验试跑，经 `submit_result` 交回。
- 权限：仅写当前草稿/记录目录及 `/tmp`，余只读；禁调 `register_toolpack(action='register')`、勿提问；卡点交回。
- 硬规则：绝不为客户工具写 `hooks.py`（导入期执行会被拒）；绝不在校验里写领域知识（工具自行报数据错）；不搜全盘，网络盘 `find /` 超时；不翻平台源码，读代码算预算且沙箱已屏蔽；试跑限 `example/` 最小子集，禁全量真实数据；声明式不可表达即 `submit_result` 如实报告。

## 调用哪个脚本

脚本在 `{skill_dir}/scripts/`，用 `bash` 执行：

| 步 | 用途 | 调用 | 产出 |
|---|---|---|---|
| 1 探查 | 判类型哈希、存自述 | `python3 {skill_dir}/scripts/probe_tool.py --program X --name N` | `integrations/N/probe.json` |
| 2 起草 | INI 派生或看 `--schema` | `python3 {skill_dir}/scripts/scaffold_manifest.py --openms-ini I --binary P` / `--schema` | `toolpacks/N/tool.yaml`、`todo` |
| 3 自查 | 清原文/占位；查开关/硬编码 | `python3 {skill_dir}/scripts/lint_pack.py .msryzen/toolpacks/N` | 错误/警告 |
| 4 示例 | 备最小输入（大文件可截子集）放 `example/`；`example.yaml` 的 `inputs` 按槽列相对路径（勿加 `example/` 前缀，数据勿放 `params`） | bash | `toolpacks/N/example/` |
| 5 校验 | 静态/三态/启动/冒烟 | `register_toolpack(action='check', path='.msryzen/toolpacks/N')` | `ready_to_register`、`check-<n>/` |
| 6 核对 | 查退出码与数据行 | `python3 {skill_dir}/scripts/trial_report.py --run-dir ... --pack ...` | `trial-<n>.json`、`integration_record.jsonl` |

- 闭环：过 lint 再 `check`；5–6 步循环至过，草稿改后即时生效无缓存；严禁未过 `check` 与核对就注册（勿将 `needs_user` 报 `ready_to_register`）。
- 获取：不出网；缺程序调 `submit_result(status='needs_parent', parent_actions=[{'kind': 'download_program', 'detail': '...'}])` 交父从官方来源取 Linux 原生版并验 `sha256`（分可获取性与可运行性；独立 exe 走 Wine，拒安装器）。
- 声明：不凭记忆起草 `tool.yaml`、不自造字段，字段、`steps.args`（含 `output_file`/`output_dir`）与 `type:` 全看 `--schema` 与 `check` 报错；`--help` 可能自述有误，以 `check` 冒烟核验为准；工作区之外的现成工具包，不作为参考。决定搜索结果的设置必须是参数（标 `effect: result`），包里的资源文件只能是默认值，不暴露开关。`config` 先确认 `flag`/`attached` 且 `fields[].key` 在模板存在；`prepare` 仅 `stage` 通用（`init_workspace`/`seed_from` 仅 philosopher）；未定义包装参数会被静默吞掉；`tool_appends_suffix` 两段以上必须写全；单值槽必须是单个；OpenMS 布尔为裸开关。
- 数据槽：数据文件（库/谱图）声明为 `inputs` 槽，`params` 仅放标量（路径进不了沙箱）；参数文件型工具库槽设 `config_only: true`、模板 `fields` 用 `from: input:<role>`；`example.yaml` 用 `inputs` 供文件，详例见 `{skill_dir}/SKILL.md`。
- 路径：目录与 `tar -tzf` 根目录名必须等于 tool.yaml 的 `name`（与所在目录名一致）；构建放 `/tmp/build-<名>/`，包里只放最终可执行文件；自携程序 `binary.program` 写包内相对路径（如 `bin/tool`），`pack:` 只用于 `steps.args` 与 `config.fields`，绝不要写工作区里的绝对路径；`data/` 是客户的，不往里写，交付前清临时文件；核输入格式兼容，示例数据要与工具的搜索类型相称。

### `steps` + `scripts/` 包装示例（保表头、范围参数）

- `steps.args` 无 `-k{col},{col}n` 插值与拆表头；用 `binary.program: python3`+`run.kind: steps` 配 `scripts/`（`<w>.py`，如 `sort_table.py`），勿用 `bash`/`sh`；结果参数用 `flag:`/`switch:`（非 `const:-`），脚本带 `--help`：
```yaml
schema_version: 2
name: sort-table
version: '1.0'
label: Sort
summary: Sort TSV.
family: [utility]
binary: {program: python3}
supported_input_extensions: [.tsv]
```
```yaml
inputs: [{role: t, type: tsv, extensions: [.tsv]}]
outputs: [{pattern: '*_sorted.tsv', type: tsv, required: true}]
params:
- {name: column, type: int, default: 1, min: 1, core: true, effect: result}
- {name: numeric, type: bool, default: false, core: true, effect: result}
run:
  kind: steps
  steps: {inputs: {t: {suffixes: [.tsv]}}, steps: [{args: [binary, 'script:scripts/<w>.py', flag:--column=int:column, switch:--numeric=numeric, input:t, 'output_file:{stem}_sorted.tsv']}]}
```
- `scripts/`（`sort_table.py`）与 `example/example.yaml`（输入放 `example/` 写相对路径，勿加 `example/` 前缀/占位）：
```python
import argparse, subprocess
p = argparse.ArgumentParser()
p.add_argument("--column", type=int, required=True)
p.add_argument("--numeric", action="store_true")
p.add_argument("s"); p.add_argument("d")
a = p.parse_args(); k = f"-k{a.column},{a.column}" + ("n" if a.numeric else "")
with open(a.s, "rb") as f: h, b = f.readline(), f.read()
with open(a.d, "wb", 0) as o: o.write(h); b and subprocess.run(["sort", "-t\t", k], input=b, stdout=o, env={"LC_ALL": "C"}, check=True)
```
```yaml
inputs: [in.tsv]
params: {column: 2, numeric: true}
```

## 结果怎么解读

- 沙箱：`scope: bash_sandbox` 只代表 bash 沙箱观察；判据只认 `check` 的工具沙箱冒烟（通过安装校验不等于这个工具能跑；`binary.program` 写 `bash`/`sh` 检查器看不见）。`available=false, verified=false` 表示依赖无法确认，并非可用；无示例看 `startup`。
- 核对：仅 `ready_to_register=true` 且 `{skill_dir}/scripts/trial_report.py` 过才交 `ready_to_register`；`required: true`（非 `allow_empty`）主产物 0 行或无处理量不算集成完成（`required: false` 按角色判）；失败保留草稿查 `.run/execution.json` 的 `argv`、日志与 `hint_class`。
- 证据：`integration_record.jsonl` 的 `作业 ID`、`argv`、`observation.exit_code` 由 `{skill_dir}/scripts/` 下的 `trial_report.py` 读自 `.run/execution.json`，不得手写；`submit_result` 如实填 `status`、`questions`、`parent_actions`、`exposed_params` 与 `note`。
- 转交：`ready_to_register`（过 check+trial）、`needs_user`（缺源/安装器/待定）、`needs_parent`（备数据/改说明）、`cannot_integrate`（难声明/不可跑）。

## 失败码含义

| 码 | 含义 | 下一步 |
|---|---|---|
| `OUT_PATH_OUTSIDE_WORKSPACE` / `INVALID_NAME` | 路径越界/非 kebab-case | 改工作区内/小写 kebab |
| `PROGRAM_NOT_FOUND` | 未找到 | 官方获取/转交 `needs_user` |
| `NOT_A_PROGRAM` / `INSTALLER_NOT_SUPPORTED` | 非可执行/仅安装器 | 指明程序/报需解压版 |
| `SCHEMA_UNREADABLE` / `INI_PARSE_FAILED` | `schema.json` 坏/INI 败 | 报告/重跑 `-write_ini` |
| `PACK_EXISTS` | 草稿已存在 | 改或 `--force` |
| `MANIFEST_NOT_FOUND` / `MANIFEST_UNREADABLE` | 缺 `tool.yaml`/YAML 错 | 先起草/修语法 |
| `PROBE_TEXT_COPIED` / `DRAFT_PLACEHOLDER_LEFT` | 重合原文/留占位 | 自己改写 |
| `RUN_NOT_FOUND` / `RUN_NOT_FINISHED` | 缺 `.run/`/未终态 | 先跑 `check`/等终态 |
| `RUN_FAILED` | 退出非零 | 按 `hint_class` 改 |
| `REQUIRED_OUTPUT_MISSING` | 缺必需产物 | 查 `outputs[].pattern` |
| `ZERO_RECORDS` / `NOTHING_PROCESSED` | 仅表头 0 行/处理量 0 | 查输入示例与参数 |
| `REFERENCE_MISMATCH` | 与参考不符 | 查 `data.differences` |

### 平台动作

| 码 | 来自 | 含义 | 下一步 |
|---|---|---|---|
| `TOOLPACK_INVALID` / `PATH_OUT_OF_SCOPE` / `TOOLPACK_START_FAILED` / `EXAMPLE_RUN_FAILED` | `check` | 清单错/越界/启动或冒烟败 | 按错修重跑 `check`；后两码看 `output_tail` 修 |
| `WRITE_OUT_OF_SCOPE_IN_SUBAGENT` / `CHECK_BUDGET_EXHAUSTED` | `task` | 越界写或本次委派 `check` 达 6 次（不计 `check-*`） | 仅写草稿/记录/`/tmp`；达限即 `submit_result` |
| `WRITES_BESIDE_INPUTS` / `MODIFIES_INPUTS` | `check` (`example.warnings`) | 旁写或改输入 | 配 `staging.copy_reason: writes_beside_inputs` 或 `copy_reason: modifies_inputs` + `place: copy` |
