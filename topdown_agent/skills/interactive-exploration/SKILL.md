---
name: interactive-exploration
description: >-
  三选一：结果要给下游用或要留血缘 → run_workflow 脚本任务；一次性 shell 命令 → bash；
  同一批数据要反复追问、或程序需要被对话（REPL、数据库 shell、会提问的安装器）
  → python_kernel / terminal。凡是准备写一个"先读文件再算一下"的临时脚本、
  连着跑第二条 bash 只为看上一条的中间量、或要用交互式程序时，先读这张卡。
metadata:
  pack: platform
  card-type: knowledge
  index-line: "选执行方式（写临时脚本前先读）：run_workflow 脚本任务、bash 一次性命令、python_kernel/terminal 交互，三选一"
  tool: "interactive-exploration"
  last-updated: "2026-11-22"
  sources: "docs/design/refactor-roadmap.md §3 模块 4; docs/design/tool-layer-unification.md §10.3; design/L5-skills-scripting.md §5"
---

# 交互式探索：什么时候用常驻 kernel / 终端，什么时候不用

## 何时使用

- 适用：准备写一个“先读文件再算一下”的临时脚本、要对同一批数据反复追问，或需要与交互式程序（REPL、数据库 shell、提问式安装器）对话时，先按下表在 `run_workflow`、`bash`、`python_kernel`、`terminal` 之间做三选一。
- 不适用：产出要被下游消费、或需要留运行事实与血缘时，无论代码多短都应写成 `run_workflow` 脚本任务；一次性看完就扔的命令直接用 `bash`。

| 这次调用的产出 | 用 | 理由 |
| --- | --- | --- |
| 要被下游步骤消费，或需要留血缘、产物登记 | `run_workflow`（脚本任务） | 只有它记事实、认领产物、进 RO-Crate |
| 一次性、看完就扔、一条命令说得清 | `bash` | 起停最便宜；120 s 以内 |
| 同一批数据要追问好几轮 | `python_kernel` | 变量与 cwd 跨调用留存，不用反复重读重解析 |
| 程序要被对话（下一步输入取决于刚打印的输出） | `terminal` | 带 ID 的会话，可续写 stdin |

## 结果怎么解读

### python_kernel

- **装一次数据，问很多轮**是它相对 `bash` 的全部价值；每次 `exec` 都从头读文件等于把它当 `bash` 用还多付了进程开销。
- `action="exec"` 末行是表达式时会自动回显（`=> …`）；普通报错（如 `ZeroDivisionError`）不会摧毁会话，改一行可接着跑。
- 单次超时默认 120 秒，超时会终止整棵进程树并丢掉全部变量，下一次调用会起新会话；算得久的任务交给脚本任务。
- 打印超过头尾各 4K 的部分写入 `.msryzen/state/threads/<thread_id>/tool-results/` 并返回相对路径，用 `read_file` 分页读取；先在 kernel 里聚合好再打印，不要为绕开截断打印整表。
- `action="reset"` 会丢掉整个会话和已装入的数据，只在确实要从零重来时使用；先想清楚再发，不要把一次探索拆成十次 `exec` 去试探。

### terminal

- `action="open"` 拿到会话 ID 后，带该 ID 调 `write` / `read` / `close`（常见命令：`bash`、`python3 -i`、`sqlite3 x.db`、`R --no-save`）；命令还在跑就再调 `read`（`timeout_s` 可调）。
- 每个对话最多 4 个会话，空闲 30 分钟回收，**用完及时 `close`**——忘了关会影响后续开启新会话。
- 输出只保留头尾各 4K、中间丢弃且**不落盘**；要完整日志就在会话里重定向到工作区文件再用 `read_file` 读。
- 命令本身照常经过 bash 规则表，规则表判拒绝的命令在终端中同样会被直接拒绝。

### 共有边界与反模式

- `python_kernel` 与 `terminal` 共享与 `bash` 相同的文件系统沙箱，且按对话隔离（其他对话的会话与变量不可见、不可操作）。
- 反模式：用 `python_kernel` 跑正式分析后手抄进回复（无产物、无血缘，无法追溯来源）；在 kernel 里 `print(df)` 整张大表（先看 `shape` / `head()` / `describe()`，全量结果落盘）。
