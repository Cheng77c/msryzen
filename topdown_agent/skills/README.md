# 技能卡

本目录是随包发布的技能卡（Agent Skills 规范，agentskills.io）。卡由人工通过代码评审维护，运行时只读；`topdown_agent/runtime/skills.py` 的 `discover` 只扫描本目录，没有运行时覆盖层，也没有工作区技能目录。

模型每次调用都会看到技能索引「Available Skills」：按 `metadata.pack` 分组，每张卡一行（名字加 `index-line`）。正文只在 `load_skill(<name>)` 或用户点名 `/name`、`$name` 时装入；`scripts/`、`references/`、`assets/` 下的文件只列路径，按需读取或执行。

规范的设计依据：`design/L5-design.md` §3、`design/L5-skills-scripting.md` §1.3、§5。

---

## 目录结构

```
skills/
  README.md
  VENDOR_NOTICE.md          # 第三方卡的来源、许可证与本项目的改动
  _scriptkit/               # 技能脚本共用的输出信封（不导入 topdown_agent）
  <name>/
    SKILL.md                # frontmatter + 正文
    scripts/                # 可执行脚本（有则 frontmatter 必须写 compatibility）
    references/             # 长篇方法内容，只引用一层
    assets/                 # 模板等静态资源
    LICENSE                 # 仅第三方卡
```

目录名与 frontmatter 的 `name` 一致；以 `_` 开头的目录不是卡。

## frontmatter

```yaml
---
name: workflow-authoring              # ≤64 字符，小写字母、数字与单个连字符，与目录名一致
description: >-                       # ≤1,024 字符，写"做什么 + 何时用"
  ……
compatibility: "运行脚本所需的解释器与包"   # 有 scripts/ 时必填，≤500 字符，渲染在正文前
metadata:                             # 值只能是字符串
  pack: platform                      # 必填：索引分组，见下表
  card-type: knowledge                # procedure | knowledge | vendored，按卡逐步补齐
  index-line: "……"                    # ≤160 字符，索引里的那一行
  tool: "……"                          # 有对应工具时填写
  sources: "官方文档 / 文献 / 设计文档"   # 不得为外部语料统计
  last-updated: "YYYY-MM-DD"
---
```

只应由用户触发的卡在 `metadata` 写 `allow-implicit-invocation: "false"`，不进索引，用户仍可点名。

### 分组（`metadata.pack`）

| pack | 卡 |
|---|---|
| `platform` | 平台流程：tool-integration、workflow-authoring、result-analysis、deliverables、sample-manifest、web-research、interactive-exploration、visualization |
| `topdown` | tool:toppic、tool:topfd、tool:flashdeconv、tool:mspathfindert、pipeline-routing、ptm、topdown-intact-mass-isoforms、autosearch、ms-parameter-diagnosis |
| `bottomup` | `bio-proteomics-*`（第三方） |
| `stats` | statistical-analysis、statistical-power、statsmodels、scientific-visualization（第三方） |

索引按上表顺序输出各组。

## 正文

| 项 | 规定 |
|---|---|
| 结构 | procedure 与 knowledge 卡的二级标题固定为 `## 何时使用`、`## 调用哪个脚本`、`## 结果怎么解读`、`## 失败码含义`，按此顺序；knowledge 卡没有脚本时可省略第 2、4 段。其他内容放在这些段下作三级标题。vendored 卡保持上游结构 |
| 长度 | procedure 卡正文 ≤4,000 字符，knowledge 卡 ≤6,000 字符，所有卡 ≤500 行 |
| 步骤与代码 | 连续编号条目 ≤5 条；每个代码块 ≤8 行，只放调用示例。更长的流程写成脚本或步骤表 |
| 失败码 | "失败码含义"表列出本卡脚本的全部 `error_code`，与脚本源码双向一致；平台动作的码另列在 `### 平台…` 小节 |
| references | 只用于长篇方法内容；只引用一层；单份超过 100 行时开头加目录；正文写"做 X 时读 `references/Y.md`" |
| 不写 | 外部语料统计、单个数据集或蛋白的观察、案例故事、已退役机制的说明、强调词 |

判断一条知识能不能写进卡：去掉某个数据集或某种蛋白之后，它是否仍然成立。成立的（工具能力、输入要求、通用方法）写进卡并在 `sources` 注明出处；不成立的不写。

能用代码确定的流程（固定步骤、模板生成、格式校验、统计计算）写成 `scripts/` 下的脚本并带测试，卡里只写何时用、调用哪个脚本、怎样解读结果。脚本的公共契约（参数错误退出码 2，失败时输出带 `ok`、`error_code`、`message`、`next_step` 的 JSON，不导入 `topdown_agent`）见 `design/L5-skills-scripting.md` §1.3。

## 第三方卡

第三方卡保留上游 `LICENSE`，正文维持上游结构。本项目对它们的每一处改动都记入 `VENDOR_NOTICE.md`。

## 检查

- `skills.spec_problems`（`scripts/validate_skills.py` 与 `tests/runtime/test_skills_spec.py` 对全部卡执行）：Agent Skills 规范字段、名字与长度、`metadata` 只含字符串，以及 `metadata.pack` 取上表之一。
- `tests/skills/test_card_structure.py`：对已设 `card-type` 的卡检查结构、长度、步骤与代码块、脚本引用与测试、失败码一致性和禁用模式；未设 `card-type` 的卡暂不检查。
- `tests/skills/test_script_contract.py`：技能脚本的公共契约。
- `tests/agent/test_prompt_no_task_terms.py`：已设 `card-type` 的 platform 卡及其 references 不得含回归题面与数据集的专名，不得含语料统计。
