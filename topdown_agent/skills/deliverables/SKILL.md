---
name: deliverables
description: >-
  交付物（Artifact）的登记与组织：完整分析、端到端任务收尾与目标模式结案默认交付单一自包含 HTML 报告（analysis_report.html），状态、单问或失败解释只在对话里回答；登记前先写完并校验；改已登记的文件要出新版本。需交付分析报告或用户要文件、图表、可下载结果时加载。
metadata:
  pack: platform
  card-type: procedure
  index-line: "交付物的登记与组织：何时做成文件、报告用单一自包含 HTML、先写完校验再登记、改动出新版本"
  last-updated: "2026-11-20"
  sources: "design/L5-design.md §6（P1、P2、P4）；design/L5-skills-scripting.md §4.1；create_artifact、edit_artifact 的工具描述"
  scripts.render_report.py.result-params: "--input"
compatibility: "Python 3.12"
---

# 交付物

## 何时使用

- 默认交付报告：一次完整的实验结果分析、端到端任务收尾或目标模式结案时，默认交付一份自包含 HTML 报告（`analysis_report.html`：叙述、内联 SVG 图与表格都在这一份文件里），用 `render_report.py` 渲染或按其约定自行生成，并用 `create_artifact` 登记；不以 Markdown 作为最终报告（md 可作中间草稿，不登记为最终报告）。
- 用户要文件、图表或可下载的结果，或结果本身就是用户需要拿走的文件（流程方案、参数对比、配置、诊断报告、整理过的数据表、图、脚本、代码文件、自包含的交互页面）。交付物是通用的交付面，不限于实验分析。
- 预算或刹车逼近收尾时：先用 `create_artifact` 登记已有的报告（哪怕不完整，标题注明“未完成”），再写收尾说明；收尾回复没有工具，来不及登记的报告文件由平台登记并标注 “auto-registered at budget end”。
- 不适用：状态查询、单个指标问题、失败解释或简短确认，直接在对话里回答，不出报告。
- 已完成实验的分析流程与证据纪律见 `result-analysis`；本卡只管交付物怎样登记与组织。

## 调用哪个脚本

| 做什么 | 调用 | 产出 |
| --- | --- | --- |
| 汇集报告证据 | 按分析或用户需求准备报告 JSON，字段见 `render_report.py --help` | 摘要、实验概览、QC、结果、风险、方法、下一步与限制中的实有内容 |
| 渲染 HTML 报告 | 用 `bash` 运行 `scripts/render_report.py --input <报告 JSON>` | 一份带内联 SVG、可折叠章节的 `analysis_report.html` |
| 发布 | 检查生成文件与证据，放到工作区所需位置后调用 `create_artifact` | 可预览和下载的成品 |

按分析证据选章节。表格首行提供列名，图使用内联 SVG，仅引用页面内的资源。
报告语言用 `--lang zh|en` 指定（默认 `zh`），章节标题与 html lang 随之切换。

### 报告 JSON 结构与最小示例

- `title`（可选，非空字符串）：报告标题；省略时默认“实验结果分析报告”。
- `sections`（必填，对象）：键仅限 `summary`、`overview`、`qc`、`results`、`risks`、`method`、`next_steps`、`limitations`；空对象 `{}` 会被跳过，至少须有一个非空章节。
- 每个章节仅允许以下字段：
  - `paragraphs`（可选，字符串数组）：正文段落，空白串会被跳过。
  - `table`（可选，二维数组）：首行为列名，每行列数须与表头一致；至少 2 行才会输出表格。
  - `svg`（可选，字符串）：静态内联 `<svg>` 片段。
  - `svg_title`（可选，字符串）：图题；缺省时由章节名生成默认图题，并写入 SVG 的 `<title>`。
- 输出目录通过 `--out-dir` 指定（默认 `/tmp/deliverables`），生成 `analysis_report.html`。

```json
{
  "title": "分析报告",
  "sections": {"summary": {
    "paragraphs": ["结果要点。"],
    "table": [["项目", "指标"], ["A", 1]],
    "svg": "<svg viewBox='0 0 80 24'><rect width='80' height='24' fill='#edf3f6'/><text x='6' y='16' font-size='12'>A: 1</text></svg>"
  }}
}
```

### 内联 SVG 白名单与限制

- 根节点须为 `<svg>`（支持默认 SVG 命名空间，`xlink:href` 会转为 `href`）；禁用 `style`、`class`、脚本、渐变或未列标签/属性。
- **允许标签（16）**：`svg`, `g`, `defs`, `clipPath`, `use`, `path`, `rect`, `line`, `circle`, `ellipse`, `polygon`, `polyline`, `text`, `tspan`, `title`, `desc`
- **允许属性（38）**：`id`, `viewBox`, `width`, `height`, `x`, `y`, `dx`, `dy`, `x1`, `x2`, `y1`, `y2`, `cx`, `cy`, `r`, `rx`, `ry`, `d`, `points`, `transform`, `fill`, `fill-opacity`, `stroke`, `stroke-width`, `stroke-opacity`, `stroke-linecap`, `stroke-linejoin`, `stroke-dasharray`, `clip-path`, `opacity`, `text-anchor`, `dominant-baseline`, `font-family`, `font-size`, `font-weight`, `role`, `aria-label`, `href`
- **引用与涂色约束**：`href` 仅限文内 `#<id>`；`fill`、`stroke`、`clip-path` 仅限颜色值（禁止在其中使用非局部 `url(...)`）或文内 `url(#<id>)`。

## 结果怎么解读

### 选择与告知

- 完整分析、端到端收尾、目标模式结案、用户要求或结果本身须拿走时做成交付物；状态查询、单个指标、失败解释与简短确认只在对话里回答，不出报告。不向用户提登记工具、内部路径或描述符。
- 不发布草稿文件、未整理的日志、密钥、同一内容的重复格式或不完整的输出。

### 登记

- 写完后确认成品非空、格式可解析，再用 `create_artifact` 登记。
- 登记后在对话里简要给出要点，完整内容交给交付物卡片，不在对话里重贴同样的内容。
- 已登记的文本交付物要改时出新版本，不悄悄覆盖已登记的文件：小处改动用 `edit_artifact`（同时更新工作区里的源文件）；大段重写或重新生成后，对同一路径再调一次 `create_artifact`，得到新版本。未改动的文件不重复登记。

### 报告与组合

- 报告默认做成一份自包含 HTML（`analysis_report.html`），把全部报告内容放进这一份：叙述渲染进页面，图以内联 SVG 嵌入，数据、样式和脚本都放在本地，不依赖 CDN 或远程运行时；不以 Markdown 作为最终报告。
- 叙述、图表和控件构成一个整体时，用一份复合 HTML，不拆成几张零散的卡片。
- 只有用户明确要求，或文件确有单独复用、下载的价值时，才另出独立图片或表格文件；md 可作中间草稿，但不登记为最终报告。
- 有多个独立成品时，按报告、主要可视化、精炼表格的顺序呈现。每份只登记一次，不设每轮数量上限。
- 按证据与用户需求选章节，略过无证据的章节、空表与占位文字。方法段只列影响结论的参数，建议按优先级排列。
- 关系图和分布图适合内联在报告中。同一关系适合交互时可优先给可交互的图，按数据提供搜索、筛选、悬停或阈值控件。可执行页面须在本轮生成并校验，无法可靠重建时用静态图或表。
- 每张图都要有图题或图注，写明图的类型与要点（如“火山图：…”“Venn 图：…”“MLC2v EIC：…”），SVG 带 `<title>` 或 `aria-label`；手拼 HTML 同样适用。
- HTML 报告里不放打印、保存或下载按钮，需要打印时用浏览器自带功能。
- 关键后台任务仍在运行时不提前登记等待或占位版本；到达终态后再从当前运行目录重新读取结果和主表，重跑图表和报告脚本，清除残留占位提示和旧数字后再对同一路径调用 `create_artifact` 发布新版。
- 更新已有报告时核对全正文、参数表、图表与方法描述，不只改摘要，使新版各节口径与当前结果一致。

## 失败码含义

| 码 | 来自 | 含义 | 下一步 |
| --- | --- | --- | --- |
| `INVALID_REPORT` | `render_report.py` | 输入、章节或 SVG 无法渲染 | 核对 JSON 字段及图形引用 |
| `OUT_PATH_OUTSIDE_WORKSPACE` | `render_report.py` | 输出路径越界 | 使用工作区相对路径或 `/tmp` |
| `OUTPUT_WRITE_FAILED` | `render_report.py` | 无法写入报告 | 检查输出目录 |
