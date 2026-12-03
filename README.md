# Top-down Proteomics Agent

用 LLM Agent 编排质谱蛋白质组学的数据分析流水线，并对搜索参数做闭环自动寻优。

用户用自然语言描述分析意图，Agent 负责把它翻译成一条可执行的工具 DAG（msconvert →
TopFD → TopPIC …），逐节点提交、监控、解读结果；参数不由人拍脑袋定，而是由一个
六阶段推理循环在真实数据上迭代搜索。

---

## 三条主线

| 主线 | 一句话 | 代码入口 |
| --- | --- | --- |
| **Agent 架构** | LangGraph 多节点编排 + 集中式权限门 + 多级上下文压缩 + 记忆系统 | `topdown_agent/agent/graph.py` |
| **AutoSearch 自动调参** | 12 轴参数空间上的六阶段闭环搜索，真跑 TopPIC 迭代 | `topdown_agent/runtime/experimentalist/` |
| **测试与质量工程** | 347 个测试文件 + L3 Agent 行为评测体系 | `tests/`、`scripts/e2e/agent_behavior/` |

逐文件的代码地图见 **[docs/CODE-TOUR.md](docs/CODE-TOUR.md)**。

---

## 架构

```mermaid
flowchart TB
    UI["前端 agent-chat-ui<br/>双面板 DAG 编辑器 (X6)"]

    subgraph LG["Agent 层 · LangGraph"]
        direction LR
        heal["heal_messages<br/>修复孤儿 tool-pair"]
        compact["compact<br/>L1/L2 上下文压缩"]
        reason["reason<br/>LLM 推理"]
        gate["gate<br/>权限判定"]
        approval["await_approval<br/>人工审批中断"]
        tools["tools<br/>55 个工具"]
        heal --> compact --> reason --> gate
        gate --> approval
        gate --> tools
        tools -. 回环 .-> compact
    end

    subgraph API["API 层 · FastAPI"]
        direction LR
        r1["drafts / dag / runs"]
        r2["sweeps / trees"]
        r3["logs / artifacts"]
    end

    subgraph RT["Runtime 层"]
        direction LR
        jm["JobManager<br/>作业调度"]
        dr["dag_runner<br/>DAG 执行"]
        st["store<br/>持久化"]
        ex["experimentalist<br/>AutoSearch 闭环"]
    end

    SVC["ToolService<br/>工具规格 / 命令行拼装 / 产物校验"]
    BIN["外部工具<br/>TopPIC · TopFD · FragPipe · MSFragger · MaxQuant"]

    UI <-->|SSE 流式| LG
    LG --> API
    API --> RT
    RT --> SVC
    SVC --> BIN
```

---

## 规模

| | |
| --- | --- |
| 后端 Python | 194 文件 / 51,549 行 |
| 前端 TypeScript | 290 文件 |
| 测试 | 347 个测试文件 |
| Agent 工具 | 55 个（分组懒加载 + 逐工具权限策略） |
| 提交历史 | 998 commits |

---

## Linux 原生安装（Ubuntu 22.04 / 24.04 x86_64）

免 root、免 Docker 安装到用户目录，浏览器直接访问：

```bash
curl -fsSL https://github.com/Cheng77c/msryzen/releases/latest/download/install.sh | bash
cd /path/to/my-project && msryzen start
```

- 安装、镜像、离线部署、`ssh -L` 远程访问与故障排查：[docs/linux/INSTALL.md](docs/linux/INSTALL.md)
- 工具模块与受限工具导入：[docs/linux/TOOLS.md](docs/linux/TOOLS.md)
- 维护者发版清单：[docs/linux/RELEASE-CHECKLIST.md](docs/linux/RELEASE-CHECKLIST.md)

### Linux Quick Start (English)

MSRyzen is open source under the **Apache-2.0** license (see [LICENSE](LICENSE) and [NOTICE](NOTICE)) and supports **Ubuntu 22.04 / 24.04 LTS (x86_64)** with a browser-only UI:

```bash
curl -fsSL https://github.com/Cheng77c/msryzen/releases/latest/download/install.sh | bash
cd /path/to/my-project && msryzen start
```

Default modules bundle unmodified proprietary vendor reader libraries for non-commercial use only; run `msryzen --version` to view version and vendor copyright notices.

---

## 运行

```bash
pip install -r requirements.txt

# 模型配置（<state_dir>/config/models.yaml，参考 models.example.yaml）可通过 Settings 页完成，
# 或手动复制到 $STUDIO_STATE_DIR/config/models.yaml 并配置 secret:<name> / env:<VAR>
cp .env.deploy.example .env.studio         # 填对应的环境变量

langgraph dev                              # Agent 服务
cd agent-chat-ui && pnpm install && pnpm dev   # 前端
```

图定义入口 `studio_entry.py:graph`，HTTP 路由挂在 `topdown_agent/api/app.py:app`，
两者都由 `langgraph.json` 声明。

跑测试：

```bash
pytest tests/                       # 全量
pytest tests/agent tests/runtime    # 只跑 Agent 与 Runtime 层
```

演示预设通过 `STUDIO_DEMO_PRESETS` 指定的 JSON 配置，并支持以下容量设置：

`presets` 中原有实时条目的格式不变；可添加双语 `note` 显示运行说明。已完成会话使用
`kind: "example"` 和已有的 `thread_id`，不需要提示文件或源工作区；`duration_minutes`
与双语 `model` 为可选项。例如：

```json
{
  "workspace_root": "/path/to/demo-copies",
  "presets": [
    {
      "id": "completed-example",
      "kind": "example",
      "thread_id": "11111111-1111-1111-1111-111111111111",
      "title": {"zh": "已完成示例", "en": "Completed example"},
      "description": {"zh": "查看完整过程", "en": "View the complete process"},
      "duration_minutes": 12,
      "model": {"zh": "模型说明", "en": "Model information"}
    },
    {
      "id": "live-demo",
      "title": {"zh": "实时运行", "en": "Live run"},
      "description": {"zh": "启动实时运行", "en": "Start a live run"},
      "duration_minutes": 30,
      "prompt_file": "/path/to/prompt.txt",
      "workspace": "/path/to/source",
      "note": {"zh": "长任务，可能只完成部分步骤", "en": "Long task; partial completion is possible"}
    }
  ]
}
```

示例会话须已存在并保留完整记录。会话按配置中的 ID 精确识别并限制为只读；清单属于
项目级数据，其写入也受示例工作区保护。为避免影响其他会话，应为示例使用独立工作区。
接口只公开卡片所需字段，不返回配置中的服务器路径。

实时预设可用 `prompt_files` 指定题面语言，例如 `"prompt_files": {"zh": "/path/to/zh.txt", "en": "/path/to/en.txt"}`。
原有的 `prompt_file` 仍表示英文题面；可以与 `prompt_files` 同时使用，后者的同语言配置优先。
界面语言对应的题面未配置或文件不存在时，使用已有的另一种语言题面，并在预设卡上标明题面语言；回复语言仍跟随界面语言。

| 配置项 | 默认值 | 作用 |
| --- | --- | --- |
| `max_concurrent` | 不限制 | 同时运行的演示会话上限。缺省、`null` 或 `0` 表示不限制：演示卡立即开始，追问立即受理；填写正整数时启用上限与排队（下列 `max_queue*` 仅此时生效）。 |
| `max_queue` | 20 | 等待请求数（含后续请求）达到此值时拒绝新的演示启动。 |
| `max_queue_per_address` | 3 | 每个来源地址可排队的演示启动请求上限。 |
| `request_ttl_seconds` | 3600 | 已开始或失败的启动请求记录保留时间。 |
| `start_recovery_timeout_seconds` | 600 | 启动回执中断后，查询运行状态的最长等待时间。 |

队列已满时返回 HTTP 429。来源地址使用 ASGI 客户端地址；通过代理部署时，应正确配置
服务端的可信代理处理。调度器本身不解析转发头。

---

## 目录

```
topdown_agent/
  agent/          LangGraph 编排、工具、权限、压缩、记忆        12.3k 行
  runtime/        作业调度、DAG 执行、持久化、AutoSearch 闭环   19.3k 行
  service/        工具规格与执行契约（specs.py 是单一事实源）   11.5k 行
  api/            FastAPI 路由                                  3.2k 行
  analysis/       结果解读与指标计算                            2.2k 行
agent-chat-ui/    Next.js 前端（top-down / bottom-up 双面板）
tests/            单元与集成测试
scripts/          研究脚本、E2E 驱动、一次性数据处理
docs/             架构、设计与接口文档
templates/        FragPipe / MaxQuant 等工作流模板
deploy/           Docker 与 Bohrium 镜像分发
```

## 约定

- **密钥永不入库**：`providers*.yaml` 里的 `api_key` 一律写 `${ENV_VAR}`，实际值放
  `.env.studio`（已 gitignore）。
- **工具规格单一事实源**：任何外部工具的参数、命令行拼装、产物校验都只在
  `topdown_agent/service/specs.py` 声明一次，Agent 侧与执行侧都从这里派生。
- **AutoSearch 参数轴同理**：`runtime/experimentalist/knobs.py` 同时决定「模型能提议
  什么」和「执行器能跑什么」，让「提得出但跑不了」在结构上无法表达。
