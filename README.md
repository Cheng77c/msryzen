# MSRyzen

MSRyzen 是一个蛋白质组学分析助手。你在对话中描述分析目标，它会规划流程、调用质谱分析工具（如
TopPIC、Sage、MSFragger）完成计算，并解读结果。

- **用对话编排流程**：把分析意图转成可执行的工具流程（DAG），逐步运行、监控并解读产物；改参数、重跑都在对话里完成。
- **参数自动寻优**：AutoSearch 在真实数据上迭代试跑，自动寻找更好的搜索参数，而不是凭经验手工设定。
- **工具按需接入**：每个工具由一份工具包定义（`packs/`）描述。开源工具可在线获取或离线导入，商业工具由你自行获取后导入，每一步都需你确认。
- **操作受控**：越出工作区或不可撤销的操作须经你批准；Linux 上，智能体编写的脚本和自定义工具包在沙箱中运行。

## 安装

**Linux**（Ubuntu 22.04 / 24.04，x86_64）：免 root、免 Docker，安装到用户目录，在浏览器中使用。

```bash
curl -fsSL https://github.com/Cheng77c/msryzen/releases/latest/download/install.sh | bash
cd /path/to/my-project && msryzen start
```

**Windows**（x64）：从 [Releases](https://github.com/Cheng77c/msryzen/releases/latest) 下载
`Topdown-Desktop-<版本>-win-x64.zip`，解压后以普通用户身份运行 `MSryzen.exe`。

首次使用时在设置页配置模型（支持 Anthropic、Gemini 与 OpenAI 兼容接口）。

- 安装、离线部署、远程访问与故障排查：[docs/linux/INSTALL.md](docs/linux/INSTALL.md)
- 工具包与工具接入：[docs/linux/TOOLS.md](docs/linux/TOOLS.md)

## 架构

![MSRyzen 总体架构](docs/images/architecture.png)

前端（浏览器或 Windows 桌面版）连接同一个后端服务。后端用 LangGraph Server 同时承载 Agent 图和
HTTP API：Agent 负责理解意图、调用模型、发起工具调用；运行时负责调度作业、执行 DAG 和 AutoSearch；
工具服务按工具包定义拼装命令、运行外部程序并校验产物。作业记录和会话检查点保存在 SQLite 中，
分析产物写在你的工作区里（内部状态只写入 `.msryzen/`）。

每次对话请求都在下面这个循环里运行：

![Agent 循环](docs/images/agent-loop.png)

- **上下文压缩**：每一轮推理前都会先经过这一步，长对话不会撑爆模型的上下文窗口。
- **权限判定**：每次工具调用都要先过这一步：放行、交给你批准，或直接拒绝并告知模型。
- **收尾检查**：模型不再调用工具时，先检查回复是否完整；未通过就再进行一轮。

| 模块 | 代码位置 |
| --- | --- |
| Agent 图、权限、上下文压缩、记忆 | `topdown_agent/agent/` |
| HTTP API | `topdown_agent/api/` |
| 作业调度、DAG 执行、AutoSearch | `topdown_agent/runtime/` |
| 工具服务、执行与沙箱 | `topdown_agent/service/` |
| 工具包定义（每个工具一份） | `packs/<套件>/<版本>/` |
| 模型配置与适配 | `topdown_agent/models/` |
| Linux 命令行 `msryzen` | `topdown_agent/launcher/` |
| Web 前端 | `agent-chat-ui/` |

## 从源码运行

需要 Python 3.12、Node.js 与 pnpm。

```bash
pip install -r requirements.txt
langgraph dev                                   # 后端：Agent 图与 HTTP API

cd agent-chat-ui && pnpm install && pnpm dev    # 前端
```

入口由 `langgraph.json` 声明：Agent 图为 `studio_entry.py:graph`，HTTP API 为
`topdown_agent/api/app.py:app`。模型可在设置页配置，也可以把 `models.example.yaml` 复制为
`<state_dir>/config/models.yaml` 后修改；密钥用 `secret:<名称>` 或 `env:<变量>` 引用，不要写进配置文件。

运行测试：

```bash
pytest tests/
```

## 目录

```
topdown_agent/   后端：Agent、API、运行时、工具服务、命令行
packs/           工具包定义
agent-chat-ui/   Web 前端（Next.js）
templates/       官方工作流模板
deploy/          打包与发布脚本
docs/            安装与设计文档
tests/           测试
```

## 许可

本项目以 [Apache-2.0](LICENSE) 许可发布，第三方声明见 [NOTICE](NOTICE)。默认模块附带的厂商读取库仅限非商业用途，
运行 `msryzen --version` 可查看版本与厂商版权声明。

---

## English

MSRyzen is a proteomics analysis assistant. Describe your goal in chat; it plans the workflow, runs
mass-spectrometry tools (TopPIC, Sage, MSFragger and others) and explains the results. Search parameters
can be tuned automatically by AutoSearch on your own data.

**Linux** (Ubuntu 22.04 / 24.04, x86_64), browser UI, no root or Docker needed:

```bash
curl -fsSL https://github.com/Cheng77c/msryzen/releases/latest/download/install.sh | bash
cd /path/to/my-project && msryzen start
```

**Windows** (x64): download `Topdown-Desktop-<version>-win-x64.zip` from
[Releases](https://github.com/Cheng77c/msryzen/releases/latest), unzip, and run `MSryzen.exe` as a normal user.

Licensed under [Apache-2.0](LICENSE) (see [NOTICE](NOTICE)). Default modules bundle unmodified proprietary
vendor reader libraries for non-commercial use only; run `msryzen --version` to view vendor copyright notices.
