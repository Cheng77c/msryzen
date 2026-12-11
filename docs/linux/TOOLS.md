# MSRyzen Linux 工具包与可选运行时模块管理

MSRyzen 已将分析工具统一迁入声明式工具包（`packs/<套件>/<版本>/`）：安装包不再捆绑分析工具模块，而是随包预装基础开源工具离线包；其余开源工具按情况 ① 通过离线包或直链获取，商业/受限许可工具由用户自行合法获取后按情况 ②/③ 链接或引导接入。

---

## 预装开源工具离线包（开箱可用）

Linux 安装包内含 `app/packs-offline/`，在安装与首次启动时自动通过 `python -m topdown_agent.service.tool_supply import-offline` 校验并导入到工具根目录（`<data_dir>/tools/<套件>/<版本>/`，只读时回退 `<state_dir>/tools/`）：

- `toppic-suite@1.8.1`（`topfd`、`toppic`）
- `sage@0.14.7`（`sage`）

完整清单由 `packs/_release/preinstall.yml` 声明。

---

## 可选语言与兼容层运行时模块

以下 4 个运行时模块均为可选（非默认安装），用于满足依赖 Wine、R、Java 或 .NET 的外部工具：

| 模块 | 默认安装 | 依赖 | 包含内容 | 说明 |
| --- | --- | --- | --- | --- |
| `wine` | 否 | 无 | WoW64 Wine 11.23 + Wine Mono 11.3.0 | 免 root 在用户目录运行需兼容层的 Windows 程序 |
| `stats-r` | 否 | 无 | R 4.3.3 + Bioconductor `limma` 3.58.1 + `statmod` | 差异表达与统计分析环境 |
| `java21` | 否 | 无 | OpenJDK 21.0.9 | 运行 Java 工具所需运行时 |
| `dotnet8` | 否 | 无 | .NET Runtime 8.0.34 | 运行 .NET 工具所需运行时 |

---

## 使用 `msryzen tools` 查看与安装可选运行时模块

### 列出可用与已安装模块

```bash
msryzen tools list
```

### 安装指定运行时模块

```bash
msryzen tools install java21
msryzen tools install stats-r --offline /path/to/offline-bundle
msryzen tools install wine --mirror https://<镜像地址>
```

---

## 获取与接入其他分析工具（情况 ① / ② / ③）

- **情况 ①（开源离线包 / 公开直链）**：在对话或工具接入流程中通过 `register_toolpack(action='acquire')` 批准获取，或使用 CLI 导入离线包目录：

```bash
python -m topdown_agent.service.tool_supply import-offline /path/to/packs-offline \
  --state-dir ~/.local/state/msryzen --tools-root ~/.local/share/msryzen/tools
```

- **情况 ② / ③（本机已安装或需登录/许可的商业工具）**：MSFragger、IonQuant、diaTracer、MaxQuant、DIA-NN、ProteoWizard 等不可再分发工具由用户从官方页面自行下载并接受许可，随后通过对话中的 `register_toolpack(action='detect' / 'link')` 或设置页引导流程（`/api/tools/guided/batch`）完成校验、版本确认与登记。
