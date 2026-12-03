# MSRyzen Linux 工具模块与受限工具管理

MSRyzen 将开源生物信息学工具按模块分发，随 `release.json` 提供统一的 SHA-256 校验与版本锁定；受许可限制的第三方商业或学术工具不随公开安装包分发，由用户自行合法获取后通过工具中心导入。

---

## 默认模块覆盖 Top-down 主流程，可选模块按需安装

| 模块 | 默认安装 | 依赖 | 包含工具 | 说明 |
| --- | --- | --- | --- | --- |
| `wine` | 是 | 无 | WoW64 Wine 11.23 + Wine Mono 11.3.0 | 免 root 在用户目录运行 Windows 工具，首次调用时自动初始化前缀 |
| `topdown` | 是 | `wine` | TopPIC Suite 1.8.1（`toppic`、`topfd`）、OpenMS 3.5.0（`flashdeconv`、`decoy-database`）、ProteoWizard 3.0.26058（`msconvert`） | 覆盖 Top-down 数据格式转换、去卷积与数据库检索；`msconvert` 含多厂商读取库 |
| `informed-proteomics` | 是 | `wine` | `PbfGen`、`ProMex`、`MSPathFinderT` 1.1.7867 | 覆盖 Top-down 特征提取与鉴定；含 Thermo RawFileReader 读取库 |
| `bottomup-open` | 否 | 无 | Philosopher 5.1.0、Sage 0.14.7、EasyPQP 0.1.59、Percolator 3.08 | 开源 Bottom-up 检索、重打分与定量工具 |
| `stats-r` | 否 | 无 | R 4.3.3 + Bioconductor `limma` 3.58.1 + `statmod` | 差异表达与统计分析环境 |
| `java21` | 否 | 无 | OpenJDK 21.0.9 | 运行 FragPipe 等 Java 工具所需运行时 |
| `dotnet8` | 否 | 无 | .NET Runtime 8.0.34 | 运行 MaxQuant 等 .NET 工具所需运行时 |

---

## 使用 `msryzen tools` 查看与安装可选模块

### 列出可用与已安装模块

```bash
msryzen tools list
```

输出会显示每个模块的版本、安装状态、依赖关系及涉及的厂商读取库标记。

### 安装指定模块

```bash
msryzen tools install bottomup-open
msryzen tools install stats-r --offline /path/to/offline-bundle
msryzen tools install topdown --mirror https://<镜像地址> --accept-vendor-licenses
```

`msryzen tools install` 会自动解析并先安装模块依赖（例如安装 `topdown` 时会先确保 `wine` 就绪），并在需要时提示确认厂商读取库许可。

---

## 受限工具由用户合法获取后通过 `msryzen tools import` 导入

MSFragger、IonQuant、diaTracer、FragPipe（含内置的 `percolator-to-pepxml` 与 TPP `PTMProphet`）、MaxQuant、DIA-NN 等受许可协议限制的工具不能随 MSRyzen 公开安装包再分发。

用户从原厂商或学术主页合法下载对应压缩包（`.zip` / `.tar.gz` / `.tar`）或已解压目录后，通过以下命令导入并注册到当前运行时：

```bash
msryzen tools import <file-or-dir>
msryzen tools import <file-or-dir> --accept-license --mirror https://<镜像地址>
msryzen tools import <file-or-dir> --accept-license --offline /path/to/offline-bundle
```

导入流程会校验文件摘要（SHA-256 白名单）、提示确认对应受限工具的许可条款（非交互模式可传 `--accept-license`）、自动检查并拉取所需运行时依赖（如 `java21` 或 `dotnet8`），并将工具登记到用户目录的 `tools/` 与运行时工具配置中；若服务正在运行，会自动触发后端重载，随后即可在界面或工作流中直接调用。
