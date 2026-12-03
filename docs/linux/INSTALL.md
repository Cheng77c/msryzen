# MSRyzen Linux 安装与使用指南

本文档适用于 **Ubuntu 22.04 / 24.04 LTS（x86_64）** 环境。MSRyzen 采用用户目录免 root 安装，运行时全部通过浏览器访问，不依赖 Docker 或宿主机 Python。

---

## 一条命令在线安装到用户目录

在终端中执行以下脚本（极简 Ubuntu 容器或服务器需预装 `curl` 或 `wget`），安装器会自动校验平台、下载核心运行时与默认工具模块、校验 SHA-256 摘要，并将入口脚本写入 `~/.local/bin/msryzen`：

```bash
curl -fsSL https://github.com/Cheng77c/msryzen/releases/latest/download/install.sh | bash
```

若安装后命令行提示找不到 `msryzen`，将 `~/.local/bin` 加入 `PATH`：

```bash
export PATH="$HOME/.local/bin:$PATH"
```

---

## 国内镜像与离线环境同样可用

### 使用下载镜像

通过 `--mirror` 指定镜像基地址（需同时提供 `release.json` 及各载荷文件）：

```bash
curl -fsSL https://<镜像地址>/install.sh | bash -s -- --mirror https://<镜像地址>
```

### 离线安装

将包含 `release.json`、核心载荷（`core.tar.gz`、`viewer-env.tar.gz`、`app.tar.gz`、`chatui.tar.gz`、`viewer.tar.gz`、`bundle.json`、`files.sha256`）及所需模块压缩包的离线目录拷贝至目标机器后执行：

```bash
bash /path/to/offline-bundle/install.sh --offline /path/to/offline-bundle
```

---

## 安装含厂商读取库的模块前需确认非商业许可

默认安装包含 `wine`、`topdown`（含 ProteoWizard `msconvert`）与 `informed-proteomics` 模块。这些工具附带 Thermo、Agilent、Bruker、SCIEX、Waters、Shimadzu 等厂商的原始数据读取库，**仅限非商业用途**。

- 交互式安装（含终端下执行 `curl -fsSL ... | bash`）时，安装器会通过终端列出需接受的厂商许可摘要及完整协议目录，输入 `y` 确认后继续。
- 无终端的非交互式或无人值守安装时，须显式传入 `--accept-vendor-licenses`：

```bash
curl -fsSL https://github.com/Cheng77c/msryzen/releases/latest/download/install.sh | bash -s -- --accept-vendor-licenses
bash install.sh --offline /path/to/offline-bundle --accept-vendor-licenses
```

完整许可文本随安装包存放在 `~/.local/share/msryzen/runtime-<版本>-<摘要>/app/licenses/` 及各模块目录下的 `licenses/`；运行 `msryzen --version` 可随时查看当前版本、运行时摘要及厂商版权声明。

---

## 进入工作区即可启动服务并配置模型

### 首次启动

进入待分析数据所在的工作目录并启动服务：

```bash
cd /path/to/my-project
msryzen start
```

也可直接指定工作区路径：`msryzen start /path/to/my-project`。启动器会在后台拉起 PostgreSQL、proteo-viewer、后端 API 与前端四个进程。在桌面环境中，浏览器会自动打开一次性登录地址；无图形环境请参见下一节。

常用生命周期命令：

| 命令 | 作用 |
| --- | --- |
| `msryzen status` | 查看监管进程与四个子服务状态 |
| `msryzen open` | 生成新的一次性登录链接并在浏览器打开 |
| `msryzen stop` | 停止全部服务 |
| `msryzen --version` | 查看版本、运行时摘要与厂商版权声明 |

### 模型配置

安装包不包含任何 API Key。首次打开浏览器后，若尚未配置可用模型，界面会引导进入设置页面填写模型提供商、模型名称与密钥；配置保存在用户状态目录（默认为 `~/.local/state/msryzen/`）下，与具体项目工作区隔离。

若模型配置引用了环境变量密钥（`env:<变量名>`）或需要通过代理访问模型服务（`HTTP_PROXY`、`HTTPS_PROXY`、`ALL_PROXY`、`NO_PROXY` 及对应小写形式），须在执行 `msryzen start` 的同一终端中先导出相应变量（启动器会自动在 `NO_PROXY` 中保留 `127.0.0.1,localhost` 以确保本机服务通信不受影响）。变更环境变量或代理设置后，请依次执行 `msryzen stop` 与 `msryzen start` 使新配置生效。

---

## 无图形界面的远程服务器通过 SSH 端口转发访问

在没有 `DISPLAY` 或 `WAYLAND_DISPLAY` 的 Ubuntu 服务器上执行 `msryzen start` 时，启动器不会尝试拉起本地浏览器，而是在终端输出如下信息：

1. 本地转发命令：

```bash
ssh -L <端口>:127.0.0.1:<端口> <用户名>@<服务器地址>
```

2. 转发建立后在本地浏览器打开的一次性登录 URL。

服务仅监听服务器本机的 `127.0.0.1` 回环地址，并通过一次性登录码交换 `HttpOnly` 会话 Cookie 与同源校验保护本地服务，无需对外暴露端口。

---

## 升级失败自动回退上一代运行时，卸载可按需保留数据

### 升级与回退

```bash
msryzen update
```

支持 `--mirror <url>`、`--offline <dir>` 与 `--accept-vendor-licenses`。升级采用 `current.json` 双代次机制：新版本切换后若启动或健康检查失败，启动器会自动切回上一代运行时并恢复服务。

### 卸载

```bash
msryzen uninstall                # 删除运行时、工具模块与 ~/.local/bin/msryzen，保留状态与数据
msryzen uninstall --purge-state  # 经确认后一并清理用户状态目录
```

---

## 故障排查优先运行自检并查看服务日志

### 运行环境自检

```bash
msryzen doctor
```

`doctor` 会依次检查运行时完整性、文件权限、PostgreSQL Unix 套接字路径、端口可用性、已安装工具模块、服务状态与模型配置。注意：Wine 前缀（`wine-prefix`）在首次 `msryzen start` 时初始化；首次启动前运行 `doctor` 会将 `wine-prefix` 及依赖 Wine 的工具标记为 `SKIP`（待首次启动创建），不影响自检返回正常状态，首次启动后再次运行即可全部校验通过。

### 查看与跟踪日志

```bash
msryzen logs                     # 查看各服务近期日志
msryzen logs backend -n 200      # 查看后端最近 200 行日志
msryzen logs supervisor -f       # 实时跟踪监管进程日志
```

可选服务名称：`postgres`、`viewer`、`backend`、`frontend`、`supervisor`。
