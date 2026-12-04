MSRyzen 0.2.0-beta.1 是首个 Linux 内测版，适用于 Ubuntu 22.04 / 24.04 LTS（x86_64）。

## 安装

```bash
curl -fsSL https://github.com/Cheng77c/msryzen/releases/latest/download/install.sh | bash
```

- 安装到用户目录，无需 root 权限、Docker 或宿主机 Python；须以普通用户安装和运行（内置 PostgreSQL 不允许以 root 运行，安装器会拒绝 root）。
- 默认模块含厂商原始数据读取库（Thermo、Agilent、Bruker、SCIEX、Waters、Shimadzu），仅限非商业用途。安装时须确认厂商许可；无人值守安装请加 `--accept-vendor-licenses`。
- 离线安装：下载本页全部文件放入同一目录，执行 `bash install.sh --offline <目录>`。
- 详细说明见仓库 `docs/linux/INSTALL.md` 与 `docs/linux/TOOLS.md`。

## 本版内容

- 进入工作目录执行 `msryzen start`，按提示用一次性链接在浏览器中登录；无图形界面的服务器可经 `ssh -L` 远程使用。
- 随包提供 top-down 流程（msconvert、TopFD、TopPIC、FLASHDeconv、ProMex/MSPathFinderT）与结果查看器，以及 bottom-up 开源工具、R 统计与 Java/.NET 运行环境模块。
- MSFragger、IonQuant、diaTracer、DIA-NN、MaxQuant 因许可限制不随包分发，用户自行获取后用 `msryzen tools import <文件>` 导入。
- 不内置模型密钥：首次使用时在“设置 → 模型”中配置模型服务。
- `msryzen doctor` 自检运行环境、服务与工具；`msryzen update` 升级，新版本启动失败时自动回退。

## 已知问题

- 结果查看器会在工作目录下生成 `.viewer-derived/` 缓存目录。
- 首次在“设置 → 模型”中选用环境变量形式的密钥时，需按页面提示执行 `msryzen stop` 与 `msryzen start` 后生效。
- 通过目录路径把工作流运行目录导入结果查看器可能失败（缺少 mzML 映射）；请直接让智能体打开对应步骤的结果。
- 在等待批准时点击“停止”后再点击“批准并运行”，批准卡片会停留在“待批准”状态；此时请重新发送请求。

## 发布后更新

- 2026-12-03：替换 `install.sh`。以 root 执行安装或 `msryzen start` 时直接停止并提示改用普通用户；下载时显示阶段与进度条，遇到 GitHub 503 时退避重试；在源码目录中执行 `msryzen` 不再被当前目录遮蔽。运行时安装包未变。

## 许可

MSRyzen 以 Apache-2.0 许可发布；第三方组件的许可声明见安装目录 `app/licenses/THIRD-PARTY-NOTICES.txt`。
