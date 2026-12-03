# MSRyzen Linux 发版检查清单

本文档面向项目维护者，规范 Linux（Ubuntu 22.04 / 24.04 x86_64）正式版与内测版的构建、校验、冒烟验收与发布流程。

---

## 1. 在干净的 Ubuntu 22.04 容器中构建核心载荷与工具模块

构建前确认工作区无未提交修改（`build-core.sh` 会拒绝脏树）。

1. **构建核心载荷与许可包**（在宿主机执行，内部自动拉起 `ubuntu:22.04` 隔离容器；`VIEWER_SRC` 支持目录或 `.tar` 归档，代理环境可传入 `HTTP_PROXY`/`HTTPS_PROXY` 及已校验的 `MICROMAMBA_BIN`）：

```bash
BUNDLE_VERSION=<版本号> \
VIEWER_SRC=/path/to/proteo-viewer \
OUT_DIR=/path/to/dist/linux-core \
CACHE_DIR=/path/to/cache \
  deploy/linux/build-core.sh
```

`inner-build.sh` 会同步调用 `deploy/linux/generate_licenses.py`，将 `LICENSE`、`NOTICE`、`THIRD-PARTY-NOTICES.txt` 及 Python/Node/运行时许可文本打入 `app.tar.gz` 的 `licenses/` 目录，并生成 `bundle.json` 与 `files.sha256`。

2. **构建工具模块**：

若 TopPIC 或 Percolator 源码包有更新，先在 Ubuntu 22.04 容器中重编基础 tarball：

```bash
deploy/linux/modules/build_ubuntu2204_tarballs.sh /path/to/work
```

按模块依次构建并输出 `<module>-<digest>.tar.gz`、`.sha256` 与 `<module>-module.json`：

```bash
deploy/linux/modules/build-module.sh wine --out-dir /path/to/dist/linux-modules --cache-dir /path/to/cache
deploy/linux/modules/build-module.sh topdown --out-dir /path/to/dist/linux-modules --cache-dir /path/to/cache \
  --wintools /path/to/wintools.tar --toppic-tar /path/to/toppic-suite-1.8.1-ubuntu22.04-x86_64.tar.gz
deploy/linux/modules/build-module.sh informed-proteomics --out-dir /path/to/dist/linux-modules \
  --wintools /path/to/wintools.tar
deploy/linux/modules/build-module.sh bottomup-open --out-dir /path/to/dist/linux-modules --cache-dir /path/to/cache \
  --percolator-tar /path/to/percolator-3.08-ubuntu22.04-x86_64.tar.gz
deploy/linux/modules/build-module.sh stats-r --out-dir /path/to/dist/linux-modules --cache-dir /path/to/cache
deploy/linux/modules/build-module.sh java21 --out-dir /path/to/dist/linux-modules --cache-dir /path/to/cache
deploy/linux/modules/build-module.sh dotnet8 --out-dir /path/to/dist/linux-modules --cache-dir /path/to/cache
```

---

## 2. 组装并校验 `release.json` 与门禁测试

1. **组装 `release.json`**（默认自动并入 `deploy/linux/restricted-tools.json`，可用 `--restricted` 指定覆盖）：

```bash
python3 deploy/linux/make-release.py assemble \
  --bundle /path/to/dist/linux-core/bundle.json \
  --module /path/to/dist/linux-modules/wine-module.json \
  --module /path/to/dist/linux-modules/topdown-module.json \
  --module /path/to/dist/linux-modules/informed-proteomics-module.json \
  --module /path/to/dist/linux-modules/bottomup-open-module.json \
  --module /path/to/dist/linux-modules/stats-r-module.json \
  --module /path/to/dist/linux-modules/java21-module.json \
  --module /path/to/dist/linux-modules/dotnet8-module.json \
  --out /path/to/dist/release.json
```

2. **校验 `release.json` 架构与所有载荷体积**：

```bash
python3 deploy/linux/make-release.py validate /path/to/dist/release.json
```

`validate` 接受位置参数 `release.json`（无 `--release` 选项）并校验清单架构；另需检查发布目录中单个载荷文件体积不超过 GitHub Releases 2 GiB 上限，且 `app/licenses/` 与各模块 `licenses/` 齐全。

3. **运行合入门禁与自动化测试**：

```bash
bash scripts/gate/premerge.sh master --skip-tests
pytest tests/deploy/ tests/launcher/
```

---

## 3. 在干净虚拟机上完成发版冒烟验收矩阵

正式发布前须在全新 Ubuntu 22.04 与 Ubuntu 24.04 虚拟机（桌面版与服务器版）上逐项实测并记录结果：

| 验收项 | 覆盖条件 | 预期结果 |
| --- | --- | --- |
| 在线与离线安装 | Ubuntu 22.04 / 24.04 各一次 | `install.sh` 校验通过，无 root 报错，`msryzen --version` 输出版本号与厂商声明 |
| 中文与空格路径 | 安装目录或工作区含中文及空格 | `start`、工具执行与产物读取均正常 |
| 门禁与沙箱基线 | 无凭证访问 / 一次性码换 Cookie | 无凭证返回 401，登录后返回 200；`STUDIO_SANDBOX_PROFILE=desktop` 生效 |
| 升级与自动回退 | 从上一版升级，并模拟新版启动失败 | 正常升级成功；失败场景自动回退上一代运行时并恢复可用 |
| 异常状态恢复 | 端口冲突、重复 `start`、强杀监管进程后再 `start` | 提示清晰或干净接管，不残留孤儿进程或损坏状态 |
| 远程无图形环境 | 无 `DISPLAY` 的服务器 + `ssh -L` | 打印正确转发命令与一次性登录链接，本地浏览器可正常操作 |
| 端到端分析任务 | 真实模型完成一次 Top-down 任务（`msconvert` → `TopFD` → `TopPIC`） | 任务跑通并在 viewer 中正常打开结果 |
| 受限工具导入 | `msryzen tools import` 导入合法 MSFragger / MaxQuant 副本 | 摘要校验通过并跑通 Bottom-up 小任务 |

---

## 4. 发布载荷与同步国内镜像

1. 将 `deploy/linux/install.sh`、`release.json`、核心 5 个载荷、`bundle.json`、`files.sha256` 及所有模块 `.tar.gz` / `.sha256` 上传至主发布源（GitHub Releases，与 `install.sh` 中 `DEFAULT_RELEASE_BASE_URL` 保持一致）。
2. 将上述完全一致的文件集合同步至国内镜像，核对镜像上的 `release.json` SHA-256 与主发布源一致。
3. 使用干净容器执行一次 `install.sh --mirror <镜像地址> --accept-vendor-licenses` 与一次 `--offline` 安装复验，启动一次服务（`msryzen start` 完成首次 `wine-prefix` 初始化）后再运行 `msryzen doctor`，确认下载、校验与自检全部通过。
