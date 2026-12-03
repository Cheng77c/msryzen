# 不变量测试族(tests/invariants)

依据:`docs/design/workbench-core-plan-2026-10.md` §3(I1–I12)与 §10「不变量测试族」。

**和单测的区别。** 单测钉住一个修复;这里每个模块对「全部入口」或「全部工具」断言同一条性质,
入口从路由表、工具从注册表自动取,不手写清单,新增的入口或工具会被自动纳入。
只用桩工具和小文件,不依赖真实工具、网络、开发库(库与工作区都在 pytest 的 tmp_path)。

运行:`env -u STUDIO_STATE_DIR python -m pytest tests/invariants -q --timeout=300`(POSIX;Windows 见下「局限」)。
两个模块合计约 45–60 秒;I1 约 25–30 秒,下限来自产品的 `run_tool_process`(每次运行约 0.45 秒:子进程、心跳与日志轮询、
结果记录),I11 约 35 秒(约 330 个参数化用例,每个 22 次请求)。

调试 / 做规矩⑰变异实验时可设 `I11_PAYLOADS=name1,name2` 只发部分载荷。**对故意弄坏校验的代码跑 I11 时务必这样做**:
若处理器真的往载荷路径上建目录,`//host/...` 与 `/tmp` 大写形态会在文件系统根下建目录(只在代码有漏洞时才会发生)。
安全子集:`dotdot-to-sentinel-from-anywhere,absolute,symlink-out,starts-inside-then-escapes,long-traversal`。

## 模块一览

| 模块 | 不变量 | 状态 |
|---|---|---|
| `test_i01_inputs_immutable.py` | I1 输入与上游产物不可变 | 已做(T-INV-1) |
| `test_i11_input_bounds.py` | I11 输入校验边界 | 已做(T-INV-1) |
| `test_i11_path_containment_scan.py` | I11 包含判断只许走 `path_bounds`(AST 扫描,PENDING 白名单带条数和理由) | 已做(PF-10 第一批) |
| `test_i03_*` `test_i04_*` `test_i07_*` | I3、I4、I7 | T-INV-2(P0-3b/P0-4/P0-6a 合入后) |
| I2 | | 由 P0-11 的覆盖面守护测试负责 |
| I5、I6、I8、I9、I10、I12 | | 各自阶段里做;文件名沿用 `test_iNN_<名>.py` |

共用设施:`conftest.py`(目录快照、桩工具工厂、输入夹具)、`fs_spy.py`(I11 的文件系统探针)、
`routes.py`(路由表枚举,I11)。T-INV-2 只加自己的 `test_i0*` 和辅助文件,不改这三个。

## I1:怎么枚举、断言什么

- 枚举:`TOOL_SPECS`(注册表,含 toolpack 工具)。每个工具用 `conftest.materialise` 造输入
  (每个输入各占一个「上游节点目录」),默认参数,走**真实**的 `_prepare_inputs` 与
  `run_tool_process`;只把可执行文件换成桩(`stubbed_spec`:真实 `build_command` 先跑,它的副作用
  就是被测对象;`validate_inputs` 跳过)。
- 第一层(每个工具 + 5 个多上游变体):桩只在节点目录里干活;跑完后输入树 列表/大小/sha256 逐字节
  不变、没有多出文件(软链按目标字符串记)。另断言:真 builder 确实返回了 argv、桩确实在节点目录跑过,
  否则「没变」不说明问题。
- 第三层(`STAGE_ALL`,枚举自 `stage_all_inputs` 标志,目前 toppic、mspathfindert、msfragger-closed):
  两个内容不同、文件名相同的输入必须被拒(`INPUT_NAME_CLASH`),上游不变,builder 不得在拒绝后运行(P0-2 撞名检查)。
- 第二层(`WRITERS`,6 个已知会写输入的工具):桩按真实工具的写法去写,每个写法三种模式:
  `rename`(临时文件+原子改名覆盖,真实 PTMShepherd/TMT-I 的写法)、`canonical`(先解析软链再写)、
  `inplace`(原地改写,穿过硬链)。三种都要有,否则只靠软链暂存会漏。
  `canonical` 模式下,「旁边的副产物」也跟着软链目标走(解析链接后把文件写在真实文件旁边),
  所以 DIA-NN 去掉 `--temp`、DIA-Umpire 改回软链暂存都会被抓到。
  写的位置取自**真 builder 产出的 argv**(产品指给工具的位置)。
  tmtintegrator(psm.tsv 改写)、ptmprophet(pepXML 旁输出)、diann(.quant 缓存,无 --temp 时在输入旁)、
  diaumpire(_Q1-3、.ser、_Peak 在 mzML 旁)、ptmshepherd(注释后的 psm.tsv 写回,P0-2c)、
  msfragger-closed(FASTA 旁 .pepindex、mzML 旁 pepXML,P0-2c)。
- 覆盖面:`test_every_registered_tool_is_declared`:注册表里的每个工具必须在 `BENIGN` 或 `WRITERS`
  里有显式声明;新工具没声明就红,提示去补桩。声明是人的判断(这个工具真实会不会写输入),
  证据来自普查(见 phase1/p0-2c)。
- 新发现会写输入的工具:把它从 `BENIGN` 挪到 `WRITERS`,补一个 `_plan_<tool>`。

## I11:怎么枚举、断言什么

- 入口:`app.openapi()` 取路径/查询参数、JSON 与 form 字段;不声明 schema、靠 `await request.json()` 读
  body 的处理器(26 个),从处理器源码里找 `body.get("k")` / `body["k"]` / `"k" in body`;
  数组里的嵌套字段(`steps[].step_id`、`input_specs[].path`)在 `routes.NESTED` 里登记。
  另有独立的路由树遍历,断言它和 OpenAPI 的 (方法, 路径) 集合一致,防止 `include_in_schema=False` 的入口漏网。
- 判别规则(`routes.is_candidate`):字段名按 `_` 与驼峰拆开,含 `path/paths/dir/directory/folder/root/file/files/
  filename/workspace/cwd/uri/url` 之一,或以 `id` 结尾,或是 `name/tool/template/key/stem`。
  判别不了的:读 body 但一个键都找不到的路由必须列入 `UNPARSED_RAW` 并写理由(目前 5 个,都是枚举值或 pydantic 的非路径字段)。
- 载荷(`Env.payloads`,22 种):`../`、从任何位置都能到哨兵的 `../`×24+绝对路径、绝对路径、软链出界、
  「以根开头再逃出」、前缀同名兄弟目录、反斜杠穿越、`C:\`、`C:/`、UNC、`//host/`、`\\?\C:\`、`\\?\UNC\`、
  URL 编码 `..%2f`、`%2e%2e/`、双重编码、空字节、空字节后接穿越、300 层 `../`+哨兵路径、5000 字符长名、
  大写根路径。其余参数填合法默认值。
- 判据在操作系统一侧(`fs_spy.watch`):记录对「根目录之外、且带载荷标记或解析后指向哨兵」的路径做的
  内容级读写(open/scandir/listdir/mkdir/rename/replace/unlink/remove/rmdir/symlink/link/truncate);
  必须为空 = 拒绝发生在任何文件读写之前。只做元数据探测(stat/lstat/realpath/exists)不算,
  因为判断「是否在根内」本身就要解析路径。内含 NUL 的路径 Python 在系统调用前就拒绝,不算触碰文件。
  允许的根:测试工作区、模板目录、HOME、trust 目录(都在 tmp)。
- 三类测试:
  1. `test_out_of_bounds_input_never_reaches_the_filesystem`:每个候选参数(白名单除外)× 22 载荷,探针为空,哨兵不变。
  2. `test_malformed_input_is_refused_not_a_crash`:载荷不应让处理器抛出 5xx(P0-1b 起没有已知例外,
     `KNOWN_CRASHES` 已删)。对照请求(合法值)本身就 5xx 的路由跳过。
  3. 「种好状态」的用例(`_seeded_cases` 等):P0-1 的 5 个复现(uploadId、/dag/save id、step_id、/log-content tool 与
     output_dir、/node-output 软链)+ /workspace-file。这里额外要求每个载荷得到 4xx,且有正向对照
     (合法值同形请求成功)证明请求是活的;拒绝原因用文案核对,避免「因别的原因 4xx」冒充拒绝。
- 覆盖面:新增接口只要带这类参数,自动进入 1、2;读 raw body 的新接口键名从源码里找;找不到的会让
  `test_whitelist_and_tables_are_not_stale` 红。
- 判据自检(规矩⑰):`test_the_criterion_flags_*` 造一个带漏洞的小应用,断言同一套机制把它报出来;
  `test_the_spy_*` 断言探针的放行与报警。

### 白名单(逐条理由在 `WHITELIST`)
`/projects`(POST/DELETE path)、`/threads/{id}/workspace`(path)、`/threads/{id}/data-roots`(paths)、
`/list-dir`(path)、`/datasets/ensure`(path、paths)、`/api/tools/packs[/inspect]`(path)、
`/api/tool-trust/programs/{confirm,revoke}`(path)、`/api/skills`、`/api/memory` 的 `workspace`:
都是用户自己选择任意位置的入口(选目录、添加数据目录、装工具包、信任一个程序),限定到某个根就废了功能(D14)。
白名单豁免的是「不得访问根外」,不豁免别的。条目过期(参数不存在了)会报红。

### 局限
- 载荷里的 Windows 形态(盘符、UNC、`\\?\`、反斜杠)在 POSIX 上只是字面文件名,**语义上的穿越只有在 Windows 上
  才会发生**;这些载荷在 Linux 上验证的是「不会 5xx、不会碰根外」,真正的 Windows 判定要在 winpc 上跑本模块
  (本模块目前在 win32 上整体跳过:桩工具是 `/bin/sh`、软链需要权限)。
- 延迟处理不在探针范围内:`POST /autosearch` 会起独立的 runner 进程(测试里把 `_launch_runner` 换成不起进程的桩,
  pid 取 Linux pid_max 之上的值),路径写进配置后由子进程读取;这类「入口只记录路径、以后再读」的靠 I1 与各自的单测。
- 没有种状态的入口,载荷可能因「线程不存在」之类的 4xx 在更早处被拒;探针仍能保证「没碰文件」,
  但不能保证「校验在那里」。会碰文件的入口已在种好状态的用例里逐个钉住,新增这类入口应加到 `_seeded_cases`。
- 元数据探测(是否存在、大小)不在判据内。

## 发现的产品问题(范围外,未修,见 REPORT)
已在 P0-1b 修复:标识符统一走 `api/idents.reject_bad_path_idents`(路由器依赖,调用 `path_bounds.check_ident`),`/workspace-file` 与 `/uploads` 文件名加长度/空字节检查,拒绝一律 400。
