/**
 * 漂移测试：显示名字典必须覆盖 agent 的每一个工具。
 *
 * 后端的 `TOOL_POLICY` 是唯一的工具清单。这里读仓内那份 Python 原文把键取出来，
 * 与 `TOOL_DISPLAY` 逐个比对——**不写死工具个数**：写死的话新增一个工具只会让计数
 * 断言变红，看不出漏的是哪一个；逐个比对才会把名字报出来。
 *
 * 路径按本文件所在目录（`__dirname`）解析，不依赖 vitest 的 cwd——从仓库根
 * 用 `--root agent-chat-ui` 启动时 cwd 不是 `agent-chat-ui/`，按 cwd 拼会读错文件。
 */
import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

import { en } from "./en";
import { translate } from "./index";
import {
  FALLBACK_TOOL_KEY,
  TOOL_DISPLAY,
  toolResultCount,
  toolSummary,
} from "./tool-names";
import { zh } from "./zh";

const REGISTRY = path.resolve(
  __dirname,
  "../../../topdown_agent/agent/tool_registry.py",
);

/** 从后端原文里取 `TOOL_POLICY` 的键。 */
function backendToolNames(): string[] {
  const source = fs.readFileSync(REGISTRY, "utf8");
  const marker = "TOOL_POLICY: dict[str, ToolPolicy] = {";
  const start = source.indexOf(marker);
  if (start < 0) throw new Error(`没在 ${REGISTRY} 里找到 ${marker}`);
  // 字典以顶格的 "}" 收尾（`OP_POLICY` 在它之后另起一份）。
  const rest = source.slice(start + marker.length);
  const end = rest.indexOf("\n}");
  if (end < 0) throw new Error("TOOL_POLICY 没有找到收尾的 }");
  const body = rest.slice(0, end);
  return [...body.matchAll(/^\s*"([a-z0-9_]+)":\s*ToolPolicy/gm)].map((m) => m[1]);
}

const t = (key: Parameters<typeof translate>[1], params?: Record<string, string | number>) =>
  translate("zh", key, params);

describe("工具显示名字典", () => {
  const backend = backendToolNames();

  it("解析出的工具清单像话（解析器自身的哨兵）", () => {
    // 不是对工具个数的断言：只保证正则没有整个失灵而让后面的比对空跑变绿。
    expect(backend.length).toBeGreaterThan(20);
    expect(backend).toContain("bash");
    expect(backend).toContain("read_file");
  });

  it("每个后端工具都有显示名", () => {
    const missing = backend.filter((name) => !(name in TOOL_DISPLAY));
    expect(missing, `字典缺这些工具的显示名：${missing.join(", ")}`).toEqual([]);
  });

  it("字典里没有后端已经不存在的工具", () => {
    const stale = Object.keys(TOOL_DISPLAY).filter((name) => !backend.includes(name));
    expect(stale, `字典里这些工具后端已没有：${stale.join(", ")}`).toEqual([]);
  });

  it("每条显示名在中英两份词典里都有非空译文", () => {
    const keys = [
      FALLBACK_TOOL_KEY,
      ...Object.values(TOOL_DISPLAY).map((d) => d.key),
    ];
    for (const key of keys) {
      expect(zh[key], `zh[${key}]`).toBeTruthy();
      expect(en[key], `en[${key}]`).toBeTruthy();
    }
  });

  it("显示名里不出现函数名", () => {
    for (const [name, display] of Object.entries(TOOL_DISPLAY)) {
      // 只查带下划线的：`terminal` 这类单词本来就是英文里的正常用词，
      // "Use a terminal session" 不是在暴露内部标识。
      if (!name.includes("_")) continue;
      expect(zh[display.key].toLowerCase()).not.toContain(name);
      expect(en[display.key].toLowerCase()).not.toContain(name);
    }
  });

  it("摘要用到的计数文案也在词典里", () => {
    for (const display of Object.values(TOOL_DISPLAY)) {
      if (display.summary?.from === "listCount") {
        expect(zh[display.summary.key]).toBeTruthy();
        expect(en[display.summary.key]).toBeTruthy();
      }
    }
  });
});

describe("行内摘要", () => {
  it("路径只显示末段，默认的 '.' 不显示", () => {
    expect(toolSummary("read_file", { file_path: "runs/2026/summary.tsv" }, t)).toBe(
      "summary.tsv",
    );
    expect(toolSummary("list_directory", { dir_path: "." }, t)).toBeNull();
  });

  it("命令与代码只取首行", () => {
    expect(toolSummary("bash", { commands: "ls -la\ncat a.txt" }, t)).toBe("ls -la");
    expect(
      toolSummary("python_kernel", { action: "exec", code: "import numpy\nprint(1)" }, t),
    ).toBe("import numpy");
  });

  it("委派只取第一句", () => {
    expect(
      toolSummary("task", { instruction: "核对质控指标。随后汇总成表。" }, t),
    ).toBe("核对质控指标");
  });

  it("列表参数显示条数，计划显示完成数", () => {
    expect(toolSummary("edit_workflow", { ops: [{}, {}, {}] }, t)).toBe("3 处改动");
    expect(
      toolSummary(
        "update_plan",
        {
          items: [
            { step: "一", status: "completed" },
            { step: "二", status: "pending" },
          ],
        },
        t,
      ),
    ).toBe("1/2 项已完成");
  });

  it("运行流程的摘要只说用户认得的：整张流程，而不是内部枚举 all / single", () => {
    expect(toolSummary("run_workflow", { action: "start", scope: "all" }, t)).toBe("整张流程");
    expect(toolSummary("run_workflow", { action: "start", scope: "single", step_id: "s1" }, t)).toBeNull();
  });

  it("没有登记摘要来源的工具不编内容", () => {
    expect(toolSummary("visualize", { action: "prepare" }, t)).toBeNull();
  });

  it("认不出的工具没有摘要", () => {
    expect(toolSummary("brand_new_tool", { anything: "x" }, t)).toBeNull();
  });
});

// 这三种数量是从后端返回的**文本格式**里数出来的（那些工具不返回带计数字段的
// 信封）。下面的样本与 `topdown_agent/agent/tools/file_ops.py` 的输出一字不差，
// 格式一改这里就红。
describe("结果里的数量", () => {
  it("读取行数，截断说明那行不算", () => {
    expect(toolResultCount("readLines", "     1\ta\n     2\tb\n     3\tc")).toBe(3);
    expect(
      toolResultCount(
        "readLines",
        "     1\ta\n     2\tb\n… [output truncated; continue with offset=3]",
      ),
    ).toBe(2);
    expect(toolResultCount("readLines", "[empty file, or no content at this offset]")).toBe(0);
  });

  it("搜索匹配数，截断时把省略掉的那些加回来", () => {
    expect(toolResultCount("searchMatches", "a.mzML\nb.mzML")).toBe(2);
    expect(
      toolResultCount(
        "searchMatches",
        "a.mzML\nb.mzML\n…\n[+8 more matches truncated — narrow the pattern to see them]",
      ),
    ).toBe(10);
    expect(
      toolResultCount("searchMatches", "No files matched pattern '*.raw' under ."),
    ).toBe(0);
  });

  it("目录条目数不算标题那行", () => {
    expect(
      toolResultCount(
        "directoryEntries",
        "Contents of . (relative to workspace root):\nruns/\na.txt\t12 bytes",
      ),
    ).toBe(2);
    expect(toolResultCount("directoryEntries", "(empty directory)")).toBe(0);
  });

  it("失败信封不给数量", () => {
    const failed = '{"error_code": "FILE_NOT_FOUND", "message": "m", "next_step": "n", "ok": false}';
    expect(toolResultCount("readLines", failed)).toBeNull();
    expect(toolResultCount(undefined, "     1\ta")).toBeNull();
  });
});
