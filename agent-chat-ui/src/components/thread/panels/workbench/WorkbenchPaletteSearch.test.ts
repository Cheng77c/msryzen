import { describe, expect, it, vi } from "vitest";

import type { RegistryTool } from "@/lib/tool-registry/registry";
import { workbenchPalette } from "./WorkbenchPanel";

// 只测纯函数；X6 画布在 node 环境里装不起来，换成空壳。
vi.mock("sonner", () => ({ toast: { success: vi.fn(), error: vi.fn() } }));
vi.mock("./GraphCanvas", () => ({ GraphCanvas: () => null }));

const tool = (name: string, label: string, summary: string): RegistryTool =>
  ({
    name, label, summary, family: ["bottom-up", "rescoring"], version: "1", origin: "builtin",
    available: true, enabled: true,
  }) as unknown as RegistryTool;

const tools = [
  tool("percolator", "Percolator", "Rescoring with a semi-supervised SVM"),
  tool("msbooster", "MSBooster", "Deep-learning rescoring features"),
  tool("crystalc", "Crystal-C", "Precursor mass calibration"),
];

describe("工具面板搜索", () => {
  it("按显示名、标识或摘要匹配，忽略大小写与首尾空格", () => {
    expect(workbenchPalette(tools, "all", "  PERCO ").map((t) => t.id)).toEqual(["percolator"]);
    expect(workbenchPalette(tools, "all", "crystalc").map((t) => t.id)).toEqual(["crystalc"]);
    expect(workbenchPalette(tools, "all", "rescoring").map((t) => t.id)).toEqual(["percolator", "msbooster"]);
  });

  it("空查询不过滤；没有命中返回空列表", () => {
    expect(workbenchPalette(tools, "all", "")).toHaveLength(3);
    expect(workbenchPalette(tools, "all", "zzz")).toEqual([]);
  });
});
