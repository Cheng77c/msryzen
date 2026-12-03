import { describe, expect, it } from "vitest";

import { translate, type Translator } from "@/i18n";
import { describeResolvedInput } from "./provenance";
import type { ResolvedInput } from "../hooks/useDagTabStatus";

// 词典的键集合由 i18n 自己的测试盯着；这里只要一个中文翻译函数。
const t: Translator = (key, params) => translate("zh", key, params);

const base: ResolvedInput = {
  files: ["/ws/x.mzML"], source_step_id: "msconvert",
  source_tool: "msconvert", wiring: "edge", role: "谱图",
};

describe("describeResolvedInput", () => {
  it("edge → 上游节点徽章 + kind=upstream", () => {
    const d = describeResolvedInput(base, t);
    expect(d.kind).toBe("upstream");
    expect(d.label).toBe("msconvert");
  });

  it("param_injection → 参数注入文案 + kind=param", () => {
    const d = describeResolvedInput({
      ...base, wiring: "param_injection",
      source_step_id: "phdb", source_tool: "philosopher-database", role: "搜索库",
    }, t);
    expect(d.kind).toBe("param");
    expect(d.label).toContain("philosopher-database");
    expect(d.label).toContain("参数注入");
  });

  it("exposure → 外部数据集 + kind=external", () => {
    const d = describeResolvedInput({
      ...base, wiring: "exposure", source_step_id: null, source_tool: null, role: "谱图",
    }, t);
    expect(d.kind).toBe("external");
    expect(d.label).toBe("外部数据集");
  });
});
