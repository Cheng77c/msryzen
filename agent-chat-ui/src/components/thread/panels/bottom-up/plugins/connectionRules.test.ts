import { describe, expect, it } from "vitest";

import { translate, type Translator } from "@/i18n";
import {
  isConnectionAllowed,
  wouldCreateCycle,
  describeConnectionRejection,
} from "./connectionRules";

// 词典的键集合由 i18n 自己的测试盯着；这里只要一个中文翻译函数。
const tr: Translator = (key, params) => translate("zh", key, params);

// 附录 A — 全部从 templates/official/** (82 模板) 提取的 tool→tool 边，BU 工具范围
// (top-down 专属工具 pbfgen/promex/mspathfindert/topfd/toppic 已剔除)。
// AC-1：白名单必须是这些观测边的超集，否则会把官方模板自带的连线判为非法。
const OBSERVED_TEMPLATE_EDGES: ReadonlyArray<[string, string]> = [
  ["msconvert", "msfragger-closed"],
  ["philosopher-database", "philosopher-report"],
  ["msconvert", "ionquant"],
  ["philosopher-report", "ionquant"],
  ["msfragger-closed", "percolator"],
  ["msconvert", "percolator-to-pepxml"],
  ["msfragger-closed", "percolator-to-pepxml"],
  ["percolator", "percolator-to-pepxml"],
  ["percolator-to-pepxml", "philosopher-report"],
  ["philosopher-report", "tmtintegrator"],
  ["philosopher-database", "peptideprophet"],
  ["peptideprophet", "philosopher-report"],
  ["ptmprophet", "philosopher-report"],
  ["msconvert", "ptmshepherd"],
  ["philosopher-report", "ptmshepherd"],
  ["msfragger-closed", "peptideprophet"],
  ["percolator-to-pepxml", "ptmprophet"],
  ["msconvert", "diann"],
  ["crystalc", "peptideprophet"],
  ["msconvert", "crystalc"],
  ["msfragger-closed", "crystalc"],
  ["philosopher-database", "crystalc"],
  ["diatracer", "diann"],
  ["msconvert", "opair"],
  ["philosopher-report", "opair"],
  ["msconvert", "ptmprophet"],
  ["peptideprophet", "ptmprophet"],
  ["easypqp", "diann"],
  ["msconvert", "easypqp"],
  ["msfragger-closed", "philosopher-report"],
  ["peptideprophet", "easypqp"],
  ["philosopher-report", "easypqp"],
];

describe("isConnectionAllowed — 附录 A 超集 (AC-1)", () => {
  it.each(OBSERVED_TEMPLATE_EDGES)(
    "accepts observed template edge %s -> %s",
    (from, to) => {
      expect(isConnectionAllowed(from, to)).toBe(true);
    },
  );
});

describe("isConnectionAllowed — 附录 B 孤儿工具补全边", () => {
  it.each([
    ["msconvert", "msbooster"],
    ["msfragger-closed", "msbooster"],
    ["msbooster", "percolator"],
    ["peptideprophet", "iprophet"],
    ["peptideprophet", "proteinprophet"],
    ["percolator-to-pepxml", "iprophet"],
    ["percolator-to-pepxml", "proteinprophet"],
    ["iprophet", "proteinprophet"],
    ["iprophet", "philosopher-report"],
    ["msconvert", "diaumpire"],
    ["diaumpire", "msfragger-closed"],
  ] as const)("accepts %s -> %s", (from, to) => {
    expect(isConnectionAllowed(from, to)).toBe(true);
  });
});

describe("isConnectionAllowed — 附录 C philosopher freequant/labelquant/abacus", () => {
  it.each([
    ["philosopher-report", "freequant"],
    ["philosopher-report", "labelquant"],
    ["philosopher-report", "abacus"],
    ["msconvert", "freequant"],
    ["msconvert", "labelquant"],
    ["proteinprophet", "abacus"],
    ["iprophet", "abacus"],
    ["freequant", "abacus"],
    ["labelquant", "abacus"],
    ["labelquant", "tmtintegrator"],
  ] as const)("accepts %s -> %s", (from, to) => {
    expect(isConnectionAllowed(from, to)).toBe(true);
  });

  it.each([
    ["msconvert", "abacus"],           // abacus 不吃谱图
    ["msfragger-closed", "freequant"], // 定量必须先过 report(filter)
    ["freequant", "labelquant"],       // 两种定量不串联
    ["abacus", "tmtintegrator"],       // abacus 是终端
  ] as const)("rejects %s -> %s", (from, to) => {
    expect(isConnectionAllowed(from, to)).toBe(false);
  });
});

describe("isConnectionAllowed — 非法边硬拒绝", () => {
  it.each([
    ["msconvert", "tmtintegrator"], // 定量必须经 report
    ["diann", "philosopher-database"], // 反向/无意义
    ["ionquant", "msfragger-closed"], // 汇节点无出边
    ["tmtintegrator", "ionquant"],
    ["msfragger-closed", "ionquant"], // ionquant 父只能是 convert/report
    ["msfragger-closed", "diann"],
  ] as const)("rejects %s -> %s", (from, to) => {
    expect(isConnectionAllowed(from, to)).toBe(false);
  });

  it("allows database -> msfragger so parameter injection is explicit in the DAG", () => {
    expect(
      isConnectionAllowed("philosopher-database", "msfragger-closed"),
    ).toBe(true);
  });

  it("rejects proteinprophet -> philosopher-report (O3：report 不吃 protXML)", () => {
    expect(isConnectionAllowed("proteinprophet", "philosopher-report")).toBe(false);
  });

  it("proteinprophet 只有 abacus 一条出边（combined.prot.xml）", () => {
    for (const to of [
      "philosopher-report",
      "ionquant",
      "tmtintegrator",
      "iprophet",
    ]) {
      expect(isConnectionAllowed("proteinprophet", to)).toBe(false);
    }
    expect(isConnectionAllowed("proteinprophet", "abacus")).toBe(true);
  });

  it("abacus 是终端节点（无出边）", () => {
    for (const to of ["philosopher-report", "ionquant", "tmtintegrator"]) {
      expect(isConnectionAllowed("abacus", to)).toBe(false);
    }
  });

  it("rejects unknown tools", () => {
    expect(isConnectionAllowed("nope", "msfragger-closed")).toBe(false);
    expect(isConnectionAllowed("msconvert", "nope")).toBe(false);
  });
});

describe("wouldCreateCycle", () => {
  it("detects a direct back-edge", () => {
    const edges = [{ from: "a", to: "b" }];
    expect(wouldCreateCycle(edges, "b", "a")).toBe(true);
  });

  it("detects a transitive cycle", () => {
    const edges = [
      { from: "a", to: "b" },
      { from: "b", to: "c" },
    ];
    expect(wouldCreateCycle(edges, "c", "a")).toBe(true);
  });

  it("allows a forward edge that does not close a loop", () => {
    const edges = [
      { from: "a", to: "b" },
      { from: "b", to: "c" },
    ];
    expect(wouldCreateCycle(edges, "a", "c")).toBe(false);
  });

  it("self edge is a cycle", () => {
    expect(wouldCreateCycle([], "a", "a")).toBe(true);
  });
});

describe("describeConnectionRejection", () => {
  // 显示名映射（测试里够用即可）。
  const label = (t: string) =>
    ({ msconvert: "msconvert", peptideprophet: "PeptideProphet",
       "msfragger-closed": "MSFragger (closed)", proteinprophet: "ProteinProphet",
       percolator: "Percolator" } as Record<string, string>)[t] ?? t;
  const noFlags = { isSelf: false, isDuplicate: false, isCycle: false };

  it("链路白名单外：解释不衔接 + 推荐源工具的合法下游", () => {
    const r = describeConnectionRejection("msconvert", "peptideprophet", noFlags, label, tr);
    expect(r.message).toContain("不能作为");
    expect(r.message).toContain("PeptideProphet");
    // 推荐必须列出 msconvert 真实允许的下游（如 MSFragger）
    expect(r.suggestion).toBeDefined();
    expect(r.suggestion).toContain("可以连到");
    expect(r.suggestion).toContain("MSFragger (closed)");
  });

  it("终端节点作源：说明是流程终点、无推荐", () => {
    // 举例用的"终端"随白名单演进换过两轮：proteinprophet 有了 abacus 出边，
    // ionquant 有了 tmtintegrator 出边（isoquant 的 psm.tsv）。tmtintegrator
    // 是链路真正的末端。
    const r = describeConnectionRejection("tmtintegrator", "peptideprophet", noFlags, label, tr);
    expect(r.message).toContain("终点节点");
    expect(r.suggestion).toBeUndefined();
  });

  it("成环优先于白名单文案", () => {
    const r = describeConnectionRejection(
      "peptideprophet", "msfragger-closed",
      { ...noFlags, isCycle: true }, label, tr);
    expect(r.message).toContain("循环依赖");
  });

  it("重复边", () => {
    const r = describeConnectionRejection(
      "msconvert", "msfragger-closed",
      { ...noFlags, isDuplicate: true }, label, tr);
    expect(r.message).toContain("已经存在");
  });

  it("自连", () => {
    const r = describeConnectionRejection(
      "percolator", "percolator", { ...noFlags, isSelf: true }, label, tr);
    expect(r.message).toContain("连到它自己");
  });

  it("优先级：自连 > 重复 > 成环", () => {
    const r = describeConnectionRejection(
      "msconvert", "msconvert",
      { isSelf: true, isDuplicate: true, isCycle: true }, label, tr);
    expect(r.message).toContain("它自己");
  });
});
