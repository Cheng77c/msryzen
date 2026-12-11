import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import { RunSummary } from "./run-summary";
import { LangProvider } from "@/i18n";
import { loadRegistry, resetToolRegistry } from "@/lib/tool-registry/registry";
import { finishedResults, inputs, jointStatus } from "./fixtures.test";
import { toRunView } from "./run-view";

async function seedTopDownRegistry() {
  vi.stubGlobal(
    "fetch",
    vi.fn(async () =>
      new Response(
        JSON.stringify({
          rev: "r-sum",
          tools: [
            {
              name: "topfd",
              label: "TopFD",
              summary: "",
              family: ["top-down", "deconvolution"],
              version: "1.8.1",
              origin: "builtin",
              available: true,
              unavailable_reason: null,
              multi_parent: "single",
              inputs: [],
              outputs: [],
              declared_inputs: [{ role: "spectra", type: "mzml" }],
              declared_outputs: [
                { pattern: "*.msalign", type: "msalign.ms2" },
                { pattern: "*.feature", type: "feature.ms2" },
              ],
            },
            {
              name: "toppic",
              label: "TopPIC",
              summary: "",
              family: ["top-down", "search-engine"],
              version: "1.8.1",
              origin: "builtin",
              available: true,
              unavailable_reason: null,
              multi_parent: "single",
              inputs: [],
              outputs: [],
              declared_inputs: [{ role: "spectra", type: "msalign.ms2" }],
              declared_outputs: [{ pattern: "*_proteoform.tsv", type: "proteoform_tsv" }],
            },
          ],
          invalid: [],
        }),
        { status: 200 },
      ),
    ),
  );
  await loadRegistry(null, true);
}

beforeEach(async () => {
  await seedTopDownRegistry();
});

afterEach(() => {
  cleanup();
  resetToolRegistry();
  vi.unstubAllGlobals();
});
beforeAll(() => {
  // recharts' ResponsiveContainer needs it; jsdom has none.
  globalThis.ResizeObserver ??= class {
    observe() {}
    unobserve() {}
    disconnect() {}
  } as unknown as typeof ResizeObserver;
});

describe("RunSummary", () => {
  it("加载中显示骨架", () => {
    render(<RunSummary view={null} status={null} loading />);
    expect(screen.getByTestId("summary-loading")).toBeTruthy();
  });

  it("运行中：主数字是较基线的增量，旁注选参半区计数，给出当前块与换块条件", () => {
    const inp = inputs();
    render(<RunSummary view={toRunView(inp)} status={inp.status} loading={false} />);
    expect(screen.getByTestId("headline").textContent).toBe("+15");
    expect(screen.getByText("较基线（选参半区）")).toBeTruthy();
    expect(screen.getByText("选参半区计数 45，基线 30")).toBeTruthy();
    expect(screen.getByTestId("block-line").textContent).toBe("当前调整 topfd，本块第 2 轮，已 1 轮无改进；再 1 轮无改进将转到 toppic。");
    expect(screen.getByText("目标 60（选参半区），还差 15")).toBeTruthy();
    expect(screen.getByTestId("trust-warnings").textContent).toContain("1 次 TopFD 改动");
  });

  it("结束且验证完成：主数字是全部谱图复跑的计数，并标明采纳的是哪个", () => {
    const inp = inputs({ status: jointStatus({ state: "COMPLETED" }), results: finishedResults("tuned") });
    render(<RunSummary view={toRunView(inp)} status={inp.status} loading={false} />);
    expect(screen.getByTestId("headline").textContent).toBe("84");
    expect(screen.getByText("全部谱图复跑 · 采纳调优配置")).toBeTruthy();
    expect(screen.queryByTestId("block-line")).toBeNull();
  });
});


describe("exploratory result summary", () => {
  it.each([
    ["zh", "低深度探索结果，未经独立验证", "全部谱图选参 · 采纳调优配置"],
    ["en", "Low-depth exploratory result; not independently validated", "All-spectra selection · tuned configuration adopted"],
  ])("shows the result and actual selection in %s", async (lang, warning, caption) => {
    localStorage.setItem("td.lang", lang);
    const results = finishedResults("tuned");
    results.verification = { ...results.verification!, validation: "none", low_depth_exploratory: true } as typeof results.verification;
    const inp = inputs({ status: jointStatus({ state: "COMPLETED", validation: "none" }), results });
    render(<LangProvider><RunSummary view={toRunView(inp)} status={inp.status} loading={false} /></LangProvider>);
    expect(await screen.findByText(warning)).toBeTruthy();
    expect(screen.getByText(caption)).toBeTruthy();
    localStorage.clear();
  });
});
