import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";

import { LANG_STORAGE_KEY, LangProvider } from "@/i18n";
import type { DagCompare } from "@/lib/dag-compare";
import real from "@/lib/__fixtures__/dag-compare.real.json";
import { ComparePane, type CompareTarget } from "./ComparePane";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  window.localStorage.clear();
});

const target: CompareTarget = {
  threadId: "t1", tabIds: ["tab_a", "tab_b"], baseline: "tab_a", refresh: "00",
  titles: { tab_a: "Tab tab_a", tab_b: "Tab tab_b" },
};
const clone = () => JSON.parse(JSON.stringify(real)) as DagCompare;

function serve(doc: DagCompare | { status: number; body: unknown }) {
  const f = vi.fn(async () => {
    if ("status" in doc) return { ok: false, status: doc.status, json: async () => doc.body } as Response;
    return { ok: true, status: 200, json: async () => doc } as Response;
  });
  vi.stubGlobal("fetch", f);
  return f;
}
const show = (t = target) =>
  render(<LangProvider><ComparePane target={t} onBaselineChange={() => {}} onClose={() => {}} /></LangProvider>);
const metric = (name: string) =>
  screen.getAllByTestId("compare-metric").find((r) => r.getAttribute("data-metric") === name)!;

describe("ComparePane", () => {
  it("shows each member's number and the backend's difference where the numbers are comparable", async () => {
    serve(clone());
    show();
    await screen.findByTestId("compare-metrics");
    const fdr = metric("psm@fdr");
    expect(fdr.getAttribute("data-comparable")).toBe("true");
    expect(within(within(fdr).getByTestId("compare-cell-tab_a")).getByText("224")).toBeTruthy();
    expect(within(fdr).getByTestId("compare-cell-tab_b").textContent).toContain("219");
    expect(within(fdr).getByTestId("compare-delta").textContent).toBe("-5");
    expect(within(metric("psm@all_hits")).getByTestId("compare-delta").textContent).toBe("0");
  });

  it("lists the numbers of a metric whose cut-off differs but gives no difference, with the reason", async () => {
    serve(clone());
    show();
    await screen.findByTestId("compare-metrics");
    const row = metric("proteoform@cutoff");
    expect(row.getAttribute("data-comparable")).toBe("false");
    expect(row.textContent).toContain("14");
    expect(row.textContent).toContain("9");
    expect(within(row).queryByTestId("compare-delta")).toBeNull();
    expect(within(row).getByTestId("compare-why").textContent).toContain("截断阈值不同");
  });

  it("gives no difference even when the backend sent one for a row it marked not comparable", async () => {
    const d = clone();
    const m = d.metrics.find((x) => x.metric === "psm@fdr")!;
    m.comparable = false;
    m.reasons = ["SCOPE_DIFFERS"];
    serve(d);
    show();
    await screen.findByTestId("compare-metrics");
    expect(within(metric("psm@fdr")).queryByTestId("compare-delta")).toBeNull();
  });

  it("shows the parameter that differs with the value on each side, and the member that shares the baseline's run", async () => {
    serve(clone());
    show();
    await screen.findByTestId("compare-params");
    const rows = screen.getAllByTestId("compare-param-row");
    expect(rows.length).toBe(2);
    const report = screen.getAllByTestId("compare-step").find((s) => s.getAttribute("data-step") === "report")!;
    const row = within(report).getByTestId("compare-param-row");
    expect(row.getAttribute("data-param")).toBeTruthy();
    expect(row.textContent).toContain("Tab tab_b");
    const shared = screen.getAllByTestId("compare-reuse-row").filter((r) => r.getAttribute("data-shared") === "true");
    expect(shared.length).toBeGreaterThan(0);
    expect(shared[0].textContent).toContain("共用同一次运行");
  });

  it("shows the overlap counts of a pair, and withholds them when the overlap is incomplete", async () => {
    const d = clone();
    serve(d);
    const { unmount } = show();
    await screen.findByTestId("compare-overlap");
    const first = screen.getAllByTestId("compare-overlap-item")[0];
    expect(within(first).getByTestId("overlap-both").textContent).toBe("205");
    expect(within(first).getByTestId("overlap-only-a").textContent).toBe("19");
    expect(within(first).getByTestId("overlap-only-b").textContent).toBe("14");
    unmount();
    d.overlap[0].complete = false;
    serve(d);
    show();
    await screen.findByTestId("compare-overlap");
    const again = screen.getAllByTestId("compare-overlap-item")[0];
    expect(within(again).getByTestId("compare-overlap-incomplete")).toBeTruthy();
    expect(within(again).queryByTestId("overlap-both")).toBeNull();
  });

  it("a member whose run is still going shows its state and no number or difference", async () => {
    const d = clone();
    d.members[1].run = { job_group_id: "gB", state: "RUNNING" };
    serve(d);
    show();
    await screen.findByTestId("compare-metrics");
    expect(screen.getByTestId("compare-run-tab_b").textContent).toContain("运行中，暂无结果");
    const fdr = metric("psm@fdr");
    expect(within(fdr).getByTestId("compare-cell-tab_b").textContent).toBe("—");
    expect(within(fdr).queryByTestId("compare-delta")).toBeNull();
  });

  it("names the dataset check and the backend's warnings", async () => {
    const d = clone();
    d.dataset_check = { same: false, basis: "manifest", detail: "样本清单版本不一致" };
    d.warnings = [{ code: "FACT_COVERAGE_PARTIAL", message: "psm@fdr of step report: a fact was not read in full" }];
    serve(d);
    show();
    expect((await screen.findByTestId("compare-dataset")).textContent).toContain("数据集不同");
    expect(screen.getByTestId("compare-warnings").textContent).toContain("FACT_COVERAGE_PARTIAL");
  });

  it("a timeout is a message with a retry, not an empty table; retry asks again", async () => {
    vi.stubGlobal("fetch", vi.fn(async (_u: string, init: RequestInit) =>
      new Promise((_r, rej) => {
        init.signal?.addEventListener("abort", () => rej(new DOMException("a", "AbortError")));
      })));
    vi.useFakeTimers();
    try {
      show();
      await vi.advanceTimersByTimeAsync(15_001);
    } finally {
      vi.useRealTimers();
    }
    const err = await screen.findByTestId("compare-error");
    expect(err.getAttribute("data-kind")).toBe("timeout");
    expect(err.textContent).toContain("对比超时");
    expect(screen.queryByTestId("compare-metrics")).toBeNull();
    const f = serve(clone());
    fireEvent.click(screen.getByTestId("compare-retry"));
    await screen.findByTestId("compare-metrics");
    expect(f).toHaveBeenCalledTimes(1);
  });

  it("a refusal shows the backend's reason", async () => {
    serve({ status: 404, body: { message: "TAB_CLOSED" } });
    show();
    const err = await screen.findByTestId("compare-error");
    expect(err.textContent).toContain("HTTP 404");
    expect(err.textContent).toContain("TAB_CLOSED");
  });

  it("changing the baseline is reported to the caller", async () => {
    serve(clone());
    const onBaselineChange = vi.fn();
    render(<LangProvider><ComparePane target={target} onBaselineChange={onBaselineChange} onClose={() => {}} /></LangProvider>);
    await screen.findByTestId("compare-metrics");
    fireEvent.change(screen.getByTestId("compare-baseline"), { target: { value: "tab_b" } });
    expect(onBaselineChange).toHaveBeenCalledWith("tab_b");
  });
});

describe("ComparePane: review fixes (fix1)", () => {
  it("1. no aligned step is not reported as equal parameters", async () => {
    const d = clone();
    d.steps = [];
    serve(d);
    show();
    await screen.findByTestId("compare-params");
    expect(screen.getByTestId("compare-no-steps").textContent).toBe("没有可对齐的步骤");
    expect(screen.getByTestId("compare-params").textContent).not.toContain("各图参数一致");
  });

  it("1. comparable is decided by the comparable field alone", async () => {
    const d = clone();
    const m = d.metrics.find((x) => x.metric === "psm@fdr")!;
    m.comparable = true;
    m.delta_vs_baseline = null;
    serve(d);
    show();
    await screen.findByTestId("compare-metrics");
    const row = metric("psm@fdr");
    expect(row.getAttribute("data-comparable")).toBe("true");
    expect(within(row).queryByTestId("compare-why")).toBeNull();
  });

  it("2. an ignored parameter is listed with why, once", async () => {
    const d = clone();
    d.steps.forEach((x) => { x.ignored_params = []; });
    d.steps[1].ignored_params = [
      { param: "thread_number", why: "RESOURCE_PARAM", member: "tab_b" },
      { param: "thread_number", why: "RESOURCE_PARAM", member: "tab_c" },
    ];
    serve(d);
    show();
    await screen.findByTestId("compare-params");
    const el = screen.getByTestId("compare-ignored");
    expect(el.textContent).toBe("已忽略：thread_number（资源参数）");
  });

  it("3. a parameter set by default is in words; the table's two value columns have different names; a run state is in words", async () => {
    const d = clone();
    d.steps[1].params_diff![0].by = { baseline: "default", other: "default" };
    d.members[1].run = { job_group_id: "gB", state: "FAILED" };
    d.metrics.push({ metric: "x", definition: "x", step: "report", comparable: false, reasons: ["MEMBER_WITHOUT_VALUE"],
      per_member: { tab_a: { value: 1 }, tab_b: { value: null } }, delta_vs_baseline: null });
    serve(d);
    show();
    await screen.findByTestId("compare-params");
    const rowText = screen.getAllByTestId("compare-param-row")[0].textContent ?? "";
    expect(rowText).toContain("默认值");
    expect(rowText).not.toContain("default");
    const heads = [...document.querySelectorAll('[data-testid=compare-params] thead th')].map((h) => h.textContent);
    expect(new Set(heads.slice(0, 5)).size).toBe(5);
    expect(screen.getByTestId("compare-run-tab_b").textContent).toBe("运行状态：运行失败");
    expect(screen.getByTestId("compare-metrics").textContent).toContain("部分图缺少该数值");
    expect(screen.getByTestId("compare-metrics").textContent).not.toContain("有的图");
  });

  it("3. in English the separators are half-width", async () => {
    window.localStorage.setItem(LANG_STORAGE_KEY, "en");
    serve({ status: 404, body: { message: "TAB_NOT_FOUND" } });
    show();
    const err = await screen.findByTestId("compare-error");
    await vi.waitFor(() => expect(err.textContent).toContain("Comparison request refused (HTTP 404): TAB_NOT_FOUND"));
    expect(err.textContent).not.toMatch(/[：（）、]/);
    cleanup();
    const d = clone();
    d.dataset_check = { same: false, detail: "differs" };
    d.steps.forEach((x) => { x.ignored_params = []; });
    d.steps[1].ignored_params = [{ param: "a", why: "RESOURCE_PARAM" }, { param: "b", why: "OUTPUT_PATH" }];
    d.members[1].run = { job_group_id: "g", state: "FAILED" };
    serve(d);
    show();
    await screen.findByTestId("compare-params");
    const text = screen.getByTestId("compare-pane").textContent ?? "";
    expect(text).toContain("Different datasets: differs");
    expect(screen.getByTestId("compare-ignored").textContent).toBe("Ignored: a (resource parameter), b (each graph's own output path)");
    expect(screen.getByTestId("compare-run-tab_b").textContent).toBe("Run state: Failed");
    expect(screen.getByTestId("compare-dataset").textContent).not.toMatch(/[：]/);
  });

  it("4. drift reasons are rendered from codes in both languages; an unknown code keeps the backend message", async () => {
    const d = clone();
    d.steps[0].drift = [
      { member: "tab_b", code: "params_changed", param: "peptide_fdr", message: "parameter peptide_fdr was 0.01, now 0.05" },
      { member: "tab_b", code: "defaults_changed", param: "x", message: "parameter x was 1, now 2" },
      { member: "tab_b", code: "binary_changed", message: "the binary program is another build" },
      { member: "tab_b", code: "version_changed", message: "tool version was '1.0', now '1.1'" },
      { member: "tab_b", code: "brand_new", message: "something else" },
    ];
    serve(d);
    show();
    await screen.findByTestId("compare-drift");
    let text = screen.getByTestId("compare-drift").textContent ?? "";
    expect(text).toContain("图中设置的参数 peptide_fdr 已变化：0.01 → 0.05");
    expect(text).toContain("默认取值的参数 x 已变化：1 → 2");
    expect(text).toContain("所用程序或其启动器为另一版本构建");
    expect(text).toContain("工具版本已变化：'1.0' → '1.1'");
    expect(text).toContain("something else");
    expect(text).not.toMatch(/parameter|was|build\b|你/);
    cleanup();
    window.localStorage.setItem(LANG_STORAGE_KEY, "en");
    serve(d);
    show();
    await screen.findByTestId("compare-drift");
    text = screen.getByTestId("compare-drift").textContent ?? "";
    expect(text).toContain("Parameter peptide_fdr set in the graph changed: 0.01 → 0.05");
    expect(text).toContain("The program or its launcher is another build");
    expect(text).toContain("Tool version changed: '1.0' → '1.1'");
    expect(text).toContain("something else");
  });
});
