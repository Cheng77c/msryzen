// Design tab-session-naming-a §2: the wording of the state dots, the failure line and the run label.
import { describe, expect, it } from "vitest";

import { enRunT } from "@/i18n/run-wording";
import {
  dotDetail,
  errorCodeLabel,
  failureLine,
  normalizeRunSummary,
  reasonLine,
  runLabel,
  summaryDot,
  type RunSummary,
} from "./run-summary";

const base: RunSummary = {
  run_index: 3, run_count: 3, status: "failed", finished_at: "2026-11-09T05:34:08Z",
  steps_total: 3, steps_completed: 1, steps_failed: 1,
  first_failure: { step_id: "xtandem_smoke", label: "X!Tandem", error_code: "NON_ZERO_EXIT", reason: "Fatal error: unsupported CODEC used for mzML peak data" },
  modified_since_run: false,
};
const with_ = (over: Partial<RunSummary>): RunSummary => ({ ...base, ...over });

describe("normalizeRunSummary", () => {
  it("reads the §2.4 example", () => {
    expect(normalizeRunSummary({
      run_index: 3, run_count: 3, status: "failed", finished_at: "2026-11-09T05:34:08Z",
      steps_total: 3, steps_completed: 1, steps_failed: 2,
      first_failure: { step_id: "xtandem_smoke", label: "X!Tandem", error_code: "NON_ZERO_EXIT", reason: "boom" },
      modified_since_run: false,
    })).toMatchObject({ status: "failed", steps_failed: 2, first_failure: { label: "X!Tandem" }, modified_since_run: false });
  });
  it("absent, malformed or unknown status: null (the old behaviour stands)", () => {
    expect(normalizeRunSummary(undefined)).toBeNull();
    expect(normalizeRunSummary("x")).toBeNull();
    expect(normalizeRunSummary({ status: "weird" })).toBeNull();
  });
  it("modified_since_run null stays null; missing counts become 0", () => {
    const s = normalizeRunSummary({ status: "completed", modified_since_run: null })!;
    expect(s.modified_since_run).toBeNull();
    expect(s.steps_total).toBe(0);
  });
});

describe("failure line (§2.2)", () => {
  it.each([
    ["zero", { ...base, run_index: 0 }],
    ["missing", { status: "failed", steps_failed: 1, first_failure: base.first_failure }],
  ])("omits the run number when it is %s", (_label, raw) => {
    const summary = normalizeRunSummary(raw);
    expect(failureLine(summary)).toBe(
      "运行失败 · 失败于「X!Tandem」：退出码非零（Fatal error: unsupported CODEC used for mzML peak data）",
    );
    expect(failureLine(summary, enRunT)).toBe(
      "Run failed · failed at “X!Tandem”: Non-zero exit code (Fatal error: unsupported CODEC used for mzML peak data)",
    );
  });
  it("names the run, the step and the reason", () => {
    expect(failureLine(base)).toBe(
      "第 3 次运行失败 · 失败于「X!Tandem」：退出码非零（Fatal error: unsupported CODEC used for mzML peak data）",
    );
  });
  it("several failed steps: 等 N 步失败", () => {
    expect(failureLine(with_({ steps_failed: 2 }))).toMatch(/，等 2 步失败$/);
  });
  it("only the label when the tool said nothing", () => {
    const f = failureLine(with_({ first_failure: { ...base.first_failure!, reason: "" } }))!;
    expect(f).toContain("：退出码非零");
    expect(f).not.toContain("（");
  });
  it("a code without a label shows the tool's words alone", () => {
    expect(failureLine(with_({ first_failure: { ...base.first_failure!, error_code: "SOMETHING_NEW", reason: "bad thing" } })))
      .toContain("：bad thing");
  });
  it("never shows the step id; the label is what is shown", () => {
    expect(failureLine(base)).not.toContain("xtandem_smoke");
  });
  it("only first line of the message, cut to 80 characters", () => {
    expect(reasonLine("first\nsecond")).toBe("first");
    const cut = reasonLine("a".repeat(200));
    expect([...cut]).toHaveLength(81);
    expect(cut.endsWith("…")).toBe(true);
    expect(reasonLine("b".repeat(80))).toBe("b".repeat(80));
  });
  it.each([
    ["NON_ZERO_EXIT", "退出码非零"],
    ["INPUT_UNREADABLE", "输入不可读"],
    ["TIMEOUT", "运行超时"],
    ["OUTPUT_VALIDATION", "输出校验未通过"],
  ])("%s -> %s", (code, label) => expect(errorCodeLabel(code)).toBe(label));
  it("no line unless the run failed", () => {
    expect(failureLine(with_({ status: "completed" }))).toBeNull();
    expect(failureLine(null)).toBeNull();
  });
});

describe("run label (§2.3)", () => {
  it("completed / failed / running examples", () => {
    const at = (h: number, m: number) => new Date(2026, 10, 9, h, m).toISOString();
    expect(runLabel({ run_index: 2, status: "completed", steps_total: 3, steps_completed: 3, finished_at: at(12, 15) }))
      .toBe("第 2 次 · 完成 3/3 · 12:15");
    expect(runLabel({ run_index: 3, status: "failed", first_failure: { label: "X!Tandem" }, finished_at: at(12, 34) }))
      .toBe("第 3 次 · 失败于「X!Tandem」· 12:34");
    expect(runLabel({ run_index: 4, status: "running", steps_total: 3, steps_completed: 1 }))
      .toBe("第 4 次 · 运行中 1/3");
    expect(runLabel({ run_index: 5, status: "interrupted", finished_at: at(12, 40) }))
      .toBe("第 5 次 · 已中断 · 12:40");
    expect(normalizeRunSummary({ status: "interrupted" })?.status).toBe("interrupted");
  });
});

describe("dot from the summary (§2.1)", () => {
  it("completed, not run, modified", () => {
    expect(summaryDot(with_({ status: "completed" }), true)).toBe("completed");
    expect(summaryDot(with_({ status: "not_run" }), true)).toBe("notRun");
    expect(summaryDot(with_({ status: "completed", modified_since_run: true }), true)).toBe("modified");
  });
  it("modified_since_run null: no modified dot, the completed one stays", () => {
    expect(summaryDot(with_({ status: "completed", modified_since_run: null }), true)).toBe("completed");
  });
  it("a graph without steps has no dot; no summary has no dot", () => {
    expect(summaryDot(with_({ status: "not_run" }), false)).toBeNull();
    expect(summaryDot(null, true)).toBeNull();
  });
  it("failed / cancelled / interrupted / running add nothing here", () => {
    for (const status of ["failed", "cancelled", "interrupted", "running"] as const) expect(summaryDot(with_({ status }), true)).toBeNull();
  });
  it("hover text: failure line for failed, 最近一次运行已完成 · HH:MM for completed", () => {
    expect(dotDetail("failed", base)).toBe(failureLine(base));
    const done = with_({ status: "completed", finished_at: new Date(2026, 10, 9, 9, 5).toISOString() });
    expect(dotDetail("completed", done)).toBe("最近一次运行已完成 · 09:05");
    expect(dotDetail("running", base)).toBeNull();
    expect(dotDetail("failed", null)).toBeNull();
  });
});
