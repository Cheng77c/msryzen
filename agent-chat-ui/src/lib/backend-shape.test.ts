// The back end's real wire shapes (tabAbe report) against the three parsers.
import { describe, expect, it } from "vitest";

import { errorCodeLabel, failureLine, normalizeRunSummary, runLabel } from "./run-summary";
import { normalizeDigest } from "./thread-digest";
import { normalizeOutputs } from "./thread-outcomes";
import { readStoredTitle } from "./session-title";

const FAILURE_CODES = [
  "NON_ZERO_EXIT", "OUTPUT_VALIDATION_FAILED", "EXECUTION_ERROR", "LOST", "CANCELLED",
  "SUBMIT_FAILED", "FAILED",
];

describe("back-end shapes", () => {
  it.each(FAILURE_CODES)("error_code %s has a short label", (c) => expect(errorCodeLabel(c)).toBeTruthy());

  it("status null (unknown/skipped tab state) and run_summary null give no summary", () => {
    expect(normalizeRunSummary({ status: null, run_index: 1 })).toBeNull();
    expect(normalizeRunSummary(null)).toBeNull();
  });

  it("failed run with reason null and error_code null still reads", () => {
    const s = normalizeRunSummary({
      run_index: 2, run_count: 2, status: "failed", finished_at: null, steps_total: 3,
      steps_completed: 1, steps_failed: 2,
      first_failure: { step_id: "a", label: "X!Tandem", error_code: null, reason: null },
      modified_since_run: null,
    });
    expect(failureLine(s)).toBe("第 2 次运行失败 · 失败于「X!Tandem」，等 2 步失败");
  });

  it("run-list item with steps_total", () => {
    expect(runLabel({ run_index: 4, status: "running", steps_total: 3, steps_completed: 1 })).toBe("第 4 次 · 运行中 1/3");
  });

  it("/thread-outputs {outputs,total} with type", () => {
    const o = normalizeOutputs({
      total: 1,
      outputs: [{ title: "r.html", type: "html", path: "out/r.html", version: 2, updated_at: "2026-11-09T05:00:00Z" }],
    });
    expect(o).toEqual([{ title: "r.html", type: "html", path: "out/r.html", version: 2, updated_at: "2026-11-09T05:00:00Z" }]);
  });

  it("title_by empty string means no stored title", () => {
    expect(readStoredTitle({ title: "", title_by: "" })).toBeNull();
    expect(readStoredTitle({ title: "首行", title_by: "" })).toBeNull();
    expect(normalizeDigest({ title: "首行", title_by: "" })?.title_by).toBeNull();
  });
});
