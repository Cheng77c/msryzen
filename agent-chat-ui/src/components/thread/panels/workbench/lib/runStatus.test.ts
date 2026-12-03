import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";

import { visibleEn, visibleZh } from "@/i18n/workbench-visible";

import {
  BACKEND_RUN_STATUSES,
  displayStatus,
  RUN_STATUS_LABEL_KEY,
  runStatusLabel,
  unmappedStatuses,
} from "./runStatus";
import { getStatusVisual, TERMINAL } from "@/components/thread/jobs-panel/utils";

/** The statuses runtime/models.py declares, read from the source so a status
 *  added there without a word here turns this test red. */
function backendNodeStatuses(): string[] {
  const src = readFileSync(
    resolve(process.cwd(), "../topdown_agent/runtime/models.py"),
    "utf8",
  );
  const block = /NodeStatus = Literal\[([\s\S]*?)\]/.exec(src);
  if (!block) throw new Error("NodeStatus not found in runtime/models.py");
  return [...block[1].matchAll(/"([A-Z_]+)"/g)].map((m) => m[1]);
}

const t = (key: keyof typeof visibleZh, params?: Record<string, string | number>) =>
  visibleZh[key].replace(/\{(\w+)\}/g, (_, k) => String(params?.[k]));

describe("run status mapping (N20)", () => {
  it("has a Chinese label for every status the backend declares", () => {
    const declared = backendNodeStatuses();
    expect([...declared].sort()).toEqual([
      "CANCELLED", "CANCEL_REQUESTED", "COMPLETED", "DATASET", "DRAFT", "FAILED", "PENDING", "RUNNING",
    ]);
    expect(unmappedStatuses(declared)).toEqual([]);
    expect(unmappedStatuses(["SUBMIT_FAILED"])).toEqual([]);
  });

  it("the table the frontend lists is the backend's set plus SUBMIT_FAILED", () => {
    expect([...BACKEND_RUN_STATUSES].sort()).toEqual(
      [...backendNodeStatuses(), "SUBMIT_FAILED"].sort(),
    );
  });

  it("gives every mapped status a non-English, non-empty label", () => {
    for (const status of Object.keys(RUN_STATUS_LABEL_KEY)) {
      const label = runStatusLabel(status, t);
      expect(label, status).toMatch(/[一-鿿]/);
    }
  });

  it("shows SUBMIT_FAILED and FAILED apart and omits removed statuses", () => {
    expect(runStatusLabel("SUBMIT_FAILED", t)).toBe("提交失败");
    expect(runStatusLabel("FAILED", t)).toBe("失败");
    expect(Object.keys(RUN_STATUS_LABEL_KEY).sort()).toEqual([
      "CANCELLED", "CANCEL_REQUESTED", "COMPLETED", "DATASET", "DRAFT", "FAILED",
      "INTERRUPTED", "NEEDS_DECISION", "PARTIAL", "PENDING", "PENDING_RESOURCE",
      "QUEUED", "RUNNING", "SKIPPED", "SUBMIT_FAILED",
    ]);
  });

  it("rule 17: a status the backend adds later is reported, not shown raw", () => {
    // The check must fire on an error made on purpose.
    expect(unmappedStatuses([...backendNodeStatuses(), "QUARANTINED"])).toEqual(["QUARANTINED"]);
    expect(runStatusLabel("QUARANTINED", t)).toBe("未知状态（QUARANTINED）");
  });

  it("A8: names every run state the backend declares (run_table.py), INTERRUPTED included", () => {
    const src = readFileSync(resolve(process.cwd(), "../topdown_agent/runtime/run_table.py"), "utf8");
    const value = new Map([...src.matchAll(/^([A-Z_]+) = "([A-Z_]+)"$/gm)].map((m) => [m[1], m[2]]));
    const tuple = /^STATES = \(([^)]*)\)/m.exec(src);
    if (!tuple) throw new Error("STATES not found in runtime/run_table.py");
    const states = tuple[1].split(",").map((n) => value.get(n.trim()) ?? n.trim());
    expect(states).toContain("INTERRUPTED");
    expect(unmappedStatuses(states)).toEqual([]);
    expect(runStatusLabel("INTERRUPTED", t)).toBe("已中断");
    expect(getStatusVisual("INTERRUPTED")).toEqual({ tone: "fail", icon: "alert" });
    expect(TERMINAL.has("INTERRUPTED")).toBe(true);
  });

  it("zh and en dictionaries carry the same keys", () => {
    expect(Object.keys(visibleEn).sort()).toEqual(Object.keys(visibleZh).sort());
  });

  it("E1: PENDING that waits for room has its own word; PENDING alone keeps 排队中", () => {
    expect(displayStatus("PENDING", true)).toBe("PENDING_RESOURCE");
    expect(displayStatus("PENDING", false)).toBe("PENDING");
    expect(displayStatus("PENDING", undefined)).toBe("PENDING");
    // `queued` means nothing on any other status.
    expect(displayStatus("RUNNING", true)).toBe("RUNNING");
    expect(displayStatus(null, true)).toBeNull();
    expect(runStatusLabel("PENDING_RESOURCE", t)).toBe("等待资源");
    expect(runStatusLabel("PENDING", t)).toBe("排队中");
  });
});
