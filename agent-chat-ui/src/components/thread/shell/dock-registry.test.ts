// 登记表是坞的唯一真源（设计稿 §2.2）。这里锁死三件会被 e2e 与用户直接看到
// 的事：标签顺序、生命周期、以及角标只在有数可报时出现。
import { describe, expect, it } from "vitest";

import { DEFAULT_DOCK_TAB, DOCK_TABS, findDockTab } from "./dock-registry";
import type { DockTabContext } from "./dock-types";

const EMPTY_CTX: DockTabContext = {
  threadId: "t1",
  workspace: "/ws",
  messages: [],
  trees: [],
  runningCount: 0,
  runningSweepCount: 0,
  outstandingPlanCount: 0,
};

describe("坞标签登记表", () => {
  it("按设计稿 §2.3 的顺序排列，默认停在工作台", () => {
    const ordered = [...DOCK_TABS].sort((a, b) => a.order - b.order);
    expect(ordered.map((t) => t.id)).toEqual([
      "workbench",
      "files",
      "artifacts",
      "research",
      "terminal",
      "plan",
      "jobs",
    ]);
    expect(DEFAULT_DOCK_TAB).toBe("workbench");
  });

  it("每条都是保活的——工作台的 X6 实例与视口不能随切换丢掉", () => {
    for (const tab of DOCK_TABS) expect(tab.lifecycle).toBe("keep");
    expect(findDockTab("workbench")?.onBecameVisible).toBe("remeasure");
  });

  it("产物、计划与后台作业不要求工作区，其余要求", () => {
    for (const id of ["artifacts", "plan", "jobs"]) {
      expect(findDockTab(id)?.requiresWorkspace).toBe(false);
    }
    for (const id of ["workbench", "files", "research", "terminal"]) {
      expect(findDockTab(id)?.requiresWorkspace).toBe(true);
    }
  });

  it("后台作业标签只在 focusJobs 非空时显示，角标仅计 RUNNING 条数", () => {
    const jobs = findDockTab("jobs")!;
    expect(jobs.visible(EMPTY_CTX)).toBe(false);
    expect(jobs.badge?.(EMPTY_CTX) ?? null).toBeNull();

    const withJobs: DockTabContext = {
      ...EMPTY_CTX,
      focusJobs: [
        { id: "j1", kind: "workflow", state: "RUNNING" },
        { id: "j2", kind: "conversion", state: "QUEUED" },
        { id: "j3", kind: "bash", state: "COMPLETED" },
      ],
    };
    expect(jobs.visible(withJobs)).toBe(true);
    expect(jobs.badge?.(withJobs)).toBe(1);
    expect(jobs.badge?.({ ...EMPTY_CTX, focusJobs: [{ id: "j2", kind: "bash", state: "COMPLETED" }] })).toBeNull();
  });

  it("没有数可报时不出角标", () => {
    for (const tab of DOCK_TABS) {
      expect(tab.badge?.(EMPTY_CTX) ?? null).toBeNull();
    }
  });

  it("有数时角标报数：运行中节点、产物数、运行中的AutoSearch", () => {
    const ctx: DockTabContext = {
      ...EMPTY_CTX,
      runningCount: 2,
      runningSweepCount: 1,
      messages: [
        {
          id: "m1",
          type: "tool",
          content: JSON.stringify({
            data: { artifact_id: "a1", version: 1, kind: "markdown" },
          }),
        } as never,
      ],
    };
    expect(findDockTab("workbench")?.badge?.(ctx)).toBe(2);
    expect(findDockTab("artifacts")?.badge?.(ctx)).toBe(1);
    expect(findDockTab("research")?.badge?.(ctx)).toBe(1);
  });

  it("认不出的 id 就是认不出，不会静默退回第一条", () => {
    expect(findDockTab("nope")).toBeUndefined();
    expect(findDockTab(null)).toBeUndefined();
  });

  // ── m10-b 追加的两条 ──

  it("终端与计划只在本线程真有内容时才出现在标签条上", () => {
    const terminal = findDockTab("terminal")!;
    const plan = findDockTab("plan")!;
    expect(terminal.visible(EMPTY_CTX)).toBe(false);
    expect(plan.visible(EMPTY_CTX)).toBe(false);

    const withTerminal: DockTabContext = {
      ...EMPTY_CTX,
      messages: [{ id: "m", type: "tool", name: "terminal", content: "" } as never],
    };
    expect(terminal.visible(withTerminal)).toBe(true);
    expect(plan.visible(withTerminal)).toBe(false);

    const withPlan: DockTabContext = {
      ...EMPTY_CTX,
      messages: [{ id: "m", type: "tool", name: "update_plan", content: "" } as never],
    };
    expect(plan.visible(withPlan)).toBe(true);

    // 计划全做完了，标签仍该在：角标消失不等于这件事没发生过。
    expect(plan.visible({ ...EMPTY_CTX, outstandingPlanCount: 2 })).toBe(true);
  });

  it("计划角标 = 未完成项数，做完就不显示；终端不设角标", () => {
    expect(findDockTab("plan")?.badge?.({ ...EMPTY_CTX, outstandingPlanCount: 3 })).toBe(3);
    expect(findDockTab("plan")?.badge?.(EMPTY_CTX)).toBeNull();
    expect(findDockTab("terminal")?.badge).toBeUndefined();
  });
});
