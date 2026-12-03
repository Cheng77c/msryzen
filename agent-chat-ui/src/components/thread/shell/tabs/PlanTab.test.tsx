/**
 * 计划标签页：首屏从 state 取全量、CUSTOM 事件推增量、四态、当前项高亮、
 * 角标 = 未完成项数（卡的 Task 2 判据）。
 */
import { act, cleanup, render, screen, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { emitCustomEvent } from "@/providers/agui/custom-events";
import type { PlanItem } from "@/providers/agui/events";

import type { DockTabProps } from "../dock-types";
import { PlanChecklist } from "../PlanChecklist";
import { PlanTab } from "./PlanTab";

const stream = vi.hoisted(() => ({
  isLoading: true,
  messages: [] as unknown[],
  values: {} as { plan?: PlanItem[] },
}));
vi.mock("@/providers/Stream", () => ({ useStreamContext: () => stream }));
vi.mock("@/providers/ThreadActivity", () => ({
  useThreadRunState: () => ({
    state: "running" as const,
    exit: null,
    exitCode: null,
    jobs: [],
    wakePending: false,
  }),
}));

const PROPS: DockTabProps = {
  threadId: "t1",
  workspace: "/ws",
  active: true,
  params: {},
  setParams: () => {},
  requestFocus: () => {},
  insertIntoComposer: () => {},
  closeDock: () => {},
};

const FROM_STATE: PlanItem[] = [
  { step: "解卷积", status: "completed" },
  { step: "搜库", status: "in_progress" },
  { step: "出报告", status: "pending" },
];

beforeEach(() => {
  stream.messages = [];
  stream.values = {};
});
afterEach(cleanup);

function statuses(): string[] {
  return screen
    .getAllByTestId("plan-item")
    .map((el) => el.getAttribute("data-status") ?? "");
}

describe("PlanTab", () => {
  it("failed and blocked steps stay outstanding with distinct labels", () => {
    stream.values = { plan: [
      { step: "transform", status: "failed" },
      { step: "validate", status: "blocked" },
      { step: "inspect", status: "completed" },
    ] };
    render(<PlanTab {...PROPS} />);
    expect(statuses()).toEqual(["failed", "blocked", "completed"]);
    expect(screen.getByText("失败")).toBeInTheDocument();
    expect(screen.getByText("受阻")).toBeInTheDocument();
    const items = screen.getAllByTestId("plan-item");
    expect(within(items[0]).getByText("失败")).toBeInTheDocument();
    expect(within(items[1]).getByText("受阻")).toBeInTheDocument();
    expect(screen.getByTestId("plan-done-count")).toHaveTextContent("1/3");
    expect(screen.getByTestId("plan-outstanding-count")).toHaveTextContent("2");
  });

  it("failed and blocked checklist steps have accessible status labels", () => {
    render(<PlanChecklist items={[
      { step: "transform", status: "failed" },
      { step: "validate", status: "blocked" },
    ]} />);
    expect(screen.getByRole("img", { name: "失败" })).toBeInTheDocument();
    expect(screen.getByRole("img", { name: "受阻" })).toBeInTheDocument();
    const transform = screen.getByText("transform").closest("li")!;
    const validate = screen.getByText("validate").closest("li")!;
    expect(within(transform).getByRole("img", { name: "失败" })).toBeInTheDocument();
    expect(within(validate).getByRole("img", { name: "受阻" })).toBeInTheDocument();
  });

  it("没有计划时给一句说明，而不是一块空白", () => {
    render(<PlanTab {...PROPS} />);
    expect(screen.getByTestId("plan-empty")).toBeInTheDocument();
  });

  it("首屏从 state 取全量 —— 刷新页面计划还在，靠的就是这条", () => {
    stream.values = { plan: FROM_STATE };
    render(<PlanTab {...PROPS} />);
    expect(statuses()).toEqual(["completed", "in_progress", "pending"]);
    expect(screen.getByText("搜库")).toBeInTheDocument();
    expect(screen.getByTestId("plan-done-count")).toHaveTextContent("1/3");
    expect(screen.getByTestId("plan-outstanding-count")).toHaveTextContent("2");
  });

  it("CUSTOM 事件推来的增量当场生效，并带上这次的说明", () => {
    stream.values = { plan: FROM_STATE };
    render(<PlanTab {...PROPS} />);

    act(() => {
      emitCustomEvent({
        event: "plan_updated",
        plan: [
          { step: "解卷积", status: "completed" },
          { step: "搜库", status: "completed" },
          { step: "出报告", status: "in_progress" },
        ],
        note: "搜库已完成",
        ts: "2026-09-20T01:00:00+00:00",
      });
    });

    expect(statuses()).toEqual(["completed", "completed", "in_progress"]);
    expect(screen.getByTestId("plan-outstanding-count")).toHaveTextContent("1");
    expect(screen.getByText("搜库已完成")).toBeInTheDocument();
  });

  it("形状不合的事件不许把已有计划打坏", () => {
    stream.values = { plan: FROM_STATE };
    render(<PlanTab {...PROPS} />);
    act(() => {
      emitCustomEvent({ event: "plan_updated", plan: [{ step: 1 }] });
    });
    expect(statuses()).toEqual(["completed", "in_progress", "pending"]);
  });

  it("四态各有自己的文字标签，不只靠颜色区分", () => {
    stream.values = {
      plan: [
        { step: "a", status: "pending" },
        { step: "b", status: "in_progress" },
        { step: "c", status: "completed" },
        { step: "d", status: "skipped" },
      ],
    };
    render(<PlanTab {...PROPS} />);
    for (const label of ["待办", "进行中", "已完成", "已跳过"]) {
      expect(screen.getAllByText(label).length).toBeGreaterThan(0);
    }
  });

  it("当前项除了高亮还额外挂一条文字 —— 灰度下也读得出", () => {
    stream.values = { plan: FROM_STATE };
    render(<PlanTab {...PROPS} />);
    expect(screen.getByText("当前步骤")).toBeInTheDocument();
  });

  it("全做完时未完成数归零", () => {
    stream.values = {
      plan: [
        { step: "a", status: "completed" },
        { step: "b", status: "skipped" },
      ],
    };
    render(<PlanTab {...PROPS} />);
    expect(screen.getByTestId("plan-outstanding-count")).toHaveTextContent("0");
    expect(screen.getByTestId("plan-done-count")).toHaveTextContent("2/2");
  });
});
