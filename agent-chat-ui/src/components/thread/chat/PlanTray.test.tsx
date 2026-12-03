/** 计划托盘：有未完成项才出现；收起一行显示进度与当前项，点开是清单。 */
import { cleanup, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { ThreadState } from "@/lib/thread-activity";
import type { PlanItem } from "@/providers/agui/events";

import { PlanTray } from "./PlanTray";

const stream = vi.hoisted(() => ({
  isLoading: true,
  messages: [] as unknown[],
  values: {} as { plan?: PlanItem[] },
}));
const runState = vi.hoisted(() => ({
  state: "running" as ThreadState,
}));
vi.mock("@/providers/Stream", () => ({ useStreamContext: () => stream }));
vi.mock("@/providers/ThreadActivity", () => ({
  useThreadRunState: () => ({
    state: runState.state,
    exit: null,
    exitCode: null,
    jobs: [],
    wakePending: false,
  }),
}));

beforeEach(() => {
  stream.values = {};
  runState.state = "running";
});
afterEach(cleanup);

describe("PlanTray", () => {
  it("没有计划时不出现", () => {
    render(<PlanTray threadId="t1" />);
    expect(screen.queryByTestId("plan-tray")).toBeNull();
  });

  it("全部结束后不出现", () => {
    stream.values = {
      plan: [
        { step: "a", status: "completed" },
        { step: "b", status: "skipped" },
      ],
    };
    render(<PlanTray threadId="t1" />);
    expect(screen.queryByTestId("plan-tray")).toBeNull();
  });

  it("收起时一行：进度 + 当前项；点开是整张清单", async () => {
    stream.values = {
      plan: [
        { step: "解卷积", status: "completed" },
        { step: "搜库", status: "in_progress" },
        { step: "出报告", status: "pending" },
      ],
    };
    render(<PlanTray threadId="t1" />);
    expect(screen.getByTestId("plan-tray-count")).toHaveTextContent("1/3");
    expect(screen.getByText("· 搜库")).toBeInTheDocument();
    expect(screen.queryByText("出报告")).toBeNull();
    await userEvent.click(screen.getByRole("button", { expanded: false }));
    expect(screen.getByText("出报告")).toBeInTheDocument();
  });

  it("shows waiting_background and waiting_approval labels from focus state", async () => {
    stream.values = {
      plan: [
        { step: "解卷积", status: "completed" },
        { step: "搜库", status: "in_progress" },
      ],
    };
    runState.state = "waiting_background";
    const view = render(<PlanTray threadId="t1" />);
    await userEvent.click(screen.getByRole("button", { expanded: false }));
    expect(screen.getByRole("img", { name: "等待后台" })).toBeInTheDocument();

    runState.state = "waiting_approval";
    view.rerender(<PlanTray threadId="t1" />);
    expect(screen.getByRole("img", { name: "等待审批" })).toBeInTheDocument();
  });
});
