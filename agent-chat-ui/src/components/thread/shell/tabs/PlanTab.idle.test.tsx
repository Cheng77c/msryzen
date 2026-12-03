/** 会话没有运行中的 run 时，进行中的步骤显示为静态「已停止」，不再是进行中。 */
import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { ThreadState } from "@/lib/thread-activity";
import type { PlanItem } from "@/providers/agui/events";

import type { DockTabProps } from "../dock-types";
import { PlanTab } from "./PlanTab";

const stream = vi.hoisted(() => ({
  messages: [] as unknown[],
  isLoading: false,
  values: {} as { plan?: PlanItem[] },
}));
const runState = vi.hoisted(() => ({
  state: "ended" as ThreadState,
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

beforeEach(() => {
  stream.isLoading = false;
  runState.state = "ended";
  stream.values = {
    plan: [
      { step: "a", status: "completed" },
      { step: "b", status: "in_progress" },
    ],
  };
});
afterEach(cleanup);

describe("PlanTab 无运行中的 run", () => {
  it("进行中的步骤显示为已停止，不带当前标记", () => {
    render(<PlanTab {...PROPS} />);
    expect(screen.getByText("已停止")).toBeInTheDocument();
    expect(screen.queryByText("进行中")).toBeNull();
    expect(screen.queryByText("当前步骤")).toBeNull();
    expect(screen.getByTestId("plan-done-count")).toHaveTextContent("1/2");
  });

  it("运行中仍显示进行中与当前步骤", () => {
    runState.state = "running";
    render(<PlanTab {...PROPS} />);
    expect(screen.getByText("进行中")).toBeInTheDocument();
    expect(screen.getByText("当前步骤")).toBeInTheDocument();
  });

  it("shows waiting for background and waiting for approval from focus state", () => {
    runState.state = "waiting_background";
    const view = render(<PlanTab {...PROPS} />);
    expect(screen.getByText("等待后台")).toBeInTheDocument();
    expect(screen.queryByText("已停止")).toBeNull();

    runState.state = "waiting_approval";
    view.rerender(<PlanTab {...PROPS} />);
    expect(screen.getByText("等待审批")).toBeInTheDocument();
    expect(screen.queryByText("已停止")).toBeNull();
  });

  it("全部完成显示 2/2", () => {
    stream.values = {
      plan: [
        { step: "a", status: "completed" },
        { step: "b", status: "completed" },
      ],
    };
    render(<PlanTab {...PROPS} />);
    expect(screen.getByTestId("plan-done-count")).toHaveTextContent("2/2");
    expect(screen.queryByText("已停止")).toBeNull();
  });
});
