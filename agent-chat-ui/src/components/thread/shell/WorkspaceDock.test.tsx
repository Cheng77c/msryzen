// 宿主只做五件事（设计稿 §2.2）：读登记表画标签条、维护激活标签、按生命周期
// 挂载与卸载、把 active 传下去、线程切换整体重置。这里用一张假登记表验它，
// 真面板（X6 / AutoSearch）一概不进这个测试。
import { cleanup, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { FileText } from "lucide-react";
import { afterEach, describe, expect, it, vi } from "vitest";

import type { DockTabDef, DockTabId, DockTabProps } from "./dock-types";
import type { WorkspaceDockState } from "./useWorkspaceDock";
import { WorkspaceDock } from "./WorkspaceDock";

const mounts: string[] = [];

function probe(id: string) {
  return function Probe({ active }: DockTabProps) {
    // 挂载次数是「保活」的判据：切走再切回不能重挂。
    if (!mounts.includes(`${id}:mounted`)) mounts.push(`${id}:mounted`);
    return <div data-testid={`probe-${id}`}>{active ? "可见" : "隐藏"}</div>;
  };
}

const KEEP_TAB: DockTabDef = {
  id: "workbench",
  labelKey: "dock.tab.workbench",
  icon: FileText,
  order: 1,
  visible: () => true,
  requiresWorkspace: true,
  lifecycle: "keep",
  badge: (ctx) => (ctx.runningCount > 0 ? ctx.runningCount : null),
  component: probe("workbench"),
  onBecameVisible: "remeasure",
};

const FREE_TAB: DockTabDef = {
  id: "artifacts",
  labelKey: "dock.tab.artifacts",
  icon: FileText,
  order: 2,
  visible: () => true,
  requiresWorkspace: false,
  lifecycle: "keep",
  component: probe("artifacts"),
};

const HIDDEN_TAB: DockTabDef = {
  id: "plan",
  labelKey: "dock.tab.plan",
  icon: FileText,
  order: 3,
  visible: () => false,
  requiresWorkspace: false,
  lifecycle: "keep",
  component: probe("plan"),
};

vi.mock("./dock-registry", () => ({
  get DOCK_TABS() {
    return [KEEP_TAB, FREE_TAB, HIDDEN_TAB];
  },
}));

vi.mock("../workspace-gate", () => ({
  WorkspaceGate: () => <div data-testid="gate">请先选择工作区</div>,
}));

afterEach(() => {
  cleanup();
  mounts.length = 0;
});

function dockState(over: Partial<WorkspaceDockState> = {}): WorkspaceDockState {
  return {
    open: true,
    activeId: "workbench" as DockTabId,
    widthFrac: 0.5,
    setWidthFrac: vi.fn(),
    setWidthPx: vi.fn(),
    openTab: vi.fn(),
    selectTab: vi.fn(),
    toggleTab: vi.fn(),
    close: vi.fn(),
    paramsFor: () => ({}),
    setParamsFor: vi.fn(),
    userSwitched: false,
    ...over,
  };
}

function renderDock(over: Partial<WorkspaceDockState> = {}, props: Record<string, unknown> = {}) {
  const dock = dockState(over);
  const view = render(
    <WorkspaceDock
      dock={dock}
      threadId="t1"
      workspace="/ws"
      configLoaded
      onSelectWorkspace={async () => {}}
      messages={[]}
      trees={[]}
      runningCount={0}
      runningSweepCount={0}
      outstandingPlanCount={0}
      insertIntoComposer={() => {}}
      {...props}
    />,
  );
  return { dock, view };
}

describe("WorkspaceDock", () => {
  it("returns keyboard focus to the composer entry after closing", async () => {
    const user = userEvent.setup();
    const trigger = document.createElement("button");
    trigger.dataset.testid = "composer-plus";
    document.body.append(trigger);
    const { dock } = renderDock();
    await user.click(screen.getByTestId("ws-dock-close"));
    expect(dock.close).toHaveBeenCalledOnce();
    expect(trigger).toHaveFocus();
    trigger.remove();
  });

  it("坞关着时什么都不渲染", () => {
    renderDock({ open: false });
    expect(screen.queryByTestId("ws-dock")).toBeNull();
  });

  it("只画 visible 为真的标签", () => {
    renderDock();
    expect(screen.getByTestId("ws-tab-workbench")).toBeInTheDocument();
    expect(screen.getByTestId("ws-tab-artifacts")).toBeInTheDocument();
    expect(screen.queryByTestId("ws-tab-plan")).toBeNull();
  });

  it("首次激活才挂载：没点开过的标签不在 DOM 里", () => {
    renderDock();
    expect(screen.getByTestId("ws-panel-workbench")).toBeInTheDocument();
    expect(screen.queryByTestId("ws-panel-artifacts")).toBeNull();
    expect(mounts).toEqual(["workbench:mounted"]);
  });

  it("保活：切走的标签留在 DOM 里但 hidden，切回来不重挂", () => {
    const { view } = renderDock();
    view.rerender(
      <WorkspaceDock
        dock={dockState({ activeId: "artifacts" })}
        threadId="t1"
        workspace="/ws"
        configLoaded
        onSelectWorkspace={async () => {}}
        messages={[]}
        trees={[]}
        runningCount={0}
        runningSweepCount={0}
        outstandingPlanCount={0}
        insertIntoComposer={() => {}}
      />,
    );
    const workbench = screen.getByTestId("ws-panel-workbench");
    expect(workbench).toHaveAttribute("hidden");
    expect(screen.getByTestId("ws-panel-artifacts")).not.toHaveAttribute("hidden");
    // 两个标签都挂过一次，工作台没有被重挂。
    expect(mounts).toEqual(["workbench:mounted", "artifacts:mounted"]);
    expect(screen.getByTestId("probe-workbench")).toHaveTextContent("隐藏");
    expect(screen.getByTestId("probe-artifacts")).toHaveTextContent("可见");
  });

  it("点标签条走 selectTab，点关闭走 close", async () => {
    const user = userEvent.setup();
    const { dock } = renderDock();
    await user.click(screen.getByTestId("ws-tab-artifacts"));
    expect(dock.selectTab).toHaveBeenCalledWith("artifacts");
    await user.click(screen.getByTestId("ws-dock-close"));
    expect(dock.close).toHaveBeenCalled();
  });

  it("要工作区的标签在没选工作区时渲染工作区门，不要的照常渲染", () => {
    renderDock({ activeId: "artifacts" }, { workspace: null });
    expect(screen.getByTestId("probe-artifacts")).toBeInTheDocument();
    expect(screen.queryByTestId("gate")).toBeNull();

    cleanup();
    mounts.length = 0;
    renderDock({}, { workspace: null });
    expect(screen.getByTestId("gate")).toBeInTheDocument();
    expect(screen.queryByTestId("probe-workbench")).toBeNull();
  });

  it("线程配置还没拉到时不画工作区门，免得带工作区的线程闪一下", () => {
    renderDock({}, { workspace: null, configLoaded: false });
    expect(screen.queryByTestId("gate")).toBeNull();
    expect(screen.queryByTestId("probe-workbench")).toBeNull();
  });

  it("角标从登记表的 badge 取数", () => {
    renderDock({}, { runningCount: 3 });
    expect(screen.getByTestId("ws-tab-workbench")).toHaveTextContent("3");
  });

  it("角标的底色与字色成对取令牌：深色主题下底色反相为浅色，字色随之变深", () => {
    renderDock({}, { runningCount: 3 });
    const badge = screen.getByTestId("ws-badge-workbench");
    expect(badge).toHaveTextContent("3");
    // 写死的 text-white 配 bg-brand 在深色下成了浅底白字（看不清数字）。
    expect(badge).toHaveClass("bg-primary", "text-primary-foreground");
    expect(badge.className).not.toMatch(/text-white/);
  });
});
