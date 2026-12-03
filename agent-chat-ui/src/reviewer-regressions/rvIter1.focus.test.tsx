import { renderHook } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { useDockAutoFocus } from "@/components/thread/shell/useDockAutoFocus";
vi.mock("@/lib/sweep-api", () => ({ listSweeps: () => Promise.resolve([]) }));
const call = (id: string, name = "edit_workflow") => ({
  id: `message-${id}`,
  type: "ai",
  content: "",
  tool_calls: [{ id, name, args: {} }],
});
const draft = {
  id: "draft-result",
  type: "tool",
  content: JSON.stringify({
    ok: true,
    kind: "draft_update",
    data: { panel: "bottom-up", step_count: 3 },
  }),
};

describe("rvIter1 review: workbench focus", () => {
  function checkMultipleCalls() {
    const openTab = vi.fn();
    const submitted = { current: true };
    const initial = {
      threadId: "t",
      trees: [] as any[],
      messages: [] as any[],
      hasUserSubmittedRef: submitted,
      dock: {
        open: false,
        activeId: null,
        userSwitched: false,
        openTab,
      } as any,
      isLoading: false,
    };
    const h = renderHook((props) => useDockAutoFocus(props), {
      initialProps: initial,
    });
    h.rerender({ ...initial, isLoading: true, messages: [call("1")] as any });
    expect(openTab).toHaveBeenCalledTimes(1);
    h.rerender({
      ...initial,
      isLoading: true,
      messages: [call("1"), call("2", "run_workflow")] as any,
      dock: {
        ...initial.dock,
        open: true,
        activeId: "files",
        userSwitched: true,
      },
    });
    expect(openTab).toHaveBeenCalledTimes(1);
  }
  it("工作台自动打开后用户切到文件，同一 run 出现第一棵树仍不再次抢焦点", () => {
    const openTab = vi.fn();
    const submitted = { current: true };
    const initial = {
      threadId: "t",
      trees: [] as any[],
      messages: [] as any[],
      hasUserSubmittedRef: submitted,
      dock: {
        open: false,
        activeId: null,
        userSwitched: false,
        openTab,
      } as any,
      isLoading: false,
    };
    const h = renderHook((props) => useDockAutoFocus(props), {
      initialProps: initial,
    });
    h.rerender({ ...initial, isLoading: true, messages: [call("1")] as any });
    expect(openTab).toHaveBeenCalledTimes(1);
    h.rerender({
      ...initial,
      isLoading: true,
      messages: [call("1")] as any,
      trees: [{ id: "tree-1" }] as any,
      dock: {
        ...initial.dock,
        open: true,
        activeId: "files",
        userSwitched: true,
      },
    });
    expect(openTab).toHaveBeenCalledTimes(1);
    checkMultipleCalls();
    checkStaticHistory();
  });
  function checkStaticHistory() {
    const openTab = vi.fn();
    const initial = {
      threadId: "example",
      trees: [] as any[],
      messages: [] as any[],
      hasUserSubmittedRef: { current: false },
      dock: {
        open: false,
        activeId: null,
        userSwitched: false,
        openTab,
      } as any,
      isLoading: false,
    };
    const h = renderHook((props) => useDockAutoFocus(props), {
      initialProps: initial,
    });
    h.rerender({ ...initial, messages: [call("old")] as any });
    expect(openTab).not.toHaveBeenCalled();
  }
});

it("重新进入仍在执行的历史会话，历史慢于重连到达时不把旧调用当新调用", () => {
  const openTab = vi.fn();
  const initial = {
    threadId: "old-thread",
    trees: [] as any[],
    messages: [] as any[],
    hasUserSubmittedRef: { current: false },
    dock: { open: true, activeId: "files", userSwitched: true, openTab } as any,
    isLoading: false,
    historyLoading: true,
  };
  const h = renderHook((props) => useDockAutoFocus(props), {
    initialProps: initial,
  });
  h.rerender({ ...initial, isLoading: true });
  h.rerender({
    ...initial,
    isLoading: true,
    historyLoading: false,
    messages: [call("old-saved-call")] as any,
  });
  expect(openTab).not.toHaveBeenCalled();
  h.rerender({
    ...initial,
    isLoading: true,
    historyLoading: false,
    messages: [call("old-saved-call"), call("new-call")] as any,
  });
  expect(openTab).toHaveBeenCalledTimes(1);
});

it("树先打开工作台后同一 run 的工具调用不再次切换", () => {
  const openTab = vi.fn();
  const initial = {
    threadId: "t",
    trees: [] as any[],
    messages: [] as any[],
    hasUserSubmittedRef: { current: true },
    dock: { open: false, activeId: null, userSwitched: false, openTab } as any,
    isLoading: false,
  };
  const h = renderHook((props) => useDockAutoFocus(props), {
    initialProps: initial,
  });
  h.rerender({ ...initial, isLoading: true, trees: [{ id: "tree-1" }] as any });
  expect(openTab).toHaveBeenCalledTimes(1);
  h.rerender({
    ...initial,
    isLoading: true,
    trees: [{ id: "tree-1" }] as any,
    messages: [call("1")] as any,
    dock: { ...initial.dock, open: true, activeId: "files" },
  });
  expect(openTab).toHaveBeenCalledTimes(1);
});

it("工具调用打开工作台后，同一 run 的 BU 草稿不再次切换", () => {
  const openTab = vi.fn();
  const initial = {
    threadId: "t",
    trees: [] as any[],
    messages: [] as any[],
    hasUserSubmittedRef: { current: true },
    dock: { open: false, activeId: null, userSwitched: false, openTab } as any,
    isLoading: false,
  };
  const h = renderHook((props) => useDockAutoFocus(props), {
    initialProps: initial,
  });
  h.rerender({ ...initial, isLoading: true, messages: [call("1")] as any });
  expect(openTab).toHaveBeenCalledTimes(1);
  h.rerender({
    ...initial,
    isLoading: true,
    messages: [call("1"), draft] as any,
    dock: {
      ...initial.dock,
      open: true,
      activeId: "files",
      userSwitched: true,
    },
  });
  expect(openTab).toHaveBeenCalledTimes(1);
});

it("BU 草稿打开工作台后，同一 run 的工具调用不再次切换", () => {
  const openTab = vi.fn();
  const initial = {
    threadId: "t",
    trees: [] as any[],
    messages: [] as any[],
    hasUserSubmittedRef: { current: true },
    dock: { open: false, activeId: null, userSwitched: false, openTab } as any,
    isLoading: false,
  };
  const h = renderHook((props) => useDockAutoFocus(props), {
    initialProps: initial,
  });
  h.rerender({ ...initial, isLoading: true, messages: [draft] as any });
  expect(openTab).toHaveBeenCalledTimes(1);
  h.rerender({
    ...initial,
    isLoading: true,
    messages: [draft, call("1")] as any,
    dock: {
      ...initial.dock,
      open: true,
      activeId: "files",
      userSwitched: true,
    },
  });
  expect(openTab).toHaveBeenCalledTimes(1);
});
