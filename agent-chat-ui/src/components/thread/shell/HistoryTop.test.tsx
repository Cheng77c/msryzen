/** 顶部「更早的对话」：铺不满一屏时自动接着取，点一下也能取。 */
import { cleanup, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";

import { HistoryTop } from "./HistoryTop";
import type { MessageWindow } from "./useMessageWindow";

const scroller = document.createElement("div");
vi.mock("use-stick-to-bottom", () => ({
  useStickToBottomContext: () => ({ scrollRef: { current: scroller } }),
}));

function sized(scrollHeight: number, clientHeight: number) {
  Object.defineProperty(scroller, "scrollHeight", { value: scrollHeight, configurable: true });
  Object.defineProperty(scroller, "clientHeight", { value: clientHeight, configurable: true });
}

function win(over: Partial<MessageWindow> = {}): MessageWindow {
  return {
    items: [], hasMore: true, isLoadingMore: false, error: null,
    loadMore: vi.fn(async () => {}), ...over,
  };
}

afterEach(cleanup);

describe("HistoryTop", () => {
  it("一页铺不满视口时自动往前取（否则滚不动、永远取不到）", () => {
    sized(600, 900);
    const w = win({ items: [{ id: "a", type: "human", content: "hi" }] });
    render(<HistoryTop window={w} />);
    expect(w.loadMore).toHaveBeenCalled();
  });

  it("消息还没画出来（等流送状态）时列表是空的，不能当作铺不满而一页页往前取", () => {
    sized(900, 900);
    const w = win({ items: [] });
    render(<HistoryTop window={w} />);
    expect(w.loadMore).not.toHaveBeenCalled();
  });

  it("列表已经能滚时不自动取，等用户往上滚", () => {
    sized(5000, 900);
    const w = win();
    render(<HistoryTop window={w} />);
    expect(w.loadMore).not.toHaveBeenCalled();
  });

  it("提示可以点，点一下取一页", async () => {
    sized(5000, 900);
    const w = win();
    render(<HistoryTop window={w} />);
    await userEvent.click(screen.getByRole("button"));
    expect(w.loadMore).toHaveBeenCalledTimes(1);
  });

  it("没有更早的历史时不显示也不取", () => {
    sized(600, 900);
    const w = win({ hasMore: false });
    const { container } = render(<HistoryTop window={w} />);
    expect(container.textContent).toBe("");
    expect(w.loadMore).not.toHaveBeenCalled();
  });

  // cai2019 BU 线程：工具调用多的历史一页只折成一两行，取完仍贴着顶部；此时
  // 已经滚不动，再往上滚不会有滚动事件，原来就停在顶部不再加载。
  it("已在顶部时再往上滚轮也会取（顶部滚不动，没有滚动事件）", () => {
    sized(5000, 900);
    scroller.scrollTop = 0;
    const w = win({ items: [{ id: "a", type: "human", content: "hi" }] });
    render(<HistoryTop window={w} />);
    scroller.dispatchEvent(new WheelEvent("wheel", { deltaY: -120 }));
    expect(w.loadMore).toHaveBeenCalledTimes(1);
  });

  it("往下滚轮不取", () => {
    sized(5000, 900);
    scroller.scrollTop = 0;
    const w = win({ items: [{ id: "a", type: "human", content: "hi" }] });
    render(<HistoryTop window={w} />);
    scroller.dispatchEvent(new WheelEvent("wheel", { deltaY: 120 }));
    expect(w.loadMore).not.toHaveBeenCalled();
  });

  it("取完一页仍贴着顶部就接着取，内容把位置顶开后停下", async () => {
    vi.stubGlobal("requestAnimationFrame", (cb: FrameRequestCallback) => { cb(0); return 0; });
    let height = 5000;
    Object.defineProperty(scroller, "scrollHeight", { get: () => height, configurable: true });
    Object.defineProperty(scroller, "clientHeight", { value: 900, configurable: true });
    scroller.scrollTop = 0;
    let calls = 0;
    const w = win({
      items: [{ id: "a", type: "human", content: "hi" }],
      // 前两页各只长 40 px（仍在顶部附近），第三页长 2000 px 把视口顶开。
      loadMore: vi.fn(async () => { calls += 1; height += calls < 3 ? 40 : 2000; }),
    });
    render(<HistoryTop window={w} />);
    scroller.dispatchEvent(new WheelEvent("wheel", { deltaY: -120 }));
    await vi.waitFor(() => expect(w.loadMore).toHaveBeenCalledTimes(3));
    await new Promise((r) => setTimeout(r, 20));
    expect(w.loadMore).toHaveBeenCalledTimes(3);
    vi.unstubAllGlobals();
  });
});
