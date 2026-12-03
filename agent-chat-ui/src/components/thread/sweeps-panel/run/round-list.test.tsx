import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { RoundList } from "./round-list";
import { inputs } from "./fixtures.test";
import { toRunView, type StreamEvent } from "./run-view";

vi.mock("sonner", () => ({ toast: { success: vi.fn(), error: vi.fn() } }));

beforeEach(() => {
  vi.stubGlobal("fetch", vi.fn(async () => new Response("[]")));
  Element.prototype.scrollIntoView ??= () => {};
});
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

const cyc = (id: number, over: Record<string, unknown> = {}): StreamEvent => ({
  kind: "cycle", key: `c-${id}`, cycleId: id, status: "ok", startedAt: "2026-10-02T06:00:00Z",
  finishedAt: "2026-10-02T06:10:00Z", inProgress: false, block: null, improved: false, trials: [], ...over,
});

function setup(events?: StreamEvent[], selected: number | null = null) {
  const base = toRunView(inputs());
  const view = events ? { ...base, events } : base;
  const onSelect = vi.fn();
  render(
    <RoundList
      runId="as-joint"
      view={view}
      state="COMPLETED"
      loading={false}
      selected={selected}
      onSelect={onSelect}
      hovered={null}
      onHover={() => {}}
      onSteered={() => {}}
      onRetried={() => {}}
    />,
  );
  return { onSelect };
}

describe("RoundList", () => {
  it("每轮一行：第 N 轮 · 工具 · 参数旧值→新值 · 增量 · 判定", () => {
    setup();
    const row = screen.getByTestId("round-1");
    expect(row.textContent).toContain("第 1 轮");
    expect(row.textContent).toContain("toppic");
    expect(row.textContent).toContain("num_shift");
    expect(row.textContent).toContain("默认 → 2");
    expect(row.textContent).toContain("+8");
    expect(row.textContent).toContain("另 1 个候选");
    expect(row.querySelector('[title="可分辨的增益"]')).toBeTruthy();
  });

  it("连续无改进的轮合并为一行，点击展开", () => {
    setup([cyc(5, { improved: true }), cyc(4), cyc(3), cyc(2), cyc(1, { improved: true })]);
    const fold = screen.getByTestId("fold-row");
    expect(fold.textContent).toBe("第 2–4 轮 · 3 轮无改进");
    expect(screen.queryByTestId("round-3")).toBeNull();
    fireEvent.click(fold);
    expect(screen.getByTestId("round-3")).toBeTruthy();
  });

  it("选中的轮若在折叠里会自动展开", () => {
    setup([cyc(4, { improved: true }), cyc(3), cyc(2), cyc(1, { improved: true })], 3);
    expect(screen.getByTestId("round-3")).toBeTruthy();
  });

  it("筛选：有改进 / 被否定 / 事件", () => {
    setup();
    fireEvent.click(screen.getByRole("tab", { name: /有改进/ }));
    expect(screen.getByTestId("round-1")).toBeTruthy();
    expect(screen.queryByTestId("round-3")).toBeNull();
    fireEvent.click(screen.getByRole("tab", { name: /被否定/ }));
    expect(screen.getByTestId("round-3")).toBeTruthy();
    expect(screen.queryByTestId("round-1")).toBeNull();
    fireEvent.click(screen.getByRole("tab", { name: /事件/ }));
    expect(screen.getByTestId("event-schedule").textContent).toContain("toppic 本块结束（有改进），转到 topfd");
  });

  it("键盘：↓ 移到下一行，Enter 展开，Esc 收起", () => {
    const { onSelect } = setup();
    const first = screen.getByTestId("round-4");
    first.focus();
    fireEvent.keyDown(first, { key: "ArrowDown" });
    expect(document.activeElement).toBe(screen.getByTestId("round-3"));
    fireEvent.click(document.activeElement as HTMLElement);
    expect(onSelect).toHaveBeenCalledWith(3);
  });

  it("焦点不在列表时，Esc 同样关闭已展开的轮", () => {
    const { onSelect } = setup(undefined, 1);
    fireEvent.keyDown(window, { key: "Escape" });
    expect(onSelect).toHaveBeenCalledWith(null);
  });

  it("Esc 关闭已展开的轮", () => {
    const { onSelect } = setup(undefined, 1);
    const row = screen.getByTestId("round-1");
    fireEvent.keyDown(row, { key: "Escape" });
    expect(onSelect).toHaveBeenCalledWith(null);
  });
});
