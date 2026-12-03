import { act, fireEvent, render, screen, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { useState } from "react";

import type { GraphTab } from "@/lib/graph-doc";
import { GraphSwitcher } from "./GraphSwitcher";

const mk = (tab_id: string, title: string, origin: string, steps = 0, updated_at?: string): GraphTab => ({
  tab_id, title, origin, panel: "bottom-up", positions: {}, runs: [], selection: [], edges: [],
  steps: Array.from({ length: steps }, (_, i) => ({ step_id: `s${i}`, tool: "msconvert" })),
  ...(updated_at ? { updated_at } : {}),
});

const TABS: GraphTab[] = [
  mk("u1", "肝癌队列 · 闭合搜库", "user", 3, "2026-10-01T02:00:00Z"),
  mk("u2", "肝癌队列 · 开放搜索（很长的名字用来检查换行是否完整显示而不截断）", "user", 1),
  mk("a1", "Agent 流程", "agent", 2),
  mk("p1", "FragPipe 模板", "template", 5),
];

function setup(extra: Partial<React.ComponentProps<typeof GraphSwitcher>> = {}) {
  const onSelect = vi.fn();
  const onClose = vi.fn();
  const onRename = vi.fn();
  const onAdd = vi.fn();
  function Host() {
    const [open, setOpen] = useState(false);
    return (
      <div>
        <GraphSwitcher
          tabs={TABS}
          activeTabId="u1"
          recent={["u1", "a1"]}
          stateOf={(id) => (id === "a1" ? "running" : id === "p1" ? "needsData" : null)}
          familyOf={() => "BU"}
          open={open}
          onOpenChange={setOpen}
          onSelect={onSelect}
          onAdd={onAdd}
          onClose={onClose}
          onRename={onRename}
          {...extra}
        />
        <button type="button">outside</button>
      </div>
    );
  }
  render(<Host />);
  return { onSelect, onClose, onRename, onAdd };
}

const openPanel = () => {
  // Keyboard activation (detail 0) opens at once; a mouse click waits to rule
  // out a double-click.
  fireEvent.click(screen.getByTestId("wb-graph-name"), { detail: 0 });
  return screen.getByTestId("wb-graph-panel");
};
const rows = () => screen.getAllByTestId("wb-graph-row");
const search = () => screen.getByRole("combobox");

describe("GraphSwitcher", () => {
  it("shows the active graph's name; a click opens the panel after the double-click window", () => {
    vi.useFakeTimers();
    try {
      setup();
      const name = screen.getByTestId("wb-graph-name");
      expect(name.textContent).toContain("肝癌队列 · 闭合搜库");
      fireEvent.click(name, { detail: 1 });
      expect(screen.queryByTestId("wb-graph-panel")).toBeNull();
      act(() => vi.advanceTimersByTime(300));
      expect(screen.getByTestId("wb-graph-panel")).toBeTruthy();
    } finally {
      vi.useRealTimers();
    }
  });

  it("double-click on the name renames instead of opening", () => {
    const { onRename } = setup();
    const name = screen.getByTestId("wb-graph-name");
    fireEvent.click(name, { detail: 1 });
    fireEvent.click(name, { detail: 2 });
    fireEvent.doubleClick(name);
    const input = screen.getByDisplayValue("肝癌队列 · 闭合搜库");
    fireEvent.change(input, { target: { value: "新名字" } });
    fireEvent.keyDown(input, { key: "Enter" });
    expect(onRename).toHaveBeenCalledWith("u1", "新名字");
    expect(screen.queryByTestId("wb-graph-panel")).toBeNull();
  });

  it("groups by origin, most recent first, with full names and secondary text", () => {
    setup();
    const panel = openPanel();
    const heads = within(panel).getAllByRole("button", { expanded: true }).map((b) => b.textContent);
    expect(heads).toEqual(["我的图2", "agent 生成1", "模板1"]);
    expect(rows().map((r) => r.getAttribute("data-tab-id"))).toEqual(["u1", "u2", "a1", "p1"]);
    expect(within(panel).getByText(TABS[1].title)).toBeTruthy();
    expect(rows()[0].textContent).toContain("3 步 · 手动创建 · ");
    expect(rows()[0].textContent).toContain("BU");
    expect(rows()[0].getAttribute("aria-current")).toBe("true");
    expect(rows()[2].querySelector(".wb-dot--running")).toBeTruthy();
    expect(rows()[3].querySelector(".wb-dot--needsData")).toBeTruthy();
    expect(rows()[1].querySelector(".wb-dot")).toBeNull();
  });

  it("filters by name and collapses groups", () => {
    setup();
    const panel = openPanel();
    fireEvent.change(search(), { target: { value: "肝癌" } });
    expect(rows().map((r) => r.getAttribute("data-tab-id"))).toEqual(["u1", "u2"]);
    fireEvent.change(search(), { target: { value: "nothing" } });
    expect(within(panel).getByText("没有名称匹配的图。")).toBeTruthy();
    fireEvent.change(search(), { target: { value: "" } });
    fireEvent.click(within(panel).getByRole("button", { name: /我的图/ }));
    expect(rows().map((r) => r.getAttribute("data-tab-id"))).toEqual(["a1", "p1"]);
  });

  it("keyboard: arrows move, Enter switches and closes, Esc closes", () => {
    const { onSelect } = setup();
    openPanel();
    expect(rows()[0].getAttribute("aria-selected")).toBe("true");
    fireEvent.keyDown(search(), { key: "ArrowDown" });
    fireEvent.keyDown(search(), { key: "ArrowDown" });
    expect(rows()[2].getAttribute("aria-selected")).toBe("true");
    expect(search().getAttribute("aria-activedescendant")).toBe(rows()[2].id);
    fireEvent.keyDown(search(), { key: "ArrowUp" });
    fireEvent.keyDown(search(), { key: "ArrowUp" });
    fireEvent.keyDown(search(), { key: "ArrowUp" });
    expect(rows()[3].getAttribute("aria-selected")).toBe("true");
    fireEvent.keyDown(search(), { key: "Enter" });
    expect(onSelect).toHaveBeenCalledWith("p1");
    expect(screen.queryByTestId("wb-graph-panel")).toBeNull();

    openPanel();
    fireEvent.keyDown(search(), { key: "Escape" });
    expect(screen.queryByTestId("wb-graph-panel")).toBeNull();
    expect(document.activeElement).toBe(screen.getByTestId("wb-graph-name"));
  });

  it("Delete closes the highlighted graph; Backspace only while the filter is empty", () => {
    const { onClose } = setup();
    openPanel();
    fireEvent.keyDown(search(), { key: "ArrowDown" });
    fireEvent.keyDown(search(), { key: "Delete" });
    expect(onClose).toHaveBeenCalledWith("u2");
    // The highlight moves on to the next row (the host here keeps the list).
    expect(screen.getAllByTestId("wb-graph-row")[2].getAttribute("aria-selected")).toBe("true");
    fireEvent.change(search(), { target: { value: "肝" } });
    fireEvent.keyDown(search(), { key: "Backspace" });
    fireEvent.keyDown(search(), { key: "Delete" });
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it("row actions: rename (F2 too) and close without switching", () => {
    const { onRename, onClose, onSelect } = setup();
    openPanel();
    fireEvent.click(screen.getByRole("button", { name: "关闭 Agent 流程" }));
    expect(onClose).toHaveBeenCalledWith("a1");
    fireEvent.click(screen.getByRole("button", { name: "重命名 Agent 流程" }));
    const input = screen.getByDisplayValue("Agent 流程");
    fireEvent.change(input, { target: { value: "改过的" } });
    fireEvent.keyDown(input, { key: "Enter" });
    expect(onRename).toHaveBeenCalledWith("a1", "改过的");
    expect(onSelect).not.toHaveBeenCalled();
    expect(screen.getByTestId("wb-graph-panel")).toBeTruthy();

    fireEvent.keyDown(search(), { key: "F2" });
    const again = screen.getByDisplayValue("肝癌队列 · 闭合搜库");
    // Esc inside the rename cancels it and keeps the panel open.
    fireEvent.keyDown(again, { key: "Escape" });
    expect(screen.getByTestId("wb-graph-panel")).toBeTruthy();
    expect(onRename).toHaveBeenCalledTimes(1);
  });

  it("a press outside closes it; the new-graph button adds and closes", () => {
    const { onAdd } = setup();
    openPanel();
    fireEvent.mouseDown(screen.getByRole("button", { name: "outside" }));
    expect(screen.queryByTestId("wb-graph-panel")).toBeNull();
    openPanel();
    fireEvent.click(screen.getByTestId("wb-graph-new"));
    expect(onAdd).toHaveBeenCalled();
    expect(screen.queryByTestId("wb-graph-panel")).toBeNull();
  });
});

describe("GraphSwitcher: tick graphs for comparison (D1)", () => {
  const cmp = (selected: string[], extra: Partial<NonNullable<React.ComponentProps<typeof GraphSwitcher>["compare"]>> = {}) => ({
    selected, max: 6, onToggle: vi.fn(), onOpen: vi.fn(), onClear: vi.fn(), onOpenWithBase: vi.fn(), ...extra,
  });

  it("shows no tick boxes and no bar unless the caller supplies the comparison", () => {
    setup();
    openPanel();
    expect(screen.queryAllByTestId("wb-graph-compare-toggle")).toHaveLength(0);
    expect(screen.queryByTestId("wb-graph-compare-bar")).toBeNull();
  });

  it("a tick reports the graph and does not switch to it", () => {
    const compare = cmp([]);
    const { onSelect } = setup({ compare });
    openPanel();
    fireEvent.click(screen.getAllByTestId("wb-graph-compare-toggle")[1]);
    expect(compare.onToggle).toHaveBeenCalledTimes(1);
    expect(onSelect).not.toHaveBeenCalled();
    expect(screen.queryByTestId("wb-graph-compare-bar")).toBeNull();
  });

  it("opening the comparison needs two ticked graphs", () => {
    const one = cmp(["u1"]);
    setup({ compare: one });
    openPanel();
    expect(screen.getByTestId("wb-graph-compare-bar").textContent).toContain("已选 1 个");
    expect(screen.getByTestId("wb-graph-compare-open")).toBeDisabled();
  });

  it("two ticked graphs open the comparison and the clear button clears", () => {
    const two = cmp(["u1", "a1"]);
    setup({ compare: two });
    openPanel();
    const toggles = screen.getAllByTestId("wb-graph-compare-toggle");
    expect(toggles.filter((b) => b.getAttribute("aria-checked") === "true")).toHaveLength(2);
    fireEvent.click(screen.getByTestId("wb-graph-compare-clear"));
    expect(two.onClear).toHaveBeenCalled();
    fireEvent.click(screen.getByTestId("wb-graph-compare-open"));
    expect(two.onOpen).toHaveBeenCalled();
    expect(screen.queryByTestId("wb-graph-panel")).toBeNull();
  });

  it("an unticked graph cannot be added past the limit", () => {
    setup({ compare: cmp(["u1", "a1"], { max: 2 }) });
    openPanel();
    const off = screen.getAllByTestId("wb-graph-compare-toggle").filter((b) => b.getAttribute("aria-checked") === "false");
    expect(off.every((b) => (b as HTMLButtonElement).disabled)).toBe(true);
  });

  it("a variant whose source is open offers the comparison with its baseline", () => {
    const compare = cmp([]);
    const tabs = [...TABS, { ...mk("v1", "变体", "agent", 1), variant_of: { tab_id: "u1" } } as GraphTab];
    const onOpenWithBase = compare.onOpenWithBase;
    const Host = () => {
      const [open, setOpen] = useState(true);
      return (
        <GraphSwitcher
          tabs={tabs} activeTabId="u1" recent={[]} stateOf={() => null} familyOf={() => ""}
          open={open} onOpenChange={setOpen} onSelect={() => {}} onAdd={() => {}} onClose={() => {}}
          onRename={() => {}} compare={compare}
        />
      );
    };
    render(<Host />);
    const btns = screen.getAllByTestId("wb-graph-compare-base");
    expect(btns).toHaveLength(1);                     // only the variant has one
    fireEvent.click(btns[0]);
    expect(onOpenWithBase).toHaveBeenCalledWith("v1");
  });
});
