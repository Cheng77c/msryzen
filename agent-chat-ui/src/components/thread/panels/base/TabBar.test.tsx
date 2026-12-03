import { describe, expect, it, vi } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";

import { TabBar, type TabBarTab } from "./TabBar";

const TABS: TabBarTab[] = [
  { tab_id: "t1", title: "Pipeline A", origin: "user" },
  { tab_id: "t2", title: "From template", origin: "template" },
  { tab_id: "t3", title: "Agent run", origin: "agent" },
];

function setup(overrides: Partial<React.ComponentProps<typeof TabBar>> = {}) {
  const onSelect = vi.fn();
  const onAdd = vi.fn();
  const onClose = vi.fn();
  const onRename = vi.fn();
  const utils = render(
    <TabBar
      tabs={TABS}
      activeTabId="t1"
      onSelect={onSelect}
      onAdd={onAdd}
      onClose={onClose}
      onRename={onRename}
      {...overrides}
    />,
  );
  return { ...utils, onSelect, onAdd, onClose, onRename };
}

describe("TabBar", () => {
  it("renders one tab per entry plus an add button", () => {
    setup();
    expect(screen.getByText("Pipeline A")).toBeTruthy();
    expect(screen.getByText("From template")).toBeTruthy();
    expect(screen.getByText("Agent run")).toBeTruthy();
    expect(screen.getByLabelText("新建图")).toBeTruthy();
  });

  it("draws a state dot instead of an origin badge", () => {
    const { container } = setup({
      stateOf: (id) => (id === "t2" ? "running" : id === "t3" ? "failed" : null),
    });
    expect(screen.queryByText("TPL")).toBeNull();
    expect(screen.queryByText("AGT")).toBeNull();
    const dots = [...container.querySelectorAll(".wb-dot")].map((d) => d.getAttribute("data-state"));
    expect(dots).toEqual(["running", "failed"]);
    expect(screen.getByRole("img", { name: "运行中" })).toBeTruthy();
    expect(screen.getByRole("img", { name: "运行失败" })).toBeTruthy();
  });

  it("marks the active tab via aria-selected and the active class", () => {
    setup({ activeTabId: "t2" });
    const active = screen.getByText("From template").closest('[role="tab"]')!;
    expect(active.getAttribute("aria-selected")).toBe("true");
    expect(active.className).toContain("bu-tab--active");
  });

  it("calls onSelect when clicking a tab body", () => {
    const { onSelect } = setup();
    fireEvent.click(screen.getByText("From template"));
    expect(onSelect).toHaveBeenCalledWith("t2");
  });

  it("selects with Enter and moves focus with the arrow keys", () => {
    const { onSelect } = setup();
    const first = screen.getByText("Pipeline A").closest('[role="tab"]') as HTMLElement;
    first.focus();
    fireEvent.keyDown(first, { key: "ArrowRight" });
    const second = screen.getByText("From template").closest('[role="tab"]') as HTMLElement;
    expect(document.activeElement).toBe(second);
    fireEvent.keyDown(second, { key: "Enter" });
    expect(onSelect).toHaveBeenCalledWith("t2");
  });

  it("calls onAdd when clicking the + button", () => {
    const { onAdd } = setup();
    fireEvent.click(screen.getByLabelText("新建图"));
    expect(onAdd).toHaveBeenCalled();
  });

  it("close button calls onClose without bubbling to select", () => {
    const { onSelect, onClose } = setup({ activeTabId: "t1" });
    fireEvent.click(screen.getByLabelText("关闭 From template"));
    expect(onClose).toHaveBeenCalledWith("t2");
    expect(onSelect).not.toHaveBeenCalled();
  });

  it("offers 'N more' only when graphs are left out", () => {
    const onMore = vi.fn();
    const { rerender } = setup({ onMore, moreCount: 0 });
    expect(screen.queryByTestId("wb-tabs-more")).toBeNull();
    rerender(
      <TabBar
        tabs={TABS}
        activeTabId="t1"
        onSelect={() => {}}
        onAdd={() => {}}
        onClose={() => {}}
        onRename={() => {}}
        onMore={onMore}
        moreCount={9}
      />,
    );
    const more = screen.getByTestId("wb-tabs-more");
    expect(more.textContent).toBe("另有 9 个");
    fireEvent.click(more);
    expect(onMore).toHaveBeenCalled();
  });

  it("double-click enters rename mode; Enter commits", () => {
    const { onRename } = setup();
    fireEvent.doubleClick(screen.getByText("Pipeline A"));
    const input = screen.getByDisplayValue("Pipeline A") as HTMLInputElement;
    fireEvent.change(input, { target: { value: "Renamed" } });
    fireEvent.keyDown(input, { key: "Enter" });
    expect(onRename).toHaveBeenCalledWith("t1", "Renamed");
  });

  it("Escape cancels rename without calling onRename", () => {
    const { onRename } = setup();
    fireEvent.doubleClick(screen.getByText("Pipeline A"));
    const input = screen.getByDisplayValue("Pipeline A") as HTMLInputElement;
    fireEvent.change(input, { target: { value: "Discard me" } });
    fireEvent.keyDown(input, { key: "Escape" });
    expect(onRename).not.toHaveBeenCalled();
  });

  it("ignores empty/whitespace rename commits", () => {
    const { onRename } = setup();
    fireEvent.doubleClick(screen.getByText("Pipeline A"));
    const input = screen.getByDisplayValue("Pipeline A") as HTMLInputElement;
    fireEvent.change(input, { target: { value: "   " } });
    fireEvent.keyDown(input, { key: "Enter" });
    expect(onRename).not.toHaveBeenCalled();
  });
});
