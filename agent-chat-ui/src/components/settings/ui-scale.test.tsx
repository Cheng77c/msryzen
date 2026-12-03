// 界面缩放：自动档按 CSS 视口宽定，手动档写进 localStorage 并立刻落到
// `html { font-size }` 上——尺寸都是 rem，所以最小宽与正文上限跟着一起变。
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { UI_SCALE_EVENT, UiScaleSelect, autoScalePercent } from "./ui-scale";

afterEach(() => {
  cleanup();
  document.documentElement.style.fontSize = "";
  window.localStorage.clear();
});

describe("autoScalePercent", () => {
  it("常规屏留在 100%", () => {
    expect(autoScalePercent(1366)).toBe(100);
    expect(autoScalePercent(1920)).toBe(100);
    expect(autoScalePercent(2559)).toBe(100);
  });

  it("CSS 视口 ≥ 2560 抬到 112.5%", () => {
    expect(autoScalePercent(2560)).toBe(112.5);
    expect(autoScalePercent(3840)).toBe(112.5);
  });
});

describe("UiScaleSelect", () => {
  it("自动档把实际生效的百分比显示出来", () => {
    render(<UiScaleSelect />);
    // jsdom 视口 1024 → 自动档解析成 100%
    expect(screen.getByRole("option", { name: "自动（100%）" })).toBeTruthy();
  });

  it("选一档就落到 html 上、存进 localStorage，并派发一次事件", () => {
    const seen = vi.fn();
    window.addEventListener(UI_SCALE_EVENT, seen);
    render(<UiScaleSelect />);
    fireEvent.change(screen.getByTestId("ui-scale-select"), {
      target: { value: "125" },
    });
    expect(document.documentElement.style.fontSize).toBe("125%");
    expect(window.localStorage.getItem("td.ui-scale")).toBe("125");
    expect(seen).toHaveBeenCalled();
    window.removeEventListener(UI_SCALE_EVENT, seen);
  });

  it("四个档位都在，外加一个自动档", () => {
    render(<UiScaleSelect />);
    const options = screen
      .getAllByRole("option")
      .map((o) => (o as HTMLOptionElement).value);
    expect(options).toEqual(["auto", "87.5", "100", "112.5", "125"]);
  });
});
