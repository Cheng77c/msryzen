// 桌面外壳的自绘标题栏：只在 window.desktop 存在时出现，浏览器直接访问时保持原样。
import { act, cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import { DesktopChrome, DesktopTitleBar } from "./DesktopTitleBar";

function setDesktop(value: unknown) {
  (window as unknown as { desktop?: unknown }).desktop = value;
}

afterEach(() => {
  cleanup();
  setDesktop(undefined);
  const root = document.documentElement;
  delete root.dataset.desktop;
  delete root.dataset.mica;
  delete root.dataset.titlebarFull;
  root.style.removeProperty("--titlebar-h");
});

describe("DesktopChrome", () => {
  it("浏览器里（没有 window.desktop）什么都不渲染、不改 html", async () => {
    render(<DesktopChrome />);
    await act(async () => {});
    expect(screen.queryByTestId("desktop-titlebar-strip")).toBeNull();
    expect(document.documentElement.dataset.desktop).toBeUndefined();
  });

  it("桌面外壳里：给 html 打标记、设标题栏高度，并渲染可拖动的窄条", async () => {
    setDesktop({ isShell: true, platform: "win32", titlebarHeight: 40, mica: true });
    render(<DesktopChrome />);
    await act(async () => {});
    const root = document.documentElement;
    expect(root.dataset.desktop).toBe("1");
    expect(root.dataset.mica).toBe("1");
    expect(root.style.getPropertyValue("--titlebar-h")).toBe("40px");
    const strip = screen.getByTestId("desktop-titlebar-strip");
    expect(strip.textContent).toContain("MSRyzen");
    expect(strip.className).toContain("desktop-titlebar");
  });

  it("window.desktop 存在但不是外壳标志（isShell 不为 true）时不算桌面", async () => {
    setDesktop({ pickFolder: () => null });
    render(<DesktopChrome />);
    await act(async () => {});
    expect(screen.queryByTestId("desktop-titlebar-strip")).toBeNull();
  });

  it("Ctrl+滚轮不再缩放页面，普通滚轮不受影响", async () => {
    setDesktop({ isShell: true, platform: "win32", titlebarHeight: 36, mica: false });
    render(<DesktopChrome />);
    await act(async () => {});
    const ctrl = new WheelEvent("wheel", { ctrlKey: true, cancelable: true });
    window.dispatchEvent(ctrl);
    expect(ctrl.defaultPrevented).toBe(true);
    const plain = new WheelEvent("wheel", { cancelable: true });
    window.dispatchEvent(plain);
    expect(plain.defaultPrevented).toBe(false);
  });
});

describe("DesktopTitleBar（融合标题栏）", () => {
  it("只是一层透明的拖拽层：没有品牌、面包屑、对话标题，也没有按钮", () => {
    render(<DesktopTitleBar />);
    const bar = screen.getByTestId("desktop-titlebar");
    expect(bar.textContent).toBe("");
    expect(bar.querySelectorAll("button")).toHaveLength(0);
    expect(bar.className).toContain("desktop-titlebar-full");
    expect(screen.queryByTestId("desktop-titlebar-title")).toBeNull();
  });

  it("挂载时通知全局窄条让位（data-titlebar-full），卸载时撤销", () => {
    const { unmount } = render(<DesktopTitleBar />);
    expect(document.documentElement.dataset.titlebarFull).toBe("1");
    unmount();
    expect(document.documentElement.dataset.titlebarFull).toBeUndefined();
  });

  it("高度取 --titlebar-h（36px 兜底），与主进程 titleBarOverlay 一致", () => {
    render(<DesktopTitleBar />);
    expect(screen.getByTestId("desktop-titlebar").style.height).toBe(
      "var(--titlebar-h, 36px)",
    );
  });
});
