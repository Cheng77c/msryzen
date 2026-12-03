// 桌面外壳的托盘常驻开关：只在外壳里出现，读写走 window.desktop 的 IPC。
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { DesktopBackgroundSettings } from "./DesktopBackgroundSettings";

function setDesktop(value: unknown) {
  (window as unknown as { desktop?: unknown }).desktop = value;
}

afterEach(() => {
  cleanup();
  setDesktop(undefined);
});

function shell(initial = { keepInBackground: true, startAtLogin: false }) {
  let cur = { ...initial };
  const set = vi.fn(async (p: Partial<typeof cur>) => (cur = { ...cur, ...p }));
  setDesktop({ isShell: true, platform: "win32", titlebarHeight: 36, mica: false, getShellSettings: async () => cur, setShellSettings: set });
  return set;
}

describe("DesktopBackgroundSettings", () => {
  it("浏览器里没有 window.desktop：什么都不渲染", async () => {
    render(<DesktopBackgroundSettings />);
    await Promise.resolve();
    expect(screen.queryByTestId("desktop-background-settings")).toBeNull();
  });

  it("旧版外壳没有 getShellSettings：不渲染", async () => {
    setDesktop({ isShell: true, platform: "win32", titlebarHeight: 36, mica: false });
    render(<DesktopBackgroundSettings />);
    await Promise.resolve();
    expect(screen.queryByTestId("desktop-background-settings")).toBeNull();
  });

  it("按外壳返回的值显示：保留后台默认开，开机启动默认关", async () => {
    shell();
    render(<DesktopBackgroundSettings />);
    const keep = (await screen.findByTestId("keep-in-background")) as HTMLInputElement;
    expect(keep.checked).toBe(true);
    expect((screen.getByTestId("start-at-login") as HTMLInputElement).checked).toBe(false);
  });

  it("勾选开机启动会把补丁发给外壳", async () => {
    const set = shell();
    render(<DesktopBackgroundSettings />);
    fireEvent.click(await screen.findByTestId("start-at-login"));
    await waitFor(() => expect(set).toHaveBeenCalledWith({ startAtLogin: true }));
    await waitFor(() => expect((screen.getByTestId("start-at-login") as HTMLInputElement).checked).toBe(true));
  });

  it("关掉保留后台：发给外壳，且开机启动开关变为不可用", async () => {
    const set = shell();
    render(<DesktopBackgroundSettings />);
    fireEvent.click(await screen.findByTestId("keep-in-background"));
    await waitFor(() => expect(set).toHaveBeenCalledWith({ keepInBackground: false }));
    await waitFor(() => expect((screen.getByTestId("start-at-login") as HTMLInputElement).disabled).toBe(true));
  });
});
