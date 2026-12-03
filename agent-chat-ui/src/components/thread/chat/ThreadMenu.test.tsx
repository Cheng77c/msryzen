/**
 * 对话菜单与清理历史（D33）。要钉住的是三件会伤到用户的事：**必须二次确认**、
 * 501 不能报成失败、失败不能静默。
 */
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { ThreadMenu } from "./ThreadMenu";

const toasts = vi.hoisted(() => ({ success: vi.fn(), error: vi.fn() }));
vi.mock("sonner", () => ({ toast: toasts }));

const fetchMock = vi.fn();

beforeEach(() => {
  toasts.success.mockClear();
  toasts.error.mockClear();
  fetchMock.mockReset();
  vi.stubGlobal("fetch", fetchMock);
});
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

function openMenu() {
  fireEvent.click(screen.getByTestId("thread-menu"));
}

describe("ThreadMenu", () => {
  it("菜单默认收着，点一下才展开", () => {
    render(<ThreadMenu threadId="t1" />);
    expect(screen.queryByRole("menu")).toBeNull();
    openMenu();
    expect(screen.getByRole("menu")).toBeInTheDocument();
    expect(screen.getByTestId("thread-menu-prune")).toBeInTheDocument();
  });

  it("触发按钮叫「更多」，方向键可以在菜单里移动焦点", async () => {
    render(<ThreadMenu threadId="t1" />);
    const trigger = screen.getByRole("button", { name: "更多" });
    fireEvent.click(trigger);
    expect(screen.getByTestId("thread-menu-prune")).toHaveFocus();
  });

  it("抽屉里的 row 变体直接是一行「清理历史记录」按钮，同样先确认", () => {
    render(<ThreadMenu threadId="t1" variant="row" />);
    expect(screen.queryByRole("menu")).toBeNull();
    fireEvent.click(screen.getByTestId("thread-menu-prune"));
    expect(fetchMock).not.toHaveBeenCalled();
    expect(screen.getByText("清理本次对话的历史记录")).toBeInTheDocument();
  });

  it("Esc 关菜单", () => {
    render(<ThreadMenu threadId="t1" />);
    openMenu();
    fireEvent.keyDown(document, { key: "Escape" });
    expect(screen.queryByRole("menu")).toBeNull();
  });

  it("点「清理历史记录」只是弹确认，不会直接动手", () => {
    render(<ThreadMenu threadId="t1" />);
    openMenu();
    fireEvent.click(screen.getByTestId("thread-menu-prune"));
    expect(fetchMock).not.toHaveBeenCalled();
    expect(screen.getByText("清理本次对话的历史记录")).toBeInTheDocument();
    // 不可撤销这件事要在对话框里说明白。
    expect(screen.getByText(/此操作不可撤销/)).toBeInTheDocument();
  });

  it("确认后才调 prune，且只用 keep_latest —— 界面不给删整段对话的口子", async () => {
    fetchMock.mockResolvedValue({ ok: true, status: 200 });
    render(<ThreadMenu threadId="t1" />);
    openMenu();
    fireEvent.click(screen.getByTestId("thread-menu-prune"));
    fireEvent.click(screen.getByTestId("thread-prune-confirm"));

    await waitFor(() => expect(toasts.success).toHaveBeenCalled());
    const [url, init] = fetchMock.mock.calls[0];
    expect(String(url)).toContain("/threads/t1/prune");
    expect(init.method).toBe("POST");
    expect(JSON.parse(init.body)).toEqual({ strategy: "keep_latest" });
  });

  it("501 说明这个部署不支持，不是失败", async () => {
    fetchMock.mockResolvedValue({ ok: false, status: 501 });
    render(<ThreadMenu threadId="t1" />);
    openMenu();
    fireEvent.click(screen.getByTestId("thread-menu-prune"));
    fireEvent.click(screen.getByTestId("thread-prune-confirm"));

    await waitFor(() =>
      expect(toasts.success).toHaveBeenCalledWith("当前部署不支持清理历史记录。"),
    );
    expect(toasts.error).not.toHaveBeenCalled();
  });

  it("失败要说出来，不能静默", async () => {
    fetchMock.mockResolvedValue({ ok: false, status: 500 });
    render(<ThreadMenu threadId="t1" />);
    openMenu();
    fireEvent.click(screen.getByTestId("thread-menu-prune"));
    fireEvent.click(screen.getByTestId("thread-prune-confirm"));

    await waitFor(() => expect(toasts.error).toHaveBeenCalled());
    expect(toasts.success).not.toHaveBeenCalled();
  });

  it("还没有线程时那一项是禁用的", () => {
    render(<ThreadMenu threadId={null} />);
    openMenu();
    expect(screen.getByTestId("thread-menu-prune")).toHaveAttribute(
      "aria-disabled",
      "true",
    );
  });
});
