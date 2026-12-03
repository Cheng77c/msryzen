// 设置 → 通知：开启时才请求一次权限；被拒绝保持关闭并说明；桌面外壳里经 desktop.notify、不请求权限；旧版外壳里整块不显示。
import { cleanup, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { ThreadActivityProvider } from "@/providers/ThreadActivity";
import { NotifySettings } from "./NotifySettings";

vi.mock("@/providers/Stream", () => ({ useStreamContext: () => ({ isLoading: false }) }));
vi.mock("@/providers/Thread", () => ({ useThreads: () => ({ threads: [] }) }));
vi.mock("@/lib/engine-ready", () => ({ useEngineReady: () => ({ engine: "waiting" }) }));

function mount() {
  render(
    <NuqsTestingAdapter>
      <ThreadActivityProvider>
        <NotifySettings />
      </ThreadActivityProvider>
    </NuqsTestingAdapter>,
  );
}

function stubNotification(permission: string, answer: string) {
  const request = vi.fn(async () => {
    Fake.permission = answer;
    return answer;
  });
  class Fake {
    static permission = permission;
    static requestPermission = request;
  }
  vi.stubGlobal("Notification", Fake);
  return request;
}

beforeEach(() => window.localStorage.clear());
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  delete (window as unknown as { desktop?: unknown }).desktop;
});

describe("NotifySettings", () => {
  it("默认关闭；勾选时请求权限，允许后保持开启并记住", async () => {
    const request = stubNotification("default", "granted");
    mount();
    const box = await screen.findByTestId("notify-system");
    expect(box).not.toBeChecked();
    expect(screen.getByTestId("notify-show-title")).toBeDisabled();
    await userEvent.click(box);
    await waitFor(() => expect(box).toBeChecked());
    expect(request).toHaveBeenCalledTimes(1);
    expect(JSON.parse(window.localStorage.getItem("msryzen.notify.v1")!)).toEqual({ system: true, showTitle: true });
  });

  it("权限被拒绝：保持关闭并说明，不再追问", async () => {
    const request = stubNotification("default", "denied");
    mount();
    const box = await screen.findByTestId("notify-system");
    await userEvent.click(box);
    await waitFor(() => expect(screen.getByText(/已拒绝通知权限/)).toBeInTheDocument());
    expect(box).not.toBeChecked();
    expect(box).toBeDisabled();
    expect(request).toHaveBeenCalledTimes(1);
  });

  it("旧版桌面外壳（没有 notify）里不显示（外壳主进程自己发系统通知）", () => {
    stubNotification("default", "granted");
    (window as unknown as { desktop: unknown }).desktop = { isShell: true };
    mount();
    expect(screen.queryByTestId("notify-settings")).toBeNull();
  });

  it("桌面外壳（有 notify）里显示：默认开启、说明不提浏览器权限，开关不请求权限", async () => {
    const request = stubNotification("default", "denied");
    (window as unknown as { desktop: unknown }).desktop = { isShell: true, notify: vi.fn(async () => true) };
    mount();
    const box = await screen.findByTestId("notify-system");
    await waitFor(() => expect(box).toBeChecked());
    expect(box).toBeEnabled();
    expect(screen.getByText(/AutoSearch 结束会发送系统通知/)).toBeInTheDocument();
    await userEvent.click(box);
    await waitFor(() => expect(box).not.toBeChecked());
    await userEvent.click(box);
    await waitFor(() => expect(box).toBeChecked());
    expect(request).not.toHaveBeenCalled();
    expect(JSON.parse(window.localStorage.getItem("msryzen.notify.v1")!)).toEqual({ system: true, showTitle: true });
  });
});
