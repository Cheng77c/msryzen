// 「界面优先」启动：桌面外壳在界面服务就绪时就进主界面，分析引擎、查看器在后台继续启动。
// 这里钉住就绪状态的来源（外壳通知 / 浏览器轮询）、各个界面在等待期间的样子，以及「等待期间不报错」。
import { act, cleanup, render, screen, waitFor } from "@testing-library/react";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import type { ReactNode } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import ThreadHistory from "@/components/thread/history";
import { ViewerLinkBlock } from "@/components/thread/shell/blocks/components/viewer-link";
import type { ShellServiceState } from "@/lib/desktop-shell";
import { EngineReadyProvider, fromServices, probeDelay, useEngineReady } from "./engine-ready";

const toast = vi.hoisted(() => ({ error: vi.fn(), success: vi.fn() }));
vi.mock("sonner", () => ({ toast }));

const threads = vi.hoisted(() => ({ getThreads: vi.fn(), setThreads: vi.fn(), setThreadsLoading: vi.fn() }));
vi.mock("@/providers/Thread", () => ({
  useThreads: () => ({
    threads: [{ thread_id: "t1", values: { messages: [{ type: "human", id: "m1", content: "用 TopPIC 搜库" }] } }],
    getThreads: threads.getThreads,
    setThreads: threads.setThreads,
    threadsLoading: false,
    setThreadsLoading: threads.setThreadsLoading,
    listMeta: { totals: {}, projects: [] },
    loadMoreThreads: vi.fn(),
    surfaceThread: vi.fn(),
    addProject: vi.fn(),
    removeProject: vi.fn(),
  }),
}));
vi.mock("@/hooks/useMediaQuery", () => ({ useMediaQuery: () => true }));
vi.mock("@/components/settings/SettingsView", () => ({ SettingsView: () => null }));

const svc = (agent: ShellServiceState["state"], viewer: ShellServiceState["state"] = "waiting"): ShellServiceState[] => [
  { name: "agent", state: agent },
  { name: "viewer", state: viewer },
  { name: "chatui", state: "ok" },
];

/** 假外壳：runtimeStatus 返回当前服务状态，push 模拟主进程的就绪通知 */
function installShell(initial: ShellServiceState[]) {
  let listener: ((s: ShellServiceState[]) => void) | null = null;
  (window as unknown as { desktop: unknown }).desktop = {
    isShell: true,
    platform: "win32",
    titlebarHeight: 36,
    mica: false,
    runtimeStatus: async () => ({ services: initial }),
    onServicesChanged: (cb: (s: ShellServiceState[]) => void) => {
      listener = cb;
      return () => {
        listener = null;
      };
    },
  };
  return { push: (s: ShellServiceState[]) => act(() => listener?.(s)) };
}

function Probe() {
  const { engine, viewerReady } = useEngineReady();
  return <p data-testid="probe">{`${engine}/${viewerReady}`}</p>;
}

const wrap = (ui: ReactNode) => (
  <NuqsTestingAdapter>
    <EngineReadyProvider>{ui}</EngineReadyProvider>
  </NuqsTestingAdapter>
);

beforeEach(() => {
  vi.clearAllMocks();
  threads.getThreads.mockResolvedValue([]);
});
afterEach(() => {
  cleanup();
  delete (window as unknown as { desktop?: unknown }).desktop;
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

describe("就绪状态的来源", () => {
  it("fromServices：引擎 ok 才就绪，failed 单独标出，查看器独立判断；没有服务信息（旧外壳）不拦", () => {
    expect(fromServices(svc("waiting"))).toEqual({ engine: "waiting", viewerReady: false });
    expect(fromServices(svc("ok", "ok"))).toEqual({ engine: "ready", viewerReady: true });
    expect(fromServices(svc("failed"))).toEqual({ engine: "failed", viewerReady: false });
    expect(fromServices(undefined)).toEqual({ engine: "ready", viewerReady: true });
    expect(fromServices([])).toEqual({ engine: "ready", viewerReady: true });
  });

  it("探测间隔先密后疏、封顶 5 秒", () => {
    const seq = [0, 1, 2, 3, 4, 9].map(probeDelay);
    expect(seq).toEqual([500, 1000, 2000, 4000, 5000, 5000]);
  });

  it("桌面外壳：先读状态（等待），外壳通知引擎就绪后自动变为就绪", async () => {
    const shell = installShell(svc("waiting"));
    render(wrap(<Probe />));
    await waitFor(() => expect(screen.getByTestId("probe").textContent).toBe("waiting/false"));
    await shell.push(svc("ok", "waiting"));
    expect(screen.getByTestId("probe").textContent).toBe("ready/false");
    await shell.push(svc("ok", "ok"));
    expect(screen.getByTestId("probe").textContent).toBe("ready/true");
  });

  it("桌面外壳：引擎启动失败 → failed（不是永远等待）", async () => {
    const shell = installShell(svc("waiting"));
    render(wrap(<Probe />));
    await waitFor(() => expect(screen.getByTestId("probe").textContent).toBe("waiting/false"));
    await shell.push(svc("failed", "failed"));
    expect(screen.getByTestId("probe").textContent).toBe("failed/false");
  });

  it("浏览器：对 /api/ok 带退避轮询，通了即就绪并停止轮询", async () => {
    vi.useFakeTimers();
    let up = false;
    const fetchMock = vi.fn(async () => ({ ok: up }) as Response);
    vi.stubGlobal("fetch", fetchMock);
    render(wrap(<Probe />));
    await act(async () => {});
    expect(fetchMock).toHaveBeenCalledWith("/api/ok", expect.anything());
    expect(screen.getByTestId("probe").textContent).toBe("waiting/true");
    up = true;
    await act(async () => {
      await vi.advanceTimersByTimeAsync(600);
    });
    expect(screen.getByTestId("probe").textContent).toBe("ready/true");
    const n = fetchMock.mock.calls.length;
    await act(async () => {
      await vi.advanceTimersByTimeAsync(20_000);
    });
    expect(fetchMock.mock.calls.length).toBe(n);
  });

  it("没有 Provider 时视为就绪（组件单测与此前一致）", () => {
    render(<Probe />);
    expect(screen.getByTestId("probe").textContent).toBe("ready/true");
  });
});

describe("等待期间的界面", () => {
  it("对话列表：显示「正在加载对话记录…」、不请求列表、不弹错误；就绪后自动加载并显示列表", async () => {
    const shell = installShell(svc("waiting"));
    render(wrap(<ThreadHistory />));
    expect(await screen.findByText("正在加载对话记录…")).toBeTruthy();
    expect(screen.queryByText("用 TopPIC 搜库")).toBeNull();
    expect(threads.getThreads).not.toHaveBeenCalled();
    expect(toast.error).not.toHaveBeenCalled();

    await shell.push(svc("ok", "waiting"));
    await waitFor(() => expect(threads.getThreads).toHaveBeenCalledTimes(1));
    expect(screen.queryByText("正在加载对话记录…")).toBeNull();
    expect(screen.getByText("用 TopPIC 搜库")).toBeTruthy();
    expect(toast.error).not.toHaveBeenCalled();
  });

  it("对话列表：引擎启动失败时只给一句说明，没有骨架行", async () => {
    installShell(svc("failed"));
    render(wrap(<ThreadHistory />));
    expect(await screen.findByText("分析引擎未能启动，暂无法加载对话记录")).toBeTruthy();
    expect(threads.getThreads).not.toHaveBeenCalled();
  });

  it("查看器没就绪：结果链接位置显示「结果查看器正在启动」，不给可点的链接；就绪后恢复链接", async () => {
    const shell = installShell(svc("ok", "waiting"));
    render(wrap(<ViewerLinkBlock name="结果" url="http://127.0.0.1:50005/d/1" views={[{ id: "v", title: "视图", url: "http://127.0.0.1:50005/v/1" }]} />));
    expect(await screen.findByText("结果查看器正在启动")).toBeTruthy();
    expect(screen.queryAllByRole("link")).toHaveLength(0);
    await shell.push(svc("ok", "ok"));
    expect(screen.queryByText("结果查看器正在启动")).toBeNull();
    expect(screen.getAllByRole("link").length).toBeGreaterThan(0);
  });
});
