// 界面优先启动：引擎还没起来时不能铸线程 id 写进 URL。
// 此前引擎未就绪时注册请求失败、id 仍照写进 URL，对话流随即为这个未注册的线程拉历史；
// SDK 对连接失败会自动重试，引擎就绪后重试落到服务器上得到 404（「Thread with ID … not found」）。
import { act, renderHook, waitFor } from "@testing-library/react";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import type { ReactNode } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { useRegisteredThreadId } from "./useRegisteredThreadId";

const engine = vi.hoisted(() => ({ state: "waiting" as "checking" | "waiting" | "failed" | "ready" }));
vi.mock("@/lib/engine-ready", () => ({ useEngineReady: () => ({ engine: engine.state, viewerReady: true }) }));

const fetchMock = vi.fn();
const wrapper = ({ children }: { children: ReactNode }) => <NuqsTestingAdapter>{children}</NuqsTestingAdapter>;

beforeEach(() => {
  fetchMock.mockReset();
  fetchMock.mockResolvedValue({ ok: true });
  vi.stubGlobal("fetch", fetchMock);
});
afterEach(() => vi.unstubAllGlobals());

describe("useRegisteredThreadId 与引擎就绪状态", () => {
  it.each(["checking", "waiting"] as const)("引擎%s时：不注册、不写 URL", async (state) => {
    engine.state = state;
    const { result } = renderHook(() => useRegisteredThreadId(), { wrapper });
    await act(async () => {
      await new Promise((r) => setTimeout(r, 30));
    });
    expect(fetchMock).not.toHaveBeenCalled();
    expect(result.current[0]).toBeNull();
  });

  it("引擎就绪后：先注册线程，再把 id 写进 URL", async () => {
    engine.state = "waiting";
    const { result, rerender } = renderHook(() => useRegisteredThreadId(), { wrapper });
    engine.state = "ready";
    rerender();
    await waitFor(() => expect(result.current[0]).toMatch(/^[0-9a-f-]{36}$/));
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(fetchMock.mock.calls[0][0]).toMatch(/\/threads$/);
    expect(JSON.parse(fetchMock.mock.calls[0][1].body).thread_id).toBe(result.current[0]);
  });

  it("引擎启动失败：仍照旧尽力而为地写进 URL，界面不卡在没有线程", async () => {
    engine.state = "failed";
    fetchMock.mockRejectedValue(new Error("down"));
    const { result } = renderHook(() => useRegisteredThreadId(), { wrapper });
    await waitFor(() => expect(result.current[0]).toBeTruthy());
  });
});
