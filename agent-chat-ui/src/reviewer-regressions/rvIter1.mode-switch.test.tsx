import { act, renderHook, waitFor } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import { useDemoSettingsReadOnly } from "@/lib/demo-mode";

it("同一页面从演示后端切到无预设的普通后端，工具管理恢复可写", async () => {
  window.history.replaceState({}, "", "/?apiUrl=http%3A%2F%2Fdemo.invalid");
  const fetchMock = vi.fn(
    async (input: RequestInfo | URL) =>
      new Response(
        JSON.stringify({
          presets: String(input).includes("demo.invalid")
            ? [{ id: "demo" }]
            : [],
        }),
        { status: 200 },
      ),
  );
  vi.stubGlobal("fetch", fetchMock);
  const first = renderHook(() => useDemoSettingsReadOnly());
  await waitFor(() => expect(first.result.current).toBe(true));
  first.unmount();
  window.history.replaceState({}, "", "/?apiUrl=http%3A%2F%2Fordinary.invalid");
  const second = renderHook(() => useDemoSettingsReadOnly());
  await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(2));
  await waitFor(() => expect(second.result.current).toBe(false));
  second.unmount();
  fetchMock.mockRejectedValueOnce(new Error("network error"));
  window.history.replaceState({}, "", "/?apiUrl=http%3A%2F%2Ferror.invalid");
  const failed = renderHook(() => useDemoSettingsReadOnly());
  await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(3));
  await act(async () => {
    await Promise.resolve();
  });
  expect(failed.result.current).toBe(false);
  vi.unstubAllGlobals();
  window.history.replaceState({}, "", "/");
});
