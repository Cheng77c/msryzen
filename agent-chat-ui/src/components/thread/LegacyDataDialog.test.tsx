import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { LANG_STORAGE_KEY, LangProvider } from "@/i18n";
import { LegacyDataDialog } from "./LegacyDataDialog";

const toastMock = vi.hoisted(() => ({
  success: vi.fn(),
  error: vi.fn(),
}));

vi.mock("sonner", () => ({ toast: toastMock }));

beforeEach(() => {
  window.localStorage.setItem(LANG_STORAGE_KEY, "zh");
  toastMock.success.mockClear();
  toastMock.error.mockClear();
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
  window.localStorage.clear();
});

describe("LegacyDataDialog (§9.4)", () => {
  it("旧数据列表为空时不弹窗", async () => {
    const fetchMock = vi.fn(async (_input: RequestInfo | URL, _init?: RequestInit) =>
      new Response(JSON.stringify([]), { status: 200, headers: { "content-type": "application/json" } }),
    );
    vi.stubGlobal("fetch", fetchMock);

    render(
      <LangProvider>
        <LegacyDataDialog />
      </LangProvider>,
    );

    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(1));
    expect(String(fetchMock.mock.calls[0][0])).toBe("/api/state/legacy-data");
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("非空时展示版本与占用空间；暂不删除关闭且不发起删除请求；删除传 confirmed:true", async () => {
    const entries = [
      { path: "/data/state/v0.9", version: "0.9", bytes: 2097152 },
    ];
    const fetchMock = vi.fn(async (input: RequestInfo | URL, _init?: RequestInit) => {
      const url = String(input);
      if (url === "/api/state/legacy-data") {
        return new Response(JSON.stringify(entries), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      if (url === "/api/state/legacy-data/delete") {
        return new Response(null, { status: 204 });
      }
      throw new Error(`unexpected ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    const view = render(
      <LangProvider>
        <LegacyDataDialog />
      </LangProvider>,
    );

    const dlg = await screen.findByRole("dialog");
    expect(dlg).toHaveTextContent("检测到旧版本的数据");
    expect(dlg).toHaveTextContent("新版本无法读取");
    expect(dlg).toHaveTextContent("工作区中的文件不受影响");
    expect(dlg).toHaveTextContent("0.9");
    expect(dlg).toHaveTextContent("2.0 MB");

    fireEvent.click(screen.getByRole("button", { name: "暂不删除" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(fetchMock).toHaveBeenCalledTimes(1);

    // Re-rendering in the same session does not re-open once deferred.
    view.rerender(
      <LangProvider>
        <LegacyDataDialog />
      </LangProvider>,
    );
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(fetchMock).toHaveBeenCalledTimes(1);

    // New launch confirms deletion with { confirmed: true }.
    cleanup();
    render(
      <LangProvider>
        <LegacyDataDialog />
      </LangProvider>,
    );
    await screen.findByRole("dialog");
    fireEvent.click(screen.getByRole("button", { name: "删除" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    const delCall = fetchMock.mock.calls.find((c) => String(c[0]) === "/api/state/legacy-data/delete");
    expect(delCall).toBeTruthy();
    expect((delCall![1] as RequestInit).method).toBe("POST");
    expect((delCall![1] as RequestInit).body).toBe('{"confirmed":true}');
    expect(toastMock.success).toHaveBeenCalled();
  });

  it("兼容后端整型版本号与空版本号展示", async () => {
    const entries = [
      { path: "/data/state/db-v3", version: 3, bytes: 1048576 },
      { path: "/data/state/db-old", version: null, bytes: 512 },
    ];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (_input: RequestInfo | URL, _init?: RequestInit) =>
        new Response(JSON.stringify(entries), {
          status: 200,
          headers: { "content-type": "application/json" },
        }),
      ),
    );

    render(
      <LangProvider>
        <LegacyDataDialog />
      </LangProvider>,
    );

    const dlg = await screen.findByRole("dialog");
    expect(dlg).toHaveTextContent("版本 3 · 1.0 MB");
    expect(dlg).toHaveTextContent("版本未知 · 512 B");
  });
});
