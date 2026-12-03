import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";

import { LangProvider } from "@/i18n";
import { FileTreeBrowser } from "./file-tree-browser";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

it("shows server config/store reason for non-session 503 and does not fall back to browse-default", async () => {
  const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    if (url === "/api/list-dir") {
      return {
        ok: false,
        status: 503,
        json: async () => ({
          code: "DEMO_CONFIG_UNAVAILABLE",
          error: "demo configuration is unavailable",
        }),
      } as Response;
    }
    throw new Error(`unexpected fallback request to ${url}`);
  });
  vi.stubGlobal("fetch", fetchMock);

  render(
    <LangProvider>
      <FileTreeBrowser mode="file" onSelect={() => {}} onCancel={() => {}} initialPath="/some/dir" />
    </LangProvider>,
  );

  expect(await screen.findByText(/demo configuration is unavailable|演示配置不可用/)).toBeTruthy();
  expect(screen.queryByText(/会话尚未准备好/)).toBeNull();
  expect(fetchMock).toHaveBeenCalledTimes(1);
});

it("does not fall back to browse-default when list-dir returns 503 session unavailable", async () => {
  const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    if (url === "/api/list-dir") {
      return {
        ok: false,
        status: 503,
        json: async () => ({
          code: "DEMO_SESSION_UNAVAILABLE",
          error: "session is unavailable",
        }),
      } as Response;
    }
    throw new Error(`unexpected fallback request to ${url}`);
  });
  vi.stubGlobal("fetch", fetchMock);

  render(
    <LangProvider>
      <FileTreeBrowser mode="file" onSelect={() => {}} onCancel={() => {}} initialPath="/some/dir" />
    </LangProvider>,
  );

  expect(await screen.findByText(/会话尚未准备好/)).toBeTruthy();
  expect(fetchMock).toHaveBeenCalledTimes(1);
});
