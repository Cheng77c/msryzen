// 设置 → 权限：读出当前档位、点另一档发一次 PUT、保存失败回滚并提示、中英文案对称且
// 写明「内容会发给模型提供方」「凭据类位置始终禁止」。
import { cleanup, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";

import { LANG_STORAGE_KEY, LangProvider } from "@/i18n";
import { permissionsDictionaries } from "@/i18n/permissions";

import { PermissionsSettings } from "./PermissionsSettings";

type Call = { url: string; method: string; body?: string };

function stubFetch(current = "allow", failPut = false) {
  const calls: Call[] = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const method = (init?.method ?? "GET").toUpperCase();
      const body = init?.body as string | undefined;
      calls.push({ url: String(input), method, body });
      if (method === "PUT" && failPut) return { ok: false, status: 500, json: async () => ({}) } as Response;
      const value = method === "PUT" ? JSON.parse(body ?? "{}").outside_read : current;
      return {
        ok: true, status: 200,
        json: async () => ({ outside_read: value, choices: ["allow", "ask_per_dir"] }),
      } as Response;
    }),
  );
  return calls;
}

function renderIn(lang: "zh" | "en") {
  window.localStorage.setItem(LANG_STORAGE_KEY, lang);
  return render(<LangProvider><PermissionsSettings /></LangProvider>);
}

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  window.localStorage.clear();
});

describe("PermissionsSettings", () => {
  it("shows the current choice and saves the other one with a PUT", async () => {
    const calls = stubFetch("allow");
    renderIn("zh");
    const allow = await screen.findByTestId("outside-read-allow");
    await waitFor(() => expect(allow).toHaveAttribute("aria-checked", "true"));
    await userEvent.click(screen.getByTestId("outside-read-ask_per_dir"));
    await waitFor(() =>
      expect(screen.getByTestId("outside-read-ask_per_dir")).toHaveAttribute("aria-checked", "true"));
    const put = calls.find((c) => c.method === "PUT");
    expect(put?.url).toMatch(/\/permissions-settings$/);
    expect(JSON.parse(put?.body ?? "")).toEqual({ outside_read: "ask_per_dir" });
    expect(screen.getByText(/发送给模型提供方/)).toBeInTheDocument();
    expect(screen.getByText(/始终禁止读取/)).toBeInTheDocument();
  });

  it("rolls back and says so when saving fails", async () => {
    stubFetch("allow", true);
    renderIn("en");
    const allow = await screen.findByTestId("outside-read-allow");
    await waitFor(() => expect(allow).toHaveAttribute("aria-checked", "true"));
    await userEvent.click(screen.getByTestId("outside-read-ask_per_dir"));
    expect(await screen.findByRole("alert")).toHaveTextContent("could not be saved");
    expect(screen.getByTestId("outside-read-allow")).toHaveAttribute("aria-checked", "true");
  });

  it("has the same keys in both languages, without 你/您 in Chinese", () => {
    const { zh, en } = permissionsDictionaries;
    expect(Object.keys(en).sort()).toEqual(Object.keys(zh).sort());
    for (const text of Object.values(zh)) expect(text).not.toMatch(/[你您]/);
    for (const text of Object.values(en)) expect(text).not.toMatch(/[一-鿿]/);
  });
});
