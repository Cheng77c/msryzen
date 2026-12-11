// 设置入口（设计稿 §2.5）：齿轮按钮打开屏幕居中的「设置」模态弹窗，里面只有「工具管理」。
// 注册工具的文件夹选择器要在模态弹窗里照样能点、Esc 先关它再关弹窗。
import { cleanup, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { afterEach, describe, expect, it, vi } from "vitest";

import { resetToolRegistry, type RegistryTool } from "@/lib/tool-registry/registry";
import { SettingsButton } from "./SettingsSheet";

vi.mock("sonner", () => ({ toast: { success: vi.fn(), error: vi.fn() } }));

const SAGE: RegistryTool = {
  name: "sage", label: "Sage", summary: "", family: ["bottom-up", "search-engine"],
  version: "0.14", origin: "builtin", enabled: true, available: true,
  unavailable_reason: null, multi_parent: "single", inputs: [], outputs: [],
};

const DIRS: Record<string, string[]> = { "/home/me": ["notes"], "/": ["packs"], "/packs": ["demo"] };

function reply(status: number, body?: unknown): Response {
  return { ok: status >= 200 && status < 300, status, json: async () => body } as Response;
}

/** Registry list, plus the real FileTreeBrowser's two routes and pack inspection. */
function stubBackend() {
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (/\/api\/tools(\?|$)/.test(url)) return reply(200, { rev: "r1", tools: [SAGE], invalid: [] });
    if (url === "/api/browse-default") return reply(200, { path: "/home/me" });
    if (url === "/api/list-dir") {
      const { path } = JSON.parse(String(init!.body)) as { path: string };
      return reply(200, { path, entries: (DIRS[path] ?? []).map((name) => ({ name, is_dir: true })) });
    }
    if (url.endsWith("/api/tools/packs/inspect")) {
      return reply(200, {
        ok: true, errors: [], name: "demo", label: "Demo", version: "0.1", summary: "",
        family: ["database"], params_count: 1, inputs: [], outputs: [],
        availability: { available: true, reasons: [] }, has_example: false, size_bytes: 10,
      });
    }
    return reply(404, {});
  });
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

async function openSettings() {
  // user-event refuses to click anything under `pointer-events: none`, which is
  // how a modal Radix dialog locks everything outside itself — so these clicks
  // fail exactly where a real browser would.
  const user = userEvent.setup();
  render(
    <NuqsTestingAdapter searchParams="?threadId=t1">
      <SettingsButton />
    </NuqsTestingAdapter>,
  );
  expect(screen.queryByRole("dialog")).toBeNull();
  await user.click(screen.getByRole("button", { name: "设置" }));
  const dialog = await screen.findByRole("dialog", { name: "设置" });
  return { user, dialog };
}

afterEach(() => {
  cleanup();
  resetToolRegistry();
  vi.unstubAllGlobals();
});

describe("SettingsButton", () => {
  it("opens a centred modal dialog on the current thread's tool registry", async () => {
    const fetchMock = stubBackend();
    const { dialog } = await openSettings();

    // A centred box over an overlay, not the old right-hand sheet.
    expect(dialog).toHaveAttribute("data-slot", "dialog-content");
    expect(dialog).toHaveClass("inset-0", "m-auto");
    expect(document.querySelector('[data-slot="dialog-overlay"]')).not.toBeNull();
    expect(document.querySelector('[data-slot="sheet-content"]')).toBeNull();

    const region = within(dialog).getByRole("region", { name: "工具管理" });
    expect(within(region).getByRole("heading", { name: "工具管理" })).toBeInTheDocument();
    expect(await within(region).findByTestId("tool-row-sage")).toBeInTheDocument();
    // Same thread as the workbench, so the two share one registry cache
    // instead of evicting each other's.
    expect(fetchMock).toHaveBeenCalledWith("/api/api/tools?thread_id=t1", { cache: "no-store" });
  });

  it("closes on Esc and on ✕", async () => {
    stubBackend();
    const { user } = await openSettings();
    await user.keyboard("{Escape}");
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());

    await user.click(screen.getByRole("button", { name: "设置" }));
    const dialog = await screen.findByRole("dialog", { name: "设置" });
    await user.click(within(dialog).getByRole("button", { name: "关闭" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
  });

  it("the folder picker of 注册工具 works inside the modal, and Esc closes it before the dialog", async () => {
    const fetchMock = stubBackend();
    const { user, dialog } = await openSettings();
    await within(dialog).findByTestId("tool-row-sage");

    await user.click(within(dialog).getByRole("button", { name: "＋ 注册工具" }));
    // Found by role, so the picker is not inside an aria-hidden subtree either.
    const select = await screen.findByRole("button", { name: "选择此文件夹" });
    expect(dialog).toContainElement(select);

    await user.click(screen.getByTitle("文件系统根目录"));
    await user.click(await screen.findByRole("button", { name: "packs" }));
    await screen.findByRole("button", { name: "demo" });
    expect(document.querySelector("ul.divide-y li button")).toHaveTextContent("demo");

    // Esc with the picker open closes the picker only.
    await user.keyboard("{Escape}");
    await waitFor(() => expect(screen.queryByRole("button", { name: "选择此文件夹" })).toBeNull());
    expect(screen.getByRole("dialog", { name: "设置" })).toBeInTheDocument();

    // Pick again, all the way to the inspection report.
    await user.click(within(dialog).getByRole("button", { name: "＋ 注册工具" }));
    await user.click(await screen.findByTitle("文件系统根目录"));
    await user.click(await screen.findByRole("button", { name: "packs" }));
    await screen.findByRole("button", { name: "demo" });
    await user.click(screen.getByRole("button", { name: "选择此文件夹" }));
    expect(await within(dialog).findByTestId("pack-report")).toHaveTextContent("Demo");
    expect(fetchMock).toHaveBeenCalledWith(
      expect.stringMatching(/\/api\/tools\/packs\/inspect$/),
      expect.objectContaining({ body: JSON.stringify({ path: "/packs" }) }),
    );

    await user.keyboard("{Escape}");
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
  }, 15_000);
});
