// tab-session-naming-a §4.3: the sidebar row's menu renames in place and regenerates the title;
// the search matches the title and the original text.
import { cleanup, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { __resetTitleOverrides } from "@/lib/session-title";
import ThreadHistory from "./index";

const media = vi.hoisted(() => ({ large: true }));
vi.mock("@/hooks/useMediaQuery", () => ({ useMediaQuery: () => media.large }));
const toasts = vi.hoisted(() => ({ error: vi.fn(), message: vi.fn(), success: vi.fn() }));
vi.mock("sonner", () => ({ toast: toasts }));
const list = vi.hoisted(() => ({ threads: [] as unknown[] }));
vi.mock("@/providers/Thread", () => ({
  useThreads: () => ({
    threads: list.threads, getThreads: async () => [], setThreads: () => {}, threadsLoading: false,
    setThreadsLoading: () => {}, listMeta: { totals: {}, projects: [] }, loadMoreThreads: async () => {},
    surfaceThread: () => {}, addProject: async () => {}, removeProject: async () => {},
  }),
}));
vi.mock("@/providers/ThreadActivity", () => ({
  useThreadActivity: () => ({ rowStateOf: () => "idle", unreadOf: () => false, notify: { system: false, showTitle: true }, setNotify: async () => {} }),
}));
vi.mock("@/components/settings/SettingsView", () => ({ SettingsView: () => null }));

const calls: Array<{ url: string; body: unknown }> = [];
let regen: unknown = { title: "六针库迁移评估", title_by: "model" };
const realFetch = globalThis.fetch;

beforeEach(() => {
  calls.length = 0;
  list.threads = [
    { thread_id: "t1", metadata: { title: "谱库迁移评估", title_by: "model" },
      values: { messages: [{ type: "human", id: "m1", content: "请评估六针库迁移到新仪器的可行性" }] } },
    { thread_id: "t2", values: { messages: [{ type: "human", id: "m2", content: "核对开放搜索参数\n第二行" }] } },
  ];
  globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    calls.push({ url, body: init?.body ? JSON.parse(String(init.body)) : undefined });
    if (url.endsWith("/title/regenerate")) return new Response(JSON.stringify(regen), { status: regen ? 200 : 500 });
    if (url.endsWith("/title")) return new Response("{}", { status: 200 });
    return new Response(JSON.stringify({ deletions: [] }), { status: 200 });
  }) as typeof fetch;
});
afterEach(() => {
  cleanup();
  __resetTitleOverrides();
  globalThis.fetch = realFetch;
  vi.clearAllMocks();
});

const renderSidebar = () =>
  render(<NuqsTestingAdapter searchParams="?threadId=t2"><ThreadHistory /></NuqsTestingAdapter>);

async function openMenu(name: RegExp) {
  const row = screen.getByRole("button", { name }).closest("div")!;
  await userEvent.click(within(row).getByTestId("thread-row-more"));
}

describe("titles in the sidebar", () => {
  it("a model title replaces the long first message; without one the first line shows", () => {
    renderSidebar();
    expect(screen.getByRole("button", { name: /谱库迁移评估/ })).toBeInTheDocument();
    expect(screen.queryByText(/请评估六针库/)).toBeNull();
    expect(screen.getByRole("button", { name: "核对开放搜索参数" })).toBeInTheDocument();
  });
  it("search matches the title and the original text", async () => {
    renderSidebar();
    await userEvent.click(screen.getByTestId("sidebar-search"));
    const box = await screen.findByTestId("sidebar-search-input");
    await userEvent.type(box, "六针库");
    expect(screen.getByRole("button", { name: /谱库迁移评估/ })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "核对开放搜索参数" })).toBeNull();
    await userEvent.clear(box);
    await userEvent.type(box, "谱库迁移");
    expect(screen.getByRole("button", { name: /谱库迁移评估/ })).toBeInTheDocument();
  });
});

describe("rename", () => {
  it("edits in place; Enter saves with title_by user and the row shows the new name", async () => {
    renderSidebar();
    await openMenu(/谱库迁移评估/);
    await userEvent.click(screen.getByRole("menuitem", { name: "重命名" }));
    const input = await screen.findByTestId("thread-rename-input");
    expect(input).toHaveValue("谱库迁移评估");
    await userEvent.clear(input);
    await userEvent.type(input, "我的名字{Enter}");
    await waitFor(() => expect(screen.getByRole("button", { name: /我的名字/ })).toBeInTheDocument());
    expect(calls.find((c) => c.url.endsWith("/threads/t1/title"))?.body).toEqual({ title: "我的名字" });
  });
  it("Escape leaves the name alone and sends nothing", async () => {
    renderSidebar();
    await openMenu(/谱库迁移评估/);
    await userEvent.click(screen.getByRole("menuitem", { name: "重命名" }));
    const input = await screen.findByTestId("thread-rename-input");
    await userEvent.type(input, "改了{Escape}");
    expect(screen.queryByTestId("thread-rename-input")).toBeNull();
    expect(screen.getByRole("button", { name: /谱库迁移评估/ })).toBeInTheDocument();
    expect(calls.filter((c) => c.url.endsWith("/title"))).toHaveLength(0);
  });
  it("clearing the name revokes the rename (empty title sent)", async () => {
    renderSidebar();
    await openMenu(/谱库迁移评估/);
    await userEvent.click(screen.getByRole("menuitem", { name: "重命名" }));
    const input = await screen.findByTestId("thread-rename-input");
    await userEvent.clear(input);
    await userEvent.type(input, "{Enter}");
    await waitFor(() => expect(calls.find((c) => c.url.endsWith("/threads/t1/title"))?.body).toEqual({ title: "" }));
    // back to the first line of the original text
    await waitFor(() => expect(screen.getByRole("button", { name: /请评估六针库迁移到新仪器的可行性/ })).toBeInTheDocument());
  });
  it("more than 80 characters is refused with a message and nothing is sent", async () => {
    renderSidebar();
    await openMenu(/核对开放搜索参数/);
    await userEvent.click(screen.getByRole("menuitem", { name: "重命名" }));
    const input = await screen.findByTestId("thread-rename-input");
    await userEvent.clear(input);
    await userEvent.type(input, "字".repeat(81));
    await userEvent.type(input, "{Enter}");
    expect(await screen.findByRole("alert")).toHaveTextContent("不能超过 80 个字符");
    expect(calls.filter((c) => c.url.endsWith("/title"))).toHaveLength(0);
  });
});

describe("regenerate", () => {
  it("posts to the regenerate interface and shows the model's new title", async () => {
    renderSidebar();
    await openMenu(/核对开放搜索参数/);
    await userEvent.click(screen.getByRole("menuitem", { name: "重新生成标题" }));
    await waitFor(() => expect(screen.getByRole("button", { name: /六针库迁移评估/ })).toBeInTheDocument());
    expect(calls.some((c) => c.url.endsWith("/threads/t2/title/regenerate"))).toBe(true);
  });
  it("a failure is reported and the title is unchanged", async () => {
    regen = null;
    renderSidebar();
    await openMenu(/核对开放搜索参数/);
    await userEvent.click(screen.getByRole("menuitem", { name: "重新生成标题" }));
    await waitFor(() => expect(toasts.error).toHaveBeenCalled());
    expect(screen.getByRole("button", { name: "核对开放搜索参数" })).toBeInTheDocument();
    regen = { title: "六针库迁移评估", title_by: "model" };
  });
});
