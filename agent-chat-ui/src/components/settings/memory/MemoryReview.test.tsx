// Tests for Settings -> Memory list, detail, editing, 409 conflict, deletion confirmation, and provenance.
import { cleanup, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";

import { MemoryReview } from "./MemoryReview";

const PREFS = {
  scope: "user" as const,
  name: "reply-language.md",
  description: "跨项目长期生效的偏好",
  created_at: "2026-09-01T08:00:00.000000Z",
  updated_at: "2026-09-10T10:30:00.000000Z",
  written_by: "user" as const,
  source_thread: null,
  source_thread_exists: false,
  size_bytes: 512,
  stale: false,
};

const SWEEP = {
  scope: "workspace" as const,
  name: "fdr-policy.md",
  description: "固定 1% FDR 迭代参数。",
  created_at: "2026-09-01T08:00:00.000000Z",
  updated_at: "2026-09-12T12:15:00.000000Z",
  written_by: "agent" as const,
  source_thread: "t-origin",
  source_thread_exists: true,
  size_bytes: 1024,
  stale: false,
};

const STALE = {
  scope: "workspace" as const,
  name: "old-conclusion.md",
  description: "已被后续结论取代。",
  created_at: "2026-01-01T08:00:00.000000Z",
  updated_at: "2026-01-02T08:00:00.000000Z",
  written_by: "agent" as const,
  source_thread: "t-deleted",
  source_thread_exists: false,
  size_bytes: 300,
  stale: true,
};

const LIST = { memories: [PREFS, SWEEP, STALE] };
const USER_ONLY = { memories: [PREFS] };
const SWEEP_DETAIL = { ...SWEEP, body: "先固定 FDR，再动搜索参数。" };
const STALE_DETAIL = { ...STALE, body: "超过 90 天未更新的旧记录。" };

type RouteHandler = (url: string, init?: RequestInit) => { status: number; body: unknown };

function stubFetch(handlers: Record<string, RouteHandler>) {
  const mock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    const method = (init?.method ?? "GET").toUpperCase();
    const key = `${method} ${url}`;
    const exact = handlers[key];
    if (exact) {
      const res = exact(url, init);
      return {
        ok: res.status >= 200 && res.status < 300,
        status: res.status,
        json: async () => res.body,
      } as Response;
    }
    const prefix = Object.keys(handlers)
      .filter((k) => k.startsWith(`${method} `))
      .sort((a, b) => b.length - a.length)
      .find((k) => url.startsWith(k.slice(method.length + 1)));
    if (!prefix) {
      return { ok: false, status: 404, json: async () => ({}) } as Response;
    }
    const res = handlers[prefix](url, init);
    return {
      ok: res.status >= 200 && res.status < 300,
      status: res.status,
      json: async () => res.body,
    } as Response;
  });
  vi.stubGlobal("fetch", mock);
  return mock;
}

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("设置 → 记忆", () => {
  it("列出每一条，标明归属、记录方与长期未更新状态", async () => {
    stubFetch({ "GET /api/memory?thread_id=t1": () => ({ status: 200, body: LIST }) });
    render(<MemoryReview threadId="t1" />);

    const page = await screen.findByRole("region", { name: "记忆" });
    expect(within(page).getByRole("heading", { level: 2 })).toHaveTextContent("记忆");

    const prefs = await screen.findByTestId("memory-row-user-reply-language.md");
    expect(prefs).toHaveTextContent("reply-language.md");
    expect(prefs).toHaveTextContent("跨项目长期生效的偏好");
    expect(within(prefs).getByText("用户偏好")).toBeInTheDocument();
    expect(within(prefs).getByText("用户")).toBeInTheDocument();
    expect(within(prefs).getByText("在用")).toBeInTheDocument();

    const sweep = screen.getByTestId("memory-row-workspace-fdr-policy.md");
    expect(within(sweep).getByText("本工作区")).toBeInTheDocument();
    expect(within(sweep).getByText("agent")).toBeInTheDocument();
    expect(sweep).toHaveTextContent(/\d{4}-\d{2}-\d{2} \d{2}:\d{2}/);

    const staleRow = screen.getByTestId("memory-row-workspace-old-conclusion.md");
    expect(within(staleRow).getByText("长期未更新")).toBeInTheDocument();
    expect(screen.getByTestId("memory-counts")).toHaveTextContent("共 3 条");
  });

  it("没有当前线程时仅显示用户偏好并标明工作区作用域不可用", async () => {
    const mock = stubFetch({ "GET /api/memory": () => ({ status: 200, body: USER_ONLY }) });
    render(<MemoryReview threadId={null} />);

    await screen.findByTestId("memory-row-user-reply-language.md");
    expect(screen.getByTestId("memory-filter-workspace")).toBeDisabled();
    expect(screen.getByTestId("memory-workspace-unavailable")).toBeInTheDocument();
    expect(mock).toHaveBeenCalledWith("/api/memory", { cache: "no-store" });
  });

  it("一条记忆都没有时给一句话，读不到时与空状态区分", async () => {
    stubFetch({ "GET /api/memory": () => ({ status: 200, body: { memories: [] } }) });
    const { unmount } = render(<MemoryReview threadId={null} />);

    expect(await screen.findByText(/尚无记忆条目/)).toBeInTheDocument();
    expect(screen.getByTestId("memory-counts")).toHaveTextContent("共 0 条");
    unmount();

    stubFetch({ "GET /api/memory": () => ({ status: 500, body: {} }) });
    render(<MemoryReview threadId={null} />);
    expect(await screen.findByText("记忆条目暂时无法读取。")).toBeInTheDocument();
    expect(screen.queryByTestId("memory-counts")).toBeNull();
  });

  it("点开详情显示正文、记录方与来源会话链接，删除的会话显示已删除", async () => {
    const onNavigateThread = vi.fn();
    stubFetch({
      "GET /api/memory/workspace/fdr-policy.md?thread_id=t1": () => ({ status: 200, body: SWEEP_DETAIL }),
      "GET /api/memory/workspace/old-conclusion.md?thread_id=t1": () => ({ status: 200, body: STALE_DETAIL }),
      "GET /api/memory?thread_id=t1": () => ({ status: 200, body: LIST }),
    });
    const user = userEvent.setup();
    render(<MemoryReview threadId="t1" onNavigateThread={onNavigateThread} />);

    await user.click(await screen.findByTestId("memory-open-workspace-fdr-policy.md"));
    expect(await screen.findByTestId("memory-detail-body")).toHaveTextContent("先固定 FDR，再动搜索参数。");

    const link = screen.getByTestId("memory-source-thread-link");
    expect(link).toHaveAttribute("href", "/?threadId=t-origin");
    await user.click(link);
    expect(onNavigateThread).toHaveBeenCalledWith("t-origin");

    await user.click(screen.getByTestId("memory-detail-back"));
    await user.click(await screen.findByTestId("memory-open-workspace-old-conclusion.md"));
    expect(await screen.findByTestId("memory-source-thread-deleted")).toHaveTextContent("来源会话已删除");
    expect(screen.getByTestId("memory-detail")).toHaveTextContent("超过 90 天未更新");
  });

  it("编辑保存发送带 thread_id 的 PUT 并更新内容与记录方", async () => {
    const updated = {
      ...SWEEP_DETAIL,
      description: "更新后的 FDR 规则",
      body: "改为 1% 外部 FDR。",
      written_by: "user" as const,
      source_thread: null,
      source_thread_exists: false,
      updated_at: "2026-09-12T12:20:00.000000Z",
    };
    const mock = stubFetch({
      "GET /api/memory/workspace/fdr-policy.md?thread_id=t1": () => ({ status: 200, body: SWEEP_DETAIL }),
      "PUT /api/memory/workspace/fdr-policy.md?thread_id=t1": () => ({ status: 200, body: updated }),
      "GET /api/memory?thread_id=t1": () => ({ status: 200, body: LIST }),
    });
    const user = userEvent.setup();
    render(<MemoryReview threadId="t1" />);

    await user.click(await screen.findByTestId("memory-open-workspace-fdr-policy.md"));
    await screen.findByTestId("memory-detail-body");
    await user.click(screen.getByTestId("memory-edit-btn"));

    const descInput = screen.getByTestId("memory-edit-description");
    const bodyInput = screen.getByTestId("memory-edit-body");
    await user.clear(descInput);
    await user.type(descInput, "更新后的 FDR 规则");
    await user.clear(bodyInput);
    await user.type(bodyInput, "改为 1% 外部 FDR。");
    await user.click(screen.getByTestId("memory-edit-save"));

    expect(await screen.findByTestId("memory-detail-body")).toHaveTextContent("改为 1% 外部 FDR。");
    const putCall = mock.mock.calls.find(([, init]) => init?.method === "PUT");
    expect(putCall?.[0]).toBe("/api/memory/workspace/fdr-policy.md?thread_id=t1");
    expect(JSON.parse(String(putCall?.[1]?.body))).toEqual({
      description: "更新后的 FDR 规则",
      body: "改为 1% 外部 FDR。",
      updated_at: SWEEP.updated_at,
    });
  });

  it("编辑遇 409 冲突时提示，重新加载最新版本后返回列表同步显示新摘要与新时间", async () => {
    let reads = 0;
    const latest = {
      ...SWEEP_DETAIL,
      description: "模型并发写入的新摘要",
      body: "模型刚刚写入的新版本。",
      updated_at: "2026-09-12T15:45:00.000000Z",
    };
    stubFetch({
      "GET /api/memory/workspace/fdr-policy.md?thread_id=t1": () => {
        reads += 1;
        return { status: 200, body: reads === 1 ? SWEEP_DETAIL : latest };
      },
      "PUT /api/memory/workspace/fdr-policy.md?thread_id=t1": () => ({
        status: 409,
        body: { detail: { code: "MEMORY_CONFLICT", message: "modified" } },
      }),
      "GET /api/memory?thread_id=t1": () => ({ status: 200, body: LIST }),
    });
    const user = userEvent.setup();
    render(<MemoryReview threadId="t1" />);

    await user.click(await screen.findByTestId("memory-open-workspace-fdr-policy.md"));
    await screen.findByTestId("memory-detail-body");
    await user.click(screen.getByTestId("memory-edit-btn"));
    await user.click(screen.getByTestId("memory-edit-save"));

    expect(await screen.findByTestId("memory-edit-error")).toHaveTextContent("重新加载最新版本");
    await user.click(screen.getByTestId("memory-edit-reload"));
    expect(await screen.findByTestId("memory-detail-body")).toHaveTextContent("模型刚刚写入的新版本。");

    await user.click(screen.getByTestId("memory-detail-back"));
    const updatedRow = await screen.findByTestId("memory-row-workspace-fdr-policy.md");
    expect(updatedRow).toHaveTextContent("模型并发写入的新摘要");
    expect(updatedRow).toHaveTextContent("2026-09-12 23:45");
  });

  it("删除前先弹确认框，取消不删除，确认后发送带 thread_id 的 DELETE 并返回列表", async () => {
    const mock = stubFetch({
      "GET /api/memory/workspace/fdr-policy.md?thread_id=t1": () => ({ status: 200, body: SWEEP_DETAIL }),
      "DELETE /api/memory/workspace/fdr-policy.md?thread_id=t1": () => ({
        status: 200,
        body: { deleted: true, scope: "workspace", name: "fdr-policy.md" },
      }),
      "GET /api/memory?thread_id=t1": () => ({ status: 200, body: LIST }),
    });
    const user = userEvent.setup();
    render(<MemoryReview threadId="t1" />);

    await user.click(await screen.findByTestId("memory-open-workspace-fdr-policy.md"));
    await screen.findByTestId("memory-detail-body");
    await user.click(screen.getByTestId("memory-delete-btn"));

    expect(await screen.findByTestId("memory-delete-dialog")).toBeInTheDocument();
    expect(mock.mock.calls.some(([, init]) => init?.method === "DELETE")).toBe(false);

    await user.click(screen.getByTestId("memory-delete-cancel"));
    await waitFor(() => expect(screen.queryByTestId("memory-delete-dialog")).toBeNull());
    expect(mock.mock.calls.some(([, init]) => init?.method === "DELETE")).toBe(false);

    await user.click(screen.getByTestId("memory-delete-btn"));
    await user.click(await screen.findByTestId("memory-delete-confirm"));

    await screen.findByTestId("memory-row-user-reply-language.md");
    expect(screen.queryByTestId("memory-row-workspace-fdr-policy.md")).toBeNull();
    const delCall = mock.mock.calls.find(([, init]) => init?.method === "DELETE");
    expect(delCall?.[0]).toBe("/api/memory/workspace/fdr-policy.md?thread_id=t1");
  });

  it("筛选按用户偏好、本工作区、长期未更新分档，并按 thread_id 请求列表", async () => {
    const mock = stubFetch({
      "GET /api/memory?thread_id=t1": () => ({ status: 200, body: LIST }),
    });
    const user = userEvent.setup();
    render(<MemoryReview threadId="t1" />);

    await waitFor(() =>
      expect(mock).toHaveBeenCalledWith("/api/memory?thread_id=t1", { cache: "no-store" }),
    );
    await screen.findByTestId("memory-row-user-reply-language.md");

    await user.click(screen.getByTestId("memory-filter-stale"));
    expect(await screen.findAllByTestId(/^memory-row-/)).toHaveLength(1);
    expect(screen.getByTestId("memory-row-workspace-old-conclusion.md")).toBeInTheDocument();

    await user.click(screen.getByTestId("memory-filter-workspace"));
    expect(await screen.findAllByTestId(/^memory-row-/)).toHaveLength(1);
    expect(screen.getByTestId("memory-row-workspace-fdr-policy.md")).toBeInTheDocument();

    await user.click(screen.getByTestId("memory-filter-user"));
    expect(await screen.findAllByTestId(/^memory-row-/)).toHaveLength(1);
    expect(screen.getByTestId("memory-row-user-reply-language.md")).toBeInTheDocument();
  });
});
