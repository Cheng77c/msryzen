// 删除会话（E-P11）：菜单、确认框、进度、失败说明、会话已被别处删除。
// 接口形状取自后端 api/thread_delete.py 文件头的契约；fetch 按路径路由，逐个用例改应答。
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { requestDelete } from "@/lib/session-delete";
import ThreadHistory from "./index";

const media = vi.hoisted(() => ({ large: true }));
vi.mock("@/hooks/useMediaQuery", () => ({ useMediaQuery: () => media.large }));
const toasts = vi.hoisted(() => ({ success: vi.fn(), error: vi.fn(), warning: vi.fn() }));
vi.mock("sonner", () => ({ toast: toasts }));

const BASE_THREADS = [
  { thread_id: "t1", values: { messages: [{ type: "human", id: "m1", content: "用 TopPIC 搜库" }] } },
  { thread_id: "t2", values: { messages: [{ type: "human", id: "m2", content: "核对开放搜索参数" }] } },
];
const list = vi.hoisted(() => ({
  threads: [] as unknown[],
  setThreads: vi.fn(),
  getThreads: vi.fn(async () => [] as unknown[]),
}));
vi.mock("@/providers/Thread", () => ({
  useThreads: () => ({
    threads: list.threads,
    getThreads: list.getThreads,
    setThreads: list.setThreads,
    threadsLoading: false,
    setThreadsLoading: () => {},
    listMeta: { totals: {}, projects: [] },
    loadMoreThreads: async () => {},
    surfaceThread: () => {},
    addProject: async () => {},
    removeProject: async () => {},
  }),
}));
vi.mock("@/providers/ThreadActivity", () => ({
  useThreadActivity: () => ({
    rowStateOf: () => "idle",
    unreadOf: () => false,
    notify: { system: false, showTitle: true },
    setNotify: async () => {},
  }),
}));
vi.mock("@/components/settings/SettingsView", () => ({ SettingsView: () => null }));

const PREVIEW = {
  thread_id: "t1",
  will_delete: {
    conversation: true, workflows: 2, runs: 3, nodes: 5, autosearch_runs: 0,
    output_dirs: [{ path: "/ws/jobs/t1/td/run-a", bytes: 1048576 }],
    artifact_dirs: [{ path: "/ws/.artifacts/a1", bytes: 524288 }],
    autosearch_dirs: [], uploads: [], total_bytes: 1572864, rows: { nodes: 5 },
  },
  will_keep: {
    raw_data: true, skipped_paths: [],
    shared_files: [{ path: "/ws/uploads/shared.mzML", referenced_by: ["t9"] }],
  },
  blockers: [] as unknown[],
  deleting: false,
};

type Reply = { status: number; body?: unknown };
const net = vi.hoisted(() => ({
  routes: {} as Record<string, Reply | ((init?: RequestInit) => Reply | Promise<Reply>)>,
  calls: [] as string[],
}));
const json = (r: Reply) =>
  new Response(JSON.stringify(r.body ?? {}), { status: r.status, headers: { "content-type": "application/json" } });
function fakeFetch(input: RequestInfo | URL, init?: RequestInit): Promise<Response> {
  const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
  const key = `${init?.method ?? "GET"} ${url.replace(/^\/api/, "")}`;
  net.calls.push(key);
  const r = net.routes[key];
  if (!r) return Promise.resolve(json({ status: 404, body: { detail: "no route " + key } }));
  return Promise.resolve(typeof r === "function" ? r(init) : r).then(json);
}

const realFetch = globalThis.fetch;
beforeEach(() => {
  media.large = true;
  list.threads = BASE_THREADS;
  list.setThreads.mockClear();
  list.getThreads.mockClear();
  list.getThreads.mockImplementation(async () => []);
  list.setThreads.mockReset();
  toasts.success.mockClear();
  toasts.error.mockClear();
  toasts.warning.mockClear();
  net.calls = [];
  net.routes = {
    "GET /threads/deletions": { status: 200, body: { deletions: [] } },
    "GET /threads/t1/deletion-preview": { status: 200, body: PREVIEW },
    "GET /threads/t1/deletion-status": { status: 200, body: { thread_id: "t1", state: "none" } },
    "GET /threads/t2/deletion-status": { status: 200, body: { thread_id: "t2", state: "none" } },
  };
  globalThis.fetch = fakeFetch as typeof fetch;
  window.fetch = fakeFetch as typeof fetch;
});
afterEach(() => {
  cleanup();
  vi.useRealTimers();
  globalThis.fetch = realFetch;
  window.fetch = realFetch;
});

function renderSidebar(searchParams = "") {
  const onUrlUpdate = vi.fn();
  render(
    <NuqsTestingAdapter searchParams={searchParams} onUrlUpdate={onUrlUpdate}>
      <ThreadHistory />
    </NuqsTestingAdapter>,
  );
  return onUrlUpdate;
}

async function openDelete(name = /用 TopPIC 搜库/) {
  const row = screen.getByRole("button", { name }).closest("div")!;
  await userEvent.click(within(row).getByTestId("thread-row-more"));
  await userEvent.click(screen.getByRole("menuitem", { name: /删除会话/ }));
  return screen.findByTestId("delete-session-dialog");
}

const focus = () => act(async () => {
  window.dispatchEvent(new Event("focus"));
});

/** Deletes t1 (202, listed as stopping) and, once its row shows as deleting, lets the backend finish it. */
async function deleteT1ThenFinish() {
  let gone = false;
  const entry = { thread_id: "t1", stage: "stopping", started_at: "x", last_error: null, files_left: 0 };
  net.routes["POST /threads/t1/delete"] = { status: 202, body: { status: "stopping", thread_id: "t1" } };
  net.routes["GET /threads/deletions"] = () => ({ status: 200, body: { deletions: gone ? [] : [entry] } });
  net.routes["GET /threads/t1/deletion-status"] = () =>
    ({ status: 200, body: { thread_id: "t1", state: gone ? "deleted" : "stopping", refused: [] } });
  renderSidebar();
  await openDelete();
  await userEvent.click(await screen.findByTestId("sd-confirm"));
  expect(await screen.findByTestId("thread-row-deleting")).toBeInTheDocument();
  gone = true;
}

describe("1 会话列表每项有「删除会话」菜单", () => {
  it("菜单项存在，点开后弹出确认框并请求删除预览", async () => {
    renderSidebar();
    const dialog = await openDelete();
    expect(dialog).toHaveTextContent("删除会话");
    expect(dialog).toHaveTextContent("用 TopPIC 搜库");
    await waitFor(() => expect(net.calls).toContain("GET /threads/t1/deletion-preview"));
  });

  it("触屏（抽屉）里是直接的删除按钮", async () => {
    media.large = false;
    renderSidebar("?chatHistoryOpen=true");
    expect(await screen.findAllByTestId("thread-delete")).toHaveLength(2);
  });
});

describe("2 确认框：将删除 / 将保留 / 阻断", () => {
  it("书面列出流程数、运行数、产物目录和总大小，以及将保留的原始数据与被引用的文件", async () => {
    renderSidebar();
    await openDelete();
    const will = await screen.findByTestId("sd-will-delete");
    expect(will).toHaveTextContent("流程 2 个，运行 3 次，节点 5 个");
    expect(will).toHaveTextContent("产物目录 2 个，合计 1.5 MB");
    expect(will).toHaveTextContent("/ws/jobs/t1/td/run-a");
    expect(will).toHaveTextContent("/ws/.artifacts/a1");
    const keep = screen.getByTestId("sd-will-keep");
    expect(keep).toHaveTextContent(/客户目录.*原始数据文件/);
    expect(keep).toHaveTextContent("/ws/uploads/shared.mzML");
    expect(keep).toHaveTextContent("被 t9 引用");
    expect(screen.getByTestId("sd-confirm")).toBeEnabled();
  });

  it("预览带 blockers：说明原因（保留路径），确认按钮不可用，点了也不会发出删除请求", async () => {
    net.routes["GET /threads/t1/deletion-preview"] = {
      status: 200,
      body: {
        ...PREVIEW,
        blockers: [
          {
            code: "CROSS_SESSION_REFERENCE",
            kind: "path",
            path: "/ws/uploads/shared.mzML",
            sessions: ["t9"],
            detail: "t9 refers to /ws/uploads/shared.mzML, inside /ws/jobs/t1/td/run-a",
          },
        ],
      },
    };
    renderSidebar();
    await openDelete();
    const blockers = await screen.findByTestId("sd-blockers");
    expect(blockers).toHaveTextContent("暂时不能删除");
    expect(blockers).toHaveTextContent("/ws/uploads/shared.mzML");
    const confirm = screen.getByTestId("sd-confirm");
    expect(confirm).toBeDisabled();
    await userEvent.click(confirm);
    expect(net.calls).not.toContain("POST /threads/t1/delete");
  });

  it("预览请求失败（410 已删除）：说明并只留关闭，不能确认", async () => {
    net.routes["GET /threads/t1/deletion-preview"] = {
      status: 410,
      body: { code: "THREAD_DELETED", message: "conversation t1 was deleted", details: [] },
    };
    renderSidebar();
    await openDelete();
    expect(await screen.findByTestId("sd-failure")).toHaveTextContent("该会话已被删除");
    expect(screen.queryByTestId("sd-confirm")).toBeNull();
  });
});

it("sends explicit JSON confirmation with the delete request", async () => {
  const post = vi.fn(() => ({ status: 200 }));
  net.routes["POST /threads/t1/delete"] = post;
  await requestDelete("t1");
  expect(post).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ body: '{"confirmed":true}' }));
});

describe("3 删除进行中", () => {
  async function confirmWith202(stage: "stopping" | "cleaning") {
    net.routes["POST /threads/t1/delete"] =
      { status: 202, body: { status: stage, thread_id: "t1", files_left: 0, pending: [], remaining: [] } };
    renderSidebar();
    await openDelete();
    await userEvent.click(await screen.findByTestId("sd-confirm"));
  }

  it("202 之后该行显示「正在删除」，不可打开、没有菜单", async () => {
    net.routes["GET /threads/deletions"] = {
      status: 200,
      body: { deletions: [{ thread_id: "t1", stage: "stopping", started_at: "x", last_error: null, files_left: 0 }] },
    };
    await confirmWith202("stopping");
    const row = await screen.findByTestId("thread-row-deleting");
    expect(row).toHaveTextContent("用 TopPIC 搜库");
    expect(row).toHaveTextContent("正在删除");
    expect(row.tagName).not.toBe("BUTTON");
    expect(screen.queryByRole("button", { name: /用 TopPIC 搜库/ })).toBeNull();
    expect(screen.getAllByTestId("thread-row-more")).toHaveLength(1); // 只剩 t2 的菜单
  });

  it("按删除进度显示阶段；文件清理进行时显示剩余数量", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const entry = (stage: string, left: number) => ({
      status: 200,
      body: { deletions: [{ thread_id: "t1", stage, started_at: "x", last_error: null, files_left: left }] },
    });
    let current = entry("stopping", 0);
    net.routes["GET /threads/deletions"] = () => current;
    await confirmWith202("stopping");
    expect(await screen.findByTestId("thread-row-deleting")).toHaveTextContent("正在停止运行");
    current = entry("db_deleted", 3);
    await act(() => vi.advanceTimersByTimeAsync(2100));
    await waitFor(() => expect(screen.getByTestId("thread-row-deleting")).toHaveTextContent("正在清理文件，剩余 3 项"));
  });

  it("清理带 last_error（文件被占用）：说明将在下次启动时继续清理", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    net.routes["GET /threads/deletions"] = {
      status: 200,
      body: { deletions: [{ thread_id: "t1", stage: "db_deleted", started_at: "x", last_error: "busy: C:\\a\\b", files_left: 2 }] },
    };
    await confirmWith202("cleaning");
    expect(await screen.findByTestId("thread-row-deleting")).toHaveTextContent("下次启动时继续清理");
  });

  it("删完后从列表消失：进度表里没有了、状态为 deleted", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    await deleteT1ThenFinish();
    await act(() => vi.advanceTimersByTimeAsync(2100));
    await waitFor(() => expect(screen.queryByTestId("thread-row-deleting")).toBeNull());
    // 列表数据由 Thread provider 持有（这里是桩）：确认删完后去掉该会话的是 setThreads
    const updater = list.setThreads.mock.calls.at(-1)![0] as (p: Array<{ thread_id: string }>) => unknown[];
    expect(updater([{ thread_id: "t1" }, { thread_id: "t2" }])).toEqual([{ thread_id: "t2" }]);
    expect(toasts.success).toHaveBeenCalledWith("会话已删除");
    const settled = net.calls.length; // once done, the poll stops: no request in the next ten minutes
    await act(() => vi.advanceTimersByTimeAsync(10 * 60_000));
    expect(net.calls.length).toBe(settled);
  });

  it("200 直接删完：行立即移除（setThreads 去掉该会话）", async () => {
    net.routes["POST /threads/t1/delete"] = { status: 200, body: { status: "deleted", thread_id: "t1", refused: [] } };
    renderSidebar();
    await openDelete();
    await userEvent.click(await screen.findByTestId("sd-confirm"));
    await waitFor(() => expect(list.setThreads).toHaveBeenCalled());
    const updater = list.setThreads.mock.calls.at(-1)![0] as (p: Array<{ thread_id: string }>) => unknown[];
    expect(updater([{ thread_id: "t1" }, { thread_id: "t2" }])).toEqual([{ thread_id: "t2" }]);
    expect(toasts.success).toHaveBeenCalledWith("会话已删除");
  });

  it("200 但有未能删除的路径：列出这些路径", async () => {
    net.routes["POST /threads/t1/delete"] = {
      status: 200,
      body: { status: "deleted", thread_id: "t1", refused: [{ path: "/ws/jobs/t1/x", reason: "REFUSED outside root" }] },
    };
    renderSidebar();
    await openDelete();
    await userEvent.click(await screen.findByTestId("sd-confirm"));
    await waitFor(() => expect(toasts.warning).toHaveBeenCalled());
    expect(toasts.warning.mock.calls[0][1].description).toContain("/ws/jobs/t1/x");
  });

  it("后台阶段才被拒绝（状态为 refused）：行恢复为普通行，并说明原因与其中的路径和数字", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    let refused = false;
    net.routes["GET /threads/deletions"] = () => ({
      status: 200,
      body: { deletions: refused ? [] : [{ thread_id: "t1", stage: "stopping", started_at: "x", last_error: null, files_left: 0 }] },
    });
    net.routes["GET /threads/t1/deletion-status"] = () => ({
      status: 200,
      body: refused
        ? {
            thread_id: "t1",
            state: "refused",
            code: "RUN_NOT_STOPPABLE",
            message: "something in the conversation could not be stopped",
            details: [{ kind: "node", id: "n7", status: "RUNNING", message: "pid 4242 still alive" }],
          }
        : { thread_id: "t1", state: "stopping" },
    });
    await confirmWith202("stopping");
    await screen.findByTestId("thread-row-deleting");
    refused = true;
    await act(() => vi.advanceTimersByTimeAsync(2100));
    await waitFor(() => expect(screen.queryByTestId("thread-row-deleting")).toBeNull());
    expect(screen.getByRole("button", { name: /用 TopPIC 搜库/ })).toBeInTheDocument();
    const description = toasts.error.mock.calls.at(-1)![1].description as string;
    expect(description).toContain("无法停止的运行");
    expect(description).toContain("4242");
    expect(description).not.toContain("still alive");
  });
});

describe("3a 没有删除中的会话时不轮询", () => {
  it("打开着会话、无删除中会话：10 分钟内 /threads/deletions 与删除状态都是 0 次", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    renderSidebar("?threadId=t1");
    await act(() => vi.advanceTimersByTimeAsync(10 * 60_000));
    expect(net.calls.filter((c) => c.includes("/deletion"))).toEqual([]); // no /threads/deletions, no per-thread status
  });
});

describe("3b 后台被拒的瞬间", () => {
  it("清掉标记与写下拒绝原因之间状态会短暂读作 none：不能当成「没这回事」而丢掉拒绝说明", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const seq = [
      { thread_id: "t1", state: "none" },
      { thread_id: "t1", state: "refused", code: "CROSS_SESSION_REFERENCE", message: "m", details: [{ path: "/ws/p", sessions: ["t9"] }] },
    ];
    let i = 0;
    let listCalls = 0;
    net.routes["GET /threads/deletions"] = () => ({
      status: 200,
      body: { deletions: listCalls++ === 0 ? [{ thread_id: "t1", stage: "stopping" }] : [] },
    });
    net.routes["GET /threads/t1/deletion-status"] = () => ({ status: 200, body: seq[Math.min(i++, 1)] });
    net.routes["POST /threads/t1/delete"] = { status: 202, body: { status: "stopping", thread_id: "t1" } };
    renderSidebar();
    await openDelete();
    await userEvent.click(await screen.findByTestId("sd-confirm"));
    await act(() => vi.advanceTimersByTimeAsync(2100));
    await act(() => vi.advanceTimersByTimeAsync(2100));
    await waitFor(() => expect(toasts.error).toHaveBeenCalled());
    expect(toasts.error.mock.calls.at(-1)![1].description).toContain("/ws/p");
  });
});

describe("4 失败：409 的四个码与 400", () => {
  const cases: Array<[number, string, string, unknown[], string]> = [
    [409, "RUN_NOT_STOPPABLE", "无法停止的运行", [{ kind: "node", id: "n7", status: "RUNNING", message: "pid 4242 still alive" }], "4242"],
    [409, "CROSS_SESSION_REFERENCE", "其他会话正在使用", [{ kind: "path", sessions: ["t9"], path: "/ws/a/b.mzML", detail: "t9 refers to /ws/a/b.mzML" }], "/ws/a/b.mzML"],
    [409, "CHANGED_DURING_DELETE", "确认期间会话内容发生了变化", [{ message: "3 new files since preview" }], "3"],
    [400, "BAD_THREAD_ID", "会话编号无效", [], "42"],
  ];
  for (const [status, code, heading, details, original] of cases) {
    it(`${status} ${code}：书面说明 + 原始信息，且什么都没标成「正在删除」`, async () => {
      net.routes["POST /threads/t1/delete"] = { status, body: { code, message: details.length ? "raw message 17" : "'t1' is not valid 42", details } };
      renderSidebar();
      await openDelete();
      await userEvent.click(await screen.findByTestId("sd-confirm"));
      const failure = await screen.findByTestId("sd-failure");
      expect(failure).toHaveTextContent(heading);
      expect(screen.getByTestId("sd-failure-original")).toHaveTextContent(original);
      expect(failure.textContent).not.toMatch(/still alive|raw message|new files|not valid|refers to/);
      expect(screen.queryByTestId("thread-row-deleting")).toBeNull();
    });
  }

  it("ALREADY_DELETING：转入后台显示进度，不报错", async () => {
    net.routes["POST /threads/t1/delete"] = { status: 409, body: { code: "ALREADY_DELETING", message: "x", details: [] } };
    net.routes["GET /threads/deletions"] = {
      status: 200,
      body: { deletions: [{ thread_id: "t1", stage: "stopping", started_at: "x", last_error: null, files_left: 0 }] },
    };
    renderSidebar();
    await openDelete();
    await userEvent.click(await screen.findByTestId("sd-confirm"));
    expect(await screen.findByTestId("thread-row-deleting")).toBeInTheDocument();
    expect(screen.queryByTestId("sd-failure")).toBeNull();
  });

  it("预览与确认之间内容变了（CHANGED_DURING_DELETE）：可以重新统计，再次确认走新的预览", async () => {
    let n = 0;
    net.routes["GET /threads/t1/deletion-preview"] = () => ({
      status: 200,
      body: { ...PREVIEW, will_delete: { ...PREVIEW.will_delete, runs: ++n === 1 ? 3 : 4 } },
    });
    net.routes["POST /threads/t1/delete"] = () =>
      n === 1
        ? { status: 409, body: { code: "CHANGED_DURING_DELETE", message: "changed", details: [] } }
        : { status: 200, body: { status: "deleted", thread_id: "t1", refused: [] } };
    renderSidebar();
    await openDelete();
    await userEvent.click(await screen.findByTestId("sd-confirm"));
    await screen.findByTestId("sd-failure");
    await userEvent.click(screen.getByTestId("sd-reload"));
    await waitFor(() => expect(screen.getByTestId("sd-will-delete")).toHaveTextContent("运行 4 次"));
    expect(screen.queryByTestId("sd-failure")).toBeNull();
    await userEvent.click(screen.getByTestId("sd-confirm"));
    await waitFor(() => expect(toasts.success).toHaveBeenCalledWith("会话已删除"));
  });
});

describe("5 已打开的会话被别处删除", () => {
  const goneBody = { code: "THREAD_DELETED", message: "conversation t1 was deleted", details: [] };

  it("发往当前会话的请求得到 409 THREAD_DELETED：说明并回到列表，只说一次", async () => {
    const onUrlUpdate = renderSidebar("?threadId=t1");
    net.routes["POST /threads/t1/history"] = { status: 409, body: goneBody };
    await act(async () => {
      await window.fetch("/api/threads/t1/history", { method: "POST" });
      await window.fetch("/api/threads/t1/history", { method: "POST" });
    });
    await waitFor(() => expect(toasts.error).toHaveBeenCalledTimes(1));
    expect(toasts.error.mock.calls[0][0]).toBe("该会话已被删除");
    expect(onUrlUpdate.mock.calls.at(-1)![0].queryString).not.toContain("threadId");
  });

  it("410 同样处理", async () => {
    const onUrlUpdate = renderSidebar("?threadId=t1");
    net.routes["GET /threads/t1/state"] = { status: 410, body: goneBody };
    await act(async () => {
      await window.fetch("/api/threads/t1/state");
    });
    await waitFor(() => expect(toasts.error).toHaveBeenCalledTimes(1));
    expect(onUrlUpdate.mock.calls.at(-1)![0].queryString).not.toContain("threadId");
  });

  it("别的会话的 409/410，以及当前会话的普通 409（非「已删除」码），都不触发", async () => {
    const onUrlUpdate = renderSidebar("?threadId=t1");
    net.routes["GET /threads/t2/state"] = { status: 410, body: goneBody };
    net.routes["POST /threads/t1/runs"] = { status: 409, body: { code: "SOMETHING_ELSE", message: "busy", details: [] } };
    await act(async () => {
      await window.fetch("/api/threads/t2/state");
      await window.fetch("/api/threads/t1/runs", { method: "POST" });
    });
    expect(toasts.error).not.toHaveBeenCalled();
    expect(onUrlUpdate).not.toHaveBeenCalled();
  });

  it("没有任何请求时，窗口获得焦点就问一次当前会话的删除进度：已删除就回到列表", async () => {
    const onUrlUpdate = renderSidebar("?threadId=t1");
    net.routes["GET /threads/t1/deletion-status"] = { status: 200, body: { thread_id: "t1", state: "deleted", refused: [] } };
    await focus();
    await waitFor(() => expect(toasts.error).toHaveBeenCalledTimes(1));
    expect(onUrlUpdate.mock.calls.at(-1)![0].queryString).not.toContain("threadId");
    await focus();
    await new Promise((r) => setTimeout(r, 30));
    expect(toasts.error).toHaveBeenCalledTimes(1);
  });
});

describe("轮询不被宿主的重新渲染打断", () => {
  it("侧栏反复重新渲染（这里用在搜索框里输入触发）时，删除中的进度查询仍按时发出", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    await deleteT1ThenFinish();
    await userEvent.click(screen.getByTestId("sidebar-search"));
    const input = screen.getByTestId("sidebar-search-input");
    for (const ch of "abcd") {
      await act(() => vi.advanceTimersByTimeAsync(1500)); // re-render every 1.5 s, always inside the 2 s poll interval
      await userEvent.type(input, ch);
    }
    await waitFor(() => expect(screen.queryByTestId("thread-row-deleting")).toBeNull());
  });
});

describe("坏数据不拖垮会话列表", () => {
  it("进度表里缺 thread_id / 非对象的记录被丢弃，其余字段缺失的记录仍显示，列表照常渲染", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    net.routes["GET /threads/deletions"] = {
      status: 200,
      body: {
        deletions: [{ stage: "stopping" }, null, "oops", 42, { thread_id: "t2" }, { thread_id: 7 }, { thread_id: "t1", stage: "stopping" }],
      },
    };
    net.routes["POST /threads/t1/delete"] = { status: 202, body: { status: "stopping", thread_id: "t1" } };
    renderSidebar();
    await openDelete();
    await userEvent.click(await screen.findByTestId("sd-confirm")); // 触发一轮轮询
    await waitFor(() => expect(screen.getAllByTestId("thread-row-deleting")).toHaveLength(2));
    expect(screen.getByTestId("app-sidebar")).toBeInTheDocument();
  });

  it("进度表整体不是预期形状（deletions 不是数组）或请求失败：列表照常，不当成「没有在删的」而误清状态", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    net.routes["POST /threads/t1/delete"] = { status: 202, body: { status: "stopping", thread_id: "t1" } };
    net.routes["GET /threads/deletions"] = { status: 500, body: {} };
    renderSidebar();
    await openDelete();
    await userEvent.click(await screen.findByTestId("sd-confirm"));
    await screen.findByTestId("thread-row-deleting");
    await act(() => vi.advanceTimersByTimeAsync(4200));
    expect(screen.getByTestId("thread-row-deleting")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /核对开放搜索参数/ })).toBeInTheDocument();
  });

  it("别的窗口或重启后留下的删除记录：不在已载入列表里也补一行占位，写明「正在删除的会话」", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    net.routes["GET /threads/deletions"] = {
      status: 200,
      body: {
        deletions: [
          { thread_id: "t9", stage: "db_deleted", started_at: "x", last_error: null, files_left: 1 },
          { thread_id: "t1", stage: "stopping", started_at: "x", last_error: null, files_left: 0 },
        ],
      },
    };
    net.routes["POST /threads/t1/delete"] = { status: 202, body: { status: "stopping", thread_id: "t1" } };
    renderSidebar();
    await openDelete();
    await userEvent.click(await screen.findByTestId("sd-confirm"));
    await waitFor(() => expect(screen.getAllByTestId("thread-row-deleting").map((e) => e.textContent).join("|")).toContain("正在删除的会话"));
  });
});

// ---- 修复轮 1：竞态（用可控的延迟 promise 造出乱序） ----
function deferred<T>() {
  let resolve!: (v: T) => void;
  const promise = new Promise<T>((r) => {
    resolve = r;
  });
  return { promise, resolve };
}
const PREVIEW_T2 = { ...PREVIEW, thread_id: "t2", will_delete: { ...PREVIEW.will_delete, workflows: 7, runs: 8, nodes: 9 } };
const goneBody = { code: "THREAD_DELETED", message: "conversation was deleted", details: [] };

describe("R1 确认框的预览绑定目标会话", () => {
  it("A 的预览迟到：已切到 B 时丢弃，确认框显示 B 的范围，确认的是 B", async () => {
    const a = deferred<Reply>();
    net.routes["GET /threads/t1/deletion-preview"] = () => a.promise;
    net.routes["GET /threads/t2/deletion-preview"] = { status: 200, body: PREVIEW_T2 };
    net.routes["POST /threads/t2/delete"] = { status: 200, body: { status: "deleted", thread_id: "t2", refused: [] } };
    renderSidebar();
    await openDelete();
    await userEvent.click(await screen.findByTestId("sd-cancel"));
    await openDelete(/核对开放搜索参数/);
    await waitFor(() => expect(screen.getByTestId("sd-will-delete")).toHaveTextContent("流程 7 个，运行 8 次，节点 9 个"));
    await act(async () => {
      a.resolve({ status: 200, body: PREVIEW });
    });
    expect(screen.getByTestId("sd-will-delete")).toHaveTextContent("流程 7 个，运行 8 次，节点 9 个");
    await userEvent.click(screen.getByTestId("sd-confirm"));
    await waitFor(() => expect(net.calls).toContain("POST /threads/t2/delete"));
    expect(net.calls).not.toContain("POST /threads/t1/delete");
  });

  it("B 的预览还没回来时 A 的迟到结果不能让确认键可用", async () => {
    const a = deferred<Reply>();
    const b = deferred<Reply>();
    net.routes["GET /threads/t1/deletion-preview"] = () => a.promise;
    net.routes["GET /threads/t2/deletion-preview"] = () => b.promise;
    renderSidebar();
    await openDelete();
    await userEvent.click(await screen.findByTestId("sd-cancel"));
    await openDelete(/核对开放搜索参数/);
    await act(async () => {
      a.resolve({ status: 200, body: PREVIEW });
    });
    expect(screen.queryByTestId("sd-preview")).toBeNull();
    expect(screen.getByTestId("sd-confirm")).toBeDisabled();
    await act(async () => {
      b.resolve({ status: 200, body: PREVIEW_T2 });
    });
    await waitFor(() => expect(screen.getByTestId("sd-confirm")).toBeEnabled());
  });
});

describe("R2 迟到的结果只作用于它所属的会话", () => {
  it("t1 的 410 迟到：已切到 t2 时不能把 t2 关掉；t1 仍从列表移除", async () => {
    const late = deferred<Reply>();
    const onUrlUpdate = renderSidebar("?threadId=t1");
    net.routes["GET /threads/t1/state"] = () => late.promise;
    let pending!: Promise<Response>;
    await act(async () => {
      pending = window.fetch("/api/threads/t1/state");
    });
    await userEvent.click(screen.getByRole("button", { name: /核对开放搜索参数/ }));
    await waitFor(() => expect(onUrlUpdate.mock.calls.at(-1)![0].queryString).toContain("threadId=t2"));
    await act(async () => {
      late.resolve({ status: 410, body: goneBody });
      await pending;
    });
    await new Promise((r) => setTimeout(r, 20));
    expect(onUrlUpdate.mock.calls.at(-1)![0].queryString).toContain("threadId=t2");
    expect(toasts.error).not.toHaveBeenCalled();
    const updater = list.setThreads.mock.calls.at(-1)![0] as (p: Array<{ thread_id: string }>) => unknown[];
    expect(updater([{ thread_id: "t1" }, { thread_id: "t2" }])).toEqual([{ thread_id: "t2" }]);
  });

  it("当前会话的进度查询迟到：已切到别的会话时不能 leave", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const late = deferred<Reply>();
    const onUrlUpdate = renderSidebar("?threadId=t1");
    net.routes["GET /threads/t1/deletion-status"] = () => late.promise;
    await focus();
    await waitFor(() => expect(net.calls).toContain("GET /threads/t1/deletion-status"));
    await userEvent.click(screen.getByRole("button", { name: /核对开放搜索参数/ }));
    await waitFor(() => expect(onUrlUpdate.mock.calls.at(-1)![0].queryString).toContain("threadId=t2"));
    await act(async () => {
      late.resolve({ status: 200, body: { thread_id: "t1", state: "deleted", refused: [] } });
    });
    await act(() => vi.advanceTimersByTimeAsync(50));
    expect(onUrlUpdate.mock.calls.at(-1)![0].queryString).toContain("threadId=t2");
    expect(toasts.error).not.toHaveBeenCalled();
  });

  it("组件卸载后迟到的结果不产生副作用", async () => {
    const late = deferred<Reply>();
    renderSidebar("?threadId=t1");
    net.routes["GET /threads/t1/state"] = () => late.promise;
    let pending!: Promise<Response>;
    await act(async () => {
      pending = window.fetch("/api/threads/t1/state");
    });
    cleanup();
    list.setThreads.mockClear();
    window.fetch = fakeFetch as typeof fetch;
    await act(async () => {
      late.resolve({ status: 410, body: goneBody });
      await pending;
    });
    await new Promise((r) => setTimeout(r, 20));
    expect(toasts.error).not.toHaveBeenCalled();
    expect(list.setThreads).not.toHaveBeenCalled();
  });
});

describe("R3 只在确认删除完成时才标记已处理", () => {
  it("别处删除停止阶段被拒后，同一会话再次被删除，回退照常生效", async () => {
    const onUrlUpdate = renderSidebar("?threadId=t1");
    net.routes["GET /threads/t1/deletion-status"] = { status: 200, body: { thread_id: "t1", state: "stopping", files_left: 0 } };
    await focus();
    await waitFor(() => expect(toasts.error).toHaveBeenCalledTimes(1));
    await waitFor(() => expect(onUrlUpdate.mock.calls.at(-1)![0].queryString).not.toContain("threadId"));
    // 被拒：状态回到 none，用户重新打开该会话；随后它真的被删了
    net.routes["GET /threads/t1/deletion-status"] = { status: 200, body: { thread_id: "t1", state: "none" } };
    await userEvent.click(screen.getByRole("button", { name: /用 TopPIC 搜库/ }));
    await waitFor(() => expect(onUrlUpdate.mock.calls.at(-1)![0].queryString).toContain("threadId=t1"));
    net.routes["GET /threads/t1/deletion-status"] = { status: 200, body: { thread_id: "t1", state: "deleted", refused: [] } };
    await focus();
    await waitFor(() => expect(toasts.error).toHaveBeenCalledTimes(2));
    expect(onUrlUpdate.mock.calls.at(-1)![0].queryString).not.toContain("threadId");
  });
});

describe("R4 别的窗口删除了非当前会话", () => {
  it("窗口获得焦点时用后端列表核对：列表里没有、且状态为已删除的行被移除", async () => {
    renderSidebar();
    await waitFor(() => expect(list.setThreads).toHaveBeenCalled());
    list.setThreads.mockClear();
    list.getThreads.mockResolvedValue([BASE_THREADS[0]]);
    net.routes["GET /threads/t2/deletion-status"] = { status: 200, body: { thread_id: "t2", state: "deleted", refused: [] } };
    await focus();
    await waitFor(() => expect(list.setThreads).toHaveBeenCalled());
    const updater = list.setThreads.mock.calls.at(-1)![0] as (p: Array<{ thread_id: string }>) => unknown[];
    expect(updater([{ thread_id: "t1" }, { thread_id: "t2" }])).toEqual([{ thread_id: "t1" }]);
    expect(toasts.error).not.toHaveBeenCalled();
  });

  it("不在后端列表里但没被删（状态 none，如新建的占位行）的行保留", async () => {
    renderSidebar();
    await waitFor(() => expect(list.setThreads).toHaveBeenCalled());
    list.setThreads.mockClear();
    list.getThreads.mockResolvedValue([BASE_THREADS[0]]);
    await focus();
    await waitFor(() => expect(net.calls).toContain("GET /threads/t2/deletion-status"));
    await new Promise((r) => setTimeout(r, 20));
    expect(list.setThreads).not.toHaveBeenCalled();
  });
});

describe("R5/R6 失败说明", () => {
  it("网络异常：不断言「未执行删除」，说明结果未知并请刷新确认", async () => {
    net.routes["POST /threads/t1/delete"] = () => {
      throw new TypeError("Failed to fetch");
    };
    renderSidebar();
    await openDelete();
    await userEvent.click(await screen.findByTestId("sd-confirm"));
    const failure = await screen.findByTestId("sd-failure");
    expect(failure).toHaveTextContent("结果未知");
    expect(failure).toHaveTextContent("刷新");
    expect(failure.textContent).not.toContain("未执行删除");
  });

  it("INTERNAL_ERROR：只显示书面说明和其中的路径，不原样展示异常文本", async () => {
    net.routes["POST /threads/t1/delete"] = {
      status: 500,
      body: { code: "INTERNAL_ERROR", message: "Traceback ValueError: boom while removing /ws/jobs/t1/x", details: [] },
    };
    renderSidebar();
    await openDelete();
    await userEvent.click(await screen.findByTestId("sd-confirm"));
    const failure = await screen.findByTestId("sd-failure");
    expect(failure).toHaveTextContent("内部错误");
    expect(failure).toHaveTextContent("/ws/jobs/t1/x");
    expect(failure.textContent).not.toContain("Traceback");
    expect(failure.textContent).not.toContain("ValueError");
  });

  it("没有码的失败同样不展示原始文本", async () => {
    net.routes["POST /threads/t1/delete"] = { status: 502, body: { message: "upstream exploded: Bad Gateway" } };
    renderSidebar();
    await openDelete();
    await userEvent.click(await screen.findByTestId("sd-confirm"));
    const failure = await screen.findByTestId("sd-failure");
    expect(failure).toHaveTextContent("删除失败");
    expect(failure.textContent).not.toContain("exploded");
  });
});

describe("R7 确认按钮的同步锁", () => {
  it("同一次事件循环里连点两次只发一次删除请求", async () => {
    const post = deferred<Reply>();
    net.routes["POST /threads/t1/delete"] = () => post.promise;
    renderSidebar();
    await openDelete();
    const btn = await screen.findByTestId("sd-confirm");
    await waitFor(() => expect(btn).toBeEnabled());
    act(() => {
      fireEvent.click(btn);
      fireEvent.click(btn);
    });
    await act(async () => {
      post.resolve({ status: 200, body: { status: "deleted", thread_id: "t1", refused: [] } });
    });
    expect(net.calls.filter((c) => c === "POST /threads/t1/delete")).toHaveLength(1);
  });
});

describe("F1 本窗口正在删除的当前会话不当成「别处删除」", () => {
  async function confirmOnCurrent() {
    const post = deferred<Reply>();
    net.routes["POST /threads/t1/delete"] = () => post.promise;
    const onUrlUpdate = renderSidebar("?threadId=t1");
    await openDelete();
    await userEvent.click(await screen.findByTestId("sd-confirm"));
    await waitFor(() => expect(net.calls).toContain("POST /threads/t1/delete"));
    return { post, onUrlUpdate };
  }

  it("等待期间进度查询读到 stopping（窗口获得焦点）：页面不离开，被拒后仍停在该会话", async () => {
    const { post, onUrlUpdate } = await confirmOnCurrent();
    net.routes["GET /threads/t1/deletion-status"] = { status: 200, body: { thread_id: "t1", state: "stopping", files_left: 0 } };
    await focus();
    await waitFor(() => expect(net.calls.filter((c) => c === "GET /threads/t1/deletion-status").length).toBeGreaterThan(0));
    await new Promise((r) => setTimeout(r, 30));
    expect(toasts.error).not.toHaveBeenCalled();
    expect(onUrlUpdate).not.toHaveBeenCalled();
    await act(async () => {
      post.resolve({ status: 409, body: { code: "RUN_NOT_STOPPABLE", message: "x", details: [] } });
    });
    expect(await screen.findByTestId("sd-failure")).toHaveTextContent("无法停止的运行");
    expect(onUrlUpdate).not.toHaveBeenCalled();
    expect(screen.queryByTestId("thread-row-deleting")).toBeNull();
  });

  it("等待期间发往本会话的请求得到 409 THREAD_DELETING / 410：同样不离开", async () => {
    const { post, onUrlUpdate } = await confirmOnCurrent();
    net.routes["GET /threads/t1/state"] = { status: 409, body: { code: "THREAD_DELETING", message: "x", details: [] } };
    net.routes["POST /threads/t1/runs"] = { status: 410, body: goneBody };
    await act(async () => {
      await window.fetch("/api/threads/t1/state");
      await window.fetch("/api/threads/t1/runs", { method: "POST" });
    });
    expect(toasts.error).not.toHaveBeenCalled();
    expect(onUrlUpdate).not.toHaveBeenCalled();
    await act(async () => {
      post.resolve({ status: 409, body: { code: "RUN_NOT_STOPPABLE", message: "x", details: [] } });
    });
    await screen.findByTestId("sd-failure");
  });

  it("别处正在删除当前会话（stopping）：用「正在删除」的说明，不写已在其他窗口删除", async () => {
    renderSidebar("?threadId=t1");
    net.routes["GET /threads/t1/deletion-status"] = { status: 200, body: { thread_id: "t1", state: "stopping", files_left: 0 } };
    await focus();
    await waitFor(() => expect(toasts.error).toHaveBeenCalledTimes(1));
    const [title, opts] = toasts.error.mock.calls[0];
    expect(title).toBe("该会话正在删除");
    expect(opts.description).not.toContain("其他窗口");
    expect(opts.description).toContain("新对话页");
  });

  it("别处已删完：说明落点是新对话页", async () => {
    renderSidebar("?threadId=t1");
    net.routes["GET /threads/t1/deletion-status"] = { status: 200, body: { thread_id: "t1", state: "deleted", refused: [] } };
    await focus();
    await waitFor(() => expect(toasts.error).toHaveBeenCalledTimes(1));
    expect(toasts.error.mock.calls[0][1].description).toContain("新对话页");
    expect(toasts.error.mock.calls[0][1].description).not.toContain("会话列表");
  });
});

describe("F2 迟到的应答只按最新的当前会话判断", () => {
  it("确认后用户切到 t2，t1 的 200 迟到：不离开 t2", async () => {
    const post = deferred<Reply>();
    net.routes["POST /threads/t1/delete"] = () => post.promise;
    const onUrlUpdate = renderSidebar("?threadId=t1");
    await openDelete();
    await userEvent.click(await screen.findByTestId("sd-confirm"));
    await waitFor(() => expect(net.calls).toContain("POST /threads/t1/delete"));
    fireEvent.click(screen.getByRole("button", { name: /核对开放搜索参数/, hidden: true }));
    await waitFor(() => expect(onUrlUpdate.mock.calls.at(-1)![0].queryString).toContain("threadId=t2"));
    await act(async () => {
      post.resolve({ status: 200, body: { status: "deleted", thread_id: "t1", refused: [] } });
    });
    await waitFor(() => expect(toasts.success).toHaveBeenCalled());
    expect(onUrlUpdate.mock.calls.at(-1)![0].queryString).toContain("threadId=t2");
  });

  it("202 同理：不离开已切到的 t2，但 t1 进入「正在删除」", async () => {
    const post = deferred<Reply>();
    net.routes["POST /threads/t1/delete"] = () => post.promise;
    net.routes["GET /threads/deletions"] = {
      status: 200,
      body: { deletions: [{ thread_id: "t1", stage: "stopping", started_at: "x", last_error: null, files_left: 0 }] },
    };
    const onUrlUpdate = renderSidebar("?threadId=t1");
    await openDelete();
    await userEvent.click(await screen.findByTestId("sd-confirm"));
    await waitFor(() => expect(net.calls).toContain("POST /threads/t1/delete"));
    fireEvent.click(screen.getByRole("button", { name: /核对开放搜索参数/, hidden: true }));
    await waitFor(() => expect(onUrlUpdate.mock.calls.at(-1)![0].queryString).toContain("threadId=t2"));
    await act(async () => {
      post.resolve({ status: 202, body: { status: "stopping", thread_id: "t1" } });
    });
    await screen.findByTestId("thread-row-deleting");
    expect(onUrlUpdate.mock.calls.at(-1)![0].queryString).toContain("threadId=t2");
  });
});

describe("F3 关闭确认框后焦点回到触发它的位置", () => {
  it("按 Esc / 点「取消」：焦点回到该行的菜单按钮", async () => {
    renderSidebar();
    await openDelete();
    await screen.findByTestId("sd-preview");
    await userEvent.keyboard("{Escape}");
    await waitFor(() => expect(screen.queryByTestId("delete-session-dialog")).toBeNull());
    const row1 = screen.getByRole("button", { name: /用 TopPIC 搜库/ }).closest("div")!;
    await waitFor(() => expect(document.activeElement).toBe(within(row1).getByTestId("thread-row-more")));
    await openDelete();
    await userEvent.click(await screen.findByTestId("sd-cancel"));
    await waitFor(() => expect(screen.queryByTestId("delete-session-dialog")).toBeNull());
    await waitFor(() => expect(document.activeElement).toBe(within(row1).getByTestId("thread-row-more")));
  });

  it("删完且行真的被移除：焦点落到相邻行", async () => {
    list.setThreads.mockImplementation((u: unknown) => {
      if (typeof u === "function") list.threads = (u as (p: unknown[]) => unknown[])(list.threads);
    });
    net.routes["POST /threads/t1/delete"] = { status: 200, body: { status: "deleted", thread_id: "t1", refused: [] } };
    renderSidebar();
    await openDelete();
    await userEvent.click(await screen.findByTestId("sd-confirm"));
    await waitFor(() => expect(screen.queryByRole("button", { name: /用 TopPIC 搜库/ })).toBeNull());
    await waitFor(() => expect(screen.queryByTestId("delete-session-dialog")).toBeNull());
    const row2 = screen.getByRole("button", { name: /核对开放搜索参数/, hidden: true }).closest("div")!;
    await waitFor(() => expect(document.activeElement).toBe(within(row2).getByTestId("thread-row-more")));
  });

  it("删掉最后一行（整组消失）：焦点落到「新对话」按钮，不丢在页面最前面", async () => {
    list.threads = [BASE_THREADS[0]];
    list.setThreads.mockImplementation((u: unknown) => {
      if (typeof u === "function") list.threads = (u as (p: unknown[]) => unknown[])(list.threads);
    });
    net.routes["POST /threads/t1/delete"] = { status: 200, body: { status: "deleted", thread_id: "t1", refused: [] } };
    renderSidebar();
    await openDelete();
    await userEvent.click(await screen.findByTestId("sd-confirm"));
    await waitFor(() => expect(screen.queryByRole("button", { name: /用 TopPIC 搜库/ })).toBeNull());
    await waitFor(() => expect(document.activeElement).toBe(screen.getByTestId("sidebar-new-chat")));
  });

  it("窄屏抽屉里的删除按钮：取消后焦点回到该按钮", async () => {
    media.large = false;
    renderSidebar("?chatHistoryOpen=true");
    const btn = (await screen.findAllByTestId("thread-delete"))[0];
    await userEvent.click(btn);
    await userEvent.click(await screen.findByTestId("sd-cancel"));
    await waitFor(() => expect(screen.queryByTestId("delete-session-dialog")).toBeNull());
    await waitFor(() => expect(document.activeElement).toBe(btn));
  });
});

describe("G1 异步结果带代次：发出之后本地删除状态变过的，一律丢弃", () => {
  it("先读到 stopping、POST 随后 409 清标记、旧 stopping 最后到达：不离开", async () => {
    const post = deferred<Reply>();
    const status = deferred<Reply>();
    net.routes["POST /threads/t1/delete"] = () => post.promise;
    const onUrlUpdate = renderSidebar("?threadId=t1");
    await openDelete();
    await userEvent.click(await screen.findByTestId("sd-confirm"));
    await waitFor(() => expect(net.calls).toContain("POST /threads/t1/delete"));
    net.routes["GET /threads/t1/deletion-status"] = () => status.promise;
    await focus();
    await waitFor(() => expect(net.calls).toContain("GET /threads/t1/deletion-status"));
    await act(async () => {
      post.resolve({ status: 409, body: { code: "RUN_NOT_STOPPABLE", message: "x", details: [] } });
    });
    await screen.findByTestId("sd-failure");
    await act(async () => {
      status.resolve({ status: 200, body: { thread_id: "t1", state: "stopping", files_left: 0 } });
    });
    await new Promise((r) => setTimeout(r, 30));
    expect(toasts.error).not.toHaveBeenCalled();
    expect(onUrlUpdate).not.toHaveBeenCalled();
  });

  it("拦截到的旧 409 THREAD_DELETING（请求发出在本地删除期间）在 POST 被拒后才到：不离开", async () => {
    const post = deferred<Reply>();
    const late = deferred<Reply>();
    net.routes["POST /threads/t1/delete"] = () => post.promise;
    const onUrlUpdate = renderSidebar("?threadId=t1");
    await openDelete();
    await userEvent.click(await screen.findByTestId("sd-confirm"));
    await waitFor(() => expect(net.calls).toContain("POST /threads/t1/delete"));
    net.routes["GET /threads/t1/state"] = () => late.promise;
    let pending!: Promise<Response>;
    await act(async () => {
      pending = window.fetch("/api/threads/t1/state");
    });
    await act(async () => {
      post.resolve({ status: 409, body: { code: "RUN_NOT_STOPPABLE", message: "x", details: [] } });
    });
    await screen.findByTestId("sd-failure");
    await act(async () => {
      late.resolve({ status: 409, body: { code: "THREAD_DELETING", message: "x", details: [] } });
      await pending;
    });
    await new Promise((r) => setTimeout(r, 30));
    expect(toasts.error).not.toHaveBeenCalled();
    expect(onUrlUpdate).not.toHaveBeenCalled();
  });
});

describe("G2 删除请求的总时限", () => {
  it("POST 一直不返回：超时后清本地标记并说明结果未知；之后真被删了，回退照常生效", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    net.routes["POST /threads/t1/delete"] = () => new Promise<Reply>(() => {});
    const onUrlUpdate = renderSidebar("?threadId=t1");
    await openDelete();
    await userEvent.click(await screen.findByTestId("sd-confirm"));
    await waitFor(() => expect(net.calls).toContain("POST /threads/t1/delete"));
    await act(() => vi.advanceTimersByTimeAsync(5000));
    expect(screen.queryByTestId("sd-failure")).toBeNull();
    await act(() => vi.advanceTimersByTimeAsync(30000));
    expect(await screen.findByTestId("sd-failure")).toHaveTextContent("结果未知");
    expect(onUrlUpdate).not.toHaveBeenCalled();
    // 关掉确认框；随后别处/后台把它删了
    await userEvent.click(screen.getByTestId("sd-cancel"));
    net.routes["GET /threads/t1/deletion-status"] = { status: 200, body: { thread_id: "t1", state: "deleted", refused: [] } };
    await focus();
    await waitFor(() => expect(toasts.error).toHaveBeenCalledTimes(1));
    expect(onUrlUpdate.mock.calls.at(-1)![0].queryString).not.toContain("threadId");
  });

  it("超时期间切换了会话也照常超时，并且新会话不受影响", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    net.routes["POST /threads/t1/delete"] = () => new Promise<Reply>(() => {});
    const onUrlUpdate = renderSidebar("?threadId=t1");
    await openDelete();
    await userEvent.click(await screen.findByTestId("sd-confirm"));
    await waitFor(() => expect(net.calls).toContain("POST /threads/t1/delete"));
    fireEvent.click(screen.getByRole("button", { name: /核对开放搜索参数/, hidden: true }));
    await waitFor(() => expect(onUrlUpdate.mock.calls.at(-1)![0].queryString).toContain("threadId=t2"));
    await act(() => vi.advanceTimersByTimeAsync(31000));
    expect(await screen.findByTestId("sd-failure")).toHaveTextContent("结果未知");
    expect(onUrlUpdate.mock.calls.at(-1)![0].queryString).toContain("threadId=t2");
  });
});

describe("G4 失败说明里的「涉及」", () => {
  it("有路径或数字时前面写明「涉及：」", async () => {
    net.routes["POST /threads/t1/delete"] = {
      status: 409,
      body: { code: "RUN_NOT_STOPPABLE", message: "x", details: [{ message: "pid 4242 at /ws/a" }] },
    };
    renderSidebar();
    await openDelete();
    await userEvent.click(await screen.findByTestId("sd-confirm"));
    expect(await screen.findByTestId("sd-failure")).toHaveTextContent("涉及：");
  });
});

describe("S6-10 剩余三处异步时序（DEC-062）", () => {
  const stopping = { deletions: [{ thread_id: "t1", stage: "stopping", started_at: "x", last_error: null, files_left: 0 }] };

  it("发出时的进度列表在 POST 被拒之后才到：不能把会话写回「正在删除」", async () => {
    const post = deferred<Reply>();
    const staleList = deferred<Reply>();
    net.routes["POST /threads/t1/delete"] = () => post.promise;
    renderSidebar("?threadId=t1");
    await openDelete();
    await userEvent.click(await screen.findByTestId("sd-confirm"));
    await waitFor(() => expect(net.calls).toContain("POST /threads/t1/delete"));
    net.routes["GET /threads/deletions"] = () => staleList.promise;
    await focus();
    await act(async () => {
      post.resolve({ status: 409, body: { code: "RUN_NOT_STOPPABLE", message: "x", details: [] } });
    });
    await screen.findByTestId("sd-failure");
    await act(async () => {
      staleList.resolve({ status: 200, body: stopping });
    });
    await new Promise((r) => setTimeout(r, 30));
    expect(screen.queryByTestId("thread-row-deleting")).toBeNull();
  });

  it("确认框已卸载：之后才到的成功应答不再调用 onDone（不删列表行、不提示）", async () => {
    const post = deferred<Reply>();
    net.routes["POST /threads/t1/delete"] = () => post.promise;
    renderSidebar("?threadId=t1");
    await openDelete();
    await userEvent.click(await screen.findByTestId("sd-confirm"));
    await waitFor(() => expect(net.calls).toContain("POST /threads/t1/delete"));
    cleanup();
    list.setThreads.mockClear();
    await act(async () => {
      post.resolve({ status: 200, body: { status: "deleted", thread_id: "t1", refused: [] } });
    });
    await new Promise((r) => setTimeout(r, 30));
    expect(list.setThreads).not.toHaveBeenCalled();
    expect(toasts.success).not.toHaveBeenCalled();
  });

  it("POST 超时期间轮询已把当前会话跟踪起来：后台删完后要离开该会话", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    net.routes["POST /threads/t1/delete"] = () => new Promise<Reply>(() => {});
    net.routes["GET /threads/deletions"] = { status: 200, body: stopping };
    const onUrlUpdate = renderSidebar("?threadId=t1");
    await openDelete();
    await userEvent.click(await screen.findByTestId("sd-confirm"));
    await waitFor(() => expect(net.calls).toContain("POST /threads/t1/delete"));
    await focus(); // the focus check reads stopping and starts tracking
    await act(() => vi.advanceTimersByTimeAsync(31000));
    expect(await screen.findByTestId("sd-failure")).toHaveTextContent("结果未知");
    await userEvent.click(screen.getByTestId("sd-cancel"));
    net.routes["GET /threads/deletions"] = { status: 200, body: { deletions: [] } };
    net.routes["GET /threads/t1/deletion-status"] = { status: 200, body: { thread_id: "t1", state: "deleted", refused: [] } };
    await focus();
    await waitFor(() => expect(toasts.success).toHaveBeenCalled());
    expect(onUrlUpdate.mock.calls.at(-1)![0].queryString).not.toContain("threadId");
  });
});
