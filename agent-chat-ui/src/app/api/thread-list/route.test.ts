// @vitest-environment node
import { afterEach, describe, expect, it, vi } from "vitest";

import { GET } from "./route";

// 后端：5 个对话（新到旧 a1 a2 a3 u1 b1），a* 在 /p，b1 在 /q，u1 无工作区；登记了空项目 /e。
const ORDER = ["a1", "a2", "a3", "u1", "b1"];
const WS: Record<string, string> = { a1: "/p", a2: "/p", a3: "/p", b1: "/q" };
const full = (id: string) => ({
  thread_id: id,
  metadata: { graph_id: "g" },
  values: { messages: [{ id: `m-${id}` }, { id: "second" }], llm_input_messages: ["big"] },
});
// 认识 select/extract 的后端只回列和第一条消息，不回 values。
const light = (id: string) => ({
  thread_id: id,
  metadata: { graph_id: "g" },
  extracted: { first: { id: `m-${id}` } },
});

function backend(
  pageSize = 1000,
  {
    knowsExtract = true,
    demo = false,
    presets = [],
    demoStatus = 200,
    workspaces = WS,
  }: {
    knowsExtract?: boolean;
    demo?: boolean;
    presets?: Array<{ id: string; kind?: string; thread_id?: string }>;
    demoStatus?: number;
    workspaces?: Record<string, string>;
  } = {},
) {
  const searches: Array<Record<string, unknown>> = [];
  const searchHeaders: Array<Headers> = [];
  const workspaceHeaders: Array<Headers> = [];
  const cookies: Array<string | null> = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string, init?: RequestInit) => {
      cookies.push(new Headers(init?.headers).get("cookie"));
      if (url.endsWith("/thread-workspaces")) {
        workspaceHeaders.push(new Headers(init?.headers));
        return Response.json(workspaces);
      }
      if (url.endsWith("/projects")) return Response.json([{ path: "/e", added_at: "t" }]);
      if (url.endsWith("/demo-presets")) {
        if (demoStatus >= 400) return new Response("error", { status: demoStatus });
        return Response.json(
          { presets },
          { headers: { "X-Studio-Demo": demo ? "1" : "0" } },
        );
      }
      const body = JSON.parse(String(init?.body)) as Record<string, unknown>;
      searches.push(body);
      searchHeaders.push(new Headers(init?.headers));
      if (body.ids) {
        if (body.extract && !knowsExtract) return new Response("unsupported", { status: 422 });
        const row = (id: string): Record<string, unknown> => (body.extract ? light(id) : full(id));
        return Response.json((body.ids as string[]).map(row));
      }
      const offset = Number(body.offset ?? 0);
      const size = Math.min(Number(body.limit), pageSize);
      const rows = ORDER.slice(offset, offset + size).map((thread_id) => ({ thread_id }));
      const next = offset + size < ORDER.length ? String(offset + size) : null;
      return Response.json(rows, { headers: next ? { "x-pagination-next": next } : {} });
    }),
  );
  return Object.assign(searches, { headers: searchHeaders, workspaceHeaders, cookies });
}

const getRaw = (qs: string, headers?: HeadersInit) =>
  GET(new Request(`http://localhost/api/thread-list?${qs}`, { headers }));
const get = (qs: string, headers?: HeadersInit) =>
  GET(new Request(`http://localhost/api/thread-list?${qs}`, { headers })).then((r) => r.json());

describe("thread-list（按项目分页）", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("每组取最新 limit 条，给出各组总数与登记的项目，只留第一条消息", async () => {
    const searches = backend();
    const out = await get("assistantId=g&limit=2");
    expect(out.totals).toEqual({ "/p": 3, "": 1, "/q": 1 });
    expect(out.projects).toEqual([{ path: "/e", added_at: "t" }]);
    expect(out.threads.map((t: { thread_id: string }) => t.thread_id)).toEqual(["a1", "a2", "u1", "b1"]);
    expect(out.threads[0]).toMatchObject({ workspace: "/p", values: { messages: [{ id: "m-a1" }] } });
    expect(out.threads[2].workspace).toBeNull();
    expect(searches[0]).toMatchObject({ metadata: { graph_id: "g" }, select: ["thread_id"], sort_by: "updated_at" });
  });

  it("?project= 只取该组（空串为未分组）", async () => {
    backend();
    const p = await get("assistantId=g&limit=5&project=%2Fp");
    expect(p.threads.map((t: { thread_id: string }) => t.thread_id)).toEqual(["a1", "a2", "a3"]);
    const loose = await get("assistantId=g&limit=5&project=");
    expect(loose.threads.map((t: { thread_id: string }) => t.thread_id)).toEqual(["u1"]);
    const none = await get("assistantId=g&limit=5&project=%2Fe");
    expect(none.threads).toEqual([]);
  });

  it("id 索引跟着 x-pagination-next 翻页取全，不在 1000 条处截断", async () => {
    const searches = backend(2);
    const out = await get("assistantId=g&limit=10");
    expect(out.totals).toEqual({ "/p": 3, "": 1, "/q": 1 });
    expect(searches.filter((s) => !s.ids)).toHaveLength(3);
  });
});

// The sidebar needs each thread's first message and nothing else. The route
// used to fetch every thread's whole `values` (35 MB for 100 threads on the
// preview) and throw most of it away; it must ask the backend for the columns
// and the one message instead.
describe("thread-list（只取列和第一条消息）", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("asks the backend for columns without values, plus the first message only", async () => {
    const searches = backend();
    const out = await get("assistantId=g&limit=2");
    const rowFetch = searches.filter((s) => s.ids);
    expect(rowFetch).toHaveLength(1);
    expect(rowFetch[0].select).not.toContain("values");
    expect(rowFetch[0].extract).toEqual({ first: "values.messages[0]" });
    expect(out.threads[0].values).toEqual({ messages: [{ id: "m-a1" }] });
    expect(out.threads[0].metadata).toEqual({ graph_id: "g" });
  });

  it("falls back to the full search when the backend does not know extract", async () => {
    const searches = backend(1000, { knowsExtract: false });
    const out = await get("assistantId=g&limit=2");
    expect(searches.filter((s) => s.ids)).toHaveLength(2);
    expect(out.threads[0].values).toEqual({ messages: [{ id: "m-a1" }] });
    expect(out.threads[0].values.messages).toHaveLength(1);
  });
});

describe("thread-list demo mode ownership filtering", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("returns only owned non-example threads and owned-only totals in demo mode", async () => {
    backend(1000, {
      demo: true,
      presets: [
        { id: "live-1", kind: "live" },
        { id: "ex-1", kind: "example", thread_id: "u1" },
      ],
    });
    const out = await get("assistantId=g&limit=10", {
      "x-owned-threads": JSON.stringify(["a1", "u1", "nonexistent"]),
    });
    expect(out.threads.map((t: { thread_id: string }) => t.thread_id)).toEqual(["a1"]);
    expect(out.totals).toEqual({ "/p": 1 });
  });

  it("returns an empty list when owned header is missing, empty, or malformed in demo mode", async () => {
    backend(1000, { demo: true, presets: [] });

    const missing = await get("assistantId=g&limit=10");
    expect(missing.threads).toEqual([]);
    expect(missing.totals).toEqual({});

    const empty = await get("assistantId=g&limit=10", { "x-owned-threads": "[]" });
    expect(empty.threads).toEqual([]);
    expect(empty.totals).toEqual({});

    const malformed = await get("assistantId=g&limit=10", { "x-owned-threads": "{bad-json" });
    expect(malformed.threads).toEqual([]);
    expect(malformed.totals).toEqual({});
  });

  it("ignores x-owned-threads and does not forward it when demo mode is off", async () => {
    const searches = backend(1000, { demo: false, presets: [] });
    const out = await get("assistantId=g&limit=2", { "x-owned-threads": JSON.stringify(["a1"]) });
    expect(out.threads.map((t: { thread_id: string }) => t.thread_id)).toEqual(["a1", "a2", "u1", "b1"]);
    expect(out.totals).toEqual({ "/p": 3, "": 1, "/q": 1 });
    expect(searches.headers).toHaveLength(2);
    for (const hdrs of searches.headers) {
      expect(hdrs.has("x-owned-threads")).toBe(false);
    }
    expect(searches.workspaceHeaders).toHaveLength(1);
    expect(searches.workspaceHeaders[0].has("x-owned-threads")).toBe(false);
  });

  it("forwards x-owned-threads verbatim to backend /threads/search and /thread-workspaces in demo mode", async () => {
    const rawHeader = JSON.stringify(["a1", "u1", "nonexistent"]);
    const searches = backend(1000, {
      demo: true,
      presets: [{ id: "ex-1", kind: "example", thread_id: "u1" }],
      workspaces: { a1: "/p" },
    });
    const out = await get("assistantId=g&limit=10", { "x-owned-threads": rawHeader });
    expect(out.threads.map((t: { thread_id: string }) => t.thread_id)).toEqual(["a1"]);
    expect(out.totals).toEqual({ "/p": 1 });
    expect(searches.headers).toHaveLength(2);
    for (const hdrs of searches.headers) {
      expect(hdrs.get("x-owned-threads")).toBe(rawHeader);
    }
    expect(searches.workspaceHeaders).toHaveLength(1);
    expect(searches.workspaceHeaders[0].get("x-owned-threads")).toBe(rawHeader);
  });

  it("fails closed to an empty list when demo-presets returns 503 and no owned threads are supplied", async () => {
    backend(1000, { demoStatus: 503 });
    const out = await get("assistantId=g&limit=10");
    expect(out.threads).toEqual([]);
    expect(out.totals).toEqual({});
  });
  it("forwards the owner cookie to every backend call and lists the threads the backend scoped to it", async () => {
    const searches = backend(1000, { demo: true, presets: [], workspaces: { a1: "/p" } });
    const out = await get("assistantId=g&limit=10", { cookie: "demo_owner=tok; other=1" });
    // No x-owned-threads header: the cookie owner is the backend's to resolve, not an empty list.
    expect(out.threads.length).toBeGreaterThan(0);
    expect(searches.cookies.length).toBeGreaterThanOrEqual(4);
    for (const c of searches.cookies) expect(c).toBe("demo_owner=tok; other=1");
  });

  it("hands the Set-Cookie of a first visit on to the browser, also when the list is empty", async () => {
    vi.stubGlobal("fetch", vi.fn(async (url: string) => {
      const headers = { "X-Studio-Demo": "1", "set-cookie": "demo_owner=fresh; HttpOnly; Path=/" };
      if (url.endsWith("/demo-presets")) return Response.json({ presets: [] }, { headers });
      return Response.json([], { headers });
    }));
    const res = await getRaw("assistantId=g&limit=10");
    expect((await res.json()).threads).toEqual([]);
    expect(res.headers.get("set-cookie")).toContain("demo_owner=fresh");
  });
});
