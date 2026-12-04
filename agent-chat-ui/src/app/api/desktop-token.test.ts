// @vitest-environment node
//
// Desktop local token: when DESKTOP_TOKEN is set, the backend rejects requests
// without X-Topdown-Token. The catch-all proxy forwards browser headers as-is;
// other routes fetch the backend directly and must attach the token themselves.
//
// 这里不逐个手写：把 src/app/api 下每个 route.ts 的每个 HTTP 方法都调一遍，
// 断言它发往后端的每一次 fetch 都带着令牌。新加一条路由会自动进来。
import { readdirSync } from "node:fs";
import path from "node:path";

import { NextRequest } from "next/server";
import { afterEach, describe, expect, it, vi } from "vitest";

type Handler = (req: Request, ctx: { params: Promise<Record<string, unknown>> }) => Promise<Response>;

const API_DIR = path.dirname(new URL(import.meta.url).pathname);
const routes: Record<string, Record<string, unknown>> = Object.fromEntries(
  await Promise.all(
    readdirSync(API_DIR, { recursive: true })
      .map(String)
      .filter((f) => f.endsWith(`${path.sep}route.ts`) || f === "route.ts")
      .sort()
      .map(async (f) => [`./${f}`, (await import(path.join(API_DIR, f))) as Record<string, unknown>]),
  ),
);
const METHODS = ["GET", "POST", "PUT", "PATCH", "DELETE"] as const;
const TOKEN = "token-of-this-launch";

// NextRequest, not Request: several handlers read `req.nextUrl`.
// Enough query/body for every handler to get past its own validation and
// reach the backend fetch; the test fails loudly for any that does not.
const QUERY =
  "?thread_id=t1&root_ids=r1&panel=bottom-up&output_dir=/nonexistent&node_id=n1" +
  "&tab_id=tab1&job_group_id=g1&node_ids=n1&assistantId=topdown_agent&path=/x";
const PARAMS = { path: ["threads", "t1", "runs"], thread_id: "t1", name: "n1", id: "i1", memory_id: "m1" };

function makeRequest(method: string, withToken: boolean): Request {
  const headers: Record<string, string> = {};
  if (withToken) headers["X-Topdown-Token"] = TOKEN;
  const url = `http://127.0.0.1:3000/api/any${QUERY}`;
  if (method === "GET" || method === "DELETE") return new NextRequest(url, { method, headers });
  headers["content-type"] = "application/json";
  return new NextRequest(url, {
    method,
    headers,
    body: JSON.stringify({ thread_id: "t1", panel: "bottom-up", panel_type: "top-down", path: "/x" }),
  });
}

function makeUploadRequest(withToken: boolean): Request {
  const form = new FormData();
  form.append("file", new Blob(["x"]), "x.txt");
  const headers: Record<string, string> = withToken ? { "X-Topdown-Token": TOKEN } : {};
  return new NextRequest("http://127.0.0.1:3000/api/upload", { method: "POST", body: form, headers });
}

function stubFetch() {
  const seen: { url: string; token: string | null }[] = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      seen.push({ url: String(input), token: new Headers(init?.headers).get("x-topdown-token") });
      return new Response("[]", { status: 200, headers: { "content-type": "application/json" } });
    }),
  );
  return seen;
}

const handlers = Object.entries(routes).flatMap(([file, mod]) =>
  METHODS.filter((m) => typeof mod[m] === "function").map(
    (m) => [`${m} ${file}`, file, mod[m] as Handler] as const,
  ),
);

async function call(file: string, name: string, handler: Handler, withToken: boolean) {
  const method = name.split(" ")[0];
  const req = file.startsWith("./upload/") ? makeUploadRequest(withToken) : makeRequest(method, withToken);
  try {
    await handler(req, { params: Promise.resolve(PARAMS) });
  } catch {
    // A handler choking on the stub's "[]" is irrelevant; the fetch already happened.
  }
}

describe("每条 /api 路由发往后端的请求都带桌面令牌", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.unstubAllEnvs();
  });

  it("找到了全部 21 组路由", () => {
    const groups = new Set(Object.keys(routes).map((f) => f.split("/")[1]));
    expect(groups.size).toBe(21);
  });

  it.each(handlers)("%s", async (name, file, handler) => {
    vi.stubEnv("DESKTOP_TOKEN", TOKEN);
    const seen = stubFetch();
    // Pass without incoming X-Topdown-Token header so every proxy route (including
    // [...path] and v1) proves it injects DESKTOP_TOKEN server-side for cookie sessions.
    await call(file, name, handler, false);
    expect(seen.length, "handler never reached the backend").toBeGreaterThan(0);
    for (const s of seen) expect(s.token, s.url).toBe(TOKEN);
  });

  it.each(handlers)("未设令牌时不加请求头：%s", async (name, file, handler) => {
    vi.stubEnv("DESKTOP_TOKEN", "");
    const seen = stubFetch();
    await call(file, name, handler, false);
    expect(seen.length).toBeGreaterThan(0);
    for (const s of seen) expect(s.token, s.url).toBeNull();
  });
});
