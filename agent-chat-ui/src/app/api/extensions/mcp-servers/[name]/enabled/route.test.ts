// @vitest-environment node
//
// 开关那一发：方法、路径、请求体原样到后端；后端的失败码原样回来，
// 界面才能把「没成功」显示成没成功。
import { afterEach, describe, expect, it, vi } from "vitest";

import { PUT } from "./route";

function stubBackend(status = 200, body: unknown = { name: "tu", enabled: false }) {
  const seen: { url: string; method?: string; body?: string }[] = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      seen.push({
        url: String(input),
        method: init?.method,
        body: init?.body as string | undefined,
      });
      return new Response(JSON.stringify(body), {
        status,
        headers: { "Content-Type": "application/json" },
      });
    }),
  );
  return seen;
}

const call = (name: string, body: string, status?: number) => {
  const seen = stubBackend(status);
  return PUT(
    new Request(`http://localhost/api/extensions/mcp-servers/${name}/enabled`, {
      method: "PUT",
      body,
    }),
    { params: Promise.resolve({ name }) },
  ).then((res) => ({ res, seen }));
};

describe("/api/extensions/mcp-servers/{name}/enabled 转发", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("方法、路径与请求体原样送到后端", async () => {
    const { res, seen } = await call("tu", JSON.stringify({ enabled: false }));
    expect(res.status).toBe(200);
    expect(seen[0].method).toBe("PUT");
    expect(seen[0].url).toContain("/api/extensions/mcp-servers/tu/enabled");
    expect(JSON.parse(seen[0].body!)).toEqual({ enabled: false });
  });

  it("后端的 404 原样回来，不被伪装成成功", async () => {
    const { res } = await call("nope", JSON.stringify({ enabled: true }), 404);
    expect(res.status).toBe(404);
  });
});
