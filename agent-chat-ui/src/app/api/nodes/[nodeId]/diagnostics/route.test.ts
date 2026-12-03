// @vitest-environment node
import { afterEach, describe, expect, it, vi } from "vitest";

import { POST } from "./route";

const ctx = { params: Promise.resolve({ nodeId: "n 1" }) };

describe("diagnostics export proxy", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("passes the zip bytes and the file name header through untouched, with no request body", async () => {
    const bytes = new Uint8Array([0x50, 0x4b, 0x03, 0x04, 0xff, 0xfe, 0x80, 0x00]);
    const fetchMock = vi.fn(async () => new Response(bytes, {
      status: 200,
      headers: {
        "content-type": "application/zip",
        "content-disposition": "attachment; filename*=UTF-8''diagnostics-x.zip",
        "x-diag-omitted": "2",
      },
    }));
    vi.stubGlobal("fetch", fetchMock);
    const res = await POST(new Request("http://localhost/api/nodes/n%201/diagnostics", { method: "POST" }), ctx);

    expect(res.status).toBe(200);
    expect(res.headers.get("content-type")).toBe("application/zip");
    expect(res.headers.get("content-disposition")).toBe("attachment; filename*=UTF-8''diagnostics-x.zip");
    expect(res.headers.get("x-diag-omitted")).toBe("2");
    expect(new Uint8Array(await res.arrayBuffer())).toEqual(bytes);
    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(String(url)).toMatch(/\/nodes\/n%201\/diagnostics$/);
    expect(init.method).toBe("POST");
    expect(init.body).toBeUndefined();
  });

  it("passes an error status and the server's JSON through", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify({ detail: "此节点正在导出诊断包" }), {
      status: 429,
      headers: { "content-type": "application/json" },
    })));
    const res = await POST(new Request("http://localhost/api/nodes/n/diagnostics", { method: "POST" }), ctx);
    expect(res.status).toBe(429);
    expect(await res.json()).toEqual({ detail: "此节点正在导出诊断包" });
  });
});
