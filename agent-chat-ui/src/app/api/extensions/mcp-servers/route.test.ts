// @vitest-environment node
//
// 转发路由的两件事：后端拿到的路径带着 `/api/` 前缀（不带就 404），以及
// **`probe` 原样转发**——它是这个 API 里唯一会去连接的东西，转发层多加一个
// 或少送一个都会让「测试连接」这个按钮名不副实。阴阳两侧各验一次。
import { afterEach, describe, expect, it, vi } from "vitest";

import { GET } from "./route";

function stubBackend() {
  const seen: string[] = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: RequestInfo | URL) => {
      seen.push(String(input));
      return new Response(JSON.stringify({ servers: [] }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }),
  );
  return seen;
}

describe("/api/extensions/mcp-servers 转发", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("打到后端的路径带 `/api/` 前缀", async () => {
    const seen = stubBackend();
    const res = await GET(new Request("http://localhost/api/extensions/mcp-servers"));
    expect(res.status).toBe(200);
    expect(seen[0]).toContain("/api/extensions/mcp-servers");
  });

  it("没写 probe 时，后端收到的也没有 probe", async () => {
    const seen = stubBackend();
    await GET(new Request("http://localhost/api/extensions/mcp-servers"));
    expect(seen[0]).not.toContain("probe");
  });

  it("写了 probe=true 时，后端原样收到", async () => {
    const seen = stubBackend();
    await GET(
      new Request("http://localhost/api/extensions/mcp-servers?probe=true"),
    );
    expect(seen[0]).toContain("?probe=true");
  });
});
