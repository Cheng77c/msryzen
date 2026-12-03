// @vitest-environment node
import { afterEach, describe, expect, it, vi } from "vitest";

import { GET as importCasesGet } from "@/app/agent-import-cases/[[...path]]/route";
import { DELETE as apiV1Delete, GET as apiV1Get, POST as apiV1Post } from "@/app/api/v1/[[...path]]/route";
import { GET as assetsGet } from "@/app/assets/[[...path]]/route";
import { GET as datasetsGet } from "@/app/datasets/[[...path]]/route";
import { GET as fontsGet } from "@/app/fonts/[[...path]]/route";

const TOKEN = "viewer-proxy-launch-token";

describe("viewer proxy routes", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.unstubAllEnvs();
  });

  it("forwards all 5 viewer prefixes to VIEWER_TD_URL, injects token, and strips cookies", async () => {
    vi.stubEnv("VIEWER_TD_URL", "http://127.0.0.1:51005");
    vi.stubEnv("DESKTOP_TOKEN", TOKEN);

    const calls: Array<{ url: string; method: string; headers: Headers }> = [];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        calls.push({
          url: String(input),
          method: init?.method ?? "GET",
          headers: new Headers(init?.headers),
        });
        return new Response('{"ok":true}', {
          status: 200,
          headers: {
            "content-type": "application/json",
            "content-encoding": "gzip",
            "content-length": "999",
          },
        });
      }),
    );

    const cookie = "msryzen_sid_abc123def456=secret; demo_owner=x";
    const r1 = await apiV1Get(
      new Request("http://127.0.0.1:51003/api/v1/datasets?limit=5", {
        headers: { cookie, "x-topdown-token": "forged" },
      }),
      { params: Promise.resolve({ path: ["datasets"] }) },
    );
    expect(r1.status).toBe(200);
    // Avoid double-decompression when upstream uses GZipMiddleware.
    expect(r1.headers.get("content-encoding")).toBeNull();
    expect(r1.headers.get("content-type")).toBe("application/json");

    await datasetsGet(new Request("http://127.0.0.1:51003/datasets/demo-1", { headers: { cookie } }), {
      params: Promise.resolve({ path: ["demo-1"] }),
    });
    await importCasesGet(new Request("http://127.0.0.1:51003/agent-import-cases", { headers: { cookie } }), {
      params: Promise.resolve({}),
    });
    await assetsGet(new Request("http://127.0.0.1:51003/assets/index.js", { headers: { cookie } }), {
      params: Promise.resolve({ path: ["index.js"] }),
    });
    await fontsGet(new Request("http://127.0.0.1:51003/fonts/inter.woff2", { headers: { cookie } }), {
      params: Promise.resolve({ path: ["inter.woff2"] }),
    });
    await apiV1Post(
      new Request("http://127.0.0.1:51003/api/v1/imports", {
        method: "POST",
        headers: { cookie, "content-type": "application/json" },
        body: JSON.stringify({ slug: "s1" }),
      }),
      { params: Promise.resolve({ path: ["imports"] }) },
    );

    expect(calls.map((c) => `${c.method} ${c.url}`)).toEqual([
      "GET http://127.0.0.1:51005/api/v1/datasets?limit=5",
      "GET http://127.0.0.1:51005/datasets/demo-1",
      "GET http://127.0.0.1:51005/agent-import-cases",
      "GET http://127.0.0.1:51005/assets/index.js",
      "GET http://127.0.0.1:51005/fonts/inter.woff2",
      "POST http://127.0.0.1:51005/api/v1/imports",
    ]);
    for (const c of calls) {
      expect(c.headers.get("x-topdown-token")).toBe(TOKEN);
      expect(c.headers.get("cookie")).toBeNull();
    }
  });

  it("omits X-Topdown-Token when DESKTOP_TOKEN is unset and handles 204/502", async () => {
    vi.stubEnv("VIEWER_TD_URL", "http://127.0.0.1:51005");
    vi.stubEnv("DESKTOP_TOKEN", "");
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(new Response(null, { status: 204 }))
      .mockRejectedValueOnce(new Error("connect ECONNREFUSED"));
    vi.stubGlobal("fetch", fetchMock);

    const r204 = await apiV1Delete(
      new Request("http://127.0.0.1:51003/api/v1/datasets/demo", { method: "DELETE" }),
      { params: Promise.resolve({ path: ["datasets", "demo"] }) },
    );
    expect(r204.status).toBe(204);
    const sentHeaders = new Headers((fetchMock.mock.calls[0][1] as RequestInit).headers);
    expect(sentHeaders.get("x-topdown-token")).toBeNull();

    const r502 = await apiV1Get(new Request("http://127.0.0.1:51003/api/v1/datasets"), {
      params: Promise.resolve({ path: ["datasets"] }),
    });
    expect(r502.status).toBe(502);
  });
});
