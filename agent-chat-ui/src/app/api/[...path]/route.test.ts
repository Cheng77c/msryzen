// @vitest-environment node
import { afterEach, describe, expect, it, vi } from "vitest";

import { DELETE, GET } from "./route";

describe("catch-all backend proxy", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.unstubAllEnvs();
  });

  it("injects X-Topdown-Token server-side and strips the desktop session cookie upstream", async () => {
    vi.stubEnv("DESKTOP_TOKEN", "launch-secret-token");
    const fetchMock = vi.fn().mockResolvedValue(
      new Response('{"ok":true}', { status: 200, headers: { "content-type": "application/json" } }),
    );
    vi.stubGlobal("fetch", fetchMock);

    // Browser sends only the session cookie (no X-Topdown-Token header).
    await GET(
      new Request("http://127.0.0.1:51003/api/threads", {
        headers: { cookie: "msryzen_sid_0123456789ab=derived-secret" },
      }),
      { params: Promise.resolve({ path: ["threads"] }) },
    );
    const sentOnlySid = new Headers((fetchMock.mock.calls[0][1] as RequestInit).headers);
    expect(sentOnlySid.get("x-topdown-token")).toBe("launch-secret-token");
    expect(sentOnlySid.get("cookie")).toBeNull();

    // Mixed cookies: session cookie is stripped while demo_owner is preserved.
    await GET(
      new Request("http://127.0.0.1:51003/api/threads", {
        headers: {
          cookie: "demo_owner=abc; msryzen_sid_0123456789ab=derived-secret",
          "x-topdown-token": "client-forged",
        },
      }),
      { params: Promise.resolve({ path: ["threads"] }) },
    );
    const sentMixed = new Headers((fetchMock.mock.calls[1][1] as RequestInit).headers);
    expect(sentMixed.get("x-topdown-token")).toBe("launch-secret-token");
    expect(sentMixed.get("cookie")).toBe("demo_owner=abc");
  });

  it("passes a body-less 204 through instead of failing it as unreachable", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response(null, { status: 204 })));
    const res = await DELETE(
      new Request("http://localhost/api/api/tools/packs/my-deconv", { method: "DELETE" }),
      { params: Promise.resolve({ path: ["api", "tools", "packs", "my-deconv"] }) },
    );
    expect(res.status).toBe(204);
  });

  it("preserves the bytes of a demo cover image", async () => {
    const bytes = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10, 255, 0, 128]);
    vi.stubGlobal("fetch", vi.fn(async () => new Response(bytes, {
      headers: { "content-type": "image/png" },
    })));
    const res = await GET(
      new Request("http://localhost/api/demo-presets/example/cover"),
      { params: Promise.resolve({ path: ["demo-presets", "example", "cover"] }) },
    );
    expect(res.headers.get("content-type")).toBe("image/png");
    expect(new Uint8Array(await res.arrayBuffer())).toEqual(bytes);
  });
  it("forwards the demo mode response header through the API proxy", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response('{"presets":[]}', {
      status: 200, headers: { "content-type": "application/json", "x-studio-demo": "1" },
    })));
    const response = await GET(new Request("http://localhost/api/demo-presets"), {
      params: Promise.resolve({ path: ["demo-presets"] }),
    });
    expect(response.headers.get("x-studio-demo")).toBe("1");
    expect(await response.json()).toEqual({ presets: [] });
  });
  it("forwards the browser cookie to the backend and returns the Set-Cookie it issues", async () => {
    const fetchMock = vi.fn().mockResolvedValue(new Response("[]", {
      status: 200,
      headers: {
        "content-type": "application/json",
        "set-cookie": "demo_owner=abc; HttpOnly; SameSite=Lax; Path=/; Max-Age=2592000",
      },
    }));
    vi.stubGlobal("fetch", fetchMock);
    const res = await GET(
      new Request("http://localhost/api/thread-activity", { headers: { cookie: "demo_owner=old; x=1" } }),
      { params: Promise.resolve({ path: ["thread-activity"] }) },
    );
    const sent = new Headers((fetchMock.mock.calls[0][1] as RequestInit).headers);
    expect(sent.get("cookie")).toBe("demo_owner=old; x=1");
    expect(res.headers.get("set-cookie")).toContain("demo_owner=abc");
    expect(res.headers.get("set-cookie")).toContain("HttpOnly");
  });

  it("returns the Set-Cookie of an event stream too", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response("data: {}\n\n", {
      headers: { "content-type": "text/event-stream", "set-cookie": "demo_owner=zzz; Path=/" },
    })));
    const res = await GET(new Request("http://localhost/api/thread-events"), {
      params: Promise.resolve({ path: ["thread-events"] }),
    });
    expect(res.headers.get("set-cookie")).toContain("demo_owner=zzz");
  });

  describe("server-sent event streams", () => {
    function upstream() {
      const enc = new TextEncoder();
      let ctrl!: ReadableStreamDefaultController<Uint8Array>;
      const body = new ReadableStream<Uint8Array>({ start: (c) => { ctrl = c; } });
      const res = new Response(body, {
        headers: { "content-type": "text/event-stream", "content-location": "/threads/t1/runs/r1" },
      });
      return { res, send: (t: string) => ctrl.enqueue(enc.encode(t)), end: () => ctrl.close() };
    }

    it("hands each event to the browser as it arrives instead of after the run ends", async () => {
      const up = upstream();
      vi.stubGlobal("fetch", vi.fn().mockResolvedValue(up.res));
      const res = await GET(new Request("http://localhost/api/threads/t1/runs/r1/stream"), {
        params: Promise.resolve({ path: ["threads", "t1", "runs", "r1", "stream"] }),
      });
      // The upstream run is still going: the response must already be here.
      expect(res.headers.get("content-type")).toBe("text/event-stream");
      const reader = res.body!.getReader();
      up.send("event: messages\ndata: {}\n\n");
      const first = await reader.read();
      expect(new TextDecoder().decode(first.value)).toContain("event: messages");
      up.end();
      expect((await reader.read()).done).toBe(true);
    });

    it("keeps the headers a stream client and an intermediary need", async () => {
      const up = upstream();
      vi.stubGlobal("fetch", vi.fn().mockResolvedValue(up.res));
      const res = await GET(new Request("http://localhost/api/threads/t1/runs/r1/stream"), {
        params: Promise.resolve({ path: ["threads", "t1", "runs", "r1", "stream"] }),
      });
      expect(res.headers.get("content-location")).toBe("/threads/t1/runs/r1");
      expect(res.headers.get("cache-control")).toMatch(/no-transform/);
      expect(res.headers.get("x-accel-buffering")).toBe("no");
      up.end();
    });

    it("releases the upstream stream when the browser goes away", async () => {
      const up = upstream();
      vi.stubGlobal("fetch", vi.fn().mockResolvedValue(up.res));
      const res = await GET(new Request("http://localhost/api/threads/t1/runs/r1/stream"), {
        params: Promise.resolve({ path: ["threads", "t1", "runs", "r1", "stream"] }),
      });
      await res.body!.cancel();
      expect(() => up.send("event: values\ndata: {}\n\n")).toThrow();
    });
  });
});
