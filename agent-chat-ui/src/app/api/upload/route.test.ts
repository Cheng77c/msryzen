// @vitest-environment node
import { afterEach, expect, it, vi } from "vitest";
import type { NextRequest } from "next/server";
import { POST } from "./route";

afterEach(() => vi.unstubAllGlobals());

function demoBackend() {
  const fetchMock = vi.fn(async (url: string) => url.endsWith("/demo-presets")
    ? new Response("{}", { headers: { "x-studio-demo": "1" } })
    : Response.json({ path: "/workspace/uploads/a" }));
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

it("rejects an oversized Content-Length before parsing the request", async () => {
  demoBackend();
  const formData = vi.fn(async () => new FormData());
  const req = { headers: new Headers({ "content-length": String(7 * 1024 * 1024) }),
    nextUrl: new URL("http://localhost/api/upload"), formData } as unknown as NextRequest;
  expect((await POST(req)).status).toBe(413);
  expect(formData).not.toHaveBeenCalled();
});

it("limits a request with no Content-Length while reading the stream", async () => {
  demoBackend();
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      for (let i = 0; i < 7; i++) controller.enqueue(new Uint8Array(1024 * 1024));
      controller.close();
    },
  });
  const req = { headers: new Headers({ "content-type": "multipart/form-data; boundary=x" }), body,
    nextUrl: new URL("http://localhost/api/upload"), formData: async () => new FormData() } as unknown as NextRequest;
  expect((await POST(req)).status).toBe(413);
});
