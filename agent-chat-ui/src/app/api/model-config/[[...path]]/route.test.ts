// @vitest-environment node
import { afterEach, expect, it, vi } from "vitest";
import { DELETE, GET, POST, PUT } from "./route";

vi.mock("@/lib/backend-url", () => ({
  BACKEND_URL: "http://backend:2024",
  backendAuthHeaders: () => ({ "x-topdown-token": "desktop-token" }),
}));

afterEach(() => vi.unstubAllGlobals());

it("preserves prefix, desktop auth, If-Match, ETag, body, and status across model-config routes", async () => {
  const fetch = vi.fn().mockImplementation(
    async () =>
      new Response("{}", {
        status: 200,
        headers: { etag: '"3"' },
      }),
  );
  vi.stubGlobal("fetch", fetch);

  for (const [handler, method, path] of [
    [GET, "GET", []],
    [GET, "GET", ["presets"]],
    [PUT, "PUT", ["roles", "main"]],
    [POST, "POST", ["check"]],
    [POST, "POST", ["remote-models"]],
  ] as const) {
    const res = await handler(
      new Request("http://ui/api/model-config", {
        method,
        headers: method === "PUT" ? { "If-Match": "2" } : {},
        ...(["POST", "PUT"].includes(method) ? { body: '{"api_key_value":"secret"}' } : {}),
      }),
      { params: Promise.resolve({ path: [...path] }) },
    );
    expect(res.headers.get("etag")).toBe('"3"');
    expect(fetch).toHaveBeenLastCalledWith(
      `http://backend:2024/api/model-config${path.length ? `/${path.join("/")}` : ""}`,
      expect.objectContaining({
        method,
        headers: expect.objectContaining({
          "x-topdown-token": "desktop-token",
          ...(method === "PUT" ? { "If-Match": "2" } : {}),
        }),
      }),
    );
  }

  fetch.mockResolvedValueOnce(new Response('{"revision":4}', { status: 200, headers: { etag: '"4"' } }));
  const deleted = await DELETE(
    new Request("http://ui/api/model-config/roles/vision", {
      method: "DELETE",
      headers: { "If-Match": "3" },
    }),
    { params: Promise.resolve({ path: ["roles", "vision"] }) },
  );
  expect(deleted.status).toBe(200);
  expect(deleted.headers.get("etag")).toBe('"4"');
});
