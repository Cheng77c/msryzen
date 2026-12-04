// @vitest-environment node
//
// Desktop local token gate in Next.js middleware.
// When DESKTOP_TOKEN is unset, requests pass; when set, missing/wrong/stale
// tokens return 401 and only the matching token passes. Static assets are
// excluded by the matcher; pages and /api are covered.
import { unstable_doesMiddlewareMatch } from "next/experimental/testing/server";
import { NextRequest } from "next/server";
import { afterEach, describe, expect, it, vi } from "vitest";

import { config, middleware } from "./middleware";
import { sessionCookieName, sessionCookieValue } from "@/lib/desktop-auth";

const passed = (res: Response) => res.headers.get("x-middleware-next") === "1";
const VALID_HOST = "127.0.0.1:3000";

function req(
  path: string,
  token?: string,
  method = "GET",
  opts: { host?: string | null; cookie?: string } = {},
) {
  const headers: Record<string, string> = {};
  const host = opts.host === undefined ? VALID_HOST : opts.host;
  if (host !== null) headers.host = host;
  if (token !== undefined) headers["X-Topdown-Token"] = token;
  if (opts.cookie !== undefined) headers.cookie = opts.cookie;
  return new NextRequest(`http://127.0.0.1:3000${path}`, { method, headers });
}

describe("desktop token middleware", () => {
  afterEach(() => vi.unstubAllEnvs());

  it("未设 DESKTOP_TOKEN 时不校验", () => {
    vi.stubEnv("DESKTOP_TOKEN", "");
    expect(passed(middleware(req("/api/threads", undefined, "POST")))).toBe(true);
  });

  it.each([
    ["无令牌", undefined],
    ["错令牌", "wrong"],
    ["旧令牌", "token-of-last-launch"],
    ["前缀", "tok"],
  ])("设了令牌：%s → 401", async (_name, token) => {
    vi.stubEnv("DESKTOP_TOKEN", "token-of-this-launch");
    for (const [path, method] of [
      ["/", "GET"],
      ["/api/threads", "POST"],
      ["/api/threads/t1/runs", "POST"],
      ["/api/threads/t1", "PATCH"],
      ["/api/threads/t1", "OPTIONS"],
    ]) {
      const res = middleware(req(path, token, method));
      expect(res.status, `${method} ${path}`).toBe(401);
      expect(passed(res)).toBe(false);
      expect(await res.text()).not.toContain("token-of-this-launch");
    }
  });

  it("设了令牌：同值放行", () => {
    vi.stubEnv("DESKTOP_TOKEN", "token-of-this-launch");
    expect(passed(middleware(req("/api/threads", "token-of-this-launch", "POST")))).toBe(true);
    expect(passed(middleware(req("/", "token-of-this-launch")))).toBe(true);
  });

  it("令牌只认请求头，不认查询参数", () => {
    vi.stubEnv("DESKTOP_TOKEN", "token-of-this-launch");
    const res = middleware(req("/api/threads?token=token-of-this-launch&X-Topdown-Token=token-of-this-launch"));
    expect(res.status).toBe(401);
  });

  it("matcher：页面与 /api 都经过门，静态资源不经过", () => {
    const m = (url: string) => unstable_doesMiddlewareMatch({ config, url });
    expect(m("/")).toBe(true);
    expect(m("/auth")).toBe(true);
    expect(m("/internal/mint-code")).toBe(true);
    expect(m("/api/threads")).toBe(true);
    expect(m("/api/threads/t1/runs")).toBe(true);
    expect(m("/datasets/demo-1")).toBe(true);
    expect(m("/_next/data/build/page.json")).toBe(true);
    expect(m("/_next/static/chunks/main.js")).toBe(false);
    expect(m("/_next/image?url=x")).toBe(false);
    expect(m("/favicon.ico")).toBe(false);
  });

  it.each([
    "localhost",
    "localhost:3000",
    "evil.test",
    "evil.test:3000",
    "[::1]:3000",
    "",
  ])("rejects non-loopback Host %s with 403 across all routes including /auth", (badHost) => {
    const tok = "token-of-this-launch";
    vi.stubEnv("DESKTOP_TOKEN", tok);
    const cookie = `${sessionCookieName(tok)}=${sessionCookieValue(tok)}`;
    expect(middleware(req("/", tok, "GET", { host: badHost })).status).toBe(403);
    expect(middleware(req("/", undefined, "GET", { host: badHost, cookie })).status).toBe(403);
    expect(middleware(req("/auth?code=abc", undefined, "GET", { host: badHost })).status).toBe(403);
    expect(middleware(req("/internal/mint-code", tok, "POST", { host: badHost })).status).toBe(403);
  });

  it("allows 127.0.0.1 with any port, exempts /auth, keeps /internal/mint-code header-only, and accepts session cookie", () => {
    const tok = "token-of-this-launch";
    vi.stubEnv("DESKTOP_TOKEN", tok);
    const cookie = `${sessionCookieName(tok)}=${sessionCookieValue(tok)}`;

    // /auth is exempt from token/cookie check on a valid loopback Host.
    expect(passed(middleware(req("/auth?code=abc", undefined, "GET", { host: "127.0.0.1:51003" })))).toBe(true);

    // /internal/mint-code requires the header token; a valid session cookie alone is rejected.
    expect(middleware(req("/internal/mint-code", undefined, "POST", { cookie })).status).toBe(401);
    expect(passed(middleware(req("/internal/mint-code", tok, "POST", { host: "127.0.0.1:51003" })))).toBe(true);

    // Normal pages and API/viewer routes accept the session cookie and strip it from forwarded headers.
    const cookieRes = middleware(
      req("/api/threads", undefined, "POST", {
        host: "127.0.0.1:51003",
        cookie: `${cookie}; demo_owner=keep`,
      }),
    );
    expect(passed(cookieRes)).toBe(true);
    expect(cookieRes.headers.get("x-middleware-request-cookie")).toBe("demo_owner=keep");

    // Raw launch token inside cookie is rejected.
    const rawCookieRes = middleware(
      req("/api/threads", undefined, "GET", { cookie: `${sessionCookieName(tok)}=${tok}` }),
    );
    expect(rawCookieRes.status).toBe(401);
  });

  it("skips Host check when DESKTOP_TOKEN is unset", () => {
    vi.stubEnv("DESKTOP_TOKEN", "");
    expect(passed(middleware(req("/", undefined, "GET", { host: "evil.test:3000" })))).toBe(true);
  });
});
