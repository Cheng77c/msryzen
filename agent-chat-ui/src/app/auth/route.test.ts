// @vitest-environment node
import { NextRequest } from "next/server";
import { afterEach, describe, expect, it, vi } from "vitest";

import { GET as authGet } from "@/app/auth/route";
import { POST as mintPost } from "@/app/internal/mint-code/route";
import { DESKTOP_TOKEN_HEADER } from "@/lib/backend-url";
import {
  getSharedCodeStore,
  sessionCookieName,
  sessionCookieValue,
} from "@/lib/desktop-auth";

const TOKEN = "launch-token-auth-test-9c2a";

const mintReq = (opts: { host?: string; token?: string; cookie?: string; body?: string } = {}) => {
  const headers: Record<string, string> = {};
  if (opts.host !== undefined) headers.host = opts.host;
  if (opts.token !== undefined) headers[DESKTOP_TOKEN_HEADER] = opts.token;
  if (opts.cookie !== undefined) headers.cookie = opts.cookie;
  return new NextRequest("http://127.0.0.1:51003/internal/mint-code", {
    method: "POST",
    headers,
    body: opts.body,
  });
};

const authReq = (code?: string, host = "127.0.0.1:51003") => {
  const qs = code === undefined ? "" : `?code=${encodeURIComponent(code)}`;
  return new NextRequest(`http://127.0.0.1:51003/auth${qs}`, {
    method: "GET",
    headers: { host },
  });
};

describe("/internal/mint-code and /auth", () => {
  afterEach(() => {
    vi.unstubAllEnvs();
    getSharedCodeStore().clear();
  });

  it("mints a code via header-only token, exchanges it once for a Strict HttpOnly cookie, and blocks replay", async () => {
    vi.stubEnv("DESKTOP_TOKEN", TOKEN);

    const mintRes = await mintPost(mintReq({ host: "127.0.0.1:51003", token: TOKEN }));
    expect(mintRes.status).toBe(200);
    expect(mintRes.headers.get("cache-control")).toBe("no-store");
    const minted = (await mintRes.json()) as { code: string; expires_at: string };
    expect(minted.code).toMatch(/^[A-Za-z0-9_-]+$/);
    expect(minted.expires_at).toMatch(/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$/);

    const authRes = await authGet(authReq(minted.code));
    expect(authRes.status).toBe(302);
    expect(authRes.headers.get("location")).toBe("/");
    expect(authRes.headers.get("referrer-policy")).toBe("no-referrer");
    expect(authRes.headers.get("cache-control")).toBe("no-store");

    const setCookie = authRes.headers.get("set-cookie") ?? "";
    expect(setCookie).toContain(`${sessionCookieName(TOKEN)}=${sessionCookieValue(TOKEN)}`);
    expect(setCookie).toMatch(/HttpOnly/i);
    expect(setCookie).toMatch(/SameSite=Strict/i);
    expect(setCookie).toContain("Path=/");
    expect(setCookie).not.toContain(TOKEN);

    // Replaying the same code must fail without setting any cookie.
    const replayRes = await authGet(authReq(minted.code));
    expect(replayRes.status).toBe(401);
    expect(replayRes.headers.get("set-cookie")).toBeNull();
  });

  it("rejects cookie-only calls, bad tokens, and non-loopback hosts on /internal/mint-code", async () => {
    vi.stubEnv("DESKTOP_TOKEN", TOKEN);
    const cookie = `${sessionCookieName(TOKEN)}=${sessionCookieValue(TOKEN)}`;

    expect((await mintPost(mintReq({ host: "127.0.0.1:51003", cookie }))).status).toBe(401);
    expect((await mintPost(mintReq({ host: "127.0.0.1:51003" }))).status).toBe(401);
    expect((await mintPost(mintReq({ host: "127.0.0.1:51003", token: "wrong" }))).status).toBe(401);
    expect((await mintPost(mintReq({ host: "evil.test:51003", token: TOKEN }))).status).toBe(403);
    expect((await mintPost(mintReq({ host: "localhost:51003", token: TOKEN }))).status).toBe(403);
    expect(
      (await mintPost(mintReq({ host: "127.0.0.1:51003", token: TOKEN, body: '{"ttl_seconds":301}' })))
        .status,
    ).toBe(400);
    expect(
      (await mintPost(mintReq({ host: "127.0.0.1:51003", token: TOKEN, body: '{"ttl_seconds":0}' })))
        .status,
    ).toBe(400);
  });

  it("never sets a cookie on invalid, missing, raw-token, or bad-host /auth requests", async () => {
    vi.stubEnv("DESKTOP_TOKEN", TOKEN);

    for (const [req, expectedStatus] of [
      [authReq(undefined), 401],
      [authReq("bogus-code"), 401],
      [authReq(TOKEN), 401],
      [authReq("bogus-code", "evil.test:51003"), 403],
    ] as const) {
      const res = await authGet(req);
      expect(res.status).toBe(expectedStatus);
      expect(res.headers.get("set-cookie")).toBeNull();
      expect(res.headers.get("cache-control")).toBe("no-store");
      expect(res.headers.get("referrer-policy")).toBe("no-referrer");
    }
  });

  it("returns 404 on both routes when DESKTOP_TOKEN is unset", async () => {
    vi.stubEnv("DESKTOP_TOKEN", "");
    expect((await mintPost(mintReq({ host: "127.0.0.1:51003", token: TOKEN }))).status).toBe(404);
    const res = await authGet(authReq("anything"));
    expect(res.status).toBe(404);
    expect(res.headers.get("set-cookie")).toBeNull();
  });
});
