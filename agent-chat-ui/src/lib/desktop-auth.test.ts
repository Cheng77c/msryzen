// @vitest-environment node
import { describe, expect, it } from "vitest";

import {
  CodeStore,
  DEFAULT_CODE_TTL_MS,
  isLoopbackHost,
  sessionCookieName,
  sessionCookieValue,
  stripSessionCookie,
} from "./desktop-auth";

describe("isLoopbackHost", () => {
  it.each([
    "127.0.0.1",
    "127.0.0.1:80",
    "127.0.0.1:3000",
    "127.0.0.1:51003",
    "127.0.0.1:65535",
  ])("allows %s", (host) => {
    expect(isLoopbackHost(host)).toBe(true);
  });

  it.each([
    "",
    "   ",
    "localhost",
    "localhost:3000",
    "evil.test",
    "evil.test:3000",
    "127.0.0.1.evil.test:3000",
    "[::1]",
    "[::1]:3000",
    "::1",
    "127.0.0.1:",
    "127.0.0.1:0",
    "127.0.0.1:65536",
    "127.0.0.1:abc",
    "127.0.0.1:1:2",
    "127.0.0.1:3000 ",
    "127.0.0.1:3000, evil.test:3000",
    null,
    undefined,
  ])("rejects %s", (host) => {
    expect(isLoopbackHost(host)).toBe(false);
  });
});

describe("CodeStore", () => {
  it("mints a urlsafe code with 5-minute ISO-8601 Z expiry and enforces single use", () => {
    let now = Date.UTC(2026, 11, 2, 12, 0, 0);
    const store = new CodeStore(() => now);
    const minted = store.mint();

    expect(minted.code).toMatch(/^[A-Za-z0-9_-]+$/);
    expect(minted.expiresAt).toBe(new Date(now + DEFAULT_CODE_TTL_MS).toISOString());
    expect(minted.expiresAt.endsWith("Z")).toBe(true);

    // Valid right before the 5-minute deadline.
    now += DEFAULT_CODE_TTL_MS - 1;
    expect(store.consume(minted.code)).toBe("ok");

    // Replaying the same code is rejected.
    expect(store.consume(minted.code)).toBe("used");
  });

  it("rejects an expired code using the injected clock without sleeping", () => {
    let now = Date.UTC(2026, 11, 2, 12, 0, 0);
    const store = new CodeStore(() => now);
    const minted = store.mint();

    now += DEFAULT_CODE_TTL_MS;
    expect(store.consume(minted.code)).toBe("expired");
  });

  it("rejects missing, unknown, and raw-session-token codes", () => {
    const store = new CodeStore(() => 1_700_000_000_000);
    expect(store.consume("")).toBe("missing");
    expect(store.consume("never-minted")).toBe("invalid");
    expect(store.consume("raw-launch-token", "raw-launch-token")).toBe("invalid");
  });
});

describe("session cookie helpers", () => {
  it("derives an instance-scoped cookie name and a value distinct from the launch token", () => {
    const nameA = sessionCookieName("launch-token-a");
    const nameB = sessionCookieName("launch-token-b");
    const valA = sessionCookieValue("launch-token-a");

    expect(nameA).toMatch(/^msryzen_sid_[a-f0-9]{12}$/);
    expect(nameA).not.toBe(nameB);
    expect(valA).not.toBe("launch-token-a");
    expect(valA).not.toBe(sessionCookieValue("launch-token-b"));
  });

  it("strips desktop session cookies while preserving unrelated cookies", () => {
    expect(stripSessionCookie("msryzen_sid_0123456789ab=secret")).toBeNull();
    expect(
      stripSessionCookie("demo_owner=abc; msryzen_sid_0123456789ab=secret; theme=light"),
    ).toBe("demo_owner=abc; theme=light");
    expect(stripSessionCookie("demo_owner=abc")).toBe("demo_owner=abc");
    expect(stripSessionCookie(null)).toBeNull();
  });
});
