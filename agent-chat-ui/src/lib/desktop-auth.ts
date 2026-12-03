import { createHash, createHmac, randomBytes, timingSafeEqual } from "node:crypto";

export const DEFAULT_CODE_TTL_MS = 5 * 60 * 1000;
export const MAX_CODE_TTL_MS = DEFAULT_CODE_TTL_MS;
export const SESSION_COOKIE_PREFIX = "msryzen_sid_";

const MAX_STORE_ENTRIES = 1024;
const GLOBAL_STORE_KEY = Symbol.for("msryzen.desktopAuth.codeStore");

/**
 * Return true only for literal 127.0.0.1 with an optional valid TCP port.
 * Any other hostname (localhost, DNS names, IPv6, empty, whitespace) returns false.
 */
export const isLoopbackHost = (host: string | null | undefined): boolean => {
  if (!host || /\s/.test(host)) return false;
  const colonIdx = host.lastIndexOf(":");
  if (colonIdx !== -1) {
    const hostname = host.slice(0, colonIdx);
    const portStr = host.slice(colonIdx + 1);
    if (!/^\d+$/.test(portStr)) return false;
    const port = Number(portStr);
    if (port < 1 || port > 65535) return false;
    return hostname === "127.0.0.1";
  }
  return host === "127.0.0.1";
};

/** Constant-time string comparison via SHA-256 digests so length never leaks. */
export const sameToken = (supplied: string, expected: string): boolean => {
  const a = createHash("sha256").update(supplied).digest();
  const b = createHash("sha256").update(expected).digest();
  return timingSafeEqual(a, b);
};

/**
 * Derive a per-instance session cookie name from the launch token.
 * Deterministic within one server launch so middleware and route chunks agree.
 */
export const sessionCookieName = (token: string): string => {
  const id = createHmac("sha256", token)
    .update("msryzen-cookie-instance-id")
    .digest("hex")
    .slice(0, 12);
  return `${SESSION_COOKIE_PREFIX}${id}`;
};

/**
 * Derive the session cookie secret from the launch token so the raw header token
 * never enters the browser cookie jar and a cookie value cannot pass header-only gates.
 */
export const sessionCookieValue = (token: string): string =>
  createHmac("sha256", token).update("msryzen-session-cookie").digest("hex");

/**
 * Remove any MSRyzen desktop session cookie from a Cookie header while keeping
 * unrelated cookies (such as demo_owner) intact. Returns null when nothing remains.
 */
export const stripSessionCookie = (cookieHeader: string | null | undefined): string | null => {
  if (!cookieHeader) return null;
  const kept = cookieHeader
    .split(";")
    .map((part) => part.trim())
    .filter((part) => {
      if (!part) return false;
      const eq = part.indexOf("=");
      const name = (eq === -1 ? part : part.slice(0, eq)).trim().toLowerCase();
      return !name.startsWith(SESSION_COOKIE_PREFIX);
    });
  return kept.length > 0 ? kept.join("; ") : null;
};

export type CodeConsumeResult = "ok" | "missing" | "invalid" | "used" | "expired";

export interface MintedCode {
  code: string;
  expiresAt: string;
}

interface CodeEntry {
  expiresAtMs: number;
  used: boolean;
}

/**
 * Process-local store for single-use login codes with an injectable clock.
 */
export class CodeStore {
  private readonly entries = new Map<string, CodeEntry>();

  constructor(private readonly now: () => number = () => Date.now()) {}

  private prune(currentMs: number): void {
    for (const [code, entry] of this.entries) {
      if (currentMs >= entry.expiresAtMs) {
        this.entries.delete(code);
      }
    }
    while (this.entries.size >= MAX_STORE_ENTRIES) {
      const oldestKey = this.entries.keys().next().value;
      if (oldestKey === undefined) break;
      this.entries.delete(oldestKey);
    }
  }

  mint(ttlMs: number = DEFAULT_CODE_TTL_MS): MintedCode {
    const currentMs = this.now();
    this.prune(currentMs);
    const boundedTtl = Math.min(Math.max(1, ttlMs), MAX_CODE_TTL_MS);
    const code = randomBytes(24).toString("base64url");
    const expiresAtMs = currentMs + boundedTtl;
    this.entries.set(code, { expiresAtMs, used: false });
    return { code, expiresAt: new Date(expiresAtMs).toISOString() };
  }

  consume(code: string, forbiddenToken?: string): CodeConsumeResult {
    if (!code) return "missing";
    if (forbiddenToken && sameToken(code, forbiddenToken)) return "invalid";
    const currentMs = this.now();
    const entry = this.entries.get(code);
    if (!entry) return "invalid";
    if (entry.used) return "used";
    if (currentMs >= entry.expiresAtMs) {
      this.entries.delete(code);
      return "expired";
    }
    entry.used = true;
    return "ok";
  }

  clear(): void {
    this.entries.clear();
  }
}

/**
 * Return the process-wide CodeStore shared across Next.js route chunks.
 */
export const getSharedCodeStore = (): CodeStore => {
  const g = globalThis as Record<symbol, CodeStore | undefined>;
  if (!g[GLOBAL_STORE_KEY]) {
    g[GLOBAL_STORE_KEY] = new CodeStore();
  }
  return g[GLOBAL_STORE_KEY];
};
