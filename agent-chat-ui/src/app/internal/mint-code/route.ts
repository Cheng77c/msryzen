import { NextResponse, type NextRequest } from "next/server";

import { DESKTOP_TOKEN_HEADER } from "@/lib/backend-url";
import {
  DEFAULT_CODE_TTL_MS,
  getSharedCodeStore,
  isLoopbackHost,
  MAX_CODE_TTL_MS,
  sameToken,
} from "@/lib/desktop-auth";

export const dynamic = "force-dynamic";

const NO_STORE_HEADERS = { "Cache-Control": "no-store" };

const parseTtlMs = async (req: NextRequest): Promise<{ ok: true; ttlMs: number } | { ok: false }> => {
  const raw = await req.text();
  if (!raw.trim()) return { ok: true, ttlMs: DEFAULT_CODE_TTL_MS };
  try {
    const parsed: unknown = JSON.parse(raw);
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return { ok: false };
    const ttlSeconds = (parsed as Record<string, unknown>).ttl_seconds;
    if (ttlSeconds === undefined) return { ok: true, ttlMs: DEFAULT_CODE_TTL_MS };
    if (typeof ttlSeconds !== "number" || !Number.isFinite(ttlSeconds) || ttlSeconds <= 0) {
      return { ok: false };
    }
    const ttlMs = ttlSeconds * 1000;
    if (ttlMs > MAX_CODE_TTL_MS) return { ok: false };
    return { ok: true, ttlMs };
  } catch {
    return { ok: false };
  }
};

export async function POST(req: NextRequest): Promise<NextResponse> {
  const expected = process.env.DESKTOP_TOKEN;
  if (!expected) {
    return NextResponse.json(
      { detail: "desktop auth is not enabled" },
      { status: 404, headers: NO_STORE_HEADERS },
    );
  }
  if (!isLoopbackHost(req.headers.get("host"))) {
    return NextResponse.json(
      { detail: "forbidden host" },
      { status: 403, headers: NO_STORE_HEADERS },
    );
  }
  const supplied = req.headers.get(DESKTOP_TOKEN_HEADER) ?? "";
  if (!sameToken(supplied, expected)) {
    return NextResponse.json(
      { detail: "missing or invalid desktop token" },
      { status: 401, headers: NO_STORE_HEADERS },
    );
  }
  const ttl = await parseTtlMs(req);
  if (!ttl.ok) {
    return NextResponse.json(
      { detail: "invalid ttl_seconds" },
      { status: 400, headers: NO_STORE_HEADERS },
    );
  }
  const { code, expiresAt } = getSharedCodeStore().mint(ttl.ttlMs);
  return NextResponse.json(
    { code, expires_at: expiresAt },
    { status: 200, headers: NO_STORE_HEADERS },
  );
}
