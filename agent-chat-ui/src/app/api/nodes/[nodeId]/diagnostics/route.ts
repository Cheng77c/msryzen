// Same-origin passthrough for the diagnostics export. The catch-all proxy reads
// every answer as text and keeps only Content-Type, which would corrupt a zip
// and drop its file name, so this route streams the bytes and the two headers.
import { NextResponse } from "next/server";

import { BACKEND_URL, backendAuthHeaders, DESKTOP_TOKEN_HEADER } from "@/lib/backend-url";

export const runtime = "nodejs";

const PASSED = ["content-type", "content-disposition", "x-diag-omitted"];

type Ctx = { params: Promise<{ nodeId: string }> };

export async function POST(request: Request, ctx: Ctx) {
  const { nodeId } = await ctx.params;
  const headers: Record<string, string> = { ...backendAuthHeaders() };
  const token = request.headers.get(DESKTOP_TOKEN_HEADER);
  if (token) headers[DESKTOP_TOKEN_HEADER] = token;
  try {
    const upstream = await fetch(
      `${BACKEND_URL.replace("//localhost", "//127.0.0.1")}/nodes/${encodeURIComponent(nodeId)}/diagnostics`,
      { method: "POST", headers, cache: "no-store", signal: request.signal },
    );
    const out = new Headers();
    for (const name of PASSED) {
      const value = upstream.headers.get(name);
      if (value) out.set(name, value);
    }
    return new NextResponse(upstream.body, { status: upstream.status, headers: out });
  } catch {
    return NextResponse.json({ error: "proxy_upstream_unreachable" }, { status: 502 });
  }
}
