// Proxy /api/skills/{name} → backend /api/skills/{name}. The catch-all proxy
// strips the `/api/` prefix, and the skills router keeps it — same reason
// `/api/templates/[id]` has its own file.
import { NextResponse } from "next/server";

import { BACKEND_URL, backendAuthHeaders } from "@/lib/backend-url";

const BACKEND = BACKEND_URL;

type Ctx = { params: Promise<{ name: string }> };

export async function GET(req: Request, ctx: Ctx) {
  const { name } = await ctx.params;
  const query = new URL(req.url).search;
  const r = await fetch(
    `${BACKEND}/api/skills/${encodeURIComponent(name)}${query}`,
    { headers: backendAuthHeaders(), cache: "no-store" },
  );
  const text = await r.text();
  return new NextResponse(text, {
    status: r.status,
    headers: { "Content-Type": r.headers.get("Content-Type") ?? "application/json" },
  });
}
