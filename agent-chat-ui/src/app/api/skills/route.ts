// Proxy /api/skills → backend /api/skills. Like templates, the skills router
// keeps its own `/api/` prefix, which the catch-all proxy would strip.
import { NextResponse } from "next/server";

import { BACKEND_URL, backendAuthHeaders } from "@/lib/backend-url";

const BACKEND = BACKEND_URL;

export async function GET(req: Request) {
  const query = new URL(req.url).search;
  const r = await fetch(`${BACKEND}/api/skills${query}`, { headers: backendAuthHeaders(), cache: "no-store" });
  const text = await r.text();
  return new NextResponse(text, {
    status: r.status,
    headers: { "Content-Type": r.headers.get("Content-Type") ?? "application/json" },
  });
}
