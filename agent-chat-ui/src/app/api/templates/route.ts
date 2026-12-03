// Proxy /api/templates → backend /api/templates (templates router is the
// only FastAPI router that keeps its own `/api/` prefix; the catch-all
// proxy strips `/api/` and would otherwise route to backend `/templates`
// which is 404). `thread_id` and `scope` ride in the query string.
import { NextResponse } from "next/server";

import { BACKEND_URL, backendAuthHeaders } from "@/lib/backend-url";

const BACKEND = BACKEND_URL;

export async function GET(req: Request) {
  const query = new URL(req.url).search;
  const r = await fetch(`${BACKEND}/api/templates${query}`, { headers: backendAuthHeaders(), cache: "no-store" });
  const text = await r.text();
  return new NextResponse(text, {
    status: r.status,
    headers: { "Content-Type": r.headers.get("Content-Type") ?? "application/json" },
  });
}
