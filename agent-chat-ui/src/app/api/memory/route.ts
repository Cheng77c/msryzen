// Proxy /api/memory → backend /api/memory. Same reason as `/api/skills`: the
// memory router keeps its own `/api/` prefix, which the catch-all proxy
// (`src/app/api/[...path]/route.ts`) strips — without this file the request
// would reach the backend as `/memory` and come back 404.
import { NextResponse } from "next/server";

import { BACKEND_URL, backendAuthHeaders } from "@/lib/backend-url";

const BACKEND = BACKEND_URL;

export async function GET(req: Request) {
  const query = new URL(req.url).search;
  const r = await fetch(`${BACKEND}/api/memory${query}`, { headers: backendAuthHeaders(), cache: "no-store" });
  const text = await r.text();
  return new NextResponse(text, {
    status: r.status,
    headers: { "Content-Type": r.headers.get("Content-Type") ?? "application/json" },
  });
}
