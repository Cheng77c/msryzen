// Proxy /api/extensions/mcp-servers → backend /api/extensions/mcp-servers.
// Same reason as `/api/skills` and `/api/memory`: the extensions router keeps
// its own `/api/` prefix, which the catch-all proxy
// (`src/app/api/[...path]/route.ts`) strips — without this file the request
// would reach the backend as `/extensions/mcp-servers` and come back 404.
//
// The query string is forwarded verbatim, and that is load-bearing: `?probe=true`
// is the only thing in this API that connects to anything (see the module
// docstring of `topdown_agent/api/extensions.py`). Dropping it here would make
// the "test connections" button silently do nothing; adding it here would make
// every settings-page render start every configured server.
import { NextResponse } from "next/server";

import { BACKEND_URL, backendAuthHeaders } from "@/lib/backend-url";

const BACKEND = BACKEND_URL;

export async function GET(req: Request) {
  const query = new URL(req.url).search;
  const r = await fetch(`${BACKEND}/api/extensions/mcp-servers${query}`, {
    headers: backendAuthHeaders(),
    cache: "no-store",
  });
  const text = await r.text();
  return new NextResponse(text, {
    status: r.status,
    headers: {
      "Content-Type": r.headers.get("Content-Type") ?? "application/json",
    },
  });
}
