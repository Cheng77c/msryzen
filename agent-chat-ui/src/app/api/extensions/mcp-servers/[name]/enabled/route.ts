// Proxy PUT /api/extensions/mcp-servers/{name}/enabled → the same path on the
// backend. The catch-all proxy strips the `/api/` prefix and the extensions
// router keeps it — same reason `/api/skills/[name]` has its own file.
//
// The backend's status codes carry the reason (404 unknown server, 400 a
// malformed file it refuses to repair), so they are passed through unchanged:
// the settings page shows the switch failing rather than a switch that appears
// to have worked.
import { NextResponse } from "next/server";

import { BACKEND_URL, backendAuthHeaders } from "@/lib/backend-url";

const BACKEND = BACKEND_URL;

type Ctx = { params: Promise<{ name: string }> };

export async function PUT(req: Request, ctx: Ctx) {
  const { name } = await ctx.params;
  const body = await req.text();
  const r = await fetch(
    `${BACKEND}/api/extensions/mcp-servers/${encodeURIComponent(name)}/enabled`,
    {
      method: "PUT",
      headers: { ...backendAuthHeaders(), "Content-Type": "application/json" },
      body,
      cache: "no-store",
    },
  );
  const text = await r.text();
  return new NextResponse(text, {
    status: r.status,
    headers: {
      "Content-Type": r.headers.get("Content-Type") ?? "application/json",
    },
  });
}
