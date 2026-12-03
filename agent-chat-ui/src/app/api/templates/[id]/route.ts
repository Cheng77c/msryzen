// Proxy /api/templates/{id} → backend /api/templates/{id}.
import { NextResponse } from "next/server";

import { BACKEND_URL, backendAuthHeaders } from "@/lib/backend-url";

const BACKEND = BACKEND_URL;

type Ctx = { params: Promise<{ id: string }> };

export async function GET(req: Request, ctx: Ctx) {
  const { id } = await ctx.params;
  const query = new URL(req.url).search;
  const r = await fetch(
    `${BACKEND}/api/templates/${encodeURIComponent(id)}${query}`,
    { headers: backendAuthHeaders(), cache: "no-store" },
  );
  const text = await r.text();
  return new NextResponse(text, {
    status: r.status,
    headers: { "Content-Type": r.headers.get("Content-Type") ?? "application/json" },
  });
}

// POST issues a canvas tab as this id (the body carries thread_id and scope);
// DELETE removes a user template and needs `?scope=` (and `thread_id` for the
// workspace scope), so the query string is forwarded. The catch-all proxy
// cannot serve these: it strips `/api/` and the templates router keeps it.
export async function POST(req: Request, ctx: Ctx) {
  const { id } = await ctx.params;
  const r = await fetch(`${BACKEND}/api/templates/${encodeURIComponent(id)}`, {
    method: "POST",
    headers: { ...backendAuthHeaders(), "content-type": "application/json" },
    body: await req.text(),
    cache: "no-store",
  });
  const text = await r.text();
  return new NextResponse(text, {
    status: r.status,
    headers: { "Content-Type": r.headers.get("Content-Type") ?? "application/json" },
  });
}

export async function DELETE(req: Request, ctx: Ctx) {
  const { id } = await ctx.params;
  const query = new URL(req.url).search;
  const r = await fetch(`${BACKEND}/api/templates/${encodeURIComponent(id)}${query}`, {
    headers: backendAuthHeaders(),
    method: "DELETE",
    cache: "no-store",
  });
  const text = await r.text();
  return new NextResponse(text, {
    status: r.status,
    headers: { "Content-Type": r.headers.get("Content-Type") ?? "application/json" },
  });
}
