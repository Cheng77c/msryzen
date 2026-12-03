// Proxy PATCH/DELETE /api/presets/{scope}/{id} -> backend /api/presets/{scope}/{id}.
// The scope is part of the address: the same id may exist in both scopes.
import { NextResponse } from "next/server";

import { BACKEND_URL, backendAuthHeaders } from "@/lib/backend-url";

type Ctx = { params: Promise<{ scope: string; id: string }> };

const forward = async (req: Request, ctx: Ctx, method: "PATCH" | "DELETE") => {
  const { scope, id } = await ctx.params;
  const query = new URL(req.url).search;
  const headers: Record<string, string> = { ...backendAuthHeaders() };
  const init: RequestInit = { method, headers, cache: "no-store" };
  if (method === "PATCH") {
    headers["Content-Type"] = "application/json";
    init.body = await req.text();
  }
  const r = await fetch(
    `${BACKEND_URL}/api/presets/${encodeURIComponent(scope)}/${encodeURIComponent(id)}${query}`,
    init,
  );
  const text = await r.text();
  return new NextResponse(text, {
    status: r.status,
    headers: { "Content-Type": r.headers.get("Content-Type") ?? "application/json" },
  });
};

export async function PATCH(req: Request, ctx: Ctx) {
  return forward(req, ctx, "PATCH");
}

export async function DELETE(req: Request, ctx: Ctx) {
  return forward(req, ctx, "DELETE");
}
