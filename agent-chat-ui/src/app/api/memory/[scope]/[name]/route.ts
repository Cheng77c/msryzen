// Proxy GET/POST/PUT/DELETE /api/memory/{scope}/{name} -> backend /api/memory/{scope}/{name}.
// The catch-all proxy strips the /api/ prefix, while the memory router keeps it.
import { NextResponse } from "next/server";

import { BACKEND_URL, backendAuthHeaders } from "@/lib/backend-url";

type Ctx = { params: Promise<{ scope: string; name: string }> };

const forward = async (req: Request, ctx: Ctx, method: "GET" | "POST" | "PUT" | "DELETE") => {
  const { scope, name } = await ctx.params;
  const query = new URL(req.url).search;
  const url = `${BACKEND_URL}/api/memory/${encodeURIComponent(scope)}/${encodeURIComponent(name)}${query}`;
  const headers: Record<string, string> = { ...backendAuthHeaders() };
  const init: RequestInit = { method, headers, cache: "no-store" };
  if (method === "POST" || method === "PUT") {
    headers["Content-Type"] = "application/json";
    init.body = await req.text();
  }
  const r = await fetch(url, init);
  const text = await r.text();
  return new NextResponse(text, {
    status: r.status,
    headers: { "Content-Type": r.headers.get("Content-Type") ?? "application/json" },
  });
};

export async function GET(req: Request, ctx: Ctx) {
  return forward(req, ctx, "GET");
}

export async function POST(req: Request, ctx: Ctx) {
  return forward(req, ctx, "POST");
}

export async function PUT(req: Request, ctx: Ctx) {
  return forward(req, ctx, "PUT");
}

export async function DELETE(req: Request, ctx: Ctx) {
  return forward(req, ctx, "DELETE");
}
