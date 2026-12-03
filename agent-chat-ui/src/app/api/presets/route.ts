// Proxy GET/POST /api/presets -> backend /api/presets. The catch-all proxy strips the
// /api/ prefix, while the presets router keeps it (as the templates and memory routers do).
import { NextResponse } from "next/server";

import { BACKEND_URL, backendAuthHeaders } from "@/lib/backend-url";

const forward = async (req: Request, method: "GET" | "POST") => {
  const query = new URL(req.url).search;
  const headers: Record<string, string> = { ...backendAuthHeaders() };
  const init: RequestInit = { method, headers, cache: "no-store" };
  if (method === "POST") {
    headers["Content-Type"] = "application/json";
    init.body = await req.text();
  }
  const r = await fetch(`${BACKEND_URL}/api/presets${query}`, init);
  const text = await r.text();
  return new NextResponse(text, {
    status: r.status,
    headers: { "Content-Type": r.headers.get("Content-Type") ?? "application/json" },
  });
};

export async function GET(req: Request) {
  return forward(req, "GET");
}

export async function POST(req: Request) {
  return forward(req, "POST");
}
