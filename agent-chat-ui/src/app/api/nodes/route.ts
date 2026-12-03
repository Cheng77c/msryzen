import { NextRequest, NextResponse } from "next/server";

import { BACKEND_URL, backendAuthHeaders } from "@/lib/backend-url";

const BACKEND = BACKEND_URL;

export const runtime = "nodejs";

export async function GET(request: NextRequest) {
  const nodeIds = request.nextUrl.searchParams.get("node_ids");
  if (!nodeIds) {
    return NextResponse.json({ nodes: [] }, { status: 400 });
  }

  const upstreamUrl = new URL("/nodes", BACKEND);
  upstreamUrl.searchParams.set("node_ids", nodeIds);

  try {
    const upstream = await fetch(upstreamUrl, { headers: backendAuthHeaders(), method: "GET", cache: "no-store" });
    const body = await upstream.text();
    return new NextResponse(body, {
      status: upstream.status,
      headers: { "content-type": upstream.headers.get("content-type") ?? "application/json" },
    });
  } catch {
    return NextResponse.json({ error: "failed to query backend nodes endpoint" }, { status: 502 });
  }
}
