/**
 * Proxy POST /api/threads/{thread_id}/data-roots → backend (register data directories).
 */
import { NextRequest, NextResponse } from "next/server";

import { BACKEND_URL, backendAuthHeaders } from "@/lib/backend-url";

const BACKEND = BACKEND_URL;

export const runtime = "nodejs";

export async function POST(
  req: NextRequest,
  { params }: { params: Promise<{ thread_id: string }> },
) {
  const { thread_id } = await params;
  try {
    const body = await req.text();
    const upstream = await fetch(
      `${BACKEND}/threads/${encodeURIComponent(thread_id)}/data-roots`,
      {
        method: "POST",
        body,
        headers: { ...backendAuthHeaders(), "content-type": req.headers.get("content-type") ?? "application/json" },
      },
    );
    const text = await upstream.text();
    return new NextResponse(text, {
      status: upstream.status,
      headers: {
        "content-type":
          upstream.headers.get("content-type") ?? "application/json",
      },
    });
  } catch (err) {
    return NextResponse.json(
      { error: err instanceof Error ? err.message : String(err) },
      { status: 502 },
    );
  }
}
