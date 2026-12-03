/**
 * Proxy GET / PATCH /api/threads/{thread_id} → backend /threads/{thread_id}.
 *
 * PATCH currently supports {panel_type} (dual-panel OQ-2 backend
 * persistence — replaces the localStorage placeholder in thread/index.tsx).
 */
import { NextRequest, NextResponse } from "next/server";

import { BACKEND_URL, backendAuthHeaders } from "@/lib/backend-url";

const BACKEND = BACKEND_URL;

export const runtime = "nodejs";

export async function GET(
  _req: NextRequest,
  { params }: { params: Promise<{ thread_id: string }> },
) {
  const { thread_id } = await params;
  try {
    const upstream = await fetch(
      `${BACKEND}/threads/${encodeURIComponent(thread_id)}`,
      { headers: backendAuthHeaders(), cache: "no-store" },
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

export async function PATCH(
  req: NextRequest,
  { params }: { params: Promise<{ thread_id: string }> },
) {
  const { thread_id } = await params;
  let body: unknown;
  try {
    body = await req.json();
  } catch {
    return NextResponse.json({ error: "invalid json body" }, { status: 400 });
  }
  try {
    const upstream = await fetch(
      `${BACKEND}/threads/${encodeURIComponent(thread_id)}`,
      {
        method: "PATCH",
        headers: { ...backendAuthHeaders(), "content-type": "application/json" },
        body: JSON.stringify(body),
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
