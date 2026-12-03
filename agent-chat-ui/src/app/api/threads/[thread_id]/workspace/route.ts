/**
 * Proxy workspace selection and demo workspace creation to the backend.
 */
import { NextRequest, NextResponse } from "next/server";

import { BACKEND_URL, backendAuthHeaders } from "@/lib/backend-url";

const BACKEND = BACKEND_URL;

export const runtime = "nodejs";

async function forward(
  req: NextRequest,
  { params }: { params: Promise<{ thread_id: string }> },
) {
  const { thread_id } = await params;
  try {
    const body = await req.text();
    const upstream = await fetch(
      `${BACKEND}/threads/${encodeURIComponent(thread_id)}/workspace`,
      {
        method: req.method,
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

export const PUT = forward;
export const POST = forward;
