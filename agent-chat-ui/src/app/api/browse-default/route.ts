/**
 * Proxy GET /api/browse-default → backend /browse-default.
 * Returns the path the file tree should open at by default.
 */
import { NextRequest, NextResponse } from "next/server";

import { BACKEND_URL, backendAuthHeaders } from "@/lib/backend-url";

const BACKEND = BACKEND_URL;

export const runtime = "nodejs";

export async function GET(_req: NextRequest) {
  try {
    const upstream = await fetch(`${BACKEND}/browse-default`, { headers: backendAuthHeaders(), cache: "no-store" });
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
