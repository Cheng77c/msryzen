/**
 * Dual-panel canvas draft snapshot proxy (dual_panel_design §3.3).
 *
 * GET    /api/dag-snapshots?thread_id=...&panel=...    → restore
 * POST   /api/dag-snapshots                            → upsert
 * DELETE /api/dag-snapshots?thread_id=...&panel=...    → clear
 */
import { NextResponse } from "next/server";

import { BACKEND_URL, backendAuthHeaders } from "@/lib/backend-url";

const BACKEND = BACKEND_URL;

export async function GET(req: Request) {
  const { searchParams } = new URL(req.url);
  const threadId = searchParams.get("thread_id") ?? "";
  const panel = searchParams.get("panel") ?? "";
  const schema = searchParams.get("schema") ?? "";
  if (!threadId || !panel) {
    return NextResponse.json({ snapshot: null }, { status: 400 });
  }
  try {
    const schemaQs = schema ? `&schema=${encodeURIComponent(schema)}` : "";
    const res = await fetch(
      `${BACKEND}/dag-snapshots?thread_id=${encodeURIComponent(
        threadId,
      )}&panel=${encodeURIComponent(panel)}${schemaQs}`,
      { headers: backendAuthHeaders(), cache: "no-store" },
    );
    if (!res.ok) {
      return NextResponse.json({ snapshot: null }, { status: res.status });
    }
    return NextResponse.json(await res.json());
  } catch {
    return NextResponse.json({ snapshot: null }, { status: 502 });
  }
}

export async function POST(req: Request) {
  let body: unknown;
  try {
    body = await req.json();
  } catch {
    return NextResponse.json({ ok: false, error: "bad json" }, { status: 400 });
  }
  try {
    const res = await fetch(`${BACKEND}/dag-snapshots`, {
      method: "POST",
      headers: { ...backendAuthHeaders(), "content-type": "application/json" },
      body: JSON.stringify(body),
    });
    return NextResponse.json(await res.json(), { status: res.status });
  } catch {
    return NextResponse.json({ ok: false }, { status: 502 });
  }
}

export async function DELETE(req: Request) {
  const { searchParams } = new URL(req.url);
  const threadId = searchParams.get("thread_id") ?? "";
  const panel = searchParams.get("panel") ?? "";
  if (!threadId || !panel) {
    return NextResponse.json({ ok: false }, { status: 400 });
  }
  try {
    const res = await fetch(
      `${BACKEND}/dag-snapshots?thread_id=${encodeURIComponent(
        threadId,
      )}&panel=${encodeURIComponent(panel)}`,
      { headers: backendAuthHeaders(), method: "DELETE" },
    );
    return NextResponse.json(await res.json(), { status: res.status });
  } catch {
    return NextResponse.json({ ok: false }, { status: 502 });
  }
}
