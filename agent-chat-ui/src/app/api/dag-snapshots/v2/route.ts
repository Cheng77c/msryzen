/**
 * v2 multi-tab draft snapshot proxy.
 *
 * POST /api/dag-snapshots/v2 → lossless v2 write (tabs + active_tab_id).
 * Backs `saveV2Snapshot` in @/lib/tabbed-draft-sync.
 */
import { NextResponse } from "next/server";

import { BACKEND_URL, backendAuthHeaders } from "@/lib/backend-url";

const BACKEND = BACKEND_URL;

export async function POST(req: Request) {
  let body: unknown;
  try {
    body = await req.json();
  } catch {
    return NextResponse.json({ ok: false, error: "bad json" }, { status: 400 });
  }
  try {
    const res = await fetch(`${BACKEND}/dag-snapshots/v2`, {
      method: "POST",
      headers: { ...backendAuthHeaders(), "content-type": "application/json" },
      body: JSON.stringify(body),
    });
    return NextResponse.json(await res.json(), { status: res.status });
  } catch {
    return NextResponse.json({ ok: false }, { status: 502 });
  }
}
