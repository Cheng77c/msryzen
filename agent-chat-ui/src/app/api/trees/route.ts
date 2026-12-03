import { NextResponse } from "next/server";

import { BACKEND_URL, backendAuthHeaders } from "@/lib/backend-url";

const BACKEND = BACKEND_URL;

export async function GET(req: Request) {
  const { searchParams } = new URL(req.url);
  const threadId = searchParams.get("thread_id") ?? "";
  const rootIds = searchParams.get("root_ids") ?? "";
  const panel = searchParams.get("panel") ?? "";

  if (!threadId && !rootIds) {
    return NextResponse.json({ trees: [] });
  }

  try {
    const params = new URLSearchParams();
    if (threadId) params.set("thread_id", threadId);
    if (rootIds) params.set("root_ids", rootIds);
    if (panel) params.set("panel", panel);

    const res = await fetch(`${BACKEND}/trees?${params.toString()}`, {
      headers: backendAuthHeaders(),
      cache: "no-store",
    });
    if (!res.ok) {
      return NextResponse.json({ trees: [] }, { status: res.status });
    }
    return NextResponse.json(await res.json());
  } catch {
    return NextResponse.json({ trees: [] }, { status: 502 });
  }
}
