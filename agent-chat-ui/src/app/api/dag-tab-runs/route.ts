import { NextRequest, NextResponse } from "next/server";

import { BACKEND_URL, backendAuthHeaders } from "@/lib/backend-url";

const BACKEND = BACKEND_URL;

export const runtime = "nodejs";

/** BFF passthrough to the backend per-tab run history (dag_tab_runs).
 *  Lets the bottom-up canvas discover the latest job_group for a tab — including
 *  runs the agent submitted via submit_dag — so it can render live status. */
export async function GET(request: NextRequest) {
  const sp = request.nextUrl.searchParams;
  const threadId = sp.get("thread_id");
  const tabId = sp.get("tab_id");
  if (!threadId || !tabId) {
    return NextResponse.json(
      { error: "thread_id and tab_id are required" },
      { status: 400 },
    );
  }

  const upstreamUrl = new URL("/dag-tab-runs", BACKEND);
  upstreamUrl.searchParams.set("thread_id", threadId);
  upstreamUrl.searchParams.set("tab_id", tabId);
  upstreamUrl.searchParams.set("panel", sp.get("panel") ?? "bottom-up");

  try {
    const upstream = await fetch(upstreamUrl, { headers: backendAuthHeaders(), method: "GET", cache: "no-store" });
    const body = await upstream.text();
    return new NextResponse(body, {
      status: upstream.status,
      headers: {
        "content-type": upstream.headers.get("content-type") ?? "application/json",
      },
    });
  } catch {
    return NextResponse.json(
      { error: "failed to query backend dag-tab-runs endpoint" },
      { status: 502 },
    );
  }
}
