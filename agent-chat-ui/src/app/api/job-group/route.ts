import { NextRequest, NextResponse } from "next/server";

import { BACKEND_URL, backendAuthHeaders } from "@/lib/backend-url";

const BACKEND = BACKEND_URL;

export const runtime = "nodejs";

export async function GET(request: NextRequest) {
  const jobGroupId = request.nextUrl.searchParams.get("job_group_id");
  if (!jobGroupId) {
    return NextResponse.json(
      { error: "job_group_id is required" },
      { status: 400 },
    );
  }

  const upstreamUrl = new URL("/job-group", BACKEND);
  upstreamUrl.searchParams.set("job_group_id", jobGroupId);

  try {
    const upstream = await fetch(upstreamUrl, {
      headers: backendAuthHeaders(),
      method: "GET",
      cache: "no-store",
    });

    const body = await upstream.text();
    return new NextResponse(body, {
      status: upstream.status,
      headers: {
        "content-type": upstream.headers.get("content-type") ?? "application/json",
      },
    });
  } catch {
    return NextResponse.json(
      { error: "failed to query backend job-group endpoint" },
      { status: 502 },
    );
  }
}
