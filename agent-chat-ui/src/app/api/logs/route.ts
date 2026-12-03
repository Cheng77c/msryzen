/**
 * Log polling proxy: forwards GET /api/logs?... to the Python backend /log-content
 * and passes its status and body through unchanged.
 *
 * There is deliberately no local-file fallback: the backend alone knows which
 * directories a log may be read from, so when it is unreachable this answers 503.
 */
import { NextRequest, NextResponse } from "next/server";

import { BACKEND_URL, backendAuthHeaders } from "@/lib/backend-url";

const BACKEND = BACKEND_URL;

export const runtime = "nodejs";

export async function GET(req: NextRequest) {
  const searchParams = req.nextUrl.searchParams;
  const outputDir = searchParams.get("output_dir");

  if (!outputDir) {
    return NextResponse.json(
      { lines: [], offset: 0, done: false },
      { status: 400 },
    );
  }

  const url = `${BACKEND}/log-content?${searchParams.toString()}`;

  try {
    const upstream = await fetch(url, { headers: backendAuthHeaders() });
    return new NextResponse(await upstream.text(), {
      status: upstream.status,
      headers: {
        "content-type": upstream.headers.get("content-type") ?? "application/json",
      },
    });
  } catch {
    return NextResponse.json({ error: "backend unreachable" }, { status: 503 });
  }
}
