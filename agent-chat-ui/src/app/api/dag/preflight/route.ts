/** POST /api/dag/preflight — proxy semantic validation + execution plan. */
import { NextResponse } from "next/server";

import { BACKEND_URL, backendAuthHeaders } from "@/lib/backend-url";

const BACKEND = BACKEND_URL;

export async function POST(req: Request) {
  let body: unknown;
  try {
    body = await req.json();
  } catch {
    return NextResponse.json(
      { valid: false, errors: [{ message: "bad json" }] },
      { status: 400 },
    );
  }
  try {
    const upstream = await fetch(`${BACKEND}/dag/preflight`, {
      method: "POST",
      headers: { ...backendAuthHeaders(), "content-type": "application/json" },
      body: JSON.stringify(body),
    });
    const text = await upstream.text();
    return new NextResponse(text, {
      status: upstream.status,
      headers: {
        "content-type":
          upstream.headers.get("content-type") ?? "application/json",
      },
    });
  } catch (error) {
    return NextResponse.json(
      {
        valid: false,
        errors: [
          {
            severity: "error",
            code: "PREFLIGHT_UNAVAILABLE",
            field: "$network",
            message: error instanceof Error ? error.message : String(error),
          },
        ],
        warnings: [],
        execution_plan: {
          requires_confirmation: false,
          implicit_dependencies: [],
        },
      },
      { status: 502 },
    );
  }
}
