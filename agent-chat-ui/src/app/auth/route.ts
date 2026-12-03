import { NextResponse, type NextRequest } from "next/server";

import {
  getSharedCodeStore,
  isLoopbackHost,
  sessionCookieName,
  sessionCookieValue,
  type CodeConsumeResult,
} from "@/lib/desktop-auth";

export const dynamic = "force-dynamic";

const SECURITY_HEADERS = {
  "Referrer-Policy": "no-referrer",
  "Cache-Control": "no-store",
};

const ERROR_DETAIL: Record<Exclude<CodeConsumeResult, "ok">, string> = {
  missing: "missing code",
  invalid: "invalid code",
  used: "code already used",
  expired: "code expired",
};

export async function GET(req: NextRequest): Promise<NextResponse> {
  const expected = process.env.DESKTOP_TOKEN;
  if (!expected) {
    return NextResponse.json(
      { detail: "desktop auth is not enabled" },
      { status: 404, headers: SECURITY_HEADERS },
    );
  }
  if (!isLoopbackHost(req.headers.get("host"))) {
    return NextResponse.json(
      { detail: "forbidden host" },
      { status: 403, headers: SECURITY_HEADERS },
    );
  }
  const code = req.nextUrl.searchParams.get("code") ?? "";
  const result = getSharedCodeStore().consume(code, expected);
  if (result !== "ok") {
    return NextResponse.json(
      { detail: ERROR_DETAIL[result] },
      { status: 401, headers: SECURITY_HEADERS },
    );
  }
  const res = new NextResponse(null, {
    status: 302,
    headers: { Location: "/", ...SECURITY_HEADERS },
  });
  res.cookies.set(sessionCookieName(expected), sessionCookieValue(expected), {
    httpOnly: true,
    sameSite: "strict",
    path: "/",
  });
  return res;
}
