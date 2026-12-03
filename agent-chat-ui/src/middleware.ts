// Desktop local token, session cookie, and Host gate (docs/design/linux-release.md §7.3).
//
// When DESKTOP_TOKEN is set:
// - Every matched request must carry a literal 127.0.0.1[:port] Host header (else 403).
// - /auth is exempt from token/cookie auth so the browser can exchange a one-time code.
// - /internal/mint-code is header-only (X-Topdown-Token); session cookies are rejected.
// - All other routes accept either X-Topdown-Token (Electron / launcher) or the HttpOnly
//   session cookie minted by /auth, and strip the session cookie before route handlers run.
//
// DESKTOP_TOKEN unset (server deployments): every request passes untouched.
import { NextResponse, type NextRequest } from "next/server";

import { DESKTOP_TOKEN_HEADER } from "@/lib/backend-url";
import {
  isLoopbackHost,
  sameToken,
  sessionCookieName,
  sessionCookieValue,
  stripSessionCookie,
} from "@/lib/desktop-auth";

const passStrippingSessionCookie = (req: NextRequest): NextResponse => {
  const rawCookie = req.headers.get("cookie");
  if (!rawCookie) return NextResponse.next();
  const cleaned = stripSessionCookie(rawCookie);
  if (cleaned === rawCookie) return NextResponse.next();
  const headers = new Headers(req.headers);
  if (cleaned) {
    headers.set("cookie", cleaned);
  } else {
    headers.delete("cookie");
  }
  return NextResponse.next({ request: { headers } });
};

export function middleware(req: NextRequest): NextResponse {
  const expected = process.env.DESKTOP_TOKEN;
  if (!expected) return NextResponse.next();

  if (!isLoopbackHost(req.headers.get("host"))) {
    return NextResponse.json({ detail: "forbidden host" }, { status: 403 });
  }

  const pathname = req.nextUrl.pathname;
  if (pathname === "/auth") {
    return NextResponse.next();
  }

  const headerValid = sameToken(req.headers.get(DESKTOP_TOKEN_HEADER) ?? "", expected);
  if (pathname === "/internal/mint-code") {
    if (headerValid) return NextResponse.next();
    return NextResponse.json({ detail: "missing or invalid desktop token" }, { status: 401 });
  }

  const cookieVal = req.cookies.get(sessionCookieName(expected))?.value ?? "";
  const cookieValid = cookieVal.length > 0 && sameToken(cookieVal, sessionCookieValue(expected));
  if (headerValid || cookieValid) {
    return passStrippingSessionCookie(req);
  }

  return NextResponse.json(
    { detail: "missing or invalid desktop token" },
    { status: 401 },
  );
}

export const config = {
  // Node runtime: DESKTOP_TOKEN is chosen per launch, so it must be read from
  // the live process environment, and node:crypto gives a timing-safe compare.
  runtime: "nodejs",
  matcher: ["/((?!_next/static|_next/image|favicon.ico).*)"],
};
