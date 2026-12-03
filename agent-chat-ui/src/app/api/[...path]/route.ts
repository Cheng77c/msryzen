// Catch-all proxy for every /api/* request that does NOT have a more
// specific route file under `src/app/api/`. Forwards to the langgraph dev
// backend on the same host.
//
// Why this exists: after Phase 1C added a dozen REST endpoints (drafts,
// runs, compare, suggest-params, batch ops …) the
// frontend's DraftClient targets `/api/drafts`, `/api/nodes/{id}/runs`
// etc., but the per-endpoint Next.js route files were never added. Rather
// than write ~14 individual passthroughs, we let Next's routing pick the
// specific routes first and fall back here for everything else.
//
// Rules that existing specific routes rely on (do NOT touch them):
//   /api/trees        — early-return `{trees:[]}` when no thread_id
//   /api/nodes        — list nodes + injects visualization metadata
//   /api/threads, /api/logs, /api/upload, /api/job-group, /api/list-dir,
//   /api/browse-default
//
// `/api/visualize` deliberately has NO route file of its own: this handler
// forwards it to the backend's POST /visualize. (The old
// `/api/prepare-visualization` passthrough went with the endpoint it proxied.)
//
// All of those get matched by their dedicated files first; only unknown
// paths hit this handler.

import { NextResponse } from "next/server";

// Force IPv4 for the SERVER-SIDE proxy fetch. Node/undici resolves "localhost"
// to ::1 (IPv6) first and waits for that attempt to fail before falling back to
// 127.0.0.1, adding ~0.2–2s PER request — which made canvas status/snapshot
// polling lag badly (node status "jumped to done" instead of updating live).
// The backend listens on IPv4, so target it directly. Only the proxy host is
// rewritten; the browser-facing NEXT_PUBLIC_API_URL (direct LangGraph
// streaming) is untouched.
import { BACKEND_URL, backendAuthHeaders, DESKTOP_TOKEN_HEADER } from "@/lib/backend-url";
import { stripSessionCookie } from "@/lib/desktop-auth";

const BACKEND = BACKEND_URL.replace("//localhost", "//127.0.0.1");

// Cookies the backend issues (the demo owner) must reach the browser, one header each.
function setCookieHeaders(res: Response): Array<[string, string]> {
  const cookies = res.headers.getSetCookie?.() ?? [];
  return cookies.map((value): [string, string] => ["Set-Cookie", value]);
}

function buildBackendUrl(req: Request, pathParts: string[]): string {
  const query = new URL(req.url).search;
  return `${BACKEND}/${pathParts.map(encodeURIComponent).join("/")}${query}`;
}

// Forwards headers while stripping hop-by-hop headers, client token overrides,
// and the desktop session cookie; injects server-side X-Topdown-Token.
function forwardedHeaders(req: Request): HeadersInit {
  const out: Record<string, string> = {};
  const tokenHeader = DESKTOP_TOKEN_HEADER.toLowerCase();
  req.headers.forEach((value, key) => {
    const k = key.toLowerCase();
    if (k === "host" || k === "connection" || k === "content-length" || k === tokenHeader) {
      return;
    }
    if (k === "cookie") {
      const cleaned = stripSessionCookie(value);
      if (cleaned) out[key] = cleaned;
      return;
    }
    out[key] = value;
  });
  return { ...out, ...backendAuthHeaders() };
}

async function proxy(
  req: Request,
  params: { path: string[] },
): Promise<Response> {
  const url = buildBackendUrl(req, params.path);

  const init: RequestInit = {
    method: req.method,
    headers: forwardedHeaders(req),
    cache: "no-store",
  };

  // Only forward body for methods that typically have one. Some dev
  // runtimes reject GET/HEAD with a body even when it's empty.
  if (!["GET", "HEAD"].includes(req.method)) {
    const bodyText = await req.text();
    if (bodyText) init.body = bodyText;
  }

  try {
    const res = await fetch(url, init);
    // A run's event stream must reach the browser as it is produced: reading
    // it to the end here would hold every token back until the run finishes
    // (deploy/REQUIREMENTS.md §5.5 — never buffer SSE in an application-layer
    // proxy). `Content-Location` carries the run id the stream client needs.
    if (res.body && (res.headers.get("Content-Type") ?? "").startsWith("text/event-stream")) {
      return new NextResponse(res.body, {
        status: res.status,
        headers: new Headers([
          ["Content-Type", "text/event-stream"],
          ["Cache-Control", "no-cache, no-transform"],
          ["X-Accel-Buffering", "no"],
          ...(res.headers.has("Content-Location")
            ? ([["Content-Location", res.headers.get("Content-Location")!]] as Array<[string, string]>)
            : []),
          ...setCookieHeaders(res),
        ]),
      });
    }
    // A 204 has no body, and the Response constructor refuses one even when
    // it is an empty string — which would land in the catch below as a 502
    // although the backend did exactly what was asked (DELETE a tool pack).
    const body = res.status === 204 ? null : await res.arrayBuffer();
    return new NextResponse(body, {
      status: res.status,
      headers: new Headers([
        ["Content-Type", res.headers.get("Content-Type") ?? "application/json"],
        ...(res.headers.has("Content-Location")
          ? ([["Content-Location", res.headers.get("Content-Location")!]] as Array<[string, string]>)
          : []),
        ...(res.headers.has("Content-Disposition")
          ? ([["Content-Disposition", res.headers.get("Content-Disposition")!]] as Array<[string, string]>)
          : []),
        ...(res.headers.has("X-Studio-Demo")
          ? ([["X-Studio-Demo", res.headers.get("X-Studio-Demo")!]] as Array<[string, string]>)
          : []),
        ...setCookieHeaders(res),
      ]),
    });
  } catch (err) {
    return NextResponse.json(
      {
        error: "proxy_upstream_unreachable",
        detail: err instanceof Error ? err.message : String(err),
      },
      { status: 502 },
    );
  }
}

// Next 15 route-handler context: `params` is a Promise and must be awaited.
type Ctx = { params: Promise<{ path: string[] }> };
const wrap = (req: Request, ctx: Ctx) =>
  ctx.params.then((p) => proxy(req, p));

export const GET = wrap;
export const POST = wrap;
export const PATCH = wrap;
export const PUT = wrap;
export const DELETE = wrap;
