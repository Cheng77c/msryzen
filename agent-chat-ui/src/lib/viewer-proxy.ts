import { NextResponse } from "next/server";

import { backendAuthHeaders, DESKTOP_TOKEN_HEADER } from "@/lib/backend-url";

const DEFAULT_VIEWER_URL = "http://127.0.0.1:7000";
const STRIPPED_REQ_HEADERS = new Set([
  "host",
  "connection",
  "content-length",
  "cookie",
  "accept-encoding",
  DESKTOP_TOKEN_HEADER.toLowerCase(),
]);
const FORWARDED_RES_HEADERS = [
  "content-type",
  "cache-control",
  "etag",
  "last-modified",
  "content-disposition",
];

/** Resolve the upstream viewer base URL at request time, forcing IPv4 loopback. */
export const viewerBaseUrl = (): string =>
  (process.env.VIEWER_TD_URL || DEFAULT_VIEWER_URL)
    .replace("//localhost", "//127.0.0.1")
    .replace(/\/+$/, "");

const buildViewerUrl = (req: Request, prefix: string, pathSegments?: string[]): string => {
  const base = viewerBaseUrl();
  const normalizedPrefix = prefix.replace(/\/+$/, "");
  const suffix =
    pathSegments && pathSegments.length > 0
      ? `/${pathSegments.map(encodeURIComponent).join("/")}`
      : "";
  const query = new URL(req.url).search;
  return `${base}${normalizedPrefix}${suffix}${query}`;
};

const viewerRequestHeaders = (req: Request): HeadersInit => {
  const out: Record<string, string> = {};
  req.headers.forEach((value, key) => {
    if (STRIPPED_REQ_HEADERS.has(key.toLowerCase())) return;
    out[key] = value;
  });
  return { ...out, ...backendAuthHeaders() };
};

const viewerResponseHeaders = (upstream: Response): Headers => {
  const out = new Headers();
  for (const name of FORWARDED_RES_HEADERS) {
    const val = upstream.headers.get(name);
    if (val !== null) out.set(name, val);
  }
  return out;
};

/**
 * Proxy a browser request to the local proteo-viewer service, injecting
 * X-Topdown-Token server-side and stripping browser cookies.
 */
export const proxyToViewer = async (
  req: Request,
  prefix: string,
  pathSegments?: string[],
): Promise<Response> => {
  const url = buildViewerUrl(req, prefix, pathSegments);
  const init: RequestInit = {
    method: req.method,
    headers: viewerRequestHeaders(req),
    cache: "no-store",
  };
  if (req.method !== "GET" && req.method !== "HEAD") {
    const body = await req.arrayBuffer();
    if (body.byteLength > 0) init.body = body;
  }
  try {
    const res = await fetch(url, init);
    const body = res.status === 204 || res.status === 304 ? null : await res.arrayBuffer();
    return new NextResponse(body, {
      status: res.status,
      headers: viewerResponseHeaders(res),
    });
  } catch (err) {
    return NextResponse.json(
      {
        error: "viewer_upstream_unreachable",
        detail: err instanceof Error ? err.message : String(err),
      },
      { status: 502 },
    );
  }
};
