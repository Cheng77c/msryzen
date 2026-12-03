// Server-side API routes use the Compose network address. The public URL is
// still embedded separately for browser-side LangGraph streaming.
export const BACKEND_URL =
  process.env.TOPDOWN_BACKEND_URL ??
  process.env.NEXT_PUBLIC_API_URL ??
  "http://127.0.0.1:2024";

/**
 * Backend base URL for a request made FROM THE BROWSER.
 *
 * The chat stream already honours `?apiUrl=` (Stream.tsx / Thread.tsx read it
 * via useQueryState), so a single build can be pointed at different LangGraph
 * instances at runtime. Anything that read only the build-time
 * NEXT_PUBLIC_API_URL therefore talked to a DIFFERENT backend than the stream
 * — the chat worked while thread registration and the bottom-up panel queried
 * an unrelated server, which surfaced as "Thread not found" and an empty
 * canvas after a successful submit.
 *
 * Must be called per request, not captured in a module constant: the query
 * parameter is not known at import time.
 *
 * Returns "" when neither source is set, so callers can fall back to the
 * same-origin Next.js /api proxy.
 */
export function resolveBrowserApiBase(): string {
  const queryApiUrl =
    typeof window === "undefined"
      ? null
      : new URLSearchParams(window.location.search).get("apiUrl");
  return (queryApiUrl || process.env.NEXT_PUBLIC_API_URL || "").replace(
    /\/+$/,
    "",
  );
}

/**
 * Absolute API base URL for the LangGraph SDK and browser helpers.
 *
 * Uses an explicit URL, `?apiUrl=`, or `NEXT_PUBLIC_API_URL` when present;
 * otherwise falls back to `${window.location.origin}/api` in the browser so
 * single-origin deployments proxy through Next.js (the SDK requires an
 * absolute URL).
 */
export function resolveSdkApiUrl(explicit?: string | null): string {
  const configured = (explicit || resolveBrowserApiBase()).replace(/\/+$/, "");
  if (configured) return configured;
  if (typeof window !== "undefined" && window.location?.origin) {
    return `${window.location.origin}/api`;
  }
  return "";
}

/**
 * Header that carries the desktop shell's per-launch token
 * (docs/design/desktop-client.md §4.1). Same name the backend checks.
 */
export const DESKTOP_TOKEN_HEADER = "X-Topdown-Token";

/**
 * Headers every server-side fetch to the backend must carry.
 *
 * On the desktop build the backend refuses requests without the token. The
 * catch-all proxy forwards the browser's own header, but a route handler that
 * builds its own fetch does not — it spreads this in. Empty when DESKTOP_TOKEN
 * is unset (server deployments), so nothing changes there.
 */
export function backendAuthHeaders(): Record<string, string> {
  const token = process.env.DESKTOP_TOKEN;
  return token ? { [DESKTOP_TOKEN_HEADER]: token } : {};
}
