import { apiError } from "@/lib/api-error";
/**
 * Output preview client (#9 of dual-panel deferreds).
 *
 * BU panel Inspector "Output" tab calls this to render one page of a
 * tool's output file. The backend bounds reads (256KB / 500 lines per page) and
 * enforces that ``path`` ∈ node.output_files.
 *
 * Paging (phase 4, design §4.3): ``offset`` counts data rows (a table's header
 * is not counted and comes back on every page). ``truncated_bytes`` means THIS
 * page was cut at the byte cap, not that the file is large; ``next_offset`` then
 * points just past the last row actually returned. ``rows_total`` is null when
 * the file is too large to count.
 */

/** Total time allowed for one request; past it the page reports a timeout. */
export const REQUEST_TIMEOUT_MS = 15_000;

export type OutputPreview =
  | {
      ok: true;
      path: string;
      size_bytes: number;
      preview: string;
      truncated_bytes: boolean;
      lines_returned: number;
      offset?: number;
      next_offset?: number | null;
      rows_total?: number | null;
      rows_total_complete?: boolean;
      header_row?: string | null;
    }
  | { ok: false; error: string; path: string; kind?: FetchErrorKind; status?: number };

/** The viewers one product declares (`GET /node-artifacts`). */
export type ArtifactViewer = { id: string; available: boolean; reason?: string | null };
export type NodeArtifact = {
  path: string;
  type: string | null;
  size?: number | null;
  kind?: string;
  viewers: ArtifactViewer[];
};
export type NodeArtifacts = {
  node_id: string;
  origin_node_id: string | null;
  via: string;
  recipe_available?: boolean;
  recipe_name?: string | null;
  recipe_candidates?: { recipe_id: string; name?: string; version?: number }[];
  adapt_available?: boolean;
  artifacts: NodeArtifact[];
};

/** Why a request failed. `timeout` is only the time limit; a dropped
 *  connection is `network`; a body that is not the JSON we expect is `format`;
 *  a non-2xx answer is `http` (the backend's own reason, when it gave one, is
 *  in `error`). */
export type FetchErrorKind = "timeout" | "network" | "format" | "http";

export type Limited =
  | { ok: true; body: unknown }
  | { ok: false; kind: FetchErrorKind; status?: number; body?: unknown };

/** One GET answered as JSON, the whole of it (headers AND body) inside one time
 *  limit that also honours the caller's abort. A caller abort rejects, so the
 *  caller can drop the answer; everything else comes back classified. */
export async function getJson(
  url: string,
  signal: AbortSignal | undefined,
  timeoutMs: number,
): Promise<Limited> {
  const ctl = new AbortController();
  let timedOut = false;
  const timer = setTimeout(() => {
    timedOut = true;
    ctl.abort();
  }, timeoutMs);
  const relay = () => ctl.abort();
  if (signal?.aborted) ctl.abort();
  signal?.addEventListener("abort", relay);
  try {
    const r = await fetch(url, { cache: "no-store", signal: ctl.signal });
    let body: unknown;
    let parsed = true;
    try {
      body = await r.json();
    } catch (e) {
      if (ctl.signal.aborted) throw e;
      parsed = false;
    }
    if (!r.ok) return { ok: false, kind: "http", status: r.status, body: parsed ? body : undefined };
    if (!parsed) return { ok: false, kind: "format" };
    return { ok: true, body };
  } catch (e) {
    if (signal?.aborted) throw e; // superseded: the caller drops the answer
    return { ok: false, kind: timedOut ? "timeout" : "network" };
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener("abort", relay);
  }
}

export async function fetchNodeOutputPreview(
  nodeId: string,
  path: string,
  lines = 100,
  opts: { offset?: number; signal?: AbortSignal; timeoutMs?: number } = {},
): Promise<OutputPreview> {
  const params = new URLSearchParams({
    node_id: nodeId,
    path,
    lines: String(lines),
  });
  if (opts.offset) params.set("offset", String(opts.offset));
  const r = await getJson(
    `/api/node-output?${params.toString()}`,
    opts.signal,
    opts.timeoutMs ?? REQUEST_TIMEOUT_MS,
  );
  if (r.ok) {
    const b = r.body as { ok?: unknown } | null;
    if (b && typeof b === "object" && "ok" in b) return b as OutputPreview;
    return { ok: false, error: "", path, kind: "format" };
  }
  // The backend's refusal bodies carry a reason; it rides along as `error`.
  return {
    ok: false,
    path,
    kind: r.kind,
    status: r.status,
    error: apiError(r.body, r.status ? `HTTP ${r.status}` : ""),
  };
}

/** The declaration, or why it could not be had (so the caller can offer a retry). */
export type NodeArtifactsResult =
  | { ok: true; data: NodeArtifacts }
  | { ok: false; kind: FetchErrorKind };

export async function fetchNodeArtifacts(
  nodeId: string,
  opts: { signal?: AbortSignal; timeoutMs?: number } = {},
): Promise<NodeArtifactsResult> {
  const r = await getJson(
    `/api/node-artifacts?${new URLSearchParams({ node_id: nodeId }).toString()}`,
    opts.signal,
    opts.timeoutMs ?? REQUEST_TIMEOUT_MS,
  );
  if (!r.ok) return { ok: false, kind: r.kind };
  const body = r.body as NodeArtifacts | null;
  return Array.isArray(body?.artifacts)
    ? { ok: true, data: body as NodeArtifacts }
    : { ok: false, kind: "format" };
}

/** The offset of the next page, or null. A `next_offset` that does not move
 *  past the current page would loop forever, so it counts as "no next page". */
export function nextPageOffset(p: OutputPreview): number | null {
  if (!p.ok) return null;
  const next = p.next_offset;
  if (typeof next !== "number" || !Number.isFinite(next)) return null;
  return next > (p.offset ?? 0) ? next : null;
}
