/**
 * Whole-run cancel: POST /dag/runs/{job_group_id}/cancel (P0-6a).
 *
 * The backend stops every step still going and every step still queued, and
 * waits up to 30 s for them to wind down. It answers 404 for a run this
 * process does not know (the backend restarted since, or the id is wrong).
 */

export type CancelRunOutcome =
  | { kind: "cancelled"; nodesCancelled: number }
  /** Accepted, but the run belongs to another backend process: the request is
   *  recorded and this process did not stop anything. */
  | { kind: "foreignOwner" }
  | { kind: "notFound" }
  | { kind: "timeout" }
  | { kind: "failed"; status: number | null };

/** A little longer than the backend's own 30 s wait, so its answer wins. */
export const CANCEL_TIMEOUT_MS = 35_000;
/** The run-history lookup before a cancel is part of the same budget, and gets less. */
export const RUN_LOOKUP_TIMEOUT_MS = 8_000;

export async function cancelRunGroup(
  jobGroupId: string,
  reason: string,
  timeoutMs: number = CANCEL_TIMEOUT_MS,
): Promise<CancelRunOutcome> {
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), timeoutMs);
  try {
    const r = await fetch(`/api/dag/runs/${encodeURIComponent(jobGroupId)}/cancel`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ reason }),
      signal: ctl.signal,
    });
    if (r.status === 404) return { kind: "notFound" };
    if (!r.ok) return { kind: "failed", status: r.status };
    // The backend lists the ids of the nodes it stopped.
    const body = (await r.json().catch(() => ({}))) as {
      nodes_cancelled?: unknown;
      foreign_owner?: unknown;
    };
    if (body.foreign_owner === true) return { kind: "foreignOwner" };
    const n = body.nodes_cancelled;
    return { kind: "cancelled", nodesCancelled: Array.isArray(n) ? n.length : 0 };
  } catch (e) {
    if (ctl.signal.aborted || (e instanceof DOMException && e.name === "AbortError")) {
      return { kind: "timeout" };
    }
    return { kind: "failed", status: null };
  } finally {
    clearTimeout(timer);
  }
}

/** The runs of a tab that have not finished, newest first. `finished_at` is
 *  what the backend sets when a run's last step ends. */
export function unfinishedGroups(
  runs: ReadonlyArray<{ job_group_id?: string | null; finished_at?: string | null }>,
): string[] {
  const ids = runs
    .filter((r) => r.job_group_id && !r.finished_at)
    .map((r) => r.job_group_id as string);
  return [...new Set(ids)];
}
