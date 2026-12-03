// The header's run overview: how many of the canvas's steps are in each run
// state, and which step a click on a state should select. Pure, so jsdom can
// test it; the bar and the buttons are WorkbenchPanel's.

/** The overview's buckets, in the order the bar and the counts show them. */
export const RUN_BUCKETS = ["done", "running", "queued", "failed", "cancelled", "idle"] as const;
export type RunBucket = (typeof RUN_BUCKETS)[number];

/** A node status as the card reads it (NodeCard's statusPill). CANCEL_REQUESTED
 *  is still running — the process has not stopped yet. Anything else (no run,
 *  DRAFT, an unknown word) counts as not run. */
export function bucketOf(status: string | null | undefined): RunBucket {
  switch (status) {
    // PARTIAL: a fan-out part way through (DESIGN table C5). It counted as done before the back end
    // named it, and nothing of it is running or failed; the card itself says it is partly completed. Counting it as
    // not run would hide the shards that did finish.
    case "COMPLETED":
    case "PARTIAL":
      return "done";
    case "RUNNING":
    case "CANCEL_REQUESTED":
      return "running";
    case "QUEUED":
    case "PENDING":
      return "queued";
    case "FAILED":
    case "SUBMIT_FAILED":
      return "failed";
    case "CANCELLED":
      return "cancelled";
    default:
      return "idle";
  }
}

export type RunOverview = {
  /** Steps of each bucket, in canvas order. */
  byBucket: Record<RunBucket, string[]>;
  /** False when no step on the canvas has a run yet: the overview is hidden. */
  anyRun: boolean;
};

/** Steps of the canvas sorted into buckets. A status row of a step no longer on
 *  the canvas is ignored. */
export function summarizeRuns(
  stepIds: readonly string[],
  statusByStep: ReadonlyMap<string, { status: string }>,
): RunOverview {
  const byBucket = Object.fromEntries(RUN_BUCKETS.map((b) => [b, [] as string[]])) as Record<
    RunBucket,
    string[]
  >;
  let anyRun = false;
  for (const id of stepIds) {
    const status = statusByStep.get(id)?.status;
    if (status) anyRun = true;
    byBucket[bucketOf(status)].push(id);
  }
  return { byBucket, anyRun };
}

/** The step a click on a bucket selects: the first of it, or — when the
 *  selected step is already one of them — the one after it, wrapping round. */
export function nextInBucket(ids: readonly string[], selected: string | null): string | null {
  if (ids.length === 0) return null;
  const at = selected ? ids.indexOf(selected) : -1;
  return ids[(at + 1) % ids.length];
}
