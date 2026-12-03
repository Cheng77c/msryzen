/**
 * Client of `GET /dag-compare` (phase 4, design §3.2 and §5.3): the numbers of two
 * to six graphs side by side. The page renders what comes back and computes no
 * number of its own; a metric whose scopes differ arrives without a difference.
 *
 * Requests follow one discipline: every request has a generation, the whole of
 * it (headers and body) lives inside one time limit, an answer that is not for
 * the current target is dropped, and a failure is reported with its kind so the
 * caller can offer a retry.
 */

import { getJson } from "./node-output";

/** Total time allowed for one request; past it the page reports a timeout. */
export const COMPARE_TIMEOUT_MS = 15_000;

export type CompareMemberRun = {
  job_group_id: string;
  state: string;
  submitted_at?: string | null;
};

export type CompareMember = {
  tab_id: string;
  title: string;
  variant_of?: { tab_id: string } | null;
  run: CompareMemberRun | null;
  dataset?: { manifest_id?: string; version?: number; excluded?: unknown[] } | null;
};

export type CompareStepMember = {
  tab_id: string;
  step_id: string;
  node_id: string | null;
  origin_node_id: string | null;
  via: string;
  status: string;
  identity_key: string | null;
  same_node_as_baseline: boolean | null;
  same_identity_as_baseline: boolean | null;
  facts_stale: boolean;
};

export type CompareParamDiff = {
  param: string;
  baseline: unknown;
  other: unknown;
  kind?: string;
  member: string;
  by?: { baseline?: string | null; other?: string | null };
};

export type CompareStep = {
  align_key: string;
  tool: string | null;
  per_member: CompareStepMember[];
  params_diff: CompareParamDiff[] | null;
  ignored_params?: { param: string; why: string; member?: string }[];
  input_diff?: { param: string; baseline: unknown; other: unknown; member: string }[];
  drift?: { member: string; code: string; message: string; param?: string }[];
};

export type CompareCell = {
  value: number | null;
  reason?: string;
  scope?: string | null;
  coverage?: { complete: boolean | null; why?: string | null };
  facts_stale?: boolean;
};

export type CompareMetric = {
  metric: string;
  level?: string;
  definition: string;
  step: string;
  tool?: string | null;
  comparable: boolean;
  reasons?: string[];
  per_member: Record<string, CompareCell>;
  delta_vs_baseline: Record<string, number> | null;
};

export type CompareOverlapPair = {
  a: string;
  b: string;
  both: number;
  only_a: number;
  only_b: number;
  a_total: number;
  b_total: number;
  method?: string;
};

export type CompareOverlap = {
  role: string;
  step: string;
  key_rule: string;
  complete: boolean;
  pairs?: CompareOverlapPair[];
};

export type CompareWarning = { code: string; message: string };

export type DagCompare = {
  schema: number;
  compare_id: string;
  thread_id: string;
  baseline: string;
  members: CompareMember[];
  dataset_check?: { same: boolean | null; basis?: string; detail?: string };
  steps: CompareStep[];
  metrics: CompareMetric[];
  overlap: CompareOverlap[];
  warnings: CompareWarning[];
};

/** Why a request failed. `timeout` is only the time limit; a dropped connection
 *  is `network`; a body that is not the JSON expected is `format`; a non-2xx
 *  answer is `http` (the backend's own reason, when it gave one, is `message`). */
/** What the ids name: graphs (`tab_ids`) or same-tool nodes (`node_ids`). */
export type CompareBy = "tabs" | "nodes";

export type CompareErrorKind = "timeout" | "network" | "format" | "http";

export type CompareResult =
  | { ok: true; data: DagCompare }
  | { ok: false; kind: CompareErrorKind; status?: number; message?: string };

/** A run in one of these states has no result to compare yet. */
const LIVE_STATES = new Set(["RUNNING", "QUEUED", "PENDING", "SUBMITTED", "NEEDS_DECISION", "CANCEL_REQUESTED"]);
export const isLiveRunState = (state: string | null | undefined): boolean =>
  !!state && LIVE_STATES.has(state);

/** The identity of one comparison target. An answer carries the key it was asked
 *  for; if the page has moved on, it is dropped. */
export function compareKey(
  threadId: string, tabIds: readonly string[], baseline: string, refresh = "", by: CompareBy = "tabs",
): string {
  return JSON.stringify([threadId, [...tabIds], baseline, refresh, by]);
}

export async function fetchDagCompare(
  threadId: string,
  tabIds: readonly string[],
  baseline: string,
  opts: { signal?: AbortSignal; timeoutMs?: number; by?: CompareBy } = {},
): Promise<CompareResult> {
  const params = new URLSearchParams({
    thread_id: threadId,
    [opts.by === "nodes" ? "node_ids" : "tab_ids"]: tabIds.join(","),
    baseline,
    write: "false", // reading the page must not write a file
  });
  const r = await getJson(
    `/api/dag-compare?${params.toString()}`, opts.signal, opts.timeoutMs ?? COMPARE_TIMEOUT_MS);
  if (!r.ok) {
    const msg = (r.body as { message?: unknown } | undefined)?.message;
    return {
      ok: false, kind: r.kind, status: r.status,
      message: r.kind === "http" && typeof msg === "string" ? msg : undefined,
    };
  }
  const doc = r.body as Partial<DagCompare> | null;
  if (!doc || !Array.isArray(doc.members) || !Array.isArray(doc.metrics)) {
    return { ok: false, kind: "format" };
  }
  return { ok: true, data: doc as DagCompare };
}
