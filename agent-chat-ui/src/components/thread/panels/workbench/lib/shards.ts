// A step that fans out over its inputs is recorded by the backend as one node
// per input, keyed `step[input]` (dag_runner: step_label). Everything that
// asked for "the run of step X" by exact id found nothing for those steps: no
// status on the canvas, no failure reason, no lineage. This is the one place
// that knows the key shape; canvas, inspector, stop and lineage all read the
// view `withShardAggregates` builds.

import type { NodeRunInfo } from "../../bottom-up/hooks/useDagTabStatus";
import type { VisibleKey } from "@/i18n/workbench-visible";

import { FAILED_STATUSES, LIVE_STATUSES, REASON_STATUSES } from "./runStatus";

/** `rescore[pxd000001]` → `rescore`; a plain step id is returned as it is. */
export function baseStepId(key: string): string {
  const open = key.indexOf("[");
  return open > 0 && key.endsWith("]") ? key.slice(0, open) : key;
}

/** `rescore[pxd000001]` → `pxd000001`; null for a plain step id. */
export function shardOf(key: string): string | null {
  const open = key.indexOf("[");
  return open > 0 && key.endsWith("]") ? key.slice(open + 1, -1) : null;
}

export type ShardSummary = {
  total: number;
  done: number;
  failed: number;
  live: number;
  /** Counted by the back end (DESIGN table C): `total` then includes a shard no node exists for yet. */
  backend?: true;
};

export type RunFailure = {
  /** The shard the failure belongs to; null for a plain run. */
  shard: string | null;
  /** Null for a step that never got a node (refused, or skipped). */
  node_id: string | null;
  error_code: string | null;
  error_message: string | null;
};

/** The run the canvas shows for a step: the plain run, or all its shards in one. */
export type AggregatedRun = NodeRunInfo & {
  /** Set only when the step really has more than one run. */
  shards: ShardSummary | null;
  /** The step's state as the back end normalises it ("partial" among them); absent on older back ends. */
  state?: string;
  /** Every failed run of the step, shard by shard. */
  failures: RunFailure[];
  /** Node ids of every run of the step (what a stop has to reach). */
  node_ids: string[];
  /** The step is PENDING and everything of it still going waits for room (N25). */
  queued?: boolean;
};

/** Every run (plain and shards) that belongs to one step, in key order. */
export function runsOfStepKeys(
  stepId: string,
  byKey: ReadonlyMap<string, NodeRunInfo>,
): Array<[string, NodeRunInfo]> {
  return [...byKey.entries()].filter(([key]) => baseStepId(key) === stepId);
}

function aggregateStatus(runs: NodeRunInfo[]): string {
  const statuses = runs.map((r) => r.status);
  if (statuses.some((s) => s === "RUNNING")) return "RUNNING";
  if (statuses.some((s) => s === "CANCEL_REQUESTED")) return "CANCEL_REQUESTED";
  if (statuses.some((s) => LIVE_STATUSES.has(s))) return "PENDING";
  const failed = statuses.filter((s) => FAILED_STATUSES.has(s));
  if (failed.length > 0) {
    return failed.every((s) => s === "SUBMIT_FAILED") ? "SUBMIT_FAILED" : "FAILED";
  }
  if (statuses.includes("CANCELLED")) return "CANCELLED";
  if (statuses.every((s) => s === "COMPLETED")) return "COMPLETED";
  return statuses[0] ?? "";
}

function aggregate(entries: Array<[string, NodeRunInfo]>): AggregatedRun {
  const runs = entries.map(([, r]) => r);
  const failures: RunFailure[] = entries
    .filter(([, r]) => REASON_STATUSES.has(r.status))
    .map(([key, r]) => ({
      shard: shardOf(key),
      node_id: r.node_id,
      error_code: r.error_code ?? null,
      error_message: r.error_message,
    }));
  const counted = runs.find((r) => r.shard_counts)?.shard_counts;
  const state = runs.find((r) => r.state)?.state;
  // Table C5: a fan-out part way through has no status of its own among its nodes
  const status = state === "partial" ? "PARTIAL" : aggregateStatus(runs);
  // The run the inspector reads facts and logs from: the first failure, else
  // the first still in flight, else the first.
  const lead =
    runs.find((r) => FAILED_STATUSES.has(r.status)) ??
    runs.find((r) => LIVE_STATUSES.has(r.status)) ??
    runs[0];
  const total = runs.length;
  const waiting = runs.filter((r) => LIVE_STATUSES.has(r.status));
  const queued = status === "PENDING" && waiting.length > 0 && waiting.every((r) => r.queued === true);
  // Backend dag_status.project already writes the shard-group verification aggregate onto each shard.
  const verification = runs.find((r) => r.verification)?.verification;
  return {
    node_id: lead.node_id,
    status,
    error_code: failures[0]?.error_code ?? lead.error_code ?? null,
    error_message: failures[0]?.error_message ?? lead.error_message,
    output_files: [...new Set(runs.flatMap((r) => r.output_files))],
    resolved_inputs: runs.flatMap((r) => r.resolved_inputs),
    ...(state ? { state } : {}),
    ...(verification ? { verification } : {}),
    shards: counted
      ? {
          total: counted.total,
          done: counted.completed,
          failed: counted.failed,
          live: counted.running + counted.queued,
          backend: true,
        }
      : total > 1
        ? {
            total,
            done: runs.filter((r) => r.status === "COMPLETED").length,
            failed: failures.length,
            live: runs.filter((r) => LIVE_STATUSES.has(r.status)).length,
          }
        : null,
    failures,
    node_ids: runs.flatMap((r) => (r.node_id ? [r.node_id] : [])),
    ...(queued ? { queued: true } : {}),
  };
}

/** The status map as the canvas should read it: every step that has a run,
 *  plain or sharded, is present under its own step id. Keys of single plain
 *  runs are untouched in meaning; shard keys stay in the map beside them. */
export function withShardAggregates(
  byKey: ReadonlyMap<string, NodeRunInfo>,
): Map<string, AggregatedRun> {
  const groups = new Map<string, Array<[string, NodeRunInfo]>>();
  for (const entry of byKey) {
    const base = baseStepId(entry[0]);
    const list = groups.get(base);
    if (list) list.push(entry);
    else groups.set(base, [entry]);
  }
  const out = new Map<string, AggregatedRun>();
  for (const [base, entries] of groups) out.set(base, aggregate(entries));
  return out;
}

/** "失败 · 1/3" (failed over total) for a failed step the back end has counted, "完成数/总数"
 *  otherwise, the bare label for a step that does not fan out. */
export function statusWithShards(
  label: string,
  shards: ShardSummary | null | undefined,
  t: (key: VisibleKey, params?: Record<string, string | number>) => string,
  failedOf = false,
): string {
  if (shards?.backend && failedOf) {
    return t("wbv.shards.failedOf", { label, failed: shards.failed, total: shards.total });
  }
  return shards
    ? t("wbv.shards.progress", { label, done: shards.done, total: shards.total })
    : label;
}

/** The nodes a stop must reach: every run in flight, shard by shard. Read from
 *  the raw per-key map, so a fanned-out step contributes all its shards. */
export function liveNodeIdsOf(byKey: ReadonlyMap<string, NodeRunInfo>): string[] {
  return [...byKey.values()]
    .filter((n) => LIVE_STATUSES.has(n.status))
    .map((n) => n.node_id)
    .filter((id): id is string => Boolean(id));
}

/** What a stop reaches, split: runs going, and runs queued for room on the host. */
export function liveSplitOf(byKey: ReadonlyMap<string, NodeRunInfo>): { running: number; queued: number } {
  let running = 0;
  let queued = 0;
  for (const n of byKey.values()) {
    if (!LIVE_STATUSES.has(n.status) || !n.node_id) continue;
    if (n.status === "PENDING" && n.queued) queued += 1;
    else running += 1;
  }
  return { running, queued };
}
