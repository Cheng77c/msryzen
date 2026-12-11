/**
 * v2 multi-tab draft DAG REST client.
 *
 * Backend (Phase A + Phase B endpoints):
 *   GET    /api/dag-snapshots?schema=v2     → full v2 snapshot (or null)
 *   POST   /api/dag-snapshots/v2            → lossless v2 write (tabs +
 *                                              active_tab_id round-trip);
 *                                              closing a tab here drops its
 *                                              dag_tab_runs server-side.
 *   DELETE /api/dag-snapshots                → wipe whole row (rare; used
 *                                              for hard reset / debug)
 *
 * Spec: docs/design/bottom-up-multi-tab-x6.md §2 + §6.
 */

import type { Panel } from "@/lib/draft-sync";
import type { DagStep, DatasetContext } from "@/lib/dag-run";
import { resolveBrowserApiBase } from "@/lib/backend-url";

export type TabSlice = {
  tab_id: string;
  title: string;
  origin: "user" | "template" | "agent" | string;
  created_at?: string;
  updated_at?: string;
  steps: DagStep[];
  edges: Array<{ from: string; to: string }>;
  positions: Record<string, { x: number; y: number }>;
  runs: Array<{ job_group_id: string; submitted_at?: string }>;
  selection: string[];
  /** Raw input datasets for THIS tab (panel-scoped). The tab is the only
   *  source of its inputs — nothing thread-level is merged in — so top-down's
   *  files don't leak into the bottom-up format-converter auto-fill. */
  raw_paths?: string[];
  template_id?: string;
  data_requirements?: {
    experiment?: string;
    high_resolution_ms2?: boolean;
    ms2_analyzer?: string;
    labeling_prefixes?: string[];
  };
  dataset_context?: DatasetContext;
  /** C3: pre-agent snapshot stashed when the agent first edits a user tab,
   *  so the UI can offer a one-click "undo agent's changes". */
  agent_undo?: {
    steps: DagStep[];
    edges: Array<{ from: string; to: string }>;
    selection: string[];
  };
};

export type V2Snapshot = {
  schema_version: 2;
  active_tab_id: string;
  tabs: TabSlice[];
  source: "user" | "agent";
  updated_at?: string;
};

// Poll the backend DIRECTLY (bypassing the Next /api proxy) — on a loaded dev
// box the single-worker Next dev server adds ~1.5–2s per request, which made
// the canvas lag well behind the agent. The backend answers in a few ms and
// allows CORS (*). Resolved per call so a runtime `?apiUrl=` reaches the same
// backend the chat stream uses. Falls back to the proxy when neither is set.
// The /api/dag-snapshots GET route is a pure passthrough to /dag-snapshots, so
// the response shape is identical either way.

export async function fetchV2Snapshot(
  threadId: string,
  panel: Panel,
): Promise<V2Snapshot | null> {
  const base = resolveBrowserApiBase() || "/api";
  // Tolerate transient network failures (the dev backend is briefly down while
  // hot-reloading; a direct :50001 poll then throws `TypeError: Failed to
  // fetch`). Swallow it and return null — the next tick retries. Without this
  // the rejection escaped the poll callback and tripped the React error overlay.
  try {
    const r = await fetch(
      `${base}/dag-snapshots?thread_id=${encodeURIComponent(threadId)}&panel=${panel}&schema=v2`,
      { cache: "no-store" },
    );
    if (!r.ok) return null;
    const body = (await r.json()) as { snapshot: V2Snapshot | null };
    return body.snapshot ?? null;
  } catch {
    return null;
  }
}

export async function saveV2Snapshot(
  threadId: string,
  panel: Panel,
  snapshot: V2Snapshot,
): Promise<{ ok: boolean; updated_at?: string }> {
  // Same runtime resolution as the reads above: a hard-coded "/api" sent the
  // writes through the Next proxy to the *build-time* backend while `?apiUrl=`
  // pointed the reads somewhere else — read from A, write to B.
  const base = resolveBrowserApiBase() || "/api";
  const r = await fetch(`${base}/dag-snapshots/v2`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({
      thread_id: threadId,
      panel,
      snapshot,
    }),
  });
  if (!r.ok) return { ok: false };
  return (await r.json()) as { ok: boolean; updated_at?: string };
}
