import { useState, useEffect, useRef, useCallback } from "react";

import type { FocusJob } from "@/lib/thread-activity";
import { useStreamContext } from "@/providers/Stream";
import { useThreadActivity } from "@/providers/ThreadActivity";

export interface TreeNodeInputFile {
  name: string;
  path: string;
  input_type: string;
  source_node_id: string | null;
}

export interface TreeNode {
  node_id: string;
  parent_node_id: string | null;
  /** Which version of `parent_node_id`'s NodeRun history this child
   *  belongs to. The frontend filters the canvas using
   *  `(parent_node_id, parent_version)`. DATASET parents always anchor
   *  at version 1.
   *
   *  Optional in the type so unit-test mocks can omit it; live
   *  /trees payloads always send it (server-side default = 1). The
   *  read-side helpers in `lib/active-version.ts` treat missing as 1. */
  parent_version?: number;
  /** DAG upgrade (docs/design/dag-upgrade.md): canonical multi-parent
   *  representation. For single-parent nodes len==1; for merge nodes
   *  (e.g. a multi-sample quantification step across N samples) len>=2. `parent_node_id` /
   *  `parent_version` above mirror [0] for backward-compatible
   *  consumers. Optional in the type so unit-test mocks can omit it;
   *  live /trees payloads always send arrays (server-side default
   *  = empty for DATASET, single-element for tree nodes). */
  parent_node_ids?: string[];
  parent_versions?: number[];
  /** Sorted ascending list of NodeRun versions this node owns. DATASET
   *  / unrun-DRAFT nodes carry [1] so version-aware logic stays
   *  uniform. Same optionality rationale as `parent_version`. */
  available_versions?: number[];
  tool: string | null;
  status: string;
  params: Record<string, unknown>;
  param_defaults: Record<string, unknown>;
  result_summary: Record<string, unknown>;
  agent_note: string | null;
  user_tags: string[];
  submitted_at: string | null;
  started_at: string | null;
  finished_at: string | null;
  output_dir: string | null;
  log_file: string | null;
  warnings: string[];
  error_message: string | null;
  input_files?: TreeNodeInputFile[];
  output_files?: string[];
  /** DATASET-only. Names the upload taxonomy bucket — drives the upload
   *  dialog summary and (indirectly) `allowedChildTools`. */
  dataset_kind?: string | null;
  /** DATASET-only. Tool whose outputs this DATASET represents
   *  (null = raw user input). When set, `allowedChildTools` keys off
   *  this directly instead of sniffing the file extension. */
  producing_tool?: string | null;
  /** DAG-editor (Track 3): user-defined canvas position. Both null means
   *  the client applies auto-layout; otherwise both are set. */
  position_x?: number | null;
  position_y?: number | null;
}

export interface PipelineTree {
  root_id: string;
  root_input_path: string;
  display_name: string;
  updated_at: string;
  nodes: TreeNode[];
}

export const POLL_INTERVAL_ACTIVE = 2000;

export function shouldPollTrees(jobs: readonly FocusJob[]): boolean {
  return jobs.some((job) => job.state === "RUNNING");
}

export function useTreePoller(threadId: string | null): {
  trees: PipelineTree[];
  isLoading: boolean;
  lastFetchedAt: number | null;
  refetch: () => Promise<void>;
} {
  const stream = useStreamContext();
  const { focus, jobsSignal } = useThreadActivity();
  const [trees, setTrees] = useState<PipelineTree[]>([]);
  const [isLoading, setIsLoading] = useState(false);
  const [lastFetchedAt, setLastFetchedAt] = useState<number | null>(null);
  const timerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const fetchTrees = useCallback(async () => {
    if (!threadId) return;
    setIsLoading(true);
    try {
      const params = new URLSearchParams();
      params.set("thread_id", threadId);
      params.set("panel", "top-down");

      const res = await fetch(`/api/trees?${params.toString()}`);
      if (!res.ok) return;
      const data = await res.json();
      setTrees(data.trees ?? []);
      setLastFetchedAt(Date.now());
    } catch {
      // Silently ignore transient fetch failures.
    } finally {
      setIsLoading(false);
    }
  }, [threadId]);

  const fetchTreesRef = useRef(fetchTrees);
  fetchTreesRef.current = fetchTrees;

  useEffect(() => {
    if (!threadId) {
      setTrees([]);
      return;
    }
    void fetchTrees();
  }, [threadId, fetchTrees]);

  const active = Boolean(threadId && focus?.thread_id === threadId && shouldPollTrees(focus.jobs));
  useEffect(() => {
    if (!threadId || !active) return;
    let cancelled = false;
    const schedule = () => {
      if (cancelled || document.hidden) return;
      timerRef.current = setTimeout(async () => {
        if (cancelled || document.hidden) return;
        await fetchTreesRef.current();
        schedule();
      }, POLL_INTERVAL_ACTIVE);
    };
    const onVisibility = () => {
      if (!document.hidden && !cancelled) {
        if (timerRef.current) clearTimeout(timerRef.current);
        void fetchTreesRef.current().then(schedule);
      }
    };
    document.addEventListener("visibilitychange", onVisibility);
    schedule();
    return () => {
      cancelled = true;
      document.removeEventListener("visibilitychange", onVisibility);
      if (timerRef.current) {
        clearTimeout(timerRef.current);
        timerRef.current = null;
      }
    };
  }, [threadId, active]);

  const prevTriggersRef = useRef({ threadId, isLoading: stream.isLoading, jobsSignal });
  useEffect(() => {
    const prev = prevTriggersRef.current;
    prevTriggersRef.current = { threadId, isLoading: stream.isLoading, jobsSignal };
    if (!threadId || prev.threadId !== threadId) return;
    if (prev.isLoading !== stream.isLoading || prev.jobsSignal !== jobsSignal) {
      void fetchTrees();
    }
  }, [threadId, stream.isLoading, jobsSignal, fetchTrees]);

  return { trees, isLoading, lastFetchedAt, refetch: fetchTrees };
}
