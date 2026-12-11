import { useEffect, useMemo, useRef, useState } from "react";
import { resolveBrowserApiBase } from "@/lib/backend-url";

import type { GraphPanel } from "@/lib/graph-doc";
import { noteRev } from "@/lib/tool-registry/registry";
import { normalizeRunSummary, summaryKey, type RunSummary } from "@/lib/run-summary";
import { useThreadActivity } from "@/providers/ThreadActivity";
import { parseVerification, type VerificationSummary } from "../../workbench/lib/verification";

export const DAG_TAB_STATUS_POLL_MS = 1200;
const TERMINAL_STEP_STATUSES = new Set([
  "COMPLETED",
  "FAILED",
  "CANCELLED",
  "SUBMIT_FAILED",
  "SKIPPED",
]);
const ACTIVE_RUN_STATES = new Set(["QUEUED", "RUNNING", "CANCEL_REQUESTED", "NEEDS_DECISION"]);
/** Polls in a row that must fail before the status is called out of date, so
 *  one dropped request does not flash a warning. */
export const STATUS_STALE_AFTER_FAILURES = 2;

export type ResolvedInput = {
  files: string[];
  source_step_id: string | null;
  source_tool: string | null;
  wiring: "edge" | "param_injection" | "exposure";
  role: string | null;
};

export type NodeRunInfo = {
  /** Null for a step that never got a node: refused at submit, or skipped. Its
   *  `status` and `error_message` say why (PF-3). */
  node_id: string | null;
  output_files: string[];
  status: string;
  error_code?: string | null;
  error_message: string | null;
  resolved_inputs: ResolvedInput[];
  /** PENDING and waiting for room on the host (N25). Present only when true. */
  queued?: boolean;
  /** The step's state as the back end normalises it (P5-N2; absent on older back ends). */
  state?: string;
  /** Shard counts of a fanned-out step, as the back end counts them (absent on older back ends). */
  shard_counts?: ShardCounts;
  /** Layered result verification outcome for completed steps. */
  verification?: VerificationSummary;
};

export type ShardCounts = {
  total: number;
  total_known: boolean;
  completed: number;
  failed: number;
  running: number;
  queued: number;
  cancelled: number;
};

/** The tab's display state as the back end normalises it (P5-N2, DESIGN table A). */
export type TabStatusInfo = {
  tab_state: string;
  /** Changes when what the tab displays changes; never a reason to reload the tool registry. */
  state_rev: string;
  tab_closed: boolean;
  inconsistent?: true;
};

type DagTabStatusResponse = {
  steps?: Record<string, {
    node_id: string | null;
    output_files?: string[];
    status: string;
    error_code?: string | null;
    error_message?: string | null;
    resolved_inputs?: ResolvedInput[];
    queued?: boolean;
    state?: string;
    shards?: ShardCounts;
    verification?: unknown;
  }>;
  /** Tool registry revision (absent on older backends). */
  rev?: string;
  /** The same revision under its own name; `rev` stays as its alias. */
  registry_rev?: string;
  tab_state?: string;
  state_rev?: string;
  tab_closed?: boolean;
  inconsistent?: boolean;
  /** One-line account of the latest run (absent on older backends). */
  run_summary?: unknown;
  /** The tab's latest run on the run table (absent on older backends). */
  run?: {
    job_group_id?: string;
    state?: string;
    /** Present while the run waits for a decision (P3-A4). */
    decision?: { pass?: number; failed_count?: number };
  } | null;
};

/** The tab's latest run as the run table holds it (G5): there before any of its
 *  steps has a node, so a run still to start can be told from no run. */
export type TabRunState = {
  job_group_id: string;
  state: string;
  /** NEEDS_DECISION only: the pass the run is on and how many shards failed in it. */
  decision?: { pass: number; failed_count: number };
};

// Poll the backend DIRECTLY, bypassing the Next.js /api proxy. On a loaded dev
// box the single-worker Next dev server adds ~1.5–2s PER request (measured:
// even a no-op route is ~1.6s under CPU contention), which made node status lag
// badly — "jumped to done" instead of updating live. The backend answers in a
// few ms and allows CORS (*), same origin the LangGraph stream already opens.
// Resolved per call so a runtime `?apiUrl=` reaches the SAME backend the chat
// stream uses — reading only the build-time value polled a different server,
// so node status stayed empty after a submit the chat had reported as done.
// Falls back to the proxy when neither source is set.

export function statusUrl(
  threadId: string,
  tabId: string,
  panel: GraphPanel,
  jobGroupId?: string | null,
): string {
  const base = resolveBrowserApiBase() || "/api";
  const jg = jobGroupId
    ? `&job_group_id=${encodeURIComponent(jobGroupId)}`
    : "";
  return `${base}/dag-tab-status?thread_id=${encodeURIComponent(threadId)}&tab_id=${encodeURIComponent(tabId)}&panel=${encodeURIComponent(panel)}${jg}`;
}

function isDagTabActive(body: DagTabStatusResponse): boolean {
  if (body.tab_state === "running") return true;
  if (body.run?.state && ACTIVE_RUN_STATES.has(body.run.state)) return true;
  for (const node of Object.values(body.steps ?? {})) {
    if (node?.status && !TERMINAL_STEP_STATUSES.has(node.status)) return true;
  }
  return false;
}

function parseTabRunState(run: DagTabStatusResponse["run"]): TabRunState | null {
  if (!run || typeof run.job_group_id !== "string" || typeof run.state !== "string") return null;
  if (run.state !== "NEEDS_DECISION") return { job_group_id: run.job_group_id, state: run.state };
  return {
    job_group_id: run.job_group_id,
    state: run.state,
    decision: {
      pass: typeof run.decision?.pass === "number" ? run.decision.pass : 1,
      failed_count: typeof run.decision?.failed_count === "number" ? run.decision.failed_count : 0,
    },
  };
}

const parseStepEntry = (
  node: NonNullable<DagTabStatusResponse["steps"]>[string],
): NodeRunInfo => {
  const verification = parseVerification(node.verification);
  return {
    node_id: node.node_id ?? null,
    output_files: node.output_files ?? [],
    status: node.status,
    error_code: node.error_code ?? null,
    error_message: node.error_message ?? null,
    resolved_inputs: node.resolved_inputs ?? [],
    ...(node.queued === true ? { queued: true } : {}),
    ...(typeof node.state === "string" ? { state: node.state } : {}),
    ...(node.shards && typeof node.shards.total === "number" ? { shard_counts: node.shards } : {}),
    ...(verification ? { verification } : {}),
  };
};

function buildStepMap(steps: DagTabStatusResponse["steps"]): Map<string, NodeRunInfo> {
  const next = new Map<string, NodeRunInfo>();
  for (const [stepId, node] of Object.entries(steps ?? {})) {
    if (!stepId || !node?.status) continue;
    next.set(stepId, parseStepEntry(node));
  }
  return next;
}

export function useDagTabStatus(
  threadId: string | null | undefined,
  activeTabId: string | null | undefined,
  liveTabIds: readonly string[],
  nudge: number = 0,
  jobGroupId?: string | null,
  panel: GraphPanel = "bottom-up",
  onStale?: (stale: boolean) => void,
  onRun?: (run: TabRunState | null) => void,
  onTab?: (info: TabStatusInfo | null) => void,
  onSummary?: (summary: RunSummary | null) => void,
): Map<string, NodeRunInfo> {
  const { jobsSignal } = useThreadActivity();
  const onStaleRef = useRef(onStale);
  onStaleRef.current = onStale;
  const onRunRef = useRef(onRun);
  onRunRef.current = onRun;
  const onTabRef = useRef(onTab);
  onTabRef.current = onTab;
  const onSummaryRef = useRef(onSummary);
  onSummaryRef.current = onSummary;
  const kickRef = useRef<(() => void) | null>(null);
  const [nodeByStepByTab, setNodeByStepByTab] = useState<
    Map<string, Map<string, NodeRunInfo>>
  >(() => new Map());

  useEffect(() => {
    if (!threadId || !activeTabId) return;
    let cancelled = false;
    const tabId = activeTabId;
    let failures = 0;
    let stale = false;
    let active = false;
    let timerId: ReturnType<typeof setTimeout> | null = null;
    let lastTab: string | null | undefined;
    let lastSummary: string | undefined;
    const clearTimer = () => {
      if (timerId !== null) {
        clearTimeout(timerId);
        timerId = null;
      }
    };
    const mark = (next: boolean) => {
      if (next === stale) return;
      stale = next;
      onStaleRef.current?.(next);
    };
    const failed = () => {
      if (cancelled) return;
      failures += 1;
      if (failures >= STATUS_STALE_AFTER_FAILURES) mark(true);
    };

    const schedule = () => {
      clearTimer();
      const shouldRetryFailure = failures > 0 && failures < STATUS_STALE_AFTER_FAILURES;
      if (!cancelled && (active || shouldRetryFailure) && !document.hidden) {
        timerId = setTimeout(() => void tick(), DAG_TAB_STATUS_POLL_MS);
      }
    };

    const tick = async () => {
      clearTimer();
      try {
        const response = await fetch(statusUrl(threadId, tabId, panel, jobGroupId), {
          cache: "no-store",
        });
        if (!response.ok) {
          failed();
          schedule();
          return;
        }
        const body = (await response.json()) as DagTabStatusResponse;
        if (cancelled) return;
        failures = 0;
        mark(false);
        const registryRev = typeof body.registry_rev === "string" ? body.registry_rev : body.rev;
        if (typeof registryRev === "string") noteRev(registryRev);
        const tabKey = typeof body.tab_state === "string"
          ? `${body.tab_state}|${typeof body.state_rev === "string" ? body.state_rev : ""}`
          : null;
        if (tabKey !== lastTab) {
          lastTab = tabKey;
          onTabRef.current?.(
            typeof body.tab_state === "string"
              ? {
                  tab_state: body.tab_state,
                  state_rev: typeof body.state_rev === "string" ? body.state_rev : "",
                  tab_closed: body.tab_closed === true,
                  ...(body.inconsistent === true ? { inconsistent: true as const } : {}),
                }
              : null,
          );
        }
        const summary = normalizeRunSummary(body.run_summary);
        const sKey = summaryKey(summary);
        if (sKey !== lastSummary) {
          lastSummary = sKey;
          onSummaryRef.current?.(summary);
        }
        onRunRef.current?.(parseTabRunState(body.run));
        const next = buildStepMap(body.steps);
        setNodeByStepByTab((prev) => {
          const merged = new Map(prev);
          merged.set(tabId, next);
          return merged;
        });
        active = isDagTabActive(body);
        schedule();
      } catch {
        failed();
        schedule();
      }
    };

    kickRef.current = () => {
      if (!cancelled) void tick();
    };
    const onVisibility = () => {
      if (!document.hidden && !cancelled && active) void tick();
    };
    document.addEventListener("visibilitychange", onVisibility);
    void tick();
    return () => {
      cancelled = true;
      kickRef.current = null;
      clearTimer();
      document.removeEventListener("visibilitychange", onVisibility);
      if (stale) onStaleRef.current?.(false);
    };
  }, [threadId, activeTabId, nudge, jobGroupId, panel]);

  const prevJobsSignalRef = useRef(jobsSignal);
  useEffect(() => {
    if (prevJobsSignalRef.current === jobsSignal) return;
    prevJobsSignalRef.current = jobsSignal;
    kickRef.current?.();
  }, [jobsSignal]);

  // A different tab or run starts with no run. A nudge only asks again at once: the
  // run stays as it was until the answer comes, so nothing flashes off in between.
  useEffect(
    () => () => {
      onRunRef.current?.(null);
      onTabRef.current?.(null);
      onSummaryRef.current?.(null);
    },
    [threadId, activeTabId, jobGroupId, panel],
  );

  useEffect(() => {
    const liveIds = new Set(liveTabIds);
    setNodeByStepByTab((prev) => {
      let changed = false;
      const next = new Map<string, Map<string, NodeRunInfo>>();
      for (const [tabId, statuses] of prev) {
        if (liveIds.has(tabId)) next.set(tabId, statuses);
        else changed = true;
      }
      return changed ? next : prev;
    });
  }, [liveTabIds]);

  return useMemo(
    () => activeTabId ? nodeByStepByTab.get(activeTabId) ?? new Map() : new Map(),
    [activeTabId, nodeByStepByTab],
  );
}
