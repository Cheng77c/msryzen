// Run state of the graphs that are NOT on the canvas, for the quick tabs' and
// the graph list's state dots. The active graph's state comes from the canvas's
// own 1.2s `/dag-tab-status` poll; there is no thread-wide status endpoint, so
// the other graphs are asked one at a time, on a slow cycle — a dot that lags
// by a few seconds is fine, a burst of requests every second is not.
import { useEffect, useMemo, useRef, useState } from "react";

import type { GraphTab } from "@/lib/graph-doc";
import { statusUrl } from "../../bottom-up/hooks/useDagTabStatus";
import { normalizeRunSummary, type RunSummary } from "@/lib/run-summary";
import { useThreadActivity } from "@/providers/ThreadActivity";
import { runStateOf } from "../lib/graphTabs";

type StatusBody = {
  steps?: Record<string, { status?: string; state?: string }>;
  run?: { state?: string } | null;
  tab_state?: unknown;
  run_summary?: unknown;
};
type OtherState = "running" | "recorded" | "failed" | "decision";

export function useOtherTabRunStates(
  threadId: string | null | undefined,
  tabs: readonly GraphTab[],
  activeTabId: string | null,
  // Told every graph's `run_summary` after each round (graphs whose back end sends none are absent).
  onSummaries?: (summaries: ReadonlyMap<string, RunSummary>) => void,
): ReadonlyMap<string, OtherState> {
  const { jobsSignal } = useThreadActivity();
  const onSummariesRef = useRef(onSummaries);
  onSummariesRef.current = onSummaries;
  const [states, setStates] = useState<ReadonlyMap<string, OtherState>>(
    () => new Map(),
  );
  // Re-arm only when the set of graphs (or their steps) changes, not on every
  // edit of the document.
  const targets = useMemo(
    () =>
      tabs
        .filter((t) => t.tab_id !== activeTabId)
        .map((t) => ({
          id: t.tab_id,
          panel: t.panel,
          steps: new Set((t.steps ?? []).map((s) => s.step_id)),
        })),
    [tabs, activeTabId],
  );
  const targetsKey = targets
    .map((t) => `${t.panel}:${t.id}:${[...t.steps].join(",")}`)
    .join("|");

  useEffect(() => {
    if (!threadId || targets.length === 0) {
      setStates((prev) => (prev.size === 0 ? prev : new Map()));
      onSummariesRef.current?.(new Map());
      return;
    }
    let cancelled = false;
    const sweep = async () => {
      const next = new Map<string, OtherState>();
      const summaries = new Map<string, RunSummary>();
      for (const t of targets) {
        if (cancelled) return;
        // A graph with no steps has never run.
        if (t.steps.size === 0) continue;
        try {
          const r = await fetch(statusUrl(threadId, t.id, t.panel), { cache: "no-store" });
          if (!r.ok) continue;
          const body = (await r.json()) as StatusBody;
          const byStep = new Map(
            Object.entries(body.steps ?? {})
              .filter(([, n]) => typeof n?.status === "string")
              .map(([id, n]) => [id, { status: n.status as string, state: n.state }]),
          );
          const s = typeof body.tab_state === "string"
            ? runStateOf(byStep, t.steps, body.tab_state)
            : body.run?.state === "NEEDS_DECISION" ? "decision" : runStateOf(byStep, t.steps);
          if (s) next.set(t.id, s);
          const summary = normalizeRunSummary(body.run_summary);
          if (summary) summaries.set(t.id, summary);
        } catch {
          /* offline: this graph simply shows no dot this round */
        }
      }
      if (cancelled) return;
      setStates(next);
      onSummariesRef.current?.(summaries);
    };
    void sweep();
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps -- targetsKey summarizes targets; jobsSignal refreshes on SSE job events
  }, [threadId, targetsKey, jobsSignal]);

  return states;
}
