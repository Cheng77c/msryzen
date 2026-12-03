// RunsSection — one step's version history (design §9.2, C2b Task 3).
//
// `/dag-tab-status` answers "what is this step's current state"; this answers
// "what has it ever done", failed attempts included, because comparing
// attempts is the point. Pinning one hands the whole run up so its products
// can be fed to the next run instead of whatever finished most recently.
"use client";

import React, { useEffect, useRef, useState } from "react";

import { isTranslationKey, useT, type Translator } from "@/i18n";
import { useNodeDetailT } from "@/i18n/node-detail";
import { formatSmart } from "@/lib/time";

import { formatDuration, StatusChip } from "./NodeSummary";
import { resolveBrowserApiBase } from "@/lib/backend-url";
import type { GraphPanel } from "@/lib/graph-doc";

export type StepRun = {
  node_id: string;
  step_key?: string;
  status: string;
  submitted_at: string | null;
  finished_at: string | null;
  duration_seconds: number | null;
  output_files: string[];
  params?: Record<string, unknown>;
  facts?: Record<string, unknown>;
};

/** The counts a run reported, as "name count" pairs, a known name in words.
 *  Anything without a numeric `count` is left to the facts panel, which
 *  renders it properly. */
function factNumbers(facts: Record<string, unknown> | undefined, t: Translator): string {
  if (!facts) return "";
  return Object.entries(facts)
    .filter(
      ([, v]) =>
        !!v && typeof v === "object" &&
        typeof (v as { count?: unknown }).count === "number",
    )
    .map(([name, v]) => {
      const key = `facts.${name}`;
      return `${isTranslationKey(key) ? t(key) : name} ${(v as { count: number }).count}`;
    })
    .join(" · ");
}

export function RunsSection({
  threadId,
  tabId,
  panel,
  stepId,
  pinnedNodeId,
  onPin,
  refreshKey,
}: {
  threadId: string | null;
  tabId: string | null;
  panel: GraphPanel;
  stepId: string | null;
  /** Legacy caller hint; the server now selects all shards by stepId. */
  stepKeys?: readonly string[];
  /** node_id of the pinned run, or null. */
  pinnedNodeId: string | null;
  onPin: (run: StepRun | null) => void;
  /** Changes when the step's latest run does (a new run, a new status), so
   *  the history is asked for again rather than kept from when it was opened. */
  refreshKey?: string;
}) {
  const t = useT();
  const nd = useNodeDetailT();
  const [runs, setRuns] = useState<StepRun[] | null>(null);
  const [failed, setFailed] = useState(false);
  const [loading, setLoading] = useState(false);
  const [nextCursor, setNextCursor] = useState<string | null>(null);
  const [cursor, setCursor] = useState<string | null>(null);
  const [retry, setRetry] = useState(0);
  const generation = useRef(0);
  const identity = JSON.stringify([threadId, tabId, panel, stepId]);
  const target = JSON.stringify([threadId, tabId, panel, stepId, refreshKey]);
  const currentTarget = useRef(target);
  currentTarget.current = target;
  const previous = useRef({ identity, target });

  useEffect(() => {
    const changed = previous.current.target !== target;
    if (changed) {
      setFailed(false);
      setNextCursor(null);
    }
    if (previous.current.identity !== identity) setRuns(null);
    previous.current = { identity, target };
    if (changed && cursor !== null) {
      setCursor(null);
      return;
    }
    const issuedGeneration = ++generation.current;
    const issuedTarget = target;
    const isCurrent = () => currentTarget.current === issuedTarget && generation.current === issuedGeneration;
    if (!threadId || !tabId || !stepId) {
      setRuns(null);
      setFailed(false);
      setNextCursor(null);
      return;
    }
    const controller = new AbortController();
    const base = resolveBrowserApiBase() || "/api";
    const url = `${base}/dag-tab-runs/steps/${encodeURIComponent(stepId)}` +
      `?thread_id=${encodeURIComponent(threadId)}&tab_id=${encodeURIComponent(tabId)}` +
      `&panel=${encodeURIComponent(panel)}&shards=all&limit=50` +
      (cursor === null ? "" : `&cursor=${encodeURIComponent(cursor)}`);
    setLoading(true);
    let timer: ReturnType<typeof setTimeout>;
    const deadline = new Promise<never>((_, reject) => {
      timer = setTimeout(() => {
        controller.abort();
        reject(new Error("History request timed out"));
      }, 10000);
    });
    void (async () => {
      try {
        const body = await Promise.race([
          (async () => {
            const response = await fetch(url, { cache: "no-store", signal: controller.signal });
            if (!response.ok) throw new Error("History request failed");
            return await response.json() as { runs?: StepRun[]; next_cursor?: string | null };
          })(),
          deadline,
        ]);
        if (!isCurrent()) return;
        setRuns((old) => cursor === null ? body.runs ?? [] : [...(old ?? []), ...(body.runs ?? [])]);
        setNextCursor(body.next_cursor ?? null);
        setFailed(false);
      } catch {
        if (!isCurrent()) return;
        setFailed(true);
      } finally {
        clearTimeout(timer!);
        if (isCurrent()) setLoading(false);
      }
    })();
    return () => {
      ++generation.current;
      controller.abort();
      clearTimeout(timer!);
    };
  }, [threadId, tabId, panel, stepId, refreshKey, target, identity, cursor, retry]);

  if (runs === null && !failed) return null;
  const visibleRuns = runs ?? [];

  return (
    <section className="nd-sec" data-testid="runs-section">
      <h4 className="nd-sec__title">
        {nd("nd.runs.title")}
        {visibleRuns.length > 0 && <span className="nd-sec__count">{visibleRuns.length}</span>}
      </h4>
      {failed && <div role="alert">{nd("nd.runs.loadFailed")}</div>}
      {nextCursor !== null && <button type="button" disabled={loading} onClick={() => {
        if (cursor === nextCursor) setRetry((value) => value + 1);
        else setCursor(nextCursor);
      }}>{nd("nd.runs.loadMore")}</button>}
      {visibleRuns.length === 0 ? (failed ? null : (
        <div className="nd-empty" data-testid="runs-empty">
          {t("workbench.notRunYet")}
        </div>
      )) : (
        <div className="nd-runs">
          {visibleRuns.map((run, i) => {
            const pinned = run.node_id === pinnedNodeId;
            const numbers = factNumbers(run.facts, t);
            return (
              <div
                key={run.node_id}
                className={"nd-run" + (pinned ? " nd-run--pinned" : "")}
                data-testid={`run-row-${run.node_id}`}
                data-pinned={pinned ? "true" : "false"}
              >
                <span className="nd-run__when" title={run.node_id}>
                  {formatSmart(run.submitted_at) ?? "—"}
                  {i === 0 && <span className="nd-flag">{nd("nd.runs.latest")}</span>}
                </span>
                <StatusChip status={run.status} />
                <span className="nd-run__dur">
                  {run.duration_seconds == null ? "—" : formatDuration(run.duration_seconds, nd)}
                </span>
                <span className="nd-run__facts">{numbers}</span>
                <button
                  type="button"
                  className={"nd-btn nd-btn--sm" + (pinned ? " nd-btn--on" : "")}
                  data-testid={`run-pin-${run.node_id}`}
                  aria-pressed={pinned}
                  title={
                    pinned
                      ? t("workbench.runs.unpinTitle")
                      : t("workbench.runs.pinTitle")
                  }
                  onClick={() => onPin(pinned ? null : run)}
                >
                  {pinned ? nd("nd.runs.unpin") : nd("nd.runs.pin")}
                </button>
              </div>
            );
          })}
        </div>
      )}
    </section>
  );
}
