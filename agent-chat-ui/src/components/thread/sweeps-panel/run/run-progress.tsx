"use client";

import { useEffect, useState } from "react";
import { useAutosearchT, type AutosearchT } from "@/i18n/autosearch";
import type { SweepStatus } from "@/lib/sweep-types";
import { useToolRegistrySnapshot } from "@/lib/tool-registry/useToolRegistry";
import { LogViewer } from "./log-viewer";
import { displayLog, logProgress } from "./progress-log";
import type { RunView } from "./run-view";

// The runner's heartbeat.py uses 45 seconds (three 15-second intervals).
const STALE_HEARTBEAT_MS = 45_000;

export function age(value: string | null | undefined, now: number): number | null {
  if (!value) return null;
  const timestamp = Date.parse(value);
  return Number.isFinite(timestamp) ? Math.max(0, now - timestamp) : null;
}

export function duration(ms: number, as: AutosearchT): string {
  const seconds = Math.floor(ms / 1000);
  if (seconds < 60) return as("as.progress.seconds", { n: seconds });
  const minutes = Math.floor(seconds / 60);
  if (minutes < 60) return as("as.progress.minutes", { n: minutes });
  return as("as.progress.hours", { h: Math.floor(minutes / 60), m: minutes % 60 });
}

export function RunProgress({ runId, status, view, log, logError }: {
  runId: string;
  status: SweepStatus;
  view: RunView | null;
  log: string | null;
  logError: Error | null;
}) {
  const as = useAutosearchT();
  const snap = useToolRegistrySnapshot();
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), 5_000);
    return () => clearInterval(timer);
  }, []);
  const safeLog = log ? displayLog(log, as("as.progress.hidden")) : "";
  const parsed = logProgress(safeLog);
  const latestLine = safeLog.split(/[\r\n]+/).map((line) => line.trim()).filter(Boolean).at(-1);
  const activeCycle = view?.events.find((event) => event.kind === "cycle" && event.inProgress);
  const cycle = activeCycle?.kind === "cycle"
    ? activeCycle.cycleId
    : status.cycles_total > status.cycles_completed ? status.latest_cycle_id : null;
  const diagnostics = status.stage_diagnostics?.recent;
  const hasStage = Array.isArray(diagnostics) && diagnostics.some((entry) => {
    const name = entry?.stage ?? entry?.tool;
    if (!name) return false;
    return snap.tools.length > 0 ? Boolean(snap.byName[name]) : Boolean(entry?.tool || entry?.stage);
  });
  const baseline = status.cycles_total === 0 && status.latest_cycle_id == null && !status.baseline_id &&
    (hasStage || parsed != null || /\bbaseline\b/i.test(safeLog));
  const stage = cycle != null ? as("as.progress.cycle", { n: cycle })
    : baseline ? as("as.progress.baseline") : as("as.progress.running");
  const detail = parsed ? `${parsed.tool} · ${parsed.step} · ${parsed.percent}` : latestLine;
  const heartbeat = age(status.heartbeat_at, now);

  if (status.cycles_completed > 0) {
    return (
      <div className="flex min-w-0 items-baseline gap-2 px-6 pb-3 text-[13px] text-fg-muted" data-testid="active-progress">
        <span className="shrink-0 font-medium text-foreground">{as("as.progress.active", { stage })}</span>
        {detail && <span className="truncate">{detail}</span>}
        {heartbeat != null && heartbeat > STALE_HEARTBEAT_MS && (
          <span className="shrink-0 text-warning">{as("as.progress.stale")}</span>
        )}
      </div>
    );
  }

  const elapsed = age(status.started_at, now);
  return (
    <section className="mx-6 mb-4 rounded-xl border border-line bg-surface-2 px-4 py-3" data-testid="current-progress">
      <h2 className="text-[15px] font-semibold text-foreground">{as("as.progress.title")}</h2>
      <p className="mt-2 text-[13px] font-medium text-foreground">
        {stage}{stage !== as("as.progress.running") && <span className="ml-2 text-fg-muted">{as("as.progress.running")}</span>}
      </p>
      {detail && <p className="mt-1 break-words text-[13px] text-fg-muted">{detail}</p>}
      <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs tabular-nums text-fg-muted">
        <span>{as("as.progress.elapsed", { duration: elapsed == null ? "—" : duration(elapsed, as) })}</span>
        <span>{heartbeat == null ? as("as.progress.noHeartbeat") : as("as.progress.heartbeat", { duration: duration(heartbeat, as) })}</span>
      </div>
      {heartbeat != null && heartbeat > STALE_HEARTBEAT_MS && (
        <p className="mt-2 text-xs text-warning">{as("as.progress.stale")}</p>
      )}
      <div className="mt-3">
        <LogViewer runId={runId} running log={log} logError={logError} embedded />
      </div>
    </section>
  );
}
