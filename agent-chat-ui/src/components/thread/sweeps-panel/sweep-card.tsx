"use client";

import type { SweepRun, SweepState, SweepStatus } from "@/lib/sweep-types";
import { getSweepStatus } from "@/lib/sweep-api";
import { useT } from "@/i18n";
import { useAutosearchT, type AutosearchKey } from "@/i18n/autosearch";
import { useToolRegistrySnapshot } from "@/lib/tool-registry/useToolRegistry";
import { formatAutosearchMode } from "./run/format";
import { fmtNum, fmtSigned } from "./run/run-view";
import { formatSecond } from "@/lib/time";
import { cn } from "@/lib/utils";
import { usePollingFetch } from "./hooks/use-polling-fetch";

// 状态只用语义令牌（成功 / 警告 / 危险 / 中性），深浅色下同时成立。
const STATE_STYLES: Record<SweepState, string> = {
  CREATED: "bg-muted text-fg-muted",
  RUNNING: "bg-foreground text-background",
  PAUSED: "bg-warning/15 text-warning",
  AWAITING_APPROVAL: "bg-warning/15 text-warning",
  FALLBACK_TAKEN: "bg-warning/15 text-warning",
  INTERRUPTED: "bg-danger/10 text-danger",
  COMPLETED: "bg-success/15 text-success",
  ABORTED: "bg-danger/10 text-danger",
};

function fmtTime(iso: string | null): string | null {
  return formatSecond(iso);
}

/** One line of what the run is and where it stands: mode, cycles, the result. */
function useCardFacts(run: SweepRun): string[] {
  const as = useAutosearchT();
  const snap = useToolRegistrySnapshot();
  const facts: string[] = [];
  if (run.mode) facts.push(formatAutosearchMode(run.mode, snap, as));
  if (run.cycles) facts.push(as("as.list.cycles", { n: run.cycles }));
  if (run.final_pfm != null) {
    facts.push(as("as.list.final", { pfm: fmtNum(run.final_pfm) }));
    if (run.decision === "tuned" || run.decision === "default")
      facts.push(as(`as.decision.${run.decision}` as AutosearchKey));
  } else if (run.best_pfm != null && run.baseline_pfm != null) {
    facts.push(as("as.list.delta", { delta: fmtSigned(run.best_pfm - run.baseline_pfm) }));
  } else if (run.best_pfm != null) {
    facts.push(as("as.list.best", { pfm: fmtNum(run.best_pfm) }));
  }
  if (run.low_depth_exploratory) facts.push(as("as.exploratory"));
  return facts;
}

function SweepCardHeader({
  run,
  queued,
}: {
  run: SweepRun;
  queued: boolean;
}) {
  const t = useT();
  const as = useAutosearchT();
  const programTitle = run.program_metadata?.title ?? run.program_name ?? null;
  const showEvidence = run.evidence_count != null && (run.evidence_count > 0 || run.harness === "v2");

  return (
    <div className="flex flex-col gap-1">
      <div className="flex items-center justify-between gap-2">
        {programTitle ? (
          <div className="min-w-0">
            <div className="truncate text-[13px] font-medium text-foreground" data-testid="card-program-title">
              {programTitle}
            </div>
            <div className="truncate font-mono text-[11px] text-fg-subtle">{run.run_id}</div>
          </div>
        ) : (
          <span className="truncate font-mono text-[13px] text-foreground">{run.run_id}</span>
        )}
        <span
          className={cn(
            "shrink-0 rounded-full px-2 py-0.5 text-[11px] font-medium",
            STATE_STYLES[run.state],
          )}
        >
          {queued ? as("as.queue.label") : t(`sweep.state.${run.state}`)}
        </span>
      </div>
      {(run.phase || showEvidence) && (
        <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
          {run.phase && (
            <span
              className="rounded-full bg-muted px-2 py-0.5 font-mono text-fg-muted"
              data-testid="card-phase"
            >
              {as("as.harness.phaseBadge", { phase: run.phase })}
            </span>
          )}
          {showEvidence && (
            <span
              className="rounded-full bg-muted px-2 py-0.5 font-mono tabular-nums text-fg-muted"
              data-testid="card-evidence-count"
            >
              {as("as.harness.evidenceCount", { n: run.evidence_count ?? 0 })}
            </span>
          )}
        </div>
      )}
    </div>
  );
}

export function SweepCard({ run, onClick }: { run: SweepRun; onClick: () => void }) {
  const t = useT();
  const as = useAutosearchT();
  const facts = useCardFacts(run);
  // The list response lacks the queue marker; resolve it without delaying other cards.
  const queueStatus = usePollingFetch<SweepStatus | null>(
    run.state === "CREATED" && run.queued == null ? () => getSweepStatus(run.run_id) : null,
    10_000,
    [run.run_id, run.state, run.queued],
  );
  const queued = run.state === "CREATED" && (run.queued ??
    (queueStatus.data?.state === "CREATED" && queueStatus.data.queued === true));
  const stamps = [
    { key: "created", label: t("sweep.card.created"), value: fmtTime(run.created_at) },
    { key: "started", label: t("sweep.card.started"), value: fmtTime(run.started_at) },
    { key: "finished", label: t("sweep.card.finished"), value: fmtTime(run.finished_at) },
  ].filter((s) => s.value);
  return (
    <button
      type="button"
      onClick={onClick}
      className="flex w-full flex-col gap-2 rounded-xl border border-line bg-card p-3.5 text-left transition-colors outline-none hover:bg-hover focus-visible:ring-2 focus-visible:ring-ring"
    >
      <SweepCardHeader run={run} queued={queued} />
      {queued && <p className="text-xs text-fg-muted">{as("as.queue.explanation")}</p>}
      {facts.length > 0 && (
        <div className="flex flex-wrap gap-x-3 gap-y-0.5 text-[13px] text-fg-muted" data-testid="card-facts">
          {facts.map((f) => (
            <span key={f}>{f}</span>
          ))}
        </div>
      )}
      <div className="flex flex-wrap gap-x-4 gap-y-0.5 text-xs text-fg-subtle">
        {stamps.map((s) => (
          <span key={s.key}>
            {s.label} {s.value}
          </span>
        ))}
      </div>
    </button>
  );
}
