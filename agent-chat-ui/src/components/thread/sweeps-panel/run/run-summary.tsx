"use client";

/**
 * Top of the run page: the one number, the progress against goal and budget,
 * the joint schedule's position, and — only when something is off — a line
 * of trust warnings. Below it, the optimization history.
 *
 * The number follows the agreed reading: while an engine-3 run is selecting,
 * it is the change against the baseline on the selection half (that half's
 * count is shown beside it, never as the result); once verification and the
 * full-data rerun are done it is the full-data count of what was adopted.
 */
import { Skeleton } from "@/components/ui/skeleton";
import type { SweepStatus } from "@/lib/sweep-types";
import { OptimizationChart } from "./optimization-chart";
import { hoursBetween, stopLabel, useAutosearchDeconv, useDuration } from "./format";
import { fmtNum, fmtSigned, type RunView } from "./run-view";

export function RunSummary({
  view,
  status,
  loading,
  highlight = null,
  onHover,
  onPick,
}: {
  view: RunView | null;
  status: SweepStatus | null;
  loading: boolean;
  highlight?: number | null;
  onHover?: (cycleId: number | null) => void;
  onPick?: (cycleId: number) => void;
}) {
  const { as, deconvLabel } = useAutosearchDeconv();
  const dur = useDuration();
  if (!view || !status) {
    return (
      <div className="flex flex-col gap-3 px-6 py-5" data-testid="summary-loading">
        <Skeleton className="h-9 w-40" />
        <Skeleton className="h-4 w-80" />
        <Skeleton className="h-36 w-full" />
      </div>
    );
  }
  const s = view.summary;
  const h = s.headline;
  const wallUsed = hoursBetween(s.wallStart, s.wallEnd);
  const best = h.best;
  const gap = s.goal != null && best != null ? s.goal - best : null;

  let big = "—";
  let caption = "";
  let side: string | null = null;
  if (h.kind === "delta") {
    big = fmtSigned(h.value);
    caption = as("as.sum.deltaCaption");
    side = as("as.sum.selectionCount", { best: fmtNum(h.best), base: fmtNum(h.baseline) });
  } else if (h.kind === "final") {
    big = fmtNum(h.final);
    caption = as(h.selectionHalf
      ? (h.decision === "tuned" ? "as.sum.finalTuned" : "as.sum.finalDefault")
      : (h.decision === "tuned" ? "as.sum.selectionTuned" : "as.sum.selectionDefault"));
    side =
      h.baseline != null && h.best != null
        ? as(h.selectionHalf ? "as.sum.selectionCount" : "as.sum.fullCount", { best: fmtNum(h.best), base: fmtNum(h.baseline) })
        : null;
  } else if (h.kind === "best") {
    big = fmtNum(h.value);
    caption = as(s.state === "COMPLETED" ? "as.sum.bestFinal" : "as.sum.bestSoFar");
  } else {
    caption = as("as.sum.awaitingBaseline");
  }

  const facts: string[] = [];
  if (s.goal != null) {
    facts.push(
      gap != null && gap <= 0
        ? as("as.sum.goalMet", { goal: fmtNum(s.goal) })
        : as(s.engine3 && h.selectionHalf ? "as.sum.goalHalf" : "as.sum.goal", {
            goal: fmtNum(s.goal),
            gap: gap != null ? fmtNum(gap) : "—",
          }),
    );
  }
  if (s.cycleNow > 0) {
    facts.push(
      s.cycleMax != null
        ? as("as.sum.cyclesOf", { n: s.cycleNow, max: s.cycleMax })
        : as("as.sum.cycles", { n: s.cycleNow }),
    );
  }
  if (s.cpuUsed != null) {
    facts.push(
      as(s.cpuMax != null ? "as.sum.cpuOf" : "as.sum.cpu", {
        used: s.cpuUsed.toFixed(1),
        max: s.cpuMax ?? "",
      }),
    );
  }
  if (wallUsed != null) {
    facts.push(
      s.wallMax != null
        ? as("as.sum.wallOf", { used: dur(wallUsed), max: s.wallMax })
        : as("as.sum.wall", { used: dur(wallUsed) }),
    );
  }

  const warnings: string[] = [];
  if (s.lowDepthExploratory) warnings.push(as("as.exploratory"));
  if (s.trust.fdrUncertain) warnings.push(as("as.trust.fdr"));
  if (s.trust.suspectTrials > 0) warnings.push(as("as.trust.suspect", { n: s.trust.suspectTrials, deconv: deconvLabel }));
  if (s.trust.degradedStreak >= 2 && s.state !== "ABORTED")
    warnings.push(as("as.trust.degraded", { n: s.trust.degradedStreak, left: Math.max(0, 3 - s.trust.degradedStreak) }));

  return (
    <section className="px-6 pb-4 pt-5" data-testid="run-summary">
      <div className="flex flex-wrap items-end gap-x-8 gap-y-3">
        <div className="min-w-0">
          <div className="flex items-baseline gap-3">
            <span className="font-mono text-[32px] font-semibold leading-none tabular-nums text-foreground" data-testid="headline">
              {big}
            </span>
            <span className="text-[13px] text-fg-muted">{caption}</span>
          </div>
          {side && <div className="mt-1.5 text-[12px] text-fg-subtle">{side}</div>}
        </div>
        <div className="flex min-w-0 flex-1 flex-wrap gap-x-5 gap-y-1 text-[13px] tabular-nums text-fg-muted">
          {facts.map((f) => (
            <span key={f}>{f}</span>
          ))}
        </div>
      </div>

      {s.block && s.mode === "joint" && (
        <p className="mt-3 text-[13px] text-fg-muted" data-testid="block-line">
          {as(s.block.other ? "as.sum.blockSwitch" : "as.sum.block", {
            tool: s.block.tool ?? "",
            n: s.block.cycleInVisit,
            stall: s.block.stall > 0 ? as("as.sum.stall", { n: s.block.stall }) : "",
            m: Math.max(1, s.block.leftBeforeSwitch),
            other: s.block.other ?? "",
          })}
        </p>
      )}
      {s.stopReason && (s.state === "COMPLETED" || s.state === "ABORTED") && (
        <p className="mt-3 text-[13px] text-fg-muted">
          {as("as.sum.stopped", { reason: stopLabel(as, s.stopReason) })}
        </p>
      )}
      {warnings.length > 0 && (
        <ul className="mt-2 flex flex-col gap-0.5 text-[13px] text-warning" data-testid="trust-warnings">
          {warnings.map((w) => (
            <li key={w}>{w}</li>
          ))}
        </ul>
      )}

      <div className="mt-4 h-[224px]">
        <OptimizationChart
          trials={view.trials}
          trajectory={status.trajectory_proteoform_pass_count ?? []}
          goal={s.goal}
          loading={loading}
          highlight={highlight}
          onHover={onHover}
          onPick={onPick}
        />
      </div>
    </section>
  );
}
