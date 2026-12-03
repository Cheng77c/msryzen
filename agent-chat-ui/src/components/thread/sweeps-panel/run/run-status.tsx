"use client";

/**
 * The status band at the top of a run page: is it running, how far along is
 * it overall, where is it inside the current round, and how does the best
 * configuration compare with the default one. Colors come from the existing
 * tokens: success for finished, danger for interrupted or aborted, warning
 * for paused or silent, the brand ink with a pulse for a live run.
 */
import { useEffect, useState } from "react";
import { Check } from "lucide-react";
import { cn } from "@/lib/utils";
import { useAutosearchT, type AutosearchKey, type AutosearchT } from "@/i18n/autosearch";
import { useT } from "@/i18n";
import type { SweepStatus, TrialsView } from "@/lib/sweep-types";
import {
  STOPPED_AFTER_MS,
  bestComparison,
  heartbeatAge,
  overallProgress,
  runningTrial,
  toneOf,
  type Overall,
  type Tone,
} from "./progress-model";
import { useDuration } from "./format";
import { duration } from "./run-progress";
import { fmtNum, fmtSigned } from "./run-view";

function useNow(intervalMs: number): number {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), intervalMs);
    return () => clearInterval(timer);
  }, [intervalMs]);
  return now;
}

const BADGE: Record<Tone, string> = {
  run: "bg-brand text-brand-foreground",
  done: "bg-success/10 text-success ring-1 ring-success/30",
  bad: "bg-danger/10 text-danger ring-1 ring-danger/30",
  warn: "bg-warning/10 text-warning ring-1 ring-warning/30",
  idle: "bg-muted text-fg-muted ring-1 ring-line",
};
const FILL: Record<Tone, string> = {
  run: "bg-brand",
  done: "bg-success",
  bad: "bg-danger",
  warn: "bg-warning",
  idle: "bg-fg-subtle",
};

function PulseDot() {
  return (
    <span className="relative flex size-2 shrink-0" aria-hidden>
      <span className="absolute inline-flex size-full rounded-full bg-current opacity-60 motion-safe:animate-ping" />
      <span className="relative inline-flex size-2 rounded-full bg-current" />
    </span>
  );
}

function Bar({ pct, tone, label }: { pct: number; tone: Tone; label: string }) {
  return (
    <div
      role="progressbar"
      aria-label={label}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={pct}
      className="h-2 w-full overflow-hidden rounded-full bg-muted"
    >
      <div className={cn("h-full rounded-full transition-[width] duration-500", FILL[tone])} style={{ width: `${pct}%` }} />
    </div>
  );
}

function overallText(o: Overall, as: AutosearchT): string {
  if (o.kind === "baseline") return as("as.live.baselineOnly");
  if (o.kind === "done") return as("as.live.roundsDone", { n: o.n });
  if (o.kind === "roundOf") return as("as.live.roundOf", { n: o.n, max: o.max ?? 0 });
  return as("as.live.roundN", { n: o.n });
}

const KNOWN_STAGES = new Set(["gap", "hypothesize", "design", "acquire", "execute", "reflect"]);

function RoundSteps({ status, now }: { status: SweepStatus; now: number }) {
  const as = useAutosearchT();
  const cp = status.cycle_progress;
  if (status.state !== "RUNNING" || !cp) return null;

  if (cp.phase !== "cycle") {
    return (
      <section className="rounded-xl border border-line bg-surface-2 px-4 py-3" data-testid="round-progress">
        <p className="flex items-center gap-2 text-[13px] text-foreground">
          <span className="text-brand"><PulseDot /></span>
          {as(`as.live.round.${cp.phase}` as AutosearchKey)}
        </p>
      </section>
    );
  }

  const since = cp.stage_since ? Date.parse(cp.stage_since) : NaN;
  const inStage = Number.isFinite(since) ? Math.max(0, now - since) : null;
  const total = cp.trials_planned;
  const pct = total ? Math.min(100, Math.round((cp.trials_done / total) * 100)) : 0;
  const trial = runningTrial(cp);

  return (
    <section className="rounded-xl border border-line bg-surface-2 px-4 py-3" data-testid="round-progress">
      <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
        <h2 className="text-[13px] font-semibold text-foreground">{as("as.live.round.title", { n: cp.cycle_id ?? 0 })}</h2>
        {cp.block && <span className="text-xs text-fg-muted">{as("as.live.round.block", { tool: cp.block })}</span>}
      </div>
      <ol className="mt-3 grid grid-cols-[repeat(auto-fit,minmax(4.5rem,1fr))] gap-x-3 gap-y-3">
        {cp.stages.map((name) => {
          const done = cp.stages_done.includes(name);
          const current = !done && name === cp.stage_current;
          const label = KNOWN_STAGES.has(name) ? as(`as.live.stage.${name}` as AutosearchKey) : as("as.live.stage.unknown", { name });
          return (
            <li key={name} className="min-w-0" aria-current={current ? "step" : undefined} data-step={done ? "done" : current ? "current" : "todo"}>
              <div className={cn("h-1.5 rounded-full", done ? "bg-success" : current ? "bg-brand motion-safe:animate-pulse" : "bg-muted")} />
              <div className={cn("mt-1.5 flex items-center gap-1 text-xs", current ? "font-semibold text-foreground" : done ? "text-fg-muted" : "text-fg-subtle")}>
                {done && <Check className="size-3 shrink-0 text-success" aria-hidden />}
                <span className="truncate">{label}</span>
                <span className="sr-only">
                  {as(done ? "as.live.stageDone" : current ? "as.live.stageNow" : "as.live.stageTodo")}
                </span>
              </div>
            </li>
          );
        })}
      </ol>
      {inStage != null && cp.stage_current && (
        <p className="mt-2 text-xs tabular-nums text-fg-muted">{as("as.live.stageFor", { duration: duration(inStage, as) })}</p>
      )}
      {total != null && total > 0 && cp.stages_done.includes("acquire") && (
        <div className="mt-3" data-testid="trial-progress">
          <div className="mb-1 text-xs font-medium tabular-nums text-foreground">
            {as("as.live.trials", { k: Math.min(cp.trials_done + (cp.stage_current === "execute" ? 1 : 0), total), n: total })}
          </div>
          <Bar pct={pct} tone="run" label={as("as.live.trials", { k: cp.trials_done, n: total })} />
          {trial && <p className="mt-1.5 break-words font-mono text-xs text-fg-muted">{as("as.live.trialNow", { params: trial })}</p>}
        </div>
      )}
    </section>
  );
}

function BestCard({ status, trials }: { status: SweepStatus; trials: TrialsView | null }) {
  const as = useAutosearchT();
  const b = bestComparison(status, trials);
  if (!b) return null;
  const finished = status.state === "COMPLETED";
  const gainClass = b.better ? "text-success" : "text-foreground";
  const shown = b.changes.slice(0, 3);
  return (
    <section className="rounded-xl border border-line bg-surface-2 px-4 py-3" data-testid="best-card">
      <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
        <h2 className="text-[13px] font-semibold text-foreground">{as("as.live.best.title")}</h2>
        <span className="text-xs text-fg-subtle">
          {status.validation === "holdout" ? as("as.live.best.half") : as("as.live.best.metric")}
        </span>
      </div>
      <div className="mt-2 grid grid-cols-2 gap-3">
        <div className="min-w-0">
          <div className="text-xs text-fg-muted">{as("as.live.best.default")}</div>
          <div className="font-mono text-2xl font-semibold leading-tight tabular-nums text-foreground" data-testid="best-default">{fmtNum(b.base)}</div>
        </div>
        <div className="min-w-0">
          <div className="text-xs text-fg-muted">{as(finished ? "as.live.best.final" : "as.live.best.current")}</div>
          <div className={cn("font-mono text-2xl font-semibold leading-tight tabular-nums", gainClass)} data-testid="best-current" data-better={b.better}>{fmtNum(b.best)}</div>
        </div>
      </div>
      {b.delta != null && (
        <p className={cn("mt-1.5 text-xs tabular-nums", b.better ? "text-success" : "text-fg-muted")} data-testid="best-delta">
          {b.better
            ? as("as.live.best.gain", { delta: fmtSigned(b.delta), pct: `${b.pct != null ? fmtSigned(Math.round(b.pct * 10) / 10) : "—"}%` })
            : as("as.live.best.same")}
        </p>
      )}
      {shown.length > 0 && (
        <p className="mt-1.5 break-words font-mono text-xs text-fg-muted">
          {as("as.live.best.changes", {
            list: shown.join(", ") + (b.changes.length > shown.length ? ` ${as("as.live.best.more", { n: b.changes.length - shown.length })}` : ""),
          })}
        </p>
      )}
    </section>
  );
}

export function RunStatusBand({
  status,
  stateWord,
  trials,
}: {
  status: SweepStatus;
  stateWord: string | null;
  trials: TrialsView | null;
}) {
  const as = useAutosearchT();
  const dur = useDuration();
  const t = useT();
  const now = useNow(5_000);
  const running = status.state === "RUNNING";
  const age = running ? heartbeatAge(status, now) : null;
  const stopped = running && age != null && age > STOPPED_AFTER_MS;
  const tone = toneOf(status, stopped);
  const overall = overallProgress(status);
  const word = stateWord ?? t(`sweep.state.${status.state}`);

  return (
    <div className="flex min-w-0 flex-col gap-3 px-4 pb-1 pt-4 sm:px-6" data-testid="run-status-band" data-tone={tone}>
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5">
        <span
          className={cn("inline-flex max-w-full items-center gap-2 rounded-full px-3 py-1 text-[13px] font-medium", BADGE[tone])}
          data-testid="run-state"
        >
          {running && !stopped && <PulseDot />}
          <span className="truncate">{word}</span>
        </span>
        {running && (
          <span className="text-xs tabular-nums text-fg-muted" data-testid="run-updated">
            {age == null ? as("as.live.noHeartbeat") : as("as.live.updated", { duration: duration(age, as) })}
          </span>
        )}
        {stopped && <span className="text-xs font-medium text-warning" data-testid="run-maybe-stopped">{as("as.live.maybeStopped")}</span>}
      </div>

      <div data-testid="overall-progress">
        <div className="mb-1.5 flex flex-wrap items-baseline justify-between gap-x-3 gap-y-0.5">
          <span className="text-[13px] font-medium text-foreground">{as("as.live.overall")} · {overallText(overall, as)}</span>
          {overall.pct != null && <span className="font-mono text-[13px] tabular-nums text-fg-muted" data-testid="overall-pct">{overall.pct}%</span>}
        </div>
        {overall.pct != null && <Bar pct={overall.pct} tone={tone} label={as("as.live.overall")} />}
        {overall.budget && (
          <p className="mt-1 text-xs tabular-nums text-fg-muted">
            {as("as.live.budgetUsed", { used: dur(overall.budget.used), max: fmtNum(overall.budget.max) })}
          </p>
        )}
      </div>

      <div className="flex min-w-0 flex-col gap-3">
        <RoundSteps status={status} now={now} />
        <BestCard status={status} trials={trials} />
      </div>
    </div>
  );
}
