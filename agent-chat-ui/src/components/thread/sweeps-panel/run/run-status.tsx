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
import type { SweepResults, SweepStatus, TrialsView, WorldStateSnapshot } from "@/lib/sweep-types";
import { ElitesSummaryCard } from "./ElitesSummaryCard";
import { HarnessPhaseStepper } from "./HarnessPhaseStepper";
import { isHarnessV2, objectiveLabel, resolveHarnessStatusView } from "./harness-helpers";
import {
  STOPPED_AFTER_MS,
  bestComparison,
  heartbeatAge,
  overallProgress,
  runningTrial,
  toneOf,
  type BestComparison,
  type Overall,
  type Tone,
} from "./progress-model";
import { useDuration } from "./format";
import { duration } from "./run-progress";
import { fmtNum, fmtP, fmtSigned } from "./run-view";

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

const annotationAdoptedLine = (b: BestComparison, as: AutosearchT): { text: string; positive: boolean } => {
  const ann = b.heldoutAnnotationPaired;
  const gain = ann?.delta ?? ann?.gained ?? null;
  if (gain != null && ann?.p_gain != null) {
    return { text: as("as.live.best.adoptedAnnotation", { n: gain, p: fmtP(ann.p_gain) }), positive: true };
  }
  return { text: as("as.live.best.adoptedAnnotationNoP"), positive: true };
};

const depthAdoptedLine = (b: BestComparison, as: AutosearchT): { text: string; positive: boolean } => {
  const hp = b.heldoutPaired;
  const gain = hp?.delta ?? null;
  if (gain != null && hp?.p_gain != null) {
    return { text: as("as.live.best.adoptedDepth", { n: gain, p: fmtP(hp.p_gain) }), positive: true };
  }
  return { text: as("as.live.best.adoptedDepthNoP"), positive: true };
};

const bestSummaryLine = (b: BestComparison, finished: boolean, as: AutosearchT): { text: string; positive: boolean } | null => {
  if (finished && b.adoptedBy === "annotation") return annotationAdoptedLine(b, as);
  if (finished && b.adoptedBy === "depth") return depthAdoptedLine(b, as);
  if (b.delta == null && !b.namedBetter) return null;
  if (b.better) {
    const pctStr = b.pct != null ? `${fmtSigned(Math.round(b.pct * 10) / 10)}%` : "—%";
    return { text: as("as.live.best.gain", { delta: fmtSigned(b.delta), pct: pctStr }), positive: true };
  }
  if (b.namedBetter && b.objective !== "depth") {
    return { text: as("as.live.best.namedPtmGain", { n: b.namedDelta ?? 0 }), positive: true };
  }
  return { text: as("as.live.best.same"), positive: false };
};

const formatObjectiveBadge = (status: SweepStatus, results: SweepResults | null, as: AutosearchT): string => {
  const objective = status.objective ?? results?.objective ?? "balanced";
  return as("as.objective.badge", { label: objectiveLabel(objective, as) });
};

type BestCardProps = {
  status: SweepStatus;
  trials: TrialsView | null;
  results?: SweepResults | null;
};

function BestCard({ status, trials, results = null }: BestCardProps) {
  const as = useAutosearchT();
  const b = bestComparison(status, trials, results);
  if (!b) return null;
  const finished = status.state === "COMPLETED";
  const gainClass = b.better ? "text-success" : "text-foreground";
  const namedGainClass = b.namedBetter && b.objective !== "depth" ? "text-success" : "text-foreground";
  const summary = bestSummaryLine(b, finished, as);
  const shown = b.changes.slice(0, 3);
  const extraCount = b.changes.length - shown.length;
  const changesList = extraCount > 0 ? `${shown.join(", ")} ${as("as.live.best.more", { n: extraCount })}` : shown.join(", ");

  return (
    <section className="rounded-xl border border-line bg-surface-2 px-4 py-3" data-testid="best-card">
      <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
        <h2 className="text-[13px] font-semibold text-foreground">{as("as.live.best.title")}</h2>
        <span className="text-xs text-fg-subtle">
          {status.validation === "holdout" ? as("as.live.best.half") : as("as.live.best.metric")}
        </span>
      </div>
      <div className="mt-2 grid grid-cols-[minmax(0,1fr)_auto_auto] items-baseline gap-x-4 gap-y-1.5">
        <span className="text-xs text-fg-subtle" />
        <span className="text-right text-xs text-fg-muted">{as("as.live.best.default")}</span>
        <span className="text-right text-xs text-fg-muted">{as(finished ? "as.live.best.final" : "as.live.best.current")}</span>

        <span className="text-xs text-fg-muted">{as("as.live.best.proteoforms")}</span>
        <span className="text-right font-mono text-xl font-semibold leading-tight tabular-nums text-foreground" data-testid="best-default">
          {fmtNum(b.base)}
        </span>
        <span
          className={cn("text-right font-mono text-xl font-semibold leading-tight tabular-nums", gainClass)}
          data-testid="best-current"
          data-better={b.better}
        >
          {fmtNum(b.best)}
        </span>

        <span className="text-xs text-fg-muted">{as("as.live.best.namedPtms")}</span>
        <span className="text-right font-mono text-base font-medium leading-tight tabular-nums text-foreground" data-testid="best-named-ptm-default">
          {fmtNum(b.namedBase)}
        </span>
        <span
          className={cn("text-right font-mono text-base font-medium leading-tight tabular-nums", namedGainClass)}
          data-testid="best-named-ptm-current"
          data-better={b.namedBetter}
        >
          {fmtNum(b.namedBest)}
        </span>
      </div>
      {summary && (
        <p className={cn("mt-2 text-xs tabular-nums", summary.positive ? "text-success" : "text-fg-muted")} data-testid="best-delta">
          {summary.text}
        </p>
      )}
      {shown.length > 0 && (
        <p className="mt-1.5 break-words font-mono text-xs text-fg-muted">
          {as("as.live.best.changes", { list: changesList })}
        </p>
      )}
    </section>
  );
}

type HarnessStatusSectionProps = {
  status: SweepStatus;
  results: SweepResults | null;
  worldState: WorldStateSnapshot | null;
  worldStateSettled: boolean;
};

function HarnessStatusSection(props: HarnessStatusSectionProps) {
  const { status, results, worldState, worldStateSettled } = props;
  const as = useAutosearchT();
  const view = resolveHarnessStatusView(status, results?.program_metadata, worldState);

  return (
    <div className="flex min-w-0 flex-col gap-3">
      {worldStateSettled && !worldState && (
        <p
          className="rounded-xl border border-line bg-surface-2 px-4 py-2.5 text-xs text-fg-muted"
          data-testid="harness-awaiting-checkpoint"
        >
          {as("as.harness.awaitingCheckpoint")}
        </p>
      )}
      <HarnessPhaseStepper
        phaseNames={view.phaseNames}
        phases={view.meta?.phases}
        currentPhase={view.currentPhase}
        completedPhases={view.completedPhases}
        phaseCyclesUsed={worldState?.phase_cycles_used}
      />
      <ElitesSummaryCard
        archive={view.archive}
        metricDimensions={view.meta?.metric_dimensions}
        incumbentId={view.incumbentId}
      />
    </div>
  );
}

type RunStatusHeaderRowProps = {
  tone: Tone;
  running: boolean;
  stopped: boolean;
  age: number | null;
  word: string;
  objectiveBadge: string;
};

function RunStatusHeaderRow(props: RunStatusHeaderRowProps) {
  const { tone, running, stopped, age, word, objectiveBadge } = props;
  const as = useAutosearchT();
  return (
    <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5">
      <span
        className={cn("inline-flex max-w-full items-center gap-2 rounded-full px-3 py-1 text-[13px] font-medium", BADGE[tone])}
        data-testid="run-state"
      >
        {running && !stopped && <PulseDot />}
        <span className="truncate">{word}</span>
      </span>
      <span
        className="inline-flex items-center rounded-full bg-muted px-2.5 py-0.5 text-xs font-medium text-fg-muted ring-1 ring-line"
        data-testid="run-objective"
      >
        {objectiveBadge}
      </span>
      {running && (
        <span className="text-xs tabular-nums text-fg-muted" data-testid="run-updated">
          {age == null ? as("as.live.noHeartbeat") : as("as.live.updated", { duration: duration(age, as) })}
        </span>
      )}
      {stopped && <span className="text-xs font-medium text-warning" data-testid="run-maybe-stopped">{as("as.live.maybeStopped")}</span>}
    </div>
  );
}

type RunStatusBandProps = {
  status: SweepStatus;
  stateWord: string | null;
  trials: TrialsView | null;
  results?: SweepResults | null;
  worldState?: WorldStateSnapshot | null;
  worldStateSettled?: boolean;
};

export function RunStatusBand(props: RunStatusBandProps) {
  const { status, stateWord, trials } = props;
  const results = props.results ?? null;
  const worldState = props.worldState ?? null;
  const worldStateSettled = props.worldStateSettled ?? false;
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
  const objectiveBadge = formatObjectiveBadge(status, results, as);
  const v2 = isHarnessV2(status, worldState);

  return (
    <div className="flex min-w-0 flex-col gap-3 px-4 pb-1 pt-4 sm:px-6" data-testid="run-status-band" data-tone={tone}>
      <RunStatusHeaderRow
        tone={tone}
        running={running}
        stopped={stopped}
        age={age}
        word={word}
        objectiveBadge={objectiveBadge}
      />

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

      {v2 ? (
        <HarnessStatusSection
          status={status}
          results={results}
          worldState={worldState}
          worldStateSettled={worldStateSettled}
        />
      ) : (
        <div className="flex min-w-0 flex-col gap-3">
          <RoundSteps status={status} now={now} />
          <BestCard status={status} trials={trials} results={results} />
        </div>
      )}
    </div>
  );
}
