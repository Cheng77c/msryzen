"use client";

import { Check } from "lucide-react";
import { cn } from "@/lib/utils";
import { useAutosearchT } from "@/i18n/autosearch";
import type { PhaseSpec } from "@/lib/sweep-types";

type PhaseStepState = "done" | "current" | "todo";

const BAR_CLASS: Record<PhaseStepState, string> = {
  done: "bg-success",
  current: "bg-brand motion-safe:animate-pulse",
  todo: "bg-muted",
};

const TEXT_CLASS: Record<PhaseStepState, string> = {
  done: "text-fg-muted",
  current: "font-semibold text-foreground",
  todo: "text-fg-subtle",
};

const LABEL_KEY: Record<PhaseStepState, "as.live.stageDone" | "as.live.stageNow" | "as.live.stageTodo"> = {
  done: "as.live.stageDone",
  current: "as.live.stageNow",
  todo: "as.live.stageTodo",
};

const resolveStepState = (
  phaseId: string,
  completed: ReadonlySet<string>,
  currentPhase: string | null | undefined,
): PhaseStepState => {
  if (completed.has(phaseId)) return "done";
  if (currentPhase === phaseId) return "current";
  return "todo";
};

const resolveOrderedPhases = (
  phaseNames: string[],
  phases: PhaseSpec[] | undefined,
  currentPhase: string | null | undefined,
  completedPhases: string[],
): string[] => {
  const seen = new Set<string>();
  const ordered: string[] = [];
  const push = (id: string | null | undefined) => {
    if (id && !seen.has(id)) {
      seen.add(id);
      ordered.push(id);
    }
  };
  for (const name of phaseNames) push(name);
  for (const spec of phases ?? []) push(spec.phase_id);
  for (const done of completedPhases) push(done);
  push(currentPhase);
  return ordered;
};

type HarnessPhaseStepperProps = {
  phaseNames: string[];
  phases?: PhaseSpec[];
  currentPhase: string | null | undefined;
  completedPhases: string[];
  phaseCyclesUsed?: Record<string, number>;
};

export function HarnessPhaseStepper(props: HarnessPhaseStepperProps) {
  const { phaseNames, phases, currentPhase, completedPhases, phaseCyclesUsed } = props;
  const as = useAutosearchT();
  const ordered = resolveOrderedPhases(phaseNames, phases, currentPhase, completedPhases);
  if (ordered.length === 0) return null;

  const completedSet = new Set(completedPhases);
  const specById = new Map((phases ?? []).map((p) => [p.phase_id, p]));

  return (
    <section
      className="rounded-xl border border-line bg-surface-2 px-4 py-3"
      data-testid="harness-phase-stepper"
    >
      <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
        <h2 className="text-[13px] font-semibold text-foreground">{as("as.harness.phasesTitle")}</h2>
        {currentPhase && (
          <span className="font-mono text-xs text-fg-muted">
            {as("as.harness.phaseBadge", { phase: currentPhase })}
          </span>
        )}
      </div>
      <ol className="mt-3 grid grid-cols-[repeat(auto-fit,minmax(6.5rem,1fr))] gap-x-3 gap-y-3">
        {ordered.map((phaseId) => {
          const stepState = resolveStepState(phaseId, completedSet, currentPhase);
          const spec = specById.get(phaseId);
          const cycles = phaseCyclesUsed?.[phaseId];
          return (
            <li
              key={phaseId}
              className="min-w-0"
              aria-current={stepState === "current" ? "step" : undefined}
              data-phase={phaseId}
              data-step={stepState}
              title={spec?.description || phaseId}
            >
              <div className={cn("h-1.5 rounded-full", BAR_CLASS[stepState])} />
              <div className={cn("mt-1.5 flex items-center gap-1 text-xs", TEXT_CLASS[stepState])}>
                {stepState === "done" && <Check className="size-3 shrink-0 text-success" aria-hidden />}
                <span className="truncate font-mono">{phaseId}</span>
                <span className="sr-only">{as(LABEL_KEY[stepState])}</span>
              </div>
              {cycles != null && cycles > 0 && (
                <div className="mt-0.5 text-[11px] tabular-nums text-fg-subtle">
                  {as("as.harness.phaseCycles", { n: cycles })}
                </div>
              )}
            </li>
          );
        })}
      </ol>
    </section>
  );
}
