"use client";

import { Check, Play } from "lucide-react";

import { Button } from "@/components/ui/button";
import { useT, type TranslationKey } from "@/i18n";
import {
  acceptGoalClosure,
  setGoalStatus,
  type GoalClosureLabel,
  type ThreadGoal,
} from "@/lib/goal-api";

const CLOSURE_LABELS: Record<GoalClosureLabel, true> = {
  complete: true,
  complete_with_gaps: true,
  impossible: true,
};

function resolveProposedLabel(goal: ThreadGoal): GoalClosureLabel {
  const raw = goal.wait?.params?.proposed_label;
  if (typeof raw === "string" && raw in CLOSURE_LABELS) {
    return raw as GoalClosureLabel;
  }
  return "complete";
}

export function GoalClosureCard({
  threadId,
  goal,
  busy,
  onAct,
}: {
  threadId: string;
  goal: ThreadGoal;
  busy: boolean;
  onAct: (run: () => Promise<unknown>) => Promise<void>;
}) {
  const t = useT();
  const label = resolveProposedLabel(goal);
  const labelText = t(`goal.status.${label}` as TranslationKey);
  return (
    <div
      data-testid="goal-closure-card"
      className="flex flex-col gap-1.5 rounded border border-[#a8761f]/40 bg-background/80 p-2 text-xs text-foreground"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="font-medium text-[#a8761f]">{t("goal.wait.confirm_closure")}</span>
        <span data-testid="goal-closure-label" className="font-medium">
          {labelText}
        </span>
      </div>
      <div data-testid="goal-closure-scope" className="text-[11px] text-fg-subtle">
        {t("goal.closure.scope")}
      </div>
      <div className="flex flex-wrap items-center gap-1.5">
        <Button
          type="button"
          size="sm"
          disabled={busy}
          onClick={() => void onAct(() => acceptGoalClosure(threadId)).catch(() => {})}
          className="h-6 gap-1 px-2 text-xs"
        >
          <Check className="size-3" />
          {t("goal.closure.accept")}
        </Button>
        <Button
          type="button"
          variant="ghost"
          size="sm"
          disabled={busy}
          onClick={() => void onAct(() => setGoalStatus(threadId, "active")).catch(() => {})}
          className="h-6 gap-1 px-2 text-xs"
        >
          <Play className="size-3" />
          {t("goal.resume")}
        </Button>
      </div>
    </div>
  );
}
