"use client";

import { ChevronDown, ChevronRight, Pause, Play, Target, Trash2, X } from "lucide-react";
import { useState } from "react";
import { toast } from "sonner";

import { Button } from "@/components/ui/button";
import { useT, type TranslationKey } from "@/i18n";
import {
  TERMINAL_GOAL_STATUSES,
  deleteGoal,
  endGoal,
  setGoalStatus,
  type GoalStatus,
  type ThreadGoal,
} from "@/lib/goal-api";
import { cn } from "@/lib/utils";
import { GoalBudgetCard } from "./GoalBudgetCard";
import { GoalClosureCard } from "./GoalClosureCard";
import { GoalEndDialog } from "./GoalEndDialog";
import { GoalLedgerSection } from "./GoalLedgerSection";
import type { useThreadGoal } from "./useThreadGoal";

const STATUS: Record<GoalStatus, { key: TranslationKey; tone: string }> = {
  active: { key: "goal.status.active", tone: "text-foreground" },
  paused: { key: "goal.status.paused", tone: "text-fg-subtle" },
  budget_paused: { key: "goal.status.budget_paused", tone: "text-[#a8761f]" },
  waiting_user: { key: "goal.status.waiting_user", tone: "text-[#a8761f]" },
  complete: { key: "goal.status.complete", tone: "text-[#3f7d54]" },
  complete_with_gaps: { key: "goal.status.complete_with_gaps", tone: "text-[#6b7d3f]" },
  impossible: { key: "goal.status.impossible", tone: "text-destructive" },
  ended: { key: "goal.status.ended", tone: "text-fg-subtle" },
};

function elapsed(goal: ThreadGoal): string {
  const secs = Math.max(0, goal.active_seconds ?? 0);
  return `${(secs / 3600).toFixed(1)} h`;
}

function formatWaitOrCause(t: ReturnType<typeof useT>, goal: ThreadGoal): string | null {
  if (goal.status === "waiting_user" && goal.wait) {
    if (goal.wait.kind === "sample_manifest") {
      const names = Array.isArray(goal.wait.params?.names) ? goal.wait.params.names.join(", ") : "";
      return t("goal.wait.sample_manifest", { names });
    }
    return t(`goal.wait.${goal.wait.kind}` as TranslationKey);
  }
  if (goal.status === "paused" && goal.cause) {
    return t(`goal.cause.${goal.cause}` as TranslationKey);
  }
  if (goal.status === "budget_paused") {
    return t("goal.cause.budget_paused");
  }
  return null;
}

function GoalBarActions({
  threadId,
  status,
  terminal,
  busy,
  onAct,
  onEndClick,
}: {
  threadId: string;
  status: GoalStatus;
  terminal: boolean;
  busy: boolean;
  onAct: (run: () => Promise<unknown>) => Promise<void>;
  onEndClick: () => void;
}) {
  const t = useT();
  return (
    <>
      {status === "active" && (
        <Button
          type="button"
          variant="ghost"
          size="sm"
          disabled={busy}
          onClick={() => void onAct(() => setGoalStatus(threadId, "paused")).catch(() => {})}
          className="h-6 gap-1 px-2 text-xs"
        >
          <Pause className="size-3" />
          {t("goal.pause")}
        </Button>
      )}
      {(status === "paused" || status === "waiting_user") && (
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
      )}
      {terminal ? (
        <Button
          type="button"
          variant="ghost"
          size="sm"
          disabled={busy}
          onClick={() => void onAct(() => deleteGoal(threadId)).catch(() => {})}
          className="h-6 gap-1 px-2 text-xs text-fg-subtle hover:text-destructive"
        >
          <Trash2 className="size-3" />
          {t("goal.clear")}
        </Button>
      ) : (
        <Button
          type="button"
          variant="ghost"
          size="sm"
          disabled={busy}
          onClick={onEndClick}
          className="h-6 gap-1 px-2 text-xs text-fg-subtle hover:text-destructive"
        >
          <X className="size-3" />
          {t("goal.end")}
        </Button>
      )}
    </>
  );
}

function shouldShowLedger(goal: ThreadGoal, expanded: boolean): boolean {
  if (expanded) return true;
  if (goal.status === "waiting_user" && goal.wait?.kind === "confirm_ledger") return true;
  const terminal = TERMINAL_GOAL_STATUSES.has(goal.status);
  return !terminal && goal.ledger.state === "frozen" && !goal.ledger.confirmed_by_user;
}

function GoalExpandedDetails({
  goal,
  reasonText,
  t,
}: {
  goal: ThreadGoal;
  reasonText: string | null;
  t: ReturnType<typeof useT>;
}) {
  return (
    <>
      <div>
        {t("goal.detail", {
          turns: goal.turns,
          max: goal.budget.max_turns ?? 60,
          approvals: goal.auto_approvals,
        })}
        {" · "}
        {t("goal.usage", {
          tokens: goal.tokens.toLocaleString(),
          total: goal.tokens_total_incl_cache.toLocaleString(),
        })}
      </div>
      {reasonText && <div className="text-foreground">{reasonText}</div>}
      {goal.agent_note && (
        <div data-testid="goal-agent-note" className="text-foreground">
          <span className="font-medium text-fg-muted">{t("goal.agentNote")}</span>
          {goal.agent_note}
        </div>
      )}
    </>
  );
}

function GoalBarBody({
  threadId,
  goal,
  expanded,
  reasonText,
  busy,
  onAct,
  onRefresh,
  onEndClick,
}: {
  threadId: string;
  goal: ThreadGoal;
  expanded: boolean;
  reasonText: string | null;
  busy: boolean;
  onAct: (run: () => Promise<unknown>) => Promise<void>;
  onRefresh: () => Promise<void>;
  onEndClick: () => void;
}) {
  const t = useT();
  const showLedger = shouldShowLedger(goal, expanded);
  const paused = goal.status === "budget_paused";
  const closure = goal.status === "waiting_user" && goal.wait?.kind === "confirm_closure";
  return (
    <>
      {reasonText && paused && !expanded && (
        <div data-testid="goal-budget-prompt" className="mt-1 pl-5 text-xs text-[#a8761f]">
          {reasonText}
        </div>
      )}
      {(showLedger || paused || closure) && (
        <div className="mt-1.5 flex flex-col gap-1 border-t border-line/60 pt-1.5 pl-5 text-xs text-fg-subtle">
          {expanded && <GoalExpandedDetails goal={goal} reasonText={reasonText} t={t} />}
          {showLedger && <GoalLedgerSection threadId={threadId} goal={goal} busy={busy} onAct={onAct} />}
          {closure && <GoalClosureCard threadId={threadId} goal={goal} busy={busy} onAct={onAct} />}
          {paused && (
            <GoalBudgetCard
              threadId={threadId}
              goal={goal}
              busy={busy}
              onUpdated={onRefresh}
              onEndClick={onEndClick}
            />
          )}
        </div>
      )}
    </>
  );
}

export function GoalBar({
  threadId,
  goalState,
  awaitingApproval,
}: {
  threadId: string | null;
  goalState: ReturnType<typeof useThreadGoal>;
  awaitingApproval: boolean;
}) {
  const t = useT();
  const [expanded, setExpanded] = useState(false);
  const [busy, setBusy] = useState(false);
  const [endDialogOpen, setEndDialogOpen] = useState(false);
  const goal = goalState.goal;
  if (!threadId || !goal) return null;

  const terminal = TERMINAL_GOAL_STATUSES.has(goal.status);
  const meta = STATUS[goal.status] ?? STATUS.paused;
  const statusLabel =
    awaitingApproval && goal.status === "active"
      ? t("goal.status.awaitingApproval")
      : t(meta.key);
  const reasonText = formatWaitOrCause(t, goal);

  async function act(run: () => Promise<unknown>) {
    setBusy(true);
    try {
      await run();
      await goalState.refresh();
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      toast.error(t("goal.actionFailed"), { description: msg });
      throw err;
    } finally {
      setBusy(false);
    }
  }

  return (
    <div
      data-testid="goal-bar"
      className="mx-auto w-full max-w-[min(47.5rem,100%)] rounded-xl border border-line bg-surface px-3 py-2 text-xs text-fg-muted"
    >
      <div className="flex items-center gap-2">
        <button
          type="button"
          onClick={() => setExpanded((v) => !v)}
          aria-expanded={expanded}
          className="flex min-w-0 flex-1 items-center gap-1.5 text-left outline-none hover:text-foreground"
        >
          {expanded ? <ChevronDown className="size-3.5 shrink-0" /> : <ChevronRight className="size-3.5 shrink-0" />}
          <Target className="size-3.5 shrink-0 text-fg-subtle" />
          <span className="shrink-0 font-medium text-secondary-foreground">{t("goal.title")}</span>
          <span data-testid="goal-status" className={cn("shrink-0 font-medium", meta.tone)}>
            {statusLabel}
          </span>
          <span className="min-w-0 truncate text-fg-subtle">
            · {goal.objective}
          </span>
        </button>
        <span className="shrink-0 tabular-nums text-fg-subtle">
          {t("goal.progress", { turns: goal.turns, elapsed: elapsed(goal) })}
        </span>
        <GoalBarActions
          threadId={threadId}
          status={goal.status}
          terminal={terminal}
          busy={busy}
          onAct={act}
          onEndClick={() => setEndDialogOpen(true)}
        />
      </div>
      <GoalBarBody
        threadId={threadId}
        goal={goal}
        expanded={expanded}
        reasonText={reasonText}
        busy={busy}
        onAct={act}
        onRefresh={goalState.refresh}
        onEndClick={() => setEndDialogOpen(true)}
      />
      {!terminal && (
        <GoalEndDialog
          open={endDialogOpen}
          threadId={threadId}
          busy={busy}
          onOpenChange={setEndDialogOpen}
          onConfirm={async (cancelRuns) => {
            await act(() => endGoal(threadId, cancelRuns));
            setEndDialogOpen(false);
          }}
        />
      )}
    </div>
  );
}
