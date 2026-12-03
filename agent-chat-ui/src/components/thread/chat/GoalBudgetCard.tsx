"use client";

import { ChevronDown, ChevronRight, ExternalLink, Play, X } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { toast } from "sonner";

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { useT, type TranslationKey } from "@/i18n";
import { apiError } from "@/lib/api-error";
import { resolveBrowserApiBase } from "@/lib/backend-url";
import { extendGoal, type GoalBudgetExtend, type GoalLedgerItem, type ThreadGoal } from "@/lib/goal-api";

type BudgetDimension = "turns" | "hours" | "tokens";

interface RunningJob {
  id: string;
  label: string;
  duration: string;
}

const ACTIVE_NODE_STATUSES = new Set(["PENDING", "RUNNING", "CANCEL_REQUESTED"]);

function formatElapsed(startedAt?: string | null): string {
  if (!startedAt) return "";
  const ms = Date.now() - Date.parse(startedAt);
  if (!Number.isFinite(ms) || ms < 0) return "";
  const mins = Math.round(ms / 60_000);
  return mins < 60 ? `${mins}m` : `${(ms / 3_600_000).toFixed(1)}h`;
}

async function fetchJson(endpoint: string, fallback: string): Promise<Record<string, unknown>> {
  const res = await fetch(endpoint, { cache: "no-store" });
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(apiError(body, fallback));
  return (body && typeof body === "object" ? body : {}) as Record<string, unknown>;
}

function collectTreeJobs(treesRaw: unknown): RunningJob[] {
  const items: RunningJob[] = [];
  const trees = Array.isArray(treesRaw) ? treesRaw : [];
  for (const tree of trees) {
    const rawNodes = (tree as { nodes?: unknown[] })?.nodes;
    if (!Array.isArray(rawNodes)) continue;
    for (const node of rawNodes as Record<string, unknown>[]) {
      const status = String(node.status ?? "").toUpperCase();
      if (!ACTIVE_NODE_STATUSES.has(status)) continue;
      items.push({
        id: String(node.node_id ?? ""),
        label: String(node.tool || node.node_id || ""),
        duration: formatElapsed((node.started_at ?? node.submitted_at) as string | undefined),
      });
    }
  }
  return items;
}

async function fetchInFlightJobs(threadId: string, sweepLabel: string): Promise<RunningJob[]> {
  const base = resolveBrowserApiBase() || "/api";
  const q = encodeURIComponent(threadId);
  const [treesRes, sweepsRes] = await Promise.all([
    fetchJson(`${base}/trees?thread_id=${q}`, "Failed to load pipeline jobs"),
    fetchJson(`${base}/autosearch?thread_id=${q}&state=RUNNING`, "Failed to load auto-search sweeps"),
  ]);
  const items = collectTreeJobs(treesRes.trees);
  const runs = Array.isArray(sweepsRes.runs) ? sweepsRes.runs : [];
  for (const sw of runs) {
    const rec = sw as { run_id?: unknown; created_at?: string | null };
    items.push({ id: String(rec?.run_id ?? ""), label: sweepLabel, duration: formatElapsed(rec?.created_at) });
  }
  return items;
}

function deriveTriggeredDimensions(goal: ThreadGoal): BudgetDimension[] {
  const triggered: BudgetDimension[] = [];
  const b = goal.budget;
  if (b.max_turns != null && goal.turns >= b.max_turns) triggered.push("turns");
  if (b.max_hours != null && goal.active_seconds >= b.max_hours * 3600) triggered.push("hours");
  if (b.max_tokens != null && goal.tokens >= b.max_tokens) triggered.push("tokens");
  if (triggered.length > 0) return triggered;
  if (b.max_turns != null) return ["turns"];
  if (b.max_hours != null) return ["hours"];
  return ["tokens"];
}

function defaultDelta(goal: ThreadGoal, dim: BudgetDimension): string {
  if (dim === "turns") return String(goal.budget.max_turns ?? 60);
  if (dim === "hours") return String(goal.budget.max_hours ?? 24);
  return String(goal.budget.max_tokens ?? 8_000_000);
}

function parseExtendDeltas(
  goal: ThreadGoal,
  dims: BudgetDimension[],
  inputs: Record<BudgetDimension, string>,
): GoalBudgetExtend | null {
  const payload: GoalBudgetExtend = {};
  for (const dim of dims) {
    const raw = Number(inputs[dim]);
    if (!Number.isFinite(raw) || raw <= 0) return null;
    if (dim === "turns") {
      if (!Number.isInteger(raw) || (goal.budget.max_turns ?? 0) + raw <= goal.turns) return null;
      payload.turns = raw;
    } else if (dim === "hours") {
      if (((goal.budget.max_hours ?? 0) + raw) * 3600 <= goal.active_seconds) return null;
      payload.hours = raw;
    } else {
      if (!Number.isInteger(raw) || (goal.budget.max_tokens ?? 0) + raw <= goal.tokens) return null;
      payload.tokens = raw;
    }
  }
  return payload;
}

function countLedgerStatuses(items: GoalLedgerItem[]) {
  const counts = { proven: 0, needs_user: 0, failed: 0, missing: 0, open: 0 };
  for (const item of items) {
    if (item.status in counts) counts[item.status as keyof typeof counts] += 1;
  }
  return counts;
}

function LedgerSection({ items }: { items: GoalLedgerItem[] }) {
  const t = useT();
  const [showItems, setShowItems] = useState(false);
  const counts = useMemo(() => countLedgerStatuses(items), [items]);
  const checkText = (kind: string) => {
    const key = `goal.budget.check.${kind}` as TranslationKey;
    const translated = t(key);
    return translated === key ? kind : translated;
  };
  return (
    <div className="flex flex-col gap-1">
      <div className="flex flex-wrap items-center gap-2">
        <span>
          {t("goal.budget.ledgerSummary", {
            proven: counts.proven,
            needsUser: counts.needs_user,
            failed: counts.failed,
            missing: counts.missing,
            open: counts.open,
          })}
        </span>
        {items.length > 0 && (
          <button
            type="button"
            onClick={() => setShowItems((v) => !v)}
            className="inline-flex items-center gap-0.5 text-foreground underline-offset-2 hover:underline"
          >
            {showItems ? <ChevronDown className="size-3" /> : <ChevronRight className="size-3" />}
            {t("goal.budget.toggleLedger")}
          </button>
        )}
      </div>
      {showItems && items.length > 0 && (
        <ul data-testid="goal-budget-ledger-items" className="flex flex-col gap-1 rounded border border-line/60 bg-background/60 p-2">
          {items.map((item) => (
            <li key={item.id} className="flex flex-col gap-0.5">
              <div className="flex flex-wrap items-center gap-1.5 text-foreground">
                <span className="font-mono font-medium">{item.id}</span>
                <span className="rounded bg-surface px-1 text-[11px] text-fg-subtle">{checkText(item.check)}</span>
                <span className="text-fg-subtle">[{item.status}]</span>
                <span className="truncate">{item.excerpt}</span>
              </div>
              {item.last_failures.length > 0 && (
                <div className="pl-2 font-mono text-[11px] text-destructive">
                  {item.last_failures.join(", ")}
                </div>
              )}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

function InFlightJobsSection({ threadId }: { threadId: string }) {
  const t = useT();
  const [jobs, setJobs] = useState<RunningJob[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    void fetchInFlightJobs(threadId, t("goal.endDialog.sweepLabel"))
      .then((found) => {
        if (!alive) return;
        setJobs(found);
        setError(null);
      })
      .catch((err: unknown) => {
        if (!alive) return;
        setError(err instanceof Error ? err.message : String(err));
      });
    return () => {
      alive = false;
    };
  }, [threadId, t]);

  return (
    <div data-testid="goal-budget-jobs" className="flex flex-col gap-1">
      <div className="font-medium text-fg-muted">{t("goal.budget.jobs", { count: jobs.length })}</div>
      {error && (
        <div role="alert" className="text-destructive">
          {t("goal.budget.jobsError", { error })}
        </div>
      )}
      {!error && jobs.length === 0 && <div className="text-fg-subtle">{t("goal.budget.jobsEmpty")}</div>}
      {jobs.length > 0 && (
        <ul className="flex flex-col gap-0.5">
          {jobs.map((job) => (
            <li key={job.id} className="flex items-center justify-between gap-2 text-foreground">
              <span className="truncate font-mono">{job.label}</span>
              <span className="shrink-0 text-fg-subtle">{job.duration}</span>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

export function GoalBudgetCard({
  threadId,
  goal,
  busy,
  onUpdated,
  onEndClick,
}: {
  threadId: string;
  goal: ThreadGoal;
  busy: boolean;
  onUpdated: () => Promise<void>;
  onEndClick: () => void;
}) {
  const t = useT();
  const triggered = useMemo(() => deriveTriggeredDimensions(goal), [goal]);
  const [inputs, setInputs] = useState<Record<BudgetDimension, string>>(() => ({
    turns: defaultDelta(goal, "turns"),
    hours: defaultDelta(goal, "hours"),
    tokens: defaultDelta(goal, "tokens"),
  }));
  const [submitting, setSubmitting] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);

  const maxTurns = goal.budget.max_turns ?? 60;
  const maxHours = goal.budget.max_hours ?? 24;
  const maxTokens = goal.budget.max_tokens ?? 8_000_000;

  useEffect(() => {
    setInputs({
      turns: String(maxTurns),
      hours: String(maxHours),
      tokens: String(maxTokens),
    });
    setFormError(null);
  }, [maxTurns, maxHours, maxTokens]);

  const inputLabels: Record<BudgetDimension, TranslationKey> = {
    turns: "goal.budget.addTurns",
    hours: "goal.budget.addHours",
    tokens: "goal.budget.addTokens",
  };
  const dimLabels: Record<BudgetDimension, TranslationKey> = {
    turns: "goal.budget.dim.turns",
    hours: "goal.budget.dim.hours",
    tokens: "goal.budget.dim.tokens",
  };
  const usedHours = (goal.active_seconds / 3600).toFixed(1);

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    const payload = parseExtendDeltas(goal, triggered, inputs);
    if (!payload) {
      setFormError(t("goal.budget.invalidInput"));
      return;
    }
    setSubmitting(true);
    setFormError(null);
    try {
      await extendGoal(threadId, payload);
      await onUpdated();
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setFormError(msg);
      toast.error(t("goal.actionFailed"), { description: msg });
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div
      data-testid="goal-budget-card"
      className="mt-2 flex flex-col gap-2 rounded-lg border border-[#a8761f]/40 bg-background/70 p-2.5 text-xs text-fg-muted"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="font-medium text-[#a8761f]">
          {t("goal.budget.title")} · {t("goal.budget.triggered", { items: triggered.map((d) => t(dimLabels[d])).join(", ") })}
        </span>
        <a
          href="#goal-closing-reply"
          onClick={(ev) => {
            ev.preventDefault();
            document.querySelector('[data-message-author="ai"]:last-of-type')?.scrollIntoView?.({ behavior: "smooth" });
          }}
          className="inline-flex items-center gap-1 text-fg-subtle hover:text-foreground hover:underline"
        >
          <ExternalLink className="size-3" />
          {t("goal.budget.closingReply")}
        </a>
      </div>
      <div className="flex flex-wrap gap-x-4 gap-y-1 text-foreground">
        <span>{t("goal.budget.turnsUsage", { used: goal.turns, limit: goal.budget.max_turns ?? "-" })}</span>
        <span>{t("goal.budget.hoursUsage", { used: usedHours, limit: goal.budget.max_hours ?? "-" })}</span>
        <span>
          {t("goal.budget.tokensUsage", {
            used: goal.tokens.toLocaleString(),
            limit: (goal.budget.max_tokens ?? 0).toLocaleString(),
          })}
        </span>
      </div>
      <LedgerSection items={goal.ledger?.items ?? []} />
      <InFlightJobsSection threadId={threadId} />
      <form noValidate onSubmit={(e) => void handleSubmit(e)} className="flex flex-col gap-2 border-t border-line/60 pt-2">
        <div className="text-fg-subtle">{t("goal.budget.extendHint")}</div>
        <div className="flex flex-wrap items-end gap-2">
          {triggered.map((dim) => (
            <label key={dim} className="flex flex-col gap-1">
              <span className="text-[11px] text-fg-subtle">{t(inputLabels[dim])}</span>
              <Input
                type="number"
                step={dim === "hours" ? "0.1" : "1"}
                min={dim === "hours" ? "0.1" : "1"}
                aria-label={t(inputLabels[dim])}
                value={inputs[dim]}
                onChange={(ev) => setInputs((prev) => ({ ...prev, [dim]: ev.target.value }))}
                className="h-7 w-28 px-2 text-xs"
              />
            </label>
          ))}
          <Button type="submit" size="sm" disabled={busy || submitting} className="h-7 gap-1 px-2.5 text-xs">
            <Play className="size-3" />
            {t("goal.budget.submit")}
          </Button>
          <Button type="button" variant="ghost" size="sm" disabled={busy || submitting} onClick={onEndClick} className="h-7 gap-1 px-2 text-xs text-fg-subtle hover:text-destructive">
            <X className="size-3" />
            {t("goal.end")}
          </Button>
        </div>
        {formError && (
          <div role="alert" className="text-destructive">
            {formError}
          </div>
        )}
      </form>
    </div>
  );
}
