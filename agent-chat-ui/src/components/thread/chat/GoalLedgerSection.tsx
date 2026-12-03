"use client";

import { Check, Pencil, Plus, Trash2 } from "lucide-react";
import { useState } from "react";

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { useT, type TranslationKey } from "@/i18n";
import {
  TERMINAL_GOAL_STATUSES,
  formatVerificationFailure,
  patchGoalLedger,
  type GoalLastVerification,
  type GoalLedgerCheck,
  type GoalLedgerItem,
  type GoalLedgerItemInput,
  type GoalLedgerPendingChange,
  type ThreadGoal,
} from "@/lib/goal-api";

interface DraftRow {
  key: string;
  id?: string;
  excerpt: string;
  check: GoalLedgerCheck;
  acceptance: string;
  source?: GoalLedgerItem["source"];
}

const CHECK_KINDS: GoalLedgerCheck[] = ["run", "artifact", "replay", "judgment"];

function normalizeCheck(raw: string): GoalLedgerCheck {
  return CHECK_KINDS.includes(raw as GoalLedgerCheck) ? (raw as GoalLedgerCheck) : "judgment";
}

function toDraftRows(goal: ThreadGoal): DraftRow[] {
  if (goal.ledger.items.length === 0) {
    return [{
      key: "new-0",
      excerpt: goal.objective,
      check: "judgment",
      acceptance: "",
      source: "user",
    }];
  }
  return goal.ledger.items.map((item, idx) => ({
    key: item.id || `row-${idx}`,
    id: item.id,
    excerpt: item.excerpt,
    check: normalizeCheck(item.check),
    acceptance: item.acceptance ?? item.excerpt,
    source: item.source ?? "objective",
  }));
}

function ambiguousItemsFor(goal: ThreadGoal): { id: string; excerpt: string; interpretations: string[] }[] {
  const fromLedger = goal.ledger.items
    .filter((item) => item.ambiguous && Array.isArray(item.interpretations) && item.interpretations.length >= 2)
    .map((item) => ({ id: item.id, excerpt: item.excerpt, interpretations: item.interpretations ?? [] }));
  if (fromLedger.length > 0) return fromLedger;
  const rawWait = goal.wait?.params?.items;
  if (!Array.isArray(rawWait)) return [];
  return rawWait
    .filter((x): x is { id: string; excerpt: string; interpretations: string[] } =>
      Boolean(x && typeof x === "object" && Array.isArray((x as { interpretations?: unknown }).interpretations)))
    .map((x) => ({ id: String(x.id), excerpt: String(x.excerpt ?? ""), interpretations: x.interpretations.map(String) }));
}

function AmbiguityPanel({
  items,
  choices,
  busy,
  onSelect,
  onConfirm,
}: {
  items: { id: string; excerpt: string; interpretations: string[] }[];
  choices: Record<string, string>;
  busy: boolean;
  onSelect: (id: string, option: string) => void;
  onConfirm: () => void;
}) {
  const t = useT();
  if (items.length === 0) return null;
  return (
    <div data-testid="goal-confirm-ledger" className="flex flex-col gap-1.5 rounded border border-[#a8761f]/40 bg-background/80 p-2">
      {items.map((item) => {
        const picked = choices[item.id] ?? item.interpretations[0];
        return (
          <div key={item.id} className="flex flex-col gap-1">
            <div className="font-medium text-foreground">
              {item.id}: {item.excerpt}
            </div>
            <div className="flex flex-col gap-1 pl-2">
              {item.interpretations.map((opt) => (
                <label key={opt} className="flex cursor-pointer items-center gap-1.5 text-foreground">
                  <input
                    type="radio"
                    name={`interp-${item.id}`}
                    value={opt}
                    checked={picked === opt}
                    disabled={busy}
                    onChange={() => onSelect(item.id, opt)}
                  />
                  <span>{opt}</span>
                </label>
              ))}
            </div>
          </div>
        );
      })}
      <div>
        <Button type="button" size="sm" disabled={busy} onClick={onConfirm} className="h-6 gap-1 px-2 text-xs">
          <Check className="size-3" />
          {t("goal.ledger.confirmChoice")}
        </Button>
      </div>
    </div>
  );
}

function LedgerEditor({
  drafts,
  busy,
  onChange,
  onRemove,
  onAdd,
  onSave,
  onCancel,
}: {
  drafts: DraftRow[];
  busy: boolean;
  onChange: (index: number, patch: Partial<DraftRow>) => void;
  onRemove: (index: number) => void;
  onAdd: () => void;
  onSave: () => void;
  onCancel: () => void;
}) {
  const t = useT();
  const valid = drafts.length >= 1 && drafts.length <= 12
    && drafts.every((d) => d.excerpt.trim().length > 0 && d.acceptance.trim().length > 0);
  return (
    <div data-testid="goal-ledger-editor" className="flex flex-col gap-1.5 rounded border border-line/70 bg-background/80 p-2">
      {drafts.map((row, idx) => (
        <div key={row.key} className="flex flex-wrap items-center gap-1.5">
          <select
            aria-label={row.id || `R${idx + 1}`}
            value={row.check}
            disabled={busy}
            onChange={(ev) => onChange(idx, { check: normalizeCheck(ev.target.value) })}
            className="h-7 rounded border border-line bg-background px-1.5 text-xs text-foreground"
          >
            {CHECK_KINDS.map((kind) => (
              <option key={kind} value={kind}>
                {t(`goal.budget.check.${kind}` as TranslationKey)}
              </option>
            ))}
          </select>
          <Input
            aria-label={`${t("goal.ledger.excerpt")} ${idx + 1}`}
            placeholder={t("goal.ledger.excerpt")}
            value={row.excerpt}
            disabled={busy}
            onChange={(ev) => onChange(idx, { excerpt: ev.target.value })}
            className="h-7 min-w-[10rem] flex-1 px-2 text-xs"
          />
          <Input
            aria-label={`${t("goal.ledger.acceptance")} ${idx + 1}`}
            placeholder={t("goal.ledger.acceptance")}
            value={row.acceptance}
            disabled={busy}
            onChange={(ev) => onChange(idx, { acceptance: ev.target.value })}
            className="h-7 min-w-[10rem] flex-1 px-2 text-xs"
          />
          <Button
            type="button"
            variant="ghost"
            size="sm"
            aria-label={`${t("common.delete")} ${idx + 1}`}
            disabled={busy || drafts.length <= 1}
            onClick={() => onRemove(idx)}
            className="h-7 px-1.5 text-fg-subtle hover:text-destructive"
          >
            <Trash2 className="size-3" />
          </Button>
        </div>
      ))}
      <div className="flex flex-wrap items-center gap-1.5 pt-1">
        {drafts.length < 12 && (
          <Button type="button" variant="ghost" size="sm" disabled={busy} onClick={onAdd} className="h-6 gap-1 px-2 text-xs">
            <Plus className="size-3" />
            {t("goal.ledger.add")}
          </Button>
        )}
        <Button type="button" size="sm" disabled={busy || !valid} onClick={onSave} className="h-6 gap-1 px-2 text-xs">
          <Check className="size-3" />
          {t("goal.ledger.save")}
        </Button>
        <Button type="button" variant="ghost" size="sm" disabled={busy} onClick={onCancel} className="h-6 px-2 text-xs">
          {t("common.cancel")}
        </Button>
      </div>
    </div>
  );
}

function PendingChangesList({
  changes,
  busy,
  onDismiss,
}: {
  changes: (GoalLedgerPendingChange | unknown)[];
  busy: boolean;
  onDismiss: (id: string) => void;
}) {
  const t = useT();
  if (changes.length === 0) return null;
  return (
    <div data-testid="goal-ledger-pending-changes" className="flex flex-col gap-0.5 text-[11px] text-fg-subtle">
      <div>{t("goal.ledger.pendingChanges", { count: changes.length })}</div>
      {changes.map((raw, idx) => {
        const ch = (raw && typeof raw === "object" ? raw : {}) as GoalLedgerPendingChange;
        const cid = String(ch.id ?? idx);
        return (
          <div key={cid} className="flex items-center justify-between gap-2">
            <span className="truncate">
              {ch.req_id ? `${ch.req_id} (${ch.op ?? ""}): ` : ""}
              {ch.reason ?? ""}
            </span>
            {ch.id && (
              <button
                type="button"
                disabled={busy}
                onClick={() => onDismiss(String(ch.id))}
                className="shrink-0 text-fg-subtle hover:text-destructive"
              >
                {t("common.delete")}
              </button>
            )}
          </div>
        );
      })}
    </div>
  );
}

function checkKindText(t: ReturnType<typeof useT>, kind: string): string {
  const key = `goal.budget.check.${kind}` as TranslationKey;
  const label = t(key);
  return label === key ? kind : label;
}

const REQ_STATUS_MAP: Record<string, { key: TranslationKey; tone: string }> = {
  proven: { key: "goal.ledger.statusProven", tone: "text-[#3f7d54]" },
  needs_user: { key: "goal.ledger.pendingConfirm", tone: "text-[#a8761f]" },
  failed: { key: "toolRow.status.error", tone: "text-destructive" },
  missing: { key: "goal.ledger.statusMissing", tone: "text-destructive" },
  open: { key: "goal.ledger.statusOpen", tone: "text-fg-subtle" },
};

const VERIFY_RESULT_KEY: Record<string, TranslationKey> = {
  passed: "goal.ledger.statusProven",
  needs_user: "goal.ledger.pendingConfirm",
  failed: "toolRow.status.error",
  superseded: "toolRow.status.stopped",
  void: "chat.wake.cancelled",
};

function CheckDistribution({ items, t }: { items: ThreadGoal["ledger"]["items"]; t: ReturnType<typeof useT> }) {
  if (items.length === 0) return null;
  const counts: Record<string, number> = {};
  for (const item of items) {
    const kind = normalizeCheck(item.check);
    counts[kind] = (counts[kind] ?? 0) + 1;
  }
  const parts = CHECK_KINDS.filter((k) => counts[k] > 0).map((k) => `${checkKindText(t, k)} ${counts[k]}`);
  if (parts.length === 0) return null;
  return (
    <div data-testid="goal-ledger-distribution" className="text-[11px] text-fg-subtle">
      {t("goal.ledger.dist", { summary: parts.join(" · ") })}
    </div>
  );
}

function LastVerificationBanner({
  verification,
  t,
}: {
  verification: GoalLastVerification | null;
  t: ReturnType<typeof useT>;
}) {
  if (!verification) return null;
  const key = VERIFY_RESULT_KEY[verification.result];
  const resultText = key ? t(key) : verification.result;
  return (
    <div data-testid="goal-last-verification" className="flex flex-col gap-0.5 text-[11px] text-fg-subtle">
      <div>{t("goal.ledger.lastVerification", { result: resultText })}</div>
      {verification.failures.length > 0 && (
        <div className="pl-2 font-mono text-destructive">
          {verification.failures.map(formatVerificationFailure).join(" · ")}
        </div>
      )}
    </div>
  );
}

function buildResolvedItems(
  items: ThreadGoal["ledger"]["items"],
  choices: Record<string, string>,
): GoalLedgerItemInput[] {
  return items.map((item) => {
    const picked = item.ambiguous && item.interpretations?.length
      ? (choices[item.id] ?? item.interpretations[0])
      : undefined;
    return {
      id: item.id,
      excerpt: item.excerpt,
      check: normalizeCheck(item.check),
      acceptance: picked ?? item.acceptance ?? item.excerpt,
      source: item.source ?? "objective",
    };
  });
}

function LedgerItemList({
  items,
  t,
}: {
  items: ThreadGoal["ledger"]["items"];
  t: ReturnType<typeof useT>;
}) {
  if (items.length === 0) return null;
  return (
    <ul data-testid="goal-ledger-items" className="flex flex-col gap-0.5">
      {items.map((item) => {
        const meta = REQ_STATUS_MAP[item.status];
        const statusText = meta ? t(meta.key) : item.status;
        return (
          <li key={item.id} className="flex flex-col gap-0.5 text-foreground">
            <div className="flex flex-wrap items-baseline gap-1.5">
              <span className="font-mono font-medium">{item.id}</span>
              <span className="rounded bg-background/70 px-1 text-[11px] text-fg-subtle">
                {checkKindText(t, item.check)}
              </span>
              <span data-testid={`goal-ledger-status-${item.id}`} className={`text-[11px] ${meta?.tone ?? "text-fg-subtle"}`}>
                [{statusText}]
              </span>
              <span>{item.excerpt}</span>
              {item.acceptance && item.acceptance !== item.excerpt && (
                <span className="text-fg-subtle">— {item.acceptance}</span>
              )}
            </div>
            {item.last_failures.length > 0 && (
              <div data-testid={`goal-ledger-failures-${item.id}`} className="pl-4 font-mono text-[11px] text-destructive">
                {item.last_failures.map(formatVerificationFailure).join(" · ")}
              </div>
            )}
          </li>
        );
      })}
    </ul>
  );
}

function buildEditedItems(drafts: DraftRow[]): GoalLedgerItemInput[] {
  return drafts.map((d) => ({
    ...(d.id ? { id: d.id } : {}),
    excerpt: d.excerpt.trim(),
    check: d.check,
    acceptance: d.acceptance.trim(),
    source: d.source ?? "user",
  }));
}

function LedgerHeader({
  ledger,
  terminal,
  isConfirmWait,
  editing,
  busy,
  onConfirm,
  onStartEdit,
}: {
  ledger: ThreadGoal["ledger"];
  terminal: boolean;
  isConfirmWait: boolean;
  editing: boolean;
  busy: boolean;
  onConfirm: () => void;
  onStartEdit: () => void;
}) {
  const t = useT();
  const canConfirm = !terminal && !isConfirmWait && ledger.state === "frozen" && !ledger.confirmed_by_user;
  return (
    <div className="flex flex-wrap items-center justify-between gap-2">
      <div className="flex flex-wrap items-center gap-1.5">
        <span className="font-medium text-foreground">
          {t("goal.ledger.heading", { count: ledger.items.length })}
        </span>
        {ledger.state === "frozen" && (
          <span
            data-testid="goal-ledger-confirm-badge"
            className={ledger.confirmed_by_user ? "text-[#3f7d54]" : "text-[#a8761f]"}
          >
            {ledger.confirmed_by_user ? t("goal.ledger.confirmed") : t("goal.ledger.pendingConfirm")}
          </span>
        )}
      </div>
      <div className="flex items-center gap-1">
        {canConfirm && (
          <Button type="button" size="sm" disabled={busy} onClick={onConfirm} className="h-6 gap-1 px-2 text-xs">
            <Check className="size-3" />
            {t("goal.ledger.confirm")}
          </Button>
        )}
        {!terminal && !editing && (
          <Button type="button" variant="ghost" size="sm" disabled={busy} onClick={onStartEdit} className="h-6 gap-1 px-2 text-xs">
            <Pencil className="size-3" />
            {t("msg.edit")}
          </Button>
        )}
      </div>
    </div>
  );
}

export function GoalLedgerSection({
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
  const [editing, setEditing] = useState(false);
  const [drafts, setDrafts] = useState<DraftRow[]>([]);
  const [choices, setChoices] = useState<Record<string, string>>({});
  const [actionError, setActionError] = useState<string | null>(null);

  const ledger = goal.ledger;
  const terminal = TERMINAL_GOAL_STATUSES.has(goal.status);
  const isConfirmWait = goal.status === "waiting_user" && goal.wait?.kind === "confirm_ledger";
  const ambItems = isConfirmWait ? ambiguousItemsFor(goal) : [];
  const hasFallback = ledger.items.some((item) => item.added_by === "platform");

  async function runLedgerAction(run: () => Promise<unknown>): Promise<boolean> {
    setActionError(null);
    try {
      await onAct(run);
      return true;
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err));
      return false;
    }
  }

  async function saveEdits() {
    if (await runLedgerAction(() => patchGoalLedger(threadId, { confirmed: true, items: buildEditedItems(drafts) }))) {
      setEditing(false);
    }
  }

  return (
    <div data-testid="goal-ledger-section" className="flex flex-col gap-1.5 pt-1">
      <LedgerHeader
        ledger={ledger}
        terminal={terminal}
        isConfirmWait={isConfirmWait}
        editing={editing}
        busy={busy}
        onConfirm={() => void runLedgerAction(() => patchGoalLedger(threadId, { confirmed: true }))}
        onStartEdit={() => {
          setActionError(null);
          setDrafts(toDraftRows(goal));
          setEditing(true);
        }}
      />

      {actionError && (
        <div role="alert" data-testid="goal-ledger-error" className="text-[11px] text-destructive">
          {t("goal.actionFailed")}: {actionError}
        </div>
      )}

      {hasFallback && (
        <div data-testid="goal-ledger-fallback" className="text-[11px] text-[#a8761f]">
          {t("goal.ledger.fallback")}
        </div>
      )}

      {isConfirmWait && (
        <AmbiguityPanel
          items={ambItems}
          choices={choices}
          busy={busy}
          onSelect={(id, opt) => setChoices((prev) => ({ ...prev, [id]: opt }))}
          onConfirm={() =>
            void runLedgerAction(() =>
              patchGoalLedger(threadId, { confirmed: true, items: buildResolvedItems(ledger.items, choices) }),
            )
          }
        />
      )}

      {editing ? (
        <LedgerEditor
          drafts={drafts}
          busy={busy}
          onChange={(idx, patch) => setDrafts((prev) => prev.map((r, i) => (i === idx ? { ...r, ...patch } : r)))}
          onRemove={(idx) => setDrafts((prev) => prev.filter((_, i) => i !== idx))}
          onAdd={() =>
            setDrafts((prev) => [
              ...prev,
              { key: `add-${Date.now()}-${prev.length}`, excerpt: "", check: "artifact", acceptance: "", source: "user" },
            ])
          }
          onSave={() => void saveEdits()}
          onCancel={() => {
            setActionError(null);
            setEditing(false);
          }}
        />
      ) : (
        <>
          <CheckDistribution items={ledger.items} t={t} />
          <LedgerItemList items={ledger.items} t={t} />
        </>
      )}

      <LastVerificationBanner verification={goal.last_verification} t={t} />

      <PendingChangesList
        changes={ledger.pending_changes}
        busy={busy}
        onDismiss={(id) => void runLedgerAction(() => patchGoalLedger(threadId, { dismiss_pending: [id] }))}
      />
    </div>
  );
}
