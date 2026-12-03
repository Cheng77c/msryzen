"use client";

import { AlertTriangle } from "lucide-react";
import { useState } from "react";

import { Button } from "@/components/ui/button";
import { useAttentionT, type AttentionKey, type AttentionT } from "@/i18n/attention";
import { formatBytes } from "@/lib/session-delete";
import { useThreadActivity } from "@/providers/ThreadActivity";

const DISMISSED_KEY = "msryzen.attention.dismissed.v1";
const MAX_DISMISSED = 100;

type AttentionCardProps = {
  threadId: string | null;
  onStop: () => void;
};

type TopEntry = {
  path: string;
  bytes: number;
};

const NUMERIC_THRESHOLD_KEYS: Record<string, { title: AttentionKey; body: AttentionKey }> = {
  repeated_call: { title: "attention.kind.repeated_call.title", body: "attention.kind.repeated_call.body" },
  ping_pong: { title: "attention.kind.ping_pong.title", body: "attention.kind.ping_pong.body" },
  no_progress: { title: "attention.kind.no_progress.title", body: "attention.kind.no_progress.body" },
  long_segment: { title: "attention.kind.long_segment.title", body: "attention.kind.long_segment.body" },
  wake_idle: { title: "attention.kind.wake_idle.title", body: "attention.kind.wake_idle.body" },
  token_heavy: { title: "attention.kind.token_heavy.title", body: "attention.kind.token_heavy.body" },
  context_pressure: { title: "attention.kind.context_pressure.title", body: "attention.kind.context_pressure.body" },
  model_unavailable: { title: "attention.kind.model_unavailable.title", body: "attention.kind.model_unavailable.body" },
};

const DISK_DIR_KEYS: Record<string, { title: AttentionKey; body: AttentionKey }> = {
  disk_scratch_over: { title: "attention.kind.disk_scratch_over.title", body: "attention.kind.disk_scratch_over.body" },
  disk_state_over: { title: "attention.kind.disk_state_over.title", body: "attention.kind.disk_state_over.body" },
};

const loadDismissedIds = (): Set<string> => {
  try {
    if (typeof window === "undefined") return new Set();
    const raw = window.localStorage.getItem(DISMISSED_KEY);
    if (!raw) return new Set();
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) return new Set();
    return new Set(parsed.filter((item): item is string => typeof item === "string" && item.length > 0));
  } catch {
    return new Set();
  }
};

const saveDismissedIds = (ids: ReadonlySet<string>): void => {
  try {
    if (typeof window === "undefined") return;
    const bounded = Array.from(ids).slice(-MAX_DISMISSED);
    window.localStorage.setItem(DISMISSED_KEY, JSON.stringify(bounded));
  } catch {
    // Storage may be unavailable or full in private browsing; in-session state still hides the card.
  }
};

const strFact = (value: unknown): string => (typeof value === "string" && value.trim() ? value : "—");

const numFact = (value: unknown): string => {
  if (typeof value === "number" && Number.isFinite(value)) return value.toLocaleString();
  return typeof value === "string" && value.trim() ? value : "—";
};

const byteFact = (value: unknown): string =>
  typeof value === "number" && Number.isFinite(value) && value >= 0 ? formatBytes(value) : "—";

const extractTopFiles = (facts: Record<string, unknown>): TopEntry[] => {
  if (!Array.isArray(facts.top)) return [];
  const entries: TopEntry[] = [];
  for (const item of facts.top) {
    if (!item || typeof item !== "object") continue;
    const rec = item as Record<string, unknown>;
    if (typeof rec.path !== "string" || typeof rec.bytes !== "number" || !Number.isFinite(rec.bytes)) continue;
    entries.push({ path: rec.path, bytes: rec.bytes });
  }
  return entries;
};

const formatAttentionCopy = (
  t: AttentionT,
  kind: string,
  facts: Record<string, unknown>,
): { title: string; body: string } => {
  const numericSpec = NUMERIC_THRESHOLD_KEYS[kind];
  if (numericSpec) {
    return {
      title: t(numericSpec.title),
      body: t(numericSpec.body, { value: numFact(facts.value), threshold: numFact(facts.threshold) }),
    };
  }
  const diskSpec = DISK_DIR_KEYS[kind];
  if (diskSpec) {
    return {
      title: t(diskSpec.title),
      body: t(diskSpec.body, {
        scope: strFact(facts.scope),
        used: byteFact(facts.used_bytes ?? facts.value),
        limit: byteFact(facts.limit_bytes ?? facts.threshold),
      }),
    };
  }
  if (kind === "disk_volume_low") {
    return {
      title: t("attention.kind.disk_volume_low.title"),
      body: t("attention.kind.disk_volume_low.body", {
        free: byteFact(facts.free_bytes ?? facts.value),
        total: byteFact(facts.total_bytes),
        limit: byteFact(facts.limit_bytes ?? facts.threshold),
      }),
    };
  }
  if (kind === "step_limit") {
    return { title: t("attention.kind.step_limit.title"), body: t("attention.kind.step_limit.body") };
  }
  return { title: t("attention.kind.unknown.title"), body: t("attention.kind.unknown.body") };
};

function AttentionDetails({
  topFiles,
  incomplete,
  t,
}: {
  topFiles: TopEntry[];
  incomplete: boolean;
  t: AttentionT;
}) {
  if (topFiles.length === 0 && !incomplete) return null;
  return (
    <div className="flex flex-col gap-1 pl-5 text-[11px] text-fg-subtle">
      {incomplete && <div>{t("attention.incomplete")}</div>}
      {topFiles.length > 0 && (
        <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5">
          <span>{t("attention.topFiles")}</span>
          {topFiles.map((entry) => (
            <span key={entry.path} className="font-mono text-foreground">
              {entry.path} ({formatBytes(entry.bytes)})
            </span>
          ))}
        </div>
      )}
    </div>
  );
}

function AttentionActions({
  actions,
  onDismiss,
  onStop,
  t,
}: {
  actions: string[];
  onDismiss: () => void;
  onStop: () => void;
  t: AttentionT;
}) {
  const uniqueActions = Array.from(new Set(actions));
  return (
    <div className="flex shrink-0 items-center gap-1.5">
      {uniqueActions.map((actionId) => {
        if (actionId === "dismiss") {
          return (
            <Button key={actionId} type="button" variant="ghost" size="sm" onClick={onDismiss} className="h-6 px-2 text-xs">
              {t("attention.action.dismiss")}
            </Button>
          );
        }
        if (actionId === "stop") {
          return (
            <Button
              key={actionId}
              type="button"
              variant="outline"
              size="sm"
              onClick={onStop}
              className="h-6 border-line px-2 text-xs text-destructive hover:text-destructive"
            >
              {t("attention.action.stop")}
            </Button>
          );
        }
        return null;
      })}
    </div>
  );
}

export function AttentionCard({ threadId, onStop }: AttentionCardProps) {
  const t = useAttentionT();
  const { focus } = useThreadActivity();
  const [dismissedIds, setDismissedIds] = useState<ReadonlySet<string>>(() => loadDismissedIds());

  const matchesThread = Boolean(threadId && focus && (!focus.thread_id || focus.thread_id === threadId));
  const attention = matchesThread ? (focus?.attention ?? null) : null;
  const dismissKey = threadId && attention ? `${threadId}:${attention.id}` : "";
  if (!attention || attention.source !== "chat" || dismissedIds.has(dismissKey)) return null;

  const facts = attention.facts && typeof attention.facts === "object" ? attention.facts : {};
  const actions = Array.isArray(attention.actions) ? attention.actions : [];
  const copy = formatAttentionCopy(t, attention.kind, facts);
  const topFiles = extractTopFiles(facts);
  const incomplete = facts.incomplete === true;

  const handleDismiss = () => {
    setDismissedIds((prev) => {
      const next = new Set(prev);
      next.add(dismissKey);
      saveDismissedIds(next);
      return next;
    });
  };

  return (
    <div
      role="status"
      data-testid="attention-card"
      data-attention-id={attention.id}
      data-attention-kind={attention.kind}
      className="mx-auto flex w-full max-w-[min(47.5rem,100%)] flex-col gap-1.5 rounded-xl border border-[#a8761f]/40 bg-[#a8761f]/5 px-3 py-2 text-xs text-fg-muted"
    >
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="flex min-w-0 flex-1 items-start gap-1.5">
          <AlertTriangle className="mt-0.5 size-3.5 shrink-0 text-[#a8761f]" aria-hidden />
          <div className="min-w-0 flex-1">
            <div className="flex flex-wrap items-center gap-1.5 font-medium text-foreground">
              <span className="text-[#a8761f]">{t("attention.badge")}</span>
              <span>·</span>
              <span>{copy.title}</span>
            </div>
            <div className="mt-0.5 text-fg-muted">{copy.body}</div>
          </div>
        </div>
        <AttentionActions actions={actions} onDismiss={handleDismiss} onStop={onStop} t={t} />
      </div>
      <AttentionDetails topFiles={topFiles} incomplete={incomplete} t={t} />
    </div>
  );
}
