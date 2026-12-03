"use client";

import { useEffect, useRef, useState } from "react";
import { toast } from "sonner";

import { Button } from "@/components/ui/button";
import { useJobsT, type JobsKey, type JobsT } from "@/i18n/jobs";
import type { FocusJob } from "@/lib/thread-activity";
import { cn } from "@/lib/utils";
import { useThreadActivity } from "@/providers/ThreadActivity";

import type { DockTabProps } from "../shell/dock-types";
import {
  CANCELLABLE_JOB_STATES,
  cancelJob,
  useCorrectedElapsed,
  useJobLog,
} from "./jobs-api";
import { LogTerminal } from "./log-terminal";

const KIND_KEYS: Record<string, JobsKey> = {
  workflow: "jobs.kind.workflow",
  conversion: "jobs.kind.conversion",
  autosearch: "jobs.kind.autosearch",
  bash: "jobs.kind.bash",
  subagent: "jobs.kind.subagent",
};

const STATE_KEYS: Record<string, JobsKey> = {
  QUEUED: "jobs.state.QUEUED",
  RUNNING: "jobs.state.RUNNING",
  NEEDS_DECISION: "jobs.state.NEEDS_DECISION",
  CANCEL_REQUESTED: "jobs.state.CANCEL_REQUESTED",
  COMPLETED: "jobs.state.COMPLETED",
  FAILED: "jobs.state.FAILED",
  CANCELLED: "jobs.state.CANCELLED",
  INTERRUPTED: "jobs.state.INTERRUPTED",
  PAUSED: "jobs.state.PAUSED",
  AWAITING_APPROVAL: "jobs.state.AWAITING_APPROVAL",
};

function translateKind(t: JobsT, kind: string): string {
  return t(KIND_KEYS[kind] ?? "jobs.kind.other");
}

function translateState(t: JobsT, state: string, errorCode?: string | null): string {
  const base = state in STATE_KEYS ? t(STATE_KEYS[state]) : state || t("jobs.state.unknown");
  return errorCode ? `${base} · ${errorCode}` : base;
}

function JobRow({
  job,
  threadId,
  clockOffsetMs,
  logSelected,
  highlighted,
  onToggleLog,
  onCancelled,
}: {
  job: FocusJob;
  threadId: string | null;
  clockOffsetMs: number;
  logSelected: boolean;
  highlighted: boolean;
  onToggleLog: (id: string) => void;
  onCancelled: () => Promise<void>;
}) {
  const t = useJobsT();
  const rowRef = useRef<HTMLDivElement | null>(null);
  const [confirming, setConfirming] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const startIso = job.started_at ?? job.submitted_at ?? null;
  const elapsed = useCorrectedElapsed(startIso, job.ended_at ?? null, job.state, clockOffsetMs);
  const label = job.label || job.id;
  const canCancel = CANCELLABLE_JOB_STATES.has(job.state);

  useEffect(() => {
    if (highlighted) {
      rowRef.current?.scrollIntoView?.({ block: "nearest", behavior: "smooth" });
    }
  }, [highlighted]);

  async function handleConfirmCancel() {
    if (submitting) return;
    setSubmitting(true);
    try {
      await cancelJob(job.id, threadId);
      toast.success(t("jobs.cancel.done"));
      setConfirming(false);
      await onCancelled();
    } catch (err) {
      toast.error(t("jobs.cancel.failed"), {
        description: err instanceof Error ? err.message : String(err),
      });
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div
      ref={rowRef}
      data-testid={`job-row-${job.id}`}
      data-highlighted={highlighted ? "true" : undefined}
      className={cn(
        "flex flex-col gap-2 rounded-lg border bg-card p-3 transition-colors",
        highlighted ? "border-brand ring-2 ring-brand/40" : "border-line",
      )}
    >
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0 flex-1">
          <div className="truncate text-sm font-medium text-foreground">{label}</div>
          <div className="mt-1 flex flex-wrap items-center gap-x-2.5 gap-y-1 text-xs text-fg-muted">
            <span>{translateKind(t, job.kind)}</span>
            <span>{translateState(t, job.state, job.error_code)}</span>
            <span className="tabular-nums">{t("jobs.elapsed", { time: elapsed })}</span>
            <span>{job.will_wake ? t("jobs.willWake") : t("jobs.noWake")}</span>
          </div>
        </div>
        <div className="flex shrink-0 items-center gap-1.5">
          <Button
            type="button"
            variant={logSelected ? "default" : "outline"}
            size="sm"
            data-testid={`job-log-${job.id}`}
            onClick={() => onToggleLog(job.id)}
          >
            {t("jobs.action.log")}
          </Button>
          {canCancel && (
            <Button
              type="button"
              variant="outline"
              size="sm"
              data-testid={`job-cancel-${job.id}`}
              disabled={submitting}
              onClick={() => setConfirming(true)}
            >
              {t("jobs.action.cancel")}
            </Button>
          )}
        </div>
      </div>

      {confirming && (
        <div
          role="region"
          className="flex flex-wrap items-center justify-between gap-2 rounded-md bg-hover px-2.5 py-2 text-xs"
        >
          <span className="text-foreground">{t("jobs.cancel.confirmPrompt", { label })}</span>
          <div className="flex items-center gap-1.5">
            <Button
              type="button"
              variant="outline"
              size="sm"
              disabled={submitting}
              onClick={() => setConfirming(false)}
            >
              {t("jobs.cancel.abort")}
            </Button>
            <Button
              type="button"
              variant="destructive"
              size="sm"
              data-testid={`job-cancel-confirm-${job.id}`}
              disabled={submitting}
              onClick={() => void handleConfirmCancel()}
            >
              {t("jobs.cancel.confirm")}
            </Button>
          </div>
        </div>
      )}
    </div>
  );
}

function renderLogBody(t: JobsT, log: ReturnType<typeof useJobLog>) {
  if (log.loading && log.lines.length === 0) {
    return <div className="p-3 text-xs text-fg-muted">{t("jobs.log.loading")}</div>;
  }
  if (log.lines.length === 0) {
    return <div className="p-3 text-xs text-fg-muted">{t("jobs.log.empty")}</div>;
  }
  return (
    <div className="min-h-0 flex-1 p-2">
      <LogTerminal logs={log.lines} fill className="h-full" />
    </div>
  );
}

function JobLogDrawer({
  job,
  threadId,
  active,
  onClose,
}: {
  job: FocusJob;
  threadId: string | null;
  active: boolean;
  onClose: () => void;
}) {
  const t = useJobsT();
  const log = useJobLog(job.id, active, threadId);
  const label = job.label || job.id;

  return (
    <div
      data-testid="job-log-drawer"
      className="flex min-h-0 flex-1 flex-col border-t border-line bg-card"
    >
      <div className="flex shrink-0 items-center justify-between gap-2 border-b border-line px-3 py-2 text-xs">
        <div className="flex min-w-0 items-center gap-2">
          <span className="truncate font-medium text-foreground">
            {t("jobs.log.title", { label })}
          </span>
          {log.done && (
            <span className="shrink-0 rounded bg-hover px-1.5 py-0.5 text-[11px] text-fg-muted">
              {t("jobs.log.done")}
            </span>
          )}
        </div>
        <Button type="button" variant="ghost" size="sm" onClick={onClose}>
          {t("jobs.action.closeLog")}
        </Button>
      </div>
      {log.error && (
        <p role="alert" className="px-3 pt-2 text-xs text-danger">
          {t("jobs.log.error", { error: log.error })}
        </p>
      )}
      {renderLogBody(t, log)}
    </div>
  );
}

/** Background jobs dock tab for the current conversation (§9.1). */
export function JobsTab({ threadId, active, params }: DockTabProps) {
  const t = useJobsT();
  const { focus, clockOffsetMs, refreshFocus } = useThreadActivity();
  const jobs = focus?.jobs ?? [];
  const ownerThreadId = threadId ?? focus?.thread_id ?? null;
  const focusedJobId = params?.job?.trim() || null;
  const [logJobId, setLogJobId] = useState<string | null>(null);
  const logJob = jobs.find((j) => j.id === logJobId) ?? null;

  const toggleLog = (id: string) =>
    setLogJobId((prev) => (prev === id ? null : id));

  if (jobs.length === 0) {
    return (
      <div className="flex flex-1 items-center justify-center p-6 text-xs text-fg-muted">
        {t("jobs.empty")}
      </div>
    );
  }

  return (
    <div className="flex h-full min-h-0 flex-col bg-background">
      <div className="flex flex-col gap-2 overflow-y-auto p-3">
        {jobs.map((job) => (
          <JobRow
            key={job.id}
            job={job}
            threadId={ownerThreadId}
            clockOffsetMs={clockOffsetMs ?? 0}
            logSelected={logJob?.id === job.id}
            highlighted={focusedJobId !== null && job.id === focusedJobId}
            onToggleLog={toggleLog}
            onCancelled={refreshFocus}
          />
        ))}
      </div>
      {logJob && (
        <JobLogDrawer
          job={logJob}
          threadId={ownerThreadId}
          active={active}
          onClose={() => setLogJobId(null)}
        />
      )}
    </div>
  );
}
