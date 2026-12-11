"use client";

import React, { useState } from "react";
import { AlertTriangle, ExternalLink, Loader2, X } from "lucide-react";
import { toast } from "sonner";

import { Button } from "@/components/ui/button";
import { useToolSetupT } from "@/i18n/tool-setup";
import {
  formatBytes,
  isSafeHttpUrl,
  isTaskActive,
  type ToolTaskSnapshot,
} from "@/lib/tool-registry/setup";
import { taskSuiteIds } from "@/lib/tool-registry/setup-guided";
import { STAGE_LABEL_KEY, describeSetupError, displayToolName } from "./tool-setup-helpers";

type ToolsTaskProgressBannerProps = {
  tasks: readonly ToolTaskSnapshot[];
  onCancel: (taskId: string) => Promise<unknown> | void;
  onRetry?: (task: ToolTaskSnapshot) => void;
  floating?: boolean;
};

type TaskRowProps = {
  task: ToolTaskSnapshot;
  busy: boolean;
  onCancel: (taskId: string) => void;
  onDismiss: (taskId: string) => void;
  onRetry?: (task: ToolTaskSnapshot) => void;
};

function percentFor(task: ToolTaskSnapshot): number | null {
  if (!task.total_bytes || task.total_bytes <= 0) return null;
  const raw = Math.round((task.downloaded_bytes / task.total_bytes) * 100);
  return Math.max(0, Math.min(100, raw));
}

function TaskProgressRow({ task, busy, onCancel, onDismiss, onRetry }: TaskRowProps) {
  const t = useToolSetupT();
  const active = isTaskActive(task);
  const pct = percentFor(task);
  const label = taskSuiteIds(task).map((name) => displayToolName(name, t)).join(", ");
  const stageText = t(STAGE_LABEL_KEY[task.stage] ?? "setup.task.stage.queued");

  if (active) {
    return (
      <div
        data-testid={`task-row-${task.task_id}`}
        className="flex flex-wrap items-center gap-3 rounded-lg border border-line bg-card px-3 py-2 text-[13px]"
      >
        <Loader2 className="size-4 shrink-0 animate-spin text-brand" aria-hidden />
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-2">
            <span className="font-medium text-foreground">{label}</span>
            <span className="text-[12px] text-fg-muted">{stageText}</span>
            {pct !== null && (
              <span className="font-mono text-[12px] text-fg-muted tabular-nums">
                {pct}% ({formatBytes(task.downloaded_bytes)} / {formatBytes(task.total_bytes ?? 0)})
              </span>
            )}
          </div>
          <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-muted">
            <div
              className={pct === null ? "h-full w-1/3 animate-pulse rounded-full bg-brand" : "h-full rounded-full bg-brand transition-[width]"}
              style={pct === null ? undefined : { width: `${pct}%` }}
            />
          </div>
        </div>
        <Button
          type="button"
          variant="outline"
          size="sm"
          disabled={busy}
          data-testid={`task-cancel-${task.task_id}`}
          onClick={() => onCancel(task.task_id)}
        >
          {t("setup.task.cancel")}
        </Button>
      </div>
    );
  }

  return (
    <div
      data-testid={`task-row-${task.task_id}`}
      role="alert"
      className="flex flex-wrap items-start gap-3 rounded-lg border border-destructive/30 bg-destructive/10 px-3 py-2 text-[13px]"
    >
      <AlertTriangle className="mt-0.5 size-4 shrink-0 text-destructive" aria-hidden />
      <div className="min-w-0 flex-1 space-y-0.5">
        <div className="font-medium text-foreground">
          {label} · {stageText}
        </div>
        {task.message && <div className="text-[12px] text-destructive">{task.message}</div>}
        {task.next_step && <div className="text-[12px] text-fg-muted">{task.next_step}</div>}
        {isSafeHttpUrl(task.official_url) && (
          <a
            href={task.official_url}
            target="_blank"
            rel="noreferrer noopener"
            className="inline-flex items-center gap-1 text-[12px] text-brand underline"
          >
            {t("setup.restricted.officialLink")}
            <ExternalLink className="size-3" aria-hidden />
          </a>
        )}
      </div>
      <div className="flex items-center gap-1.5">
        {onRetry && (
          <Button type="button" variant="outline" size="sm" onClick={() => onRetry(task)}>
            {t("setup.task.retry")}
          </Button>
        )}
        <Button
          type="button"
          variant="ghost"
          size="sm"
          aria-label={t("setup.task.dismiss")}
          onClick={() => onDismiss(task.task_id)}
        >
          <X className="size-4" aria-hidden />
        </Button>
      </div>
    </div>
  );
}

export function ToolsTaskProgressBanner({
  tasks,
  onCancel,
  onRetry,
  floating = false,
}: ToolsTaskProgressBannerProps) {
  const t = useToolSetupT();
  const [dismissed, setDismissed] = useState<Record<string, boolean>>({});
  const [cancelling, setCancelling] = useState<Record<string, boolean>>({});

  const visible = tasks.filter(
    (task) => isTaskActive(task) || (task.status === "failed" && !dismissed[task.task_id]),
  );

  if (visible.length === 0) return null;

  const handleCancel = (taskId: string) => {
    if (cancelling[taskId]) return;
    setCancelling((prev) => ({ ...prev, [taskId]: true }));
    void Promise.resolve(onCancel(taskId))
      .catch((err) => {
        toast.error(describeSetupError(err, t).message);
      })
      .finally(() => {
        setCancelling(({ [taskId]: _done, ...rest }) => rest);
      });
  };

  const handleDismiss = (taskId: string) => {
    setDismissed((prev) => ({ ...prev, [taskId]: true }));
  };

  if (floating) {
    return (
      <div
        role="status"
        aria-label={t("setup.task.bannerTitle")}
        data-testid="tools-task-progress-banner"
        className="pointer-events-none fixed inset-x-0 top-[calc(var(--titlebar-h,0px)+0.5rem)] z-40 flex justify-center px-4"
      >
        <div className="pointer-events-auto flex w-[min(40rem,calc(100vw-2rem))] flex-col gap-2 rounded-lg border border-line bg-surface-2 p-2 shadow-md">
          {visible.map((task) => (
            <TaskProgressRow
              key={task.task_id}
              task={task}
              busy={Boolean(cancelling[task.task_id])}
              onCancel={handleCancel}
              onDismiss={handleDismiss}
              onRetry={onRetry}
            />
          ))}
        </div>
      </div>
    );
  }

  return (
    <div
      role="status"
      aria-label={t("setup.task.bannerTitle")}
      data-testid="tools-task-progress-banner"
      className="flex flex-col gap-2 border-b border-line bg-surface-2 px-4 py-2"
    >
      {visible.map((task) => (
        <TaskProgressRow
          key={task.task_id}
          task={task}
          busy={Boolean(cancelling[task.task_id])}
          onCancel={handleCancel}
          onDismiss={handleDismiss}
          onRetry={onRetry}
        />
      ))}
    </div>
  );
}
