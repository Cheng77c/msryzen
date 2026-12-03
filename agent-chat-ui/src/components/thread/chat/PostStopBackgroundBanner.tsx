"use client";

import { useT } from "@/i18n";
import type { BackgroundTaskSummary } from "@/lib/background-tasks";

export function PostStopBackgroundBanner({
  isLoading,
  stopped,
  summary,
  onOpenWorkbench,
  onOpenResearch,
}: {
  isLoading: boolean;
  stopped: boolean;
  summary: BackgroundTaskSummary;
  onOpenWorkbench: () => void;
  onOpenResearch: () => void;
}) {
  const t = useT();
  if (isLoading || !stopped || summary.totalCount === 0) return null;

  const targets = Array.from(
    new Set(summary.conversions.map((c) => c.target).filter(Boolean)),
  ).join(", ");

  return (
    <div
      role="status"
      data-testid="post-stop-background-status"
      className="flex flex-wrap items-center gap-x-3 gap-y-1.5 border-b border-line bg-muted/40 px-6 py-2 text-xs text-secondary-foreground"
    >
      <span className="font-medium text-foreground">
        {t("chat.postStop.title")}
      </span>
      {summary.conversions.length > 0 && (
        <span className="text-fg-muted">
          {targets
            ? t("chat.postStop.conversionNote", { targets })
            : t("chat.postStop.conversionNoteGeneric")}
        </span>
      )}
      {(summary.workflowCount > 0 || summary.sweepCount > 0) && (
        <div className="flex items-center gap-2">
          {summary.workflowCount > 0 && (
            <button
              type="button"
              data-testid="post-stop-open-workbench"
              onClick={onOpenWorkbench}
              className="rounded border border-line bg-background px-2 py-0.5 text-xs font-medium text-foreground transition-colors hover:bg-hover focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none"
            >
              {t("chat.postStop.openWorkbench")}
            </button>
          )}
          {summary.sweepCount > 0 && (
            <button
              type="button"
              data-testid="post-stop-open-research"
              onClick={onOpenResearch}
              className="rounded border border-line bg-background px-2 py-0.5 text-xs font-medium text-foreground transition-colors hover:bg-hover focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none"
            >
              {t("chat.postStop.openResearch")}
            </button>
          )}
        </div>
      )}
    </div>
  );
}
