"use client";

import {
  AlertCircle,
  ArrowUpRight,
  CheckCircle2,
  Clock,
  HelpCircle,
  XCircle,
  type LucideIcon,
} from "lucide-react";

import { useJobsT } from "@/i18n/jobs";
import { cn } from "@/lib/utils";
import { useJobOpen } from "../chat/job-open-context";
import type { ToolRun } from "./tool-calls";
import {
  formatSubagentResultText,
  formatToolProgress,
  parseBackgroundReceipt,
  parseSubagentResult,
  useToolProgress,
  type SubagentResultInfo,
} from "./tool-progress";

type ResultVisual = {
  Icon: LucideIcon;
  tone: string;
  border: string;
};

const DEFAULT_VISUAL: ResultVisual = {
  Icon: Clock,
  tone: "text-fg-muted",
  border: "border-line",
};

const RESULT_VISUALS: Record<string, ResultVisual> = {
  ready_to_register: {
    Icon: CheckCircle2,
    tone: "text-success",
    border: "border-success/30",
  },
  needs_user: {
    Icon: HelpCircle,
    tone: "text-warning",
    border: "border-warning/30",
  },
  needs_parent: {
    Icon: AlertCircle,
    tone: "text-warning",
    border: "border-warning/30",
  },
  cannot_integrate: {
    Icon: XCircle,
    tone: "text-danger",
    border: "border-danger/30",
  },
  partial: {
    Icon: Clock,
    tone: "text-fg-muted",
    border: "border-line",
  },
};

type SubagentResultCardProps = {
  result: SubagentResultInfo;
  className?: string;
};

export function SubagentResultCard({ result, className }: SubagentResultCardProps) {
  const t = useJobsT();
  const visual = RESULT_VISUALS[result.status] ?? DEFAULT_VISUAL;
  const Icon = visual.Icon;
  const text = formatSubagentResultText(result, t);

  return (
    <div
      data-testid="subagent-result-card"
      data-status={result.status}
      className={cn(
        "flex items-center gap-2 rounded-md border bg-card px-2.5 py-1.5 text-xs text-foreground",
        visual.border,
        className,
      )}
    >
      <Icon aria-hidden className={cn("size-3.5 shrink-0", visual.tone)} />
      <span className="min-w-0 truncate">{text}</span>
    </div>
  );
}

type ToolProgressViewProps = {
  run: ToolRun;
};

export function ToolProgressView({ run }: ToolProgressViewProps) {
  const t = useJobsT();
  const openJob = useJobOpen();
  const bg = parseBackgroundReceipt(run.result?.content);
  const subResult = bg === null ? parseSubagentResult(run.result?.content) : null;
  const progress = useToolProgress(run.call.id, run.status === "running" && bg === null);

  if (bg !== null) {
    const canJump = Boolean(openJob && bg.jobId);
    return (
      <div
        data-testid="tool-backgrounded"
        data-job-id={bg.jobId ?? undefined}
        className="ml-6 mt-1 flex items-center gap-2 text-xs text-fg-muted"
      >
        <span>{t("toolProgress.backgrounded")}</span>
        {canJump && (
          <button
            type="button"
            data-testid="tool-backgrounded-link"
            onClick={() => openJob?.(bg.jobId!)}
            className="inline-flex items-center gap-0.5 font-medium text-brand hover:underline focus-visible:ring-2 focus-visible:ring-line-strong focus-visible:outline-none"
          >
            {t("toolProgress.viewInJobs")}
            <ArrowUpRight aria-hidden className="size-3" />
          </button>
        )}
      </div>
    );
  }

  if (subResult !== null) {
    return <SubagentResultCard result={subResult} className="ml-6 mt-1" />;
  }

  if (progress === null) return null;
  const formatted = formatToolProgress(progress, t);
  if (formatted === null) return null;

  if (formatted.kind === "bash") {
    return (
      <pre
        data-testid="tool-progress-bash"
        className="ml-6 mt-1 max-h-48 min-w-0 overflow-auto rounded-md bg-muted px-2.5 py-1.5 font-mono text-[11.5px] leading-[1.45] break-words whitespace-pre-wrap text-fg-muted"
      >
        {formatted.lines.join("\n")}
      </pre>
    );
  }

  return (
    <p
      data-testid="tool-progress-line"
      className="ml-6 mt-0.5 truncate text-xs text-fg-muted"
    >
      {formatted.text}
    </p>
  );
}
