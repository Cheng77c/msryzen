import { Message } from "@langchain/langgraph-sdk";
import {
  CheckCircle2,
  CircleSlash,
  PauseCircle,
  TriangleAlert,
  type LucideIcon,
} from "lucide-react";

import { useT } from "@/i18n";
import { HIDDEN_SYSTEM_EVENT_TYPES, readSystemEvent } from "@/lib/background-tasks";
import { cn } from "@/lib/utils";
import { SubagentResultCard } from "./ToolProgressView";
import { parseSubagentResultSummary, type SubagentResultInfo } from "./tool-progress";

export type WakeNoticeKind = "run_wake" | "run_needs_decision" | "run_interrupted";
export type WakeStatus = "succeeded" | "failed" | "cancelled";

export type WakeNotice = {
  kind: WakeNoticeKind;
  jobKind: string | null;
  status: WakeStatus;
  name: string;
  count: number;
  subagentResult?: SubagentResultInfo;
};

const SUCCEEDED_STATUSES = new Set(["COMPLETED", "CONVERTED"]);
const CANCELLED_STATUSES = new Set(["CANCELLED", "CANCELED", "ABORTED"]);

function normalizeWakeStatus(raw: unknown): WakeStatus {
  const upper = typeof raw === "string" ? raw.trim().toUpperCase() : "";
  if (SUCCEEDED_STATUSES.has(upper)) return "succeeded";
  if (CANCELLED_STATUSES.has(upper)) return "cancelled";
  return "failed";
}

/**
 * Parse structured `additional_kwargs.system_event` on a system wake message.
 * Body text is written for the model and must never be rendered or parsed.
 */
export function wakeNoticeOf(m: Message): WakeNotice | null {
  if (m.type !== "human") return null;
  const ev = readSystemEvent(m);
  if (!ev) return null;
  if (typeof ev.event === "string" && HIDDEN_SYSTEM_EVENT_TYPES.has(ev.event)) {
    return null;
  }
  if (
    ev.kind !== "run_wake" &&
    ev.kind !== "run_needs_decision" &&
    ev.kind !== "run_interrupted"
  ) {
    return null;
  }
  const jobKind = typeof ev.job_kind === "string" && ev.job_kind ? ev.job_kind : null;
  const name = typeof ev.name === "string" ? ev.name.trim() : "";
  const count = typeof ev.count === "number" && ev.count > 0 ? ev.count : 1;
  const subagentResult =
    jobKind === "subagent"
      ? parseSubagentResultSummary((ev as Record<string, unknown>).subagent_result)
      : null;
  return {
    kind: ev.kind,
    jobKind,
    status: normalizeWakeStatus(ev.status),
    name,
    count,
    ...(subagentResult ? { subagentResult } : {}),
  };
}

const STATUS_STYLE: Record<WakeStatus, { Icon: LucideIcon; tone: string }> = {
  succeeded: { Icon: CheckCircle2, tone: "text-success" },
  failed: { Icon: TriangleAlert, tone: "text-danger" },
  cancelled: { Icon: CircleSlash, tone: "text-fg-muted" },
};

const KIND_STYLE: Record<
  Exclude<WakeNoticeKind, "run_wake">,
  { Icon: LucideIcon; tone: string; dataStatus: string }
> = {
  run_needs_decision: {
    Icon: PauseCircle,
    tone: "text-warning",
    dataStatus: "needs_decision",
  },
  run_interrupted: {
    Icon: TriangleAlert,
    tone: "text-warning",
    dataStatus: "interrupted",
  },
};

function resolveWakeAppearance(notice: WakeNotice): {
  Icon: LucideIcon;
  tone: string;
  dataStatus: string;
} {
  if (notice.kind === "run_wake") {
    const style = STATUS_STYLE[notice.status];
    return { Icon: style.Icon, tone: style.tone, dataStatus: notice.status };
  }
  return KIND_STYLE[notice.kind];
}

function formatWakeLabel(
  notice: WakeNotice,
  t: ReturnType<typeof useT>,
): string {
  const statusLabel = t(`chat.wake.${notice.status}`);
  if (notice.kind === "run_needs_decision") {
    return notice.name
      ? t("chat.wake.needsDecision", { name: notice.name })
      : t("chat.wake.needsDecisionUnnamed");
  }
  if (notice.kind === "run_interrupted") {
    return notice.name
      ? t("chat.wake.interrupted", { name: notice.name })
      : t("chat.wake.interruptedUnnamed");
  }
  if (notice.jobKind === "subagent" && notice.count <= 1) {
    if (notice.status === "succeeded") {
      return notice.name
        ? t("chat.wake.subagent", { name: notice.name })
        : t("chat.wake.subagentUnnamed");
    }
    return notice.name
      ? t("chat.wake.subagentFailed", { name: notice.name, status: statusLabel })
      : t("chat.wake.subagentFailedUnnamed", { status: statusLabel });
  }
  if (notice.count > 1) {
    return t("chat.wake.doneMany", { n: notice.count, status: statusLabel });
  }
  return notice.name
    ? t("chat.wake.done", { name: notice.name, status: statusLabel })
    : t("chat.wake.doneUnnamed", { status: statusLabel });
}

export function WakeDivider({ notice }: { notice: WakeNotice }) {
  const t = useT();
  const { Icon, tone, dataStatus } = resolveWakeAppearance(notice);
  const label = formatWakeLabel(notice, t);
  return (
    <>
      <div
        role="status"
        data-testid="wake-divider"
        data-kind={notice.kind}
        data-status={dataStatus}
        className="my-2 flex w-full items-center gap-3 text-xs text-fg-muted"
      >
        <span className="h-px flex-1 bg-line" />
        <span className={cn("flex items-center gap-1.5 text-center", tone)}>
          <Icon className="size-3.5 shrink-0" aria-hidden />
          {label}
        </span>
        <span className="h-px flex-1 bg-line" />
      </div>
      {notice.subagentResult && (
        <SubagentResultCard result={notice.subagentResult} className="mb-2" />
      )}
    </>
  );
}
