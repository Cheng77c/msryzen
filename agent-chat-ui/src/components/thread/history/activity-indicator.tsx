// 侧栏对话行与折叠组头右侧的运行状态标记：运行中（小旋转，减弱动效时静止）、待批准、出错、有新结果（圆点）。
"use client";

import { CircleAlert, CircleX, LoaderCircle } from "lucide-react";

import { useActivityT, type ActivityKey } from "@/i18n/activity";
import type { RowState } from "@/lib/thread-activity";

const LABEL: Record<Exclude<RowState, "idle">, ActivityKey> = {
  running: "activity.running",
  approval: "activity.approval",
  error: "activity.error",
  unread: "activity.unread",
};

/** 标记的无障碍文本键；组头的运行中与新结果用「组内……」的说法。 */
export function activityLabelKey(state: Exclude<RowState, "idle">, group?: boolean): ActivityKey {
  if (group && state === "running") return "activity.groupRunning";
  if (group && state === "unread") return "activity.groupUnread";
  return LABEL[state];
}

export function ActivityMark({ state, group }: { state: RowState; group?: boolean }) {
  const t = useActivityT();
  if (state === "idle") return null;
  const label = t(activityLabelKey(state, group));
  return (
    <span
      role="img"
      aria-label={label}
      title={label}
      data-testid={group ? "group-activity" : "thread-activity"}
      data-state={state}
      className="flex size-4 shrink-0 items-center justify-center"
    >
      {state === "running" ? (
        <LoaderCircle className="size-3.5 animate-spin text-fg-muted motion-reduce:animate-none" strokeWidth={1.6} aria-hidden />
      ) : state === "approval" ? (
        <CircleAlert className="size-3.5 text-warning" strokeWidth={1.6} aria-hidden />
      ) : state === "error" ? (
        <CircleX className="size-3.5 text-danger" strokeWidth={1.6} aria-hidden />
      ) : (
        <span className="size-2 rounded-full bg-foreground" aria-hidden />
      )}
    </span>
  );
}

/** 折叠组头的汇总：有待批准的先提示待批准，其次运行中，其次有新结果（含未读的出错结果）。 */
export function groupState(rows: Array<{ state: RowState; unread: boolean }>): RowState {
  if (rows.some((r) => r.state === "approval")) return "approval";
  if (rows.some((r) => r.state === "running")) return "running";
  if (rows.some((r) => r.unread)) return "unread";
  return "idle";
}
