"use client";

/**
 * 计划清单的紧凑形态：输入框上方的计划托盘、聊天流里「更新计划」行的展开区共用。
 * 计划标签页（`tabs/PlanTab.tsx`）是完整形态，不走这里。
 *
 * 状态靠图标形状与文字区分（文字在 `aria-label` 与 `title` 上），不单靠颜色；
 * 已完成变灰、已跳过加删除线、进行中加粗——照 Codex `history_cell/plans.rs` 的做法。
 */
import { Check, Circle, CircleDot, CircleX, MinusCircle, PauseCircle, type LucideIcon } from "lucide-react";

import { useM10bT, type M10bKey } from "@/i18n/m10b";
import type { ThreadState } from "@/lib/thread-activity";
import { cn } from "@/lib/utils";
import type { PlanItem, PlanStatus } from "@/providers/agui/events";

const STATUS_META: Record<PlanStatus, { icon: LucideIcon; labelKey: M10bKey; tone: string }> = {
  pending: { icon: Circle, labelKey: "plan.status.pending", tone: "text-fg-subtle" },
  in_progress: { icon: CircleDot, labelKey: "plan.status.in_progress", tone: "text-brand" },
  completed: { icon: Check, labelKey: "plan.status.completed", tone: "text-[#3f7d54]" },
  skipped: { icon: MinusCircle, labelKey: "plan.status.skipped", tone: "text-fg-subtle" },
  failed: { icon: CircleX, labelKey: "plan.status.failed", tone: "text-destructive" },
  blocked: { icon: PauseCircle, labelKey: "plan.status.blocked", tone: "text-fg-subtle" },
};

// 会话已无运行中的 run 时，进行中的步骤不会再推进：静态显示为已停止。
const STOPPED_META = { icon: Circle, labelKey: "plan.status.stopped" as M10bKey, tone: "text-fg-subtle" };
const WAITING_BG_META = { icon: PauseCircle, labelKey: "plan.status.waiting_background" as M10bKey, tone: "text-fg-subtle" };
const WAITING_APPROVAL_META = { icon: PauseCircle, labelKey: "plan.status.waiting_approval" as M10bKey, tone: "text-amber-600" };

function resolveInProgressMeta(running: boolean, threadState?: ThreadState) {
  if (!running || threadState === "ended") return { meta: STOPPED_META, active: false };
  if (threadState === "waiting_background") return { meta: WAITING_BG_META, active: false };
  if (threadState === "waiting_approval") return { meta: WAITING_APPROVAL_META, active: false };
  return { meta: STATUS_META.in_progress, active: true };
}

export function PlanChecklist({
  items,
  running = true,
  threadState,
}: {
  items: PlanItem[];
  running?: boolean;
  threadState?: ThreadState;
}) {
  const t = useM10bT();
  return (
    <ol
      aria-label={t("plan.listAria")}
      className="min-w-0 space-y-0.5"
    >
      {items.map((item, idx) => {
        const resolved = item.status === "in_progress"
          ? resolveInProgressMeta(running, threadState)
          : { meta: STATUS_META[item.status], active: false };
        const { meta, active } = resolved;
        const Icon = meta.icon;
        const label = t(meta.labelKey);
        return (
          <li
            key={`${idx}-${item.step}`}
            data-status={item.status}
            className="flex min-w-0 items-start gap-2 text-[13px] leading-[1.5]"
          >
            <Icon
              aria-label={label}
              role="img"
              className={cn("mt-[3px] size-3.5 shrink-0", meta.tone)}
              strokeWidth={2}
            />
            <span
              title={label}
              className={cn(
                "min-w-0 break-words",
                item.status === "completed" && "text-fg-subtle",
                item.status === "skipped" && "text-fg-subtle line-through",
                item.status === "pending" && "text-secondary-foreground",
                active && "font-medium text-foreground",
              )}
            >
              {item.step}
            </span>
          </li>
        );
      })}
    </ol>
  );
}
