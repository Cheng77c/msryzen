"use client";

/**
 * 计划标签页（设计稿 §7）。只读展示 agent 自己的步骤清单。
 *
 * 状态**同时给图标、文字与位置**，不靠颜色单独承担区分（深色主题已裁定取消，
 * 所以这里一条 `dark:` 都没有，颜色一律走 token）。「当前项」除了高亮底色，还
 * 额外挂一条文字标签——高亮在灰度截图和色觉障碍下都读不出来。
 */
import {
  Check,
  Circle,
  CircleDot,
  CircleX,
  MinusCircle,
  PauseCircle,
  type LucideIcon,
} from "lucide-react";

import { useM10bT, type M10bKey } from "@/i18n/m10b";
import type { ThreadState } from "@/lib/thread-activity";
import { cn } from "@/lib/utils";
import type { PlanStatus } from "@/providers/agui/events";

import type { DockTabProps } from "../dock-types";
import { useThreadPlan } from "../usePlan";

const STATUS_META: Record<
  PlanStatus,
  { icon: LucideIcon; labelKey: M10bKey; tone: string }
> = {
  pending: {
    icon: Circle,
    labelKey: "plan.status.pending",
    tone: "text-muted-foreground",
  },
  in_progress: {
    icon: CircleDot,
    labelKey: "plan.status.in_progress",
    tone: "text-[var(--brand)]",
  },
  completed: {
    icon: Check,
    labelKey: "plan.status.completed",
    tone: "text-[var(--chart-1)]",
  },
  skipped: {
    icon: MinusCircle,
    labelKey: "plan.status.skipped",
    tone: "text-muted-foreground",
  },
  failed: {
    icon: CircleX,
    labelKey: "plan.status.failed",
    tone: "text-destructive",
  },
  blocked: {
    icon: PauseCircle,
    labelKey: "plan.status.blocked",
    tone: "text-muted-foreground",
  },
};

const STOPPED_META = {
  icon: Circle,
  labelKey: "plan.status.stopped" as M10bKey,
  tone: "text-muted-foreground",
};
const WAITING_BG_META = {
  icon: PauseCircle,
  labelKey: "plan.status.waiting_background" as M10bKey,
  tone: "text-muted-foreground",
};
const WAITING_APPROVAL_META = {
  icon: PauseCircle,
  labelKey: "plan.status.waiting_approval" as M10bKey,
  tone: "text-amber-600",
};

function resolveTabStepMeta(running: boolean, threadState: ThreadState) {
  if (!running || threadState === "ended") return { meta: STOPPED_META, current: false };
  if (threadState === "waiting_background") return { meta: WAITING_BG_META, current: false };
  if (threadState === "waiting_approval") return { meta: WAITING_APPROVAL_META, current: false };
  return { meta: STATUS_META.in_progress, current: true };
}

export function PlanTab({ threadId }: DockTabProps) {
  const t = useM10bT();
  const plan = useThreadPlan(threadId);

  if (plan.items.length === 0) {
    return (
      <div
        data-testid="plan-empty"
        className="flex flex-1 flex-col items-center justify-center gap-1 p-6 text-center"
      >
        <p className="text-foreground text-sm">{t("plan.empty")}</p>
        <p className="text-muted-foreground max-w-sm text-xs">
          {t("plan.emptyHint")}
        </p>
      </div>
    );
  }

  const done = plan.items.length - plan.outstanding;

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <div className="border-border text-muted-foreground flex shrink-0 items-center gap-3 border-b px-3 py-2 text-xs">
        <span>
          {t("plan.progress")}
          <span
            data-testid="plan-done-count"
            className="text-foreground ml-1 font-semibold tabular-nums"
          >
            {done}/{plan.items.length}
          </span>
        </span>
        <span>
          {t("plan.remaining")}
          <span
            data-testid="plan-outstanding-count"
            className="text-foreground ml-1 font-semibold tabular-nums"
          >
            {plan.outstanding}
          </span>
        </span>
      </div>

      <ol
        data-testid="plan-list"
        aria-label={t("plan.listAria")}
        className="min-h-0 flex-1 overflow-y-auto p-2"
      >
        {plan.items.map((item, idx) => {
          const resolved = item.status === "in_progress"
            ? resolveTabStepMeta(plan.running, plan.threadState)
            : { meta: STATUS_META[item.status], current: false };
          const { meta, current } = resolved;
          const Icon = meta.icon;
          return (
            <li
              key={`${idx}-${item.step}`}
              data-testid="plan-item"
              data-status={item.status}
              className={cn(
                "flex items-start gap-2 rounded-md px-2 py-1.5",
                current && "bg-[var(--brand)]/8",
              )}
            >
              <Icon
                className={cn("mt-0.5 size-3.5 shrink-0", meta.tone)}
                aria-hidden
              />
              <div className="min-w-0 flex-1">
                <p
                  className={cn(
                    "text-sm break-words",
                    item.status === "completed" && "text-muted-foreground",
                    // 已跳过用删除线而不是只调灰：灰度里两者看起来一样。
                    item.status === "skipped" &&
                      "text-muted-foreground line-through",
                    current && "text-foreground font-medium",
                  )}
                >
                  {item.step}
                </p>
                <div className="mt-0.5 flex items-center gap-1.5">
                  <span className={cn("text-[11px]", meta.tone)}>
                    {t(meta.labelKey)}
                  </span>
                  {/* 「当前」另给一条文字，不让高亮底色独自承担这个信息。 */}
                  {current ? (
                    <span className="rounded bg-[var(--brand)] px-1 py-px text-[9.5px] leading-none font-semibold text-[var(--brand-foreground)]">
                      {t("plan.current")}
                    </span>
                  ) : null}
                </div>
              </div>
            </li>
          );
        })}
      </ol>

      {plan.note ? (
        <div className="border-border text-muted-foreground shrink-0 border-t px-3 py-2 text-xs">
          <span className="text-foreground font-medium">{t("plan.note")}</span>
          <span className="ml-1.5 break-words">{plan.note}</span>
        </div>
      ) : null}
    </div>
  );
}
