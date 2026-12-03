"use client";

/**
 * 输入框顶上的计划托盘（设计稿 `docs/design/chat-activity-compact.md` §3.4）。
 *
 * 收起时一行：「计划 2/4 · 当前进行中那一项」；点开是整张清单。没有计划、或者
 * 计划里已经没有待办与进行中的项时整条不出现——照 gemini-cli 的 TodoTray。
 * 数据与坞里的计划标签页同源（`useThreadPlan`：state 为真相，事件推增量）。
 */
import { useState } from "react";
import { ChevronRight, ListTodo } from "lucide-react";

import { useM10bT } from "@/i18n/m10b";
import { cn } from "@/lib/utils";

import { PlanChecklist } from "../shell/PlanChecklist";
import { useThreadPlan } from "../shell/usePlan";

export function PlanTray({ threadId }: { threadId: string | null }) {
  const t = useM10bT();
  const plan = useThreadPlan(threadId);
  const [open, setOpen] = useState(false);

  if (plan.items.length === 0 || plan.outstanding === 0) return null;

  const done = plan.items.length - plan.outstanding;
  const current =
    plan.items.find((item) => item.status === "in_progress") ??
    plan.items.find((item) => item.status === "pending");

  return (
    <div
      data-testid="plan-tray"
      className="border-b border-line px-3.5 pt-2 pb-1.5"
    >
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        className={cn(
          "flex w-full min-w-0 items-center gap-2 rounded-md px-1 py-0.5 text-left text-[12.5px] text-fg-muted",
          "hover:bg-muted focus-visible:ring-2 focus-visible:ring-line-strong focus-visible:outline-none",
        )}
      >
        <ListTodo
          aria-hidden
          className="size-3.5 shrink-0 text-brand"
          strokeWidth={2}
        />
        <span className="shrink-0 font-medium text-secondary-foreground">
          {t("plan.tray.title")}
        </span>
        <span
          data-testid="plan-tray-count"
          className="shrink-0 tabular-nums"
        >
          {done}/{plan.items.length}
        </span>
        {!open && current && (
          <span className="min-w-0 flex-1 truncate text-fg-subtle">
            · {current.step}
          </span>
        )}
        <ChevronRight
          aria-hidden
          strokeWidth={1.5}
          className={cn(
            "ml-auto size-3.5 shrink-0 transition-transform motion-reduce:transition-none",
            open && "rotate-90",
          )}
        />
      </button>
      {open && (
        <div className="mt-1.5 max-h-56 overflow-y-auto px-1 pb-1">
          <PlanChecklist items={plan.items} running={plan.running} threadState={plan.threadState} />
        </div>
      )}
    </div>
  );
}
