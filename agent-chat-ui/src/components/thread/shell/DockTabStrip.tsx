"use client";

import { useRef } from "react";
import { XIcon } from "lucide-react";

import { isTranslationKey, useT } from "@/i18n";
import { isJobsKey, useJobsT } from "@/i18n/jobs";
import { useM10bT, type M10bKey } from "@/i18n/m10b";
import { cn } from "@/lib/utils";

import type { DockTabContext, DockTabDef, DockTabId } from "./dock-types";

/**
 * 坞的标签条。只认登记表，不认识任何具体面板。
 *
 * 锚点（设计稿 §8.3）：`data-testid="ws-tab-<id>"` 与 `ws-dock-close`，
 * 让中文标签文案可以自由调整而不断 e2e。
 */
export function DockTabStrip({
  tabs,
  ctx,
  activeId,
  onSelect,
  onClose,
}: {
  tabs: DockTabDef[];
  ctx: DockTabContext;
  activeId: DockTabId;
  onSelect: (id: DockTabId) => void;
  onClose: () => void;
}) {
  const t = useT();
  const tj = useJobsT();
  const tm = useM10bT();
  const stripRef = useRef<HTMLDivElement | null>(null);

  // Resolve label across the main, jobs, and m10b i18n dictionaries.
  const label = (key: DockTabDef["labelKey"]): string => {
    if (isTranslationKey(key)) return t(key);
    if (isJobsKey(key)) return tj(key);
    return tm(key as M10bKey);
  };

  // 左右方向键在标签之间移动（标签条是 tablist，键盘可达是无障碍底线）。
  const handleKeyDown = (event: React.KeyboardEvent) => {
    if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
    event.preventDefault();
    const index = tabs.findIndex((tab) => tab.id === activeId);
    if (index < 0) return;
    const delta = event.key === "ArrowRight" ? 1 : -1;
    const next = tabs[(index + delta + tabs.length) % tabs.length];
    onSelect(next.id);
    stripRef.current
      ?.querySelector<HTMLButtonElement>(`[data-testid="ws-tab-${next.id}"]`)
      ?.focus();
  };

  return (
    <div
      className="border-line bg-card flex h-11 shrink-0 items-stretch border-b"
      style={{ paddingRight: "max(0.375rem, var(--titlebar-inset, 0px))" }}
    >
      <div
        ref={stripRef}
        role="tablist"
        aria-label={t("dock.stripAria")}
        onKeyDown={handleKeyDown}
        // 44px 与对话头等高；融合标题栏下右侧按 `--titlebar-inset` 让开系统窗口按钮
        className="flex min-w-0 flex-1 items-stretch gap-0.5 overflow-x-auto pl-1.5"
      >
        {tabs.map((tab) => {
          const selected = tab.id === activeId;
          const badge = tab.badge?.(ctx) ?? null;
          return (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={selected}
              data-testid={`ws-tab-${tab.id}`}
              tabIndex={selected ? 0 : -1}
              onClick={() => onSelect(tab.id)}
              className={cn(
                "focus-visible:ring-ring relative inline-flex items-center gap-1.5 border-b-2 px-3 text-[13px] whitespace-nowrap transition-colors duration-150 outline-none focus-visible:ring-2 focus-visible:ring-inset",
                selected
                  ? "border-brand text-foreground font-semibold"
                  : "text-fg-muted hover:bg-muted hover:text-foreground border-transparent",
              )}
            >
              <tab.icon className="size-4" />
              {label(tab.labelKey)}
              {badge != null && (
                // 与「+」菜单里工作台行的运行数徽标同一套令牌：近黑底白字，深色下反相为浅底深字
                <span
                  data-testid={`ws-badge-${tab.id}`}
                  className="bg-primary text-primary-foreground inline-flex h-4 min-w-4 items-center justify-center rounded-full px-1 text-[10px] leading-none font-semibold tabular-nums"
                >
                  {badge > 9 ? "9+" : badge}
                </span>
              )}
            </button>
          );
        })}
      </div>
      <button
        type="button"
        onClick={onClose}
        data-testid="ws-dock-close"
        aria-label={t("dock.close")}
        title={t("dock.close")}
        className="text-fg-muted hover:bg-muted focus-visible:ring-ring ml-1 shrink-0 self-center rounded-md p-1.5 transition-colors duration-150 outline-none focus-visible:ring-2"
      >
        <XIcon className="size-4" />
      </button>
    </div>
  );
}
