/**
 * TabBar — the workbench's quick tabs: a few recently used graphs, a state dot
 * on each, an "N more" entry into the full graph list and a small "+".
 *
 * It no longer scrolls sideways: the caller hands it only the tabs to show
 * (see workbench/lib/graphTabs.ts `pickQuickTabs`) and every other graph is
 * reached through `onMore`. Pure presentational + small inline-rename state;
 * tab lifecycle is delegated upward through the props.
 */
"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import { ChevronDown, Plus, X } from "lucide-react";
import { useWorkbenchTabsT } from "@/i18n/workbench-tabs";

import type { TabSlice } from "@/lib/tabbed-draft-sync";

export type TabBarTab = Pick<TabSlice, "tab_id" | "title" | "origin">;
export type TabState =
  | "running" | "recorded" | "failed" | "needsData" | "decision"
  | "completed" | "notRun" | "modified" | null;

export interface TabBarProps {
  tabs: TabBarTab[];
  activeTabId: string | null;
  onSelect: (tabId: string) => void;
  onAdd: () => void;
  onClose: (tabId: string) => void;
  onRename: (tabId: string, title: string) => void;
  /** State dot per tab; none when omitted or null. */
  stateOf?: (tabId: string) => TabState;
  /** One line shown on hover instead of the plain state word (a failure's summary); none when omitted or null. */
  detailOf?: (tabId: string) => string | null;
  /** Graphs not shown here; > 0 renders the "N more" entry. */
  moreCount?: number;
  onMore?: () => void;
  moreExpanded?: boolean;
  ariaLabel?: string;
}

const STATE_KEY = {
  running: "wbTabs.status.running",
  recorded: "wbTabs.status.recorded",
  failed: "wbTabs.status.failed",
  needsData: "wbTabs.status.needsData",
  decision: "wbTabs.status.decision",
  completed: "wbTabs.status.completed",
  notRun: "wbTabs.status.notRun",
  modified: "wbTabs.status.modified",
} as const;

export function StateDot({ state, detail }: { state: TabState; detail?: string | null }) {
  const t = useWorkbenchTabsT();
  if (!state) return null;
  const label = t(STATE_KEY[state]);
  const hover = detail ?? (state === "notRun" ? t("wbTabs.hover.notRun") : label);
  return (
    <span
      className={`wb-dot wb-dot--${state}`}
      data-state={state}
      role="img"
      aria-label={detail ? `${label}：${detail}` : label}
      title={hover}
    />
  );
}

export function TabBar({
  tabs, activeTabId, onSelect, onAdd, onClose, onRename, stateOf, detailOf,
  moreCount = 0, onMore, moreExpanded, ariaLabel,
}: TabBarProps) {
  const t = useWorkbenchTabsT();
  const [editingId, setEditingId] = useState<string | null>(null);
  const [draft, setDraft] = useState<string>("");
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (editingId && inputRef.current) {
      inputRef.current.focus();
      inputRef.current.select();
    }
  }, [editingId]);

  const startEdit = useCallback((tab: TabBarTab) => {
    setEditingId(tab.tab_id);
    setDraft(tab.title);
  }, []);

  const commitEdit = useCallback(() => {
    if (editingId == null) return;
    const trimmed = draft.trim();
    if (trimmed.length > 0) onRename(editingId, trimmed);
    setEditingId(null);
  }, [editingId, draft, onRename]);

  const cancelEdit = useCallback(() => setEditingId(null), []);

  return (
    <div className="bu-tabrow">
      <div className="bu-tabbar" role="tablist" aria-label={ariaLabel ?? "DAG tabs"}>
        {tabs.map((tab) => {
          const active = tab.tab_id === activeTabId;
          const isEditing = editingId === tab.tab_id;
          return (
            <div
              key={tab.tab_id}
              role="tab"
              aria-selected={active}
              tabIndex={active ? 0 : -1}
              data-tab-id={tab.tab_id}
              className={"bu-tab" + (active ? " bu-tab--active" : "")}
              onClick={() => !isEditing && onSelect(tab.tab_id)}
              onDoubleClick={() => startEdit(tab)}
              onKeyDown={(e) => {
                if (isEditing || e.target !== e.currentTarget) return;
                if (e.key === "Enter" || e.key === " ") {
                  e.preventDefault();
                  onSelect(tab.tab_id);
                } else if (e.key === "F2") {
                  e.preventDefault();
                  startEdit(tab);
                } else if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
                  // Roving focus across the strip (WAI-ARIA tabs pattern).
                  e.preventDefault();
                  const strip = e.currentTarget.parentElement;
                  const all = [...(strip?.querySelectorAll<HTMLElement>('[role="tab"]') ?? [])];
                  const at = all.indexOf(e.currentTarget);
                  const next = all[(at + (e.key === "ArrowRight" ? 1 : all.length - 1)) % all.length];
                  next?.focus();
                }
              }}
              title={tab.title}
            >
              <StateDot state={stateOf?.(tab.tab_id) ?? null} detail={detailOf?.(tab.tab_id) ?? null} />
              {isEditing ? (
                <input
                  ref={inputRef}
                  className="bu-tab__rename"
                  aria-label={t("wbTabs.renameInput")}
                  value={draft}
                  onChange={(e) => setDraft(e.target.value)}
                  onBlur={commitEdit}
                  onKeyDown={(e) => {
                    e.stopPropagation();
                    if (e.key === "Enter") commitEdit();
                    else if (e.key === "Escape") cancelEdit();
                  }}
                  onClick={(e) => e.stopPropagation()}
                />
              ) : (
                <span className="bu-tab__title">{tab.title}</span>
              )}
              <button
                type="button"
                className="bu-tab__close"
                aria-label={t("wbTabs.closeNamed", { name: tab.title })}
                title={t("wbTabs.close")}
                onClick={(e) => {
                  e.stopPropagation();
                  onClose(tab.tab_id);
                }}
              >
                <X size={12} strokeWidth={1.6} aria-hidden />
              </button>
            </div>
          );
        })}
      </div>
      {moreCount > 0 && onMore && (
        <button
          type="button"
          className="bu-tab__more"
          data-testid="wb-tabs-more"
          data-graph-switcher-toggle=""
          aria-haspopup="dialog"
          aria-expanded={moreExpanded ?? false}
          title={t("wbTabs.openAll")}
          onClick={onMore}
        >
          {t("wbTabs.more", { count: moreCount })}
          <ChevronDown size={12} strokeWidth={1.6} aria-hidden />
        </button>
      )}
      <button
        type="button"
        className="bu-tab__add"
        aria-label={t("wbTabs.newGraph")}
        onClick={onAdd}
        title={t("wbTabs.newGraph")}
      >
        <Plus size={14} strokeWidth={1.6} aria-hidden />
      </button>
    </div>
  );
}
