/**
 * The workbench header's graph name and the "All graphs" panel it opens.
 *
 * The name is a button: a click opens the panel, a double-click (or F2) renames
 * the graph in place. The panel lists every graph of the thread grouped by
 * where it came from, filters by name, and is driven from the keyboard:
 * ↑/↓ highlight, Enter switches, Delete closes (Backspace too while the filter
 * is empty), F2 renames, Esc closes the panel. Closing a graph is undoable —
 * the caller's `onClose` offers the undo.
 */
"use client";

import React, { useCallback, useEffect, useId, useMemo, useRef, useState } from "react";
import { Check, ChevronDown, ChevronRight, GitCompareArrows, Pencil, Plus, Search, X } from "lucide-react";

import { useCompareT } from "@/i18n/compare";
import { useWorkbenchTabsT, type WorkbenchTabsKey } from "@/i18n/workbench-tabs";
import type { GraphTab } from "@/lib/graph-doc";
import { formatSmart } from "@/lib/time";
import { StateDot, type TabState } from "../base/TabBar";
import { rankByRecency } from "./lib/graphTabs";
import "./inspector/compare.css";

type Group = "user" | "agent" | "template";
const GROUPS: readonly Group[] = ["user", "agent", "template"];
const groupOf = (origin: string): Group =>
  origin === "agent" ? "agent" : origin === "template" ? "template" : "user";

export interface GraphSwitcherProps {
  tabs: readonly GraphTab[];
  activeTabId: string | null;
  /** Recently used tab ids, newest first. */
  recent: readonly string[];
  stateOf: (tabId: string) => TabState;
  detailOf?: (tabId: string) => string | null;
  /** "BU" / "TD" / "TD+BU" / "" — the tools' family, shown as secondary text. */
  familyOf: (tabId: string) => string;
  open: boolean;
  onOpenChange: (open: boolean) => void;
  onSelect: (tabId: string) => void;
  onAdd: () => void;
  onClose: (tabId: string) => void;
  onRename: (tabId: string, title: string) => void;
  /** Graphs ticked for comparison (D1). The group is shown only when the caller supplies it. */
  compare?: {
    selected: readonly string[];
    max: number;
    onToggle: (tabId: string) => void;
    /** Open the comparison of the ticked graphs. */
    onOpen: () => void;
    onClear: () => void;
    /** Open the comparison of a variant with the graph it was cloned from. */
    onOpenWithBase: (tabId: string) => void;
  };
}

/** Inline rename field shared by the header title and the panel rows. */
function RenameInput({
  initial, onCommit, onCancel, className,
}: {
  initial: string;
  onCommit: (title: string) => void;
  onCancel: () => void;
  className: string;
}) {
  const t = useWorkbenchTabsT();
  const [draft, setDraft] = useState(initial);
  const ref = useRef<HTMLInputElement>(null);
  const done = useRef(false);
  useEffect(() => {
    ref.current?.focus();
    ref.current?.select();
  }, []);
  const commit = () => {
    if (done.current) return;
    done.current = true;
    const trimmed = draft.trim();
    if (trimmed && trimmed !== initial) onCommit(trimmed);
    else onCancel();
  };
  return (
    <input
      ref={ref}
      className={className}
      aria-label={t("wbTabs.renameInput")}
      value={draft}
      onChange={(e) => setDraft(e.target.value)}
      onBlur={commit}
      onClick={(e) => e.stopPropagation()}
      onDoubleClick={(e) => e.stopPropagation()}
      onKeyDown={(e) => {
        // Keys typed here are the name's, not the panel's shortcuts.
        e.stopPropagation();
        if (e.key === "Enter") commit();
        else if (e.key === "Escape") {
          done.current = true;
          onCancel();
        }
      }}
    />
  );
}

export function GraphSwitcher({
  tabs, activeTabId, recent, stateOf, detailOf, familyOf, open, onOpenChange,
  onSelect, onAdd, onClose, onRename, compare,
}: GraphSwitcherProps) {
  const t = useWorkbenchTabsT();
  const ct = useCompareT();
  const uid = useId();
  const panelId = `${uid}-panel`;
  const optionId = (tabId: string) => `${uid}-opt-${tabId}`;
  const active = tabs.find((x) => x.tab_id === activeTabId) ?? null;

  const titleRef = useRef<HTMLButtonElement>(null);
  const panelRef = useRef<HTMLDivElement>(null);
  const searchRef = useRef<HTMLInputElement>(null);
  const clickTimer = useRef<ReturnType<typeof setTimeout> | null>(null);

  const [renamingTitle, setRenamingTitle] = useState(false);
  const [renamingRow, setRenamingRow] = useState<string | null>(null);
  const [query, setQuery] = useState("");
  const [collapsed, setCollapsed] = useState<ReadonlySet<Group>>(() => new Set());
  const [highlight, setHighlight] = useState<string | null>(null);

  useEffect(() => () => {
    if (clickTimer.current) clearTimeout(clickTimer.current);
  }, []);

  // Rows by group, each group most recently used first. A filter shows every
  // group's matches, collapsed or not.
  const grouped = useMemo(() => {
    const q = query.trim().toLowerCase();
    const ranked = rankByRecency(tabs, recent).filter(
      (x) => !q || x.title.toLowerCase().includes(q),
    );
    return GROUPS.map((g) => ({
      group: g,
      rows: ranked.filter((x) => groupOf(x.origin) === g),
    })).filter((g) => g.rows.length > 0);
  }, [tabs, recent, query]);
  const filtering = query.trim() !== "";
  const visible = useMemo(
    () =>
      grouped.flatMap((g) => (!filtering && collapsed.has(g.group) ? [] : g.rows)),
    [grouped, collapsed, filtering],
  );

  // Opening resets the filter and starts on the graph on the canvas.
  useEffect(() => {
    if (!open) return;
    setQuery("");
    setRenamingRow(null);
    setHighlight(activeTabId);
    const id = requestAnimationFrame(() => searchRef.current?.focus());
    return () => cancelAnimationFrame(id);
    // Only on opening.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open]);

  // Keep the highlight on a visible row (after filtering, collapsing, closing).
  useEffect(() => {
    if (!open) return;
    if (highlight && visible.some((x) => x.tab_id === highlight)) return;
    setHighlight(visible[0]?.tab_id ?? null);
  }, [open, visible, highlight]);

  useEffect(() => {
    if (!open || !highlight) return;
    document.getElementById(optionId(highlight))?.scrollIntoView?.({ block: "nearest" });
    // optionId is stable for a given uid.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open, highlight]);

  const close = useCallback(
    (refocus: boolean) => {
      onOpenChange(false);
      if (refocus) titleRef.current?.focus();
    },
    [onOpenChange],
  );

  // A press outside the panel closes it. The toggles (the name, "N more")
  // handle their own clicks, so presses on them are left to them.
  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent) => {
      const target = e.target as Element | null;
      if (!target || panelRef.current?.contains(target)) return;
      if (target.closest?.("[data-graph-switcher-toggle]")) return;
      onOpenChange(false);
    };
    document.addEventListener("mousedown", onDown);
    return () => document.removeEventListener("mousedown", onDown);
  }, [open, onOpenChange]);

  // Closing the highlighted row moves the highlight to its neighbour, so a
  // run of Deletes walks down the list instead of jumping back to the top.
  const closeRow = (tabId: string) => {
    const at = visible.findIndex((x) => x.tab_id === tabId);
    if (tabId === highlight && at >= 0) {
      setHighlight((visible[at + 1] ?? visible[at - 1])?.tab_id ?? null);
    }
    onClose(tabId);
  };

  const choose = (tabId: string) => {
    if (tabId !== activeTabId) onSelect(tabId);
    close(true);
  };

  const onPanelKey = (e: React.KeyboardEvent) => {
    if (renamingRow) return;
    const at = visible.findIndex((x) => x.tab_id === highlight);
    const inSearch = e.target === searchRef.current;
    switch (e.key) {
      case "ArrowDown":
      case "ArrowUp": {
        if (visible.length === 0) return;
        e.preventDefault();
        const next =
          e.key === "ArrowDown"
            ? (at + 1) % visible.length
            : at <= 0 ? visible.length - 1 : at - 1;
        setHighlight(visible[next].tab_id);
        return;
      }
      case "Enter":
        if (!inSearch && e.target !== panelRef.current) return; // a focused button handles it
        if (highlight) {
          e.preventDefault();
          choose(highlight);
        }
        return;
      case "Delete":
      case "Backspace":
        // While the filter has text, both keys edit it; on a focused button
        // they are left alone.
        if (inSearch ? query !== "" : e.target !== panelRef.current) return;
        if (highlight) {
          e.preventDefault();
          closeRow(highlight);
        }
        return;
      case "F2":
        if (highlight) {
          e.preventDefault();
          setRenamingRow(highlight);
        }
        return;
      case "Escape":
        e.preventDefault();
        e.stopPropagation();
        close(true);
        return;
    }
  };

  const meta = (tab: GraphTab) => {
    const parts = [
      t("wbTabs.steps", { count: tab.steps?.length ?? 0 }),
      t(`wbTabs.origin.${groupOf(tab.origin)}` as WorkbenchTabsKey),
    ];
    const when = formatSmart(tab.updated_at ?? tab.created_at);
    if (when) parts.push(when);
    const fam = familyOf(tab.tab_id);
    if (fam) parts.push(fam);
    return parts.join(" · ");
  };

  return (
    <>
      {renamingTitle && active ? (
        <RenameInput
          className="wb-graph-name__rename"
          initial={active.title}
          onCommit={(title) => {
            onRename(active.tab_id, title);
            setRenamingTitle(false);
          }}
          onCancel={() => setRenamingTitle(false)}
        />
      ) : (
        <button
          ref={titleRef}
          type="button"
          className="wb-graph-name"
          data-testid="wb-graph-name"
          data-graph-switcher-toggle=""
          aria-haspopup="dialog"
          aria-expanded={open}
          aria-controls={open ? panelId : undefined}
          title={active ? `${active.title}\n${t("wbTabs.renameTitle")}` : undefined}
          disabled={!active}
          onClick={(e) => {
            // A double-click renames: hold the first click back long enough to
            // tell the two apart. Keyboard activation (detail 0) acts at once.
            if (clickTimer.current) clearTimeout(clickTimer.current);
            if (e.detail === 0) {
              onOpenChange(!open);
              return;
            }
            if (e.detail > 1) return;
            clickTimer.current = setTimeout(() => onOpenChange(!open), 220);
          }}
          onDoubleClick={() => {
            if (clickTimer.current) clearTimeout(clickTimer.current);
            if (!active) return;
            onOpenChange(false);
            setRenamingTitle(true);
          }}
          onKeyDown={(e) => {
            if (e.key === "F2" && active) {
              e.preventDefault();
              onOpenChange(false);
              setRenamingTitle(true);
            } else if (e.key === "ArrowDown" && !open) {
              e.preventDefault();
              onOpenChange(true);
            }
          }}
        >
          <span className="wb-graph-name__text">{active?.title ?? ""}</span>
          <ChevronDown size={14} strokeWidth={1.6} aria-hidden className="wb-graph-name__chev" />
        </button>
      )}

      {open && (
        <div
          ref={panelRef}
          id={panelId}
          className="wb-graphs"
          data-testid="wb-graph-panel"
          role="dialog"
          aria-label={t("wbTabs.allGraphs")}
          tabIndex={-1}
          onKeyDown={onPanelKey}
        >
          <div className="wb-graphs__top">
            <label className="wb-graphs__search">
              <Search size={13} strokeWidth={1.6} aria-hidden />
              <input
                ref={searchRef}
                type="text"
                role="combobox"
                aria-expanded
                aria-controls={`${uid}-list`}
                aria-activedescendant={highlight ? optionId(highlight) : undefined}
                aria-label={t("wbTabs.search")}
                placeholder={t("wbTabs.search")}
                value={query}
                onChange={(e) => setQuery(e.target.value)}
              />
            </label>
            <button
              type="button"
              className="wb-graphs__new"
              data-testid="wb-graph-new"
              onClick={() => {
                onAdd();
                close(false);
              }}
            >
              <Plus size={13} strokeWidth={1.6} aria-hidden />
              {t("wbTabs.newGraph")}
            </button>
          </div>

          <div className="wb-graphs__list" id={`${uid}-list`} role="listbox" aria-label={t("wbTabs.allGraphs")}>
            {grouped.length === 0 && <div className="wb-graphs__empty">{t("wbTabs.noMatch")}</div>}
            {grouped.map(({ group, rows }) => {
              const isCollapsed = !filtering && collapsed.has(group);
              const headId = `${uid}-g-${group}`;
              return (
                <div key={group} className="wb-graphs__group">
                  <button
                    type="button"
                    id={headId}
                    className="wb-graphs__ghead"
                    aria-expanded={!isCollapsed}
                    tabIndex={-1}
                    onClick={() =>
                      setCollapsed((prev) => {
                        const next = new Set(prev);
                        if (next.has(group)) next.delete(group);
                        else next.add(group);
                        return next;
                      })
                    }
                  >
                    {isCollapsed ? (
                      <ChevronRight size={12} strokeWidth={1.6} aria-hidden />
                    ) : (
                      <ChevronDown size={12} strokeWidth={1.6} aria-hidden />
                    )}
                    <span>{t(`wbTabs.group.${group}` as WorkbenchTabsKey)}</span>
                    <span className="wb-graphs__count">{rows.length}</span>
                  </button>
                  {!isCollapsed && (
                    <div role="group" aria-labelledby={headId}>
                      {rows.map((tab) => {
                        const isActive = tab.tab_id === activeTabId;
                        const isHi = tab.tab_id === highlight;
                        return (
                          <div
                            key={tab.tab_id}
                            id={optionId(tab.tab_id)}
                            role="option"
                            aria-selected={isHi}
                            aria-current={isActive ? "true" : undefined}
                            data-testid="wb-graph-row"
                            data-tab-id={tab.tab_id}
                            className={
                              "wb-graphs__row" +
                              (isActive ? " wb-graphs__row--active" : "") +
                              (isHi ? " wb-graphs__row--hi" : "")
                            }
                            onMouseMove={() => !isHi && setHighlight(tab.tab_id)}
                            onClick={() => renamingRow !== tab.tab_id && choose(tab.tab_id)}
                          >
                            {compare && (() => {
                              const on = compare.selected.includes(tab.tab_id);
                              const full = !on && compare.selected.length >= compare.max;
                              return (
                                <button
                                  type="button"
                                  role="checkbox"
                                  aria-checked={on}
                                  className={"wb-graphs__cmp" + (on ? " wb-graphs__cmp--on" : "")}
                                  data-testid="wb-graph-compare-toggle"
                                  disabled={full}
                                  aria-label={ct(on ? "compare.unselectNamed" : "compare.selectNamed", { name: tab.title })}
                                  title={full ? ct("compare.max") : ct("compare.select")}
                                  onClick={(e) => {
                                    e.stopPropagation();
                                    compare.onToggle(tab.tab_id);
                                  }}
                                >
                                  {on && <Check size={11} strokeWidth={2} aria-hidden />}
                                </button>
                              );
                            })()}
                            <span className="wb-graphs__dot">
                              <StateDot state={stateOf(tab.tab_id)} detail={detailOf?.(tab.tab_id) ?? null} />
                            </span>
                            <span className="wb-graphs__main">
                              {renamingRow === tab.tab_id ? (
                                <RenameInput
                                  className="wb-graphs__rename"
                                  initial={tab.title}
                                  onCommit={(title) => {
                                    onRename(tab.tab_id, title);
                                    setRenamingRow(null);
                                    searchRef.current?.focus();
                                  }}
                                  onCancel={() => {
                                    setRenamingRow(null);
                                    searchRef.current?.focus();
                                  }}
                                />
                              ) : (
                                <span className="wb-graphs__name">{tab.title}</span>
                              )}
                              <span className="wb-graphs__meta">{meta(tab)}</span>
                            </span>
                            <span className="wb-graphs__acts">
                              {compare && tab.variant_of?.tab_id && tabs.some((x) => x.tab_id === tab.variant_of?.tab_id) && (
                                <button
                                  type="button"
                                  className="wb-graphs__act"
                                  data-testid="wb-graph-compare-base"
                                  aria-label={ct("compare.withBaseNamed", { name: tab.title })}
                                  title={ct("compare.withBase")}
                                  onClick={(e) => {
                                    e.stopPropagation();
                                    compare.onOpenWithBase(tab.tab_id);
                                    close(false);
                                  }}
                                >
                                  <GitCompareArrows size={13} strokeWidth={1.6} aria-hidden />
                                </button>
                              )}
                              <button
                                type="button"
                                className="wb-graphs__act"
                                aria-label={`${t("wbTabs.rename")} ${tab.title}`}
                                title={t("wbTabs.rename")}
                                onClick={(e) => {
                                  e.stopPropagation();
                                  setRenamingRow(tab.tab_id);
                                }}
                              >
                                <Pencil size={13} strokeWidth={1.6} aria-hidden />
                              </button>
                              <button
                                type="button"
                                className="wb-graphs__act wb-graphs__act--close"
                                aria-label={t("wbTabs.closeNamed", { name: tab.title })}
                                title={t("wbTabs.close")}
                                onClick={(e) => {
                                  e.stopPropagation();
                                  closeRow(tab.tab_id);
                                }}
                              >
                                <X size={13} strokeWidth={1.6} aria-hidden />
                              </button>
                            </span>
                          </div>
                        );
                      })}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
          {compare && compare.selected.length > 0 && (
            <div className="wb-graphs__cmpbar" data-testid="wb-graph-compare-bar">
              <span>{ct("compare.selected", { count: compare.selected.length })}</span>
              <button
                type="button"
                className="wb-ghost"
                data-testid="wb-graph-compare-open"
                disabled={compare.selected.length < 2}
                title={compare.selected.length < 2 ? ct("compare.needTwo") : undefined}
                onClick={() => {
                  compare.onOpen();
                  close(false);
                }}
              >
                {ct("compare.open", { count: compare.selected.length })}
              </button>
              <button type="button" className="wb-ghost" data-testid="wb-graph-compare-clear" onClick={compare.onClear}>
                {ct("compare.clear")}
              </button>
            </div>
          )}
          <div className="wb-graphs__hint" aria-hidden>{t("wbTabs.keyHint")}</div>
        </div>
      )}
    </>
  );
}
