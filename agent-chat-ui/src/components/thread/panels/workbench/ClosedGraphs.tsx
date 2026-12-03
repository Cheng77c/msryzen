// The workbench's way back to a closed graph. Closing a graph only marks it, so
// the document still holds it, its nodes, run records and products; this lists
// those graphs and reopens one. Also: the notice for when no graph is open at
// all, and the one for a graph the agent created while another was on screen.
"use client";

import React from "react";

import { useLifecycleT } from "@/i18n/workbench-lifecycle";
import type { GraphTab } from "@/lib/graph-doc";
import { formatSmart } from "@/lib/time";

const rowStyle: React.CSSProperties = {
  display: "flex",
  alignItems: "center",
  gap: 8,
  padding: "4px 12px",
  fontSize: 12,
};

/** The header button; it carries the count and opens the list. */
export function ClosedGraphsButton({
  count,
  open,
  onToggle,
}: {
  count: number;
  open: boolean;
  onToggle: () => void;
}) {
  const lt = useLifecycleT();
  if (count === 0) return null;
  return (
    <button
      type="button"
      className="wb-ghost"
      data-testid="wb-closed-graphs"
      aria-expanded={open}
      onClick={onToggle}
    >
      {lt("wbLife.closed.button", { count })}
    </button>
  );
}

/** The list of closed graphs, newest closed first, each with 重新打开. */
export function ClosedGraphsList({
  tabs,
  onReopen,
  onHide,
}: {
  tabs: readonly GraphTab[];
  onReopen: (tabId: string, panel: GraphTab["panel"]) => void;
  onHide: () => void;
}) {
  const lt = useLifecycleT();
  return (
    <div
      role="region"
      aria-label={lt("wbLife.closed.title")}
      data-testid="wb-closed-list"
      style={{ borderBottom: "1px solid var(--border, rgba(128,128,128,.25))" }}
    >
      <div style={{ ...rowStyle, justifyContent: "space-between", fontWeight: 600 }}>
        <span>{lt("wbLife.closed.title")}</span>
        <button type="button" className="wb-ghost" onClick={onHide}>
          {lt("wbLife.closed.hide")}
        </button>
      </div>
      <p style={{ ...rowStyle, margin: 0, opacity: 0.75 }}>{lt("wbLife.closed.hint")}</p>
      {tabs.length === 0 && <p style={{ ...rowStyle, margin: 0 }}>{lt("wbLife.closed.empty")}</p>}
      {tabs.map((tab) => {
        // A closed_at that is not a readable time just shows no time.
        const when = formatSmart(tab.closed_at);
        return (
          <div key={`${tab.panel}:${tab.tab_id}`} style={rowStyle} data-testid="wb-closed-row" data-tab-id={tab.tab_id}>
            <span style={{ flex: 1, minWidth: 0, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }} title={tab.title}>
              {tab.title}
            </span>
            <span style={{ opacity: 0.7, whiteSpace: "nowrap" }}>
              {[
                lt("wbLife.closed.steps", { count: tab.steps.length }),
                when ? lt("wbLife.closed.closedAt", { time: when }) : null,
              ].filter(Boolean).join(" · ")}
            </span>
            <button
              type="button"
              className="wb-ghost"
              aria-label={lt("wbLife.closed.reopenNamed", { name: tab.title })}
              data-testid="wb-reopen"
              onClick={() => onReopen(tab.tab_id, tab.panel)}
            >
              {lt("wbLife.closed.reopen")}
            </button>
          </div>
        );
      })}
    </div>
  );
}

/** Shown in place of the canvas when the document has no open graph. */
export function NoOpenGraph({
  closedCount,
  onNew,
  onShowClosed,
}: {
  closedCount: number;
  onNew: () => void;
  onShowClosed: () => void;
}) {
  const lt = useLifecycleT();
  return (
    <div className="wb-empty" data-testid="wb-no-open-graph">
      <div className="wb-empty__card">
        <p className="wb-empty__title">{lt("wbLife.none.title")}</p>
        <p className="wb-empty__body">
          {closedCount > 0
            ? lt("wbLife.none.bodyClosed", { count: closedCount })
            : lt("wbLife.none.bodyEmpty")}
        </p>
        <div className="wb-empty__actions">
          <button type="button" className="wb-empty__btn wb-empty__btn--primary" onClick={onNew}>
            {lt("wbLife.none.new")}
          </button>
          {closedCount > 0 && (
            <button type="button" className="wb-empty__btn" onClick={onShowClosed}>
              {lt("wbLife.none.show")}
            </button>
          )}
        </div>
      </div>
    </div>
  );
}

/** A graph the agent created while the user was on another one. */
export function AgentTabNotice({
  title,
  onSwitch,
  onDismiss,
}: {
  title: string;
  onSwitch: () => void;
  onDismiss: () => void;
}) {
  const lt = useLifecycleT();
  return (
    <div role="status" data-testid="wb-agent-tab-notice" style={rowStyle}>
      <span>{lt("wbLife.agentTab.text", { name: title })}</span>
      <button type="button" className="wb-ghost" data-testid="wb-agent-tab-switch" onClick={onSwitch}>
        {lt("wbLife.agentTab.switch")}
      </button>
      <button type="button" className="wb-ghost" onClick={onDismiss}>
        {lt("wbLife.agentTab.dismiss")}
      </button>
    </div>
  );
}
