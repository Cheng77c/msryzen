// Settings -> Memory page: filterable list with provenance, staleness badge, edit, and delete.
"use client";

import React, { useEffect, useMemo, useState } from "react";

import { useSettingsMemoryT, type SettingsMemoryKey } from "@/i18n/settings-memory";
import { formatMinute } from "@/lib/time";
import { cn } from "@/lib/utils";

import { EmptyState, SettingsPageFrame, StatusPill } from "../shared";
import {
  AUTHOR_KEY,
  EVIDENCE_STATUS_KEY,
  listMemories,
  MemoryApiError,
  ORIGIN_KEY,
  type MemoryDetail,
  type MemoryKey,
  type MemoryRow,
  type MemoryScope,
} from "./memory-api";
import { MemoryDetailView } from "./MemoryDetailView";

type FilterId = "all" | "user" | "workspace" | "stale";

const FILTERS: { id: FilterId; labelKey: SettingsMemoryKey; keep: (m: MemoryRow) => boolean }[] = [
  { id: "all", labelKey: "memory.filter.all", keep: () => true },
  { id: "user", labelKey: "memory.filter.user", keep: (m) => m.scope === "user" },
  {
    id: "workspace",
    labelKey: "memory.filter.workspace",
    keep: (m) => m.scope === "workspace" && !m.stale,
  },
  { id: "stale", labelKey: "memory.filter.stale", keep: (m) => m.stale },
];

const CELL = "border-b border-border px-3 py-2 align-top";
const HEAD =
  "sticky top-0 z-10 border-b border-line bg-surface-2 px-3 py-2 text-[12px] font-medium whitespace-nowrap text-muted-foreground";

const fetchScopedMemories = async (
  threadId: string | null,
): Promise<{ items: MemoryRow[]; workspaceAvailable: boolean }> => {
  if (!threadId) {
    return { items: await listMemories(null), workspaceAvailable: false };
  }
  try {
    return { items: await listMemories(threadId), workspaceAvailable: true };
  } catch (err) {
    if (err instanceof MemoryApiError && err.status === 400 && err.code === "WORKSPACE_NOT_SELECTED") {
      return { items: await listMemories(null), workspaceAvailable: false };
    }
    throw err;
  }
};

type MemoryTableProps = {
  rows: MemoryRow[];
  onOpen: (target: MemoryKey) => void;
};

function MemoryTable({ rows, onOpen }: MemoryTableProps) {
  const t = useSettingsMemoryT();
  return (
    <table className="w-full min-w-[720px] border-separate border-spacing-0 text-left text-[13px] text-foreground">
      <thead>
        <tr>
          <th scope="col" className={HEAD}>{t("memory.column.title")}</th>
          <th scope="col" className={HEAD}>{t("memory.column.summary")}</th>
          <th scope="col" className={HEAD}>{t("memory.column.origin")}</th>
          <th scope="col" className={HEAD}>{t("memory.column.author")}</th>
          <th scope="col" className={HEAD}>{t("memory.column.status")}</th>
          <th scope="col" className={HEAD}>{t("memory.column.updated")}</th>
        </tr>
      </thead>
      <tbody>
        {rows.map((m) => (
          <tr
            key={`${m.scope}:${m.name}`}
            data-testid={`memory-row-${m.scope}-${m.name}`}
            className="hover:bg-muted"
          >
            <td className={cn(CELL, "min-w-[160px]")}>
              <button
                type="button"
                data-testid={`memory-open-${m.scope}-${m.name}`}
                onClick={() => onOpen({ scope: m.scope, name: m.name })}
                className="text-left font-medium text-foreground underline-offset-4 hover:underline"
              >
                {m.name}
              </button>
            </td>
            <td className={cn(CELL, "text-muted-foreground")}>
              <div className="line-clamp-2" title={m.description}>
                {m.description}
              </div>
            </td>
            <td className={cn(CELL, "whitespace-nowrap")}>
              <StatusPill
                status={m.scope}
                tone="off"
                label={t(ORIGIN_KEY[m.scope])}
              />
            </td>
            <td className={cn(CELL, "whitespace-nowrap text-muted-foreground")}>
              {t(AUTHOR_KEY[m.written_by])}
            </td>
            <td className={cn(CELL, "whitespace-nowrap")}>
              {m.stale ? (
                <StatusPill
                  status="stale"
                  tone="warn"
                  label={t("memory.status.stale")}
                />
              ) : (
                <StatusPill
                  status="active"
                  tone="ok"
                  label={t("memory.status.active")}
                />
              )}
              {m.evidence_status && m.evidence_status !== "valid" && (
                <span className="ml-1.5" data-testid={`memory-evidence-badge-${m.scope}-${m.name}`}>
                  <StatusPill
                    status={m.evidence_status}
                    tone="warn"
                    label={t(EVIDENCE_STATUS_KEY[m.evidence_status])}
                  />
                </span>
              )}
            </td>
            <td className={cn(CELL, "whitespace-nowrap tabular-nums")}>
              {formatMinute(m.updated_at) ?? "—"}
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

type MemoryReviewProps = {
  threadId: string | null;
  onNavigateThread?: (threadId: string) => void;
};

export function MemoryReview({ threadId, onNavigateThread }: MemoryReviewProps) {
  const t = useSettingsMemoryT();
  const [memories, setMemories] = useState<MemoryRow[] | null>(null);
  const [workspaceAvailable, setWorkspaceAvailable] = useState(Boolean(threadId));
  const [failed, setFailed] = useState(false);
  const [filter, setFilter] = useState<FilterId>("all");
  const [opened, setOpened] = useState<MemoryKey | null>(null);

  useEffect(() => {
    let cancelled = false;
    setMemories(null);
    setFailed(false);
    fetchScopedMemories(threadId)
      .then((res) => {
        if (cancelled) return;
        setMemories(res.items);
        setWorkspaceAvailable(res.workspaceAvailable);
      })
      .catch(() => {
        if (!cancelled) setFailed(true);
      });
    return () => {
      cancelled = true;
    };
  }, [threadId]);

  const activeFilterId: FilterId =
    !workspaceAvailable && filter === "workspace" ? "all" : filter;

  const shown = useMemo(() => {
    if (!memories) return [];
    const activeFilter = FILTERS.find((f) => f.id === activeFilterId);
    return activeFilter ? memories.filter(activeFilter.keep) : memories;
  }, [memories, activeFilterId]);

  const handleUpdated = (updated: MemoryDetail) => {
    setMemories((prev) =>
      prev
        ? prev.map((row) =>
            row.scope === updated.scope && row.name === updated.name
              ? {
                  scope: updated.scope,
                  name: updated.name,
                  description: updated.description,
                  created_at: updated.created_at,
                  updated_at: updated.updated_at,
                  written_by: updated.written_by,
                  source_thread: updated.source_thread,
                  source_thread_exists: updated.source_thread_exists,
                  size_bytes: updated.size_bytes,
                  stale: updated.stale,
                  evidence: updated.evidence,
                  evidence_status: updated.evidence_status,
                }
              : row,
          )
        : prev,
    );
  };

  const handleDeleted = (scope: MemoryScope, name: string) => {
    setMemories((prev) =>
      prev ? prev.filter((row) => !(row.scope === scope && row.name === name)) : prev,
    );
    setOpened(null);
  };

  if (opened) {
    return (
      <SettingsPageFrame title={t("memory.title")}>
        <MemoryDetailView
          scope={opened.scope}
          name={opened.name}
          threadId={threadId}
          onBack={() => setOpened(null)}
          onUpdated={handleUpdated}
          onDeleted={handleDeleted}
          onNavigateThread={onNavigateThread}
        />
      </SettingsPageFrame>
    );
  }

  const total = memories?.length ?? 0;

  const renderListBody = () => {
    if (failed) return <EmptyState>{t("memory.unavailable")}</EmptyState>;
    if (memories === null) return <EmptyState>{t("memory.loading")}</EmptyState>;
    if (total === 0) return <EmptyState>{t("memory.empty")}</EmptyState>;
    if (shown.length === 0) return <EmptyState>{t("memory.emptyFiltered")}</EmptyState>;
    return <MemoryTable rows={shown} onOpen={setOpened} />;
  };

  return (
    <SettingsPageFrame
      title={t("memory.title")}
      toolbar={
        <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
          <div
            className="inline-flex rounded-lg bg-muted p-0.5"
            role="group"
            aria-label={t("memory.filterAria")}
          >
            {FILTERS.map((f) => {
              const disabled = f.id === "workspace" && !workspaceAvailable;
              return (
                <button
                  key={f.id}
                  type="button"
                  disabled={disabled}
                  data-testid={`memory-filter-${f.id}`}
                  aria-pressed={activeFilterId === f.id}
                  onClick={() => setFilter(f.id)}
                  className={cn(
                    "rounded-[0.4rem] px-2.5 py-1 text-[13px] text-muted-foreground transition-colors disabled:cursor-not-allowed disabled:opacity-45",
                    activeFilterId === f.id && "bg-card font-medium text-foreground shadow-xs",
                  )}
                >
                  {t(f.labelKey)}
                </button>
              );
            })}
          </div>
          {memories !== null && (
            <div
              data-testid="memory-counts"
              className="text-[13px] whitespace-nowrap text-muted-foreground tabular-nums"
            >
              {t("memory.counts", { total })}
            </div>
          )}
        </div>
      }
    >
      <p className="text-[12px] text-muted-foreground">{t("memory.note")}</p>
      {!workspaceAvailable && (
        <p data-testid="memory-workspace-unavailable" className="text-[12px] text-muted-foreground">
          {t("memory.workspaceUnavailable")}
        </p>
      )}
      <div className="min-h-0 flex-1 overflow-auto rounded-lg border border-border bg-card">
        {renderListBody()}
      </div>
    </SettingsPageFrame>
  );
}
