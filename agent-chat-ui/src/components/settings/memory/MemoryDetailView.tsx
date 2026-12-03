// Detail panel for a single memory entry with provenance, editing, and confirmed deletion.
"use client";

import React, { useEffect, useRef, useState } from "react";

import { Button } from "@/components/ui/button";
import { useSettingsMemoryT } from "@/i18n/settings-memory";
import { formatMinute } from "@/lib/time";

import { EmptyState, StatusPill } from "../shared";
import {
  AUTHOR_KEY,
  EVIDENCE_STATUS_KEY,
  getMemory,
  type EvidenceRef,
  ORIGIN_KEY,
  type MemoryDetail,
  type MemoryScope,
} from "./memory-api";
import { MemoryDeleteDialog } from "./MemoryDeleteDialog";
import { MemoryEditForm } from "./MemoryEditForm";

type MemoryDetailViewProps = {
  scope: MemoryScope;
  name: string;
  threadId: string | null;
  onBack: () => void;
  onUpdated: (updated: MemoryDetail) => void;
  onDeleted: (scope: MemoryScope, name: string) => void;
  onNavigateThread?: (threadId: string) => void;
};

type FieldProps = {
  label: string;
  children: React.ReactNode;
};

function Field({ label, children }: FieldProps) {
  return (
    <div className="space-y-1">
      <h3 className="text-[12px] font-medium text-muted-foreground">{label}</h3>
      <div className="text-[13px] text-foreground">{children}</div>
    </div>
  );
}

type SourceThreadValueProps = {
  threadId: string;
  exists: boolean;
  onNavigateThread?: (threadId: string) => void;
};

function SourceThreadValue({ threadId, exists, onNavigateThread }: SourceThreadValueProps) {
  const t = useSettingsMemoryT();
  if (!exists) {
    return (
      <span data-testid="memory-source-thread-deleted" className="text-muted-foreground">
        {t("memory.detail.sourceThreadDeleted")}
      </span>
    );
  }
  return (
    <a
      href={`/?threadId=${encodeURIComponent(threadId)}`}
      data-testid="memory-source-thread-link"
      onClick={(event) => {
        if (!onNavigateThread) return;
        event.preventDefault();
        onNavigateThread(threadId);
      }}
      className="text-brand underline-offset-4 hover:underline"
    >
      {t("memory.detail.sourceThreadOpen")}
    </a>
  );
}

const formatConstraint = (c: EvidenceRef["constraint"]): string | null =>
  c && Object.keys(c).length > 0
    ? Object.entries(c).map(([k, v]) => `${k}=${String(v)}`).join(", ")
    : null;

function EvidenceBlock({ detail }: { detail: MemoryDetail }) {
  const t = useSettingsMemoryT();
  const refs = detail.evidence ?? [];
  if (refs.length === 0) return null;
  const status = detail.evidence_status;
  return (
    <div data-testid="memory-evidence" className="space-y-2">
      <h3 className="text-[12px] font-medium text-muted-foreground">{t("memory.evidence.title")}</h3>
      {status && status !== "valid" && (
        <div data-testid="memory-evidence-status" className="space-y-1">
          <StatusPill status={status} tone="warn" label={t(EVIDENCE_STATUS_KEY[status])} />
          <p className="text-[12px] text-warning">
            {t(status === "missing_run" ? "memory.evidence.missingRunNote" : "memory.evidence.dataChangedNote")}
          </p>
        </div>
      )}
      <ul className="space-y-2">
        {refs.map((ref) => {
          const constraint = formatConstraint(ref.constraint);
          return (
            <li
              key={`${ref.kind}-${ref.run_id}-${ref.metric_id ?? ""}`}
              data-testid="memory-evidence-item"
              className="rounded-lg border border-border bg-muted p-2.5 text-[12px] space-y-0.5"
            >
              <div>
                {t(`memory.evidence.kind.${ref.kind}`)} · {t("memory.evidence.run")}{" "}
                <span className="font-mono">{ref.run_id}</span>
                {ref.tool && (
                  <>
                    {" · "}
                    {t("memory.evidence.tool")} <span className="font-mono">{ref.tool}</span>
                  </>
                )}
              </div>
              {ref.metric_id && (
                <div>
                  {t("memory.evidence.metric")} <span className="font-mono">{ref.metric_id}</span>
                  {ref.metric_value != null && <span className="font-mono tabular-nums"> {ref.metric_value}</span>}
                </div>
              )}
              <div className="text-muted-foreground">
                {t("memory.evidence.constraint")}: {constraint ?? t("memory.evidence.noConstraint")}
              </div>
            </li>
          );
        })}
      </ul>
    </div>
  );
}

const formatTimestamp = (iso: string): string => formatMinute(iso) ?? iso;

type MemoryReadOnlyBodyProps = {
  detail: MemoryDetail;
  onNavigateThread?: (threadId: string) => void;
};

function MemoryReadOnlyBody({ detail, onNavigateThread }: MemoryReadOnlyBodyProps) {
  const t = useSettingsMemoryT();
  return (
    <div className="min-h-0 flex-1 space-y-4 overflow-auto pr-1">
      <Field label={t("memory.detail.description")}>{detail.description}</Field>
      {detail.stale && (
        <p className="text-[12px] text-warning">{t("memory.detail.staleNote")}</p>
      )}
      <Field label={t("memory.detail.author")}>{t(AUTHOR_KEY[detail.written_by])}</Field>
      {detail.source_thread && (
        <Field label={t("memory.detail.sourceThread")}>
          <SourceThreadValue
            threadId={detail.source_thread}
            exists={detail.source_thread_exists}
            onNavigateThread={onNavigateThread}
          />
        </Field>
      )}
      <EvidenceBlock detail={detail} />
      <Field label={t("memory.detail.created")}>{formatTimestamp(detail.created_at)}</Field>
      <Field label={t("memory.detail.updated")}>{formatTimestamp(detail.updated_at)}</Field>
      <Field label={t("memory.detail.content")}>
        <pre
          data-testid="memory-detail-body"
          className="rounded-lg border border-border bg-muted p-3 font-mono text-[12px] whitespace-pre-wrap"
        >
          {detail.body}
        </pre>
      </Field>
    </div>
  );
}

export function MemoryDetailView({
  scope,
  name,
  threadId,
  onBack,
  onUpdated,
  onDeleted,
  onNavigateThread,
}: MemoryDetailViewProps) {
  const t = useSettingsMemoryT();
  const [detail, setDetail] = useState<MemoryDetail | null>(null);
  const [failed, setFailed] = useState(false);
  const [editing, setEditing] = useState(false);
  const [confirmingDelete, setConfirmingDelete] = useState(false);
  const [reloadTick, setReloadTick] = useState(0);
  const onUpdatedRef = useRef(onUpdated);
  onUpdatedRef.current = onUpdated;

  useEffect(() => {
    let cancelled = false;
    setDetail(null);
    setFailed(false);
    setEditing(false);
    getMemory(scope, name, threadId)
      .then((data) => {
        if (cancelled) return;
        setDetail(data);
        if (reloadTick > 0) onUpdatedRef.current(data);
      })
      .catch(() => {
        if (!cancelled) setFailed(true);
      });
    return () => {
      cancelled = true;
    };
  }, [scope, name, threadId, reloadTick]);

  const handleSaved = (updated: MemoryDetail) => {
    setDetail(updated);
    setEditing(false);
    onUpdated(updated);
  };

  const renderContent = () => {
    if (failed) return <EmptyState>{t("memory.detail.unavailable")}</EmptyState>;
    if (detail === null) return <EmptyState>{t("memory.loading")}</EmptyState>;
    if (editing) {
      return (
        <MemoryEditForm
          detail={detail}
          threadId={threadId}
          onCancel={() => setEditing(false)}
          onSaved={handleSaved}
          onReload={() => setReloadTick((n) => n + 1)}
        />
      );
    }
    return <MemoryReadOnlyBody detail={detail} onNavigateThread={onNavigateThread} />;
  };

  return (
    <div data-testid="memory-detail" className="flex min-h-0 flex-1 flex-col gap-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-x-3 gap-y-2">
          <button
            type="button"
            data-testid="memory-detail-back"
            onClick={onBack}
            className="rounded-lg border border-border px-2.5 py-1 text-[13px] text-muted-foreground hover:bg-muted"
          >
            {t("memory.detail.back")}
          </button>
          {detail && (
            <span className="text-[14px] font-medium text-foreground">{detail.name}</span>
          )}
          {detail && (
            <StatusPill
              status={detail.scope}
              tone="off"
              label={t(ORIGIN_KEY[detail.scope])}
            />
          )}
          {detail?.stale && (
            <StatusPill
              status="stale"
              tone="warn"
              label={t("memory.status.stale")}
            />
          )}
        </div>
        {detail && !editing && (
          <div className="flex items-center gap-2">
            <Button
              type="button"
              variant="outline"
              size="sm"
              data-testid="memory-edit-btn"
              onClick={() => setEditing(true)}
            >
              {t("memory.action.edit")}
            </Button>
            <Button
              type="button"
              variant="destructive"
              size="sm"
              data-testid="memory-delete-btn"
              onClick={() => setConfirmingDelete(true)}
            >
              {t("memory.action.delete")}
            </Button>
          </div>
        )}
      </div>

      {renderContent()}

      {confirmingDelete && detail && (
        <MemoryDeleteDialog
          scope={detail.scope}
          name={detail.name}
          threadId={threadId}
          onClose={() => setConfirmingDelete(false)}
          onDeleted={() => {
            setConfirmingDelete(false);
            onDeleted(detail.scope, detail.name);
          }}
        />
      )}
    </div>
  );
}
