// Settings -> Presets & templates: every workspace and global preset or template with its scope,
// evidence summary, stale warning, enable switch and confirmed delete.
"use client";

import React, { useCallback, useEffect, useState } from "react";
import { ChevronRight, Trash2 } from "lucide-react";
import { toast } from "sonner";

import { Switch } from "@/components/ui/switch";
import { useSettingsPresetsT, type SettingsPresetsT } from "@/i18n/settings-presets";

import { EmptyState, SettingsPageFrame, StatusPill } from "../shared";
import { EvidenceMetrics } from "./EvidenceSummary";
import { PresetDeleteDialog } from "./PresetDeleteDialog";
import { listPresets, setPresetEnabled, type PresetRow } from "./presets-api";

const rowKey = (r: PresetRow) => `${r.scope}-${r.id}`;
const day = (iso?: string) => (iso ? iso.slice(0, 16).replace("T", " ") : "");

function EvidenceDetail({ row, t }: { row: PresetRow; t: SettingsPresetsT }) {
  const ev = row.evidence;
  const paired = ev.heldout_paired;
  return (
    <div className="mt-2 flex flex-col gap-1 rounded-lg bg-muted/50 px-3 py-2 text-[12.5px]" data-testid={`preset-evidence-${rowKey(row)}`}>
      <div>{t(`presets.evidence.source.${ev.source}`)} · {t(`presets.evidence.validation.${ev.validation}`)}</div>
      {ev.verified_at && <div className="text-fg-muted">{t("presets.evidence.verifiedAt")} {day(ev.verified_at)}</div>}
      {paired && (
        <div>{t("presets.evidence.paired", { gained: paired.gained ?? 0, lost: paired.lost ?? 0, p: paired.p_gain ?? "-" })}</div>
      )}
      {row.tool_configs && Object.keys(row.tool_configs).length > 0 && (
        <div>
          <span className="text-fg-muted">{t("presets.configs")}</span>
          {Object.entries(row.tool_configs).map(([tool, params]) => (
            <div key={tool} className="font-mono">
              {tool}: {Object.entries(params).map(([k, v]) => `${k}=${String(v)}`).join("  ")}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

function PresetItem({
  row, t, open, busy, onToggleOpen, onToggleEnabled, onDelete,
}: {
  row: PresetRow;
  t: SettingsPresetsT;
  open: boolean;
  busy: boolean;
  onToggleOpen: () => void;
  onToggleEnabled: (enabled: boolean) => void;
  onDelete: () => void;
}) {
  const key = rowKey(row);
  return (
    <li data-testid={`preset-row-${key}`} className="border-b border-border px-4 py-3 last:border-b-0">
      <div className="flex items-start gap-3">
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-[14px] font-medium text-foreground">{row.label}</span>
            <span className="font-mono text-[12px] text-fg-muted">{row.id}</span>
            <StatusPill status={row.kind} tone="off" label={t(`presets.kind.${row.kind}`)} />
            <StatusPill status={row.scope} tone="off" label={t(`presets.scope.${row.scope}`)} />
            <StatusPill status={row.enabled ? "enabled" : "disabled"} tone={row.enabled ? "ok" : "off"}
              label={t(row.enabled ? "presets.status.enabled" : "presets.status.disabled")} />
          </div>
          {row.description && <p className="mt-0.5 text-[13px] text-muted-foreground">{row.description}</p>}
          <div className="mt-1 text-[12.5px]">
            <span className="text-fg-muted">{t("presets.evidence.run")}</span>{" "}
            <span className="font-mono">{row.evidence.run_id}</span>
            <EvidenceMetrics metrics={row.evidence.metrics ?? []} unconstrainedTestId={`preset-unconstrained-${key}`} />
          </div>
          {row.stale && (
            <p data-testid={`preset-stale-${key}`} className="mt-1 rounded-md border border-warning/30 bg-warning/10 px-2 py-1 text-[12.5px] text-warning">
              <span className="font-medium">{t("presets.stale")}</span>
              {" "}{t("presets.staleHint", { reason: row.stale_reason || t("presets.staleNoReason") })}
            </p>
          )}
          <button type="button" aria-expanded={open} data-testid={`preset-evidence-toggle-${key}`} onClick={onToggleOpen}
            className="mt-1 flex items-center gap-1 text-[12.5px] text-fg-muted hover:text-foreground">
            <ChevronRight className={`size-3.5 transition-transform ${open ? "rotate-90" : ""}`} aria-hidden />
            {open ? t("presets.evidence.hide") : t("presets.evidence.show")}
          </button>
          {open && <EvidenceDetail row={row} t={t} />}
        </div>
        <Switch checked={row.enabled} disabled={busy} data-testid={`preset-toggle-${key}`}
          aria-label={t("presets.toggleAria", { label: row.label })} onCheckedChange={onToggleEnabled} />
        <button type="button" data-testid={`preset-delete-${key}`} aria-label={t("presets.action.delete")} title={t("presets.action.delete")}
          onClick={onDelete} className="rounded-md p-1.5 text-fg-muted hover:bg-hover hover:text-destructive">
          <Trash2 className="size-4" aria-hidden />
        </button>
      </div>
    </li>
  );
}

export function PresetsManagement({ threadId }: { threadId: string | null }) {
  const t = useSettingsPresetsT();
  const [rows, setRows] = useState<PresetRow[] | null>(null);
  const [failed, setFailed] = useState(false);
  const [reload, setReload] = useState(0);
  const [open, setOpen] = useState<ReadonlySet<string>>(() => new Set());
  const [busy, setBusy] = useState<string | null>(null);
  const [pendingDelete, setPendingDelete] = useState<PresetRow | null>(null);

  useEffect(() => {
    let cancelled = false;
    void listPresets(threadId).then(
      (list) => { if (!cancelled) { setRows(list); setFailed(false); } },
      () => { if (!cancelled) setFailed(true); },
    );
    return () => { cancelled = true; };
  }, [threadId, reload]);

  const refresh = useCallback(() => setReload((n) => n + 1), []);

  const toggleEnabled = async (row: PresetRow, enabled: boolean) => {
    setBusy(rowKey(row));
    try {
      await setPresetEnabled(row.scope, row.id, enabled, threadId);
      refresh();
    } catch (err) {
      toast.error(t("presets.error.toggleFailed", { message: err instanceof Error ? err.message : String(err) }));
    } finally {
      setBusy(null);
    }
  };

  const toggleOpen = (key: string) =>
    setOpen((prev) => {
      const next = new Set(prev);
      if (next.has(key)) next.delete(key);
      else next.add(key);
      return next;
    });

  let body: React.ReactNode;
  if (failed && rows === null) body = <EmptyState>{t("presets.unavailable")}</EmptyState>;
  else if (rows === null) body = <EmptyState>{t("presets.loading")}</EmptyState>;
  else if (rows.length === 0) body = <div data-testid="presets-empty"><EmptyState>{t("presets.empty")}</EmptyState></div>;
  else
    body = (
      <ul>
        {rows.map((row) => (
          <PresetItem key={rowKey(row)} row={row} t={t} open={open.has(rowKey(row))} busy={busy === rowKey(row)}
            onToggleOpen={() => toggleOpen(rowKey(row))}
            onToggleEnabled={(enabled) => void toggleEnabled(row, enabled)}
            onDelete={() => setPendingDelete(row)} />
        ))}
      </ul>
    );

  return (
    <SettingsPageFrame
      title={t("presets.title")}
      toolbar={rows !== null ? (
        <div data-testid="presets-counts" className="text-[13px] whitespace-nowrap text-muted-foreground tabular-nums">
          {t("presets.counts", { total: rows.length })}
        </div>
      ) : undefined}
    >
      <p className="text-[12px] text-muted-foreground">{t("presets.note")}</p>
      {!threadId && (
        <p data-testid="presets-workspace-unavailable" className="text-[12px] text-muted-foreground">
          {t("presets.workspaceUnavailable")}
        </p>
      )}
      <div className="min-h-0 flex-1 overflow-auto rounded-lg border border-border bg-card">{body}</div>
      {pendingDelete && (
        <PresetDeleteDialog row={pendingDelete} threadId={threadId} onClose={() => setPendingDelete(null)}
          onDeleted={() => { setPendingDelete(null); refresh(); }} />
      )}
    </SettingsPageFrame>
  );
}
