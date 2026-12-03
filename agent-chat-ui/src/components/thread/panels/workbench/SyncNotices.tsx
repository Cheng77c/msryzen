// The workbench says so when what it shows cannot be trusted: the status poll
// is failing, the graph document could not be read, or a save did not go
// through. All three used to be silent.
"use client";

import React from "react";

import { useLifecycleT } from "@/i18n/workbench-lifecycle";
import { useVisibleT } from "@/i18n/workbench-visible";

export function SyncNotices({
  statusStale,
  loadError,
  saveError,
  readStale = false,
  onRetryLoad,
  onRetrySave,
}: {
  statusStale: boolean;
  loadError: boolean;
  saveError: boolean;
  /** Reads of the document keep failing; what is shown may be out of date. */
  readStale?: boolean;
  onRetryLoad: () => void;
  onRetrySave: () => void;
}) {
  const tv = useVisibleT();
  const lt = useLifecycleT();
  if (!statusStale && !loadError && !saveError && !readStale) return null;
  const row: React.CSSProperties = {
    display: "flex",
    alignItems: "center",
    gap: 8,
    padding: "4px 12px",
    fontSize: 12,
    color: "var(--danger)",
    background: "color-mix(in srgb, var(--danger) 8%, transparent)",
    borderBottom: "1px solid color-mix(in srgb, var(--danger) 25%, transparent)",
  };
  return (
    <div data-testid="wb-sync-notices">
      {loadError && (
        <div role="alert" style={row} data-testid="wb-load-error">
          <span>{tv("wbv.sync.loadFailed")}</span>
          <button type="button" className="wb-ghost" data-testid="wb-load-retry" onClick={onRetryLoad}>
            {tv("wbv.sync.retryLoad")}
          </button>
        </div>
      )}
      {saveError && (
        <div role="alert" style={row} data-testid="wb-save-error">
          <span>{tv("wbv.sync.saveFailed")}</span>
          <button type="button" className="wb-ghost" data-testid="wb-save-retry" onClick={onRetrySave}>
            {tv("wbv.sync.retrySave")}
          </button>
        </div>
      )}
      {readStale && !loadError && (
        <div role="status" style={row} data-testid="wb-read-stale">
          <span>{lt("wbLife.readStale")}</span>
        </div>
      )}
      {statusStale && (
        <div role="status" style={row} data-testid="wb-status-stale" title={tv("wbv.stale.title")}>
          <span>{tv("wbv.stale.badge")}</span>
        </div>
      )}
    </div>
  );
}
