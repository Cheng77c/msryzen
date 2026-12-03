// What the workbench shows when the session did its work outside it: no graph has steps, but
// AutoSearch runs or outputs exist. Entries only jump to panels that already exist.
"use client";

import React from "react";
import { FileText, FlaskConical, Plus } from "lucide-react";

import { useRunT } from "@/i18n/run-wording";
import { useWorkbenchCanvasT } from "@/i18n/workbench-canvas";
import { clockOf } from "@/lib/run-summary";
import { latestOutput, latestSweep, sweepRecency, type ThreadOutcomes } from "@/lib/thread-outcomes";

export function OutcomesEmpty({
  outcomes,
  closedCount,
  onOpenAutoSearch,
  onOpenOutputs,
  onNew,
  onShowClosed,
}: {
  outcomes: ThreadOutcomes;
  closedCount: number;
  onOpenAutoSearch: (runId: string | null) => void;
  onOpenOutputs: () => void;
  onNew: () => void;
  onShowClosed: () => void;
}) {
  const ct = useWorkbenchCanvasT();
  const rt = useRunT();
  const sweep = latestSweep(outcomes.sweeps);
  const output = latestOutput(outcomes.outputs);
  const recency = sweep ? sweepRecency(sweep, rt) : "";
  const outClock = output ? clockOf(output.updated_at) : "";
  return (
    <div className="wb-empty" data-testid="wb-outcomes-empty">
      <div className="wb-empty__card wb-empty__card--wide">
        <p className="wb-empty__title">{ct("wbCanvas.outcomes.title")}</p>
        {sweep && (
          <div className="wb-empty__row" data-testid="wb-outcomes-sweeps">
            <FlaskConical size={14} strokeWidth={1.6} aria-hidden />
            <span className="wb-empty__body">
              {ct("wbCanvas.outcomes.sweeps", { count: outcomes.sweeps.length })}
              {recency ? ct("wbCanvas.outcomes.latestRun", { what: recency }) : ""}
            </span>
            <button type="button" className="wb-empty__btn" onClick={() => onOpenAutoSearch(sweep.run_id)}>
              {ct("wbCanvas.outcomes.openAutoSearch")}
            </button>
          </div>
        )}
        {output && (
          <div className="wb-empty__row" data-testid="wb-outcomes-outputs">
            <FileText size={14} strokeWidth={1.6} aria-hidden />
            <span className="wb-empty__body">
              {ct("wbCanvas.outcomes.outputs", { count: outcomes.outputs.length })}
              {ct("wbCanvas.outcomes.latestOutput", { what: [output.title, outClock].filter(Boolean).join(" · ") })}
            </span>
            <button type="button" className="wb-empty__btn" onClick={onOpenOutputs}>
              {ct("wbCanvas.outcomes.viewOutputs")}
            </button>
          </div>
        )}
        <div className="wb-empty__actions">
          <button type="button" className="wb-empty__btn wb-empty__btn--primary" onClick={onNew}>
            <Plus size={14} strokeWidth={1.6} aria-hidden />
            {ct("wbCanvas.outcomes.newGraph")}
          </button>
          {closedCount > 0 && (
            <button type="button" className="wb-empty__btn" onClick={onShowClosed}>
              {ct("wbCanvas.outcomes.closed")}
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
