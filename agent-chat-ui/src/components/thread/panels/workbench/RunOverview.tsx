// The header's run overview: a thin bar split by run state and one count per
// state present. A count is a button that selects a step in that state on the
// canvas (the canvas then keeps it in view); a second click moves to the next.
// Hidden until some step of the graph has run.
"use client";

import React, { useMemo } from "react";

import { useWorkbenchCanvasT } from "@/i18n/workbench-canvas";
import { RUN_BUCKETS, nextInBucket, summarizeRuns } from "./lib/runOverview";

export function RunOverview({
  stepIds,
  statusByStep,
  selectedStepId,
  onLocate,
}: {
  stepIds: readonly string[];
  statusByStep: ReadonlyMap<string, { status: string }>;
  selectedStepId: string | null;
  onLocate: (stepId: string) => void;
}) {
  const ct = useWorkbenchCanvasT();
  const { byBucket, anyRun } = useMemo(
    () => summarizeRuns(stepIds, statusByStep),
    [stepIds, statusByStep],
  );
  if (!anyRun) return null;
  const shown = RUN_BUCKETS.filter((b) => byBucket[b].length > 0).map((b) => ({
    bucket: b,
    ids: byBucket[b],
    label: ct(`wbCanvas.overview.${b}` as const, { count: byBucket[b].length }),
  }));
  return (
    <div className="wb-overview" role="group" aria-label={ct("wbCanvas.overview.aria")} data-testid="wb-overview">
      <span className="wb-overview__bar" aria-hidden>
        {shown.map(({ bucket, ids }) => (
          <span
            key={bucket}
            className={`wb-overview__seg wb-overview--${bucket}`}
            style={{ flexGrow: ids.length }}
          />
        ))}
      </span>
      {shown.map(({ bucket, ids, label }) => (
        <button
          key={bucket}
          type="button"
          className="wb-overview__count"
          data-testid={`wb-overview-${bucket}`}
          title={ct("wbCanvas.overview.locate")}
          onClick={() => {
            const id = nextInBucket(ids, selectedStepId);
            if (id) onLocate(id);
          }}
        >
          <span className={`wb-overview__dot wb-overview--${bucket}`} aria-hidden />
          {label}
        </button>
      ))}
      <span className="sr-only" role="status">
        {ct("wbCanvas.overview.status", {
          summary: shown.map((s) => s.label).join(ct("wbCanvas.overview.sep")),
        })}
      </span>
    </div>
  );
}
