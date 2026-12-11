"use client";

import { useAutosearchT } from "@/i18n/autosearch";
import type { HarnessArchive } from "@/lib/sweep-types";
import { orderedDimensions } from "./harness-helpers";
import { fmtNum } from "./run-view";

type ElitesSummaryCardProps = {
  archive: HarnessArchive | null | undefined;
  metricDimensions?: string[];
  incumbentId?: string | null;
};

export function ElitesSummaryCard(props: ElitesSummaryCardProps) {
  const { archive, metricDimensions, incumbentId } = props;
  const as = useAutosearchT();
  const dims = orderedDimensions(archive, metricDimensions);
  const hasAnyElite = Object.keys(archive?.elites ?? {}).length > 0;

  if (dims.length === 0 && !hasAnyElite) {
    return null;
  }

  return (
    <section
      className="rounded-xl border border-line bg-surface-2 px-4 py-3"
      data-testid="elites-summary-card"
    >
      <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
        <h2 className="text-[13px] font-semibold text-foreground">{as("as.harness.elitesTitle")}</h2>
        {incumbentId && (
          <span className="font-mono text-xs text-fg-muted">
            {as("as.harness.incumbent")}: {incumbentId}
          </span>
        )}
      </div>

      {!hasAnyElite ? (
        <p className="mt-2 text-xs text-fg-subtle">{as("as.harness.elitesEmpty")}</p>
      ) : (
        <div className="mt-2.5 grid grid-cols-[minmax(0,1fr)_auto_auto] items-baseline gap-x-4 gap-y-1.5 text-xs">
          <span className="text-fg-subtle">{as("as.harness.dimension")}</span>
          <span className="text-right text-fg-subtle">{as("as.harness.score")}</span>
          <span className="text-right text-fg-subtle">{as("as.harness.eliteTrial")}</span>

          {dims.map((dim) => {
            const trialId = archive?.elites?.[dim];
            const score = archive?.scores?.[dim];
            const isIncumbent = Boolean(incumbentId && trialId === incumbentId);
            return (
              <div
                key={dim}
                className="contents"
                data-testid="elite-dimension-row"
                data-dimension={dim}
              >
                <span className="truncate font-mono text-foreground">{dim}</span>
                <span className="text-right font-mono font-semibold tabular-nums text-foreground">
                  {fmtNum(score)}
                </span>
                <span className="flex items-center justify-end gap-1.5 font-mono text-fg-muted">
                  <span>{trialId ?? "—"}</span>
                  {isIncumbent && (
                    <span className="rounded-full bg-success/15 px-1.5 py-0.5 font-sans text-[10px] font-medium text-success">
                      {as("as.harness.incumbent")}
                    </span>
                  )}
                </span>
              </div>
            );
          })}
        </div>
      )}
    </section>
  );
}
