// The warnings of a pre-run check (connection types, resource hints, an unconfirmed
// sample manifest). They never stop a run: shown as a strip under the graph's header
// until dismissed or the next run starts.
"use client";

import React from "react";

import { describeWarning, useSamplesT } from "@/i18n/samples";
import type { DagPreflightIssue } from "@/lib/dag-run";

export function PreflightWarnings({
  warnings,
  onDismiss,
}: {
  warnings: readonly DagPreflightIssue[];
  onDismiss: () => void;
}) {
  const t = useSamplesT();
  return (
    <div role="status" className="wb-warnstrip" data-testid="wb-preflight-warnings">
      <div className="wb-refusal__head">
        <strong>{t("samplesWarn.title", { count: warnings.length })}</strong>
        <button type="button" className="wb-ghost" data-testid="wb-preflight-warnings-dismiss" onClick={onDismiss}>
          {t("samplesWarn.dismiss")}
        </button>
      </div>
      <ul className="wb-refusal__list">
        {warnings.map((w, i) => (
          <li key={`${w.code}-${w.field}-${i}`} data-testid={`wb-preflight-warning-${i}`} data-code={w.code}>
            {describeWarning(w.code, w.message, t)}
          </li>
        ))}
      </ul>
    </div>
  );
}
