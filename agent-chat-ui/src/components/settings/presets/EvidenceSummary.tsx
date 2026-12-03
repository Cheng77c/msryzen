// Evidence summary shared by the settings list and the template gallery: source run, metrics with
// their constraint, and a visible marker when a metric has no constraint.
"use client";

import React from "react";

import { useSettingsPresetsT } from "@/i18n/settings-presets";

import { describeConstraint, type PresetMetric } from "./presets-api";

export function EvidenceMetrics({
  metrics,
  unconstrainedTestId,
}: {
  metrics: PresetMetric[];
  unconstrainedTestId?: string;
}) {
  const t = useSettingsPresetsT();
  if (metrics.length === 0) {
    return <span className="text-fg-subtle">{t("presets.evidence.noMetrics")}</span>;
  }
  const unconstrained = metrics.some((m) => describeConstraint(m.constraint, t) === null);
  return (
    <>
      <ul className="flex flex-col gap-0.5">
        {metrics.map((m) => {
          const metric = t("presets.evidence.metric", { id: m.id, value: m.value });
          const constraint = describeConstraint(m.constraint, t);
          return (
            <li key={m.id} className="font-mono text-[12.5px]">
              {constraint ? t("presets.evidence.withConstraint", { metric, constraint }) : metric}
            </li>
          );
        })}
      </ul>
      {unconstrained && (
        <p
          data-testid={unconstrainedTestId}
          title={t("presets.unconstrainedHint")}
          className="mt-1 inline-block rounded-md bg-warning/15 px-1.5 py-0.5 text-[12px] font-medium text-warning"
        >
          {t("presets.unconstrained")}
        </p>
      )}
    </>
  );
}
