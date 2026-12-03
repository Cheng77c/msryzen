// Body of the edit_workflow.save_template approval card: what is issued, where, from which run, and
// with which metric constraint. A metric without a constraint is marked as unconstrained and never hidden.
"use client";

import React from "react";

import { useSettingsPresetsT } from "@/i18n/settings-presets";

import { describeConstraint, type PresetIssuance } from "./presets-api";

function Row({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className="grid grid-cols-[5.5rem_1fr] gap-x-3 text-[13.5px]">
      <dt className="text-fg-subtle">{label}</dt>
      <dd className="min-w-0 break-words text-secondary-foreground">{children}</dd>
    </div>
  );
}

export function PresetIssuanceBody({ info }: { info: PresetIssuance }) {
  const t = useSettingsPresetsT();
  const metrics = info.metrics ?? [];
  const unconstrained = info.unconstrained === true || metrics.some((m) => m.constraint == null);
  return (
    <div className="flex flex-col gap-2" data-testid="preset-issuance">
      {info.overwrite && (
        <p data-testid="preset-issuance-overwrite" className="rounded-md border border-warning/30 bg-warning/10 px-2 py-1 text-[13px] text-warning">
          {t("presets.approval.overwrite")}
        </p>
      )}
      <dl className="flex flex-col gap-1">
        <Row label={t("presets.approval.id")}>
          <span className="font-medium text-foreground">{info.label}</span>{" "}
          <span className="rounded-md bg-muted px-1.5 py-0.5 font-mono text-[12.5px] text-foreground">{info.id}</span>
        </Row>
        <Row label={t("presets.approval.scope")}>{t(`presets.scope.${info.scope}`)}</Row>
        <Row label={t("presets.approval.run")}><span className="font-mono">{info.run_id}</span></Row>
        <Row label={t("presets.approval.validation")}>{t(`presets.evidence.validation.${info.validation}`)}</Row>
        <Row label={t("presets.approval.metrics")}>
          {metrics.length === 0 ? t("presets.evidence.noMetrics") : (
            <ul>
              {metrics.map((m) => (
                <li key={m.id} className="font-mono text-[12.5px]">
                  {t("presets.evidence.metric", { id: m.id, value: m.value })}
                  {m.constraint != null && (
                    <>{" "}<span>{m.constraint_label || describeConstraint(m.constraint, t)}</span></>
                  )}
                </li>
              ))}
            </ul>
          )}
          {unconstrained && (
            <p data-testid="preset-issuance-unconstrained" title={t("presets.unconstrainedHint")}
              className="mt-1 inline-block rounded-md bg-warning/15 px-1.5 py-0.5 text-[12px] font-medium text-warning">
              {t("presets.unconstrained")}
            </p>
          )}
        </Row>
        {(info.slots?.length ?? 0) > 0 && (
          <Row label={t("presets.approval.slots")}>
            {info.slots!.map((s) => s.name ?? s.step_id).join("、")}
          </Row>
        )}
      </dl>
    </div>
  );
}
