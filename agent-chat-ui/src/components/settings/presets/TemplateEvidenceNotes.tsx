// Stale warning and evidence summary on a template-gallery card (a metric without a constraint is marked).
"use client";

import React from "react";
import { Trash2 } from "lucide-react";

import { useT } from "@/i18n";
import { useWorkbenchPaletteT } from "@/i18n/workbench-palette";

import { EvidenceMetrics } from "./EvidenceSummary";
import type { PresetMetric, PresetScope } from "./presets-api";

export function TemplateEvidenceNotes({
  stale,
  staleReason,
  evidence,
}: {
  stale?: boolean;
  staleReason?: string | null;
  evidence?: { run_id?: string; metrics?: PresetMetric[] } | null;
}) {
  const wp = useWorkbenchPaletteT();
  return (
    <>
      {stale && (
        <div className="wb-tpl-card__note" data-testid="wb-tpl-stale">
          {wp("wbPal.tpl.stale", { reason: staleReason || wp("wbPal.tpl.staleNoReason") })}
        </div>
      )}
      {evidence && (
        <div className="wb-tpl-card__note">
          {evidence.run_id && <div>{wp("wbPal.tpl.evidenceRun", { run: evidence.run_id })}</div>}
          <EvidenceMetrics metrics={evidence.metrics ?? []} unconstrainedTestId="wb-tpl-unconstrained" />
        </div>
      )}
    </>
  );
}

/** The store a template lives in, and its delete button (a delete always names that store). */
export function TemplateScopeControls({
  scope,
  id,
  onDelete,
}: {
  scope: PresetScope;
  id: string;
  onDelete: () => void;
}) {
  const tr = useT();
  const wp = useWorkbenchPaletteT();
  return (
    <>
      <span className="bu-tpl-card__badge">{wp(`wbPal.tpl.scope.${scope}`)}</span>
      <button
        type="button"
        className="wb-ghost wb-ghost--sq"
        // Not `wb-tpl-...`: that prefix means "a template card" to the suite that enumerates a group's cards.
        data-testid={`wb-del-${id}`}
        aria-label={tr("template.delete")}
        title={tr("template.delete")}
        onClick={(e) => {
          e.stopPropagation();
          onDelete();
        }}
      >
        <Trash2 size={12} aria-hidden />
      </button>
    </>
  );
}
