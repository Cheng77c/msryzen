// The workbench's save-as-template dialog: id, name, description and the store (workspace or global) to save into.
"use client";

import React from "react";

import { useT } from "@/i18n";
import { useWorkbenchPaletteT } from "@/i18n/workbench-palette";

import type { PresetScope } from "./presets-api";

export type SaveDraft = { id: string; label: string; description: string; scope: PresetScope };

export function TemplateSaveDialog({
  draft,
  saving,
  error,
  onChange,
  onCancel,
  onConfirm,
}: {
  draft: SaveDraft;
  saving: boolean;
  /** The backend's refusal (e.g. EVIDENCE_NOT_ELIGIBLE), shown without closing the dialog. */
  error: string | null;
  onChange: (next: SaveDraft) => void;
  onCancel: () => void;
  onConfirm: () => void;
}) {
  const tr = useT();
  const wp = useWorkbenchPaletteT();
  return (
    <div className="bu-dlg-scrim" onClick={() => !saving && onCancel()}>
      <div
        className="bu-dlg"
        role="dialog"
        aria-label={tr("template.saveTitle")}
        data-testid="wb-tpl-save-dialog"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="bu-dlg__header">
          <h3 className="bu-dlg__title">{tr("template.saveTitle")}</h3>
          <div className="bu-dlg__subtitle">{tr("template.saveSubtitle")}</div>
        </div>
        <div className="bu-dlg__body">
          <div className="bu-field">
            <label className="bu-field__label" htmlFor="bu-tpl-id">
              {tr("template.fieldId")}
            </label>
            <input
              id="bu-tpl-id"
              className="bu-input"
              value={draft.id}
              onChange={(e) => onChange({ ...draft, id: e.target.value })}
            />
            <div className="bu-field__hint">{tr("template.fieldIdHint")}</div>
          </div>
          <div className="bu-field">
            <label className="bu-field__label" htmlFor="bu-tpl-label">
              {tr("template.fieldLabel")}
            </label>
            <input
              id="bu-tpl-label"
              className="bu-input"
              value={draft.label}
              onChange={(e) => onChange({ ...draft, label: e.target.value })}
            />
          </div>
          <div className="bu-field" role="radiogroup" aria-label={wp("wbPal.tpl.saveScope")}>
            <span className="bu-field__label">{wp("wbPal.tpl.saveScope")}</span>
            {(["workspace", "global"] as const).map((sc) => (
              <label key={sc}>
                <input
                  type="radio"
                  name="bu-tpl-scope"
                  data-testid={`wb-tpl-save-scope-${sc}`}
                  checked={draft.scope === sc}
                  onChange={() => onChange({ ...draft, scope: sc })}
                />{" "}
                {sc === "workspace" ? wp("wbPal.tpl.saveScopeWorkspace") : wp("wbPal.tpl.saveScopeGlobal")}
              </label>
            ))}
          </div>
          <div className="bu-field">
            <label className="bu-field__label" htmlFor="bu-tpl-desc">
              {tr("template.fieldDescription")}
            </label>
            <textarea
              id="bu-tpl-desc"
              className="bu-textarea"
              value={draft.description}
              onChange={(e) => onChange({ ...draft, description: e.target.value })}
            />
          </div>
        </div>
        {error && (
          <div role="alert" className="bu-field__hint" data-testid="wb-tpl-save-error">
            {error}
          </div>
        )}
        <div className="bu-dlg__footer">
          <button
            type="button"
            className="wb-ghost"
            disabled={saving}
            onClick={onCancel}
          >
            {tr("common.cancel")}
          </button>
          <button
            type="button"
            className="wb-ghost"
            data-testid="wb-tpl-save-confirm"
            disabled={saving || !draft.id.trim()}
            onClick={onConfirm}
          >
            {tr("template.saveConfirm")}
          </button>
        </div>
      </div>
    </div>
  );
}
