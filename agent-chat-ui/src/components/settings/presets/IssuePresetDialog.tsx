// AutoSearch "issue as preset": a dialog that sends the run to POST /api/presets with the chosen scope.
// The backend re-verifies every eligibility condition and answers 422 when one fails.
"use client";

import React, { useState } from "react";
import { useQueryState } from "nuqs";
import { toast } from "sonner";

import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog";
import { useSettingsPresetsT } from "@/i18n/settings-presets";

import { issueAutosearchPreset, PRESET_ID_RE, type PresetScope } from "./presets-api";

const SCOPES: PresetScope[] = ["workspace", "global"];
const FIELD = "w-full rounded-md border border-border bg-background px-2.5 py-1.5 text-[13px] text-foreground outline-none focus-visible:ring-2 focus-visible:ring-ring";

export function IssuePresetDialog({
  runId,
  threadId,
  onClose,
  onIssued,
}: {
  runId: string;
  threadId?: string | null;
  onClose: () => void;
  onIssued?: () => void;
}) {
  const tp = useSettingsPresetsT();
  const [id, setId] = useState("");
  const [label, setLabel] = useState("");
  const [description, setDescription] = useState("");
  const [scope, setScope] = useState<PresetScope>("workspace");
  const [urlThreadId] = useQueryState("threadId");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const submit = async () => {
    const cleanId = id.trim();
    if (!PRESET_ID_RE.test(cleanId)) {
      setError(tp("presets.as.badId"));
      return;
    }
    const name = label.trim() || cleanId;
    setBusy(true);
    setError(null);
    try {
      await issueAutosearchPreset({
        threadId: threadId ?? urlThreadId, runId, id: cleanId, label: name,
        description: description.trim(), scope,
      });
      toast.success(tp("presets.as.success", { label: name }));
      onIssued?.();
      onClose();
    } catch (err) {
      setError(tp("presets.as.failed", { message: err instanceof Error ? err.message : String(err) }));
    } finally {
      setBusy(false);
    }
  };

  return (
    <Dialog open onOpenChange={(open) => { if (!open && !busy) onClose(); }}>
      <DialogContent className="h-fit w-[min(30rem,94vw)] gap-3 p-5" data-testid="preset-issue-dialog">
        <DialogTitle>{tp("presets.as.title")}</DialogTitle>
        <DialogDescription className="text-[13px] text-muted-foreground">{tp("presets.as.subtitle")}</DialogDescription>
        <label className="flex flex-col gap-1 text-[13px]">
          {tp("presets.as.fieldId")}
          <input data-testid="preset-issue-id" className={FIELD} value={id} onChange={(e) => setId(e.target.value)} />
          <span className="text-[12px] text-fg-subtle">{tp("presets.as.fieldIdHint")}</span>
        </label>
        <label className="flex flex-col gap-1 text-[13px]">
          {tp("presets.as.fieldLabel")}
          <input data-testid="preset-issue-label" className={FIELD} value={label} onChange={(e) => setLabel(e.target.value)} />
        </label>
        <label className="flex flex-col gap-1 text-[13px]">
          {tp("presets.as.fieldDescription")}
          <textarea data-testid="preset-issue-description" className={FIELD} rows={2} value={description}
            onChange={(e) => setDescription(e.target.value)} />
        </label>
        <fieldset className="flex flex-col gap-1 text-[13px]">
          <legend className="mb-1">{tp("presets.issue.scope")}</legend>
          {SCOPES.map((s) => (
            <label key={s} className="flex items-center gap-2">
              <input type="radio" name="preset-scope" data-testid={`preset-issue-scope-${s}`} checked={scope === s}
                onChange={() => setScope(s)} />
              {s === "workspace" ? tp("presets.issue.scopeWorkspace") : tp("presets.issue.scopeGlobal")}
            </label>
          ))}
        </fieldset>
        {error && <div role="alert" data-testid="preset-issue-error" className="text-[13px] text-destructive">{error}</div>}
        <div className="flex justify-end gap-2">
          <Button type="button" variant="outline" size="sm" disabled={busy} onClick={onClose}>{tp("presets.action.cancel")}</Button>
          <Button type="button" size="sm" disabled={busy} data-testid="preset-issue-submit" onClick={() => void submit()}>
            {busy ? tp("presets.issue.submitting") : tp("presets.as.submit")}
          </Button>
        </div>
      </DialogContent>
    </Dialog>
  );
}
