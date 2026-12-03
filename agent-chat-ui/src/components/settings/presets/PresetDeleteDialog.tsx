// Confirmation dialog before permanently deleting a preset or template; the delete always names its scope.
"use client";

import React, { useState } from "react";

import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog";
import { useSettingsPresetsT } from "@/i18n/settings-presets";

import { deletePreset, type PresetRow } from "./presets-api";

export function PresetDeleteDialog({
  row,
  threadId,
  onClose,
  onDeleted,
}: {
  row: PresetRow;
  threadId: string | null;
  onClose: () => void;
  onDeleted: () => void;
}) {
  const t = useSettingsPresetsT();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const confirm = async () => {
    if (busy) return;
    setBusy(true);
    setError(null);
    try {
      await deletePreset(row.scope, row.id, threadId);
      onDeleted();
    } catch (err) {
      setError(t("presets.error.deleteFailed", { message: err instanceof Error ? err.message : String(err) }));
    } finally {
      setBusy(false);
    }
  };

  return (
    <Dialog open onOpenChange={(open) => { if (!open && !busy) onClose(); }}>
      <DialogContent className="h-fit w-[min(28rem,94vw)] gap-3 p-5" data-testid="preset-delete-dialog">
        <DialogTitle>{t("presets.delete.title", { kind: t(`presets.kind.${row.kind}`) })}</DialogTitle>
        <DialogDescription className="text-[13px] text-muted-foreground">
          {t("presets.delete.description", {
            label: row.label, id: row.id, scope: t(`presets.scope.${row.scope}`),
          })}
        </DialogDescription>
        {error && (
          <div role="alert" data-testid="preset-delete-error" className="text-[13px] text-destructive">{error}</div>
        )}
        <div className="flex justify-end gap-2">
          <Button type="button" variant="outline" size="sm" disabled={busy} data-testid="preset-delete-cancel" onClick={onClose}>
            {t("presets.action.cancel")}
          </Button>
          <Button type="button" variant="destructive" size="sm" disabled={busy} data-testid="preset-delete-confirm" onClick={() => void confirm()}>
            {busy ? t("presets.delete.deleting") : t("presets.delete.confirm")}
          </Button>
        </div>
      </DialogContent>
    </Dialog>
  );
}
