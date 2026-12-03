// Confirmation dialog before permanently deleting a memory entry.
"use client";

import React, { useState } from "react";

import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog";
import { useSettingsMemoryT } from "@/i18n/settings-memory";

import { deleteMemory, type MemoryScope } from "./memory-api";

type MemoryDeleteDialogProps = {
  scope: MemoryScope;
  name: string;
  threadId: string | null;
  onClose: () => void;
  onDeleted: () => void;
};

export function MemoryDeleteDialog({
  scope,
  name,
  threadId,
  onClose,
  onDeleted,
}: MemoryDeleteDialogProps) {
  const t = useSettingsMemoryT();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleConfirm = async () => {
    if (busy) return;
    setBusy(true);
    setError(null);
    try {
      await deleteMemory(scope, name, threadId);
      onDeleted();
    } catch {
      setError(t("memory.error.deleteFailed"));
    } finally {
      setBusy(false);
    }
  };

  return (
    <Dialog
      open
      onOpenChange={(open) => {
        if (!open && !busy) onClose();
      }}
    >
      <DialogContent
        className="h-fit w-[min(28rem,94vw)] gap-3 p-5"
        data-testid="memory-delete-dialog"
      >
        <DialogTitle>{t("memory.delete.title")}</DialogTitle>
        <DialogDescription className="text-[13px] text-muted-foreground">
          {t("memory.delete.description", { name })}
        </DialogDescription>
        {error && (
          <div role="alert" data-testid="memory-delete-error" className="text-[13px] text-destructive">
            {error}
          </div>
        )}
        <div className="flex justify-end gap-2">
          <Button
            type="button"
            variant="outline"
            size="sm"
            disabled={busy}
            data-testid="memory-delete-cancel"
            onClick={onClose}
          >
            {t("memory.action.cancel")}
          </Button>
          <Button
            type="button"
            variant="destructive"
            size="sm"
            disabled={busy}
            data-testid="memory-delete-confirm"
            onClick={() => void handleConfirm()}
          >
            {busy ? t("memory.delete.deleting") : t("memory.delete.confirm")}
          </Button>
        </div>
      </DialogContent>
    </Dialog>
  );
}
