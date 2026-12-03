// Inline edit form for a memory entry with optimistic-concurrency 409 handling.
"use client";

import React, { useState } from "react";

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";
import { useSettingsMemoryT } from "@/i18n/settings-memory";

import {
  MemoryApiError,
  saveErrorKey,
  updateMemory,
  type MemoryDetail,
} from "./memory-api";

type MemoryEditFormProps = {
  detail: MemoryDetail;
  threadId: string | null;
  onCancel: () => void;
  onSaved: (updated: MemoryDetail) => void;
  onReload: () => void;
};

export function MemoryEditForm({
  detail,
  threadId,
  onCancel,
  onSaved,
  onReload,
}: MemoryEditFormProps) {
  const t = useSettingsMemoryT();
  const [description, setDescription] = useState(detail.description);
  const [body, setBody] = useState(detail.body);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [conflict, setConflict] = useState(false);

  const handleSave = async () => {
    if (busy) return;
    setBusy(true);
    setError(null);
    setConflict(false);
    try {
      const updated = await updateMemory({
        scope: detail.scope,
        name: detail.name,
        description,
        body,
        updatedAt: detail.updated_at,
        threadId,
      });
      onSaved(updated);
    } catch (err) {
      setConflict(err instanceof MemoryApiError && err.status === 409);
      setError(t(saveErrorKey(err)));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div data-testid="memory-edit-form" className="min-h-0 flex-1 space-y-4 overflow-auto pr-1">
      <label className="block space-y-1">
        <span className="text-[12px] font-medium text-muted-foreground">
          {t("memory.edit.descriptionLabel")}
        </span>
        <Input
          data-testid="memory-edit-description"
          value={description}
          disabled={busy}
          onChange={(e) => setDescription(e.target.value)}
          className="h-9 bg-background text-[13px]"
        />
      </label>

      <label className="block space-y-1">
        <span className="text-[12px] font-medium text-muted-foreground">
          {t("memory.edit.bodyLabel")}
        </span>
        <Textarea
          data-testid="memory-edit-body"
          value={body}
          disabled={busy}
          onChange={(e) => setBody(e.target.value)}
          rows={10}
          className="min-h-40 bg-background font-mono text-[12px]"
        />
      </label>

      {error && (
        <div
          role="alert"
          data-testid="memory-edit-error"
          className="flex flex-wrap items-center gap-3 rounded-lg border border-destructive/30 bg-destructive/10 px-3 py-2 text-[13px] text-destructive"
        >
          <span>{error}</span>
          {conflict && (
            <Button
              type="button"
              variant="outline"
              size="sm"
              data-testid="memory-edit-reload"
              onClick={onReload}
            >
              {t("memory.action.reload")}
            </Button>
          )}
        </div>
      )}

      <div className="flex justify-end gap-2">
        <Button
          type="button"
          variant="outline"
          size="sm"
          disabled={busy}
          data-testid="memory-edit-cancel"
          onClick={onCancel}
        >
          {t("memory.action.cancel")}
        </Button>
        <Button
          type="button"
          size="sm"
          disabled={busy}
          data-testid="memory-edit-save"
          onClick={() => void handleSave()}
        >
          {busy ? t("memory.action.saving") : t("memory.action.save")}
        </Button>
      </div>
    </div>
  );
}
