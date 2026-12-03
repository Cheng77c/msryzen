"use client";

/**
 * Confirm dialog behind a finding's "Save to memory" button. Pre-filled from
 * the finding; the scope is fixed to this workspace (no control to change it).
 * Failures keep the draft so the user can fix the name or text and retry.
 */
import { useState } from "react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";
import { useAutosearchT, type AutosearchKey, type AutosearchT } from "@/i18n/autosearch";
import { useSettingsMemoryT } from "@/i18n/settings-memory";
import { createErrorKey, createMemory } from "@/components/settings/memory/memory-api";
import type { Finding } from "./run-view";

const NAME_RE = /^[a-z0-9][a-z0-9-]{0,47}\.md$/;
const MAX_DESCRIPTION = 120;

function defaultName(f: Finding): string {
  const slug = `autosearch-${f.tool}-c${f.cycleId}-${f.entryId}`
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 44)
    .replace(/-+$/, "");
  return `${slug}.md`;
}

function defaultBody(f: Finding, runId: string, metrics: string | null, as: AutosearchT): string {
  const head = as("as.save.bodyHead", {
    run: runId,
    cycle: f.cycleId,
    section: as(`as.group.${f.section}` as AutosearchKey),
  });
  return [head, f.body, metrics ? as("as.save.metrics", { text: metrics }) : null].filter(Boolean).join("\n\n");
}

export function SaveFindingMemoryDialog({
  finding,
  runId,
  threadId,
  metrics,
  onClose,
  onSaved,
}: {
  finding: Finding;
  runId: string;
  threadId: string | null;
  /** e.g. "1% FDR, validation=holdout, decision=tuned"; null when unknown */
  metrics: string | null;
  onClose: () => void;
  onSaved: (name: string) => void;
}) {
  const as = useAutosearchT();
  const ts = useSettingsMemoryT();
  const [name, setName] = useState(() => defaultName(finding));
  const [description, setDescription] = useState(() => finding.body.split("\n")[0].trim().slice(0, MAX_DESCRIPTION));
  const [body, setBody] = useState(() => defaultBody(finding, runId, metrics, as));
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  function validate(): string | null {
    if (!NAME_RE.test(name)) return ts("memory.save.errName");
    const d = description.trim();
    if (!d || d.length > MAX_DESCRIPTION || /[\r\n]/.test(d)) return ts("memory.save.errSummary");
    if (!body.trim()) return ts("memory.save.errBody");
    return null;
  }

  async function submit() {
    if (busy || !threadId) return;
    const invalid = validate();
    if (invalid) {
      setError(invalid);
      return;
    }
    setBusy(true);
    setError(null);
    try {
      await createMemory({
        name,
        description: description.trim(),
        body,
        evidence: [{ kind: "autosearch", run_id: runId, tool: finding.tool }],
        threadId,
      });
      toast.success(as("as.save.toast", { name }));
      onSaved(name);
    } catch (e) {
      setError(ts(createErrorKey(e)));
    } finally {
      setBusy(false);
    }
  }

  return (
    <Dialog
      open
      onOpenChange={(open) => {
        if (!open && !busy) onClose();
      }}
    >
      <DialogContent className="h-fit max-h-[92vh] w-[min(34rem,94vw)] gap-3 overflow-y-auto p-5" data-testid="save-memory-dialog">
        <DialogTitle>{ts("memory.save.title")}</DialogTitle>
        <DialogDescription className="text-[13px] text-muted-foreground">{ts("memory.save.desc")}</DialogDescription>

        <div className="flex items-center gap-2 text-[12px] text-fg-muted">
          <span>{ts("memory.save.scope")}</span>
          <span className="rounded-md bg-muted px-1.5 py-0.5 text-foreground" data-testid="save-memory-scope">
            {ts("memory.save.scopeWorkspace")}
          </span>
        </div>

        <label className="block space-y-1">
          <span className="text-[12px] font-medium text-muted-foreground">{ts("memory.save.name")}</span>
          <Input
            data-testid="save-memory-name"
            value={name}
            disabled={busy}
            onChange={(e) => setName(e.target.value)}
            className="h-9 bg-background font-mono text-[13px]"
          />
        </label>
        <label className="block space-y-1">
          <span className="text-[12px] font-medium text-muted-foreground">{ts("memory.save.summary")}</span>
          <Input
            data-testid="save-memory-description"
            value={description}
            disabled={busy}
            onChange={(e) => setDescription(e.target.value)}
            className="h-9 bg-background text-[13px]"
          />
        </label>
        <label className="block space-y-1">
          <span className="text-[12px] font-medium text-muted-foreground">{ts("memory.save.body")}</span>
          <Textarea
            data-testid="save-memory-body"
            value={body}
            disabled={busy}
            onChange={(e) => setBody(e.target.value)}
            rows={8}
            className="min-h-32 bg-background font-mono text-[12px]"
          />
        </label>

        {!threadId && (
          <p className="text-[12px] text-warning" data-testid="save-memory-hint">
            {ts("memory.save.noThread")}
          </p>
        )}
        {error && (
          <div
            role="alert"
            data-testid="save-memory-error"
            className="rounded-lg border border-destructive/30 bg-destructive/10 px-3 py-2 text-[13px] text-destructive"
          >
            {error}
          </div>
        )}

        <div className="flex justify-end gap-2">
          <Button type="button" variant="outline" size="sm" disabled={busy} onClick={onClose}>
            {as("as.save.cancel")}
          </Button>
          <Button type="button" size="sm" disabled={busy || !threadId} data-testid="save-memory-confirm" onClick={() => void submit()}>
            {busy ? as("as.save.saving") : as("as.save.confirm")}
          </Button>
        </div>
      </DialogContent>
    </Dialog>
  );
}
