"use client";

import { useEffect, useState } from "react";
import { toast } from "sonner";

import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogTitle,
} from "@/components/ui/dialog";
import { useJobsT, type JobsT } from "@/i18n/jobs";
import { resolveBrowserApiBase } from "@/lib/backend-url";
import { formatBytes } from "@/lib/session-delete";

interface LegacyDataEntry {
  path: string;
  version: string | null;
  bytes: number;
}

function parseEntry(raw: unknown): LegacyDataEntry | null {
  if (!raw || typeof raw !== "object") return null;
  const r = raw as Record<string, unknown>;
  const path = typeof r.path === "string" ? r.path : "";
  if (!path) return null;
  let version: string | null = null;
  if (typeof r.version === "number" && Number.isFinite(r.version)) {
    version = String(r.version);
  } else if (typeof r.version === "string" && r.version) {
    version = r.version;
  }
  const bytes = typeof r.bytes === "number" && Number.isFinite(r.bytes) ? r.bytes : 0;
  return { path, version, bytes };
}

function parseEntries(raw: unknown): LegacyDataEntry[] {
  let list: unknown[] = [];
  if (Array.isArray(raw)) {
    list = raw;
  } else if (raw && typeof raw === "object" && Array.isArray((raw as { items?: unknown }).items)) {
    list = (raw as { items: unknown[] }).items;
  }
  return list.map(parseEntry).filter((x): x is LegacyDataEntry => x !== null);
}

function formatEntryLabel(t: JobsT, entry: LegacyDataEntry): string {
  const size = formatBytes(entry.bytes);
  if (!entry.version) return `${t("legacy.versionUnknown")} · ${size}`;
  return t("legacy.versionRow", { version: entry.version, size });
}

/**
 * Startup prompt for legacy unmigrated data directories (§9.4).
 * Lists detected versions and total disk size, requiring explicit `{ confirmed: true }`
 * deletion or deferring silently for the rest of the current session.
 */
export function LegacyDataDialog() {
  const t = useJobsT();
  const [entries, setEntries] = useState<LegacyDataEntry[]>([]);
  const [open, setOpen] = useState(false);
  const [deferred, setDeferred] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (deferred) return;
    let alive = true;
    const base = resolveBrowserApiBase();
    fetch(`${base}/api/state/legacy-data`, { cache: "no-store" })
      .then((res) => (res.ok ? res.json() : []))
      .then((body: unknown) => {
        if (!alive) return;
        const parsed = parseEntries(body);
        setEntries(parsed);
        setOpen(parsed.length > 0);
      })
      .catch(() => {
        // Ignore startup probe failure so the chat shell still loads.
      });
    return () => {
      alive = false;
    };
  }, [deferred]);

  function handleDefer() {
    if (deleting) return;
    setDeferred(true);
    setOpen(false);
  }

  async function handleDelete() {
    if (deleting) return;
    setDeleting(true);
    setError(null);
    const base = resolveBrowserApiBase();
    try {
      const res = await fetch(`${base}/api/state/legacy-data/delete`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ confirmed: true }),
      });
      if (!res.ok) {
        throw new Error(`HTTP ${res.status}`);
      }
      toast.success(t("legacy.deleteDone"));
      setDeferred(true);
      setOpen(false);
    } catch {
      setError(t("legacy.deleteFailed"));
    } finally {
      setDeleting(false);
    }
  }

  return (
    <Dialog open={open} onOpenChange={(next) => !next && handleDefer()}>
      <DialogContent
        className="h-auto max-h-[85vh] w-[min(32rem,92vw)] gap-0 overflow-y-auto p-6"
        data-testid="legacy-data-dialog"
      >
        <DialogTitle className="text-base">{t("legacy.title")}</DialogTitle>
        <DialogDescription className="mt-2">{t("legacy.body")}</DialogDescription>

        <div className="mt-3 text-sm">
          <p className="font-medium text-foreground">{t("legacy.listLabel")}</p>
          <ul className="mt-1.5 flex flex-col gap-1 text-xs text-fg-muted">
            {entries.map((entry) => (
              <li key={entry.path} className="break-all">
                <span>{formatEntryLabel(t, entry)}</span>
                <span className="ml-2 text-fg-subtle">{entry.path}</span>
              </li>
            ))}
          </ul>
        </div>

        {error && (
          <p role="alert" className="mt-3 text-xs text-danger">
            {error}
          </p>
        )}

        <div className="mt-5 flex justify-end gap-2">
          <Button
            type="button"
            variant="outline"
            disabled={deleting}
            onClick={handleDefer}
          >
            {t("legacy.action.defer")}
          </Button>
          <Button
            type="button"
            variant="destructive"
            disabled={deleting}
            onClick={() => void handleDelete()}
          >
            {deleting ? t("legacy.action.deleting") : t("legacy.action.delete")}
          </Button>
        </div>
      </DialogContent>
    </Dialog>
  );
}
