"use client";

import { useEffect, useState } from "react";

import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog";
import { useT } from "@/i18n";
import { apiError } from "@/lib/api-error";
import { resolveBrowserApiBase } from "@/lib/backend-url";

interface RunningJobItem {
  id: string;
  label: string;
  duration: string;
}

const ACTIVE_NODE_STATUSES = new Set(["PENDING", "RUNNING", "CANCEL_REQUESTED"]);

function formatElapsed(startedAt?: string | null): string {
  if (!startedAt) return "";
  const ms = Date.now() - Date.parse(startedAt);
  if (!Number.isFinite(ms) || ms < 0) return "";
  const mins = Math.round(ms / 60_000);
  if (mins < 60) return `${mins}m`;
  return `${(ms / 3_600_000).toFixed(1)}h`;
}

interface TreeNodeLike {
  node_id?: unknown;
  status?: unknown;
  tool?: unknown;
  started_at?: string | null;
  submitted_at?: string | null;
}

function collectTreeJobs(treesRes: { trees?: { nodes?: TreeNodeLike[] }[] } | null): RunningJobItem[] {
  const items: RunningJobItem[] = [];
  for (const tree of treesRes?.trees ?? []) {
    for (const node of tree?.nodes ?? []) {
      const status = String(node?.status ?? "").toUpperCase();
      if (!ACTIVE_NODE_STATUSES.has(status)) continue;
      items.push({
        id: String(node.node_id ?? ""),
        label: String(node.tool || node.node_id || ""),
        duration: formatElapsed(node.started_at ?? node.submitted_at),
      });
    }
  }
  return items;
}

async function fetchJobsJson(endpoint: string, fallback: string): Promise<Record<string, unknown>> {
  const res = await fetch(endpoint, { cache: "no-store" });
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(apiError(body, fallback));
  return (body && typeof body === "object" ? body : {}) as Record<string, unknown>;
}

async function loadRunningJobs(threadId: string, sweepLabel: string): Promise<RunningJobItem[]> {
  const base = resolveBrowserApiBase() || "/api";
  const q = encodeURIComponent(threadId);
  const [treesRes, sweepsRes] = await Promise.all([
    fetchJobsJson(`${base}/trees?thread_id=${q}`, "Failed to load pipeline jobs"),
    fetchJobsJson(`${base}/autosearch?thread_id=${q}&state=RUNNING`, "Failed to load auto-search sweeps"),
  ]);
  const items = collectTreeJobs(treesRes as { trees?: { nodes?: TreeNodeLike[] }[] });
  const runs = Array.isArray(sweepsRes.runs) ? sweepsRes.runs : [];
  for (const sw of runs) {
    const rec = sw as { run_id?: unknown; created_at?: string | null };
    items.push({
      id: String(rec?.run_id ?? ""),
      label: sweepLabel,
      duration: formatElapsed(rec?.created_at),
    });
  }
  return items;
}

function JobsListBody({
  loading,
  jobs,
  loadError,
}: {
  loading: boolean;
  jobs: RunningJobItem[];
  loadError: string | null;
}) {
  const t = useT();
  if (loading) return <span>{t("goal.endDialog.loading")}</span>;
  if (loadError) {
    return (
      <span role="alert" className="text-destructive">
        {t("goal.endDialog.loadFailed", { error: loadError })}
      </span>
    );
  }
  if (jobs.length === 0) return <span>{t("goal.endDialog.noJobs")}</span>;
  return (
    <ul className="flex flex-col gap-1">
      {jobs.map((job) => (
        <li key={job.id} className="flex items-center justify-between gap-2 text-foreground">
          <span className="truncate font-mono">{job.label}</span>
          {job.duration && <span className="shrink-0 text-fg-subtle">{job.duration}</span>}
        </li>
      ))}
    </ul>
  );
}

export function GoalEndDialog({
  open,
  threadId,
  busy,
  onOpenChange,
  onConfirm,
}: {
  open: boolean;
  threadId: string;
  busy: boolean;
  onOpenChange: (next: boolean) => void;
  onConfirm: (cancelRuns: boolean) => Promise<void>;
}) {
  const t = useT();
  const [jobs, setJobs] = useState<RunningJobItem[]>([]);
  const [loading, setLoading] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);

  useEffect(() => {
    if (!open) return;
    let alive = true;
    setLoading(true);
    setLoadError(null);
    setJobs([]);
    void loadRunningJobs(threadId, t("goal.endDialog.sweepLabel"))
      .then((found) => {
        if (!alive) return;
        setJobs(found);
        setLoading(false);
      })
      .catch((err: unknown) => {
        if (!alive) return;
        setLoadError(err instanceof Error ? err.message : String(err));
        setLoading(false);
      });
    return () => {
      alive = false;
    };
  }, [open, threadId, t]);

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-w-md">
        <DialogTitle>{t("goal.endDialog.title")}</DialogTitle>
        <DialogDescription>{t("goal.endDialog.desc")}</DialogDescription>
        <div className="mt-2 rounded-md border border-line bg-background/60 px-3 py-2 text-xs text-fg-muted">
          <JobsListBody loading={loading} jobs={jobs} loadError={loadError} />
        </div>
        <div className="mt-4 flex flex-wrap justify-end gap-2">
          <Button variant="ghost" size="sm" disabled={busy} onClick={() => onOpenChange(false)}>
            {t("goal.endDialog.cancel")}
          </Button>
          <Button variant="outline" size="sm" disabled={busy} onClick={() => void onConfirm(false)}>
            {t("goal.endDialog.endKeepJobs")}
          </Button>
          <Button variant="destructive" size="sm" disabled={busy} onClick={() => void onConfirm(true)}>
            {t("goal.endDialog.endAndCancel")}
          </Button>
        </div>
      </DialogContent>
    </Dialog>
  );
}
