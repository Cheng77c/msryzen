import { useEffect, useState } from "react";
import { formatClock, formatSmart } from "@/lib/time";
import type { JobNodeState } from "@/providers/Stream";
import { registryCache } from "../../../lib/tool-registry/registry";

export function formatDuration(seconds: number): string {
  if (seconds >= 3600) {
    const h = Math.floor(seconds / 3600);
    const m = Math.floor((seconds % 3600) / 60);
    return `${h}h ${String(m).padStart(2, "0")}m`;
  }
  if (seconds >= 60) {
    const m = Math.floor(seconds / 60);
    const s = Math.floor(seconds % 60);
    return `${m}m ${String(s).padStart(2, "0")}s`;
  }
  return `${Math.floor(seconds)}s`;
}

export function formatTime(iso: string | null | undefined): string | null {
  return formatClock(iso);
}

export function formatDateTime(iso: string | null | undefined): string | null {
  return formatSmart(iso);
}

export function truncatePath(path: string): string {
  const parts = path.replace(/\\/g, "/").split("/").filter(Boolean);
  if (parts.length <= 2) return path;
  const tail = parts.slice(-2).join("/");
  return `…/${tail}`;
}

export function useElapsedTime(
  startIso: string | null | undefined,
  active: boolean,
): string {
  const [elapsed, setElapsed] = useState("00:00:00");

  useEffect(() => {
    if (!active || !startIso) {
      setElapsed("00:00:00");
      return;
    }

    const update = () => {
      const start = new Date(startIso).getTime();
      const now = Date.now();
      const totalSec = Math.max(0, Math.floor((now - start) / 1000));
      const h = Math.floor(totalSec / 3600);
      const m = Math.floor((totalSec % 3600) / 60);
      const s = totalSec % 60;
      setElapsed(
        `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`,
      );
    };

    update();
    const id = setInterval(update, 1000);
    return () => clearInterval(id);
  }, [startIso, active]);

  return elapsed;
}

export const TOOL_LABELS: Record<string, string> = {
  msconvert: "MSConvert",
  topfd: "TopFD",
  toppic: "TopPIC",
  flashdeconv: "FlashDeconv",
  pbfgen: "PbfGen",
  promex: "ProMex",
  mspathfindert: "MSPathFinderT",
};

export const TERMINAL = new Set([
  "COMPLETED",
  "FAILED",
  "CANCELLED",
  // not final, but nothing runs it: no clock ticks for it
  "INTERRUPTED",
]);

/**
 * Status → (tone, icon-name) mapping shared across panels that render node
 * status chips. Keep this a single source of truth so DRAFT / STALE / new
 * states stay consistent with the tree panel's CSS variables.
 *
 * Added in Phase 1B (FE-3) — DRAFT uses the idle/muted palette so it reads
 * as "not yet run" without competing with RUNNING or COMPLETED colours.
 * Unknown statuses fall back to `idle`.
 */
export type StatusTone = "idle" | "running" | "ok" | "fail" | "draft";

export interface StatusVisual {
  tone: StatusTone;
  icon: "circle" | "loader" | "check" | "x" | "alert" | "draft";
}

export const STATUS_VISUALS: Record<string, StatusVisual> = {
  DATASET: { tone: "idle", icon: "circle" },
  DRAFT: { tone: "draft", icon: "draft" },
  PENDING: { tone: "idle", icon: "circle" },
  RUNNING: { tone: "running", icon: "loader" },
  CANCEL_REQUESTED: { tone: "running", icon: "loader" },
  COMPLETED: { tone: "ok", icon: "check" },
  FAILED: { tone: "fail", icon: "x" },
  CANCELLED: { tone: "fail", icon: "x" },
  INTERRUPTED: { tone: "fail", icon: "alert" },
};

const DEFAULT_STATUS_VISUAL: StatusVisual = { tone: "idle", icon: "circle" };

export function getStatusVisual(status: string | null | undefined): StatusVisual {
  if (!status) return DEFAULT_STATUS_VISUAL;
  return STATUS_VISUALS[status] ?? DEFAULT_STATUS_VISUAL;
}

function formatToolName(tool: string | null | undefined): string | null {
  if (!tool) return null;
  return registryCache.byName[tool]?.label ?? TOOL_LABELS[tool.toLowerCase()] ?? tool;
}

function parseIsoMillis(iso: string | null | undefined): number | null {
  if (!iso) return null;
  const ms = Date.parse(iso);
  return Number.isNaN(ms) ? null : ms;
}

export function getJobTitle(job: JobNodeState): string {
  return formatToolName(job.tool) ?? "Job";
}

export function getLogsTabLabel(lineCount: number): string {
  const noun = lineCount === 1 ? "line" : "lines";
  return `Logs · ${lineCount} ${noun}`;
}

export function getJobStartedAt(job: JobNodeState): string | null {
  return job.started_at ?? job.submitted_at ?? null;
}

export function getJobCompletedAt(job: JobNodeState): string | null {
  return job.finished_at ?? null;
}

export function getJobDurationSeconds(job: JobNodeState): number | null {
  const startedMs = parseIsoMillis(getJobStartedAt(job));
  const finishedMs = parseIsoMillis(getJobCompletedAt(job));
  if (startedMs == null || finishedMs == null || finishedMs < startedMs) {
    return null;
  }
  return (finishedMs - startedMs) / 1000;
}
