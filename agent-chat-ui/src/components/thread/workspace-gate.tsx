"use client";

import { useState } from "react";
import { FolderPlus } from "lucide-react";
import { toast } from "sonner";
import { useT } from "@/i18n";
import { demoWorkspaceErrorMessage } from "@/lib/demo-mode";
import { FileTreeBrowser } from "./file-tree-browser";

/** `localStorage` key: the working directory chosen last time, per browser. */
export const LAST_WORKSPACE_KEY = "td.lastWorkspace";

/** Remember a chosen working directory for the next conversation's picker. */
export function rememberWorkspace(path: string): void {
  try {
    window.localStorage.setItem(LAST_WORKSPACE_KEY, path);
  } catch {
    // Not remembered; the next picker opens on the deployment's workspace.
  }
}

/**
 * Where a working-directory browser opens: the folder chosen last time, else
 * the deployment's workspace root (`STUDIO_WORKSPACE`). Null leaves the browser
 * on its own default — the system-wide file-picker landing, which can be a data
 * root far from any workspace. Shared by this gate and the composer's badge.
 */
export async function workspaceLandingPath(): Promise<string | null> {
  try {
    const last = window.localStorage.getItem(LAST_WORKSPACE_KEY);
    if (last) return last;
  } catch {
    // Storage unavailable: fall through to the deployment's workspace.
  }
  try {
    const res = await fetch("/api/browse-default", { cache: "no-store" });
    if (res.ok) {
      const { workspace } = (await res.json()) as { workspace?: string | null };
      return workspace ?? null;
    }
  } catch {
    // The browser falls back to its own default.
  }
  return null;
}

interface WorkspaceGateProps {
  /** Persist the chosen workspace for this thread. Resolves when stored;
   *  once it does, the parent re-renders with a non-null workspace and this
   *  gate unmounts, revealing the canvas. */
  onSelect: (path: string) => Promise<void>;
  demoMode?: boolean;
  onCreateWorkspace?: () => Promise<void>;
}

/**
 * Full-panel blocker shown in place of the pipeline canvas until the thread
 * has a workspace. A thread without one cannot run anything safely — the
 * backend would otherwise drop artifacts into the shared default directory —
 * so the canvas is gated behind an up-front directory choice. The chat column
 * stays usable, so the user can still ask the agent for guidance.
 */
export function WorkspaceGate({ onSelect, demoMode = false, onCreateWorkspace }: WorkspaceGateProps) {
  const t = useT();
  const [browserOpen, setBrowserOpen] = useState(false);
  const [initialPath, setInitialPath] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [createError, setCreateError] = useState<string | null>(null);

  async function openBrowser() {
    setInitialPath(await workspaceLandingPath());
    setBrowserOpen(true);
  }

  async function handleCreateDemo() {
    if (!onCreateWorkspace) return;
    setCreateError(null);
    setSubmitting(true);
    try {
      await onCreateWorkspace();
    } catch (err) {
      const msg = demoWorkspaceErrorMessage(err, t);
      setCreateError(msg);
      toast.error(msg);
    } finally {
      setSubmitting(false);
    }
  }

  async function handleSelect(picked: string) {
    setBrowserOpen(false);
    setSubmitting(true);
    try {
      await onSelect(picked);
      rememberWorkspace(picked);
    } catch (err) {
      toast.error(err instanceof Error ? err.message : String(err));
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="absolute inset-0 flex flex-col items-center justify-center gap-4 bg-card px-8 text-center">
      <FolderPlus className="size-10 text-brand" />
      <div className="max-w-md space-y-1.5">
        <h2 className="text-lg font-semibold text-foreground">
          {demoMode ? t("gate.demoTitle") : t("gate.title")}
        </h2>
        <p className="text-sm text-fg-muted">
          {demoMode ? t("gate.demoDescription") : t("gate.description")}
        </p>
      </div>
      {demoMode ? (
        onCreateWorkspace ? (
          <button
            type="button"
            onClick={() => void handleCreateDemo()}
            disabled={submitting}
            className="inline-flex items-center gap-2 rounded-full bg-brand px-4 py-2 text-sm font-medium text-white transition-colors hover:bg-brand-hover disabled:cursor-not-allowed disabled:opacity-60"
          >
            <FolderPlus className="size-4" />
            {submitting ? t("gate.creating") : t("chat.projectCreatePersonal")}
          </button>
        ) : null
      ) : (
        <button
          type="button"
          onClick={() => void openBrowser()}
          disabled={submitting}
          className="inline-flex items-center gap-2 rounded-full bg-brand px-4 py-2 text-sm font-medium text-white transition-colors hover:bg-brand-hover disabled:cursor-not-allowed disabled:opacity-60"
        >
          <FolderPlus className="size-4" />
          {submitting ? t("gate.saving") : t("gate.choose")}
        </button>
      )}
      {createError && (
        <p role="alert" className="max-w-md text-xs text-destructive">
          {createError}
        </p>
      )}

      {!demoMode && browserOpen && (
        <FileTreeBrowser
          mode="directory"
          initialPath={initialPath}
          onSelect={handleSelect}
          onCancel={() => setBrowserOpen(false)}
        />
      )}
    </div>
  );
}
