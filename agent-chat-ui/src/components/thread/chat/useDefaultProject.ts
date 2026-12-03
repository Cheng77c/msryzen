"use client";

import { useEffect, useRef } from "react";

import { useThreads } from "@/providers/Thread";
import { LAST_WORKSPACE_KEY } from "../workspace-gate";

/**
 * A conversation that has not started and has no project yet gets one
 * automatically, so the first message is not refused: the project chosen last
 * time, else the only registered project. With several projects and no earlier
 * choice nothing is picked — sending then asks for a choice (chat.needWorkspace).
 * Tried once per conversation; a failure leaves the explicit choice to the user.
 * In demo mode (or while that is still unknown) nothing is picked: the backend refuses
 * workspace changes there (403), so the request could only fail.
 */
export function useDefaultProject({
  threadId,
  chatStarted,
  loaded,
  workspace,
  setWorkspace,
  demoMode,
}: {
  threadId: string | null;
  chatStarted: boolean;
  /** The thread's config has been read, so a missing workspace is real. */
  loaded: boolean;
  workspace: string | null;
  setWorkspace: (path: string) => Promise<void>;
  /** `true` or `null` (not yet known) suppresses the automatic pick; omitted means a plain deployment. */
  demoMode?: boolean | null;
}): void {
  const { listMeta } = useThreads();
  const tried = useRef<string | null>(null);
  const projects = listMeta.projects;

  useEffect(() => {
    if (!threadId || chatStarted || !loaded || workspace || tried.current === threadId) return;
    if (demoMode === true || demoMode === null) return;
    let last: string | null = null;
    try {
      last = window.localStorage.getItem(LAST_WORKSPACE_KEY);
    } catch {
      // Storage unavailable: only the sole-project rule applies.
    }
    const pick = last ?? (projects.length === 1 ? projects[0].path : null);
    if (!pick) return;
    tried.current = threadId;
    void setWorkspace(pick).catch(() => undefined);
  }, [threadId, chatStarted, loaded, workspace, projects, setWorkspace, demoMode]);
}
