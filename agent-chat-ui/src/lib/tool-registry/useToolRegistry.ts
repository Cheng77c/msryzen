"use client";

import { useCallback, useEffect, useSyncExternalStore } from "react";

import { getDesktopShell } from "@/lib/desktop-shell";
import {
  getSnapshot,
  loadRegistry,
  lookupToolLabelIn,
  registryCache,
  subscribe,
  type RegistrySnapshot,
} from "./registry";

/** Subscribe to the current tool registry snapshot without triggering a fetch. */
export function useToolRegistrySnapshot(): RegistrySnapshot {
  return useSyncExternalStore(subscribe, getSnapshot, getSnapshot);
}

/** Reactive display label for a tool id from `/api/tools` (re-renders when the registry loads). */
export function useToolLabel(tool: string | null | undefined): string | null {
  const snap = useSyncExternalStore(subscribe, getSnapshot, getSnapshot);
  if (!tool) return null;
  return lookupToolLabelIn(snap, tool) ?? tool;
}

/** Preload `/api/tools` from the thread shell even while the workbench dock stays closed.
 *  Desktop shell defers the initial fetch to `useStartupWorkbenchProbe` until `ui_interactive`. */
export function useEnsureToolRegistry(threadId: string | null | undefined): void {
  const tid = threadId ?? null;
  useEffect(() => {
    if (getDesktopShell()?.markStartup && !registryCache.rev) return;
    void loadRegistry(tid);
  }, [tid]);
}

/** The thread's runtime tool catalogue. */
export function useToolRegistry(threadId: string | null | undefined) {
  const snap = useSyncExternalStore(subscribe, getSnapshot, getSnapshot);
  const tid = threadId ?? null;
  useEffect(() => {
    void loadRegistry(tid);
  }, [tid]);
  const refresh = useCallback(() => loadRegistry(tid, true), [tid]);
  return {
    tools: snap.tools,
    byName: snap.byName,
    invalid: snap.invalid,
    warnings: snap.warnings,
    configWarnings: snap.configWarnings,
    rev: snap.rev,
    loading: snap.loading,
    error: snap.error,
    errorStatus: snap.errorStatus,
    refresh,
  };
}
