"use client";

import { useCallback, useEffect, useSyncExternalStore } from "react";

import { getSnapshot, loadRegistry, subscribe } from "./registry";

/** The thread's runtime tool catalogue. Empty `tools` = use the fallback. */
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
