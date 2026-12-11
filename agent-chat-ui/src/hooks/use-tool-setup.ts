"use client";

import { useEffect, useRef, useSyncExternalStore } from "react";

import { isTaskActive, scanToolsDirectory } from "@/lib/tool-registry/setup";
import {
  DEFAULT_TOOL_TASK_POLL_MS,
  acquireRestrictedStore,
  addCustomScanDirStore,
  adoptDetectedRestrictedStore,
  adoptRestrictedStore,
  cancelTaskStore,
  getToolSetupSnapshot,
  installModulesStore,
  refreshAllStore,
  refreshCatalogStore,
  refreshDiscoveryStore,
  refreshTasksStore,
  removeCustomScanDirStore,
  resumeGuidedTaskStore,
  retainSetupSubscriber,
  setWizardCompletedStore,
  startGuidedBatchStore,
  subscribeTaskSettled,
  subscribeToolSetup,
} from "@/lib/tool-registry/setup-store";

export const TOOL_TASK_POLL_MS = DEFAULT_TOOL_TASK_POLL_MS;

export type UseToolSetupOptions = {
  enabled?: boolean;
  pollMs?: number;
  onTaskSettled?: () => void;
};

export function useToolSetup(options: UseToolSetupOptions = {}) {
  const { enabled = true, pollMs = TOOL_TASK_POLL_MS, onTaskSettled } = options;
  const snap = useSyncExternalStore(
    subscribeToolSetup,
    getToolSetupSnapshot,
    getToolSetupSnapshot,
  );
  const onSettledRef = useRef(onTaskSettled);
  onSettledRef.current = onTaskSettled;

  useEffect(() => {
    if (!enabled) return;
    return retainSetupSubscriber(pollMs);
  }, [enabled, pollMs]);

  useEffect(() => {
    if (!enabled) return;
    return subscribeTaskSettled(() => onSettledRef.current?.());
  }, [enabled]);

  return {
    catalog: snap.catalog,
    catalogLoaded: snap.catalogLoaded,
    tasks: snap.tasks,
    loading: snap.loading,
    error: snap.error,
    hasActiveTasks: snap.tasks.some(isTaskActive),
    discoveryScanning: snap.catalog?.discovery?.status === "scanning",
    refreshCatalog: refreshCatalogStore,
    refreshTasks: refreshTasksStore,
    refreshAll: refreshAllStore,
    refreshDiscovery: refreshDiscoveryStore,
    addCustomScanDir: addCustomScanDirStore,
    removeCustomScanDir: removeCustomScanDirStore,
    installModules: installModulesStore,
    acquireRestricted: acquireRestrictedStore,
    adoptRestricted: adoptRestrictedStore,
    adoptDetectedRestricted: adoptDetectedRestrictedStore,
    startGuidedBatch: startGuidedBatchStore,
    resumeGuidedTask: resumeGuidedTaskStore,
    scanDirectory: scanToolsDirectory,
    cancelTask: cancelTaskStore,
    setWizardCompleted: setWizardCompletedStore,
  };
}
