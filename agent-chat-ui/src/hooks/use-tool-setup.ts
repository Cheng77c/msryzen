"use client";

import { useCallback, useEffect, useRef, useSyncExternalStore } from "react";

import {
  isRequestCodeResponse,
  isTaskActive,
  scanToolsDirectory,
  type RequestCodeResponse,
  type RestrictedAcquireRequest,
} from "@/lib/tool-registry/setup";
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
  refreshProfileStore,
  refreshTasksStore,
  removeCustomScanDirStore,
  requestNesvilabBatchCodesStore,
  retainSetupSubscriber,
  setWizardCompletedStore,
  subscribeTaskSettled,
  subscribeToolSetup,
  updateAcademicProfileStore,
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

  const requestNesvilabCode = useCallback(
    async (
      name: string,
      req: Omit<RestrictedAcquireRequest, "mode" | "action">,
    ): Promise<RequestCodeResponse> => {
      const res = await acquireRestrictedStore(name, {
        ...req,
        mode: "nesvilab_upgrader",
        action: "request_code",
      });
      if (!isRequestCodeResponse(res)) throw new Error("Expected verification code response");
      return res;
    },
    [],
  );

  return {
    catalog: snap.catalog,
    catalogLoaded: snap.catalogLoaded,
    tasks: snap.tasks,
    academicProfile: snap.academicProfile,
    loading: snap.loading,
    error: snap.error,
    hasActiveTasks: snap.tasks.some(isTaskActive),
    discoveryScanning: snap.catalog?.discovery?.status === "scanning",
    refreshCatalog: refreshCatalogStore,
    refreshTasks: refreshTasksStore,
    refreshProfile: refreshProfileStore,
    refreshAll: refreshAllStore,
    refreshDiscovery: refreshDiscoveryStore,
    addCustomScanDir: addCustomScanDirStore,
    removeCustomScanDir: removeCustomScanDirStore,
    installModules: installModulesStore,
    acquireRestricted: acquireRestrictedStore,
    adoptRestricted: adoptRestrictedStore,
    adoptDetectedRestricted: adoptDetectedRestrictedStore,
    requestNesvilabBatchCodes: requestNesvilabBatchCodesStore,
    requestNesvilabCode,
    scanDirectory: scanToolsDirectory,
    cancelTask: cancelTaskStore,
    updateAcademicProfile: updateAcademicProfileStore,
    setWizardCompleted: setWizardCompletedStore,
  };
}
