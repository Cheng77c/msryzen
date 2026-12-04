"use client";

import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { useToolSetup } from "@/hooks/use-tool-setup";
import { getModelConfig, type ModelConfigState, type ModelStatusReason } from "@/lib/models";
import { ModelStatusContext } from "./model-status-context";
import { ToolsTaskProgressBanner } from "./ToolsTaskProgressBanner";

const LazySettingsView = lazy(() =>
  import("./SettingsView").then((mod) => ({ default: mod.SettingsView })),
);

type ModelFirstRunGateProps = {
  engineReady: boolean;
  children: ReactNode;
};

export function ModelFirstRunGate({ engineReady, children }: ModelFirstRunGateProps) {
  const [checked, setChecked] = useState(false);
  const [usable, setUsable] = useState(true);
  const [statusReason, setStatusReason] = useState<ModelStatusReason | null>(null);
  const [firstRunOpen, setFirstRunOpen] = useState(false);
  const initialDoneRef = useRef(false);
  const inFlightRef = useRef(false);
  const mountedRef = useRef(true);

  const setup = useToolSetup({ enabled: engineReady });

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const applyConfig = useCallback((cfg: ModelConfigState) => {
    if (typeof cfg?.usable !== "boolean") return;
    setUsable(cfg.usable);
    setStatusReason(cfg.status_reason ?? null);
    setChecked(true);
  }, []);

  const refresh = useCallback(async () => {
    if (inFlightRef.current) return;
    inFlightRef.current = true;
    try {
      const cfg = await getModelConfig();
      if (mountedRef.current) applyConfig(cfg);
    } catch {
      // Ignore transient fetch errors so the UI remains responsive.
    } finally {
      inFlightRef.current = false;
    }
  }, [applyConfig]);

  useEffect(() => {
    if (!engineReady || initialDoneRef.current) return;
    let cancelled = false;
    void getModelConfig()
      .then((cfg) => {
        if (cancelled || typeof cfg?.usable !== "boolean") return;
        initialDoneRef.current = true;
        applyConfig(cfg);
        if (!cfg.usable) setFirstRunOpen(true);
      })
      .catch(() => {
        // Ignore status fetch failures so the UI stays interactive.
      });
    return () => {
      cancelled = true;
    };
  }, [engineReady, applyConfig]);

  useEffect(() => {
    if (!engineReady) return;
    const onFocus = () => {
      void refresh();
    };
    const onVisibilityChange = () => {
      if (document.visibilityState === "visible") void refresh();
    };
    window.addEventListener("focus", onFocus);
    document.addEventListener("visibilitychange", onVisibilityChange);
    return () => {
      window.removeEventListener("focus", onFocus);
      document.removeEventListener("visibilitychange", onVisibilityChange);
    };
  }, [engineReady, refresh]);

  const handleFirstRunOpenChange = useCallback(
    (nextOpen: boolean) => {
      setFirstRunOpen(nextOpen);
      if (!nextOpen) void refresh();
    },
    [refresh],
  );

  const value = useMemo(
    () => ({ checked, usable, statusReason, firstRunOpen, applyConfig, refresh }),
    [checked, usable, statusReason, firstRunOpen, applyConfig, refresh],
  );

  return (
    <ModelStatusContext.Provider value={value}>
      <ToolsTaskProgressBanner tasks={setup.tasks} onCancel={setup.cancelTask} floating />
      {children}
      {firstRunOpen && (
        <Suspense fallback={null}>
          <LazySettingsView
            open
            onOpenChange={handleFirstRunOpenChange}
            initialSection="models"
          />
        </Suspense>
      )}
    </ModelStatusContext.Provider>
  );
}
