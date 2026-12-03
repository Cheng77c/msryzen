"use client";

import { useEffect, useState } from "react";

import type { TranslationKey } from "@/i18n";
import { resolveBrowserApiBase } from "@/lib/backend-url";

export interface DemoInfo {
  demoMode: boolean;
  exampleIds: Set<string>;
  /** True when the probe itself failed (network error or 5xx other than 503); callers must not cache it. */
  failed?: boolean;
}

const collectExampleIds = (presets: unknown[]): Set<string> => {
  const ids = new Set<string>();
  for (const item of presets) {
    if (!item || typeof item !== "object") continue;
    const preset = item as { kind?: unknown; thread_id?: unknown };
    if (preset.kind === "example" && typeof preset.thread_id === "string" && preset.thread_id) {
      ids.add(preset.thread_id);
    }
  }
  return ids;
};

/** Query /demo-presets and derive demo mode status and read-only example thread IDs. */
export async function fetchDemoInfo(base?: string, signal?: AbortSignal): Promise<DemoInfo> {
  const resolvedBase = base || resolveBrowserApiBase() || "/api";
  try {
    const r = await fetch(`${resolvedBase}/demo-presets`, signal ? { signal } : undefined);
    if (r.status === 503) return { demoMode: true, exampleIds: new Set() };
    if (r.status >= 500) return { demoMode: false, exampleIds: new Set(), failed: true };
    const header = r.headers?.get?.("x-studio-demo");
    const data = r.ok ? await r.json().catch(() => ({ presets: [] })) : { presets: [] };
    const presets: unknown[] = Array.isArray(data?.presets) ? data.presets : [];
    const demoMode = header === "1" || (header !== "0" && presets.length > 0);
    return { demoMode, exampleIds: collectExampleIds(presets) };
  } catch {
    return { demoMode: false, exampleIds: new Set(), failed: true };
  }
}

const PROBE_RETRY_MS = 3000;
const PROBE_QUICK_RETRIES = 3;
const PROBE_SLOW_MS = 60000;

const sleep = (ms: number, signal: AbortSignal) =>
  new Promise<void>((resolve) => {
    const timer = setTimeout(resolve, ms);
    signal.addEventListener("abort", () => {
      clearTimeout(timer);
      resolve();
    }, { once: true });
  });

/**
 * Probe /demo-presets for a hook and keep probing after a failed probe (network error or 5xx
 * other than 503): a few quick retries, then one probe a minute (skipped while the tab is hidden)
 * until it succeeds, so an outage settles on the real answer without a retry storm. `apply`
 * receives every result, failed ones flagged: the caller decides what unknown means for it.
 */
async function watchDemoInfo(
  base: string,
  signal: AbortSignal,
  apply: (info: DemoInfo) => void,
): Promise<void> {
  for (let attempt = 0; ; ) {
    const info = await fetchDemoInfo(base, signal);
    if (signal.aborted) return;
    apply(info);
    if (!info.failed) return;
    attempt += 1;
    await sleep(attempt <= PROBE_QUICK_RETRIES ? PROBE_RETRY_MS : PROBE_SLOW_MS, signal);
    while (!signal.aborted && attempt > PROBE_QUICK_RETRIES && typeof document !== "undefined" && document.hidden) {
      await sleep(PROBE_SLOW_MS, signal);
    }
    if (signal.aborted) return;
  }
}

/**
 * On a public demo deployment (backend has STUDIO_DEMO_PRESETS) global settings are read-only:
 * `api/thread_gate.py` answers settings writes with 403 DEMO_SETTINGS_READ_ONLY. The frontend has
 * no switch of its own and reads the same one through the example cards: cards mean demo.
 * Queried per backend. A failed probe still counts as not-demo here (buttons stay as usual and the
 * backend's 403 guards; no isolation depends on it); it is retried until a real answer arrives.
 */
export function useDemoSettingsReadOnly(): boolean {
  const base = resolveBrowserApiBase() || "/api";
  const [mode, setMode] = useState<{ base: string; readOnly: boolean }>();
  useEffect(() => {
    const controller = new AbortController();
    void watchDemoInfo(base, controller.signal, ({ demoMode }) => setMode({ base, readOnly: demoMode }));
    return () => controller.abort();
  }, [base]);
  return mode?.base === base && mode.readOnly;
}

/**
 * Whether the current backend runs demo mode (including a setup with workspace isolation but no
 * example cards). Returns `null` until resolved so the global project picker never flashes first.
 * A failed probe counts as demo and is retried later.
 */
export function useDemoMode(): boolean | null {
  const base = resolveBrowserApiBase() || "/api";
  const [state, setState] = useState<{ base: string; demoMode: boolean } | null>(null);
  useEffect(() => {
    const controller = new AbortController();
    // Unknown is treated as demo here: this answer decides the workspace isolation UI.
    void watchDemoInfo(base, controller.signal, ({ demoMode, failed }) => setState({ base, demoMode: demoMode || failed === true }));
    return () => controller.abort();
  }, [base]);
  return state?.base === base ? state.demoMode : null;
}

const DEMO_CREATE_ERROR_KEYS: Record<string, TranslationKey> = {
  DEMO_DISK_FULL: "demo.diskFull",
  DEMO_QUEUE_FULL: "demo.queueFull",
  DEMO_WORKSPACE_RATE_LIMIT: "demo.workspaceRateLimit",
  DEMO_WORKSPACE_LIMIT: "demo.workspaceLimit",
  DEMO_CONFIG_UNAVAILABLE: "filetree.demoConfigUnavailable",
};

/** Translate structured demo workspace creation failures into localized messages. */
export function demoWorkspaceErrorMessage(err: unknown, t: (key: TranslationKey) => string): string {
  const code = err && typeof err === "object" ? (err as { code?: unknown }).code : undefined;
  if (typeof code === "string" && code in DEMO_CREATE_ERROR_KEYS) {
    return t(DEMO_CREATE_ERROR_KEYS[code]);
  }
  return err instanceof Error ? err.message : String(err);
}
