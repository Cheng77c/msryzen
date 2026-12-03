"use client";

import { workspaceLockedMessage } from "@/i18n/jobs";
import { apiError } from "@/lib/api-error";
import { useCallback, useEffect, useRef, useState } from "react";

export interface ThreadConfig {
  thread_id: string;
  workspace: string | null;
  /** Data directories the user added outside the workspace (absolute paths). */
  data_roots: string[];
}

interface UseThreadConfig {
  config: ThreadConfig | null;
  loading: boolean;
  error: string | null;
  isReady: boolean;
  setWorkspace: (path: string) => Promise<void>;
  createDemoWorkspace: () => Promise<void>;
  /** Register the directories holding one path or a whole multi-file pick, in a single request. */
  addDataRoot: (paths: string | readonly string[]) => Promise<void>;
  refresh: () => Promise<void>;
}

/**
 * Per-thread workspace + data directory state.
 *
 * Backend contract:
 *   GET  /api/threads/{id}                → { workspace, data_roots }
 *   PUT  /api/threads/{id}/workspace      → { path } one-shot
 *   POST /api/threads/{id}/data-roots     → { paths } registers data directories
 *
 * `isReady` gates chat input: true once the thread has a workspace.
 */
export function useThreadConfig(threadId: string | null): UseThreadConfig {
  const currentThreadId = useRef(threadId);
  currentThreadId.current = threadId;
  const [state, setState] = useState<{ ownerId: string; data: ThreadConfig } | null>(null);
  const [loadingState, setLoadingState] = useState<{ ownerId: string; loading: boolean }>({
    ownerId: "",
    loading: false,
  });
  const [errorState, setErrorState] = useState<{ ownerId: string; error: string | null }>({
    ownerId: "",
    error: null,
  });

  const config = threadId && state?.ownerId === threadId ? state.data : null;
  const loading = Boolean(threadId && loadingState.ownerId === threadId && loadingState.loading);
  const error = threadId && errorState.ownerId === threadId ? errorState.error : null;

  const refresh = useCallback(async (stillCurrent?: () => boolean) => {
    const target = threadId;
    const isCurrent = () => (!stillCurrent || stillCurrent()) && currentThreadId.current === target;
    if (!target) {
      setState(null);
      setLoadingState({ ownerId: "", loading: false });
      setErrorState({ ownerId: "", error: null });
      return;
    }
    setLoadingState({ ownerId: target, loading: true });
    setErrorState({ ownerId: target, error: null });
    try {
      const res = await fetch(
        `/api/threads/${encodeURIComponent(target)}`,
        { cache: "no-store" },
      );
      if (!res.ok) {
        throw new Error(`HTTP ${res.status}`);
      }
      const data = (await res.json()) as ThreadConfig;
      if (isCurrent()) setState({ ownerId: target, data });
    } catch (err) {
      if (isCurrent()) {
        setErrorState({ ownerId: target, error: err instanceof Error ? err.message : String(err) });
      }
    } finally {
      if (isCurrent()) setLoadingState({ ownerId: target, loading: false });
    }
  }, [threadId]);

  useEffect(() => {
    let cancelled = false;
    void refresh(() => !cancelled);
    return () => {
      cancelled = true;
    };
  }, [refresh]);

  const setWorkspace = useCallback(
    async (path: string) => {
      if (!threadId) throw new Error("No thread selected");
      const target = threadId;
      const res = await fetch(
        `/api/threads/${encodeURIComponent(target)}/workspace`,
        {
          method: "PUT",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({ path }),
        },
      );
      if (!res.ok) {
        const body = await res.json().catch(() => ({ error: `HTTP ${res.status}` }));
        const code =
          body && typeof body === "object" && typeof (body as { code?: unknown }).code === "string"
            ? (body as { code: string }).code
            : undefined;
        if (res.status === 409 || code === "WORKSPACE_LOCKED") {
          const failure = new Error(workspaceLockedMessage()) as Error & { code?: string };
          failure.code = "WORKSPACE_LOCKED";
          throw failure;
        }
        throw new Error(apiError(body, `HTTP ${res.status}`));
      }
      if (currentThreadId.current === target) {
        await refresh(() => currentThreadId.current === target);
      }
    },
    [threadId, refresh],
  );

  const addDataRoot = useCallback(
    async (paths: string | readonly string[]) => {
      if (!threadId) throw new Error("No thread selected");
      const target = threadId;
      const res = await fetch(
        `/api/threads/${encodeURIComponent(target)}/data-roots`,
        {
          method: "POST",
          headers: { "content-type": "application/json" },
          // One request for a whole multi-file pick: the backend rejects it
          // outright if any path is bad, so no pick lands half registered.
          body: JSON.stringify({ paths: typeof paths === "string" ? [paths] : paths }),
        },
      );
      if (!res.ok) {
        const body = await res.json().catch(() => ({ error: `HTTP ${res.status}` }));
        throw new Error(apiError(body, `HTTP ${res.status}`));
      }
      if (currentThreadId.current === target) {
        await refresh(() => currentThreadId.current === target);
      }
    },
    [threadId, refresh],
  );

  const createDemoWorkspace = useCallback(async () => {
    if (!threadId) throw new Error("No thread selected");
    const target = threadId;
    const res = await fetch(`/api/threads/${encodeURIComponent(target)}/workspace`, { method: "POST" });
    if (!res.ok) {
      const body = await res.json().catch(() => ({}));
      const failure = new Error(apiError(body, `HTTP ${res.status}`)) as Error & { code?: string };
      if (body && typeof body === "object" && typeof (body as { code?: unknown }).code === "string") {
        failure.code = (body as { code: string }).code;
      }
      throw failure;
    }
    if (currentThreadId.current === target) {
      await refresh(() => currentThreadId.current === target);
    }
  }, [threadId, refresh]);

  return {
    config,
    loading,
    error,
    isReady: Boolean(config?.workspace),
    setWorkspace,
    createDemoWorkspace,
    addDataRoot,
    refresh,
  };
}
