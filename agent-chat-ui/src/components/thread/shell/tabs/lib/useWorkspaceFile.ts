"use client";

import { apiError } from "@/lib/api-error";

import { useEffect, useState } from "react";

export interface WorkspaceFilePreview {
  path: string;
  bytes: number;
  truncated: boolean;
  text: string;
}

/** 预览读多少行：后端上限（500 行 / 256 KB，先到为准）。 */
export const PREVIEW_LINES = 500;

/**
 * 读工作区里一个文本文件的开头（后端 `GET /workspace-file`）。
 *
 * 415 = 二进制，不是错误，是一种正常结果：界面要显示「二进制文件，不提供预览」
 * 而不是一条报错。
 */
export function useWorkspaceFile(
  threadId: string | null,
  path: string | null,
  enabled = true,
): {
  preview: WorkspaceFilePreview | null;
  binary: boolean;
  loading: boolean;
  error: string | null;
  /** 出错时的 HTTP 状态码（网络错误为 null），界面据此给出可读的原因。 */
  errorStatus: number | null;
} {
  const [preview, setPreview] = useState<WorkspaceFilePreview | null>(null);
  const [binary, setBinary] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [errorStatus, setErrorStatus] = useState<number | null>(null);

  useEffect(() => {
    if (!threadId || !path || !enabled) {
      setPreview(null);
      setBinary(false);
      setError(null);
      setErrorStatus(null);
      return;
    }
    let cancelled = false;
    setLoading(true);
    setPreview(null);
    setBinary(false);
    setError(null);
    setErrorStatus(null);
    const qs = new URLSearchParams({
      thread_id: threadId,
      path,
      lines: String(PREVIEW_LINES),
    });
    void (async () => {
      try {
        const res = await fetch(`/api/workspace-file?${qs.toString()}`, {
          cache: "no-store",
        });
        const body = await res.json();
        if (cancelled) return;
        if (res.status === 415) {
          setBinary(true);
          return;
        }
        if (!res.ok) {
          setErrorStatus(res.status);
          throw new Error(apiError(body, `HTTP ${res.status}`));
        }
        setPreview(body as WorkspaceFilePreview);
      } catch (err) {
        if (!cancelled) setError(err instanceof Error ? err.message : String(err));
      } finally {
        if (!cancelled) setLoading(false);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [threadId, path, enabled]);

  return { preview, binary, loading, error, errorStatus };
}
