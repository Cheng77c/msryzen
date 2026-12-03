"use client";

import { useEffect } from "react";
import { useQueryState } from "nuqs";
import { v4 as uuidv4 } from "uuid";

import { resolveSdkApiUrl } from "@/lib/backend-url";
import { useEngineReady } from "@/lib/engine-ready";

/** 向 LangGraph 注册一个线程 id（侧栏「在此项目中新建对话」也用它先铸好线程再设工作区）。 */
export async function registerThread(id: string): Promise<void> {
  // Runtime-resolved: registering the thread against the build-time backend
  // while the stream talks to `?apiUrl=` leaves the id unregistered on the
  // server the UI actually reads from → "Thread ... not found".
  const lgUrl = resolveSdkApiUrl() || "http://localhost:2024";
  await fetch(`${lgUrl}/threads`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ thread_id: id, metadata: {} }),
  });
}

/**
 * URL 里的线程 id；没有就现铸一个、先向 LangGraph 注册再写进 URL。
 * 从旧外壳原样搬来，三段注释都是事故记录。
 *
 * 界面优先启动时分析引擎晚于界面就绪：引擎就绪（或明确启动失败）之前不铸 id。
 * 否则注册请求落空、id 却已写进 URL，对话流为这个未注册的线程拉历史，SDK 对连接失败
 * 自动重试，引擎一就绪重试落地即 404（「Thread with ID … not found」）并弹出错误提示。
 */
export function useRegisteredThreadId(): [
  string | null,
  ReturnType<typeof useQueryState>[1],
] {
  const [threadId, _setThreadId] = useQueryState("threadId");
  const { engine } = useEngineReady();
  const engineSettled = engine === "ready" || engine === "failed";
  // v1 workspace model keys state against thread_id, so we need one up-front
  // to gate the chat on workspace selection. Generate client-side, POST
  // to LangGraph so it registers the id (otherwise useStream's state
  // lookup 404s), THEN commit to URL.
  useEffect(() => {
    if (threadId || !engineSettled) return;
    let cancelled = false;
    const newId = uuidv4();
    // Register the id with LangGraph BEFORE committing it to the URL —
    // otherwise useStream / state-history fetch the id before the POST lands
    // and 404 ("Thread ... not found"). Awaiting also fixes the dev-only
    // StrictMode trap where a cleanup-time controller.abort() killed the
    // in-flight registration, leaving an unregistered id in the URL. Still
    // best-effort: if the backend is down the POST throws and we commit the
    // id anyway (catch), so the workspace picker (gated on threadId) renders
    // rather than hanging on an unreachable server.
    void (async () => {
      try {
        await registerThread(newId);
      } catch {
        /* best-effort — see above */
      }
      if (!cancelled) _setThreadId(newId);
    })();
    return () => {
      cancelled = true;
    };
  }, [threadId, engineSettled, _setThreadId]);
  return [threadId, _setThreadId];
}
