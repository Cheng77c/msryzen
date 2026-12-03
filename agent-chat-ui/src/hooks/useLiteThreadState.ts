"use client";

/**
 * 瘦状态注入（设计稿 §4.3 P1）：给 `useStream({ thread })` 一份由
 * `GET /thread-state-lite` 提供的 `{ data, error, isLoading, mutate }`，SDK 就不再
 * 自己请求 state / history（`@langchain/langgraph-sdk` 1.11.0：`react/stream.lgp.js`
 * 第 179-185 行 `passthrough: options.thread != null`，第 44 行 passthrough 时内置
 * fetcher 直接返回 []；`options.thread ?? builtInHistory`）。
 *
 * `mutate(id?)` 的语义（同文件 382、431 行）：每个 run 结束 SDK 会 `await
 * history.mutate(threadId)` 并取返回数组的首个元素当 head state，所以必须重新请求并
 * 返回最新数组；参数是线程 id（新线程第一次提交时是刚建出来的那个）。
 *
 * 返回 undefined（SDK 回到内置的全量读取）的情形：开关关、没有线程、接口 501
 * （Standalone）、请求失败。
 */
import type { ThreadState } from "@langchain/langgraph-sdk";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { resolveBrowserApiBase } from "@/lib/backend-url";
import { isLiteThreadEnabled } from "@/lib/lite-thread-flag";

/** 尾部取多少条消息（后端默认 40，与 useMessageWindow 的一页对齐）。 */
const TAIL = 40;

export type LiteThread<S extends Record<string, unknown>> = {
  data: ThreadState<S>[] | null | undefined;
  error: unknown;
  isLoading: boolean;
  mutate: (mutateId?: string) => Promise<ThreadState<S>[] | null | undefined>;
};

class Unsupported extends Error {}

async function fetchLite<S extends Record<string, unknown>>(
  threadId: string,
  states: number,
): Promise<ThreadState<S>[]> {
  const base = resolveBrowserApiBase() || "/api";
  const url =
    `${base}/thread-state-lite?thread_id=${encodeURIComponent(threadId)}` +
    `&tail=${TAIL}&states=${states}`;
  const r = await fetch(url, { cache: "no-store" });
  if (r.status === 501) throw new Unsupported("thread-state-lite 501");
  if (!r.ok) throw new Error(`thread-state-lite ${r.status}`);
  const body = await r.json();
  if (!Array.isArray(body)) throw new Error("thread-state-lite: not an array");
  return body as ThreadState<S>[];
}

type St<S extends Record<string, unknown>> = {
  id: string;
  data: ThreadState<S>[] | undefined;
  failed: boolean;
};

export function useLiteThreadState<S extends Record<string, unknown>>(
  threadId: string | null | undefined,
  states: number,
): LiteThread<S> | undefined {
  const enabled = isLiteThreadEnabled();
  const [st, setSt] = useState<St<S> | null>(null);
  // 每个线程 id 一条请求序号：旧请求晚到不覆盖新结果。
  const seq = useRef(new Map<string, number>());

  const load = useCallback(
    async (id: string): Promise<ThreadState<S>[] | undefined> => {
      const n = (seq.current.get(id) ?? 0) + 1;
      seq.current.set(id, n);
      try {
        const data = await fetchLite<S>(id, states);
        if (seq.current.get(id) === n) setSt({ id, data, failed: false });
        return data;
      } catch {
        // 501 与一切失败一样：这个线程退回 SDK 内置读取（今天的行为）。
        if (seq.current.get(id) === n) setSt({ id, data: undefined, failed: true });
        return undefined;
      }
    },
    [states],
  );

  useEffect(() => {
    if (!enabled || !threadId) return;
    void load(threadId);
  }, [enabled, threadId, load]);

  const forThread = st && st.id === threadId ? st : null;
  const data = forThread?.data;
  const failed = forThread?.failed ?? false;

  const mutate = useCallback(
    (mutateId?: string) => load(mutateId ?? (threadId as string)),
    [load, threadId],
  );

  return useMemo(() => {
    if (!enabled || !threadId || failed) return undefined;
    return {
      data,
      error: undefined,
      isLoading: data === undefined,
      mutate,
    };
  }, [enabled, threadId, failed, data, mutate]);
}
