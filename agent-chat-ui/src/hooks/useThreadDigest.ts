"use client";

/**
 * 线程聚合摘要（设计稿 §4.3 P2）：打开线程时取一次 `GET /thread-digest`，之后各聚合量
 * = 摘要 ⊕ 对直播尾部的同一批纯函数（见 `lib/thread-digest.ts`）。
 *
 * 取数放在模块级共享表里：`Stream.tsx` 调本 hook，把结果挂进 StreamContext，
 * 各消费者从 context 读，所以同一线程只请求一次。开关关、没有线程、501、失败
 * 都得到 `digest: null`，调用方照旧对全量消息做旧计算。
 */
import { useCallback, useEffect, useSyncExternalStore } from "react";

import { resolveBrowserApiBase } from "@/lib/backend-url";
import { isLiteThreadEnabled } from "@/lib/lite-thread-flag";
import { normalizeDigest, type ThreadDigest } from "@/lib/thread-digest";

type Entry = {
  digest: ThreadDigest | null;
  loading: boolean;
};

const MAX_ENTRIES = 5;
const entries = new Map<string, Entry>();
const listeners = new Set<() => void>();
let version = 0;

function put(id: string, e: Entry) {
  entries.delete(id);
  entries.set(id, e);
  while (entries.size > MAX_ENTRIES) {
    entries.delete(entries.keys().next().value as string);
  }
  version++;
  listeners.forEach((l) => l());
}

async function request(id: string, keepOld: boolean): Promise<void> {
  const prev = entries.get(id);
  put(id, { digest: keepOld ? (prev?.digest ?? null) : null, loading: !keepOld });
  try {
    const base = resolveBrowserApiBase() || "/api";
    const r = await fetch(`${base}/thread-digest?thread_id=${encodeURIComponent(id)}`, {
      cache: "no-store",
    });
    // 501 = Standalone 没有 checkpoints.db：不是错误，回到旧计算。
    if (r.status === 501 || !r.ok) throw new Error(`thread-digest ${r.status}`);
    put(id, { digest: normalizeDigest(await r.json()), loading: false });
  } catch {
    // 刷新失败时保留上一份摘要（直播尾部合并仍然成立）。
    put(id, { digest: keepOld ? (prev?.digest ?? null) : null, loading: false });
  }
}

/** 测试用：清空共享表。 */
export function __resetThreadDigestStore() {
  entries.clear();
  version++;
  listeners.forEach((l) => l());
}

export function useThreadDigest(threadId: string | null | undefined): {
  digest: ThreadDigest | null;
  /** 开关开着、请求还在路上（此时调用方不应改动计数类基线）。 */
  loading: boolean;
  /** 重取摘要（run 结束时调）；期间保留旧摘要。 */
  refresh: () => void;
} {
  const enabled = isLiteThreadEnabled();
  useSyncExternalStore(
    (l) => {
      listeners.add(l);
      return () => listeners.delete(l);
    },
    () => version,
    () => version,
  );

  useEffect(() => {
    if (!enabled || !threadId || entries.has(threadId)) return;
    void request(threadId, false);
  }, [enabled, threadId]);

  const refresh = useCallback(() => {
    if (enabled && threadId && entries.has(threadId) && !entries.get(threadId)!.loading) {
      void request(threadId, true);
    }
  }, [enabled, threadId]);

  if (!enabled || !threadId) return { digest: null, loading: false, refresh };
  const e = entries.get(threadId);
  // 还没发出请求的第一帧也算加载中，避免计数基线先用直播尾部再被摘要顶掉。
  return { digest: e?.digest ?? null, loading: e ? e.loading : true, refresh };
}
