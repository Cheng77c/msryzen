"use client";

/**
 * 可手动刷新的线程历史，形状与 SDK 内置读取一致（`{ data, error, isLoading, mutate }`），
 * 作为 `useStream({ thread })` 传入，取代 SDK 的内置读取。
 *
 * 为什么要它：SDK 只在 run 正常结束时重读历史。用户点「暂停」时 run 被取消，流以
 * `UserInterrupt` 错误收尾，SDK 退回到 run 开始前的快照——快照里还挂着已经答过的
 * 审批，再点一次就从审批那个旧 checkpoint 分叉重跑（4ff91581 线程里同一个
 * approval_id 被 resume 了四次）。内置读取的 `mutate` 不对外，这里自己持有，
 * 取消之后由 `refreshHistory()` 重读服务器上的真实状态。
 */
import { Client, type ThreadState } from "@langchain/langgraph-sdk";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";

export type ServerHistory<S extends Record<string, unknown>> = {
  data: ThreadState<S>[] | null | undefined;
  error: unknown;
  isLoading: boolean;
  mutate: (mutateId?: string) => Promise<ThreadState<S>[] | null | undefined>;
};

type HistoryState<S extends Record<string, unknown>> = {
  data?: ThreadState<S>[];
  error?: unknown;
  loading: boolean;
};

export function useServerHistory<S extends Record<string, unknown>>(
  client: Client,
  threadId: string | null | undefined,
  limit: number,
): ServerHistory<S> {
  const [states, setStates] = useState<Map<Client, Map<string, HistoryState<S>>>>(() => new Map());
  // 每个客户端的每个线程各有请求序号：旧请求晚到不覆盖新结果。
  const seq = useRef(new WeakMap<Client, Map<string, number>>());

  const load = useCallback(
    async (id: string): Promise<ThreadState<S>[] | undefined> => {
      let clientSeq = seq.current.get(client);
      if (!clientSeq) {
        clientSeq = new Map();
        seq.current.set(client, clientSeq);
      }
      const n = (clientSeq.get(id) ?? 0) + 1;
      clientSeq.set(id, n);
      setStates((prev) => {
        const clientStates = new Map(prev.get(client));
        clientStates.set(id, { ...clientStates.get(id), loading: true });
        return new Map(prev).set(client, clientStates);
      });
      try {
        const data = (await client.threads.getHistory<S>(id, { limit })) as ThreadState<S>[];
        if (clientSeq.get(id) !== n) return undefined;
        setStates((prev) => {
          const clientStates = new Map(prev.get(client));
          clientStates.set(id, { data, loading: false });
          return new Map(prev).set(client, clientStates);
        });
        return data;
      } catch (error) {
        if (clientSeq.get(id) === n) {
          setStates((prev) => {
            const clientStates = new Map(prev.get(client));
            clientStates.set(id, { ...clientStates.get(id), error, loading: false });
            return new Map(prev).set(client, clientStates);
          });
        }
        return undefined;
      }
    },
    [client, limit],
  );

  useEffect(() => {
    if (threadId) void load(threadId);
  }, [threadId, load]);

  const mutate = useCallback(
    (mutateId?: string) => {
      const id = mutateId ?? threadId;
      return id ? load(id) : Promise.resolve(undefined);
    },
    [load, threadId],
  );

  const forThread = threadId ? states.get(client)?.get(threadId) : undefined;
  return useMemo(
    () => ({
      data: threadId ? forThread?.data : undefined,
      error: forThread?.error,
      isLoading: !!threadId && (forThread?.loading ?? true),
      mutate,
    }),
    [threadId, forThread, mutate],
  );
}
