"use client";

import { useCallback, useRef } from "react";
import type { Client } from "@langchain/langgraph-sdk";
import type { ServerHistory } from "./useServerHistory";

type Mutate<S> = (update: Partial<S> | ((previous: S) => Partial<S>)) => void;

export function useStoppedHistory<S extends Record<string, unknown>>(
  history: ServerHistory<S>,
  threadId: string | null | undefined,
  client: Client,
  readFullHistory?: ServerHistory<S>["mutate"],
) {
  const current = useRef({ client, threadId });
  current.current = { client, threadId };
  const stopped = useRef<{
    client: Client;
    threadId: string | null | undefined;
    mutate: Mutate<S>;
  } | null>(null);

  const onStop = useCallback(
    ({ mutate }: { mutate: Mutate<S> }) => {
      stopped.current = { client, threadId, mutate };
    },
    [client, threadId],
  );

  const clearStopped = useCallback(() => {
    stopped.current = null;
  }, []);

  const refreshHistory = useCallback(async () => {
    const captured = stopped.current;
    const refreshed = await history.mutate();
    const head = (readFullHistory ? await readFullHistory() : refreshed)?.[0];
    if (
      !head?.values ||
      !captured ||
      captured !== stopped.current ||
      captured.client !== client ||
      captured.threadId !== threadId ||
      captured.client !== current.current.client ||
      captured.threadId !== current.current.threadId
    )
      return;
    captured.mutate((previous) => {
      const cleared = Object.fromEntries(
        Object.keys(previous).map((key) => [key, undefined]),
      );
      return { ...cleared, ...head.values } as Partial<S>;
    });
    stopped.current = null;
  }, [client, history, readFullHistory, threadId]);

  return { onStop, refreshHistory, clearStopped };
}
