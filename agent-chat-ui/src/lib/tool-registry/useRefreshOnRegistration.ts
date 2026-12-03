"use client";

import { useEffect, useRef } from "react";

import { loadRegistry } from "./registry";

type MessageLike = { type: string; name?: string };

/** How many `register_toolpack` results the thread holds. */
export function countRegistrations(messages: readonly MessageLike[]): number {
  return messages.filter((m) => m.type === "tool" && m.name === "register_toolpack").length;
}

/** Reload the tool registry when the agent's registration call answers.
 *
 *  The registry otherwise reloads only on the workbench's status poll, which
 *  runs while a workflow tab is open; settings would show the list from before
 *  the registration. The first count seen for a thread is the baseline. */
export function useRefreshOnRegistration(
  threadId: string | null | undefined,
  messages: readonly MessageLike[],
  /** 后端摘要里的注册条数（`/thread-digest`）。给了它，`messages` 应只含摘要没覆盖的
   *  那一截，总数 = 摘要 + 这一截——全量值事件到来时不会把计数从尾部内数量跳到全量数量。 */
  baseCount = 0,
  /** 摘要还在加载：先不记基线，免得拿尾部内数量当基线再被摘要顶上去。 */
  hold = false,
): void {
  const seen = useRef<{ threadId: string | null; count: number } | null>(null);
  const tid = threadId ?? null;
  const count = baseCount + countRegistrations(messages);
  useEffect(() => {
    if (hold) return;
    const prev = seen.current;
    seen.current = { threadId: tid, count };
    if (prev && prev.threadId === tid && count > prev.count) {
      void loadRegistry(tid, true);
    }
  }, [tid, count, hold]);
}
