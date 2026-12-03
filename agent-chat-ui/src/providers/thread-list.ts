import { Message, Thread } from "@langchain/langgraph-sdk";

import { readStoredTitle } from "@/lib/session-title";

/** 占位条目可带的已知信息：第一条消息（作标题）与所在工作区（决定分组）。 */
export interface PlaceholderSeed {
  message?: Message;
  workspace?: string | null;
}

/**
 * Optimistically surface a freshly-created thread in the Recents list.
 *
 * The list is otherwise filled by a metadata-filtered `threads.search`, but a
 * brand-new thread isn't discoverable by that search until the backend attaches
 * its `graph_id` metadata (which happens once the run starts). Prepending a
 * placeholder lets Recents update the instant `onThreadId` fires; the real row
 * (with its message label) replaces it once the reconciling refetch succeeds.
 *
 * De-duped by `thread_id`, so it's a no-op when the thread is already present
 * (e.g. when `onThreadId` fires for an existing thread).
 */
export function withPlaceholderThread(
  threads: Thread[],
  id: string,
  seed?: PlaceholderSeed,
): Thread[] {
  const existing = threads.find((t) => t.thread_id === id);
  // 已在列表里且有标题：不动。没有标题的旧条目（之前的占位）由带种子的新占位替换。
  if (existing && (!seed?.message || titled(existing))) return threads;
  const now = seed ? new Date().toISOString() : "";
  const placeholder = {
    thread_id: id,
    created_at: now,
    updated_at: now,
    state_updated_at: now,
    metadata: {},
    status: "idle",
    values: (seed?.message ? { messages: [seed.message] } : {}) as Thread["values"],
    interrupts: {},
    ...(seed ? { workspace: seed.workspace ?? null } : {}),
  } as Thread;
  return [placeholder, ...threads.filter((t) => t.thread_id !== id)];
}

/** 条目已带消息（可作标题）。 */
export function titled(t: Thread): boolean {
  if (readStoredTitle(t.metadata) !== null) return true;
  const values = t.values as { messages?: unknown[] } | undefined;
  return Array.isArray(values?.messages) && values.messages.length > 0;
}

/** Keep only threads owned by this browser and exclude read-only examples. */
export function filterOwnedThreads(
  threads: Thread[],
  ownedIds: ReadonlySet<string>,
  excludedIds?: ReadonlySet<string>,
): Thread[] {
  return threads.filter(
    (t) => ownedIds.has(t.thread_id) && !excludedIds?.has(t.thread_id),
  );
}

/** 用后端返回的真实条目替换同 id 的条目（不在列表里就放到最前）。 */
export function replaceThread(threads: Thread[], row: Thread): Thread[] {
  return [row, ...threads.filter((t) => t.thread_id !== row.thread_id)];
}

const groupOf = (t: Thread) => {
  const ws = (t as unknown as { workspace?: unknown }).workspace;
  return typeof ws === "string" && ws ? ws : null;
};

/** 整组替换：去掉 `project`（null 为未分组）组里已载入的条目，换成 `rows`。 */
export function replaceGroup(threads: Thread[], project: string | null, rows: Thread[]): Thread[] {
  const ids = new Set(rows.map((r) => r.thread_id));
  return [...threads.filter((t) => groupOf(t) !== project && !ids.has(t.thread_id)), ...rows];
}
