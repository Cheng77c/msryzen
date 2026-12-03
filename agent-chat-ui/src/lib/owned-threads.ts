export const OWNED_THREADS_KEY = "td.ownedThreads";
export const OWNED_THREADS_HEADER = "x-owned-threads";
export const MAX_OWNED_THREADS = 50;

const listeners = new Set<(threadId: string) => void>();

const uniqueIds = (items: unknown[]): string[] => {
  const seen = new Set<string>();
  for (const item of items) {
    if (typeof item !== "string") continue;
    const trimmed = item.trim();
    if (trimmed) seen.add(trimmed);
  }
  return [...seen];
};

/** Read this browser's owned thread IDs from localStorage, returning [] if unavailable. */
export const loadOwnedThreads = (): string[] => {
  try {
    if (typeof window === "undefined") return [];
    const raw = window.localStorage.getItem(OWNED_THREADS_KEY);
    if (!raw) return [];
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return uniqueIds(parsed).slice(0, MAX_OWNED_THREADS);
  } catch {
    return [];
  }
};

const saveOwnedThreads = (ids: readonly string[]): void => {
  try {
    if (typeof window === "undefined") return;
    window.localStorage.setItem(
      OWNED_THREADS_KEY,
      JSON.stringify(ids.slice(0, MAX_OWNED_THREADS)),
    );
  } catch {
    // Storage may be disabled or full in private browsing.
  }
};

/** Record a thread ID owned by this browser and notify subscribers when added. */
export const addOwnedThread = (
  threadId: string,
  options?: { notify?: boolean },
): boolean => {
  const id = threadId.trim();
  if (!id) return false;
  const current = loadOwnedThreads();
  if (current.includes(id)) return false;
  saveOwnedThreads([id, ...current]);
  if (options?.notify !== false) {
    listeners.forEach((listener) => listener(id));
  }
  return true;
};

/** Subscribe to externally added owned thread IDs (such as starting a live demo preset). */
export const subscribeOwnedThreads = (
  listener: (threadId: string) => void,
): (() => void) => {
  listeners.add(listener);
  return () => listeners.delete(listener);
};

/** Parse the x-owned-threads request header into a validated set of thread IDs. */
export const parseOwnedThreadsHeader = (raw: string | null): Set<string> => {
  if (!raw) return new Set();
  try {
    const parsed: unknown = JSON.parse(raw);
    return Array.isArray(parsed) ? new Set(uniqueIds(parsed)) : new Set();
  } catch {
    return new Set();
  }
};
