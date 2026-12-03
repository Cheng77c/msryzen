import { apiError } from "@/lib/api-error";
import { useT } from "@/i18n";
import { validate } from "uuid";
import { getApiKey } from "@/lib/api-key";
import { Thread } from "@langchain/langgraph-sdk";
import { useQueryState } from "nuqs";
import {
  createContext,
  useContext,
  ReactNode,
  useCallback,
  useEffect,
  useRef,
  useState,
  Dispatch,
  SetStateAction,
} from "react";
import { createClient } from "./client";
import { resolveBrowserApiBase, resolveSdkApiUrl } from "@/lib/backend-url";
import { fetchDemoInfo } from "@/lib/demo-mode";
import {
  addOwnedThread,
  loadOwnedThreads,
  OWNED_THREADS_HEADER,
  subscribeOwnedThreads,
} from "@/lib/owned-threads";
import type { RegisteredProject } from "@/components/thread/history/projects";
import {
  filterOwnedThreads,
  replaceGroup,
  replaceThread,
  titled,
  withPlaceholderThread,
  type PlaceholderSeed,
} from "./thread-list";

/** 侧栏每个项目先取的对话数；「显示更多」每次再多取这么多。 */
const THREAD_PAGE = 10;

/** thread-list 路由随列表带回的：各组真实对话数（未分组键为 ""）与登记过的项目。 */
export interface ThreadListMeta {
  totals: Record<string, number>;
  projects: RegisteredProject[];
}

interface ThreadListResponse extends ThreadListMeta {
  threads: Thread[];
}

interface ThreadContextType {
  getThreads: () => Promise<Thread[]>;
  threads: Thread[];
  setThreads: Dispatch<SetStateAction<Thread[]>>;
  threadsLoading: boolean;
  setThreadsLoading: Dispatch<SetStateAction<boolean>>;
  listMeta: ThreadListMeta;
  /** 再取一页某个项目（null 为未分组）的对话，替换该组已载入的部分。 */
  loadMoreThreads: (project: string | null, loaded: number) => Promise<void>;
  /** 刚发出第一条消息的对话：先按种子插进列表，再向后端对齐到带标题的真实条目。 */
  surfaceThread: (id: string, seed?: PlaceholderSeed) => void;
  addProject: (path: string) => Promise<void>;
  removeProject: (path: string) => Promise<void>;
}

const ThreadContext = createContext<ThreadContextType | undefined>(undefined);

function getThreadSearchMetadata(
  assistantId: string,
): { graph_id: string } | { assistant_id: string } {
  if (validate(assistantId)) {
    return { assistant_id: assistantId };
  } else {
    return { graph_id: assistantId };
  }
}

function resolveDemoMode(
  cacheRef: { current: { base: string; promise: Promise<boolean> } | null },
): Promise<boolean> {
  const base = resolveBrowserApiBase() || "/api";
  if (cacheRef.current?.base !== base) {
    const entry = {
      base,
      promise: fetchDemoInfo(base).then((info) => {
        // A failed probe answers this call as non-demo but must not stick for later calls.
        if (info.failed && cacheRef.current === entry) cacheRef.current = null;
        // Unknown is treated as demo: the list request then carries the owned-threads header.
        return info.demoMode || info.failed === true;
      }),
    };
    cacheRef.current = entry;
    return entry.promise;
  }
  return cacheRef.current.promise;
}

async function requestThreadList(
  assistantId: string,
  limit: number,
  demoMode: boolean,
  project?: string | null,
): Promise<ThreadListResponse | null> {
  const params = new URLSearchParams({ assistantId, limit: String(limit) });
  if (project !== undefined) params.set("project", project ?? "");
  const init = demoMode
    ? { headers: { [OWNED_THREADS_HEADER]: JSON.stringify(loadOwnedThreads()) } }
    : undefined;
  const res = await fetch(`/api/thread-list?${params}`, init);
  if (!res.ok) return null;
  return (await res.json()) as ThreadListResponse;
}

async function fetchFallbackThreads(
  apiUrl: string,
  assistantId: string,
  authScheme: string,
): Promise<Thread[]> {
  const client = createClient(apiUrl, getApiKey() ?? undefined, authScheme || undefined);
  const threads = await client.threads.search({
    metadata: { ...getThreadSearchMetadata(assistantId) },
    limit: 100,
  });
  const demo = await fetchDemoInfo();
  // A failed probe leaves demo mode unknown: filter as demo (no examples) rather than list everything.
  if (!demo.demoMode && !demo.failed) return threads;
  return filterOwnedThreads(threads, new Set(loadOwnedThreads()), demo.exampleIds);
}

export function ThreadProvider({ children }: { children: ReactNode }) {
  const t = useT();
  const envApiUrl: string | undefined = process.env.NEXT_PUBLIC_API_URL;
  const envAssistantId: string | undefined =
    process.env.NEXT_PUBLIC_ASSISTANT_ID;
  const envAuthScheme: string | undefined = process.env.NEXT_PUBLIC_AUTH_SCHEME;

  const [apiUrl] = useQueryState("apiUrl", {
    defaultValue: envApiUrl || "",
  });
  const [assistantId] = useQueryState("assistantId");
  const [authScheme] = useQueryState("authScheme", {
    defaultValue: envAuthScheme || "",
  });
  const [threads, setThreads] = useState<Thread[]>([]);
  const [threadsLoading, setThreadsLoading] = useState(false);
  const [listMeta, setListMeta] = useState<ThreadListMeta>({ totals: {}, projects: [] });
  const demoModeRef = useRef<{ base: string; promise: Promise<boolean> } | null>(null);

  /** 同源精简列表；`project` 省略取每组最新的 `limit` 条，给出则只取该组。 */
  const fetchList = useCallback(
    async (limit: number, project?: string | null): Promise<ThreadListResponse | null> => {
      const resolvedAssistantId = assistantId || envAssistantId;
      if (!resolvedAssistantId) return null;
      const demoMode = await resolveDemoMode(demoModeRef);
      return requestThreadList(resolvedAssistantId, limit, demoMode, project);
    },
    [assistantId, envAssistantId],
  );

  const getThreads = useCallback(async (): Promise<Thread[]> => {
    const resolvedAssistantId = assistantId || envAssistantId;
    const resolvedApiUrl = resolveSdkApiUrl(apiUrl || envApiUrl);
    if (!resolvedApiUrl || !resolvedAssistantId) return [];

    // Same-origin lean list (src/app/api/thread-list/route.ts): the SDK's search
    // returns every thread's full `values`, which is every message of every
    // thread — 7.6 MB for two threads from one agent session, enough that the
    // sidebar rendered but clicking an entry did nothing for tens of seconds.
    // The sidebar only needs messages[0] for the title. Falls back to the SDK
    // so a deployment without the Next route keeps working.
    try {
      const list = await fetchList(THREAD_PAGE);
      if (list) {
        setListMeta({ totals: list.totals, projects: list.projects });
        return list.threads;
      }
    } catch {
      // fall through to the SDK
    }

    return fetchFallbackThreads(resolvedApiUrl, resolvedAssistantId, authScheme);
  }, [apiUrl, assistantId, authScheme, envApiUrl, envAssistantId, fetchList]);

  const loadMoreThreads = useCallback(
    async (project: string | null, loaded: number) => {
      // 从头取到 loaded + 一页再整组替换，而不是按偏移接着取：期间有旧对话被更新而排到前面时，
      // 偏移会漏掉它。
      const list = await fetchList(loaded + THREAD_PAGE, project);
      if (!list) return;
      setThreads((prev) => replaceGroup(prev, project, list.threads));
      setListMeta((m) => ({ ...m, totals: { ...m.totals, [project ?? ""]: list.totals[project ?? ""] ?? 0 } }));
    },
    [fetchList],
  );

  const surfaceThread = useCallback(
    (id: string, seed?: PlaceholderSeed) => {
      addOwnedThread(id, { notify: false });
      setThreads((prev) => withPlaceholderThread(prev, id, seed));
      // 线程的 graph_id 元数据要到运行开始才写上、第一条消息也要等首个检查点，
      // 所以短暂重试几次（约 4 秒内），只拉这个对话所在的组，拿到带标题的条目就换上。
      void (async () => {
        for (let attempt = 0; attempt < 8; attempt++) {
          await new Promise((r) => setTimeout(r, attempt === 0 ? 250 : 500));
          try {
            const list = await fetchList(THREAD_PAGE, seed?.workspace);
            const row = list?.threads.find((t) => t.thread_id === id);
            if (list && row && titled(row)) {
              setThreads((prev) => replaceThread(prev, row));
              setListMeta((m) => ({ ...m, totals: { ...m.totals, ...list.totals } }));
              return;
            }
          } catch (err) {
            console.error(err);
          }
        }
      })();
    },
    [fetchList],
  );

  useEffect(() => subscribeOwnedThreads((id) => surfaceThread(id)), [surfaceThread]);

  const addProject = useCallback(async (path: string) => {
    const res = await fetch("/api/projects", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ path }),
    });
    const body = (await res.json().catch(() => ({}))) as Partial<RegisteredProject> & { error?: string; code?: string };
    if (!res.ok && body.code === "DEMO_SETTINGS_READ_ONLY") throw new Error(t("chat.projectDemoReadOnly"));
    if (!res.ok || !body.path || !body.added_at) throw new Error(apiError(body, `HTTP ${res.status}`));
    const stored = { path: body.path, added_at: body.added_at };
    setListMeta((m) =>
      m.projects.some((p) => p.path === stored.path)
        ? m
        : { ...m, projects: [...m.projects, stored] },
    );
  }, [t]);

  const removeProject = useCallback(async (path: string) => {
    const res = await fetch(`/api/projects?path=${encodeURIComponent(path)}`, { method: "DELETE" });
    if (!res.ok) {
      const body = (await res.json().catch(() => ({}))) as { error?: string; code?: string };
      if (body.code === "DEMO_SETTINGS_READ_ONLY") throw new Error(t("chat.projectDemoReadOnly"));
      throw new Error(apiError(body, `HTTP ${res.status}`));
    }
    setListMeta((m) => ({ ...m, projects: m.projects.filter((p) => p.path !== path) }));
  }, [t]);

  const value = {
    getThreads,
    threads,
    setThreads,
    threadsLoading,
    setThreadsLoading,
    listMeta,
    loadMoreThreads,
    surfaceThread,
    addProject,
    removeProject,
  };

  return (
    <ThreadContext.Provider value={value}>{children}</ThreadContext.Provider>
  );
}

export function useThreads() {
  const context = useContext(ThreadContext);
  if (context === undefined) {
    throw new Error("useThreads must be used within a ThreadProvider");
  }
  return context;
}
