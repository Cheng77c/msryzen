"use client";

/**
 * 会话删除在侧栏里的状态（E-P11）。
 *
 * 后端的会话搜索会把「正在删除」的会话滤掉，所以列表不能只信搜索结果：这里自己记着
 * 每个正在删除的会话（发起时拿到的那一行，或从删除进度列表里补出的占位行），让它在列表里
 * 保持「正在删除」直到真正删完。
 *
 * 进度来源：`GET /threads/deletions`（所有正在删除的会话）。某个会话从这张表里消失后，
 * 再问一次它自己的进度：已删除就移出列表，被拒绝（后台阶段才发现的 409）就恢复成普通行并说明原因。
 * 表里某条记录缺字段不影响其余记录（解析见 `lib/session-delete.ts`）。
 *
 * 已打开的会话被别处删掉：每次轮询顺带问一次当前会话的进度，另外拦截发往当前会话的请求，
 * 收到 410 或 409 THREAD_DELETED 就说明原因并回到会话列表（每个会话只处理一次，不反复报错）。
 */
import type { Thread } from "@langchain/langgraph-sdk";
import { createContext, useCallback, useContext, useEffect, useRef, useState } from "react";
import { toast } from "sonner";

import {
  fetchDeletions,
  fetchDeletionStatus,
  isThreadDeletedResponse,
  isThreadGoneResponse,
  type DeletionEntry,
  type DeletionStage,
  type DeleteFailure,
} from "@/lib/session-delete";
import { errorKeyFor, useSessionDeleteT, type SessionDeleteT } from "@/i18n/session-delete";

export interface DeletingInfo {
  stage: DeletionStage;
  filesLeft: number;
  lastError: string | null;
}

interface Tracked extends DeletingInfo {
  /** 发起时的那一行；从别的窗口或重启后补出来的为 null（显示占位行）。 */
  snapshot: Thread | null;
}

export interface SessionDeletionApi {
  infoOf: (threadId: string) => DeletingInfo | undefined;
  /** anchor：触发删除的那一行，确认框关闭后据此把焦点还回去。 */
  askDelete: (thread: Thread, anchor?: HTMLElement | null) => void;
}

export const SessionDeletionContext = createContext<SessionDeletionApi>({
  infoOf: () => undefined,
  askDelete: () => {},
});
export const useSessionDeletion = () => useContext(SessionDeletionContext);

const BUSY_MS = 2000;
/** 用后端列表核对侧栏的最短间隔（窗口获得焦点时不受此限）。 */
const RECONCILE_MS = 30000;
const RECONCILE_MAX_CHECKS = 20;

const PATH_RE = /(?:[A-Za-z]:\\|\/)[^\s"'`,;，；）)]+/g;
const NUM_RE = /(?<![\w./:-])\d+(?:\.\d+)?(?![\w/])/g;

/**
 * 失败原因的书面文字：只给码对应的固定说明，再附上后端信息里出现的路径和数字。
 * 后端的英文句子和原始异常文本一律不原样展示（其中可能带内部细节）。
 */
export function failureText(t: SessionDeleteT, f: DeleteFailure): { heading: string; original: string[] } {
  const key = errorKeyFor(f.code);
  const raw = [f.message, ...f.lines].filter(Boolean).join("\n");
  const paths = (raw.match(PATH_RE) ?? []).map((p) => p.replace(/[.:]+$/, ""));
  const numbers = raw.replace(PATH_RE, " ").match(NUM_RE) ?? [];
  return { heading: key ? t(key) : t("sd.err.generic"), original: [...new Set([...paths, ...numbers])] };
}

export function useSessionDeletions({
  threads,
  setThreads,
  currentThreadId,
  leaveThread,
  refreshList,
  fetchIds,
}: {
  threads: Thread[];
  setThreads: (updater: (prev: Thread[]) => Thread[]) => void;
  currentThreadId: string | null;
  /** 回到会话列表（清掉当前打开的会话）。 */
  leaveThread: () => void;
  refreshList: () => void;
  /** 后端当前列表里的会话编号；取不到返回 null。 */
  fetchIds: () => Promise<string[] | null>;
}) {
  const t = useSessionDeleteT();
  const [tracked, setTracked] = useState<Record<string, Tracked>>({});
  // 回调与状态都从 ref 读：宿主每次渲染都会给新的函数，若放进依赖，轮询定时器会被不断重置而永远不触发
  const latest = useRef({ tracked, threads, currentThreadId, t, leaveThread, refreshList, setThreads, fetchIds });
  latest.current = { tracked, threads, currentThreadId, t, leaveThread, refreshList, setThreads, fetchIds };
  // 卸载之后迟到的结果不再产生任何副作用
  const mounted = useRef(false);
  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);
  // 只记「后端确认已删完」的会话；删除中（可能还被拒）的不记，免得它被拒后再次被删时回退失效
  const goneHandled = useRef(new Set<string>());
  // 删除中而离开了的会话：当前会话换掉后清掉，同一会话再被删除时仍能回退
  const leaving = useRef(new Set<string>());
  useEffect(() => {
    for (const id of [...leaving.current]) if (id !== currentThreadId) leaving.current.delete(id);
  }, [currentThreadId]);
  const lastReconcile = useRef(Date.now());
  // 本窗口正在提交删除（POST 还没有应答）的会话：这期间查到的「正在删除 / 已删除」是本次删除自己造成的
  const local = useRef(new Set<string>());
  // 代次：本地删除状态每变一次加一。异步结果在发出时记下代次，到达时代次变了就丢弃
  const epoch = useRef(0);
  const markLocal = useCallback((id: string, on: boolean) => {
    epoch.current += 1;
    if (on) local.current.add(id);
    else local.current.delete(id);
  }, []);
  // 状态为 none 要连续两次才算「没有这回事」：后台流程被拒时，清掉标记与写下拒绝原因之间有一瞬间也读作 none
  const noneSeen = useRef(new Set<string>());

  const begin = useCallback((thread: Thread, info: DeletingInfo) => {
    setTracked((prev) => ({ ...prev, [thread.thread_id]: { ...info, snapshot: thread } }));
  }, []);

  const untrack = useCallback((id: string) => {
    setTracked((prev) => {
      if (!(id in prev)) return prev;
      const next = { ...prev };
      delete next[id];
      return next;
    });
  }, []);

  /**
   * 会话 id 被后端告知已删（confirmed）或正在删。结果可能迟到：只处理它自己——
   * 已确认删完的从列表移除；只有它仍是当前会话时才提示并离开。
   */
  const handleGone = useCallback((id: string, confirmed: boolean, issuedAt: number) => {
    if (!mounted.current || issuedAt !== epoch.current || local.current.has(id)) return;
    if (confirmed) {
      if (goneHandled.current.has(id)) return;
      goneHandled.current.add(id);
      latest.current.setThreads((prev) => prev.filter((th) => th.thread_id !== id));
    }
    if (latest.current.currentThreadId !== id) return;
    if (!confirmed) {
      if (leaving.current.has(id)) return;
      leaving.current.add(id);
    }
    const { t: tr, leaveThread: leave } = latest.current;
    leave();
    if (confirmed) toast.error(tr("sd.gone.title"), { description: tr("sd.gone.body") });
    else toast.error(tr("sd.gone.deletingTitle"), { description: tr("sd.gone.deletingBody") });
  }, []);

  /** 别的窗口删除了非当前会话：列表里有、后端列表里没有的行，逐个问删除状态，确认已删的移除。 */
  const reconcile = useCallback(async (issuedAt: number) => {
    const fresh = await latest.current.fetchIds();
    if (!fresh || !mounted.current) return;
    const freshSet = new Set(fresh);
    const absent = latest.current.threads
      .map((th) => th.thread_id)
      .filter((id) => !freshSet.has(id) && !(id in latest.current.tracked))
      .slice(0, RECONCILE_MAX_CHECKS);
    for (const id of absent) {
      const st = await fetchDeletionStatus(id);
      if (!mounted.current) return;
      if (st && st.state === "deleted") handleGone(id, true, issuedAt);
    }
  }, [handleGone]);

  const tick = useCallback(async (force = false) => {
    const issuedAt = epoch.current;
    const tr = latest.current.t;
    const list = await fetchDeletions();
    if (!mounted.current) return;
    // 发出时的代次变了（期间本地删除状态变过，如 POST 刚被拒）：这份进度列表是旧的，整轮丢弃，下一轮重读
    if (list && issuedAt === epoch.current) {
      const listed = new Map<string, DeletionEntry>(list.map((e) => [e.threadId, e]));
      setTracked((prev) => {
        let next = prev;
        for (const e of list) {
          const old = prev[e.threadId];
          const snapshot = old?.snapshot ?? latest.current.threads.find((th) => th.thread_id === e.threadId) ?? null;
          if (old && old.stage === e.stage && old.filesLeft === e.filesLeft && old.lastError === e.lastError) continue;
          if (next === prev) next = { ...prev };
          next[e.threadId] = { stage: e.stage, filesLeft: e.filesLeft, lastError: e.lastError, snapshot };
        }
        return next;
      });
      // 已不在进度表里的：问一次它自己的结果
      for (const id of Object.keys(latest.current.tracked)) {
        if (listed.has(id)) continue;
        const entry = latest.current.tracked[id];
        const st = await fetchDeletionStatus(id);
        // 迟到的结果只作用于发问时的那一次删除：卸载了、或这个会话已不再（或重新）被跟踪，就丢弃
        if (!st || !mounted.current || latest.current.tracked[id] !== entry) continue;
        if (st.state !== "none") noneSeen.current.delete(id);
        if (st.state === "deleted") {
          // POST 超时后由后台删完：此刻它若仍是当前会话（本窗口已不在提交），要离开
          if (latest.current.currentThreadId === id && !local.current.has(id)) latest.current.leaveThread();
          untrack(id);
          latest.current.setThreads((prev) => prev.filter((th) => th.thread_id !== id));
          if (st.refused.length) {
            toast.warning(tr("sd.done.refused"), { description: st.refused.join("\n") });
          } else {
            toast.success(tr("sd.done"));
          }
        } else if (st.state === "refused") {
          untrack(id);
          const { heading, original } = failureText(tr, st.failure);
          toast.error(tr("sd.status.failedTitle"), { description: [heading, ...original].join("\n") });
          latest.current.refreshList();
        } else if (st.state === "none") {
          if (!noneSeen.current.has(id)) {
            noneSeen.current.add(id);
            continue;
          }
          noneSeen.current.delete(id);
          untrack(id);
          latest.current.refreshList();
        }
      }
    }
    const cur = latest.current.currentThreadId;
    if (cur && !latest.current.tracked[cur]) {
      const st = await fetchDeletionStatus(cur);
      if (st && (st.state === "deleted" || st.state === "stopping" || st.state === "cleaning")) {
        handleGone(cur, st.state === "deleted", issuedAt);
      }
    }
    if (force || Date.now() - lastReconcile.current >= RECONCILE_MS) {
      lastReconcile.current = Date.now();
      await reconcile(issuedAt);
    }
  }, [handleGone, reconcile, untrack]);

  const busy = Object.keys(tracked).length > 0;
  useEffect(() => {
    let stopped = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const loop = async () => {
      try {
        await tick();
      } catch (err) {
        console.error(err);
      }
      if (!stopped) timer = setTimeout(loop, BUSY_MS);
    };
    if (busy) timer = setTimeout(loop, 0); // idle: no timer, window focus is the only check
    const onFocus = () => void tick(true).catch(console.error);
    window.addEventListener("focus", onFocus);
    return () => {
      stopped = true;
      if (timer) clearTimeout(timer);
      window.removeEventListener("focus", onFocus);
    };
  }, [busy, tick]);

  // 发往当前会话的请求被后端告知「已删除」：说明原因并回到列表
  useEffect(() => {
    if (!currentThreadId || typeof window === "undefined") return;
    const original = window.fetch;
    const needle = `/threads/${encodeURIComponent(currentThreadId)}`;
    const wrapped: typeof window.fetch = async (...args) => {
      const issuedAt = epoch.current;
      const res = await original.apply(window, args);
      if (res.status === 409 || res.status === 410) {
        const input = args[0];
        const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
        if (url.includes(needle)) {
          const body = await res.clone().json().catch(() => null);
          if (isThreadGoneResponse(res.status, body)) handleGone(currentThreadId, isThreadDeletedResponse(res.status, body), issuedAt);
        }
      }
      return res;
    };
    window.fetch = wrapped;
    return () => {
      if (window.fetch === wrapped) window.fetch = original;
    };
  }, [currentThreadId, handleGone]);

  const infoOf = useCallback((id: string) => tracked[id], [tracked]);
  // 列表里要补上的：不在已载入对话里的正在删除的会话
  const have = new Set(threads.map((th) => th.thread_id));
  const extraThreads = Object.entries(tracked)
    .filter(([id]) => !have.has(id))
    .map(([id, tr]) => tr.snapshot ?? ({ thread_id: id } as Thread));

  return { infoOf, begin, extraThreads, tick, markLocal };
}
