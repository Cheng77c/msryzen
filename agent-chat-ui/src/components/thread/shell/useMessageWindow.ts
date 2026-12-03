"use client";

import type { Message } from "@langchain/langgraph-sdk";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { isHiddenMessage } from "@/lib/message-visibility";

import { resolveBrowserApiBase } from "@/lib/backend-url";
import { useStreamContext } from "@/providers/Stream";

export interface MessageWindow {
  /** 当前要渲染的消息，按时间正序。 */
  items: Message[];
  /** 还有更旧的历史可取。 */
  hasMore: boolean;
  /** 正在取更旧的历史。 */
  isLoadingMore: boolean;
  error: unknown | null;
  /** 往前翻一页。 */
  loadMore: () => Promise<void>;
}

/** 一页多少条。后端默认 50、上限 200；前端显式传 40（m9-1 §7.3）。 */
const PAGE = 40;
/** 往前翻一次取多少条（后端上限 200）。首屏仍是 PAGE：要快；往前翻时工具调用多的
 *  历史 40 条常只折成摘要行里的几个计数，1900 条的线程要翻几十次才见到文字。 */
const OLDER_PAGE = 200;

/** 工具调用都折进摘要行，一页 200 条里常常一句文字都没有（cai2019 BU 线程
 *  1913 条只有一条用户消息，逐页滚要 11 次、半分钟才到开头，期间界面几乎不动）。
 *  往前翻一次至少要带回这么多条有文字的消息，最多连取 MAX_PAGES 页。 */
const MIN_SHOWN = 6;
const MAX_PAGES = 10;

function shownCount(messages: Message[]): number {
  return messages.filter((m) => {
    if (isHiddenMessage(m)) return false;
    if (m.type === "human") return true;
    if (m.type !== "ai") return false;
    const c = m.content as unknown;
    return typeof c === "string"
      ? c.trim().length > 0
      : Array.isArray(c) && c.some((p) => p?.type === "text" && String(p.text ?? "").trim());
  }).length;
}

type Page = {
  messages: Message[];
  next_before: string | null;
  has_more: boolean;
  total: number;
};

async function fetchPage(
  threadId: string,
  before: string | null,
  limit: number = PAGE,
): Promise<Page | "unsupported"> {
  const base = resolveBrowserApiBase() || "/api";
  const url =
    `${base}/thread-messages?thread_id=${encodeURIComponent(threadId)}&limit=${limit}` +
    (before ? `&before=${encodeURIComponent(before)}` : "");
  const r = await fetch(url, { cache: "no-store" });
  // 后端没有 checkpoints.db（Standalone 走 Postgres）时是 501：不是错误，
  // 退回直通形态就是今天的行为（m9-1 §7.5）。
  if (r.status === 501) return "unsupported";
  if (!r.ok) throw new Error(`thread-messages ${r.status}`);
  return (await r.json()) as Page;
}

/** 按 id 归并两段消息：位置以先给的那段为准，**内容以后给的那段为准**——
 *  直播那份永远比翻页取回来的新（审批回环会重写同一条消息）。 */
function mergeById(older: Message[], newer: Message[]): Message[] {
  const out: Message[] = [];
  const at = new Map<string, number>();
  for (const m of [...older, ...newer]) {
    const id = m.id;
    if (!id) {
      out.push(m); // 没有 id 的（切 DeltaChannel 之前的首条输入）无从归并
      continue;
    }
    const seen = at.get(id);
    if (seen === undefined) {
      at.set(id, out.length);
      out.push(m);
    } else {
      out[seen] = m;
    }
  }
  return out;
}

/**
 * 聊天要渲染的消息窗口。
 *
 * 首屏只渲染最后 `PAGE` 条，往上滚一次取一页更旧的（`GET /thread-messages`，
 * 游标是消息 id，服务端已经按图里同一个 reducer 回放并去重过了）。一条 127 条
 * 消息的线程以前一进来就把整段对话铺进 DOM，且线路上要走大约四份全量（m9-1
 * §7.4）；窗口化先把 DOM 与渲染量降下来。
 *
 * 三条不变量：
 *   * **直播尾部永远覆盖分页结果**——`stream.messages` 是当前运行的真值；
 *   * 接口 501（Standalone）或出错时退回直通形态，界面照常可用；
 *   * 线程还没有 checkpoint（刚开的新会话）时同样是直通。
 */
export function useMessageWindow(threadId: string | null): MessageWindow {
  const stream = useStreamContext();
  const live = stream.messages;

  const [older, setOlder] = useState<Message[]>([]);
  // 第一页还在路上。期间先只铺尾部一页：不这么做的话，流先到、分页后到的顺序
  // 会让首屏先铺满整段对话再塌回一页，中间那一下既白渲染又会把滚动位置弄乱。
  const [pending, setPending] = useState(false);
  const [hasMore, setHasMore] = useState(false);
  const [isLoadingMore, setIsLoadingMore] = useState(false);
  const [error, setError] = useState<unknown>(null);
  // 取数用的可变游标：loadMore 连点两次也只按当前这一页往前走。
  const cursorRef = useRef<string | null>(null);
  const loadingRef = useRef(false);

  useEffect(() => {
    setOlder([]);
    setPending(Boolean(threadId));
    setHasMore(false);
    setError(null);
    cursorRef.current = null;
    loadingRef.current = false;
    if (!threadId) return;
    let cancelled = false;
    void (async () => {
      try {
        const page = await fetchPage(threadId, null);
        if (cancelled) return;
        if (page === "unsupported") {
          setPending(false);
          return;
        }
        setOlder(page.messages);
        cursorRef.current = page.next_before;
        setHasMore(page.has_more);
        setPending(false);
      } catch {
        // 取不到就当没有窗口：直通形态仍然是完整对话。
        if (!cancelled) {
          setHasMore(false);
          setPending(false);
        }
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [threadId]);

  const loadMore = useCallback(async () => {
    if (!threadId || loadingRef.current || !cursorRef.current) return;
    loadingRef.current = true;
    setIsLoadingMore(true);
    try {
      let fetched: Message[] = [];
      let more = true;
      for (let i = 0; i < MAX_PAGES && cursorRef.current; i++) {
        const page = await fetchPage(threadId, cursorRef.current, OLDER_PAGE);
        if (page === "unsupported") {
          setHasMore(false);
          return;
        }
        fetched = mergeById(page.messages, fetched);
        cursorRef.current = page.next_before;
        more = page.has_more;
        if (!more || shownCount(fetched) >= MIN_SHOWN) break;
      }
      setOlder((prev) => mergeById(fetched, prev));
      setHasMore(more);
      setError(null);
    } catch (exc) {
      setError(exc);
      setHasMore(false);
    } finally {
      loadingRef.current = false;
      setIsLoadingMore(false);
    }
  }, [threadId]);

  const items = useMemo(() => {
    // 流还没把消息送到之前不铺分页结果：`messages/ai.tsx` 里有
    // `thread.messages[thread.messages.length - 1].id` 这样的读法，渲染一条
    // 流里没有的消息会让它读到 undefined 而整页崩掉（400 条的线程上实测，
    // 分页那一跳比 SDK 的首份 state 先回来）。
    if (live.length === 0) return live;
    if (older.length === 0) return pending ? live.slice(-PAGE) : live;
    // 窗口的起点是已取回的最旧那条。直播列表里比它更旧的部分正是这次不渲染的
    // 那截；找不到（直播本身就是一截尾巴）就整段都要。
    const anchor = older[0]?.id;
    const cut = anchor ? live.findIndex((m) => m.id === anchor) : -1;
    return mergeById(older, cut >= 0 ? live.slice(cut) : live);
  }, [older, live, pending]);

  return useMemo(
    () => ({ items, hasMore, isLoadingMore, error, loadMore }),
    [items, hasMore, isLoadingMore, error, loadMore],
  );
}
