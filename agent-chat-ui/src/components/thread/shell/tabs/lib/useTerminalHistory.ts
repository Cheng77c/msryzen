"use client";

import type { Message } from "@langchain/langgraph-sdk";
import { useEffect, useState } from "react";

import { resolveBrowserApiBase } from "@/lib/backend-url";

import { TERMINAL_TOOL } from "./terminal-sessions";

/** 一页条数（后端上限 200）与最多取几页：终端会话很长时封顶，免得标签一开就拉一整线程。 */
const PAGE = 200;
const MAX_PAGES = 25;

type Page = { messages: Message[]; next_before: string | null; has_more: boolean };

export interface TerminalHistory {
  /** 取回的终端相关消息，按时间正序；没取到（501、出错、未启用）为空。 */
  messages: Message[];
  loading: boolean;
}

/**
 * 打开终端标签时一次性取回本线程里与终端有关的消息
 * （`GET /thread-messages?tool=terminal`，设计稿 long-thread-loading §4.2-C）。
 *
 * 聊天窗口只持有消息尾部，终端会话要从调用参数与结果正文复原，所以不能再指望
 * 直播消息里有全部历史。`active` 为假时不发请求；同一线程只取一次，标签切走再
 * 切回不重取（新消息由直播续接）。501（Standalone）与出错都退回只用直播消息，
 * 即改造前的行为。
 */
export function useTerminalHistory(threadId: string | null, active: boolean): TerminalHistory {
  const [state, setState] = useState<{ threadId: string; messages: Message[] } | null>(null);
  const [loading, setLoading] = useState(false);
  const fetchedFor = state?.threadId;

  useEffect(() => {
    if (!active || !threadId || fetchedFor === threadId) return;
    let cancelled = false;
    setLoading(true);
    void (async () => {
      let older: Message[] = [];
      try {
        const base = resolveBrowserApiBase() || "/api";
        let before: string | null = null;
        for (let page = 0; page < MAX_PAGES; page += 1) {
          const url =
            `${base}/thread-messages?thread_id=${encodeURIComponent(threadId)}` +
            `&limit=${PAGE}&tool=${TERMINAL_TOOL}` +
            (before ? `&before=${encodeURIComponent(before)}` : "");
          const r = await fetch(url, { cache: "no-store" });
          if (!r.ok) break; // 501 与其它错误一样：退回直播
          const body = (await r.json()) as Page;
          older = [...body.messages, ...older];
          if (!body.has_more || !body.next_before) break;
          before = body.next_before;
        }
      } catch {
        /* 退回直播 */
      }
      if (cancelled) return;
      // 出错也记下“已取过”：否则 effect 会在失败后立刻重试成死循环。
      setState({ threadId, messages: older });
      setLoading(false);
    })();
    return () => {
      cancelled = true;
    };
  }, [active, threadId, fetchedFor]);

  return {
    messages: state && state.threadId === threadId ? state.messages : [],
    loading: loading && fetchedFor !== threadId,
  };
}
