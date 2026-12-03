"use client";

/**
 * 本线程的计划。**state 是真相，事件是增量**（M2 §5.2 P3、M10 §7）。
 *
 * 两个来源合成一份：
 *  * `stream.values.plan` —— 进了 checkpoint，刷新 / 重开会话都还在，所以首屏
 *    读它；
 *  * CUSTOM 的 `plan_updated` —— 同一份清单在工具返回的那一刻就到了浏览器，比
 *    state 快照早一个 tick，所以中途听它。
 *
 * `update_plan` 每次**整份替换**（`plan.py` 的 "Full replacement, every call"），
 * 所以两边永远是同一份完整清单，不存在要对齐的增量。要当心的只有两件事：
 *
 *  1. **陈旧快照不许回冲。** 事件先到、快照晚一个 tick 是常态；若每个 tick 都
 *     照 `values.plan` 重设一次，界面就会在新旧两份之间来回跳。所以只在**快照
 *     自己的内容变了**的时候才采纳它——内容没动的 tick 一律不干预。
 *  2. **线程切换要清空。** 事件里没有 thread_id（`_emit` 只发
 *     `{event, plan, note, ts}`），不清的话上一个线程的计划会留在新线程的首屏
 *     上，直到第一份 state 到达。
 */
import { useCallback, useEffect, useRef, useState } from "react";

import type { ThreadState } from "@/lib/thread-activity";
import { useStreamContext } from "@/providers/Stream";
import { useThreadRunState } from "@/providers/ThreadActivity";
import { parsePlan, useAguiEvent, type PlanItem } from "@/providers/agui/events";

export interface ThreadPlan {
  items: PlanItem[];
  /** 最近一次改动的一句话说明（`update_plan` 的 `note`）。只有事件带得到。 */
  note: string;
  /** 未完成项数包含待办、进行中、失败和受阻。标签角标用它。 */
  outstanding: number;
  running: boolean;
  threadState: ThreadState;
}

const EMPTY = { items: [] as PlanItem[], note: "", outstanding: 0 };

function countOutstanding(items: PlanItem[]): number {
  return items.filter(
    (item) => item.status !== "completed" && item.status !== "skipped",
  ).length;
}

/** 内容签名。最多 40 项（`plan.py:MAX_PLAN_ITEMS`），序列化代价可以忽略。 */
function signature(items: PlanItem[]): string {
  return JSON.stringify(items);
}

export function useThreadPlan(threadId: string | null): ThreadPlan {
  const stream = useStreamContext();
  const { state: threadState } = useThreadRunState();
  const fromState = stream.values?.plan;

  const [plan, setPlan] = useState<Omit<ThreadPlan, "running" | "threadState">>(EMPTY);
  /** 当前这份的内容签名，用来吃掉内容没变的重复更新。 */
  const currentSigRef = useRef<string>("");
  /** 上一次看到的**快照**签名，用来分辨「快照变了」与「只是又一个 tick」。 */
  const stateSigRef = useRef<string | null>(null);

  const adopt = useCallback((items: PlanItem[], note: string) => {
    const sig = signature(items);
    // 内容一样就只当没事发生：不重渲染，也不把事件带来的 note 抹掉。
    if (sig === currentSigRef.current) return;
    currentSigRef.current = sig;
    setPlan({ items, note, outstanding: countOutstanding(items) });
  }, []);

  useEffect(() => {
    currentSigRef.current = "";
    stateSigRef.current = null;
    setPlan(EMPTY);
  }, [threadId]);

  useEffect(() => {
    const items = parsePlan(fromState);
    const sig = items ? signature(items) : null;
    if (sig === stateSigRef.current) return;
    stateSigRef.current = sig;
    if (items && items.length > 0) adopt(items, "");
  }, [fromState, adopt]);

  useAguiEvent("plan_updated", (event) => {
    adopt(event.plan, typeof event.note === "string" ? event.note : "");
  });

  return { ...plan, running: threadState !== "ended", threadState };
}
