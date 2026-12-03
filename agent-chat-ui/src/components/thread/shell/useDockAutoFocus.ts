"use client";

import type { Message } from "@langchain/langgraph-sdk";
import { useEffect, useRef, useState } from "react";

import type { PipelineTree } from "@/hooks/useTreePoller";
import { countRunningAutosearch } from "@/lib/thread-activity";
import { useThreadActivity } from "@/providers/ThreadActivity";
import { parseToolEnvelope } from "@/providers/agui/events";

import type { WorkspaceDockState } from "./useWorkspaceDock";

/** 会改动画布（工作台）的工具。 */
const CANVAS_TOOLS = new Set(["edit_workflow", "run_workflow"]);

/**
 * 四条自动弹出规则（设计稿 §2.4），从旧外壳原样搬来，输出统一成
 * `dock.openTab(id, params)`。
 *
 * 共同守卫没变：**本会话用户已提交过** + **每线程一次**。第五条守卫是新加的
 * ——用户在本线程手动切过标签后，`sweep-started` 不再抢焦点，只给标签留角标，
 * 免得打断正在看画布的人。
 *
 * 顺带把自动研究的轮询结果折出「运行中的 sweep 数」给标签角标用，省掉第二个
 * 轮询器。
 */
export function useDockAutoFocus({
  threadId,
  trees,
  messages,
  hasUserSubmittedRef,
  dock,
  isLoading = false,
  historyLoading = false,
}: {
  threadId: string | null;
  trees: PipelineTree[];
  messages: Message[];
  /** 本会话用户是否已经提交过。ref 而非 state：它不该触发重渲染。 */
  hasUserSubmittedRef: React.MutableRefObject<boolean>;
  dock: WorkspaceDockState;
  /** 是否有正在跑的 run；④ 只认直播中的工具调用，打开历史线程不弹。 */
  isLoading?: boolean;
  historyLoading?: boolean;
}): { runningSweepCount: number } {
  const { focus } = useThreadActivity();
  const hasAutoOpenedBuRef = useRef(false);
  const hasAutoOpenedSweepRef = useRef(false);
  const knownSweepIdsRef = useRef<Set<string> | null>(null);
  const seenCanvasCallsRef = useRef<Set<string> | null>(null);
  const canvasOpenedThisRunRef = useRef(false);
  const wasRunningRef = useRef(false);
  const [runningSweepCount, setRunningSweepCount] = useState(0);

  // 每线程一次：换线程就把四个记号清零。
  useEffect(() => {
    hasAutoOpenedBuRef.current = false;
    hasAutoOpenedSweepRef.current = false;
    knownSweepIdsRef.current = null;
    seenCanvasCallsRef.current = null;
    canvasOpenedThisRunRef.current = false;
    wasRunningRef.current = false;
    setRunningSweepCount(0);
  }, [threadId]);

  // 最新的 dock 走 ref：下面几个副作用只在真信号到来时读它，把它列进依赖会
  // 让每次开关坞都重跑一遍规则。
  const dockRef = useRef(dock);
  useEffect(() => {
    dockRef.current = dock;
  }, [dock]);

  useEffect(() => {
    if (isLoading && !wasRunningRef.current) canvasOpenedThisRunRef.current = false;
    wasRunningRef.current = isLoading;
  }, [isLoading, threadId]);

  // ① 本线程第一次出现流水线树就打开工作台。只在用户本会话提交过之后才算数
  // ——否则打开一个早就有树的历史线程会平白弹出面板。
  useEffect(() => {
    if (canvasOpenedThisRunRef.current) return;
    if (!hasUserSubmittedRef.current) return;
    if (trees.length === 0) return;
    canvasOpenedThisRunRef.current = true;
    dockRef.current.openTab("workbench");
  }, [trees.length, hasUserSubmittedRef]);

  // ② agent 本会话第一次在画布上画出 BU 草稿就切到工作台。信号是
  // `update_draft_dag` 的工具结果（kind="draft_update", panel="bottom-up"），
  // 它走聊天流，所以不需要第二个快照轮询器。
  useEffect(() => {
    if (hasAutoOpenedBuRef.current) return;
    if (!hasUserSubmittedRef.current) return;
    if (!messages || messages.length === 0) return;
    const hasBuDag = messages.some((m) => {
      if (m.type !== "tool") return false;
      const content = typeof m.content === "string" ? m.content : "";
      // 先做便宜的字符串预筛再解析（每个流 tick 都会跑到这里）。
      if (!content.includes("draft_update") || !content.includes("bottom-up"))
        return false;
      // 信封解析收敛到 `providers/agui/events.ts` 一处（M10 §6.2 第 1 条）。
      const env = parseToolEnvelope(content);
      if (env?.kind !== "draft_update") return false;
      const data = env.data as { panel?: unknown; step_count?: unknown } | undefined;
      return (
        data?.panel === "bottom-up" && Number(data?.step_count ?? 0) > 0
      );
    });
    if (!hasBuDag) return;
    hasAutoOpenedBuRef.current = true;
    if (canvasOpenedThisRunRef.current) return;
    canvasOpenedThisRunRef.current = true;
    dockRef.current.openTab("workbench");
  }, [messages, hasUserSubmittedRef]);

  // ④ 直播中的 run 一出现改画布的工具调用（调用一开始，不等结果）就切到工作台，
  // 坞打开时侧栏会随之收起。每个 run 最多一次：用户之后切走就不再抢。
  // 不看 hasUserSubmitted：示例卡起的 run 也要弹。历史里已有的调用记为已见。
  useEffect(() => {
    if (historyLoading) {
      seenCanvasCallsRef.current = null;
      return;
    }
    const ids = new Set<string>();
    for (const m of messages ?? []) {
      if (m.type !== "ai") continue;
      for (const tc of (m as { tool_calls?: { id?: string; name?: string }[] }).tool_calls ?? []) {
        if (tc.name && CANVAS_TOOLS.has(tc.name)) ids.add(tc.id ?? `${m.id}:${tc.name}`);
      }
    }
    const seen = seenCanvasCallsRef.current;
    if (seen === null || !isLoading) {
      seenCanvasCallsRef.current = ids;
      return;
    }
    const fresh = [...ids].some((id) => !seen.has(id));
    for (const id of ids) seen.add(id);
    if (!fresh || canvasOpenedThisRunRef.current) return;
    canvasOpenedThisRunRef.current = true;
    const current = dockRef.current;
    if (!(current.open && current.activeId === "workbench")) current.openTab("workbench");
  }, [messages, isLoading, historyLoading]);

  useEffect(() => {
    if (!threadId) {
      setRunningSweepCount(0);
      return;
    }
    if (!focus || focus.thread_id !== threadId) return;
    const sweeps = focus.jobs.filter((j) => j.kind === "autosearch");
    setRunningSweepCount(countRunningAutosearch(sweeps));
    const ids = new Set(sweeps.map((j) => j.id));
    const known = knownSweepIdsRef.current;
    knownSweepIdsRef.current = ids;
    // First focus sample establishes baseline so existing sweeps never auto-open on thread load.
    if (known === null) return;
    const current = dockRef.current;
    if (
      hasAutoOpenedSweepRef.current ||
      !hasUserSubmittedRef.current ||
      current.userSwitched ||
      (current.open && current.activeId === "research")
    )
      return;
    const fresh = sweeps.find((j) => !known.has(j.id));
    if (fresh) {
      hasAutoOpenedSweepRef.current = true;
      current.openTab("research", { run: fresh.id });
    }
  }, [threadId, focus, hasUserSubmittedRef]);

  return { runningSweepCount };
}
