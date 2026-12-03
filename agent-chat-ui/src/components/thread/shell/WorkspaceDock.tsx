"use client";

import type { Message } from "@langchain/langgraph-sdk";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import type { PipelineTree } from "@/hooks/useTreePoller";
import type { FocusJob } from "@/lib/thread-activity";
import type { ThreadDigest } from "@/lib/thread-digest";

import { WorkspaceGate } from "../workspace-gate";
import { DockTabStrip } from "./DockTabStrip";
import { DOCK_TABS } from "./dock-registry";
import type { DockTabContext, DockTabId } from "./dock-types";
import type { WorkspaceDockState } from "./useWorkspaceDock";

/**
 * 工作区坞：一个标签页宿主。它只做五件事——读登记表渲染标签条、维护激活标签、
 * 按 `lifecycle` 决定挂载与卸载、把 `active` 传下去、线程切换时整体重置。
 * 面板内部一概不碰。
 */
export function WorkspaceDock({
  dock,
  threadId,
  workspace,
  configLoaded,
  onSelectWorkspace,
  messages,
  digest,
  trees,
  runningCount,
  runningSweepCount,
  outstandingPlanCount,
  focusJobs = [],
  insertIntoComposer,
  demoMode = false,
  onCreateWorkspace,
}: {
  dock: WorkspaceDockState;
  threadId: string | null; workspace: string | null; configLoaded: boolean;
  onSelectWorkspace: (path: string) => Promise<void>;
  messages: Message[];
  digest?: ThreadDigest | null;
  trees: PipelineTree[];
  runningCount: number; runningSweepCount: number; outstandingPlanCount: number;
  focusJobs?: FocusJob[];
  insertIntoComposer: (text: string) => void;
  demoMode?: boolean | null;
  onCreateWorkspace?: () => Promise<void>;
}) {
  // 「盖住聊天还是与它分享横向空间」不在这里判：触发条件是外壳的宽度预算
  // （`useShellLayout`），不是一个固定断点，覆盖层的定位由外壳那一层给。

  const ctx: DockTabContext = useMemo(
    () => ({
      threadId,
      workspace,
      messages,
      digest,
      trees,
      runningCount,
      runningSweepCount,
      outstandingPlanCount,
      focusJobs,
    }),
    [
      threadId,
      workspace,
      messages,
      digest,
      trees,
      runningCount,
      runningSweepCount,
      outstandingPlanCount,
      focusJobs,
    ],
  );

  const visibleTabs = useMemo(
    () =>
      DOCK_TABS.filter((tab) => tab.visible(ctx)).sort(
        (a, b) => a.order - b.order,
      ),
    [ctx],
  );

  // 挂载过的标签。首次激活才挂载；`keep` 的标签此后一直留在 DOM 里（只用
  // `hidden` 隐藏），`drop` 的标签切走即从这里移除。坞关上或线程变了就清空
  // ——每个标签的 key 里还带了 threadId，两层保证跨线程不串味。
  const [mounted, setMounted] = useState<DockTabId[]>([]);
  const lastThreadRef = useRef<string | null>(threadId);
  useEffect(() => {
    const threadChanged = lastThreadRef.current !== threadId;
    lastThreadRef.current = threadId;
    if (!dock.open) {
      setMounted((prev) => (prev.length === 0 ? prev : []));
      return;
    }
    setMounted((prev) => {
      const kept = (threadChanged ? [] : prev).filter((id) => {
        const tab = DOCK_TABS.find((t) => t.id === id);
        return tab?.lifecycle === "keep" || id === dock.activeId;
      });
      return kept.includes(dock.activeId) ? kept : [...kept, dock.activeId];
    });
  }, [dock.open, dock.activeId, threadId]);

  // 保活的标签由隐藏转可见时，给一次 remeasure 提示：`hidden` 的容器是 0×0，
  // 画布在里面测不到尺寸。（X6 画布自己也挂了 ResizeObserver 监听 0→可见，
  // 这条是面板无关的兜底。）
  const prevActiveRef = useRef<DockTabId | null>(null);
  useEffect(() => {
    if (!dock.open) {
      prevActiveRef.current = null;
      return;
    }
    if (prevActiveRef.current === dock.activeId) return;
    prevActiveRef.current = dock.activeId;
    const tab = DOCK_TABS.find((t) => t.id === dock.activeId);
    if (tab?.onBecameVisible !== "remeasure") return;
    const frame = requestAnimationFrame(() =>
      window.dispatchEvent(new Event("resize")),
    );
    return () => cancelAnimationFrame(frame);
  }, [dock.open, dock.activeId]);

  const closeDock = useCallback(() => {
    dock.close();
    document.querySelector<HTMLButtonElement>('[data-testid="composer-plus"]')?.focus();
  }, [dock]);

  if (!dock.open) return null;

  return (
    <div
      data-testid="ws-dock"
      className="absolute inset-0 flex flex-col bg-background"
    >
      <DockTabStrip
        tabs={visibleTabs}
        ctx={ctx}
        activeId={dock.activeId}
        onSelect={dock.selectTab}
        onClose={closeDock}
      />
      <div className="relative min-h-0 flex-1">
        {mounted.map((id) => {
          const tab = DOCK_TABS.find((t) => t.id === id);
          if (!tab) return null;
          const active = id === dock.activeId;
          const Body = tab.component;
          const gated = tab.requiresWorkspace && !workspace;
          return (
            <div
              key={`${threadId ?? "none"}:${id}`}
              data-testid={`ws-panel-${id}`}
              hidden={!active}
              className="absolute inset-0 flex flex-col overflow-hidden"
            >
              {gated ? (
                // 线程还没选工作区时把主体挡住：不挡的话跑出来的东西会落进
                // 共享的默认目录（见 WorkspaceGate）。配置还没拉到就什么都不
                // 画，免得带工作区的线程闪一下门。
                configLoaded && demoMode !== null ? (
                  <WorkspaceGate
                    onSelect={onSelectWorkspace}
                    demoMode={Boolean(demoMode)}
                    onCreateWorkspace={onCreateWorkspace}
                  />
                ) : null
              ) : (
                <Body
                  threadId={threadId}
                  workspace={workspace}
                  active={active}
                  params={dock.paramsFor(id)}
                  setParams={(next) => dock.setParamsFor(id, next)}
                  requestFocus={() => dock.openTab(id)}
                  insertIntoComposer={insertIntoComposer}
                  closeDock={closeDock}
                  openTab={dock.openTab}
                />
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}
