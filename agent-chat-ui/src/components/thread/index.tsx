"use client";

import { useStartupWorkbenchProbe } from "@/hooks/use-startup-workbench-probe";
import { useDemoMode } from "@/lib/demo-mode";
import React, {
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  useCallback,
} from "react";
import { parseAsBoolean, useQueryState } from "nuqs";

import { useMediaQuery } from "@/hooks/useMediaQuery";
import { useThreadConfig } from "@/hooks/useThreadConfig";
import { liveSinceDigest } from "@/lib/thread-digest";
import { countRunningJobs } from "@/lib/thread-activity";
import { cn } from "@/lib/utils";
import { useStreamContext } from "@/providers/Stream";
import { useThreadRunState } from "@/providers/ThreadActivity";
import { useRefreshOnRegistration } from "@/lib/tool-registry/useRefreshOnRegistration";
import { useEnsureToolRegistry } from "@/lib/tool-registry/useToolRegistry";

import { useTheme } from "@/lib/theme";
import { useUiScale } from "../settings/ui-scale";
import {
  useArtifactContext,
  useArtifactOpen,
  useArtifactOpenRequests,
} from "./artifact";
import { DesktopTitleBar, useDesktopShell } from "./shell/DesktopTitleBar";
import { ChatColumn } from "./chat/ChatColumn";
import { LegacyDataDialog } from "./LegacyDataDialog";
import ThreadHistory from "./history";
import { WorkspaceDock } from "./shell/WorkspaceDock";
import { useDockAutoFocus } from "./shell/useDockAutoFocus";
import { useDockSplitter } from "./shell/useDockSplitter";
import { useRegisteredThreadId } from "./shell/useRegisteredThreadId";
import { useShellLayout } from "./shell/useShellLayout";
import { useThreadPlan } from "./shell/usePlan";
import { useThreadTrees } from "./shell/useThreadSignals";
import { useWorkspaceDock } from "./shell/useWorkspaceDock";

/**
 * 外壳：四栏栅格（聊天历史轨 · 聊天列 · 分隔条 · 工作区坞）的组装，外加线程 id
 * 的生成与注册。面板内部、消息流、输入框都不在这里——见 `chat/` 与 `shell/`。
 *
 * **宽度只在 `useShellLayout` 里算一次**，四条轨道由它切；聊天列、侧栏、坞都不
 * 许再自己减一遍别人的宽度。
 */
export function Thread() {
  const [artifactContext, setArtifactContext] = useArtifactContext();
  const [, closeArtifact] = useArtifactOpen();

  const [threadId, _setThreadId] = useRegisteredThreadId();
  useStartupWorkbenchProbe(threadId);
  useEnsureToolRegistry(threadId);
  const threadConfig = useThreadConfig(threadId);
  const [chatHistoryOpen, setChatHistoryOpen] = useQueryState(
    "chatHistoryOpen",
    parseAsBoolean.withDefault(true),
  );
  const [input, setInput] = useState("");
  // 文件标签页「在对话中引用」选中的文件：作为 chip 显示在输入框里，发送时拼到消息前面。
  const [citedFiles, setCitedFiles] = useState<string[]>([]);
  const isLargeScreen = useMediaQuery("(min-width: 1024px)");
  // 界面缩放：把用户选的档位（或自动档）写到 `html { font-size }` 上。外壳是
  // 始终挂着的那个使用者，所以放在这里；设置弹窗里的下拉读写同一份模块状态。
  useUiScale();
  useTheme();

  // 工作区坞（设计稿 §2）：旧的三选一（工作台 / 自动研究 / 产物）全部挂成标签页。
  // 开关与激活标签走 URL query，宽度走 sessionStorage，一律不进 checkpoint。
  const collapseHistory = useCallback(() => {
    if (chatHistoryOpen) void setChatHistoryOpen(false);
  }, [chatHistoryOpen, setChatHistoryOpen]);
  const dock = useWorkspaceDock(threadId, collapseHistory);
  const demoMode = useDemoMode();

  const layout = useShellLayout({
    isLargeScreen,
    sidebarOpen: chatHistoryOpen,
    dockOpen: dock.open,
    dockFrac: dock.widthFrac,
  });
  const splitter = useDockSplitter({
    width: layout.dockPx,
    minWidth: layout.dockMinPx,
    maxWidth: layout.dockMaxPx,
    onResize: dock.setWidthPx,
  });

  // 退让第一步（设计目标 2）：预算容不下侧栏时自动把它收起来。每一轮「不够」
  // 只让一次——用户要是又把侧栏开回来，就轮到坞让路（`layout.overlay`），
  // 而不是把它再收一次跟用户对着干。
  const sidebarYieldedRef = useRef(false);
  useEffect(() => {
    if (!layout.sidebarMustYield) {
      sidebarYieldedRef.current = false;
      return;
    }
    if (sidebarYieldedRef.current) return;
    sidebarYieldedRef.current = true;
    collapseHistory();
  }, [layout.sidebarMustYield, collapseHistory]);

  const stream = useStreamContext();
  // 聚合摘要在场时（长对话瘦加载开关开）：标题取摘要，计数基线取摘要，
  // 自动聚焦与注册刷新只看摘要没覆盖的直播尾部。关着时 digest 为 null，三处与原来一致。
  const digest = stream.threadDigest ?? null;
  const liveTail = useMemo(
    () => liveSinceDigest(digest, stream.messages),
    [digest, stream.messages],
  );
  useRefreshOnRegistration(
    threadId,
    liveTail,
    digest?.registrations ?? 0,
    stream.threadDigestLoading ?? false,
  );

  // 桌面外壳：融合标题栏的拖拽层（浏览器里没有 window.desktop，不渲染）与「分析结束」通知的点击定位。
  const desktopShell = useDesktopShell();
  useEffect(
    () => desktopShell?.onOpenThread?.((id) => void _setThreadId(id)),
    [desktopShell, _setThreadId],
  );
  useEffect(
    () => desktopShell?.onNewThread?.(() => void _setThreadId(null)),
    [desktopShell, _setThreadId],
  );
  const trees = useThreadTrees(threadId);
  const { jobs: focusJobs } = useThreadRunState();
  const runningCount = countRunningJobs(focusJobs);
  const plan = useThreadPlan(threadId);

  const hasUserSubmittedRef = useRef(false);
  useEffect(() => {
    hasUserSubmittedRef.current = false;
  }, [threadId]);

  const { runningSweepCount } = useDockAutoFocus({
    threadId,
    trees,
    messages: liveTail,
    hasUserSubmittedRef,
    dock,
    isLoading: stream.isLoading,
    historyLoading: stream.isThreadLoading || stream.threadDigestLoading,
  });

  // 产物上下文按线程作用，换线程就清。（坞自己的重置归 useWorkspaceDock 管。）
  const lastSeenThreadIdRef = useRef<string | null>(threadId);
  useLayoutEffect(() => {
    if (lastSeenThreadIdRef.current === threadId) return;
    lastSeenThreadIdRef.current = threadId;
    closeArtifact();
    setArtifactContext({});
  }, [threadId, closeArtifact, setArtifactContext]);

  // 聊天流里的产物卡片被点开时，把坞打开并切到「产物」标签——旧外壳里工作台
  // 开着时点产物只会把栅格撑宽、产物却看不见（设计稿 §1.1 记的缺陷）。
  // 按「打开请求」而不是 open 由假变真来切：第一次点开后产物一直处于打开状态，
  // 关掉坞或切到别的标签再点卡片，open 不再变化，坞就再也不出现了。
  const artifactOpenRequests = useArtifactOpenRequests();
  const handledOpenRequestsRef = useRef(artifactOpenRequests);
  useEffect(() => {
    if (artifactOpenRequests === handledOpenRequestsRef.current) return;
    handledOpenRequestsRef.current = artifactOpenRequests;
    dock.openTab("artifacts");
  }, [artifactOpenRequests, dock]);

  // 文件标签页的「在对话中引用」用它把绝对路径塞进输入框。
  const insertIntoComposer = useCallback(
    (path: string) =>
      setCitedFiles((prev) => (prev.includes(path) ? prev : [...prev, path])),
    [],
  );

  return (
    <div className="relative flex h-screen w-full overflow-hidden">
      {desktopShell && <DesktopTitleBar />}
      <LegacyDataDialog />
      <div
        data-testid="shell-grid"
        className={cn(
          "grid w-full",
          !splitter.isResizing &&
            "transition-[grid-template-columns] duration-500",
        )}
        style={
          {
            // 四条轨道的尺寸常量以 CSS 变量的形式摆在栅格上（rem / 无单位数，
            // 与视口无关，服务端渲染安全）；DevTools 里也一眼看得见下限是多少。
            ...layout.cssVars,
            gridTemplateColumns: layout.gridTemplateColumns,
          } as React.CSSProperties
        }
      >
        {/* 侧栏：宽度由栅格给，收起就是把这条轨道收到 0。以前它是绝对定位、
            不占位，聊天列只好自己再减一遍 300px——两处算术打架正是裁切的由来。
            （收起时里面那块自己会 `display:none`，见 `history/index.tsx`；
            抽屉版侧栏是 Radix 的 portal，挂在 body 上，不受这条轨道影响。） */}
        <div
          data-testid="sidebar-column"
          className="relative h-full overflow-hidden"
        >
          <ThreadHistory />
        </div>

        <ChatColumn
          threadId={threadId}
          onDemoStarted={(id) => void _setThreadId(id)}
          threadConfig={threadConfig}
          chatHistoryOpen={chatHistoryOpen}
          setChatHistoryOpen={setChatHistoryOpen}
          onNewChat={() => {
            _setThreadId(null);
            closeArtifact();
            setArtifactContext({});
          }}
          input={input}
          setInput={setInput}
          citedFiles={citedFiles}
          setCitedFiles={setCitedFiles}
          artifactContext={artifactContext}
          dock={dock}
          runningBadgeCount={runningCount}
          runningSweepCount={runningSweepCount}
          hasUserSubmittedRef={hasUserSubmittedRef}
        />
        {/* 分隔条：拖它改坞宽 */}
        {dock.open && !layout.overlay && (
          <div
            data-testid="dock-splitter"
            className={cn(
              "group relative cursor-col-resize bg-background select-none",
              splitter.isResizing && "bg-primary/20",
            )}
            onMouseDown={splitter.onMouseDown}
          >
            <div
              className={cn(
                "bg-border absolute inset-y-0 left-1/2 w-px -translate-x-1/2 transition-colors",
                "group-hover:bg-primary/40",
                splitter.isResizing && "bg-primary",
              )}
            />
          </div>
        )}
        {/* 退让第二步：预算连收起侧栏都救不回来（或用户坚持要侧栏）时，坞不再
            与聊天分享横向空间，改成盖在上面。左边留出 `overlayLeftPx`：侧栏开
            着就让开侧栏，收起时让开折叠态那条轨——盖住它等于让用户没有任何
            入口（fe-i18n §3.1 的教训）。 */}
        <div
          data-testid="dock-column"
          className={cn(
            "relative flex flex-col overflow-hidden border-l border-line bg-background",
            layout.overlay && "absolute inset-y-0 right-0 z-30 shadow-lg",
          )}
          style={
            layout.overlay ? { left: `${layout.overlayLeftPx}px` } : undefined
          }
        >
          <WorkspaceDock
            dock={dock}
            threadId={threadId}
            workspace={threadConfig.config?.workspace ?? null}
            configLoaded={threadConfig.config != null}
            onSelectWorkspace={threadConfig.setWorkspace}
            demoMode={demoMode}
            onCreateWorkspace={threadConfig.createDemoWorkspace}
            messages={stream.messages}
            digest={digest}
            trees={trees}
            runningCount={runningCount}
            runningSweepCount={runningSweepCount}
            outstandingPlanCount={plan.outstanding}
            focusJobs={focusJobs}
            insertIntoComposer={insertIntoComposer}
          />
        </div>
      </div>
    </div>
  );
}
