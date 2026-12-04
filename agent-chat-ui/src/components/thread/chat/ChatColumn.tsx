"use client";

import { ArrowDown, PanelLeftOpen, PanelRight, SquarePen } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { toast } from "sonner";
import { StickToBottom, useStickToBottomContext } from "use-stick-to-bottom";

import { Button } from "@/components/ui/button";

import { useT } from "@/i18n";
import { useFileUpload } from "@/hooks/use-file-upload";
import { abortWorkspaceUpload, uploadWorkspaceFiles } from "@/lib/workspace-upload";
import { useSkillPicker } from "@/hooks/use-skill-picker";
import type { useThreadConfig } from "@/hooks/useThreadConfig";
import { summarizeBackgroundTasks } from "@/lib/background-tasks";
import { isParamsReviewInterrupt } from "@/lib/params-review-interrupt";
import { resolveBrowserApiBase } from "@/lib/backend-url";
import { useTitleOverrideVersion } from "@/lib/session-title";
import { titleWithDigest } from "@/lib/thread-digest";
import { cn } from "@/lib/utils";
import { useStreamContext } from "@/providers/Stream";
import { useThreadRunState } from "@/providers/ThreadActivity";

import { SettingsButton } from "../../settings/SettingsSheet";
import type { MsFileUploadPending } from "../ms-file-upload";
import { HistoryTop } from "../shell/HistoryTop";
import { useMessageWindow } from "../shell/useMessageWindow";
import type { WorkspaceDockState } from "../shell/useWorkspaceDock";
import { Composer } from "./Composer";
import { DemoPresets } from "./DemoPresets";
import { DemoQueueNotice } from "./DemoQueueNotice";
import { PostStopBackgroundBanner } from "./PostStopBackgroundBanner";
import { ThreadMenu } from "./ThreadMenu";
import { ViewerHubButton } from "./ViewerHubButton";
import { FileOpenProvider } from "./file-open-context";
import { JobOpenProvider } from "./job-open-context";
import { MessageList } from "./MessageList";
import { ProjectPicker } from "./ProjectPicker";
import { WorkspaceBadge } from "../workspace-badge";
import { useDefaultProject } from "./useDefaultProject";
import { useChatSubmit, type HiddenContext } from "./useChatSubmit";

/**
 * 聊天列滚动容器的轨道。**必须**把列轨道钉成 `minmax(0, 1fr)`：不钉的话隐式
 * 轨道是 `auto`，而 `auto` 的上界是 max-content——正文那层的 `max-width` 有多
 * 宽，轨道就有多宽（Task 0 实测：坞拖到上限时容器只有 414px，轨道却被撑成
 * 860px，`scrollWidth` 892 > `clientWidth` 414，正文被裁并冒出横向滚动条）。
 * 顺带一条实测结论：光把 `max-width` 改成 `min(860px, 100%)` **没用**，
 * 百分比在固有尺寸计算里按 auto 处理，轨道反而更宽（896px）。
 */
export const CHAT_SCROLL_GRID_CLASS =
  "grid grid-cols-[minmax(0,1fr)] grid-rows-[1fr_auto]";

/** 正文容器：上限用 rem（随界面缩放一起变），并且允许被收窄到轨道宽。 */
export const CHAT_CONTENT_CLASS =
  "pt-6 pb-8 max-w-[min(47.5rem,100%)] mx-auto flex min-w-0 flex-col gap-4 w-full";

function StickyToBottomContent(props: {
  content: ReactNode;
  footer?: ReactNode;
  className?: string;
  contentClassName?: string;
  /** 空会话首页：停在顶部，使标题与输入框在首屏可见；卡片区在其下自然延伸、可滚动。 */
  pinTop?: boolean;
}) {
  const context = useStickToBottomContext();
  const wasPinned = useRef(false);
  const { pinTop } = props;
  useEffect(() => {
    if (pinTop) {
      wasPinned.current = true;
      context.stopScroll();
      if (context.scrollRef.current) context.scrollRef.current.scrollTop = 0;
    } else if (wasPinned.current) {
      wasPinned.current = false;
      void context.scrollToBottom({ animation: "instant" });
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pinTop]);
  return (
    <div
      ref={context.scrollRef}
      style={{ width: "100%", height: "100%" }}
      className={props.className}
    >
      <div
        ref={context.contentRef}
        className={props.contentClassName}
      >
        {props.content}
      </div>

      {props.footer}
    </div>
  );
}

function ScrollToBottom(props: { className?: string }) {
  const { isAtBottom, scrollToBottom } = useStickToBottomContext();
  const t = useT();

  if (isAtBottom) return null;
  return (
    <Button
      variant="outline"
      className={props.className}
      onClick={() => scrollToBottom()}
    >
      <ArrowDown className="h-4 w-4" />
      <span>{t("chat.scrollToBottom")}</span>
    </Button>
  );
}

/**
 * 聊天列：折叠态左上角的轨、粘底滚动容器、空态标题，以及消息流与输入框的组装。
 * 输入框自己的草稿状态（上传中的质谱文件、粘贴的内容块、节点上下文条）都住在
 * 这里，`input` 由外壳持有——文件标签页的「在对话中引用」要从坞那边写进来。
 */
export function ChatColumn({
  threadId,
  threadConfig,
  chatHistoryOpen,
  setChatHistoryOpen,
  onNewChat,
  onDemoStarted,
  input,
  setInput,
  citedFiles,
  setCitedFiles,
  artifactContext,
  dock,
  runningBadgeCount,
  runningSweepCount: _runningSweepCount = 0,
  hasUserSubmittedRef,
}: {
  threadId: string | null;
  threadConfig: ReturnType<typeof useThreadConfig>;
  chatHistoryOpen: boolean;
  setChatHistoryOpen: (next: (prev: boolean) => boolean) => void;
  onNewChat: () => void;
  onDemoStarted: (threadId: string) => void;
  input: string;
  setInput: React.Dispatch<React.SetStateAction<string>>;
  citedFiles: string[];
  setCitedFiles: React.Dispatch<React.SetStateAction<string[]>>;
  artifactContext: Record<string, unknown>;
  dock: WorkspaceDockState;
  runningBadgeCount: number;
  runningSweepCount?: number;
  hasUserSubmittedRef: React.MutableRefObject<boolean>;
}) {
  const t = useT();
  const stream = useStreamContext();
  const isLoading = stream.isLoading;
  const [exampleLookup, setExampleLookup] = useState<{ threadId: string | null; readOnly: boolean; demoMode: boolean } | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    const base = resolveBrowserApiBase() || "/api";
    void fetch(`${base}/demo-presets`, { signal: controller.signal })
      .then(async (response) => ({
        data: response.ok ? await response.json() : { presets: [] },
        demoHeader: response.headers?.get?.("x-studio-demo"),
      }))
      .then(({ data, demoHeader }) => {
        const readOnly = Array.isArray(data.presets) && data.presets.some(
          (preset: { kind?: string; thread_id?: string }) => preset.kind === "example" && preset.thread_id === threadId,
        );
        const demoMode = demoHeader === "1" || (demoHeader !== "0" && Array.isArray(data.presets) && data.presets.length > 0);
        if (!controller.signal.aborted) setExampleLookup({ threadId, readOnly, demoMode });
      })
      .catch(() => {
        if (!controller.signal.aborted) setExampleLookup({ threadId, readOnly: false, demoMode: false });
      });
    return () => controller.abort();
  }, [threadId]);
  const examplePending = !!threadId && exampleLookup?.threadId !== threadId;
  const readOnlyExample = !!threadId && exampleLookup?.threadId === threadId && exampleLookup.readOnly;
  const demoMode = exampleLookup?.threadId === threadId ? exampleLookup.demoMode : null;

  // 历史窗口。第一版是直通；m9-b 只换 `useMessageWindow` 的实现体，这个文件
  // 一行都不用碰（m9-1 §7.6 第 8 条）。
  const messageWindow = useMessageWindow(threadId);
  const chatStarted = messageWindow.items.length > 0 || readOnlyExample;
  useDefaultProject({
    threadId,
    chatStarted: chatStarted || examplePending,
    loaded: threadConfig.config !== null,
    workspace: threadConfig.config?.workspace ?? null,
    setWorkspace: threadConfig.setWorkspace,
    demoMode,
  });

  // `/skill-name`：输入时弹选择器，后端把点名的技能交给 agent 用一轮。
  const skillPicker = useSkillPicker({ value: input, setValue: setInput });
  const [msFiles, setMsFiles] = useState<MsFileUploadPending[]>([]);
  const activeFiles = useRef(msFiles);
  activeFiles.current = msFiles;
  useEffect(() => {
    setMsFiles([]);
    return () => {
      for (const file of activeFiles.current) {
        if (file.status === "uploading") abortWorkspaceUpload(file.id);
      }
    };
  }, [threadId]);
  const {
    contentBlocks,
    setContentBlocks,
    dropRef,
    removeBlock,
    dragOver,
    handlePaste,
  } = useFileUpload({
    onWorkspaceFiles: (files) => {
      if (readOnlyExample || examplePending) return;
      if (threadId && !threadConfig.config?.workspace) {
        toast.error(
          demoMode ? t("composer.uploadNeedsDemoWorkspace") : t("composer.uploadNeedsWorkspace"),
        );
        return;
      }
      uploadWorkspaceFiles(files, {
        threadId, demoMode: demoMode !== false, setFiles: setMsFiles,
        limitMessage: t("composer.uploadLimit"),
        sessionMessage: t("composer.uploadNeedsSession"),
      });
    },
  });
  const [hiddenContext, setHiddenContext] = useState<HiddenContext | null>(
    null,
  );

  // 节点上下文条按线程作用，换线程就清。
  useEffect(() => setHiddenContext(null), [threadId]);

  // 工具审批中断做成输入框上方的浮层（Claude 那样），不混进消息流。
  const approvalInterrupt = isParamsReviewInterrupt(stream.interrupt)
    ? stream.interrupt
    : null;

  // 审批模式：草稿（建线程前）→ 乐观 → 已持久化 → 服务端 → "auto"
  const resolvedApprovalMode =
    stream.draftApprovalMode ??
    stream.optimisticApprovalMode ??
    stream.persistedApprovalMode ??
    stream.values?.approval_mode ??
    "auto";

  const latestWorkspaceRef = useRef(threadConfig.config?.workspace ?? null);
  latestWorkspaceRef.current = threadConfig.config?.workspace ?? null;
  const workspaceWaitersRef = useRef<Array<() => void>>([]);
  useEffect(() => {
    if (!latestWorkspaceRef.current || workspaceWaitersRef.current.length === 0) return;
    workspaceWaitersRef.current.splice(0).forEach((wake) => wake());
  }, [threadConfig.config?.workspace]);
  useEffect(() => {
    const waiters = workspaceWaitersRef.current;
    return () => {
      waiters.splice(0).forEach((wake) => wake());
    };
  }, [threadId]);
  const createDemoWorkspace = useMemo(() => {
    const fn = threadConfig.createDemoWorkspace;
    if (!demoMode || !fn) return null;
    return async (): Promise<string | void> => {
      await fn();
      if (latestWorkspaceRef.current) return latestWorkspaceRef.current;
      await new Promise<void>((resolve) => {
        let done = false;
        const finish = () => {
          if (done) return;
          done = true;
          resolve();
        };
        workspaceWaitersRef.current.push(finish);
        setTimeout(finish, 50);
      });
      return latestWorkspaceRef.current ?? undefined;
    };
  }, [demoMode, threadConfig.createDemoWorkspace]);

  const { firstTokenReceived, handleSubmit, handleCancel, handleRegenerate, lastSentId } =
    useChatSubmit({
      threadId,
      workspaceReady: threadConfig.isReady,
      createWorkspace: createDemoWorkspace,
      workspace: threadConfig.config?.workspace ?? null,
      // 引用的文件路径排在正文前面一起发出；发送后两者一并清空
      input: [...citedFiles, input].join(" "),
      setInput: (next: string) => {
        setInput(next);
        if (next === "") setCitedFiles([]);
      },
      contentBlocks,
      setContentBlocks,
      msFiles,
      setMsFiles,
      hiddenContext,
      setHiddenContext,
      artifactContext,
      resolvedApprovalMode,
      hasUserSubmittedRef,
    });

  const { exit, jobs: focusJobs } = useThreadRunState();
  const backgroundSummary = useMemo(
    () => summarizeBackgroundTasks(focusJobs),
    [focusJobs],
  );
  const activeFocusJobs = focusJobs.filter(
    (j) => j.state === "QUEUED" || j.state === "RUNNING",
  );
  const headerRunningCount = readOnlyExample ? 0 : activeFocusJobs.length;
  const turnStopped = !!threadId && exit === "stopped";

  // 串流报错只弹一次 toast：同一条 message 重复到达就跳过。
  const lastError = useRef<string | undefined>(undefined);
  useEffect(() => {
    if (!stream.error) {
      lastError.current = undefined;
      return;
    }
    try {
      const err = stream.error;
      let message: string | undefined;
      if (err instanceof Error) {
        message = err.message;
      } else if (typeof err === "object" && err !== null && "message" in err) {
        message = String((err as { message?: unknown }).message ?? "");
      }
      if (!message || lastError.current === message) {
        // Message has already been logged. do not modify ref, return early.
        return;
      }

      // Message is defined, and it has not been logged yet. Save it, and send the error
      lastError.current = message;
      toast.error(t("chat.errorToast"), {
        description: (
          <p>
            <strong>{t("chat.errorLabel")}</strong> <code>{message}</code>
          </p>
        ),
        richColors: true,
        closeButton: true,
      });
    } catch {
      // no-op
    }
  }, [stream.error, t]);

  // 消息里的文件 chip：相对名按工作区补全成绝对路径，再打开右栏「文件」标签定位
  const workspace = threadConfig.config?.workspace ?? null;
  const openFile = useCallback(
    (name: string) => {
      const absolute = /^(?:[\\/]|[A-Za-z]:[\\/])/.test(name);
      const path =
        absolute || !workspace
          ? name
          : `${workspace.replace(/[\\/]+$/, "")}/${name}`;
      dock.openTab("files", { path });
    },
    [dock, workspace],
  );
  const openJob = useCallback((job: string) => dock.openTab("jobs", { job }), [dock]);

  // 摘要开着时消息只是尾部窗口，取不到第一条 human，标题以摘要为准。
  useTitleOverrideVersion(); // 改名 / 重新生成后重画
  const conversationTitle = titleWithDigest(stream.threadDigest ?? null, stream.messages, threadId);

  return (
    // 宽度由外壳的栅格给（`useShellLayout`）。这里曾经自己 `marginLeft: 300` +
    // `calc(100% - 300px)` 再减一遍侧栏，与栅格各算各的——坞拖到上限时聊天列
    // 被这两份算术压到 414px，正文裁切就是这么来的。
    <div
      data-testid="chat-column"
      className={cn(
        "relative flex min-w-0 flex-col overflow-hidden bg-background",
        !chatStarted && "grid-rows-[1fr]",
      )}
    >
      {/* 对话头（48px，设计稿 §12）：折叠态左侧是「展开侧栏」「新建对话」，其后是大号的模型下拉
          （取代对话标题；标题仍以 sr-only 的 h1 保留）与运行中标签；
          右侧「更多」（清理历史）、折叠态的「设置」、工作区面板开关。融合标题栏下它的
          上半截落在拖拽带里：空白处可拖窗口，按钮由全局规则设为 no-drag；坞收起时
          右侧按 `--titlebar-inset` 让开系统窗口按钮。 */}
      <header
        data-testid="chat-header"
        className="flex h-12 shrink-0 items-center gap-1 pl-3.5"
        style={{
          paddingRight: dock.open
            ? "1rem"
            : "max(1rem, var(--titlebar-inset, 0px))",
        }}
      >
        {!chatHistoryOpen && (
          <>
            <Button
              className="size-8"
              variant="ghost"
              size="icon"
              onClick={() => setChatHistoryOpen((p) => !p)}
              aria-label={t("chat.openSidebar")}
              title={t("chat.openSidebar")}
            >
              <PanelLeftOpen className="size-4 text-fg-muted" />
            </Button>
            <Button
              className="size-8"
              variant="ghost"
              size="icon"
              onClick={onNewChat}
              aria-label={t("chat.newChat")}
              title={t("chat.newChat")}
            >
              <SquarePen className="size-4 text-fg-muted" />
            </Button>
          </>
        )}
        <h1
          data-testid="chat-title"
          className="sr-only"
        >
          {conversationTitle || t("chat.untitled")}
        </h1>
        {headerRunningCount > 0 && (
          <button
            type="button"
            data-testid="running-tag"
            onClick={() => dock.openTab("jobs")}
            title={t("chat.runningTagTitle")}
            className="ml-1 flex shrink-0 items-center gap-1.5 rounded-full border border-line px-2.5 py-0.5 text-xs text-fg-muted transition-colors outline-none hover:bg-hover focus-visible:ring-2 focus-visible:ring-ring"
          >
            <span
              aria-hidden
              className="size-1.5 rounded-full bg-success motion-safe:animate-pulse"
            />
            {t("chat.runningTag", { n: headerRunningCount })}
          </button>
        )}
        <div className="ml-auto flex items-center gap-0.5">
          <ViewerHubButton />
          {!readOnlyExample && <ThreadMenu threadId={threadId} />}
          {!chatHistoryOpen && <SettingsButton />}
          {!dock.open && (
            <Button
              className="size-8"
              variant="ghost"
              size="icon"
              data-testid="dock-toggle"
              onClick={() => dock.openTab(dock.activeId)}
              aria-label={t("dock.open")}
              title={t("dock.open")}
            >
              <PanelRight className="size-4 text-fg-muted" />
            </Button>
          )}
        </div>
      </header>
      {readOnlyExample && (
        <div role="status" className="border-b border-line px-6 py-2 text-sm text-fg-muted">
          {t("demo.readOnly")}
        </div>
      )}
      {!readOnlyExample && (
        <PostStopBackgroundBanner
          isLoading={isLoading}
          stopped={turnStopped}
          summary={backgroundSummary}
          onOpenWorkbench={() => dock.openTab("workbench")}
          onOpenResearch={() => dock.openTab("research")}
        />
      )}

      <StickToBottom className="relative flex-1 overflow-hidden">
        <StickyToBottomContent
          pinTop={!chatStarted}
          className={cn(
            "absolute inset-0 overflow-y-scroll px-6 [&::-webkit-scrollbar]:w-1.5 [&::-webkit-scrollbar-thumb]:rounded-full [&::-webkit-scrollbar-thumb]:bg-line-strong [&::-webkit-scrollbar-track]:bg-transparent",
            !chatStarted && "flex flex-col items-stretch",
            chatStarted && CHAT_SCROLL_GRID_CLASS,
            // The collapsed rail floats over the column's left edge; with the
            // dock open the column is narrow and the text ran under its icons.
            !chatHistoryOpen && "pl-14",
          )}
          contentClassName={cn(
            CHAT_CONTENT_CLASS,
            // 首页：这一格当上方留白，高度按列高的比例减去「标题 + 项目 + 空输入框」的半高，
            // 让整块的重心落在窗口约 47% 处。只依赖列高、不依赖内容高度——输入框变高时
            // 标题不动，整块以标题为锚向下生长。
            !chatStarted && "h-[calc(45%-6.5rem)] min-h-6 shrink-0 pt-0 pb-0",
          )}
          content={
            <>
            <FileOpenProvider value={openFile}>
              <JobOpenProvider value={openJob}>
                <HistoryTop window={messageWindow} />
                <MessageList
                  items={messageWindow.items}
                  isLoading={isLoading}
                  firstTokenReceived={firstTokenReceived}
                  handleRegenerate={handleRegenerate}
                  readOnly={readOnlyExample || examplePending}
                />
              </JobOpenProvider>
            </FileOpenProvider>
            </>
          }
          footer={
            <div className={cn("flex flex-col items-center gap-6 bg-background", chatStarted ? "sticky bottom-0" : "pb-8")}>
              {!chatStarted && (
                <div
                  data-testid="empty-state"
                  className="flex flex-col items-center gap-3 pb-2 text-center"
                >
                  <h2
                    data-testid="empty-title"
                    className="text-[28px] leading-tight font-medium tracking-tight text-foreground"
                  >
                    {t("chat.emptyTitle")}
                  </h2>
                </div>
              )}

              <DemoQueueNotice threadId={threadId} isLoading={isLoading} />

              <ScrollToBottom className="animate-in fade-in-0 zoom-in-95 absolute bottom-full left-1/2 mb-4 -translate-x-1/2" />

              {!readOnlyExample && !examplePending && <Composer
                threadId={threadId}
                demoMode={demoMode}
                threadConfig={threadConfig}
                chatStarted={chatStarted}
                input={input}
                setInput={setInput}
                citedFiles={citedFiles}
                removeCited={(path) =>
                  setCitedFiles((prev) => prev.filter((p) => p !== path))
                }
                skillPicker={skillPicker}
                contentBlocks={contentBlocks}
                removeBlock={removeBlock}
                dropRef={dropRef}
                dragOver={dragOver}
                handlePaste={handlePaste}
                msFiles={msFiles}
                setMsFiles={setMsFiles}
                hiddenContext={hiddenContext}
                setHiddenContext={setHiddenContext}
                approvalInterrupt={approvalInterrupt}
                isInteractiveMode={resolvedApprovalMode === "interactive"}
                dock={dock}
                runningBadgeCount={runningBadgeCount}
                handleSubmit={handleSubmit}
                handleCancel={handleCancel}
                lastSentId={lastSentId}
              />}
              {/* Project selector before first message; greyed locked workspace badge afterwards (L4 9.5) */}
              {!readOnlyExample && threadId && !chatStarted && (
                <div className="-mt-4 flex w-full max-w-[47.5rem] justify-start px-2">
                  <ProjectPicker
                    workspace={threadConfig.config?.workspace ?? null}
                    onSelect={threadConfig.setWorkspace}
                    demoMode={demoMode}
                    onCreateWorkspace={threadConfig.createDemoWorkspace}
                  />
                </div>
              )}
              {!readOnlyExample && threadId && chatStarted && workspace && (
                <div className="-mt-4 flex w-full max-w-[47.5rem] justify-start px-2">
                  <WorkspaceBadge
                    workspace={workspace}
                    onSelect={threadConfig.setWorkspace}
                    lockChange
                    demoMode={demoMode}
                    onCreateWorkspace={threadConfig.createDemoWorkspace}
                  />
                </div>
              )}
              {!readOnlyExample && <p className="-mt-3 pb-3 text-center text-xs text-fg-subtle">
                {t("composer.disclaimer")}
              </p>}
              {!chatStarted && <DemoPresets onStarted={onDemoStarted} />}
            </div>
          }
        />
      </StickToBottom>
    </div>
  );
}
