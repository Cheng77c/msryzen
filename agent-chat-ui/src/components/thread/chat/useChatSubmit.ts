"use client";

import type { Checkpoint, Message } from "@langchain/langgraph-sdk";
import { useCallback, useEffect, useRef, useState } from "react";
import { toast } from "sonner";
import { v4 as uuidv4 } from "uuid";

import type { useFileUpload } from "@/hooks/use-file-upload";
import { useT } from "@/i18n";
import { apiError } from "@/lib/api-error";
import { resolveBrowserApiBase } from "@/lib/backend-url";
import { demoWorkspaceErrorMessage } from "@/lib/demo-mode";
import { isParamsReviewInterrupt } from "@/lib/params-review-interrupt";
import { withWorkbenchHint } from "@/lib/workbench-view";
import { useStreamContext } from "@/providers/Stream";
import { useThreads } from "@/providers/Thread";
import { useThreadActivity } from "@/providers/ThreadActivity";

import type { MsFileUploadPending } from "../ms-file-upload";

/** 用户在选中的节点上问问题时随消息带出去的上下文。 */
export interface HiddenContext {
  node_id: string;
  tool: string | null;
  status: string;
}

function containsPathLikeReference(text: string): boolean {
  return /[\\/]/.test(text);
}

function buildStructuredKwargs({
  doneMsFiles,
  injectUploadPrompt,
  hiddenContext,
  hasText,
  trimmedInput,
}: {
  doneMsFiles: MsFileUploadPending[];
  injectUploadPrompt: boolean;
  hiddenContext: HiddenContext | null;
  hasText: boolean;
  trimmedInput: string;
}): Record<string, unknown> | undefined {
  const extra: Record<string, unknown> = {};
  if (injectUploadPrompt) {
    extra.upload_refs = doneMsFiles.map((f) => ({
      filename: f.filename,
      rel_path: f.path,
    }));
  }
  if (hasText && hiddenContext) {
    extra.node_context = {
      node_id: hiddenContext.node_id,
      tool: hiddenContext.tool,
      status: hiddenContext.status,
    };
  }
  if (Object.keys(extra).length === 0) return undefined;
  extra.display_text = hasText ? trimmedInput : "";
  return extra;
}

type SubmitDraft = {
  doneMsFiles: MsFileUploadPending[];
  trimmedInput: string;
  hasText: boolean;
  hasBlocks: boolean;
  hasMsFiles: boolean;
  hasExplicitPathInText: boolean;
  contentBlocks: ReturnType<typeof useFileUpload>["contentBlocks"];
  hiddenContext: HiddenContext | null;
};

type PendingSubmit = {
  messageId: string;
  resolvedWorkspace?: string;
  draft: SubmitDraft;
};

function buildHumanMessage({
  messageId,
  threadId,
  content,
  doneMsFiles,
  injectUploadPrompt,
  hiddenContext,
  hasText,
  trimmedInput,
}: {
  messageId: string;
  threadId: string | null;
  content: Message["content"];
  doneMsFiles: MsFileUploadPending[];
  injectUploadPrompt: boolean;
  hiddenContext: HiddenContext | null;
  hasText: boolean;
  trimmedInput: string;
}): Message {
  const extraKwargs = buildStructuredKwargs({
    doneMsFiles,
    injectUploadPrompt,
    hiddenContext,
    hasText,
    trimmedInput,
  });
  const baseHuman: Message & { additional_kwargs?: Record<string, unknown> } = {
    id: messageId,
    type: "human",
    content,
    ...(extraKwargs ? { additional_kwargs: extraKwargs } : {}),
  };
  return withWorkbenchHint(baseHuman, threadId);
}

type StopOutcome =
  | { ok: true; shouldStopStream: true }
  | { ok: false; shouldStopStream: boolean; message: string };

async function requestThreadStop(
  threadId: string,
  runId: string | null,
): Promise<StopOutcome> {
  const base = resolveBrowserApiBase() || "/api";
  try {
    const res = await fetch(
      `${base}/threads/${encodeURIComponent(threadId)}/stop`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ run_id: runId }),
      },
    );
    if (res.ok) return { ok: true, shouldStopStream: true };
    const body = await res.json().catch(() => null);
    return {
      ok: false,
      shouldStopStream: res.status === 404 || res.status === 410,
      message: apiError(body, `HTTP ${res.status}`),
    };
  } catch (err) {
    return {
      ok: false,
      shouldStopStream: false,
      message: err instanceof Error ? err.message : String(err),
    };
  }
}

async function executeThreadStop(args: {
  targetThreadId: string;
  activeRunId: string | null;
  stream: ReturnType<typeof useStreamContext>;
  refreshFocus: (() => Promise<void>) | undefined;
  isStillCurrent: () => boolean;
  t: ReturnType<typeof useT>;
}): Promise<void> {
  const { targetThreadId, activeRunId, stream, refreshFocus, isStillCurrent, t } = args;
  const stopResult = await requestThreadStop(targetThreadId, activeRunId);
  if (!isStillCurrent()) return;
  if (!stopResult.ok) {
    toast.error(t("stream.requestFailed"), {
      description: stopResult.message,
    });
  }
  if (!stopResult.shouldStopStream) return;
  stream.stop();
  try {
    await stream.refreshHistory();
  } catch (err) {
    if (stopResult.ok && isStillCurrent()) {
      toast.error(t("stream.requestFailed"), {
        description: err instanceof Error ? err.message : String(err),
      });
    }
  }
  if (!isStillCurrent()) return;
  await refreshFocus?.();
}

/**
 * 发送 / 取消 / 重生成，外加「第一颗 token 到了没」这个 loading 闸门。
 *
 * 从旧外壳原样搬来（`index.tsx` 拆分前的 617-748），注释里的事故
 * 记录一条都不能少：`optimisticValues` 的闪烁、`stream.stop()` 留下的僵尸 run、
 * 依赖 `messages.length` 而不是数组引用以免「Maximum update depth」。
 */
export function useChatSubmit({
  threadId,
  workspaceReady,
  createWorkspace,
  workspace,
  input,
  setInput,
  contentBlocks,
  setContentBlocks,
  msFiles,
  setMsFiles,
  hiddenContext,
  setHiddenContext,
  artifactContext,
  resolvedApprovalMode,
  hasUserSubmittedRef,
}: {
  threadId: string | null;
  workspaceReady: boolean;
  /** Demo deployment only: gives the conversation its own workspace, so the first message can go out without one. */
  createWorkspace?: (() => Promise<string | void>) | null;
  /** 本对话的工作区：第一条消息发出后侧栏据此把它放进对应项目。 */
  workspace: string | null;
  input: string;
  setInput: (next: string) => void;
  contentBlocks: ReturnType<typeof useFileUpload>["contentBlocks"];
  setContentBlocks: ReturnType<typeof useFileUpload>["setContentBlocks"];
  msFiles: MsFileUploadPending[];
  setMsFiles: React.Dispatch<React.SetStateAction<MsFileUploadPending[]>>;
  hiddenContext: HiddenContext | null;
  setHiddenContext: (next: HiddenContext | null) => void;
  artifactContext: Record<string, unknown>;
  resolvedApprovalMode: "auto" | "interactive";
  hasUserSubmittedRef: React.MutableRefObject<boolean>;
}) {
  const t = useT();
  const stream = useStreamContext();
  const { surfaceThread } = useThreads();
  const { focus, refreshFocus } = useThreadActivity();
  const focusMatchesThread = !focus?.thread_id || focus.thread_id === threadId;
  const activeRunId = focusMatchesThread ? (focus?.active_run?.run_id ?? null) : null;
  const messages = stream.messages;
  const isLoading = stream.isLoading;
  const [firstTokenReceived, setFirstTokenReceived] = useState(false);
  const [lastSentId, setLastSentId] = useState<string | null>(null);
  const currentThreadIdRef = useRef(threadId);
  currentThreadIdRef.current = threadId;
  const inFlightStopRef = useRef<Set<string>>(new Set());
  const creatingWorkspaceRef = useRef<Set<string>>(new Set());
  const latestSubmitRef = useRef<
    ((e: React.FormEvent, opts?: { goalObjective?: string }, pending?: PendingSubmit) => string | null) | null
  >(null);
  const latestErrorRef = useRef(t);
  latestErrorRef.current = t;

  // Track when the first AI token arrives. Use messages.length (primitive)
  // as dependency instead of the messages array reference — the array is a
  // new object on every render from the SDK, which would fire this effect
  // on every streaming tick and contribute to "Maximum update depth".
  const prevMessageLength = useRef(0);
  useEffect(() => {
    if (messages.length !== prevMessageLength.current && messages?.length && messages[messages.length - 1].type === "ai") {
      setFirstTokenReceived(true);
    }
    prevMessageLength.current = messages.length;
  }, [messages.length]);

  /**
   * The id of the message it sent, or null when it did not send one.
   * ``goalObjective``: send this message as the goal as well — the server sets
   * it when the run starts (``configurable.goal_objective``, goal-mode §3.5).
   */
  const handleSubmit = (
    e: React.FormEvent,
    { goalObjective }: { goalObjective?: string } = {},
    pending?: PendingSubmit,
  ): string | null => {
    if (!pending) e.preventDefault();

    // Collect uploaded MS files that are ready to be referenced by the agent.
    const activeFiles = pending ? pending.draft.doneMsFiles : msFiles.filter((f) => f.status === "done" && f.path);
    const trimmedInput = pending ? pending.draft.trimmedInput : input.trim();
    const hasText = pending ? pending.draft.hasText : trimmedInput.length > 0;
    const hasBlocks = pending ? pending.draft.hasBlocks : contentBlocks.length > 0;
    const hasMsFiles = pending ? pending.draft.hasMsFiles : activeFiles.length > 0;
    const hasExplicitPathInText = pending ? pending.draft.hasExplicitPathInText : (hasText && containsPathLikeReference(trimmedInput));
    const activeBlocks = pending ? pending.draft.contentBlocks : contentBlocks;
    const activeHidden = pending ? pending.draft.hiddenContext : hiddenContext;

    if ((!hasText && !hasBlocks && !hasMsFiles) || isLoading) return null;
    // A pending approval must be approved or rejected first; the server refuses the message too.
    if (isParamsReviewInterrupt(stream.interrupt)) return null;
    if (!pending && !workspaceReady && !createWorkspace) {
      toast.error(t("chat.needWorkspace"), { description: t("chat.needWorkspaceHint") });
      return null;
    }

    const messageId = pending?.messageId ?? uuidv4();
    if (!pending && !workspaceReady && createWorkspace) {
      // Demo deployment: create this conversation's own workspace on first message
      // instead of blocking at a project picker.
      const targetThreadId = threadId;
      const lockKey = targetThreadId ?? "__no_thread__";
      if (creatingWorkspaceRef.current.has(lockKey)) return null;
      creatingWorkspaceRef.current.add(lockKey);
      const draft: SubmitDraft = {
        doneMsFiles: activeFiles, trimmedInput, hasText, hasBlocks, hasMsFiles,
        hasExplicitPathInText, contentBlocks: activeBlocks, hiddenContext: activeHidden,
      };
      void createWorkspace().then(
        (createdWorkspace) => {
          creatingWorkspaceRef.current.delete(lockKey);
          if (currentThreadIdRef.current !== targetThreadId) return;
          const resolvedWorkspace = typeof createdWorkspace === "string" && createdWorkspace ? createdWorkspace : undefined;
          latestSubmitRef.current?.(e, { goalObjective }, { messageId, resolvedWorkspace, draft });
        },
        (err: unknown) => {
          creatingWorkspaceRef.current.delete(lockKey);
          if (currentThreadIdRef.current !== targetThreadId) return;
          toast.error(latestErrorRef.current("chat.needWorkspace"), {
            description: demoWorkspaceErrorMessage(err, latestErrorRef.current),
          });
        },
      );
      return messageId;
    }

    setFirstTokenReceived(false);
    hasUserSubmittedRef.current = true;
    const context = Object.keys(artifactContext).length > 0 ? artifactContext : undefined;
    const content: unknown[] = [];
    const injectUploadPrompt = hasMsFiles && !hasExplicitPathInText;
    // If the user already typed an explicit path, do not also inject uploaded
    // file paths. Otherwise one request can be misread as two separate inputs.
    if (injectUploadPrompt) {
      for (const f of activeFiles) {
        content.push({
          type: "text",
          text: `Uploaded mass spectrometry file available on the server.\nFilename: ${f.filename}\nPath: ${f.path}\nUse this path only if it is the file the user is referring to.`,
        });
      }
    }
    if (hasText) {
      let textContent = trimmedInput;
      if (activeHidden) {
        textContent = `[context: user selected node ${activeHidden.node_id} (${activeHidden.tool ?? "unknown"}, ${activeHidden.status})]\n${trimmedInput}`;
        setHiddenContext(null);
      }
      content.push({ type: "text", text: textContent });
    }
    if (hasBlocks) content.push(...activeBlocks);

    // Design 2.3a: the graph this window shows goes with the message (additional_kwargs.window_hint).
    const humanMessage = buildHumanMessage({
      messageId, threadId, content: content as Message["content"], doneMsFiles: activeFiles,
      injectUploadPrompt, hiddenContext: activeHidden, hasText, trimmedInput,
    });
    const allMessages: Message[] = [humanMessage];
    const isFirstMessage = !threadId && messages.length === 0;
    stream.submit(
      { messages: allMessages, context, approval_mode: resolvedApprovalMode },
      {
        ...(goalObjective ? { config: { configurable: { goal_objective: goalObjective } } } : {}),
        streamMode: ["values"], streamSubgraphs: true, streamResumable: true,
        // Always apply optimistic update so the just-sent message appears
        // immediately instead of disappearing until the server's first
        // values event replays it back. Previously this was gated on
        // isFirstMessage, which caused every non-first send to flash.
        optimisticValues: (prev) => ({
          ...prev, ...(isFirstMessage && { context }), messages: [...(prev.messages ?? []), ...allMessages],
        }),
      },
    );
    // 线程 id 是预先铸好的，SDK 不会为它触发 onThreadId：第一条消息由这里让侧栏出现该对话。
    if (threadId && messages.length === 0) {
      surfaceThread(threadId, { message: humanMessage, workspace: pending?.resolvedWorkspace ?? workspace });
    }
    setInput("");
    setContentBlocks([]);
    setMsFiles([]);
    setLastSentId(messageId);
    return messageId;
  };
  latestSubmitRef.current = handleSubmit;

  // Stop the server request before stream.stop(), guarding against thread switches, re-entry, and 5xx/network failures.
  const handleCancel = useCallback(async () => {
    const targetThreadId = threadId;
    if (!targetThreadId) {
      stream.stop();
      return;
    }
    if (inFlightStopRef.current.has(targetThreadId)) return;
    inFlightStopRef.current.add(targetThreadId);
    try {
      await executeThreadStop({
        targetThreadId, activeRunId, stream, refreshFocus,
        isStillCurrent: () => currentThreadIdRef.current === targetThreadId, t,
      });
    } finally {
      inFlightStopRef.current.delete(targetThreadId);
    }
  }, [stream, threadId, activeRunId, refreshFocus, t]);

  const handleRegenerate = useCallback(
    (parentCheckpoint: Checkpoint | null | undefined) => {
      // Do this so the loading state is correct
      prevMessageLength.current = prevMessageLength.current - 1;
      setFirstTokenReceived(false);
      stream.submit(undefined, {
        checkpoint: parentCheckpoint, streamMode: ["values"], streamSubgraphs: true, streamResumable: true,
      });
    },
    [stream],
  );

  return { firstTokenReceived, handleSubmit, handleCancel, handleRegenerate, lastSentId };
}
