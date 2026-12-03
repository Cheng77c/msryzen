import { parsePartialJson } from "@langchain/core/output_parsers";
import { Square } from "lucide-react";
import { memo, useEffect, useState, type ComponentProps } from "react";
import { useT } from "@/i18n";
import { useStreamContext } from "@/providers/Stream";
import {
  AIMessage,
  Checkpoint,
  Message,
  ToolMessage,
} from "@langchain/langgraph-sdk";
import { getContentString, getReasoningText, stripLeadingThinking } from "../utils";
import type { ThreadDerived } from "./thread-derived";
import { BranchSwitcher, CommandBar } from "./shared";
import { MarkdownText } from "../markdown-text";
import { LoadExternalComponent } from "@langchain/langgraph-sdk/react-ui";
import { cn } from "@/lib/utils";
import { getUiBlock, shouldHideToolResult, ToolCalls, ToolResult } from "./tool-calls";
import { getArtifactDescriptor } from "./artifacts/lib/collect-artifacts";
import { MessageContentComplex } from "@langchain/core/messages";
import { Fragment } from "react/jsx-runtime";
import { isAgentInboxInterruptSchema } from "@/lib/agent-inbox-interrupt";
import { isParamsReviewInterrupt } from "@/lib/params-review-interrupt";
import { ThreadView } from "../agent-inbox";
import { useQueryState, parseAsBoolean } from "nuqs";
import { GenericInterruptView } from "./generic-interrupt";
import { useArtifact } from "../artifact";
import { ReasoningBubble } from "./reasoning-bubble";
import {
  ArtifactCard,
  type ArtifactDescriptor,
} from "./artifacts/ArtifactCard";

function CustomComponent({
  message,
  thread,
}: {
  message: Message;
  thread: ReturnType<typeof useStreamContext>;
}) {
  const artifact = useArtifact();
  const { values } = useStreamContext();
  const customComponents = values.ui?.filter(
    (ui) => ui.metadata?.message_id === message.id,
  );

  if (!customComponents?.length) return null;
  return (
    <Fragment key={message.id}>
      {customComponents.map((customComponent) => (
        <LoadExternalComponent
          key={customComponent.id}
          stream={
            thread as unknown as ComponentProps<typeof LoadExternalComponent>["stream"]
          }
          message={customComponent}
          meta={{ ui: customComponent, artifact }}
        />
      ))}
    </Fragment>
  );
}

function parseAnthropicStreamedToolCalls(
  content: MessageContentComplex[],
): AIMessage["tool_calls"] {
  const toolCallContents = content.filter((c) => c.type === "tool_use" && c.id);

  return toolCallContents.map((tc) => {
    const toolCall = tc as Record<string, any>;
    let json: Record<string, any> = {};
    if (toolCall?.input) {
      try {
        json = parsePartialJson(toolCall.input) ?? {};
      } catch {
        // Pass
      }
    }
    return {
      name: toolCall.name ?? "",
      id: toolCall.id ?? "",
      args: json,
      type: "tool_call",
    };
  });
}

interface InterruptProps {
  interrupt?: unknown;
  isLastMessage: boolean;
  hasNoAIOrToolMessages: boolean;
}

function Interrupt({
  interrupt,
  isLastMessage,
  hasNoAIOrToolMessages,
}: InterruptProps) {
  const fallbackValue = Array.isArray(interrupt)
    ? (interrupt as Record<string, any>[])
    : (((interrupt as { value?: unknown } | undefined)?.value ??
        interrupt) as Record<string, any>);

  // The LangGraph SDK returns a synthetic {when: "breakpoint"} sentinel (with no
  // .value property) when __interrupt__ is an empty array in the stream values.
  // This happens after a normal graph run that previously had an interrupted run —
  // it is NOT a real interrupt and must not trigger any interrupt UI.
  const isSyntheticBreakpoint =
    !Array.isArray(interrupt) &&
    interrupt != null &&
    typeof interrupt === "object" &&
    !("value" in interrupt);

  if (isSyntheticBreakpoint) return null;

  return (
    <>
      {isAgentInboxInterruptSchema(interrupt) &&
        (isLastMessage || hasNoAIOrToolMessages) && (
          <ThreadView interrupt={interrupt} />
        )}
      {/* params-review approvals render in the composer popover (see Thread footer),
          not inline — so the interrupt is intentionally skipped here. */}
      {interrupt &&
      !isAgentInboxInterruptSchema(interrupt) &&
      !isParamsReviewInterrupt(interrupt) &&
      (isLastMessage || hasNoAIOrToolMessages) ? (
        <GenericInterruptView interrupt={fallbackValue} />
      ) : null}
    </>
  );
}

function isStoppedPartialMessage(message: Message | undefined): boolean {
  if (!message || message.type !== "ai") return false;
  const meta = (message as { response_metadata?: unknown }).response_metadata;
  return (
    typeof meta === "object" &&
    meta !== null &&
    (meta as { stopped_partial?: unknown }).stopped_partial === true
  );
}

function AssistantReplyBody({
  displayContent,
  isStreaming,
  stoppedPartial,
}: {
  displayContent: string;
  isStreaming: boolean;
  stoppedPartial: boolean;
}) {
  const t = useT();
  if (displayContent.length === 0 && !stoppedPartial) return null;
  return (
    <div className="py-1">
      {displayContent.length > 0 && (
        <MarkdownText isStreaming={isStreaming}>
          {displayContent}
        </MarkdownText>
      )}
      {stoppedPartial && (
        <span
          data-testid="stopped-partial-badge"
          className="mt-1 inline-flex items-center gap-1 text-xs text-fg-subtle"
        >
          <Square className="size-3 shrink-0" aria-hidden />
          <span>{t("toolRow.status.stopped")}</span>
        </span>
      )}
    </div>
  );
}

function AssistantMessageImpl({
  message,
  isLoading,
  handleRegenerate,
  readOnly = false,
  trailingArtifacts = [],
  callsInSegment = false,
  derived,
}: {
  message: Message | undefined;
  isLoading: boolean;
  handleRegenerate: (parentCheckpoint: Checkpoint | null | undefined) => void;
  readOnly?: boolean;
  trailingArtifacts?: ArtifactDescriptor[];
  /** 调用行已并进后面的活动段（`messages/activity-segment.tsx`），这里只画正文。 */
  callsInSegment?: boolean;
  /** 窗口内一次算好的线程级派生量（`messages/thread-derived.ts`）。 */
  derived: ThreadDerived;
}) {
  const content = message?.content ?? [];
  const contentString = stripLeadingThinking(getContentString(content), isLoading);
  const [hideToolCalls] = useQueryState(
    "hideToolCalls",
    parseAsBoolean.withDefault(false),
  );

  const thread = useStreamContext();
  const {
    toolResults,
    callIds,
    lastMessageId,
    lastAiMessageId,
    hasNoAIOrToolMessages,
  } = derived;
  const isLastMessage = lastMessageId === message?.id;
  const isLastAiMessage = message?.id === lastAiMessageId;
  const meta = message ? thread.getMessagesMetadata(message) : undefined;
  const threadInterrupt = thread.interrupt;

  // 工具行要显示的结果与状态都不在这条 AI 消息里：结果是线程里另外的 tool 消息
  // （`derived.toolResults`），待批准来自当前中断。在调用点算好传下去，
  // `ToolCalls` 因此保持纯函数。
  const awaitingApprovalTools = isParamsReviewInterrupt(threadInterrupt)
    ? (threadInterrupt.value?.tool_names ?? [])
    : [];

  // 这条结果对应的调用是否已经在某条 AI 消息的工具行里显示着。是就不再单独渲染
  // 一遍，免得同一份内容出现两次；产物结果不受影响（仍渲染成卡片）。
  const callShownInline =
    !hideToolCalls &&
    message?.type === "tool" &&
    !!(message as ToolMessage).tool_call_id &&
    callIds.has((message as ToolMessage).tool_call_id);

  const parentCheckpoint = meta?.firstSeenState?.parent_checkpoint;
  const anthropicStreamedToolCalls = Array.isArray(content)
    ? parseAnthropicStreamedToolCalls(content)
    : undefined;

  const hasToolCalls =
    message &&
    "tool_calls" in message &&
    message.tool_calls &&
    message.tool_calls.length > 0;
  const toolCallsHaveContents =
    hasToolCalls &&
    message.tool_calls?.some(
      (tc) => tc.args && Object.keys(tc.args).length > 0,
    );
  const hasAnthropicToolCalls = !!anthropicStreamedToolCalls?.length;
  const isToolResult = message?.type === "tool";
  const reasoning = getReasoningText(message);
  const hasReasoning = reasoning.length > 0;

  if (
    isToolResult &&
    shouldHideToolResult(message as ToolMessage, hideToolCalls)
  ) {
    return null;
  }

  // 结果已并进调用行、自己又没有产物或组件要画时，连外层也不留：否则空外层在
  // 列表的 gap 里再占一格，每次调用之间凭空多出一大段空白。中断仍要画。
  if (
    isToolResult &&
    callShownInline &&
    !(isLastMessage && threadInterrupt) &&
    getArtifactDescriptor(message as ToolMessage) == null &&
    getUiBlock(message as ToolMessage) == null
  ) {
    return null;
  }

  // When hiding tool calls, hide AI messages that ONLY carry tool_calls
  // with no meaningful text content. If the message has real text alongside
  // tool calls, keep the text visible — only the tool call UI is suppressed
  // (handled further down via the `!hideToolCalls` guard).
  const isAiToolCallOnly =
    message?.type === "ai" &&
    (!contentString || contentString.trim() === "") &&
    (hasToolCalls || hasAnthropicToolCalls);

  if (isAiToolCallOnly && hideToolCalls && !threadInterrupt) {
    return null;
  }

  // When hiding tool calls, strip trailing "preamble" lines that introduce
  // a tool invocation (e.g. "现在我将为这个节点添加分析注释："). These lines
  // end with `:` or `：` and make no sense without the tool call UI.
  let displayContent = contentString;
  if (
    hideToolCalls &&
    (hasToolCalls || hasAnthropicToolCalls) &&
    contentString
  ) {
    displayContent = contentString.replace(/\n[^\n]*[:：]\s*$/, "").trimEnd();
    // If stripping leaves nothing, hide the entire message.
    if (!displayContent && !threadInterrupt) {
      return null;
    }
  }

  return (
    <div className="group mr-auto flex w-full min-w-0 items-start gap-2">
      <div className="flex w-full min-w-0 flex-col gap-2">
        {isToolResult ? (
          <>
            <ToolResult
              message={message}
              callShownInline={callShownInline}
            />
            <Interrupt
              interrupt={threadInterrupt}
              isLastMessage={isLastMessage}
              hasNoAIOrToolMessages={hasNoAIOrToolMessages}
            />
          </>
        ) : (
          <>
            {hasReasoning && (
              <ReasoningBubble
                reasoning={reasoning}
                isStreaming={
                  isLoading && isLastAiMessage && displayContent.length === 0
                }
              />
            )}
            <AssistantReplyBody
              displayContent={displayContent}
              isStreaming={isLoading && isLastAiMessage}
              stoppedPartial={isStoppedPartialMessage(message)}
            />

            {trailingArtifacts.length > 0 && (
              <div className="mt-1 flex w-full flex-col gap-3">
                {trailingArtifacts.map((artifact) => (
                  <ArtifactCard
                    key={`${artifact.artifact_id}:${artifact.version}`}
                    artifact={artifact}
                  />
                ))}
              </div>
            )}

            {!hideToolCalls && !callsInSegment && (
              <>
                {(hasToolCalls && toolCallsHaveContents && (
                  <ToolCalls
                    toolCalls={message.tool_calls}
                    results={toolResults}
                    awaitingApprovalTools={awaitingApprovalTools}
                    turnActive={thread.isLoading ?? isLoading}
                  />
                )) ||
                  (hasAnthropicToolCalls && (
                    <ToolCalls
                      toolCalls={anthropicStreamedToolCalls}
                      results={toolResults}
                      awaitingApprovalTools={awaitingApprovalTools}
                      turnActive={thread.isLoading ?? isLoading}
                    />
                  )) ||
                  (hasToolCalls && (
                    <ToolCalls
                      toolCalls={message.tool_calls}
                      results={toolResults}
                      awaitingApprovalTools={awaitingApprovalTools}
                      turnActive={thread.isLoading ?? isLoading}
                    />
                  ))}
              </>
            )}

            {message && (
              <CustomComponent
                message={message}
                thread={thread}
              />
            )}
            <Interrupt
              interrupt={threadInterrupt}
              isLastMessage={isLastMessage}
              hasNoAIOrToolMessages={hasNoAIOrToolMessages}
            />
            {isLastAiMessage && !isLoading && (displayContent.length > 0 || hasToolCalls || hasAnthropicToolCalls) && (
              <div
                className={cn(
                  "mr-auto flex items-center gap-2 transition-opacity",
                  "opacity-0 group-focus-within:opacity-100 group-hover:opacity-100",
                )}
              >
                <BranchSwitcher
                  branch={meta?.branch}
                  branchOptions={meta?.branchOptions}
                  onSelect={(branch) => thread.setBranch(branch)}
                  isLoading={isLoading}
                />
                <CommandBar
                  content={contentString}
                  isLoading={isLoading}
                  isAiMessage={true}
                  handleRegenerate={readOnly ? undefined : () => handleRegenerate(parentCheckpoint)}
                />
              </div>
            )}
          </>
        )}
      </div>
    </div>
  );
}

// Shallow-memoized: during streaming only the LAST assistant message gets a
// new `message` reference, so older messages skip re-render entirely. Also
// prevents unmount/remount when the parent list shape changes on send/edit.
export const AssistantMessage = memo(AssistantMessageImpl);

export function AssistantMessageLoading() {
  const t = useT();
  const [seconds, setSeconds] = useState(0);
  useEffect(() => {
    const begin = Date.now();
    const id = setInterval(() => setSeconds(Math.floor((Date.now() - begin) / 1000)), 1000);
    return () => clearInterval(id);
  }, []);
  return (
    <div role="status" aria-live="polite" className="mr-auto flex items-center gap-2 py-1 text-[15px] leading-[1.6]">
      <span className="thinking-shimmer font-sans">{t("message.thinking")}</span>
      {seconds >= 3 && <span className="text-xs tabular-nums text-fg-subtle">{seconds}s</span>}
    </div>
  );
}
