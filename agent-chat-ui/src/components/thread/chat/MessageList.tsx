"use client";

import { useMemo } from "react";
import type { Checkpoint, Message } from "@langchain/langgraph-sdk";
import { parseAsBoolean, useQueryState } from "nuqs";

import { readSystemEvent } from "@/lib/background-tasks";
import { isHiddenMessage } from "@/lib/message-visibility";
import { isParamsReviewInterrupt } from "@/lib/params-review-interrupt";
import { useStreamContext } from "@/providers/Stream";

import {
  ActivitySegment,
  activityReasoning,
  activityRuns,
  segmentActivity,
  type ListItem,
} from "../messages/activity-segment";
import { AssistantMessage, AssistantMessageLoading } from "../messages/ai";
import { attachArtifactsToFollowingAssistant } from "../messages/artifacts/artifact-message-flow";
import { HumanMessage } from "../messages/human";
import { WakeDivider, wakeNoticeOf } from "../messages/wake-divider";
import { buildThreadDerived } from "../messages/thread-derived";

/** 最后一条是正在逐字出现的 AI 文字：这时文字本身就是动效，不再叠思考点。
 *  其余情况（等模型想下一步、工具在跑、只有工具调用）都要显示思考点，免得像卡死。 */
function isStreamingText(m: Message | undefined): boolean {
  if (!m || m.type !== "ai") return false;
  if ((m as { tool_calls?: unknown[] }).tool_calls?.length) return false;
  // 思考文字正在流：思考气泡自己带「思考中」动效，不再叠一个。
  const rc = (m as { additional_kwargs?: { reasoning_content?: unknown } }).additional_kwargs?.reasoning_content;
  if (typeof rc === "string" && rc.trim().length > 0) return true;
  const c = m.content;
  if (typeof c === "string") return c.trim().length > 0;
  return Array.isArray(c) && c.some((b) => typeof b === "object" && b !== null && "text" in b && String((b as { text: unknown }).text).trim().length > 0);
}

function isModelError(m: Message): boolean {
  const meta = (m as { response_metadata?: Record<string, unknown> }).response_metadata;
  return m.type === "ai" && Boolean(meta?.llm_error);
}

/** 目标模式会自己重试失败的回合：限流一小时，cai2019 BU 线程里连着出现了 7 条
 *  一模一样的「模型服务当前请求过多」。连续的同一条模型报错只画第一条（后端
 *  f95be1ff 起新报错已用隐藏 id 落库，这里兜住之前存下的线程）；之后已有正常
 *  回复的报错（重试已恢复）一条都不画。 */
export function dropRepeatedModelErrors(messages: Message[]): Message[] {
  let lastReply = -1;
  messages.forEach((m, i) => {
    if (m.type === "ai" && !isModelError(m)) lastReply = i;
  });
  return messages.filter((m, i) => {
    if (!isModelError(m)) return true;
    if (i < lastReply) return false;
    if (i === 0) return true;
    const prev = messages[i - 1];
    return !(isModelError(prev) && prev.content === m.content);
  });
}

/**
 * 消息流。单层扁平列表：每条消息都裹了 React.memo，串流时只有最后一条（引用
 * 随 token 变化）重渲染，旧消息保持同一引用直接跳过。用一个父容器还避免了消息
 * 在发送 / 编辑时在两个容器之间搬家造成的卸载—重挂闪烁。
 */
export function MessageList({
  items,
  isLoading,
  firstTokenReceived,
  handleRegenerate,
  readOnly = false,
}: {
  items: Message[];
  isLoading: boolean;
  firstTokenReceived: boolean;
  handleRegenerate: (parentCheckpoint: Checkpoint | null | undefined) => void;
  readOnly?: boolean;
}) {
  const stream = useStreamContext();

  const visible = dropRepeatedModelErrors(
    items.filter((m) =>
      readSystemEvent(m) !== null ? wakeNoticeOf(m) !== null : !isHiddenMessage(m),
    ),
  );
  const presented = attachArtifactsToFollowingAssistant(visible);
  const presentedLastIdx = presented.length - 1;
  const [hideToolCalls] = useQueryState(
    "hideToolCalls",
    parseAsBoolean.withDefault(false),
  );

  // 连续的执行过程折成活动段（`messages/activity-segment.tsx`）。隐藏工具调用时
  // 那些消息本来就不画，不必分段。挂了自定义组件的消息留在原处单独画。
  const customUiIds = useMemo(
    () =>
      new Set(
        (stream.values.ui ?? [])
          .map((ui) => ui.metadata?.message_id)
          .filter((id): id is string => typeof id === "string"),
      ),
    [stream.values.ui],
  );
  const listItems = useMemo<ListItem[]>(
    () =>
      hideToolCalls
        ? presented.map((entry, index) => ({ kind: "message" as const, entry, index }))
        : segmentActivity(presented, { excludeCustomUi: customUiIds }),
    [presented, hideToolCalls, customUiIds],
  );
  // 窗口内一次扫完：tool_call_id 索引、最后一条消息等都从这里下传，
  // `AssistantMessage` 不再各自扫 `stream.messages`。
  const derived = useMemo(
    () => buildThreadDerived(items, stream.messages),
    [items, stream.messages],
  );
  const { toolResults, hasNoAIOrToolMessages } = derived;
  const awaitingApprovalTools = isParamsReviewInterrupt(stream.interrupt)
    ? (stream.interrupt.value?.tool_names ?? [])
    : [];

  return (
    <>
      {listItems.map((item) => {
        if (item.kind === "activity") {
          return (
            <ActivitySegment
              key={item.key}
              runs={activityRuns(item.entries, toolResults, awaitingApprovalTools, isLoading)}
              reasoning={activityReasoning(item.entries)}
            />
          );
        }
        const { entry, index } = item;
        const { message, trailingArtifacts } = entry;
        const key = message.id || `${message.type}-${index}`;
        // 只有最后一条带实时 loading 态，其余一律 false 以便保持 memo。
        const msgIsLoading = index === presentedLastIdx && isLoading;
        const wake = wakeNoticeOf(message);
        if (wake) return <WakeDivider key={key} notice={wake} />;
        return message.type === "human" ? (
          <HumanMessage
            key={key}
            message={message}
            isLoading={msgIsLoading}
            readOnly={readOnly}
          />
        ) : (
          <AssistantMessage
            key={key}
            message={message}
            isLoading={msgIsLoading}
            handleRegenerate={handleRegenerate}
            readOnly={readOnly}
            trailingArtifacts={trailingArtifacts}
            callsInSegment={item.callsInSegment}
            derived={derived}
          />
        );
      })}
      {/* 没有任何 AI / 工具消息却有中断时的特殊渲染：没有消息可挂，只能单独画。 */}
      {hasNoAIOrToolMessages && !!stream.interrupt && (
        <AssistantMessage
          key="interrupt-msg"
          message={undefined}
          isLoading={isLoading}
          handleRegenerate={handleRegenerate}
          readOnly={readOnly}
          derived={derived}
        />
      )}
      {isLoading && (!firstTokenReceived || !isStreamingText(presented[presentedLastIdx]?.message)) && (
        <AssistantMessageLoading key="thinking" />
      )}
    </>
  );
}
