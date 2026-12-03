import type { AIMessage, Message, ToolMessage } from "@langchain/langgraph-sdk";

/**
 * 渲染消息流时每条消息都要用到的线程级派生量。由 MessageList 在窗口内 `items`
 * 上一次性算好、经 props 下传——以前 `AssistantMessage` 每条各自读
 * `stream.messages` 重建一遍，渲染 N 条就是 N 次全量扫描。
 */
export interface ThreadDerived {
  /** tool_call_id → 结果消息。 */
  toolResults: Record<string, ToolMessage>;
  /** 出现在某条 AI 消息 tool_calls 里的调用 id。 */
  callIds: ReadonlySet<string>;
  /** 最后一条消息的 id。 */
  lastMessageId: string | undefined;
  /** 最后一条 AI 消息的 id。 */
  lastAiMessageId: string | null | undefined;
  hasNoAIOrToolMessages: boolean;
}

/**
 * @param items 窗口内的消息（正序）。调用与结果相邻，结果一定在窗口内；唯一的
 *   例外是窗口起点恰好切在调用与结果之间——此时开头的结果找不到自己的调用，
 *   才回头扫一次 `full`（尾部化之后 `full` 本身就是尾部，这一步随之为空操作）。
 */
export function buildThreadDerived(items: Message[], full: Message[]): ThreadDerived {
  const toolResults: Record<string, ToolMessage> = {};
  const callIds = new Set<string>();
  let lastAiMessageId: string | null | undefined = null;
  let hasNoAIOrToolMessages = true;

  const addCalls = (m: Message) => {
    for (const tc of (m as AIMessage).tool_calls ?? []) {
      if (tc.id) callIds.add(tc.id);
    }
  };

  for (const m of items) {
    if (m.type === "ai") {
      hasNoAIOrToolMessages = false;
      lastAiMessageId = m.id;
      addCalls(m);
    } else if (m.type === "tool") {
      hasNoAIOrToolMessages = false;
      const tm = m as ToolMessage;
      if (tm.tool_call_id) toolResults[tm.tool_call_id] = tm;
    }
  }

  const orphan = Object.keys(toolResults).some((id) => !callIds.has(id));
  if (orphan) {
    for (const m of full) if (m.type === "ai") addCalls(m);
  }

  return {
    toolResults,
    callIds,
    lastMessageId: items[items.length - 1]?.id,
    lastAiMessageId,
    hasNoAIOrToolMessages,
  };
}
