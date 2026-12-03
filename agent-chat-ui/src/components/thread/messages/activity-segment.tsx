"use client";

/**
 * 活动段：消息流里一段连续的执行过程折成一行（设计稿
 * `docs/design/chat-activity-compact.md` §3.1）。
 *
 * agent 几乎每条消息只发一个调用、且不带正文（cai2019 线程 92eacad0：68 条带调用
 * 的消息里 4 条有正文），所以「同一条消息内成组」几乎从不发生。这里改成按段：
 * 连续的「只有调用、没有正文」的 AI 消息，连同已并入调用行的结果消息，构成一段。
 * 正文、人类消息、产物、`ui_block`、中断都把段切开——不跨正文重排。
 */
import { useState } from "react";
import type { AIMessage, Message, ToolMessage } from "@langchain/langgraph-sdk";
import { Check, ChevronRight, Loader2, Square, XCircle } from "lucide-react";

import { useT } from "@/i18n";
import { FALLBACK_TOOL_KEY, TOOL_DISPLAY } from "@/i18n/tool-names";
import { cn } from "@/lib/utils";

import { getContentString, getReasoningText, stripLeadingThinking } from "../utils";
import { ReasoningBubble } from "./reasoning-bubble";
import type { PresentedMessage } from "./artifacts/artifact-message-flow";
import { getArtifactDescriptor } from "./artifacts/lib/collect-artifacts";
import { deriveToolStatus, getUiBlock, ToolRunRow, type ToolRun } from "./tool-calls";

export type ListItem =
  | {
      kind: "message";
      entry: PresentedMessage;
      index: number;
      /** 这条消息的正文照常画，调用行已并进紧随其后的活动段。 */
      callsInSegment?: boolean;
    }
  | { kind: "activity"; entries: PresentedMessage[]; key: string };

function hasReasoning(message: Message): boolean {
  const ak = (message as AIMessage).additional_kwargs as Record<string, unknown> | undefined;
  if (typeof ak?.reasoning_content === "string" && ak.reasoning_content) return true;
  const content = message.content;
  return (
    Array.isArray(content) &&
    content.some((b) => typeof b === "object" && b !== null && (b as { type?: string }).type === "reasoning")
  );
}

/**
 * 计划更新不进消息流：计划由输入框顶上的托盘常驻显示（`chat/PlanTray.tsx`），
 * 流里每次「更新计划」一行只是重复。
 */
export const PLAN_TOOL = "update_plan";

function isPlanUpdateOnly(entry: PresentedMessage): boolean {
  const { message } = entry;
  if (message.type === "tool") return (message as ToolMessage).name === PLAN_TOOL;
  if (message.type !== "ai") return false;
  const calls = (message as AIMessage).tool_calls ?? [];
  return (
    calls.length > 0 &&
    calls.every((c) => c.name === PLAN_TOOL) &&
    stripLeadingThinking(getContentString(message.content)).trim() === "" &&
    !hasReasoning(message) &&
    entry.trailingArtifacts.length === 0
  );
}

/**
 * 只有调用、没有正文、没有挂产物的 AI 消息。推理不算正文：它并进所在活动段，
 * 段展开后以一个折叠的「思考过程」显示。推理模型每条调用都带推理，按正文算时
 * 每条都把段切开，段里凑不够两次调用，调用就一条一张卡地铺开。
 */
function isToolOnly(entry: PresentedMessage): boolean {
  const { message } = entry;
  if (message.type !== "ai") return false;
  const calls = (message as AIMessage).tool_calls ?? [];
  return (
    calls.length > 0 &&
    stripLeadingThinking(getContentString(message.content)).trim() === "" &&
    entry.trailingArtifacts.length === 0
  );
}

/** 短旁白的字符上限（去空白后）。 */
const NARRATION_MAX = 280;
const STRUCTURED = /```|^\s{0,3}#{1,6}\s|^\s*\|.*\|\s*$|!\[[^\]]*\]\(|<img\b/m;

/**
 * 带调用、正文只是一句短旁白（「先看一下工作区结构……」）的 AI 消息。不含表格、标题、
 * 代码块、图片，也不挂产物。这类消息并入活动段，旁白在段展开后显示为步骤行上方的灰字。
 */
function isShortNarrationWithCalls(entry: PresentedMessage): boolean {
  const { message } = entry;
  if (message.type !== "ai" || entry.trailingArtifacts.length > 0) return false;
  if (((message as AIMessage).tool_calls ?? []).length === 0) return false;
  const text = stripLeadingThinking(getContentString(message.content)).trim();
  return text !== "" && text.length <= NARRATION_MAX && !STRUCTURED.test(text);
}

/** 带正文、也带（计划更新以外的）调用的 AI 消息。 */
function hasOwnCalls(entry: PresentedMessage): boolean {
  const { message } = entry;
  if (message.type !== "ai") return false;
  return ((message as AIMessage).tool_calls ?? []).some((c) => c.name !== PLAN_TOOL);
}

/** 结果已经并进某条调用行、自己不再画任何东西的工具消息。 */
function isInlineResult(entry: PresentedMessage, callIds: Set<string>): boolean {
  const { message } = entry;
  if (message.type !== "tool") return false;
  const tm = message as ToolMessage;
  return (
    !!tm.tool_call_id &&
    callIds.has(tm.tool_call_id) &&
    getArtifactDescriptor(tm) == null &&
    getUiBlock(tm) == null
  );
}

function callCount(entries: PresentedMessage[]): number {
  return entries.reduce(
    (n, { message }) =>
      n +
      (message.type === "ai"
        ? ((message as AIMessage).tool_calls ?? []).filter((c) => c.name !== PLAN_TOOL).length
        : 0),
    0,
  );
}

/**
 * 把消息切成「单条消息」与「活动段」。不进段的：最后一条消息（可能正在串流、
 * 带着中断）、最后一条 AI 消息（重新生成等操作挂在它上面）、挂了自定义组件的消息。
 * 调用少于 2 次的段不包装，照旧逐条渲染。
 */
export function segmentActivity(
  presented: PresentedMessage[],
  { excludeCustomUi = new Set<string>() }: { excludeCustomUi?: Set<string> } = {},
): ListItem[] {
  const callIds = new Set<string>();
  for (const { message } of presented) {
    if (message.type !== "ai") continue;
    for (const call of (message as AIMessage).tool_calls ?? []) {
      if (call.id) callIds.add(call.id);
    }
  }

  const out: ListItem[] = [];
  // `lead`：带正文的消息，正文已单独输出，只把它的调用带进段里。
  let run: { entry: PresentedMessage; index: number; lead?: Extract<ListItem, { kind: "message" }> }[] = [];
  // 下标沿用原列表的，丢掉的计划更新消息不重排其余消息的 key。
  // 挂了自定义组件的消息不丢（组件要画），只是它的计划更新行照旧不画。
  const hasCustomUi = (entry: PresentedMessage) =>
    !!entry.message.id && excludeCustomUi.has(entry.message.id);
  const kept = presented
    .map((entry, index) => ({ entry, index }))
    .filter(
      ({ entry }, i) =>
        i === presented.length - 1 || hasCustomUi(entry) || !isPlanUpdateOnly(entry),
    );
  // 最后一条 AI 消息永远单独画：分支切换与重新生成挂在它上面（`ai.tsx`）。
  let lastAi = -1;
  presented.forEach(({ message }, i) => {
    if (message.type === "ai") lastAi = i;
  });
  const pinned = (entry: PresentedMessage, index: number) =>
    index === presented.length - 1 || index === lastAi || hasCustomUi(entry);
  const flush = () => {
    if (run.length > 0 && callCount(run.map((r) => r.entry)) >= 2) {
      const first = run[0].entry.message;
      out.push({
        kind: "activity",
        entries: run.map((r) => r.entry),
        key: `activity-${first.id ?? run[0].index}`,
      });
    } else {
      for (const r of run) {
        // 段没凑成：带正文那条的调用行回到它自己下面。
        if (r.lead) r.lead.callsInSegment = false;
        else out.push({ kind: "message", entry: r.entry, index: r.index });
      }
    }
    run = [];
  };

  kept.forEach(({ entry, index }) => {
    const joinable =
      !pinned(entry, index) && (isToolOnly(entry) || isShortNarrationWithCalls(entry) || isInlineResult(entry, callIds));
    if (joinable) {
      run.push({ entry, index });
    } else if (!pinned(entry, index) && hasOwnCalls(entry)) {
      // 先说一段话再发起调用（「批量提交没成功……」然后运行流程）：正文照常画，
      // 调用接着后面的执行过程一起折。顺序不变，仍是先正文后调用。
      flush();
      const lead = { kind: "message" as const, entry, index, callsInSegment: true };
      out.push(lead);
      run.push({ entry, index, lead });
    } else {
      flush();
      out.push({ kind: "message", entry, index });
    }
  });
  flush();
  return out;
}

/** 段里的一次调用；`note` 是它所在消息的短旁白（只挂在该消息的第一个调用上）。 */
export type ActivityRun = ToolRun & { note?: string };

/** 段里的全部调用，按出现顺序，配上各自的结果与状态。 */
export function activityRuns(
  entries: PresentedMessage[],
  results: Record<string, ToolMessage>,
  awaitingApprovalTools: string[],
  turnActive = true,
): ActivityRun[] {
  const runs: ActivityRun[] = [];
  for (const entry of entries) {
    const { message } = entry;
    if (message.type !== "ai") continue;
    let note: string | undefined = isShortNarrationWithCalls(entry)
      ? stripLeadingThinking(getContentString(message.content)).trim()
      : undefined;
    for (const call of (message as AIMessage).tool_calls ?? []) {
      if (call.name === PLAN_TOOL) continue;
      const result = call.id ? results[call.id] : undefined;
      runs.push({
        note,
        call,
        result,
        status: deriveToolStatus(
          result,
          awaitingApprovalTools.includes(call.name),
          turnActive,
        ),
      });
      note = undefined;
    }
  }
  return runs;
}

/** 段里各条消息的推理，按顺序拼成一份。 */
export function activityReasoning(entries: PresentedMessage[]): string {
  return entries
    // A lead with body text renders its reasoning in AssistantMessage already.
    .filter(
      (entry) =>
        stripLeadingThinking(getContentString(entry.message.content)).trim() === "" ||
        isShortNarrationWithCalls(entry),
    )
    .map(({ message }) => getReasoningText(message))
    .filter(Boolean)
    .join("\n\n");
}

/** 最多列出的动作类别数，其余折成「等 N 类」。 */
const MAX_CATEGORIES = 3;

export function ActivitySegment({
  runs,
  reasoning = "",
}: {
  runs: ActivityRun[];
  reasoning?: string;
}) {
  const t = useT();
  const [open, setOpen] = useState(false);

  // 按用户看到的动作类别计数（显示名，不是函数名），按首次出现的顺序。
  const counts = new Map<string, number>();
  for (const run of runs) {
    const label = t(TOOL_DISPLAY[run.call.name]?.key ?? FALLBACK_TOOL_KEY);
    counts.set(label, (counts.get(label) ?? 0) + 1);
  }
  const categories = [...counts.entries()];
  const shown = categories
    .slice(0, MAX_CATEGORIES)
    .map(([label, count]) => t("activity.category", { label, count }));
  if (categories.length > MAX_CATEGORIES) {
    shown.push(t("activity.more", { count: categories.length - MAX_CATEGORIES }));
  }

  const running = runs.some((r) => r.status === "running");
  // 收起时只露出还需要人盯着的：进行中（看进度）、待批准（要去批）与已停止。失败只在段头
  // 计数——agent 的失败多是自己试探（grep 无匹配退出 1 之类），随后就换了写法。
  const attention = runs.filter(
    (r) =>
      r.status === "running" ||
      r.status === "awaitingApproval" ||
      r.status === "stopped",
  );
  const rows = open ? runs : attention;
  // 段以失败收尾才整体标红（左侧条与图标）；中途失败又被 agent 自己绕过的，只在段头计数。
  const endedInFailure = !running && runs[runs.length - 1]?.status === "error";
  const endedStopped =
    !running && !endedInFailure && runs.some((r) => r.status === "stopped");

  return (
    <div
      data-testid="activity-segment"
      data-state={
        running
          ? "running"
          : endedInFailure
            ? "failed"
            : endedStopped
              ? "stopped"
              : "done"
      }
      className={cn(
        // 收起时和单个工具调用行一样是占满对话列宽的无框一行（动作名 + 计数 + 右侧箭头）；
        // 有行要露出（进行中、待批准、展开）时才加边框成卡片
        "w-full min-w-0 max-w-full overflow-hidden",
        rows.length > 0 ? "rounded-xl border border-line bg-card" : "rounded-md",
      )}
    >
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        title={open ? t("activity.collapse") : t("activity.expand")}
        className={cn(
          "flex w-full min-w-0 items-center gap-2 text-left transition-colors duration-150",
          rows.length > 0
            ? "min-h-[34px] px-3 py-1.5 text-sm text-fg-muted hover:bg-hover"
            : "rounded-md px-1.5 py-[5px] text-[13.5px] text-secondary-foreground hover:bg-muted",
          "focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none focus-visible:ring-inset",
        )}
      >
        {running ? (
          <Loader2
            aria-hidden
            strokeWidth={2}
            className="size-4 shrink-0 animate-spin text-fg-muted motion-reduce:animate-none"
          />
        ) : endedInFailure ? (
          <XCircle
            aria-hidden
            strokeWidth={2}
            className="size-4 shrink-0 text-destructive"
          />
        ) : endedStopped ? (
          <Square
            aria-hidden
            strokeWidth={2}
            className="size-4 shrink-0 text-fg-subtle"
          />
        ) : (
          <Check
            aria-hidden
            strokeWidth={2}
            className="size-4 shrink-0 text-success"
          />
        )}
        <span
          className={cn(
            "min-w-0 flex-1 truncate font-medium",
            endedInFailure
              ? "text-destructive"
              : rows.length > 0
                ? "text-foreground"
                : "text-secondary-foreground",
          )}
        >
          {shown.join(" · ")}
        </span>
        <ChevronRight
          aria-hidden
          strokeWidth={1.5}
          className={cn(
            "size-4 shrink-0 text-fg-subtle transition-transform duration-150 motion-reduce:transition-none",
            open && "rotate-90",
          )}
        />
      </button>
      {open && reasoning && (
        <div className="min-w-0 border-t border-line bg-card px-2 py-1.5">
          <ReasoningBubble reasoning={reasoning} />
        </div>
      )}
      {rows.length > 0 && (
        <div className="min-w-0 space-y-0.5 border-t border-line bg-card px-2 py-1.5">
          {rows.map((run, idx) => (
            <div key={run.call.id || idx} className="min-w-0">
              {open && run.note && (
                <p className="px-1.5 pt-1 text-xs leading-snug text-fg-muted">{run.note}</p>
              )}
              <ToolRunRow run={run} />
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
