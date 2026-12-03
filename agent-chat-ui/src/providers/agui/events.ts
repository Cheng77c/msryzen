/**
 * AG-UI 形状的内部事件词汇表。
 *
 * 传输层不换（M10 §6：仍是 LangGraph SSE + `useStream`）。对齐的是**模型**：
 * 把界面真正消费的两样东西各归一份真源——
 *
 *   * **CUSTOM 事件**：后端 `_shared.py:_emit()` 发的 `{event, ...}`。派发层是
 *     `custom-events.ts`（m2-b 交付，本文件不重做）；这里补上它缺的那半边：
 *     每种事件的**形状**，以及一个按名字窄化类型的订阅口。
 *   * **工具结果信封**：`_make_envelope()` 的 `{ok, kind, message, data, ...}`。
 *     它以前在多处各自 `JSON.parse` + 各写一遍 try/catch，`parseToolEnvelope`
 *     把那份重复收成一处。
 *
 * **为什么不做 `fromStream(streamValue, customEvents)`**：设计稿 §6.2 第 1 条
 * 设想过这样一个适配器，把流快照也一起折成事件。实测下来它没有使用者——
 * RUN_* 与 TEXT_MESSAGE_* 在 SDK 内部就已消化，界面拿到的是 `values` 快照，
 * 再包一层只会多一个没人读的中间态（STATE_DELTA 同理，设计稿自己也写了「暂不
 * 做」）。本文件因此只覆盖确有消费者的那两样。
 */
import { useCustomEvent, type CustomEventPayload } from "./custom-events";

// ── 计划（M2）──────────────────────────────────────────────────────────────

/** `agent/tools/plan.py:PLAN_STATUSES`，顺序与后端一致。 */
export const PLAN_STATUSES = [
  "pending",
  "in_progress",
  "completed",
  "skipped",
  "failed",
  "blocked",
] as const;

export type PlanStatus = (typeof PLAN_STATUSES)[number];

/** `state["plan"]` 与 `plan_updated` 事件里的一项。 */
export interface PlanItem {
  step: string;
  status: PlanStatus;
}

/**
 * `_emit("plan_updated", plan=…, note=…, ts=…)`（`agent/tools/plan.py`）。
 *
 * 事件是增量，**state 才是真相**（M2 §5.2 P3）：`update_plan` 每次整份替换，
 * 所以这里的 `plan` 也是整份，计划标签页首屏读 state、之后听这个事件。
 */
export interface PlanUpdatedEvent {
  event: "plan_updated";
  plan: PlanItem[];
  note: string;
  ts: string;
  /** 后端可能比前端新，多出来的字段原样带着。 */
  [key: string]: unknown;
}

// Foreground tool progress events (L4 9.3 / D5)

/** `{event: "tool_progress", tool_call_id, ...}` — L3 wrapper and subagent progress updates. */
export interface ToolProgressEvent {
  event: "tool_progress";
  tool_call_id: string;
  /** Preserve forward-compatible fields emitted by newer backends. */
  [key: string]: unknown;
}

export type AguiEvent = PlanUpdatedEvent | ToolProgressEvent;

/** 事件名 → 它的形状。`useAguiEvent` 靠它把回调参数窄化到具体类型。 */
export interface AguiEventMap {
  plan_updated: PlanUpdatedEvent;
  tool_progress: ToolProgressEvent;
}

/** 已登记的事件名。新增一种事件必须同时进这里与 `AguiEventMap`。 */
export const AGUI_EVENT_NAMES = [
  "plan_updated",
  "tool_progress",
] as const satisfies readonly (keyof AguiEventMap)[];

// ── 形状校验 ────────────────────────────────────────────────────────────────

/**
 * 事件的负载来自后端，版本可能比前端新，也可能比前端旧。所以每种事件都先验
 * 形状再交给界面：**验不过就当没收到**，而不是把 `undefined` 往下传——面板拿
 * 着半个对象崩掉，比少更新一次难查得多。
 */
function isPlanItem(value: unknown): value is PlanItem {
  if (typeof value !== "object" || value === null) return false;
  const item = value as { step?: unknown; status?: unknown };
  return (
    typeof item.step === "string" &&
    (PLAN_STATUSES as readonly unknown[]).includes(item.status)
  );
}

/** 一份计划：数组，且每项都合形。不合形的整份丢弃。 */
export function parsePlan(value: unknown): PlanItem[] | null {
  if (!Array.isArray(value)) return null;
  return value.every(isPlanItem) ? (value as PlanItem[]) : null;
}

export function isPlanUpdatedEvent(
  event: CustomEventPayload,
): event is PlanUpdatedEvent {
  return event.event === "plan_updated" && parsePlan(event.plan) !== null;
}

export function isToolProgressEvent(
  event: CustomEventPayload,
): event is ToolProgressEvent {
  return (
    event.event === "tool_progress" &&
    typeof event.tool_call_id === "string" &&
    event.tool_call_id.length > 0
  );
}

const GUARDS: {
  [K in keyof AguiEventMap]: (e: CustomEventPayload) => e is AguiEventMap[K];
} = {
  plan_updated: isPlanUpdatedEvent,
  tool_progress: isToolProgressEvent,
};

/**
 * 订阅一种已登记的事件。与 `useCustomEvent` 的区别只有两点：回调参数是具体
 * 类型，且形状不合的负载不会送到回调。
 */
export function useAguiEvent<K extends keyof AguiEventMap>(
  name: K,
  handler: (event: AguiEventMap[K]) => void,
): void {
  useCustomEvent(name, (payload) => {
    if (GUARDS[name](payload)) handler(payload);
  });
}

// ── 工具结果信封 ────────────────────────────────────────────────────────────

/** `_shared.py:_make_envelope()` 的形状。 */
export interface ToolEnvelope {
  ok: boolean;
  kind?: string;
  message?: string;
  status?: string | null;
  data?: Record<string, unknown>;
  [key: string]: unknown;
}

/**
 * 把工具结果的正文解析成信封；不是信封就返回 `null`。
 *
 * 纯文本工具（`file_ops` 等）与信封工具混在同一条流里，所以「解析失败」是常态
 * 而不是错误，一律安静返回 `null`。先做一次廉价的首字符预筛：每个流 tick 都会
 * 走到这里，对着几十 KB 的纯文本日志反复起 `JSON.parse` 的异常并不便宜。
 */
export function parseToolEnvelope(content: unknown): ToolEnvelope | null {
  if (typeof content !== "string") return null;
  const text = content.trimStart();
  if (!text.startsWith("{")) return null;
  try {
    const parsed = JSON.parse(text);
    if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
      return null;
    }
    return typeof (parsed as ToolEnvelope).ok === "boolean"
      ? (parsed as ToolEnvelope)
      : null;
  } catch {
    return null;
  }
}
