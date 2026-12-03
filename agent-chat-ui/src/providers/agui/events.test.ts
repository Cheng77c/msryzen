/**
 * 事件词汇表的两件事：**形状不合的负载不许送进界面**，以及信封解析只此一份。
 *
 * 派发本身（订阅 / 退订 / 一个订阅者出错不连累别人）由 `custom-events.test.ts`
 * 盯着，这里不重复。
 */
import { renderHook } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { emitCustomEvent, type CustomEventPayload } from "./custom-events";
import {
  AGUI_EVENT_NAMES,
  PLAN_STATUSES,
  isPlanUpdatedEvent,
  isToolProgressEvent,
  parsePlan,
  parseToolEnvelope,
  useAguiEvent,
  type AguiEventMap,
} from "./events";

const PLAN_EVENT: CustomEventPayload = {
  event: "plan_updated",
  plan: [
    { step: "跑 TopFD", status: "completed" },
    { step: "跑 TopPIC", status: "in_progress" },
  ],
  note: "",
  ts: "2026-09-20T00:00:00+00:00",
};

afterEach(() => vi.restoreAllMocks());

describe("登记表", () => {
  it("事件名清单与类型映射一一对应", () => {
    // 两者对不上时是编译期错误（`satisfies`），这里再从运行时确认一遍没有漏项。
    const names: Array<keyof AguiEventMap> = [
      "plan_updated",
      "tool_progress",
    ];
    expect([...AGUI_EVENT_NAMES].sort()).toEqual(names.sort());
  });

  it("计划状态与后端 PLAN_STATUSES 同序", () => {
    expect(PLAN_STATUSES).toEqual([
      "pending",
      "in_progress",
      "completed",
      "skipped",
      "failed",
      "blocked",
    ]);
  });
});

describe("parsePlan", () => {
  it("整份合形才收", () => {
    expect(parsePlan(PLAN_EVENT.plan)).toHaveLength(2);
    expect(parsePlan([])).toEqual([]);
  });

  it("有一项不合形就整份丢弃——半个计划比不更新更难查", () => {
    expect(parsePlan([{ step: "a", status: "pending" }, { step: "b" }])).toBeNull();
    expect(parsePlan([{ step: "a", status: "运行中" }])).toBeNull();
    expect(parsePlan([{ status: "pending" }])).toBeNull();
    expect(parsePlan("pending")).toBeNull();
    expect(parsePlan(null)).toBeNull();
    expect(parsePlan(undefined)).toBeNull();
  });
});

describe("形状守卫", () => {
  it("plan_updated", () => {
    expect(isPlanUpdatedEvent(PLAN_EVENT)).toBe(true);
    expect(isPlanUpdatedEvent({ event: "plan_updated" })).toBe(false);
    expect(isPlanUpdatedEvent({ event: "plan_updated", plan: "x" })).toBe(false);
    expect(isPlanUpdatedEvent({ event: "tool_progress", tool_call_id: "tc-1" })).toBe(false);
  });

  it("tool_progress —— L4 §9.3 前台进度事件", () => {
    expect(
      isToolProgressEvent({
        event: "tool_progress",
        tool_call_id: "tc-1",
        step: 2,
      }),
    ).toBe(true);
    expect(isToolProgressEvent({ event: "tool_progress" })).toBe(false);
    expect(isToolProgressEvent({ event: "tool_progress", tool_call_id: 123 })).toBe(false);
    expect(isToolProgressEvent({ event: "tool_progress", tool_call_id: "" })).toBe(false);
  });
});

describe("useAguiEvent", () => {
  it("只把合形的负载送到回调", () => {
    const handler = vi.fn();
    const { unmount } = renderHook(() => useAguiEvent("plan_updated", handler));

    emitCustomEvent(PLAN_EVENT);
    expect(handler).toHaveBeenCalledTimes(1);

    // 形状不合：到得了总线，但到不了界面。
    emitCustomEvent({ event: "plan_updated", plan: [{ step: 1 }] });
    expect(handler).toHaveBeenCalledTimes(1);

    unmount();
    emitCustomEvent(PLAN_EVENT);
    expect(handler).toHaveBeenCalledTimes(1);
  });

  it("别的名字不串味", () => {
    const handler = vi.fn();
    renderHook(() => useAguiEvent("tool_progress", handler));
    emitCustomEvent(PLAN_EVENT);
    expect(handler).not.toHaveBeenCalled();
  });
});

describe("parseToolEnvelope", () => {
  it("认 _make_envelope 的形状", () => {
    const env = parseToolEnvelope(
      JSON.stringify({ ok: true, kind: "plan", message: "计划共 2 步", data: {} }),
    );
    expect(env?.kind).toBe("plan");
    expect(env?.ok).toBe(true);
  });

  it("失败信封也是信封", () => {
    expect(parseToolEnvelope('{"ok": false, "kind": "error"}')?.ok).toBe(false);
  });

  it("不是信封的一概 null，且不抛", () => {
    for (const value of [
      "Error: 没有会话 't-1'",
      "plain tool output",
      "",
      "[1,2,3]",
      '{"broken": ',
      '{"kind": "plan"}', // 没有 ok，不是信封
      "null",
      undefined,
      null,
      42,
      { ok: true },
    ]) {
      expect(parseToolEnvelope(value)).toBeNull();
    }
  });

  it("前导空白不影响判定", () => {
    expect(parseToolEnvelope('\n  {"ok": true}')?.ok).toBe(true);
  });
});
