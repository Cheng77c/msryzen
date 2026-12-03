/**
 * R12 —— `update_plan` 发出的事件必须到得了总线。
 *
 * 这里断言的是总线本身（派发、退订、一个订阅者出错不连累别人），因为派发层是
 * m2-b 交付的全部；计划标签页的 UI 归 m10-b。
 */
import { renderHook } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import {
  emitCustomEvent,
  isCustomEvent,
  subscribeCustomEvent,
  useCustomEvent,
  type CustomEventPayload,
} from "./custom-events";

const PLAN: CustomEventPayload = {
  event: "plan_updated",
  plan: [{ step: "跑 TopFD", status: "in_progress" }],
  note: "",
  ts: "2026-09-19T00:00:00+00:00",
};

/** 总线是模块级的，所以每条用例自己收拾干净。 */
const cleanups: Array<() => void> = [];

function on(name: string, fn: (event: CustomEventPayload) => void): () => void {
  const off = subscribeCustomEvent(name, fn);
  cleanups.push(off);
  return off;
}

afterEach(() => {
  while (cleanups.length) cleanups.pop()!();
  vi.restoreAllMocks();
});

describe("isCustomEvent", () => {
  it("认后端 _emit 发的那个形状", () => {
    expect(isCustomEvent(PLAN)).toBe(true);
    expect(isCustomEvent({ event: "tool_progress", tool_call_id: "tc-1" })).toBe(true);
  });

  it("别的一概不认——UI 消息和半个对象都不该被当成事件", () => {
    for (const value of [null, undefined, {}, { event: 1 }, { type: "ui" }, "x", 7, []]) {
      expect(isCustomEvent(value)).toBe(false);
    }
  });
});

describe("emitCustomEvent", () => {
  it("只发给订了这个名字的人，负载原样到达", () => {
    const planned = vi.fn();
    const other = vi.fn();
    on("plan_updated", planned);
    on("tool_progress", other);

    emitCustomEvent(PLAN);

    expect(planned).toHaveBeenCalledExactlyOnceWith(PLAN);
    expect(other).not.toHaveBeenCalled();
  });

  it("同一个名字上的多个订阅者都收到", () => {
    const a = vi.fn();
    const b = vi.fn();
    on("plan_updated", a);
    on("plan_updated", b);

    emitCustomEvent(PLAN);

    expect(a).toHaveBeenCalledTimes(1);
    expect(b).toHaveBeenCalledTimes(1);
  });

  it("没人订阅时什么也不做", () => {
    expect(() => emitCustomEvent({ event: "nobody_listens" })).not.toThrow();
  });

  it("退订之后不再收到", () => {
    const handler = vi.fn();
    const off = on("plan_updated", handler);

    off();
    emitCustomEvent(PLAN);

    expect(handler).not.toHaveBeenCalled();
  });

  it("一个订阅者抛异常，后面的照常收到，异常不上抛给 SDK 的回调", () => {
    const boom = vi.fn(() => {
      throw new Error("panel blew up");
    });
    const after = vi.fn();
    const logged = vi.spyOn(console, "error").mockImplementation(() => {});
    on("plan_updated", boom);
    on("plan_updated", after);

    expect(() => emitCustomEvent(PLAN)).not.toThrow();

    expect(after).toHaveBeenCalledTimes(1);
    expect(logged).toHaveBeenCalledTimes(1);
  });

  it("订阅者在派发中途退订自己，也不会漏掉后面那个", () => {
    const after = vi.fn();
    const off = on("plan_updated", () => off());
    on("plan_updated", after);

    emitCustomEvent(PLAN);

    expect(after).toHaveBeenCalledTimes(1);
  });
});

describe("useCustomEvent", () => {
  it("挂载即订阅，卸载即退订，且始终用最新的那个回调", () => {
    const first = vi.fn();
    const second = vi.fn();
    const { rerender, unmount } = renderHook(
      ({ fn }: { fn: (event: CustomEventPayload) => void }) =>
        useCustomEvent("plan_updated", fn),
      { initialProps: { fn: first } },
    );

    emitCustomEvent(PLAN);
    expect(first).toHaveBeenCalledTimes(1);

    // 传一个新的内联回调：重渲染不该重订阅，但事件要走到新的那个。
    rerender({ fn: second });
    emitCustomEvent(PLAN);
    expect(first).toHaveBeenCalledTimes(1);
    expect(second).toHaveBeenCalledTimes(1);

    unmount();
    emitCustomEvent(PLAN);
    expect(second).toHaveBeenCalledTimes(1);
  });
});
