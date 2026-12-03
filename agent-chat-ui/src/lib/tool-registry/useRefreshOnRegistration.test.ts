import { renderHook } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

const loadRegistry = vi.fn(() => Promise.resolve());
vi.mock("./registry", () => ({ loadRegistry: (...a: unknown[]) => loadRegistry(...(a as [])) }));

import { countRegistrations, useRefreshOnRegistration } from "./useRefreshOnRegistration";

type Msg = { type: string; name?: string };
const human: Msg = { type: "human" };
const registered: Msg = { type: "tool", name: "register_toolpack" };
const other: Msg = { type: "tool", name: "find_tools" };

beforeEach(() => loadRegistry.mockClear());

describe("useRefreshOnRegistration", () => {
  it("counts only register_toolpack results", () => {
    expect(countRegistrations([human, other, registered, registered])).toBe(2);
  });

  it("reloads the registry once when a registration result arrives", () => {
    const { rerender } = renderHook(
      ({ tid, msgs }: { tid: string; msgs: Msg[] }) => useRefreshOnRegistration(tid, msgs),
      { initialProps: { tid: "t-1", msgs: [human] } },
    );
    rerender({ tid: "t-1", msgs: [human, other] });
    expect(loadRegistry).not.toHaveBeenCalled();
    rerender({ tid: "t-1", msgs: [human, other, registered] });
    expect(loadRegistry).toHaveBeenCalledTimes(1);
    expect(loadRegistry).toHaveBeenCalledWith("t-1", true);
    rerender({ tid: "t-1", msgs: [human, other, registered, human] });
    expect(loadRegistry).toHaveBeenCalledTimes(1);
  });

  it("takes an opened thread's existing results as the baseline", () => {
    const { rerender } = renderHook(
      ({ tid, msgs }: { tid: string; msgs: Msg[] }) => useRefreshOnRegistration(tid, msgs),
      { initialProps: { tid: "t-1", msgs: [human] } },
    );
    rerender({ tid: "t-2", msgs: [human, registered] });
    expect(loadRegistry).not.toHaveBeenCalled();
  });
});

describe("useRefreshOnRegistration with a digest baseline", () => {
  it("does not reload when the tail window gives way to the full list", () => {
    // 摘要说全线程已有 5 条注册；尾部窗口里 0 条，之后全量值事件把已有的 5 条也带进来。
    const five = Array.from({ length: 5 }, () => registered);
    const tail = (msgs: Msg[]) => msgs.slice(5); // 摘要覆盖了前 5 条，其余才是未覆盖的
    const { rerender } = renderHook(
      ({ msgs }: { msgs: Msg[] }) => useRefreshOnRegistration("t-1", tail(msgs), 5),
      { initialProps: { msgs: [human] as Msg[] } },
    );
    rerender({ msgs: [...five, human] });
    expect(loadRegistry).not.toHaveBeenCalled();
    rerender({ msgs: [...five, human, registered] });
    expect(loadRegistry).toHaveBeenCalledTimes(1);
  });

  it("holds the baseline while the digest is loading", () => {
    const { rerender } = renderHook(
      ({ msgs, base, hold }: { msgs: Msg[]; base: number; hold: boolean }) =>
        useRefreshOnRegistration("t-1", msgs, base, hold),
      { initialProps: { msgs: [human] as Msg[], base: 0, hold: true } },
    );
    // 摘要到达：基线 = 3，不应被当作增量
    rerender({ msgs: [human], base: 3, hold: false });
    expect(loadRegistry).not.toHaveBeenCalled();
    rerender({ msgs: [human, registered], base: 3, hold: false });
    expect(loadRegistry).toHaveBeenCalledTimes(1);
  });
});
