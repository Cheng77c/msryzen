// 坞的状态机（设计稿 §2.4）：开关与激活标签落在 URL query，宽度落在
// sessionStorage，**一个字段都不进 checkpoint**；换线程把 `ws*` 全清掉。
import { act, renderHook } from "@testing-library/react";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import type { ReactNode } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { useWorkspaceDock } from "./useWorkspaceDock";

function wrapper(searchParams: string) {
  return function Wrapper({ children }: { children: ReactNode }) {
    return (
      <NuqsTestingAdapter searchParams={searchParams}>
        {children}
      </NuqsTestingAdapter>
    );
  };
}

afterEach(() => {
  window.sessionStorage.clear();
  vi.restoreAllMocks();
});

describe("useWorkspaceDock", () => {
  it("没有 ws 参数时坞是关的，默认标签是工作台", () => {
    const { result } = renderHook(() => useWorkspaceDock("t1"), {
      wrapper: wrapper("?threadId=t1"),
    });
    expect(result.current.open).toBe(false);
    expect(result.current.activeId).toBe("workbench");
  });

  it("URL 里带 ws=research 就直接开在AutoSearch上（深链可分享）", () => {
    const { result } = renderHook(() => useWorkspaceDock("t1"), {
      wrapper: wrapper("?threadId=t1&ws=research&ws.research.run=run-9"),
    });
    expect(result.current.open).toBe(true);
    expect(result.current.activeId).toBe("research");
    expect(result.current.paramsFor("research")).toEqual({ run: "run-9" });
    expect(result.current.paramsFor("workbench")).toEqual({});
  });

  it("认不出的 ws 值当作没开，不会白屏", () => {
    const { result } = renderHook(() => useWorkspaceDock("t1"), {
      wrapper: wrapper("?threadId=t1&ws=nope"),
    });
    expect(result.current.open).toBe(false);
  });

  it("图标按钮：不在该标签就切过去，已在该标签再点就关坞", () => {
    const { result } = renderHook(() => useWorkspaceDock("t1"), {
      wrapper: wrapper("?threadId=t1"),
    });
    act(() => result.current.toggleTab("workbench"));
    expect(result.current.open).toBe(true);
    expect(result.current.activeId).toBe("workbench");
    act(() => result.current.toggleTab("workbench"));
    expect(result.current.open).toBe(false);
  });

  it("手动切过标签会留记号，自动聚焦据此让路", () => {
    const { result } = renderHook(() => useWorkspaceDock("t1"), {
      wrapper: wrapper("?threadId=t1"),
    });
    expect(result.current.userSwitched).toBe(false);
    act(() => result.current.selectTab("artifacts"));
    expect(result.current.userSwitched).toBe(true);
    expect(result.current.activeId).toBe("artifacts");
  });

  it("自动聚焦（openTab）不算用户手动切", () => {
    const { result } = renderHook(() => useWorkspaceDock("t1"), {
      wrapper: wrapper("?threadId=t1"),
    });
    act(() => result.current.openTab("research", { run: "run-1" }));
    expect(result.current.userSwitched).toBe(false);
    expect(result.current.paramsFor("research")).toEqual({ run: "run-1" });
  });

  it("没登记过的深链参数写不进 URL，也不抛异常", () => {
    const { result } = renderHook(() => useWorkspaceDock("t1"), {
      wrapper: wrapper("?threadId=t1"),
    });
    act(() => result.current.setParamsFor("workbench", { zoom: "2" }));
    expect(result.current.paramsFor("workbench")).toEqual({});
  });

  it("坞宽以视口比例存进 sessionStorage，并被夹在 0.15–0.9 之间", () => {
    const { result } = renderHook(() => useWorkspaceDock("t1"), {
      wrapper: wrapper("?threadId=t1"),
    });
    expect(result.current.widthFrac).toBe(0.5);
    act(() => result.current.setWidthFrac(5));
    expect(result.current.widthFrac).toBe(0.9);
    expect(window.sessionStorage.getItem("td.dockFrac")).toBe("0.9000");
    act(() => result.current.setWidthFrac(0.01));
    expect(result.current.widthFrac).toBe(0.15);
  });

  it("拖分隔条给的是像素，按当前视口折成比例", () => {
    const { result } = renderHook(() => useWorkspaceDock("t1"), {
      wrapper: wrapper("?threadId=t1"),
    });
    act(() => result.current.setWidthPx(480));       // jsdom 视口 1024
    expect(result.current.widthFrac).toBeCloseTo(480 / window.innerWidth, 4);
  });

  it("老的像素持久化值仍然读得回来——按当时视口折成比例，不退回默认半屏", () => {
    window.sessionStorage.setItem("td.dockWidth", "768");
    const { result } = renderHook(() => useWorkspaceDock("t1"), {
      wrapper: wrapper("?threadId=t1"),
    });
    expect(result.current.widthFrac).toBeCloseTo(768 / window.innerWidth, 4);
  });

  it("新旧键同时在时以新键为准", () => {
    window.sessionStorage.setItem("td.dockWidth", "360");
    window.sessionStorage.setItem("td.dockFrac", "0.7");
    const { result } = renderHook(() => useWorkspaceDock("t1"), {
      wrapper: wrapper("?threadId=t1"),
    });
    expect(result.current.widthFrac).toBe(0.7);
  });

  it("坞由关变开时回调一次（外壳用它收起历史轨）", () => {
    const onOpened = vi.fn();
    const { result } = renderHook(() => useWorkspaceDock("t1", onOpened), {
      wrapper: wrapper("?threadId=t1"),
    });
    act(() => result.current.openTab("workbench"));
    expect(onOpened).toHaveBeenCalledTimes(1);
    act(() => result.current.selectTab("artifacts"));
    expect(onOpened).toHaveBeenCalledTimes(1);
  });

  it("换线程把坞和深链一起清空——跨线程串味在结构上不可能", () => {
    const { result, rerender } = renderHook(
      ({ id }: { id: string }) => useWorkspaceDock(id),
      {
        wrapper: wrapper("?threadId=t1&ws=research&ws.research.run=run-9"),
        initialProps: { id: "t1" },
      },
    );
    expect(result.current.open).toBe(true);
    rerender({ id: "t2" });
    expect(result.current.open).toBe(false);
    expect(result.current.paramsFor("research")).toEqual({});
  });

  it("persists the jobs tab job param through openTab and paramsFor", () => {
    const { result } = renderHook(() => useWorkspaceDock("t1"), {
      wrapper: wrapper("?threadId=t1"),
    });
    act(() => result.current.openTab("jobs", { job: "sub-42" }));
    expect(result.current.open).toBe(true);
    expect(result.current.activeId).toBe("jobs");
    expect(result.current.paramsFor("jobs")).toEqual({ job: "sub-42" });
  });
});
