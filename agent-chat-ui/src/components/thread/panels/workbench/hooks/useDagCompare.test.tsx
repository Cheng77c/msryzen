import { act, renderHook, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import type { CompareResult, DagCompare } from "@/lib/dag-compare";
import real from "@/lib/__fixtures__/dag-compare.real.json";
import { useDagCompare } from "./useDagCompare";

const doc = (baseline: string) => ({ ...(real as unknown as DagCompare), baseline });
const ok = (baseline: string): CompareResult => ({ ok: true, data: doc(baseline) });

/** A fetcher whose answers the test releases by hand, in any order. */
function manual() {
  const pending: { args: unknown[]; resolve: (r: CompareResult) => void; signal?: AbortSignal }[] = [];
  const fetcher = vi.fn((...args: unknown[]) => new Promise<CompareResult>((resolve) => {
    pending.push({ args, resolve, signal: (args[3] as { signal?: AbortSignal })?.signal });
  }));
  return { fetcher: fetcher as never, pending };
}

describe("useDagCompare", () => {
  it("asks once on opening and not again while the target is unchanged", async () => {
    const m = manual();
    const { result, rerender } = renderHook(
      (p: { b: string }) => useDagCompare("t1", ["a", "b"], p.b, "00", m.fetcher),
      { initialProps: { b: "a" } });
    expect(result.current.state.status).toBe("loading");
    await act(async () => m.pending[0].resolve(ok("a")));
    expect(result.current.state.status).toBe("ok");
    rerender({ b: "a" });
    expect(m.pending).toHaveLength(1);
  });

  it("an answer for an earlier target is dropped, even if it arrives last", async () => {
    const m = manual();
    const { result, rerender } = renderHook(
      (p: { b: string }) => useDagCompare("t1", ["a", "b"], p.b, "00", m.fetcher),
      { initialProps: { b: "a" } });
    rerender({ b: "b" });
    expect(m.pending).toHaveLength(2);
    expect(m.pending[0].signal?.aborted).toBe(true);        // the first was cut off
    await act(async () => m.pending[1].resolve(ok("b")));
    await act(async () => m.pending[0].resolve(ok("a")));   // late, and for the old target
    const s = result.current.state;
    expect(s.status === "ok" && s.data.baseline).toBe("b");
  });

  it("a changed target shows loading, never the previous target's numbers", async () => {
    const m = manual();
    const { result, rerender } = renderHook(
      (p: { r: string }) => useDagCompare("t1", ["a", "b"], "a", p.r, m.fetcher),
      { initialProps: { r: "00" } });
    await act(async () => m.pending[0].resolve(ok("a")));
    expect(result.current.state.status).toBe("ok");
    rerender({ r: "01" });                                  // a member's run ended
    expect(result.current.state.status).toBe("loading");
    expect(m.pending).toHaveLength(2);
  });

  it("a failure is a state, and retry asks again", async () => {
    const m = manual();
    const { result } = renderHook(() => useDagCompare("t1", ["a", "b"], "a", "00", m.fetcher));
    await act(async () => m.pending[0].resolve({ ok: false, kind: "timeout" }));
    expect(result.current.state).toMatchObject({ status: "error", kind: "timeout" });
    act(() => result.current.retry());
    expect(result.current.state.status).toBe("loading");
    await waitFor(() => expect(m.pending).toHaveLength(2));
    await act(async () => m.pending[1].resolve(ok("a")));
    expect(result.current.state.status).toBe("ok");
  });

  it("does not ask for fewer than two graphs", () => {
    const m = manual();
    renderHook(() => useDagCompare("t1", ["a"], "a", "0", m.fetcher));
    expect(m.pending).toHaveLength(0);
  });
});
