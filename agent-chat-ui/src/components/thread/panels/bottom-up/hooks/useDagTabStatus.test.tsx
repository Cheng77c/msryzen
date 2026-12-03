import { act, renderHook } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { noteRev } from "@/lib/tool-registry/registry";
import { useDagTabStatus } from "./useDagTabStatus";

const jobsSignalState = vi.hoisted(() => ({ value: 0 }));

vi.mock("@/lib/tool-registry/registry", () => ({ noteRev: vi.fn() }));
vi.mock("@/providers/ThreadActivity", () => ({
  useThreadActivity: () => ({ jobsSignal: jobsSignalState.value, goalSignal: 0 }),
}));

function response(steps: Record<string, unknown>, rev?: string): Response {
  return {
    ok: true,
    json: async () => (rev === undefined ? { steps } : { steps, rev }),
  } as Response;
}

describe("useDagTabStatus", () => {
  beforeEach(() => {
    vi.useFakeTimers();
    jobsSignalState.value = 0;
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    vi.useRealTimers();
  });

  it("does not poll after terminal failure until a jobsSignal or nudge triggers refetch", async () => {
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(response({
        peptideprophet: {
          node_id: "n-failed",
          status: "FAILED",
          output_files: [],
          error_message: "bad pepxml",
        },
      }))
      .mockResolvedValue(response({
        peptideprophet: {
          node_id: "n-repair",
          status: "COMPLETED",
          output_files: ["/out/repair.pep.xml"],
          error_message: null,
        },
      }));
    vi.stubGlobal("fetch", fetchMock);

    const { result, rerender } = renderHook(() =>
      useDagTabStatus("thread-live", "tab-live", ["tab-live"]),
    );

    await act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(result.current.get("peptideprophet")?.status).toBe("FAILED");
    expect(fetchMock).toHaveBeenCalledTimes(1);

    await act(async () => {
      await vi.advanceTimersByTimeAsync(10_000);
    });
    expect(fetchMock).toHaveBeenCalledTimes(1);

    jobsSignalState.value = 1;
    rerender();
    await act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });

    expect(result.current.get("peptideprophet")).toEqual({
      node_id: "n-repair",
      status: "COMPLETED",
      output_files: ["/out/repair.pep.xml"],
      error_code: null,
      error_message: null,
      resolved_inputs: [],
    });
    expect(fetchMock).toHaveBeenLastCalledWith(
      "/api/dag-tab-status?thread_id=thread-live&tab_id=tab-live&panel=bottom-up",
      { cache: "no-store" },
    );
  });

  it("polls at 1.2s while active step or tab_state=running and stops once terminal", async () => {
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(response({ s1: { node_id: "n1", status: "RUNNING", output_files: [] } }))
      .mockResolvedValueOnce(response({ s1: { node_id: "n1", status: "COMPLETED", output_files: ["/out/a.mzML"] } }));
    vi.stubGlobal("fetch", fetchMock);

    const { result } = renderHook(() =>
      useDagTabStatus("thread-run", "tab-run", ["tab-run"]),
    );
    await act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(result.current.get("s1")?.status).toBe("RUNNING");
    expect(fetchMock).toHaveBeenCalledTimes(1);

    await act(async () => {
      await vi.advanceTimersByTimeAsync(1300);
    });
    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(result.current.get("s1")?.status).toBe("COMPLETED");

    await act(async () => {
      await vi.advanceTimersByTimeAsync(10_000);
    });
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });

  it("asks for the tab's own panel — a top-down tab polls panel=top-down", async () => {
    const fetchMock = vi.fn().mockResolvedValue(response({}));
    vi.stubGlobal("fetch", fetchMock);

    renderHook(() =>
      useDagTabStatus("thread-td", "tab-td", ["tab-td"], 0, null, "top-down"),
    );
    await act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });

    expect(fetchMock).toHaveBeenLastCalledWith(
      "/api/dag-tab-status?thread_id=thread-td&tab_id=tab-td&panel=top-down",
      { cache: "no-store" },
    );
  });

  it("hands the polled registry rev to the tool registry; an old backend without rev is ignored", async () => {
    vi.mocked(noteRev).mockClear();
    vi.stubGlobal("fetch", vi.fn()
      .mockResolvedValueOnce({ ok: true, json: async () => ({ steps: {}, tab_state: "running" }) } as Response)
      .mockResolvedValue({ ok: true, json: async () => ({ steps: {}, tab_state: "running", rev: "rev-2" }) } as Response));

    renderHook(() => useDagTabStatus("thread-live", "tab-live", ["tab-live"]));
    await act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(noteRev).not.toHaveBeenCalled();

    await act(async () => {
      await vi.advanceTimersByTimeAsync(1300);
    });
    expect(noteRev).toHaveBeenCalledWith("rev-2");
  });

  it("keeps a step that never got a node, with the reason it did not run", async () => {
    const fetchMock = vi.fn().mockResolvedValue(response({
      convert: { node_id: "n1", status: "COMPLETED", output_files: ["/o/a.mzML"] },
      search: {
        node_id: null,
        status: "SUBMIT_FAILED",
        output_files: [],
        error_code: "SUBMIT_FAILED",
        error_message: "找不到程序 msfragger",
        resolved_inputs: [],
      },
      rescore: {
        node_id: null, status: "SKIPPED", output_files: [],
        error_code: "SKIPPED", error_message: "上游步骤 search 未能提交",
      },
    }));
    vi.stubGlobal("fetch", fetchMock);

    const { result } = renderHook(() => useDagTabStatus("thread-live", "tab-live", ["tab-live"]));
    await act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });

    expect(result.current.get("convert")?.node_id).toBe("n1");
    expect(result.current.get("search")).toEqual({
      node_id: null,
      output_files: [],
      status: "SUBMIT_FAILED",
      error_code: "SUBMIT_FAILED",
      error_message: "找不到程序 msfragger",
      resolved_inputs: [],
    });
    expect(result.current.get("rescore")?.status).toBe("SKIPPED");
    expect(result.current.get("rescore")?.error_message).toBe("上游步骤 search 未能提交");
  });

  it("carries `queued` from the backend, and leaves it out when the backend did not say it", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(response({
      a: { node_id: "n1", status: "PENDING", output_files: [], queued: true },
      b: { node_id: "n2", status: "PENDING", output_files: [] },
      c: { node_id: "n3", status: "RUNNING", output_files: [], queued: false },
    })));
    const { result } = renderHook(() => useDagTabStatus("thread-live", "tab-live", ["tab-live"]));
    await act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(result.current.get("a")?.queued).toBe(true);
    expect("queued" in (result.current.get("b") ?? {})).toBe(false);
    expect("queued" in (result.current.get("c") ?? {})).toBe(false);
  });
  it("a nudge re-polls at once without telling the panel the run is gone in between", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ steps: {}, run: { job_group_id: "jg-q", state: "QUEUED" } }),
    } as Response));
    const onRun = vi.fn();
    const { rerender } = renderHook(
      ({ nudge }) => useDagTabStatus("thread-live", "tab-live", ["tab-live"], nudge, null, "bottom-up", undefined, onRun),
      { initialProps: { nudge: 0 } },
    );
    await act(async () => { await Promise.resolve(); await Promise.resolve(); });
    expect(onRun).toHaveBeenLastCalledWith({ job_group_id: "jg-q", state: "QUEUED" });
    onRun.mockClear();
    rerender({ nudge: 1 });
    await act(async () => { await Promise.resolve(); await Promise.resolve(); });
    expect(onRun.mock.calls.some(([r]) => r === null)).toBe(false);
    expect(onRun).toHaveBeenLastCalledWith({ job_group_id: "jg-q", state: "QUEUED" });
  });

  it("another tab starts with no run: the panel is told null when the tab changes", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ steps: {}, run: { job_group_id: "jg-q", state: "QUEUED" } }),
    } as Response));
    const onRun = vi.fn();
    const { rerender } = renderHook(
      ({ tab }) => useDagTabStatus("thread-live", tab, ["a", "b"], 0, null, "bottom-up", undefined, onRun),
      { initialProps: { tab: "a" } },
    );
    await act(async () => { await Promise.resolve(); await Promise.resolve(); });
    onRun.mockClear();
    rerender({ tab: "b" });
    expect(onRun.mock.calls[0]?.[0]).toBeNull();
  });

  describe("registry revision (P5-N2, DEC-120 Q1)", () => {
    const body = (extra: Record<string, unknown>): Response =>
      ({ ok: true, json: async () => ({ steps: {}, tab_state: "running", ...extra }) }) as Response;
    const poll = async (responses: Response[]) => {
      const fetchMock = vi.fn();
      for (const r of responses) fetchMock.mockResolvedValueOnce(r);
      fetchMock.mockResolvedValue(responses[responses.length - 1]);
      vi.stubGlobal("fetch", fetchMock);
      renderHook(() => useDagTabStatus("th", "tab", ["tab"]));
      await act(async () => { await Promise.resolve(); await Promise.resolve(); });
      await act(async () => { await vi.advanceTimersByTimeAsync(1300); });
    };
    beforeEach(() => vi.mocked(noteRev).mockClear());

    it("reads registry_rev, ahead of the old rev", async () => {
      await poll([body({ rev: "old-alias", registry_rev: "reg-1", state_rev: "st-1" })]);
      expect(vi.mocked(noteRev).mock.calls.map((c) => c[0])).toEqual(["reg-1", "reg-1"]);
    });
    it("falls back to rev when the back end sends no registry_rev", async () => {
      await poll([body({ rev: "only-rev" })]);
      expect(vi.mocked(noteRev)).toHaveBeenCalledWith("only-rev");
    });
    it("a change of state alone never reaches the tool registry: only registry revisions are noted", async () => {
      await poll([
        body({ rev: "reg-1", registry_rev: "reg-1", state_rev: "st-1", tab_state: "running" }),
        body({ rev: "reg-1", registry_rev: "reg-1", state_rev: "st-2", tab_state: "completed" }),
      ]);
      const noted = vi.mocked(noteRev).mock.calls.map((c) => c[0]);
      expect(noted.length).toBeGreaterThan(0);
      expect(new Set(noted)).toEqual(new Set(["reg-1"]));
    });
  });

  describe("tab state (P5-N2)", () => {
    it("is told when the display state changes, not on every poll of the same state_rev", async () => {
      const mk = (state_rev: string, tab_state: string) =>
        ({ ok: true, json: async () => ({ steps: {}, rev: "r", registry_rev: "r", state_rev, tab_state, tab_closed: false }) }) as Response;
      const fetchMock = vi.fn()
        .mockResolvedValueOnce(mk("s1", "running"))
        .mockResolvedValueOnce(mk("s1", "running"))
        .mockResolvedValue(mk("s2", "completed"));
      vi.stubGlobal("fetch", fetchMock);
      const seen: Array<string | null> = [];
      renderHook(() => useDagTabStatus("th", "tab", ["tab"], 0, null, "bottom-up", undefined, undefined, (i) => { seen.push(i ? i.state_rev : null); }));
      await act(async () => { await Promise.resolve(); await Promise.resolve(); });
      await act(async () => { await vi.advanceTimersByTimeAsync(3800); });
      expect(seen.filter((x) => x !== null)).toEqual(["s1", "s2"]);
    });
    it("an unrecognised value type is treated as an older back end", async () => {
      vi.stubGlobal("fetch", vi.fn().mockResolvedValue({ ok: true, json: async () => ({ steps: {}, tab_state: 7 }) } as Response));
      const seen: unknown[] = [];
      renderHook(() => useDagTabStatus("th", "tab", ["tab"], 0, null, "bottom-up", undefined, undefined, (i) => { seen.push(i); }));
      await act(async () => { await Promise.resolve(); await Promise.resolve(); });
      expect(seen).toEqual([null]);
    });
  });
});

describe("useDagTabStatus: run_summary", () => {
  beforeEach(() => vi.useFakeTimers());
  afterEach(() => { vi.unstubAllGlobals(); vi.useRealTimers(); });

  it("reports the summary when it changes, null when the back end sends none", async () => {
    const bodies = [
      { steps: {}, tab_state: "running", run_summary: { status: "failed", run_index: 2, run_count: 2, steps_failed: 1 } },
      { steps: {}, tab_state: "running", run_summary: { status: "failed", run_index: 2, run_count: 2, steps_failed: 1 } },
      { steps: {} },
    ];
    let i = 0;
    vi.stubGlobal("fetch", vi.fn(async () => ({ ok: true, json: async () => bodies[Math.min(i++, 2)] }) as Response));
    const seen: Array<string | null> = [];
    renderHook(() =>
      useDagTabStatus("th", "tab", ["tab"], 0, null, "bottom-up", undefined, undefined, undefined,
        (s) => seen.push(s?.status ?? null)),
    );
    await act(async () => { await Promise.resolve(); await Promise.resolve(); });
    await act(async () => { await vi.advanceTimersByTimeAsync(2500); });
    await act(async () => { await vi.advanceTimersByTimeAsync(1300); });
    expect(seen).toEqual(["failed", null]);
  });
});

