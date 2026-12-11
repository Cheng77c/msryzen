// P5-C0: /dag-tab-status through the real polling hook (kept apart: the hook's module
// mocks the tool registry, which contracts.test.tsx uses for real).
import { act, renderHook } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { noteRev } from "@/lib/tool-registry/registry";
import { useDagTabStatus, type TabRunState, type TabStatusInfo } from "@/components/thread/panels/bottom-up/hooks/useDagTabStatus";
import { runStateOf } from "@/components/thread/panels/workbench/lib/graphTabs";
import { answer, only } from "./load";

vi.mock("@/lib/tool-registry/registry", () => ({ noteRev: vi.fn() }));

describe("GET /dag-tab-status", () => {
  beforeEach(() => vi.useFakeTimers());
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.useRealTimers();
    vi.mocked(noteRev).mockClear();
  });

  it.each([...only("dag-tab-status"), ...only("dag-tab-status", true)].map((f) => [f.id, f] as const))(
    "%s: every step, its status and files, the run and the revision arrive",
    async (_id, f) => {
      vi.stubGlobal("fetch", vi.fn(answer(f)));
      let run: TabRunState | null = null;
      let tab: TabStatusInfo | null | undefined;
      const { result } = renderHook(() =>
        useDagTabStatus("t-c", "tab-c", ["tab-c"], 0, null, "bottom-up", undefined, (r) => { run = r; }, (i) => { tab = i; }),
      );
      await act(async () => { await Promise.resolve(); await Promise.resolve(); });
      const steps = Object.entries(f.response.steps) as [string, Record<string, unknown>][];
      expect([...result.current.keys()].sort()).toEqual(steps.map(([k]) => k).sort());
      for (const [id, s] of steps) {
        const got = result.current.get(id)!;
        expect(got.node_id).toBe(s.node_id);
        expect(got.status).toBe(s.status);
        // a current-shape fixture must carry every field the client reads; only an older
        // back end's may leave them out (the client then fills its defaults)
        expect(got.output_files).toEqual(f.legacy ? (s.output_files ?? []) : s.output_files);
        expect(got.error_message).toBe(f.legacy ? (s.error_message ?? null) : s.error_message);
        expect(got.resolved_inputs).toEqual(f.legacy ? (s.resolved_inputs ?? []) : s.resolved_inputs);
        expect(got.queued).toBe(s.queued === true ? true : undefined);
        // P5-N2: the back end's own step state and shard counts arrive as sent; an older back end sends neither
        expect(got.state).toBe(s.state);
        expect(got.shard_counts).toEqual(s.shards);
        expect(got.verification).toEqual(s.verification);
      }
      if (f.legacy) expect(tab).toBeNull();
      else expect(tab).toEqual({
        tab_state: f.response.tab_state, state_rev: f.response.state_rev, tab_closed: f.response.tab_closed,
        ...(f.response.inconsistent ? { inconsistent: true } : {}),
      });
      if (f.legacy) expect(noteRev).not.toHaveBeenCalled();
      else expect(noteRev).toHaveBeenCalledWith(f.response.registry_rev);   // never the state revision
      if (!f.legacy) expect(f.response).toHaveProperty("run");
      const r = f.response.run;
      if (r) expect(run).toMatchObject({ job_group_id: r.job_group_id, state: r.state, ...(r.decision ? { decision: r.decision } : {}) });
      else expect(run).toBeNull();
    },
  );

  // Table A, as the tab's dot reads it: the fixture is the back end's real answer, the dot what the user sees.
  const DOT: Record<string, string | null> = {
    "dag-tab-status/empty": null,                       // A2 idle
    "dag-tab-status/latest-per-step": null,             // A3 completed, from the nodes
    "dag-tab-status/needs-decision": "decision",        // A8
    "dag-tab-status/queued-and-stale": "running",       // A3 a live step
    "dag-tab-status/unplaced-step": "failed",           // A10: the run with a refused step is FAILED (its runs row)
    "dag-tab-status/run-queued": null,                  // A4 on the run table, no node yet: no dot, as before
    "dag-tab-status/run-running-no-node": "recorded",   // A6: recorded as running, nothing live to show
    "dag-tab-status/run-cancelling": "running",         // A7 with a node still going
    "dag-tab-status/failed-shards": "failed",           // A10 / C3
    "dag-tab-status/partial-shards": "recorded",        // A6 + C5: between shards
    "dag-tab-status/run-interrupted": null,             // interrupted run ends cleanly with no live dot
    "dag-tab-status/verified-steps": null,              // completed steps carrying verification status
  };
  it.each(only("dag-tab-status").map((f) => [f.id, f] as const))("%s: the dot follows the back end's tab state", async (id, f) => {
    expect(Object.keys(DOT)).toContain(id);   // a fixture without a row here is a state the table does not cover
    vi.stubGlobal("fetch", vi.fn(answer(f)));
    let tab: TabStatusInfo | null | undefined;
    const { result } = renderHook(() =>
      useDagTabStatus("t-c", "tab-c", ["tab-c"], 0, null, "bottom-up", undefined, undefined, (i) => { tab = i; }),
    );
    await act(async () => { await Promise.resolve(); await Promise.resolve(); });
    expect(runStateOf(result.current, new Set(), tab?.tab_state)).toBe(DOT[id]);
  });

  // The old-shape twin of every current fixture (the added fields cut away): the front end must
  // still draw what it drew before the back end said anything about tab state.
  const stripped = (r: Record<string, unknown>) => {
    const steps = Object.fromEntries(Object.entries(r.steps as Record<string, Record<string, unknown>>).map(
      ([k, v]) => [k, Object.fromEntries(Object.entries(v).filter(([f]) => !["state", "shards", "reused", "reason", "stale", "raw"].includes(f)))]));
    return { steps, rev: r.rev, run: r.run };
  };
  const OLD_DOT: Record<string, string | null> = {
    "dag-tab-status/latest-per-step": null,
    "dag-tab-status/queued-and-stale": "running",   // PENDING counts as in flight
    "dag-tab-status/run-cancelling": "running",     // CANCEL_REQUESTED counts as in flight
    "dag-tab-status/failed-shards": "failed",
    "dag-tab-status/partial-shards": null,
  };
  it.each(only("dag-tab-status").filter((f) => f.id in OLD_DOT).map((f) => [f.id, f] as const))(
    "%s, answered by an older back end: the old derivation still draws the dot", async (id, f) => {
    const old = { ...f, legacy: true, response: stripped(f.response) };
    vi.stubGlobal("fetch", vi.fn(answer(old)));
    let tab: TabStatusInfo | null | undefined;
    const { result } = renderHook(() =>
      useDagTabStatus("t-c", "tab-c", ["tab-c"], 0, null, "bottom-up", undefined, undefined, (i) => { tab = i; }),
    );
    await act(async () => { await Promise.resolve(); await Promise.resolve(); });
    expect(tab).toBeNull();
    const ids = new Set([...result.current.keys()]);
    expect(runStateOf(result.current, ids, tab?.tab_state)).toBe(OLD_DOT[id]);
  });

  // The back end sends the registry revision twice (`rev`, kept as an alias, and `registry_rev`); every
  // real answer has them equal, so one that differs is made here: the front end must take registry_rev.
  it("a differing rev and registry_rev: the registry is told registry_rev", async () => {
    const f = only("dag-tab-status").find((x) => x.id === "dag-tab-status/latest-per-step")!;
    const twisted = { ...f, response: { ...f.response, rev: "old-alias", registry_rev: "the-registry" } };
    vi.stubGlobal("fetch", vi.fn(answer(twisted)));
    renderHook(() => useDagTabStatus("t-c", "tab-c", ["tab-c"]));
    await act(async () => { await Promise.resolve(); await Promise.resolve(); });
    expect(noteRev).toHaveBeenCalledWith("the-registry");
    expect(noteRev).not.toHaveBeenCalledWith("old-alias");
  });
});
