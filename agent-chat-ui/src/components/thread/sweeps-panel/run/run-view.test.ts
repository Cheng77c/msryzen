import { describe, expect, it } from "vitest";
import { cycles, finishedResults, inputs, jointStatus } from "./fixtures.test";
import { buildRows, diffConfig, fmtP, parseScheduleEvent, primaryTrial, toRunView } from "./run-view";

describe("toRunView · engine 3 joint run", () => {
  const view = toRunView(inputs());
  const byId = Object.fromEntries(view.trials.map((t) => [t.trialId, t]));

  it("verdicts mirror the backend's paired rules", () => {
    expect(byId["t-base"].verdict).toBe("baseline");
    expect(byId["t-1"].verdict).toBe("resolved_gain");
    expect(byId["t-2"].verdict).toBe("noise");
    expect(byId["t-3"].verdict).toBe("suggestive_gain");
    expect(byId["t-4"].verdict).toBe("suspect_gain");
  });

  it("changes are relative to the parent and grouped by tool, TopFD first", () => {
    expect(byId["t-1"].changes).toEqual([{ tool: "toppic", param: "num_shift", from: undefined, to: 2 }]);
    expect(byId["t-3"].changes).toEqual([{ tool: "topfd", param: "max_charge", from: undefined, to: 40 }]);
    expect(byId["t-1"].delta).toBe(8);
  });

  it("records TopFD reuse vs rerun", () => {
    expect(byId["t-1"].reusedTopfd).toBe(true);
    expect(byId["t-3"].ranTopfd).toBe(true);
  });

  it("incumbent steps only on a supported gain, never on a suspect one", () => {
    expect(view.trials.filter((t) => t.becameIncumbent).map((t) => t.trialId)).toEqual(["t-base", "t-1", "t-3"]);
    expect(byId["t-3"].isIncumbent).toBe(true);
  });

  it("running headline is the change vs baseline on the selection half", () => {
    const h = view.summary.headline;
    expect(h.kind).toBe("delta");
    expect(h.value).toBe(15);
    expect(h.selectionHalf).toBe(true);
    expect(view.summary.trust.suspectTrials).toBe(1);
  });

  it("schedule position: TopFD block, switch after the remaining patience", () => {
    expect(view.summary.block).toMatchObject({ tool: "topfd", cycleInVisit: 2, stall: 1, leftBeforeSwitch: 1, other: "toppic" });
  });

  it("stream is newest first with schedule events after their cycle", () => {
    const kinds = view.events.map((e) => (e.kind === "cycle" ? `c${e.cycleId}` : e.kind));
    expect(kinds).toEqual(["c4", "c3", "c2", "schedule", "c1", "baseline"]);
    const c4 = view.events[0];
    expect(c4.kind === "cycle" && c4.inProgress).toBe(true);
    const c1 = view.events.find((e) => e.kind === "cycle" && e.cycleId === 1);
    expect(c1?.kind === "cycle" && c1.trials.map((t) => t.trialId)).toEqual(["t-1", "t-2"]);
  });

  it("findings carry the note without its evidence line", () => {
    const v = toRunView(inputs());
    const f = Object.fromEntries(v.findings.map((x) => [x.entryId, x]));
    expect(f.e1.body).toBe("num_shift 1→2 有效");
  });
});

describe("toRunView · finished", () => {
  it("headline becomes the full-data rerun of the adopted configuration", () => {
    const v = toRunView(
      inputs({ status: jointStatus({ state: "COMPLETED", finished_at: "2026-10-02T09:00:00Z" }), results: finishedResults("tuned"), cycles: cycles(4, false) }),
    );
    expect(v.summary.headline).toMatchObject({ kind: "final", value: 84, decision: "tuned" });
    expect(v.summary.block).toBeNull();
    expect(v.events[0]).toMatchObject({ kind: "outcome", stopReason: "converged", decision: "tuned" });
  });

  it("defaults kept: still reports the full-data count, decision default", () => {
    const v = toRunView(inputs({ status: jointStatus({ state: "COMPLETED" }), results: finishedResults("default") }));
    expect(v.summary.headline).toMatchObject({ kind: "final", value: 61, decision: "default" });
  });
});

describe("toRunView · legacy run without a ledger", () => {
  it("falls back to best count and hypothesis knob per cycle", () => {
    const v = toRunView({
      ...inputs(),
      status: jointStatus({ engine: null, baseline_pfm: null, mode: null, scheduler: null, best_proteoform_pass_count: 63 }),
      trials: { trials: [], effects: [], evidence: {} },
      hypotheses: [
        { hypothesis_id: "H1", first_seen_cycle: 1, first_seen_at: "", knob: "num_shift", claim: "", mechanism: "",
          expected_direction: "up", expected_pct: 5, falsifier: "", confidence: 0.5,
          verdicts: [{ cycle_id: 1, verdict: "confirmed", effect_size_pct: 7.9 }] },
      ],
    });
    expect(v.summary.headline).toMatchObject({ kind: "best", value: 63 });
    const c1 = v.events.find((e) => e.kind === "cycle" && e.cycleId === 1);
    expect(c1).toMatchObject({ legacyKnob: "num_shift", legacyVerdict: "confirmed" });
  });
});

describe("helpers", () => {
  it("parses scheduler log lines", () => {
    expect(parseScheduleEvent("end toppic visit (fruitless) → topfd")).toEqual({ type: "switch", from: "toppic", outcome: "fruitless", to: "topfd" });
    expect(parseScheduleEvent("end topfd visit (fruitless) → all blocks exhausted")).toMatchObject({ to: null });
    expect(parseScheduleEvent("revive toppic after topfd improved")).toEqual({ type: "revive", tool: "toppic", after: "topfd" });
    expect(parseScheduleEvent("topfd exhausted: no candidate left")).toEqual({ type: "exhausted", tool: "topfd" });
    expect(parseScheduleEvent("something else")).toEqual({ type: "raw", text: "something else" });
  });

  it("diffs ignore private keys and identical values", () => {
    expect(diffConfig({ toppic: { a: 1, _k: 2 } }, { toppic: { a: 1 } })).toEqual([]);
  });

  it("formats p values", () => {
    expect(fmtP(0.0004)).toBe("<0.001");
    expect(fmtP(0.04)).toBe("0.04");
    expect(fmtP(undefined)).toBe("—");
  });
});

describe("buildRows · folding and filters", () => {
  const cyc = (id: number, over: Record<string, unknown> = {}) => ({
    kind: "cycle" as const, key: `c-${id}`, cycleId: id, status: "ok", startedAt: "2026-10-02T06:00:00Z",
    finishedAt: "2026-10-02T06:10:00Z", inProgress: false, block: null, improved: false, trials: [], ...over,
  });
  // newest first: 7 in progress, 6 improved, 5 4 3 quiet, switch event, 2 quiet, 1 improved
  const events = [
    cyc(7, { inProgress: true, finishedAt: null }), cyc(6, { improved: true }), cyc(5), cyc(4), cyc(3),
    { kind: "schedule" as const, key: "s-0", cycleId: 2, event: { type: "raw" as const, text: "x" } },
    cyc(2), cyc(1, { improved: true }),
  ];

  it("folds runs of two or more quiet rounds; single quiet rounds and events stay", () => {
    const rows = buildRows(events, "all");
    expect(rows.map((r) => (r.type === "fold" ? `f${r.from}-${r.to}` : r.type === "event" ? "ev" : `r${r.e.cycleId}`)))
      .toEqual(["r7", "r6", "f3-5", "ev", "r2", "r1"]);
  });

  it("degraded rounds break a fold and stay visible", () => {
    const rows = buildRows([cyc(4), cyc(3, { status: "degraded" }), cyc(2), cyc(1)], "all");
    expect(rows.map((r) => r.type)).toEqual(["round", "round", "fold"]);
  });

  it("filters", () => {
    const ids = (f: Parameters<typeof buildRows>[1]) =>
      buildRows(events, f).map((r) => (r.type === "round" ? r.e.cycleId : r.type));
    expect(ids("improved")).toEqual([6, 1]);
    expect(ids("rejected")).toEqual([5, 4, 3, 2]);
    expect(ids("events")).toEqual(["event"]);
  });

  it("primary trial of a round is the new incumbent", () => {
    const v = toRunView(inputs());
    const c1 = v.events.find((e) => e.kind === "cycle" && e.cycleId === 1);
    expect(c1?.kind === "cycle" && primaryTrial(c1.trials)?.trialId).toBe("t-1");
    expect(c1?.kind === "cycle" && c1.improved).toBe(true);
  });

  it("a directive becomes an event at the first round that started after it", () => {
    const v = toRunView(inputs({ steering: [{ ts: "2026-10-02T07:10:00Z", directive: "改试 TopFD" }] }));
    const i = v.events.findIndex((e) => e.kind === "steer");
    expect(v.events[i]).toMatchObject({ kind: "steer", cycleId: 3, directive: "改试 TopFD" });
    expect(v.events[i + 1]).toMatchObject({ kind: "cycle", cycleId: 2 });
  });
});
