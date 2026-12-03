import { describe, expect, it, vi } from "vitest";

import { runGraphExclusion, failedSamples, failureCountOf, failureCounts, withExcluded, withRemedy, type DecisionOffer } from "./run-decision";

const f = (step: string, key: string | null) => ({ step_id: step, sample_key: key, error_code: null, error_message: null });

describe("run-decision helpers", () => {
  it("names each failed sample once, in the order first met, and leaves out a failure without one", () => {
    const offer: DecisionOffer = { failed: [f("a", "S2"), f("b", "S2"), f("a", null), f("a", "S1")], skipped_steps: [], options: [] };
    expect(failedSamples(offer)).toEqual(["S2", "S1"]);
    expect(failedSamples(null)).toEqual([]);
  });

  it("counts one failure per offer that names the shard, and the current offer at least once", () => {
    const history = [
      { kind: "offered", pass: 1, action: null, detail: { failed: [{ step_id: "a", sample_key: "S2" }, { step_id: "a", sample_key: "S5" }] } },
      { kind: "decided", pass: 1, action: "retry_failed" },
      { kind: "offered", pass: 2, action: null, detail: { failed: [{ step_id: "a", sample_key: "S2" }] } },
    ];
    const offer: DecisionOffer = { failed: [f("a", "S2"), f("b", "S2")], skipped_steps: [], options: [] };
    const counts = failureCounts(offer, history);
    expect(failureCountOf(counts, f("a", "S2"))).toBe(2);
    expect(failureCountOf(counts, f("a", "S5"))).toBe(1);
    // same sample, another step: its own count, and it is in no offer of the log yet
    expect(failureCountOf(counts, f("b", "S2"))).toBe(1);
  });
});

describe("withExcluded (P5 bound to the run's manifest)", () => {
  const run = { manifest_id: "m1", version: 2 };
  it("adds the samples to the list the tab has, once each, whatever the case", () => {
    const r = withExcluded({ manifest_id: "m1", version: 2, excluded: ["s9", "S2"] }, run, ["S2", "S5"]);
    expect(r).toEqual({ ok: true, samples: { manifest_id: "m1", version: 2, excluded: ["s9", "S2", "S5"] } });
  });
  it("refuses a tab that moved to another manifest or version, and one that has none", () => {
    expect(withExcluded({ manifest_id: "m2", version: 2, excluded: [] }, run, ["S2"])).toEqual({ ok: false, outcome: "changed" });
    expect(withExcluded({ manifest_id: "m1", version: 3, excluded: [] }, run, ["S2"])).toEqual({ ok: false, outcome: "changed" });
    expect(withExcluded(undefined, run, ["S2"])).toEqual({ ok: false, outcome: "noSamples" });
  });
  it("refuses when the run's own manifest is not known: nothing is guessed", () => {
    expect(withExcluded({ manifest_id: "m1", version: 2 }, null, ["S2"])).toEqual({ ok: false, outcome: "changed" });
  });
});

describe("withRemedy (one remedy per tab)", () => {
  const info = (tabId: string) => ({ tabId, samples: ["S2"], run: { manifest_id: "m1", version: 1 } });
  it("a failure on B keeps A's, and B's success takes only B's away", () => {
    let m = withRemedy({}, "A", info("A"));
    m = withRemedy(m, "B", info("B"));
    expect(Object.keys(m).sort()).toEqual(["A", "B"]);
    m = withRemedy(m, "B", null);
    expect(Object.keys(m)).toEqual(["A"]);
    expect(withRemedy(m, "C", null)).toBe(m);
  });
});

describe("runGraphExclusion (DEC-103)", () => {
  it("a drop reported by the save channel is `changed` at once, while the read-back is still pending", async () => {
    let reads = 0;
    vi.stubGlobal("fetch", vi.fn(async () => {
      if (++reads === 1) {
        return { ok: true, status: 200, json: async () => ({ doc: { tabs: [{ tab_id: "A", panel: "bottom-up", samples: { manifest_id: "m1", version: 1, excluded: [] } }] }, version: 1 }) } as Response;
      }
      return new Promise<Response>(() => {}); // the read-back never answers
    }));
    const t0 = Date.now();
    const r = await runGraphExclusion(
      { threadId: "t1", tabId: "A", panel: "bottom-up", budgetMs: 4000, exclude: () => ({ outcome: "queued", dropped: Promise.resolve() }) },
      ["S7"], { manifest_id: "m1", version: 1 },
    );
    vi.unstubAllGlobals();
    expect(r).toBe("changed");
    expect(Date.now() - t0).toBeLessThan(1500);
  });

  it("once the drop has won, the read-back is not polled any more", async () => {
    let reads = 0;
    vi.stubGlobal("fetch", vi.fn(async () => {
      reads += 1;
      return { ok: true, status: 200, json: async () => ({ doc: { tabs: [{ tab_id: "A", panel: "bottom-up", samples: { manifest_id: "m1", version: 1, excluded: [] } }] }, version: 1 }) } as Response;
    }));
    const r = await runGraphExclusion(
      { threadId: "t1", tabId: "A", panel: "bottom-up", budgetMs: 20000, exclude: () => ({ outcome: "queued", dropped: new Promise<void>((res) => setTimeout(res, 50)) }) },
      ["S7"], { manifest_id: "m1", version: 1 },
    );
    const at = reads;
    await new Promise((res) => setTimeout(res, 1800)); // three polling periods
    vi.unstubAllGlobals();
    expect(r).toBe("changed");
    expect(reads).toBe(at);
  });
});

describe("accept_and_continue (L3-S6)", () => {
  it("supports verify offer fields and posts accept_and_continue with optional reason", async () => {
    let sentBody: unknown = null;
    const fetchMock = vi.fn(async (_input: RequestInfo | URL, init?: RequestInit) => {
      sentBody = JSON.parse(String(init?.body ?? "{}"));
      return {
        ok: true,
        status: 200,
        json: async () => ({ ok: true, pass: 2, repeat: false }),
      } as Response;
    });
    vi.stubGlobal("fetch", fetchMock);
    const { postDecision } = await import("./run-decision");
    const res = await postDecision("jg-v", "accept_and_continue", 1, { reason: "accepted QC threshold" });
    vi.unstubAllGlobals();
    expect(res).toEqual({ ok: true, pass: 2 });
    expect(sentBody).toEqual({
      action: "accept_and_continue",
      expect_pass: 1,
      actor: "user",
      reason: "accepted QC threshold",
    });
  });
});
