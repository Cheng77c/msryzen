// P5-W2 — design table 2.4 (front-end state machine), one test per cell.
// States: IDLE, DEBOUNCE, IN_FLIGHT, BACKOFF, FOLD, FAILED, LOAD_ERROR. The table itself is data
// (CELLS below); every cell that is not "-" names the test that covers it, and the last block
// fails for any cell without a test or any test without a cell (no combination outside the table).
import { act, cleanup, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { FLUSH_RETRY_DELAYS_MS } from "@/hooks/use-graph-doc-sync";
import { fakeServer, mkDoc, mkTab } from "./fake-server";
import { mount, patchOnly, settle, sleep } from "./harness";

const STATES = ["IDLE", "DEBOUNCE", "IN_FLIGHT", "BACKOFF", "FOLD", "FAILED", "LOAD_ERROR"] as const;
type State = (typeof STATES)[number];
const EVENTS = [
  "edit", "timer", "200", "409", "transport", "poll", "saveNow", "retrySave", "switch", "readFail",
  "replayHit", "4xx", "failedPoll", "closedByAdoption", "closeReopen", "switchTab",
] as const;
type Event = (typeof EVENTS)[number];
/** Design 2.4 as data: the cell's test id, or "-" where the design has no transition. */
const CELLS: Record<Event, Partial<Record<State, string>> & { all?: string }> = {
  edit: { IDLE: "edit/IDLE", DEBOUNCE: "edit/DEBOUNCE", IN_FLIGHT: "edit/IN_FLIGHT", BACKOFF: "edit/BACKOFF", FOLD: "edit/FOLD", FAILED: "edit/FAILED", LOAD_ERROR: "edit/LOAD_ERROR" },
  timer: { DEBOUNCE: "timer/DEBOUNCE", IN_FLIGHT: "timer/IN_FLIGHT" },
  "200": { IN_FLIGHT: "200/IN_FLIGHT" },
  "409": { IN_FLIGHT: "409/IN_FLIGHT" },
  transport: { IN_FLIGHT: "transport/IN_FLIGHT", BACKOFF: "transport/BACKOFF" },
  poll: { IDLE: "poll/IDLE", DEBOUNCE: "poll/DEBOUNCE", IN_FLIGHT: "poll/IN_FLIGHT", BACKOFF: "poll/BACKOFF", FOLD: "poll/FOLD", FAILED: "poll/FAILED", LOAD_ERROR: "poll/LOAD_ERROR" },
  saveNow: { DEBOUNCE: "saveNow/DEBOUNCE", IN_FLIGHT: "saveNow/IN_FLIGHT", BACKOFF: "saveNow/BACKOFF", FAILED: "saveNow/FAILED", LOAD_ERROR: "saveNow/LOAD_ERROR" },
  retrySave: { FAILED: "retrySave/FAILED" },
  switch: { all: "switch/all" },
  readFail: { LOAD_ERROR: "readFail/LOAD_ERROR" },
  replayHit: { IN_FLIGHT: "replayHit/IN_FLIGHT", BACKOFF: "replayHit/BACKOFF" },
  "4xx": { IN_FLIGHT: "4xx/IN_FLIGHT" },
  failedPoll: { FAILED: "failedPoll/FAILED" },
  closedByAdoption: { all: "closedByAdoption/all" },
  closeReopen: { all: "closeReopen/all" },
  switchTab: { all: "switchTab/all" },
};
const covered = new Set<string>();
const cell = (id: string, fn: () => Promise<void>, timeout = 15000) => {
  covered.add(id);
  it(id, async () => {
    await fn();
    await settle(150);
    patchOnly();
  }, timeout);
};

const doc2 = () => mkDoc([mkTab("A"), mkTab("B")]);
const titles = (s: ReturnType<typeof fakeServer>) => s.patches().flatMap((p) => p.body.ops.map((o: { fields?: { title?: string } }) => o.fields?.title));

let saved: number[];
beforeEach(() => {
  vi.unstubAllGlobals();
  saved = [...FLUSH_RETRY_DELAYS_MS];
  FLUSH_RETRY_DELAYS_MS.splice(0, 3, 20, 40, 60); // the cells, not the clock; the real values are pinned below
});
afterEach(() => {
  cleanup();
  FLUSH_RETRY_DELAYS_MS.splice(0, 3, ...saved);
  vi.useRealTimers();
});

describe("2.4 — local edit", () => {
  cell("edit/IDLE", async () => {
    const s = fakeServer(doc2());
    const h = await mount(s);
    act(() => h.result.current.patchTab("A", { title: "a1" }));
    expect(s.patches()).toHaveLength(0); // DEBOUNCE: nothing sent yet
    await h.flushed();
    expect(s.patches()).toHaveLength(1);
    expect(s.patches()[0].body.ops).toMatchObject([{ op: "set_fields", tab_id: "A", fields: { title: "a1" } }]);
    expect(s.tab("A")?.title).toBe("a1");
  });
  cell("edit/DEBOUNCE", async () => {
    const s = fakeServer(doc2());
    const h = await mount(s);
    act(() => h.result.current.patchTab("A", { title: "a1" }));
    await settle(60);
    act(() => h.result.current.patchTab("A", { title: "a2" })); // resets the timer, coalesced
    await settle(60);
    expect(s.patches()).toHaveLength(0);
    await h.flushed();
    expect(s.patches()).toHaveLength(1);
    expect(titles(s)).toEqual(["a2"]);
  });
  cell("edit/IN_FLIGHT", async () => {
    const s = fakeServer(doc2());
    const h = await mount(s);
    const release = s.gate();
    act(() => h.result.current.patchTab("A", { title: "a1" }));
    await settle(150); // in flight, held
    act(() => h.result.current.patchTab("A", { title: "a2" }));
    await settle(150);
    expect(s.patches()).toHaveLength(1); // single flight: the second edit waits (requeued)
    release();
    await h.flushed(300);
    expect(s.patches()).toHaveLength(2);
    expect(titles(s)).toEqual(["a1", "a2"]);
    expect(s.tab("A")?.title).toBe("a2");
    expect(h.result.current.notice).toBeNull(); // our own earlier write is not "changed elsewhere"
  });
  cell("edit/BACKOFF", async () => {
    const s = fakeServer(doc2());
    let n = 0;
    s.state.fault = () => (++n <= 2 ? "500" : null);
    const h = await mount(s);
    act(() => h.result.current.patchTab("A", { title: "a1" }));
    await settle(130); // first try failed, backing off
    act(() => h.result.current.patchTab("B", { title: "b1" }));
    await h.flushed(400);
    // the retries resend the first batch unchanged; the new edit goes in a later request
    const bodies = s.patches().map((p) => p.raw);
    expect(bodies[0]).toBe(bodies[1]);
    expect(bodies[0]).toBe(bodies[2]);
    expect(s.tab("A")?.title).toBe("a1");
    expect(s.tab("B")?.title).toBe("b1");
  });
  cell("edit/FOLD", async () => {
    // FOLD is synchronous: an edit made right after a 409 is kept and sent afterwards
    const s = fakeServer(doc2());
    const h = await mount(s);
    s.write((d) => { d.tabs[0].title = "theirs"; });
    const release = s.gate();
    act(() => h.result.current.patchTab("A", { title: "mine" }));
    await settle(150);
    release();
    await settle(5);
    act(() => h.result.current.patchTab("A", { steps: [{ step_id: "s", tool: "t" }] }));
    await h.flushed(300);
    expect(s.tab("A")?.title).toBe("theirs");
    expect(s.tab("A")?.steps).toEqual([{ step_id: "s", tool: "t" }]);
  });
  cell("edit/FAILED", async () => {
    const s = fakeServer(doc2());
    let down = true;
    s.state.fault = () => (down ? "500" : null);
    const h = await mount(s);
    act(() => h.result.current.patchTab("A", { title: "a1" }));
    await h.flushed(400);
    expect(h.result.current.saveError).toBe(true);
    down = false;
    act(() => h.result.current.patchTab("B", { title: "b1" })); // → DEBOUNCE (retry)
    await h.flushed(300);
    expect(h.result.current.saveError).toBe(false);
    expect(s.tab("A")?.title).toBe("a1");
    expect(s.tab("B")?.title).toBe("b1");
  });
  cell("edit/LOAD_ERROR", async () => {
    const s = fakeServer(doc2());
    const fn = s.install();
    fn.mockImplementationOnce(async () => ({ ok: false, status: 500, json: async () => ({}) }) as Response);
    const h = await mount(s, "t-1", false);
    expect(h.result.current.loadError).toBe(true);
    act(() => h.result.current.patchTab("A", { title: "x" }));
    act(() => { h.result.current.addTab(); });
    await h.flushed(300);
    expect(s.patches()).toHaveLength(0);
    expect(s.puts()).toHaveLength(0);
  });
});

describe("2.4 — timer", () => {
  cell("timer/DEBOUNCE", async () => {
    const s = fakeServer(doc2());
    const h = await mount(s);
    act(() => h.result.current.patchTab("A", { title: "a1" }));
    await settle(60);
    expect(s.patches()).toHaveLength(0);
    await settle(80);
    expect(s.patches()).toHaveLength(1);
  });
  cell("timer/IN_FLIGHT", async () => {
    const s = fakeServer(doc2());
    const h = await mount(s);
    const release = s.gate();
    act(() => h.result.current.patchTab("A", { title: "a1" }));
    await settle(150);
    act(() => h.result.current.patchTab("B", { title: "b1" }));
    await settle(300); // its timer fires while the first request is in flight
    expect(s.patches()).toHaveLength(1);
    release();
    await h.flushed(300);
    expect(s.patches()).toHaveLength(2);
  });
});

describe("2.4 — answers", () => {
  cell("200/IN_FLIGHT", async () => {
    const s = fakeServer(doc2());
    const h = await mount(s);
    act(() => h.result.current.patchTab("A", { title: "a1" }));
    await h.flushed();
    // the answer's document is absorbed: the next write is based on the tab's new revision
    act(() => h.result.current.patchTab("A", { title: "a2" }));
    await h.flushed();
    expect(s.patches()[1].body.ops[0].base_rev).toBe(s.patches()[0].answer!.doc.tabs[0].rev);
    expect(s.patches()[1].status).toBe(200);
    expect(h.result.current.saveError).toBe(false);
    expect(h.result.current.notice).toBeNull();
  });
  cell("409/IN_FLIGHT", async () => {
    const s = fakeServer(doc2());
    const h = await mount(s);
    s.write((d) => { d.tabs[0].title = "theirs"; });
    act(() => h.result.current.patchTab("A", { title: "mine" }));
    await h.flushed(300);
    expect(s.patches()).toHaveLength(1); // folded at once: no "retry three times"
    expect(s.patches()[0].status).toBe(409);
    expect(h.result.current.doc!.tabs.find((t) => t.tab_id === "A")!.title).toBe("theirs");
    expect(h.result.current.notice).toMatchObject({ kind: "changed", tabId: "A" });
    await h.flushed(300);
    expect(s.patches()).toHaveLength(1); // nothing left to write
  });
  cell("transport/IN_FLIGHT", async () => {
    const s = fakeServer(doc2());
    let n = 0;
    s.state.fault = () => (++n === 1 ? "network" : null);
    const h = await mount(s);
    act(() => h.result.current.patchTab("A", { title: "a1" }));
    await h.flushed(300);
    expect(s.patches()).toHaveLength(2);
    expect(s.patches()[0].raw).toBe(s.patches()[1].raw); // same op_id, same content
    expect(s.tab("A")?.title).toBe("a1");
  });
  cell("transport/BACKOFF", async () => {
    const s = fakeServer(doc2());
    s.state.fault = () => "busy";
    const h = await mount(s);
    act(() => h.result.current.patchTab("A", { title: "a1" }));
    await h.flushed(500);
    expect(s.patches()).toHaveLength(4); // the try and three retries, then FAILED
    expect(new Set(s.patches().map((p) => p.raw)).size).toBe(1);
    expect(h.result.current.saveError).toBe(true);
    expect(h.result.current.doc!.tabs.find((t) => t.tab_id === "A")!.title).toBe("a1"); // kept
  });
});

describe("2.4 — poll", () => {
  const agentWrites = (s: ReturnType<typeof fakeServer>) => s.write((d) => { d.tabs[1].title = "agent"; });
  cell("poll/IDLE", async () => {
    const s = fakeServer(doc2());
    const h = await mount(s);
    act(() => h.result.current.setActiveTabId("B"));
    agentWrites(s);
    await h.poll();
    expect(h.result.current.doc!.tabs[1].title).toBe("agent");
    expect(h.result.current.activeTabId).toBe("B"); // window-local state untouched
  });
  cell("poll/DEBOUNCE", async () => {
    const s = fakeServer(doc2());
    const h = await mount(s);
    act(() => h.result.current.patchTab("A", { title: "a1" }));
    agentWrites(s);
    await h.poll();
    expect(h.result.current.doc!.tabs[1].title).toBe("B");
    expect(h.result.current.doc!.tabs[0].title).toBe("a1");
  });
  cell("poll/IN_FLIGHT", async () => {
    const s = fakeServer(doc2());
    const h = await mount(s);
    const release = s.gate();
    act(() => h.result.current.patchTab("A", { title: "a1" }));
    await settle(150);
    s.write((d) => { d.tabs[1].title = "agent"; d.tabs[0].steps = [{ step_id: "x", tool: "y" }]; });
    await h.poll();
    expect(h.result.current.doc!.tabs[0].steps).toEqual([]); // not adopted while in flight
    release();
    await h.flushed(300);
    expect(h.result.current.doc!.tabs[1].title).toBe("agent"); // the answer carried it
  });
  cell("poll/BACKOFF", async () => {
    const s = fakeServer(doc2());
    let n = 0;
    s.state.fault = () => (++n <= 1 ? "500" : null);
    FLUSH_RETRY_DELAYS_MS.splice(0, 1, 300);
    const h = await mount(s);
    act(() => h.result.current.patchTab("A", { title: "a1" }));
    await settle(150);
    agentWrites(s);
    await h.poll();
    expect(h.result.current.doc!.tabs[1].title).toBe("B");
    await h.flushed(500);
    expect(s.tab("A")?.title).toBe("a1");
  });
  cell("poll/FOLD", async () => {
    // FOLD happens inside the answer's synchronous step: a poll that started before it is dropped
    const s = fakeServer(doc2());
    const h = await mount(s);
    s.write((d) => { d.tabs[0].title = "theirs"; });
    const release = s.gate();
    act(() => h.result.current.patchTab("A", { title: "mine" }));
    await settle(150);
    const before = s.state.version;
    h.rerender({ id: "t-1", n: 99 }); // a poll in the air while the 409 lands
    release();
    await h.flushed(300);
    expect(s.state.version).toBe(before);
    expect(h.result.current.doc!.tabs[0].title).toBe("theirs");
  });
  cell("poll/FAILED", async () => {
    const s = fakeServer(doc2());
    s.state.fault = () => "500";
    const h = await mount(s);
    act(() => h.result.current.patchTab("A", { title: "a1" }));
    await h.flushed(400);
    expect(h.result.current.saveError).toBe(true);
    agentWrites(s);
    await h.poll();
    expect(h.result.current.doc!.tabs[0].title).toBe("a1"); // the held edit is not overwritten
  });
  cell("poll/LOAD_ERROR", async () => {
    const s = fakeServer(doc2());
    const fn = s.install();
    fn.mockImplementationOnce(async () => ({ ok: false, status: 500, json: async () => ({}) }) as Response);
    const h = await mount(s, "t-1", false);
    expect(h.result.current.loadError).toBe(true);
    await h.poll();
    expect(h.result.current.doc).toBeNull(); // a poll never stands in for the failed first read
    expect(h.result.current.loadError).toBe(true);
  });
});

describe("2.4 — saveNow / retrySave", () => {
  cell("saveNow/DEBOUNCE", async () => {
    const s = fakeServer(doc2());
    const h = await mount(s);
    act(() => h.result.current.patchTab("A", { title: "a1" }));
    let r: Awaited<ReturnType<typeof h.result.current.saveNow>> | undefined;
    await act(async () => { r = await h.result.current.saveNow(); });
    expect(r).toMatchObject({ ok: true, version: s.state.version });
    expect(s.patches()).toHaveLength(1);
  });
  cell("saveNow/IN_FLIGHT", async () => {
    const s = fakeServer(doc2());
    const h = await mount(s);
    const release = s.gate();
    act(() => h.result.current.patchTab("A", { title: "a1" }));
    await settle(150);
    act(() => h.result.current.patchTab("A", { title: "a2" }));
    let r: Awaited<ReturnType<typeof h.result.current.saveNow>> | undefined;
    const p = h.result.current.saveNow().then((x) => { r = x; });
    await settle(50);
    release();
    await act(async () => { await p; });
    expect(r?.ok).toBe(true);
    expect(s.tab("A")?.title).toBe("a2"); // waited for the request in flight, then sent the rest
  });
  cell("saveNow/BACKOFF", async () => {
    const s = fakeServer(doc2());
    let n = 0;
    s.state.fault = () => (++n <= 2 ? "busy" : null);
    const h = await mount(s);
    act(() => h.result.current.patchTab("A", { title: "a1" }));
    await settle(130);
    let r: Awaited<ReturnType<typeof h.result.current.saveNow>> | undefined;
    await act(async () => { r = await h.result.current.saveNow(); });
    expect(r?.ok).toBe(true);
    expect(s.tab("A")?.title).toBe("a1");
  });
  cell("saveNow/FAILED", async () => {
    const s = fakeServer(doc2());
    s.state.fault = () => "500";
    const h = await mount(s);
    act(() => h.result.current.patchTab("A", { title: "a1" }));
    await h.flushed(400);
    const sent = s.patches().length;
    let r: Awaited<ReturnType<typeof h.result.current.saveNow>> | undefined;
    await act(async () => { r = await h.result.current.saveNow(); });
    expect(r?.ok).toBe(false);
    expect(s.patches()).toHaveLength(sent); // not sent again
  });
  cell("saveNow/LOAD_ERROR", async () => {
    const s = fakeServer(doc2());
    const fn = s.install();
    fn.mockImplementationOnce(async () => ({ ok: false, status: 500, json: async () => ({}) }) as Response);
    const h = await mount(s, "t-1", false);
    let r: Awaited<ReturnType<typeof h.result.current.saveNow>> | undefined;
    act(() => h.result.current.patchTab("A", { title: "x" }));
    await act(async () => { r = await h.result.current.saveNow(); });
    expect(s.patches()).toHaveLength(0);
    expect(r?.ok).toBe(false); // an unreadable graph is never reported as stored
  });
  cell("retrySave/FAILED", async () => {
    const s = fakeServer(doc2());
    let down = true;
    s.state.fault = () => (down ? "500" : null);
    const h = await mount(s);
    act(() => h.result.current.patchTab("A", { title: "a1" }));
    await h.flushed(400);
    down = false;
    await act(async () => { await h.result.current.retrySave(); });
    expect(h.result.current.saveError).toBe(false);
    expect(s.tab("A")?.title).toBe("a1");
    const last = s.patches().at(-1)!;
    expect(last.raw).toBe(s.patches()[0].raw); // the unanswered batch, byte for byte
  });
});

describe("2.4 — thread switch, read failure", () => {
  cell("switch/all", async () => {
    const s = fakeServer(doc2());
    const h = await mount(s);
    const release = s.gate();
    act(() => h.result.current.patchTab("A", { title: "a1" }));
    await settle(150);
    act(() => h.result.current.patchTab("B", { title: "b-pending" }));
    h.switchThread("t-2");
    await settle(50);
    release();
    await settle(400);
    // the answer for t-1 is dropped and the pending edit is not written into t-2
    expect(s.patches().every((p) => p.body.thread_id === "t-1")).toBe(true);
    expect(s.patches()).toHaveLength(1);
  });
  cell("readFail/LOAD_ERROR", async () => {
    const s = fakeServer(doc2());
    const fn = s.install();
    fn.mockImplementationOnce(async () => ({ ok: false, status: 500, json: async () => ({}) }) as Response);
    const h = await mount(s, "t-1", false);
    expect(h.result.current.loadError).toBe(true);
    await act(async () => { await h.result.current.retryLoad(); });
    expect(h.result.current.loadError).toBe(false);
    act(() => h.result.current.patchTab("A", { title: "a1" }));
    await h.flushed();
    expect(s.tab("A")?.title).toBe("a1");
  });
});

describe("2.4 — replay, rejection, recovery", () => {
  cell("replayHit/IN_FLIGHT", async () => {
    const s = fakeServer(doc2());
    let n = 0;
    s.state.fault = () => (++n === 1 ? "drop" : null); // committed, answer lost
    const h = await mount(s);
    act(() => h.result.current.patchTab("A", { title: "a1" }));
    await h.flushed(300);
    expect(s.patches()).toHaveLength(2);
    expect(s.patches()[1].raw).toBe(s.patches()[0].raw);
    expect(s.patches()[1].status).toBe(200);
    expect(s.patches()[1].answer!.replayed).toEqual([0]);
    expect(h.result.current.notice).toBeNull();
    expect(h.result.current.saveError).toBe(false);
  });
  cell("replayHit/BACKOFF", async () => {
    const s = fakeServer(doc2());
    let n = 0;
    s.state.fault = () => (++n === 1 ? "drop" : n === 2 ? "500" : null);
    const h = await mount(s);
    act(() => h.result.current.patchTab("A", { title: "a1" }));
    await settle(130);
    act(() => h.result.current.patchTab("A", { title: "a2" })); // queued during BACKOFF
    await h.flushed(500);
    expect(h.result.current.notice).toBeNull();
    expect(s.tab("A")?.title).toBe("a2"); // the later edit is not lost to the replay
  });
  cell("4xx/IN_FLIGHT", async () => {
    const s = fakeServer(doc2());
    const fn = s.install();
    const real = fn.getMockImplementation()!;
    let first = true;
    fn.mockImplementation(async (input, init) => {
      if (init?.method === "PATCH" && first) {
        first = false;
        s.state.requests.push({ method: "PATCH", body: JSON.parse(String(init.body)), raw: String(init.body), status: 400 });
        return { ok: false, status: 400, json: async () => ({ detail: "ops[0] has a bad sample reference", code: "SAMPLES_REF_INVALID" }) } as Response;
      }
      return real(input, init);
    });
    const h = await mount(s, "t-1", false);
    act(() => h.result.current.patchTab("A", { title: "bad" }));
    await h.flushed(300);
    expect(h.result.current.saveError).toBe(true);
    expect(h.result.current.saveErrorDetail).toContain("bad sample reference");
    await h.flushed(300);
    expect(s.patches()).toHaveLength(1); // deterministic: not retried
    act(() => h.result.current.patchTab("B", { title: "b1" }));
    await h.flushed(300);
    const second = s.patches()[1].body.ops;
    expect(second.map((o: { tab_id: string }) => o.tab_id)).toEqual(["B"]); // the rejected op is not sent again
  });
  cell("failedPoll/FAILED", async () => {
    const s = fakeServer(doc2());
    let down = true;
    s.state.fault = () => (down ? "500" : null);
    const h = await mount(s);
    act(() => h.result.current.patchTab("A", { title: "a1" }));
    await h.flushed(400);
    const failedAt = s.patches().length;
    down = false;
    await h.poll(); // the first successful read after FAILED retries once by itself
    await h.flushed(300);
    expect(s.patches().length).toBe(failedAt + 1);
    expect(h.result.current.saveError).toBe(false);
    expect(s.tab("A")?.title).toBe("a1");
  });
  cell("failedPoll/once-only", async () => {
    const s = fakeServer(doc2());
    s.state.fault = () => "500";
    const h = await mount(s);
    act(() => h.result.current.patchTab("A", { title: "a1" }));
    await h.flushed(400);
    await h.poll();
    await h.flushed(400);
    const after = s.patches().length;
    await h.poll();
    await h.flushed(400);
    expect(s.patches().length).toBe(after); // no loop
    expect(h.result.current.saveError).toBe(true);
  });
});

describe("2.4 — tabs", () => {
  cell("closedByAdoption/all", async () => {
    const s = fakeServer(doc2());
    const h = await mount(s);
    act(() => h.result.current.setActiveTabId("B"));
    s.write((d) => { d.tabs[1].closed_at = "2026-10-09T01:00:00Z"; });
    await h.poll();
    expect(h.result.current.activeTabId).toBe("A");
    expect(h.result.current.notice).toMatchObject({ kind: "closedElsewhere", tabId: "B" });
    await h.flushed(300);
    expect(s.patches()).toHaveLength(0); // re-picking is local: nothing written
  });
  cell("closeReopen/all", async () => {
    const s = fakeServer(doc2());
    const h = await mount(s);
    act(() => h.result.current.closeTab("B"));
    await h.flushed();
    expect(s.patches()[0].body.ops).toMatchObject([{ op: "close", tab_id: "B" }]);
    act(() => h.result.current.reopenTab("B", false));
    await h.flushed();
    expect(s.patches()[1].body.ops).toMatchObject([{ op: "reopen", tab_id: "B" }]);
    expect(s.tab("B")?.closed_at).toBeUndefined();
  });
  cell("switchTab/all", async () => {
    const s = fakeServer(doc2());
    const h = await mount(s);
    act(() => h.result.current.setActiveTabId("B"));
    await h.flushed(300);
    expect(h.result.current.activeTabId).toBe("B");
    expect(s.state.requests).toHaveLength(0);
  });
});

describe("2.4 — what is cleared when", () => {
  it("an edit is cleared only once the server applied it or the fold handled it", async () => {
    const s = fakeServer(doc2());
    s.state.fault = () => "500";
    const h = await mount(s);
    act(() => h.result.current.patchTab("A", { title: "a1" }));
    await h.flushed(400);
    let r: Awaited<ReturnType<typeof h.result.current.saveNow>> | undefined;
    await act(async () => { r = await h.result.current.saveNow(); });
    expect(r?.ok).toBe(false); // still pending after FAILED: never cleared by giving up
  });
  it("every write request gives up after 15 seconds", async () => {
    const s = fakeServer(doc2());
    s.state.fault = () => "hang";
    const h = await mount(s);
    vi.useFakeTimers({ shouldAdvanceTime: true });
    act(() => h.result.current.patchTab("A", { title: "a1" }));
    await act(async () => { await vi.advanceTimersByTimeAsync(200); });
    expect(s.patches()).toHaveLength(1);
    await act(async () => { await vi.advanceTimersByTimeAsync(15100); });
    expect(s.patches().length).toBeGreaterThanOrEqual(2); // timed out → resent
    expect(s.patches()[1].raw).toBe(s.patches()[0].raw);
  }, 20000);
  it("the backoff is 0.4 s, 1.2 s, 3 s", () => {
    expect(saved).toEqual([400, 1200, 3000]);
  });
});

describe("table 2.4 is complete", () => {
  it("every cell of the table has its test and every test its cell", () => {
    const want = new Set<string>();
    for (const ev of EVENTS) for (const id of Object.values(CELLS[ev])) want.add(id as string);
    const extra = [...covered].filter((id) => !want.has(id) && !id.endsWith("/once-only"));
    const missing = [...want].filter((id) => !covered.has(id));
    expect({ missing, extra }).toEqual({ missing: [], extra: [] });
  });
});

void sleep;
void waitFor;
