// P5-W2 fix round 1 (REVIEW-A / REVIEW-B): each finding as a test, red on ced534c3.
import { act, cleanup } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { FLUSH_RETRY_DELAYS_MS } from "@/hooks/use-graph-doc-sync";
import { fakeServer, mkDoc, mkTab } from "./fake-server";
import { mount, patchOnly, settle } from "./harness";

let saved: number[];
beforeEach(() => {
  vi.unstubAllGlobals();
  saved = [...FLUSH_RETRY_DELAYS_MS];
  FLUSH_RETRY_DELAYS_MS.splice(0, 3, 200, 200, 200);
});
afterEach(() => {
  cleanup();
  FLUSH_RETRY_DELAYS_MS.splice(0, 3, ...saved);
});

const doc2 = () => mkDoc([mkTab("A"), mkTab("B")]);

/** The first PATCH is refused with `detail` / `code`; the rest go to the fake server. */
function refuseFirst(s: ReturnType<typeof fakeServer>, detail: string, code: string) {
  const fn = s.install();
  const real = fn.getMockImplementation()!;
  let first = true;
  fn.mockImplementation(async (input, init) => {
    if (init?.method === "PATCH" && first) {
      first = false;
      s.state.requests.push({ method: "PATCH", body: JSON.parse(String(init.body)), raw: String(init.body), status: 400 });
      return { ok: false, status: 400, json: async () => ({ detail, code }) } as Response;
    }
    return real(input, init);
  });
}

const shown = (h: Awaited<ReturnType<typeof mount>>, id: string) => h.result.current.doc!.tabs.find((t) => t.tab_id === id)!;

describe("review fixes", () => {
  it("P0 (B-R2): a replayed op does not move the base past another writer's change of its fields", async () => {
    const s = fakeServer(doc2());
    let n = 0;
    s.state.fault = () => {
      n += 1;
      if (n === 1) return "drop"; // committed, answer lost
      if (n === 2) s.write((d) => { d.tabs[0].title = "agent"; }); // another writer, before the resend lands
      return null;
    };
    const h = await mount(s);
    act(() => h.result.current.patchTab("A", { title: "a1" }));
    await settle(150); // committed and dropped: BACKOFF
    act(() => h.result.current.patchTab("A", { title: "a2" })); // made on top of a1
    await settle(700);
    expect(s.patches()[1].answer!.replayed).toEqual([0]);
    // the agent's title is not overwritten silently: the next write meets the conflict and is told
    expect(s.tab("A")?.title).toBe("agent");
    expect(h.result.current.notice).toMatchObject({ kind: "changed", tabId: "A" });
    expect(shown(h, "A").title).toBe("agent");
    patchOnly();
  }, 15000);

  it("P0 control: a replay with nobody else writing still moves the base (no false notice)", async () => {
    const s = fakeServer(doc2());
    let n = 0;
    s.state.fault = () => (++n === 1 ? "drop" : null);
    const h = await mount(s);
    act(() => h.result.current.patchTab("A", { title: "a1" }));
    await settle(150);
    act(() => h.result.current.patchTab("A", { title: "a2" }));
    await settle(700);
    expect(s.tab("A")?.title).toBe("a2");
    expect(h.result.current.notice).toBeNull();
  }, 15000);

  it("P1a (B-R1): a refused edit corrected and saved: the screen shows what is stored", async () => {
    const s = fakeServer(doc2());
    refuseFirst(s, "ops[0] invalid", "INVALID_GRAPH_DOC");
    const h = await mount(s, "t-1", false);
    act(() => h.result.current.patchTab("A", { title: "bad" }));
    await settle(300);
    expect(h.result.current.saveError).toBe(true);
    act(() => h.result.current.patchTab("A", { title: "good" }));
    await settle(300);
    expect(s.tab("A")?.title).toBe("good");
    expect(shown(h, "A").title).toBe("good");
    expect(h.result.current.saveError).toBe(false); // nothing refused is left
  });

  it("P1b (A-R1): a refused edit still held: a save of something else does not clear the error, saveNow is not ok", async () => {
    const s = fakeServer(doc2());
    refuseFirst(s, "ops[0] has a bad sample reference", "SAMPLES_REF_INVALID");
    const h = await mount(s, "t-1", false);
    act(() => h.result.current.patchTab("A", { title: "bad" }));
    await settle(300);
    act(() => h.result.current.patchTab("B", { title: "b1" }));
    await settle(300);
    let r: Awaited<ReturnType<typeof h.result.current.saveNow>> | undefined;
    await act(async () => { r = await h.result.current.saveNow(); });
    expect(s.tab("B")?.title).toBe("b1");
    expect(shown(h, "A").title).toBe("bad"); // still shown, not stored …
    expect(h.result.current.saveError).toBe(true); // … and still marked
    expect(r?.ok).toBe(false);
  });

  it("P1c (A-R2): a refusal that names no op holds only the ops it can be about; the rest are written", async () => {
    const s = fakeServer(mkDoc([mkTab("A", { samples: { manifest_id: "m", version: 1, excluded: [] } } as never), mkTab("B")]));
    refuseFirst(s, "tab 引用的样本清单 'm' v2 已被放弃", "SAMPLES_REF_INVALID");
    const h = await mount(s, "t-1", false);
    act(() => {
      h.result.current.patchTab("A", { samples: { manifest_id: "m", version: 2, excluded: [] } } as never);
      h.result.current.patchTab("B", { title: "b-valid" });
    });
    await settle(300);
    expect(h.result.current.saveError).toBe(true);
    act(() => h.result.current.patchTab("B", { positions: { x: { x: 1, y: 2 } } } as never));
    await settle(400);
    expect(s.tab("B")?.title).toBe("b-valid"); // the valid edit reached the server
    expect(s.tab("A")?.samples).toMatchObject({ version: 1 }); // the refused one did not
    expect(h.result.current.saveError).toBe(true); // and is still marked
  });

  it("P2 (A-R3): an exclusion does not move the inputs base when the server's samples are not ours plus it", async () => {
    const sm = { manifest_id: "m", version: 1, excluded: [] as string[] };
    const s = fakeServer(mkDoc([mkTab("A", { samples: sm } as never), mkTab("B")]));
    const h = await mount(s);
    const release = s.gate();
    await act(async () => { await h.result.current.excludeSamples("A", ["S"], { manifest_id: "m", version: 1 }); });
    await settle(200); // in flight
    s.write((d) => { d.tabs[0].samples = { manifest_id: "m", version: 1, excluded: ["S", "T"] }; }); // other window
    act(() => h.result.current.patchTab("A", { samples: { manifest_id: "m", version: 1, excluded: ["S"], note: "mine" } } as never));
    release();
    await settle(600);
    // the other window's T is not lost silently: it is kept, or this window is told
    const lost = !(s.tab("A")?.samples as { excluded: string[] }).excluded.includes("T") && h.result.current.notice === null;
    expect(lost).toBe(false);
  }, 15000);
});
