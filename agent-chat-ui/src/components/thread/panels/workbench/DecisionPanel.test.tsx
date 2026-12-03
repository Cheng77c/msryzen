import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { DecisionPanel } from "./DecisionPanel";

const toast = vi.hoisted(() => ({ success: vi.fn(), warning: vi.fn(), error: vi.fn() }));
vi.mock("sonner", () => ({ toast }));

const failed = (key: string, step = "convert") => ({
  step_id: step, sample_key: key, error_code: "EXIT_3", error_message: `cannot read ${key}.raw`,
});
const view = (over: Record<string, unknown> = {}) => ({
  state: "NEEDS_DECISION", pass: 1, history: [], samples: { manifest_id: "m1", version: 1 },
  offered: { failed: [failed("S2"), failed("S5")], skipped_steps: ["search"], options: ["retry_failed", "exclude_and_continue"] },
  ...over,
});

type Call = { url: string; method: string; body: Record<string, unknown> | null };
let calls: Call[];
let post: () => { status: number; body: unknown };
let get: () => unknown;
let graph: { doc: unknown; version: number };
let putReply: (n: number) => { status: number; body: unknown };

beforeEach(() => {
  calls = [];
  onExclude = vi.fn(queued);
  onRemedy = vi.fn();
  get = () => view();
  post = () => ({ status: 200, body: { ok: true, state: "RUNNING", pass: 2 } });
  graph = {
    version: 7,
    doc: {
      schema_version: 3, active_tab_id: "tab-1", tabs: [
        { tab_id: "tab-1", panel: "bottom-up", title: "t", origin: "user", steps: [], edges: [], positions: {}, runs: [],
          selection: [], samples: { manifest_id: "m1", version: 1, excluded: ["S9"] } },
      ],
    },
  };
  putReply = () => ({ status: 200, body: { ok: true, version: 8 } });
  let puts = 0;
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    const method = init?.method ?? "GET";
    calls.push({ url, method, body: init?.body ? JSON.parse(String(init.body)) : null });
    const reply = (status: number, body: unknown) => ({ ok: status < 300, status, json: async () => body }) as Response;
    if (url.includes("/dag/runs/") && url.endsWith("/decision")) {
      if (method === "POST") { const r = post(); return reply(r.status, r.body); }
      return reply(200, get());
    }
    if (url.includes("/graph-docs")) {
      if (method === "PUT") { const r = putReply(++puts); return reply(r.status, r.body); }
      return reply(200, graph);
    }
    throw new Error("unexpected " + url);
  }));
});
afterEach(() => { cleanup(); vi.unstubAllGlobals(); vi.clearAllMocks(); });

let onExclude: ReturnType<typeof vi.fn>;
let onRemedy: ReturnType<typeof vi.fn>;
const queued = () => ({ outcome: "queued", added: ["S2", "S5"] });
const mount = () =>
  render(
    <DecisionPanel threadId="t1" tabId="tab-1" panel="bottom-up" jobGroupId="jg1" labelOf={(s) => `L:${s}`}
      exclusion={{ exclude: onExclude as never }} onRemedy={onRemedy as never} verifyBudgetMs={300} />,
  );
const posts = () => calls.filter((c) => c.method === "POST");
const puts = () => calls.filter((c) => c.method === "PUT");

describe("DecisionPanel (P3-D2)", () => {
  it("lists every failed sample with its step and the reason as the tool gave it", async () => {
    mount();
    const rows = await screen.findAllByTestId("wb-decision-row");
    expect(rows).toHaveLength(2);
    expect(rows[0]).toHaveTextContent("S2");
    expect(rows[0]).toHaveTextContent("L:convert");
    expect(rows[0]).toHaveTextContent("cannot read S2.raw");
    expect(screen.getByTestId("wb-decision")).toHaveTextContent("因此未运行的步骤：L:search");
    expect(screen.queryByTestId("wb-decision-repeat")).toBeNull();
  });

  it("retry sends only the pass it read, no exclusion, and then waits", async () => {
    mount();
    fireEvent.click(await screen.findByTestId("wb-decision-retry"));
    await screen.findByTestId("wb-decision-sent");
    expect(posts()).toHaveLength(1);
    expect(posts()[0].body).toEqual({ action: "retry_failed", expect_pass: 1, actor: "user" });
    expect(puts()).toHaveLength(0);
    expect((screen.getByTestId("wb-decision-retry") as HTMLButtonElement).disabled).toBe(true);
  });

  it("P15: the exclusion names every failed sample and cannot be made smaller", async () => {
    mount();
    const boxes = await screen.findAllByTestId("wb-decision-excl");
    expect(boxes.map((b) => [b.getAttribute("data-sample"), (b as HTMLInputElement).checked, (b as HTMLInputElement).disabled]))
      .toEqual([["S2", true, true], ["S5", true, true]]);
    fireEvent.click(screen.getByTestId("wb-decision-exclude"));
    await screen.findByTestId("wb-decision-sent");
    expect(posts()[0].body).toEqual({ action: "exclude_and_continue", expect_pass: 1, exclude: ["S2", "S5"], actor: "user" });
  });

  const stored = (excluded: string[], version = 1) => {
    (graph.doc as { tabs: { samples: unknown }[] }).tabs[0].samples = { manifest_id: "m1", version, excluded };
  };

  it("P5: nothing is asked of the graph unless ticked; ticked, it goes through the save channel after the decision, bound to the run's manifest", async () => {
    mount();
    fireEvent.click(await screen.findByTestId("wb-decision-exclude"));
    await screen.findByTestId("wb-decision-sent");
    expect(onExclude).not.toHaveBeenCalled();
    cleanup();
    calls.length = 0;
    stored(["S9", "S2", "S5"]);
    mount();
    fireEvent.click(await screen.findByTestId("wb-decision-graph"));
    fireEvent.click(screen.getByTestId("wb-decision-exclude"));
    await waitFor(() => expect(toast.success).toHaveBeenCalled());
    expect(onExclude).toHaveBeenCalledWith("tab-1", ["S2", "S5"], { manifest_id: "m1", version: 1 });
    expect(posts()).toHaveLength(1);
    expect(puts()).toHaveLength(0); // no write path of its own
  });

  it("P5: a tab that moved to another manifest is not written, and the reason is said", async () => {
    onExclude = vi.fn(() => ({ outcome: "changed" }));
    mount();
    fireEvent.click(await screen.findByTestId("wb-decision-graph"));
    fireEvent.click(screen.getByTestId("wb-decision-exclude"));
    await waitFor(() => expect(toast.warning).toHaveBeenCalled());
    expect(String(toast.warning.mock.calls[0][0])).toContain("改用其他样本清单");
  });

  it("P5: a graph without a manifest reference is left alone and the user is told", async () => {
    onExclude = vi.fn(() => ({ outcome: "noSamples" }));
    mount();
    fireEvent.click(await screen.findByTestId("wb-decision-graph"));
    fireEvent.click(screen.getByTestId("wb-decision-exclude"));
    await waitFor(() => expect(toast.warning).toHaveBeenCalled());
    expect(String(toast.warning.mock.calls[0][0])).toContain("没有引用样本清单");
  });

  it("P5: a save that never reaches the stored graph is said in writing, with a way to try again", async () => {
    stored(["S9"]); // the channel never gets S2, S5 stored
    mount();
    fireEvent.click(await screen.findByTestId("wb-decision-graph"));
    fireEvent.click(screen.getByTestId("wb-decision-exclude"));
    await waitFor(() => expect(toast.warning).toHaveBeenCalled());
    expect(String(toast.warning.mock.calls[0][0])).toContain("请稍后在样本设置里手动排除");
    expect(toast.success).not.toHaveBeenCalled();
    stored(["S9", "S2", "S5"]);
    (toast.warning.mock.calls[0][1] as { action: { onClick: () => void } }).action.onClick();
    await waitFor(() => expect(toast.success).toHaveBeenCalled());
    expect(onExclude).toHaveBeenCalledTimes(2);
  });

  it("P5: an exception on the way (the channel throws, the read-back fails) never escapes: it ends in the written message", async () => {
    onExclude = vi.fn(() => { throw new Error("boom"); });
    mount();
    fireEvent.click(await screen.findByTestId("wb-decision-graph"));
    fireEvent.click(screen.getByTestId("wb-decision-exclude"));
    await waitFor(() => expect(toast.warning).toHaveBeenCalled());
    expect(String(toast.warning.mock.calls[0][0])).toContain("请稍后在样本设置里手动排除");
    // and a read-back that cannot be read (network down, damaged JSON)
    toast.warning.mockClear();
    onExclude = vi.fn(queued);
    const real = globalThis.fetch;
    vi.stubGlobal("fetch", vi.fn(async (u: RequestInfo | URL, i?: RequestInit) => {
      if (String(u).includes("/graph-docs")) throw new TypeError("network down");
      return (real as typeof fetch)(u, i);
    }));
    cleanup();
    mount();
    fireEvent.click(await screen.findByTestId("wb-decision-graph"));
    fireEvent.click(screen.getByTestId("wb-decision-exclude"));
    await waitFor(() => expect(toast.warning).toHaveBeenCalled());
    expect(String(toast.warning.mock.calls[0][0])).toContain("请稍后在样本设置里手动排除");
  });

  it("a decision stored on the backend whose answer was lost is shown as sent, and the exclusion still follows", async () => {
    const real = globalThis.fetch;
    let lost = false;
    vi.stubGlobal("fetch", vi.fn(async (u: RequestInfo | URL, i?: RequestInit) => {
      if (String(u).endsWith("/decision") && i?.method === "POST") {
        await (real as typeof fetch)(u, i); // stored ...
        lost = true;
        throw new TypeError("connection reset"); // ... the answer is lost
      }
      return (real as typeof fetch)(u, i);
    }));
    stored(["S2", "S5"]);
    mount();
    fireEvent.click(await screen.findByTestId("wb-decision-graph"));
    // the backend log after the decision
    const before = get;
    get = () => view({ history: [{ kind: "offered", pass: 1, action: null, detail: { failed: [] } }, { kind: "decided", pass: 1, action: "exclude_and_continue", detail: {} }] });
    fireEvent.click(screen.getByTestId("wb-decision-exclude"));
    await screen.findByTestId("wb-decision-sent");
    expect(lost).toBe(true);
    expect(screen.queryByTestId("wb-decision-error")).toBeNull();
    await waitFor(() => expect(onExclude).toHaveBeenCalled());
    get = before;
  });

  it("an answer lost before the decision was stored is an error, and the buttons come back", async () => {
    const real = globalThis.fetch;
    vi.stubGlobal("fetch", vi.fn(async (u: RequestInfo | URL, i?: RequestInit) => {
      if (String(u).endsWith("/decision") && i?.method === "POST") throw new TypeError("offline");
      return (real as typeof fetch)(u, i);
    }));
    mount();
    fireEvent.click(await screen.findByTestId("wb-decision-retry"));
    expect(await screen.findByTestId("wb-decision-error", undefined, { timeout: 8000 })).toHaveTextContent("检查连接");
    expect((screen.getByTestId("wb-decision-retry") as HTMLButtonElement).disabled).toBe(false);
  });

  it("a decision already taken elsewhere is refused in words and the offer is read again", async () => {
    post = () => ({ status: 409, body: { detail: { code: "DECISION_ALREADY_TAKEN", message: "x" } } });
    mount();
    fireEvent.click(await screen.findByTestId("wb-decision-retry"));
    expect(await screen.findByTestId("wb-decision-error")).toHaveTextContent("该决策已被处理");
    await waitFor(() => expect(calls.filter((c) => c.method === "GET" && c.url.endsWith("/decision"))).toHaveLength(2));
    expect(screen.queryByTestId("wb-decision-sent")).toBeNull();
    expect((screen.getByTestId("wb-decision-retry") as HTMLButtonElement).disabled).toBe(false);
  });

  it("a shard that failed in more than one pass is marked", async () => {
    get = () => view({
      pass: 2,
      history: [
        { kind: "offered", pass: 1, action: null, detail: { failed_count: 2, failed: [{ step_id: "convert", sample_key: "S2" }, { step_id: "convert", sample_key: "S5" }] } },
        { kind: "decided", pass: 1, action: "retry_failed", detail: {} },
        { kind: "offered", pass: 2, action: null, detail: { failed_count: 1, failed: [{ step_id: "convert", sample_key: "S2" }] } },
      ],
      offered: { failed: [failed("S2")], skipped_steps: [], options: ["retry_failed", "exclude_and_continue"] },
    });
    mount();
    const rep = await screen.findByTestId("wb-decision-repeat");
    expect(rep).toHaveTextContent("已失败 2 次");
    expect(screen.getAllByTestId("wb-decision-row")).toHaveLength(1);
  });

  it("a failure that names no sample cannot be excluded by sample", async () => {
    get = () => view({ offered: { failed: [{ ...failed("S2"), sample_key: null }], skipped_steps: [], options: ["retry_failed"] } });
    mount();
    await screen.findByTestId("wb-decision-retry");
    expect((screen.getByTestId("wb-decision-exclude") as HTMLButtonElement).disabled).toBe(true);
    expect(screen.getByTestId("wb-decision")).toHaveTextContent("无法按样本排除");
  });

  it("says so when the failures cannot be read, and reads again on request", async () => {
    let n = 0;
    get = () => { n += 1; return view(); };
    const real = globalThis.fetch;
    vi.stubGlobal("fetch", vi.fn(async (u: RequestInfo | URL, i?: RequestInit) => {
      if (n === 0 && String(u).endsWith("/decision") && !i?.method) { n = -1; return { ok: false, status: 500, json: async () => ({}) } as Response; }
      return (real as typeof fetch)(u, i);
    }));
    mount();
    fireEvent.click(await screen.findByRole("button", { name: "重新读取" }));
    expect(await screen.findAllByTestId("wb-decision-row")).toHaveLength(2);
  });

  // ── fix2 ────────────────────────────────────────────────────────────────
  const hangOnGraph = (after = 0) => {
    const real = globalThis.fetch;
    let n = 0;
    vi.stubGlobal("fetch", vi.fn((u: RequestInfo | URL, i?: RequestInit) => {
      if (String(u).includes("/graph-docs") && ++n > after) {
        return new Promise<Response>((_res, rej) => {
          i?.signal?.addEventListener("abort", () => rej(new DOMException("aborted", "AbortError")));
        });
      }
      return (real as typeof fetch)(u, i);
    }));
  };
  const tick = async (ms: number) => new Promise((r) => setTimeout(r, ms));

  it("fix2-1: a read of the stored graph that hangs ends in the written failure within the budget, nothing is queued, and the remedy is kept", async () => {
    hangOnGraph(0);
    mount();
    fireEvent.click(await screen.findByTestId("wb-decision-graph"));
    fireEvent.click(screen.getByTestId("wb-decision-exclude"));
    await waitFor(() => expect(toast.warning).toHaveBeenCalled(), { timeout: 2000 });
    expect(String(toast.warning.mock.calls[0][0])).toContain("请稍后在样本设置里手动排除");
    expect(onExclude).not.toHaveBeenCalled();
    expect(onRemedy).toHaveBeenCalledWith("tab-1", expect.objectContaining({ tabId: "tab-1", samples: ["S2", "S5"] }));
  });

  it("fix2-1: a read-back that hangs after the save was queued ends in the same failure within the budget", async () => {
    hangOnGraph(1); // the first read (before queueing) answers, the read-back hangs
    mount();
    fireEvent.click(await screen.findByTestId("wb-decision-graph"));
    fireEvent.click(screen.getByTestId("wb-decision-exclude"));
    await waitFor(() => expect(toast.warning).toHaveBeenCalled(), { timeout: 2000 });
    expect(onExclude).toHaveBeenCalledTimes(1);
    expect(toast.success).not.toHaveBeenCalled();
  });

  it("fix2-2: another window already moved the saved tab to a new manifest: nothing is queued, the reason is said", async () => {
    graph.doc = { ...(graph.doc as object), tabs: [{ ...(graph.doc as { tabs: object[] }).tabs[0], samples: { manifest_id: "m2", version: 1, excluded: [] } }] };
    mount();
    fireEvent.click(await screen.findByTestId("wb-decision-graph"));
    fireEvent.click(screen.getByTestId("wb-decision-exclude"));
    await waitFor(() => expect(toast.warning).toHaveBeenCalled());
    expect(String(toast.warning.mock.calls[0][0])).toContain("改用其他样本清单");
    expect(onExclude).not.toHaveBeenCalled();
  });

  it("fix2-2: a manifest found changed after the save was queued is told as changed, nothing more is done", async () => {
    const real = globalThis.fetch;
    let n = 0;
    vi.stubGlobal("fetch", vi.fn(async (u: RequestInfo | URL, i?: RequestInit) => {
      if (String(u).includes("/graph-docs") && ++n === 2) {
        // between the first read and the read-back, another window changed the manifest
        graph.doc = { ...(graph.doc as object), tabs: [{ ...(graph.doc as { tabs: object[] }).tabs[0], samples: { manifest_id: "m2", version: 1, excluded: [] } }] };
      }
      return (real as typeof fetch)(u, i);
    }));
    mount();
    fireEvent.click(await screen.findByTestId("wb-decision-graph"));
    fireEvent.click(screen.getByTestId("wb-decision-exclude"));
    await waitFor(() => expect(toast.warning).toHaveBeenCalled());
    expect(String(toast.warning.mock.calls[0][0])).toContain("改用其他样本清单");
    expect(toast.success).not.toHaveBeenCalled();
  });

  it("fix2-3: a decision whose answer was lost and cannot be settled leaves a remedy behind, marked as unconfirmed", async () => {
    const real = globalThis.fetch;
    let reads = 0;
    vi.stubGlobal("fetch", vi.fn(async (u: RequestInfo | URL, i?: RequestInit) => {
      if (String(u).endsWith("/decision") && i?.method === "POST") throw new TypeError("offline");
      if (String(u).endsWith("/decision") && ++reads > 1) throw new TypeError("offline"); // the settling reads fail as well
      return (real as typeof fetch)(u, i);
    }));
    mount();
    fireEvent.click(await screen.findByTestId("wb-decision-graph"));
    // the first read answered before the failures began; the later ones fail
    fireEvent.click(screen.getByTestId("wb-decision-exclude"));
    await waitFor(() => expect(onRemedy).toHaveBeenCalled(), { timeout: 8000 });
    expect(onRemedy.mock.calls[0][1]).toEqual(expect.objectContaining({
      tabId: "tab-1", samples: ["S2", "S5"], uncertain: { group: "jg1", pass: 1, action: "exclude_and_continue" },
    }));
  });

  it("fix2-4: a retry of the exclusion while one is under way does not queue or poll a second time", async () => {
    graph.doc = { ...(graph.doc as object) }; // stored never gets the samples: the first one runs the whole budget
    mount();
    fireEvent.click(await screen.findByTestId("wb-decision-graph"));
    fireEvent.click(screen.getByTestId("wb-decision-exclude"));
    await waitFor(() => expect(onExclude).toHaveBeenCalledTimes(1));
    const action = () => (toast.warning.mock.calls[0]?.[1] as { action: { onClick: () => void } } | undefined)?.action;
    await waitFor(() => expect(action()).toBeTruthy(), { timeout: 3000 });
    // while the next try runs, more clicks of the same try are dropped
    action()!.onClick();
    action()!.onClick();
    action()!.onClick();
    await tick(50);
    expect(onExclude).toHaveBeenCalledTimes(2);
  });
});

describe("DecisionPanel verify offer (L3-S6)", () => {
  it("renders failed verify checks and posts accept_and_continue with optional reason", async () => {
    get = () =>
      view({
        offered: {
          kind: "verify",
          step_id: "qc",
          failed_checks: [{ id: "row_count", type: "count_range", reason: "count 5 < min 100" }],
          failed: [{ step_id: "qc", sample_key: null, error_code: "VERIFY_FAILED", error_message: "count 5 < min 100" }],
          skipped_steps: ["report"],
          options: ["accept_and_continue"],
        },
      });
    mount();
    const verifyBox = await screen.findByTestId("wb-decision-verify-checks");
    expect(verifyBox).toHaveTextContent("row_count");
    expect(verifyBox).toHaveTextContent("count 5 < min 100");
    const reasonInput = screen.getByTestId("wb-decision-reason");
    fireEvent.change(reasonInput, { target: { value: "known blank sample" } });
    fireEvent.click(screen.getByTestId("wb-decision-accept"));
    await screen.findByTestId("wb-decision-sent");
    expect(posts()).toHaveLength(1);
    expect(posts()[0].body).toEqual({
      action: "accept_and_continue",
      expect_pass: 1,
      actor: "user",
      reason: "known blank sample",
    });
  });
});
