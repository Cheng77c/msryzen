import { beforeEach, describe, expect, it, vi } from "vitest";
import { act, renderHook, waitFor } from "@testing-library/react";

import type { GraphDocV3, GraphTab } from "@/lib/graph-doc";
import { useGraphDocSync } from "./use-graph-doc-sync";
import { afterAll as pinAfterAll, beforeAll as pinBeforeAll } from "vitest";
import { setDefaultGraphDocChannel } from "@/hooks/use-graph-doc-sync";
// P5-W2: this file pins the whole-document PUT channel, which stays as the fallback for a backend
// without PATCH /graph-docs; the per-tab PATCH channel is covered by src/hooks/p5w2/.
pinBeforeAll(() => setDefaultGraphDocChannel("put"));
pinAfterAll(() => setDefaultGraphDocChannel("patch"));


const sleep = (ms: number) => new Promise<void>((r) => setTimeout(r, ms));

function makeTab(tabId: string, over: Partial<GraphTab> = {}): GraphTab {
  return {
    tab_id: tabId,
    panel: "bottom-up",
    title: "Untitled-1",
    origin: "user",
    steps: [],
    edges: [],
    positions: {},
    runs: [],
    selection: [],
    ...over,
  };
}

function makeDoc(over: Partial<GraphDocV3> = {}): GraphDocV3 {
  return {
    schema_version: 3,
    active_tab_id: "tab-1",
    panel_active: { "top-down": null, "bottom-up": "tab-1" },
    tabs: [makeTab("tab-1")],
    ...over,
  };
}

type PutBody = { thread_id: string; doc: GraphDocV3; edited_keys?: Record<string, Record<string, string[]>> };

/** GET /graph-docs serves the current document; PUT records its body. */
function stubFetch(initial: GraphDocV3 | null) {
  let served = initial;
  const puts: PutBody[] = [];
  const ok = (body: unknown) => ({ ok: true, json: async () => body }) as Response;
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (!url.includes("/graph-docs")) {
      return { ok: false, status: 404, json: async () => ({}) } as Response;
    }
    if (init?.method === "PUT") {
      puts.push(JSON.parse(String(init.body)) as PutBody);
      return ok({ ok: true, updated_at: "t-x" });
    }
    return ok({ doc: served });
  });
  vi.stubGlobal("fetch", fetchMock);
  return { puts, serve: (doc: GraphDocV3 | null) => { served = doc; } };
}

// Unstub before each test, never after: Vitest runs `afterEach` in reverse
// registration order, so an afterEach here would drop the fetch stub BEFORE
// Testing Library's cleanup unmounts the hook — and the unmount flush of a
// test that left an edit pending would then hit the real fetch with a
// relative URL ("Failed to parse URL from /api/graph-docs").
beforeEach(() => {
  vi.unstubAllGlobals();
});

describe("useGraphDocSync — initial restore", () => {
  it("creates a fresh empty document if backend returns null", async () => {
    stubFetch(null);
    const { result } = renderHook(() => useGraphDocSync("t-1"));
    await waitFor(() => expect(result.current.loading).toBe(false));
    expect(result.current.doc).not.toBeNull();
    expect(result.current.doc!.schema_version).toBe(3);
    expect(result.current.doc!.tabs).toHaveLength(1);
    expect(result.current.doc!.tabs[0].title).toBe("Untitled-1");
    // Execution still goes through the bottom-up submit path.
    expect(result.current.doc!.tabs[0].panel).toBe("bottom-up");
  });

  it("restores the backend document when present", async () => {
    stubFetch(makeDoc());
    const { result } = renderHook(() => useGraphDocSync("t-1"));
    await waitFor(() => expect(result.current.loading).toBe(false));
    expect(result.current.activeTabId).toBe("tab-1");
  });
});

describe("useGraphDocSync — real-time poll", () => {
  it("adopts an agent-edited backend document on the next poll", async () => {
    const { serve } = stubFetch(makeDoc({ updated_at: "t-0" }));
    const { result } = renderHook(() => useGraphDocSync("t-1"));
    await waitFor(() => expect(result.current.loading).toBe(false));
    expect(result.current.activeTabId).toBe("tab-1"); // mount-time state

    serve(makeDoc({
      active_tab_id: "tab-agent",
      updated_at: "t-1",
      panel_active: { "top-down": null, "bottom-up": "tab-agent" },
      tabs: [makeTab("tab-agent", {
        title: "Erwinia",
        origin: "agent",
        steps: [{ step_id: "msfragger", tool: "msfragger-closed" }],
      })],
    }));

    // Wait one poll cycle (POLL_MS = 2000ms).
    await act(async () => { await sleep(2300); });
    expect(result.current.activeTabId).toBe("tab-agent");
    expect(result.current.doc!.tabs[0].steps).toHaveLength(1);
  }, 8000);
});

describe("useGraphDocSync — addTab", () => {
  it("appends a new tab and activates it", async () => {
    stubFetch(makeDoc());
    const { result } = renderHook(() => useGraphDocSync("t-1"));
    await waitFor(() => expect(result.current.loading).toBe(false));

    let newId = "";
    act(() => {
      newId = result.current.addTab();
    });
    expect(result.current.doc!.tabs).toHaveLength(2);
    expect(result.current.activeTabId).toBe(newId);
    // P5-W2: the window's own tab; the document's shared pointer is not moved by it
    expect(result.current.doc!.panel_active!["bottom-up"]).toBe("tab-1");
  });

  it("flushes the new document to backend (debounced)", async () => {
    const { puts } = stubFetch(makeDoc());
    const { result } = renderHook(() => useGraphDocSync("t-1"));
    await waitFor(() => expect(result.current.loading).toBe(false));

    act(() => {
      result.current.addTab({ title: "Tab-2" });
    });
    expect(puts).toHaveLength(0);
    await act(async () => { await sleep(150); });
    expect(puts.length).toBeGreaterThan(0);
    const last = puts[puts.length - 1];
    expect(last.thread_id).toBe("t-1");
    expect(last.doc.tabs).toHaveLength(2);
    expect(last.doc.tabs[1].title).toBe("Tab-2");
  });
});

describe("useGraphDocSync — closeTab", () => {
  it("marks the tab closed instead of removing it, and switches active to its predecessor", async () => {
    stubFetch(makeDoc({
      active_tab_id: "tab-2",
      tabs: [makeTab("tab-1"), makeTab("tab-2", { title: "Two" })],
    }));
    const { result } = renderHook(() => useGraphDocSync("t-1"));
    await waitFor(() => expect(result.current.loading).toBe(false));

    act(() => {
      result.current.closeTab("tab-2");
    });
    // Both are still in the document; only the mark tells them apart.
    expect(result.current.doc!.tabs.map((t) => t.tab_id)).toEqual(["tab-1", "tab-2"]);
    expect(result.current.doc!.tabs[1].closed_at).toBeTruthy();
    expect(result.current.tabs.map((t) => t.tab_id)).toEqual(["tab-1"]);
    expect(result.current.closedTabs.map((t) => t.tab_id)).toEqual(["tab-2"]);
    expect(result.current.activeTabId).toBe("tab-1");
    // P5-W2: which tab a window shows is not written into the document
  });

  it("writes the closed tab back with its mark (the PUT does not drop it)", async () => {
    const { puts } = stubFetch(makeDoc({
      active_tab_id: "tab-2",
      tabs: [makeTab("tab-1"), makeTab("tab-2", { steps: [{ step_id: "s", tool: "msconvert" }] })],
    }));
    const { result } = renderHook(() => useGraphDocSync("t-1"));
    await waitFor(() => expect(result.current.loading).toBe(false));
    act(() => { result.current.closeTab("tab-2"); });
    await act(async () => { await sleep(150); });
    const last = puts[puts.length - 1];
    expect(last.doc.tabs.map((t) => t.tab_id)).toEqual(["tab-1", "tab-2"]);
    expect(last.doc.tabs[1].closed_at).toBeTruthy();
    expect(last.doc.tabs[1].steps).toHaveLength(1);
  });

  it("adds a fresh empty tab when the last open one is closed (never 0 open), keeping the closed one", async () => {
    stubFetch(makeDoc());
    const { result } = renderHook(() => useGraphDocSync("t-1"));
    await waitFor(() => expect(result.current.loading).toBe(false));

    act(() => {
      result.current.closeTab("tab-1");
    });
    expect(result.current.doc!.tabs).toHaveLength(2);
    expect(result.current.tabs).toHaveLength(1);
    expect(result.current.tabs[0].tab_id).not.toBe("tab-1");
    expect(result.current.activeTabId).toBe(result.current.tabs[0].tab_id);
    expect(result.current.closedTabs.map((t) => t.tab_id)).toEqual(["tab-1"]);
  });
});

describe("useGraphDocSync — reopenTab", () => {
  it("clears closed_at and leaves the tab exactly as it was", async () => {
    const original = makeTab("tab-2", {
      title: "Two", selection: ["s"], runs: [{ job_group_id: "jg-2" }],
      steps: [{ step_id: "s", tool: "msconvert" }], positions: { s: { x: 3, y: 4 } },
    });
    const { puts } = stubFetch(makeDoc({ tabs: [makeTab("tab-1"), original] }));
    const { result } = renderHook(() => useGraphDocSync("t-1"));
    await waitFor(() => expect(result.current.loading).toBe(false));

    act(() => { result.current.closeTab("tab-2"); });
    act(() => { result.current.reopenTab("tab-2"); });
    const t2 = result.current.doc!.tabs.find((t) => t.tab_id === "tab-2")!;
    expect("closed_at" in t2).toBe(false);
    // P5-W2: the selection shown is this window's (none yet); the rest is the tab as it was
    expect(t2.selection).toEqual([]);
    expect({ ...t2, selection: original.selection }).toEqual(original);
    expect(result.current.tabs.map((t) => t.tab_id)).toEqual(["tab-1", "tab-2"]);
    expect(result.current.activeTabId).toBe("tab-2");
    await act(async () => { await sleep(150); });
    const last = puts[puts.length - 1];
    expect(last.doc.tabs.find((t) => t.tab_id === "tab-2")!.closed_at ?? null).toBeNull();
  });

  it("can reopen without taking the canvas over", async () => {
    stubFetch(makeDoc({ tabs: [makeTab("tab-1"), makeTab("tab-2")] }));
    const { result } = renderHook(() => useGraphDocSync("t-1"));
    await waitFor(() => expect(result.current.loading).toBe(false));
    act(() => { result.current.closeTab("tab-2"); });
    act(() => { result.current.reopenTab("tab-2", false); });
    expect(result.current.tabs).toHaveLength(2);
    expect(result.current.activeTabId).toBe("tab-1");
  });

  it("a 409 while closing folds in the agent's new tab and still writes the mark", async () => {
    const agentTab = makeTab("tab-agent", { origin: "agent" });
    const puts: PutBody[] = [];
    let first = true;
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (!url.includes("/graph-docs")) return { ok: false, status: 404, json: async () => ({}) } as Response;
      if (init?.method === "PUT") {
        puts.push(JSON.parse(String(init.body)) as PutBody);
        if (first) {
          first = false;
          return {
            ok: false, status: 409,
            json: async () => ({ ok: false, version: 5, doc: makeDoc({ tabs: [makeTab("tab-1"), makeTab("tab-2"), agentTab] }) }),
          } as Response;
        }
        return { ok: true, status: 200, json: async () => ({ ok: true, updated_at: "t-x", version: 6 }) } as Response;
      }
      return { ok: true, json: async () => ({ doc: makeDoc({ tabs: [makeTab("tab-1"), makeTab("tab-2")] }), version: 4 }) } as Response;
    }));
    const { result } = renderHook(() => useGraphDocSync("t-1"));
    await waitFor(() => expect(result.current.loading).toBe(false));
    act(() => { result.current.closeTab("tab-2"); });
    await act(async () => { await sleep(300); });
    const last = puts[puts.length - 1];
    expect(last.doc.tabs.map((t) => t.tab_id)).toEqual(["tab-1", "tab-2", "tab-agent"]);
    expect(last.doc.tabs[1].closed_at).toBeTruthy();
    expect(last.doc.tabs[2].closed_at ?? null).toBeNull();
  });
});

describe("useGraphDocSync — tabs the document holds that are not usable", () => {
  it("an active_tab_id naming a closed tab never reaches the canvas", async () => {
    stubFetch(makeDoc({
      active_tab_id: "tab-2",
      tabs: [makeTab("tab-1"), makeTab("tab-2", { closed_at: "2026-10-03T00:00:00Z" })],
    }));
    const { result } = renderHook(() => useGraphDocSync("t-1"));
    await waitFor(() => expect(result.current.loading).toBe(false));
    expect(result.current.activeTabId).toBe("tab-1");
  });

  it("one damaged record does not stop the rest from loading", async () => {
    stubFetch(makeDoc({
      tabs: [
        makeTab("tab-1"),
        { tab_id: "bad", panel: "bottom-up", steps: "x", closed_at: 99 } as unknown as GraphTab,
        { title: "no id" } as unknown as GraphTab,
      ],
    }));
    const { result } = renderHook(() => useGraphDocSync("t-1"));
    await waitFor(() => expect(result.current.loading).toBe(false));
    expect(result.current.tabs.map((t) => t.tab_id)).toEqual(["tab-1"]);
    expect(result.current.closedTabs.map((t) => t.tab_id)).toEqual(["bad"]);
    expect(Array.isArray(result.current.closedTabs[0].steps)).toBe(true);
  });
});

describe("useGraphDocSync — the agent's new tab", () => {
  it("does not switch the user's view, and says the tab is there", async () => {
    const { serve } = stubFetch(makeDoc({ updated_at: "t-0" }));
    const { result } = renderHook(() => useGraphDocSync("t-1"));
    await waitFor(() => expect(result.current.loading).toBe(false));
    expect(result.current.agentNotice).toBeNull();

    serve(makeDoc({
      updated_at: "t-1",
      agent_tab_id: "tab-agent",
      tabs: [makeTab("tab-1"), makeTab("tab-agent", { title: "Erwinia", origin: "agent" })],
    }));
    await act(async () => { await sleep(2300); });
    expect(result.current.activeTabId).toBe("tab-1");
    expect(result.current.tabs).toHaveLength(2);
    expect(result.current.agentNotice).toEqual({ tabId: "tab-agent", title: "Erwinia" });
    act(() => result.current.dismissAgentNotice());
    expect(result.current.agentNotice).toBeNull();
  }, 8000);

  it("no notice for a tab the agent only edited", async () => {
    const { serve } = stubFetch(makeDoc({ updated_at: "t-0", tabs: [makeTab("tab-1"), makeTab("tab-b")] }));
    const { result } = renderHook(() => useGraphDocSync("t-1"));
    await waitFor(() => expect(result.current.loading).toBe(false));
    serve(makeDoc({ updated_at: "t-1", agent_tab_id: "tab-b", tabs: [makeTab("tab-1"), makeTab("tab-b", { title: "edited" })] }));
    await act(async () => { await sleep(2300); });
    expect(result.current.agentNotice).toBeNull();
  }, 8000);

  it("when no tab is on screen the agent's tab is shown, without a notice", async () => {
    const { serve } = stubFetch(makeDoc({ updated_at: "t-0", active_tab_id: null, panel_active: {}, tabs: [] }));
    const { result } = renderHook(() => useGraphDocSync("t-1"));
    await waitFor(() => expect(result.current.loading).toBe(false));
    serve(makeDoc({
      updated_at: "t-1", active_tab_id: null, panel_active: {}, agent_tab_id: "tab-agent",
      tabs: [makeTab("tab-agent", { origin: "agent" })],
    }));
    await act(async () => { await sleep(2300); });
    expect(result.current.activeTabId).toBe("tab-agent");
    expect(result.current.agentNotice).toBeNull();
  }, 8000);
});

describe("useGraphDocSync — reads that keep failing", () => {
  it("flags the content as possibly out of date after repeated failed reads, and clears it on recovery", async () => {
    let failing = false;
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      if (!String(input).includes("/graph-docs") || init?.method === "PUT") return { ok: true, json: async () => ({ ok: true }) } as Response;
      if (failing) return { ok: false, status: 503, json: async () => ({}) } as Response;
      return { ok: true, json: async () => ({ doc: makeDoc({ updated_at: "t-0" }), version: 1 }) } as Response;
    }));
    const { result } = renderHook(() => useGraphDocSync("t-1"));
    await waitFor(() => expect(result.current.loading).toBe(false));
    expect(result.current.readStale).toBe(false);
    failing = true;
    await act(async () => { await sleep(4600); });
    expect(result.current.readStale).toBe(true);
    failing = false;
    await act(async () => { await sleep(2300); });
    expect(result.current.readStale).toBe(false);
  }, 12000);
});

describe("useGraphDocSync — patchTab", () => {
  it("merges the patch into the target tab and flushes", async () => {
    const { puts } = stubFetch(makeDoc());
    const { result } = renderHook(() => useGraphDocSync("t-1"));
    await waitFor(() => expect(result.current.loading).toBe(false));

    act(() => {
      result.current.patchTab("tab-1", {
        steps: [{ step_id: "s", tool: "msconvert" }],
      });
    });
    expect(result.current.doc!.tabs[0].steps).toEqual([
      { step_id: "s", tool: "msconvert" },
    ]);
    await act(async () => { await sleep(150); });
    expect(puts.length).toBeGreaterThan(0);
  });

  it("carries the edited parameter keys with the next write and not with the ones after", async () => {
    const { puts } = stubFetch(makeDoc());
    const { result } = renderHook(() => useGraphDocSync("t-1"));
    await waitFor(() => expect(result.current.loading).toBe(false));

    act(() => {
      result.current.markEdited("tab-1", "s", ["a", "b"]);
      result.current.markEdited("tab-1", "s", ["a"]);
      result.current.patchTab("tab-1", { steps: [{ step_id: "s", tool: "msconvert", params: { a: 1, b: 2 } }] });
    });
    await act(async () => { await sleep(150); });
    expect(puts).toHaveLength(1);
    expect(puts[0].edited_keys).toEqual({ "tab-1": { s: ["a", "b"] } });

    act(() => { result.current.patchTab("tab-1", { title: "renamed" }); });
    await act(async () => { await sleep(150); });
    expect(puts).toHaveLength(2);
    expect("edited_keys" in puts[1]).toBe(false);
  });

  it("a write that fails is retried with the same edited keys", async () => {
    const puts: PutBody[] = [];
    const ok = (body: unknown) => ({ ok: true, json: async () => body }) as Response;
    vi.stubGlobal("fetch", vi.fn(async (_u: RequestInfo | URL, init?: RequestInit) => {
      if (init?.method !== "PUT") return ok({ doc: makeDoc() });
      puts.push(JSON.parse(String(init.body)) as PutBody);
      return puts.length === 1 ? ({ ok: false, status: 500, json: async () => ({}) } as Response) : ok({ ok: true, updated_at: "t-x" });
    }));
    const { result } = renderHook(() => useGraphDocSync("t-1"));
    await waitFor(() => expect(result.current.loading).toBe(false));

    act(() => {
      result.current.markEdited("tab-1", "s", ["a"]);
      result.current.patchTab("tab-1", { title: "x" });
    });
    await waitFor(() => expect(puts).toHaveLength(2), { timeout: 3000 });
    expect(puts[0].edited_keys).toEqual({ "tab-1": { s: ["a"] } });
    expect(puts[1].edited_keys).toEqual({ "tab-1": { s: ["a"] } });
  });

  it("debounces multiple patches into a single flush", async () => {
    const { puts } = stubFetch(makeDoc());
    const { result } = renderHook(() => useGraphDocSync("t-1"));
    await waitFor(() => expect(result.current.loading).toBe(false));

    act(() => {
      result.current.patchTab("tab-1", { title: "a" });
      result.current.patchTab("tab-1", { title: "b" });
      result.current.patchTab("tab-1", { title: "c" });
    });
    expect(puts).toHaveLength(0);
    await act(async () => { await sleep(150); });
    expect(puts).toHaveLength(1);
    expect(result.current.doc!.tabs[0].title).toEqual("c");
  });
});

describe("useGraphDocSync — renameTab + setActiveTabId", () => {
  it("renameTab updates the title", async () => {
    stubFetch(makeDoc());
    const { result } = renderHook(() => useGraphDocSync("t-1"));
    await waitFor(() => expect(result.current.loading).toBe(false));

    act(() => {
      result.current.renameTab("tab-1", "My Pipeline");
    });
    expect(result.current.doc!.tabs[0].title).toBe("My Pipeline");
  });

  it("setActiveTabId switches active and writes nothing (P5-W2: the window's own)", async () => {
    const { puts } = stubFetch(makeDoc({
      tabs: [makeTab("tab-1"), makeTab("tab-2", { title: "Two" })],
    }));
    const { result } = renderHook(() => useGraphDocSync("t-1"));
    await waitFor(() => expect(result.current.loading).toBe(false));

    act(() => {
      result.current.setActiveTabId("tab-2");
    });
    await act(async () => { await sleep(150); });
    expect(result.current.activeTabId).toBe("tab-2");
    expect(puts).toHaveLength(0);
  });
});

describe("useGraphDocSync — the other panel's tabs", () => {
  it("keeps a top-down tab verbatim when a bottom-up tab is edited", async () => {
    const td = makeTab("tab-td", {
      panel: "top-down",
      title: "TD",
      steps: [{ step_id: "c", tool: "msconvert" }],
    });
    const { puts } = stubFetch(makeDoc({
      panel_active: { "top-down": "tab-td", "bottom-up": "tab-1" },
      tabs: [td, makeTab("tab-1")],
    }));
    const { result } = renderHook(() => useGraphDocSync("t-1"));
    await waitFor(() => expect(result.current.loading).toBe(false));

    act(() => {
      result.current.patchTab("tab-1", {
        steps: [{ step_id: "s", tool: "msfragger-closed" }],
      });
    });
    await act(async () => { await sleep(150); });

    const last = puts[puts.length - 1];
    expect(last.doc.tabs.find((t) => t.tab_id === "tab-td")).toEqual(td);
    expect(last.doc.panel_active!["top-down"]).toBe("tab-td");
  });
});

// ── 乐观并发（设计稿 §6.4）────────────────────────────────────────────────
//
// 这一组用一个**会拒绝陈旧写入**的假服务端：PUT 带的 base_version 与当前版本
// 不等就回 409 并把自己那份文档带回去。测的正是"用户在画布上编辑的同时 agent
// 新建了 tab"这条真实路径——旧实现整份覆盖，agent 那个 tab 连同它的运行历史
// 一起消失。

type VersionedPut = { thread_id: string; doc: GraphDocV3; base_version?: number };

function stubVersionedServer(initial: GraphDocV3, version = 1) {
  let served: GraphDocV3 = initial;
  let current = version;
  const puts: Array<{ body: VersionedPut; status: number }> = [];
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (!url.includes("/graph-docs")) {
      return { ok: false, status: 404, json: async () => ({}) } as Response;
    }
    if (init?.method === "PUT") {
      const body = JSON.parse(String(init.body)) as VersionedPut;
      if (body.base_version !== undefined && body.base_version !== current) {
        puts.push({ body, status: 409 });
        return {
          ok: false,
          status: 409,
          json: async () => ({
            ok: false, error: "conflict", version: current, doc: served,
          }),
        } as Response;
      }
      current += 1;
      served = body.doc;
      puts.push({ body, status: 200 });
      return {
        ok: true,
        status: 200,
        json: async () => ({ ok: true, updated_at: `t-${current}`, version: current }),
      } as Response;
    }
    return {
      ok: true,
      status: 200,
      json: async () => ({ doc: served, version: current }),
    } as Response;
  });
  vi.stubGlobal("fetch", fetchMock);
  return {
    puts,
    /** agent 在服务端写了一版（版本号跟着涨）。 */
    agentWrites: (doc: GraphDocV3) => { served = doc; current += 1; },
  };
}

describe("useGraphDocSync — 写入冲突", () => {
  it("把 agent 新建的 tab 合进重试的那次写入，本地编辑不丢", async () => {
    const local = makeDoc({ updated_at: "t-1" });
    const server = stubVersionedServer(local, 1);
    const { result } = renderHook(() => useGraphDocSync("t-1"));
    await waitFor(() => expect(result.current.loading).toBe(false));

    act(() => {
      // 用户改了自己的 tab……
      result.current.patchTab("tab-1", {
        steps: [{ step_id: "s", tool: "msfragger-closed" }],
      });
      // ……同一个防抖窗口里 agent 在服务端建了一个新 tab。
      server.agentWrites(makeDoc({
        updated_at: "t-2",
        tabs: [makeTab("tab-1"), makeTab("tab-agent", {
          title: "Erwinia", origin: "agent",
          steps: [{ step_id: "msfragger", tool: "msfragger-closed" }],
        })],
      }));
    });
    await act(async () => { await sleep(200); });

    expect(server.puts.map((p) => p.status)).toEqual([409, 200]);
    expect(server.puts[0].body.base_version).toBe(1);
    expect(server.puts[1].body.base_version).toBe(2);

    const written = server.puts[1].body.doc;
    expect(written.tabs.map((t) => t.tab_id).sort()).toEqual(["tab-1", "tab-agent"]);
    // 本地那份编辑仍在（不是被服务端整份覆盖）……
    expect(written.tabs.find((t) => t.tab_id === "tab-1")!.steps).toEqual([
      { step_id: "s", tool: "msfragger-closed" },
    ]);
    // ……agent 的 tab 也在，且是服务端那份内容。
    expect(written.tabs.find((t) => t.tab_id === "tab-agent")!.steps).toHaveLength(1);
    // 合并结果同样落到本地状态，否则下一次 flush 又会把它删掉。
    expect(result.current.doc!.tabs.map((t) => t.tab_id).sort()).toEqual([
      "tab-1", "tab-agent",
    ]);
  }, 8000);

  it("同 id 不同面板的两个 tab 不会互相吞掉", async () => {
    const local = makeDoc({ updated_at: "t-1" });
    const server = stubVersionedServer(local, 1);
    const { result } = renderHook(() => useGraphDocSync("t-1"));
    await waitFor(() => expect(result.current.loading).toBe(false));

    act(() => {
      result.current.patchTab("tab-1", { title: "mine" });
      server.agentWrites(makeDoc({
        updated_at: "t-2",
        panel_active: { "top-down": "tab-1", "bottom-up": "tab-1" },
        tabs: [
          makeTab("tab-1"),
          makeTab("tab-1", { panel: "top-down", title: "theirs" }),
        ],
      }));
    });
    await act(async () => { await sleep(200); });

    const written = server.puts[server.puts.length - 1].body.doc;
    expect(written.tabs).toHaveLength(2);
    expect(written.tabs.find((t) => t.panel === "bottom-up")!.title).toEqual("mine");
    expect(written.tabs.find((t) => t.panel === "top-down")!.title).toEqual("theirs");
  }, 8000);

  it("连续三次冲突后采纳服务端那份并警告", async () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    const local = makeDoc({ updated_at: "t-1" });
    // 每次写入前服务端都又变了一版：三次重试都拿不到锁。
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (!url.includes("/graph-docs")) {
        return { ok: false, status: 404, json: async () => ({}) } as Response;
      }
      if (init?.method === "PUT") {
        return {
          ok: false, status: 409,
          json: async () => ({
            ok: false, error: "conflict", version: 9,
            doc: makeDoc({ updated_at: "t-9", tabs: [makeTab("tab-server")] }),
          }),
        } as Response;
      }
      return { ok: true, status: 200, json: async () => ({ doc: local, version: 1 }) } as Response;
    });
    vi.stubGlobal("fetch", fetchMock);

    const { result } = renderHook(() => useGraphDocSync("t-1"));
    await waitFor(() => expect(result.current.loading).toBe(false));
    act(() => {
      result.current.patchTab("tab-1", { title: "x" });
    });
    await act(async () => { await sleep(300); });

    const puts = fetchMock.mock.calls.filter(([, init]) => init?.method === "PUT");
    expect(puts).toHaveLength(3);
    expect(warn).toHaveBeenCalled();
    expect(result.current.doc!.tabs.map((t) => t.tab_id)).toEqual(["tab-server"]);
    warn.mockRestore();
  }, 8000);
});

/** A backend with a version: PUT answers 409 (with the current document) when the base is stale. */
function versionedBackend(initial: GraphDocV3) {
  let doc = initial;
  let version = 1;
  let getsFail = false;
  const puts: PutBody[] = [];
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    if (!String(input).includes("/graph-docs")) return { ok: false, status: 404, json: async () => ({}) } as Response;
    if (init?.method === "PUT") {
      const body = JSON.parse(String(init.body)) as PutBody & { base_version?: number };
      puts.push(body);
      if (body.base_version !== version) {
        return { ok: false, status: 409, json: async () => ({ ok: false, version, doc }) } as Response;
      }
      doc = { ...body.doc, updated_at: `u${++version}` };
      return { ok: true, status: 200, json: async () => ({ ok: true, updated_at: doc.updated_at, version }) } as Response;
    }
    if (getsFail) throw new TypeError("offline");
    return { ok: true, json: async () => ({ doc, version }) } as Response;
  }));
  return {
    puts,
    failGets: () => { getsFail = true; },
    /** Another window's write: lands on the server without this window knowing. */
    otherWindow: (change: (d: GraphDocV3) => GraphDocV3) => { doc = { ...change(doc), updated_at: `u${++version}` }; },
    stored: () => doc,
  };
}

describe("useGraphDocSync — a 409 never undoes another window's close or reopen", () => {
  const T0 = "2026-10-03T00:00:00Z";
  it("window 1 closes A, this window edits B, the retry leaves A closed", async () => {
    const be = versionedBackend(makeDoc({ tabs: [makeTab("A"), makeTab("B")] }));
    const { result } = renderHook(() => useGraphDocSync("t-1"));
    await waitFor(() => expect(result.current.loading).toBe(false));
    be.otherWindow((d) => ({ ...d, tabs: d.tabs.map((t) => (t.tab_id === "A" ? { ...t, closed_at: T0 } : t)) }));
    act(() => { result.current.patchTab("B", { title: "edited" }); });
    await act(async () => { await sleep(400); });
    const A = be.stored().tabs.find((t) => t.tab_id === "A")!;
    const B = be.stored().tabs.find((t) => t.tab_id === "B")!;
    expect(A.closed_at).toBe(T0);
    expect(B.title).toBe("edited");
    expect(result.current.tabs.map((t) => t.tab_id)).toEqual(["B"]);
  });

  it("window 1 reopens A, this window edits B, the retry leaves A open", async () => {
    const be = versionedBackend(makeDoc({ tabs: [makeTab("A", { closed_at: T0 }), makeTab("B")], active_tab_id: "B", panel_active: { "bottom-up": "B", "top-down": null } }));
    const { result } = renderHook(() => useGraphDocSync("t-1"));
    await waitFor(() => expect(result.current.loading).toBe(false));
    be.otherWindow((d) => ({ ...d, tabs: d.tabs.map((t) => { const { closed_at: _c, ...r } = t; return t.tab_id === "A" ? (r as GraphTab) : t; }) }));
    act(() => { result.current.patchTab("B", { title: "edited" }); });
    await act(async () => { await sleep(400); });
    expect(be.stored().tabs.find((t) => t.tab_id === "A")!.closed_at ?? null).toBeNull();
    expect(be.stored().tabs.find((t) => t.tab_id === "B")!.title).toBe("edited");
  });

  it("this window's own close survives its 409 retry", async () => {
    const be = versionedBackend(makeDoc({ tabs: [makeTab("A"), makeTab("B")] }));
    const { result } = renderHook(() => useGraphDocSync("t-1"));
    await waitFor(() => expect(result.current.loading).toBe(false));
    be.otherWindow((d) => ({ ...d, tabs: d.tabs.map((t) => (t.tab_id === "B" ? { ...t, title: "theirs" } : t)) }));
    act(() => { result.current.closeTab("A"); });
    await act(async () => { await sleep(400); });
    expect(be.stored().tabs.find((t) => t.tab_id === "A")!.closed_at).toBeTruthy();
    expect(be.stored().tabs.find((t) => t.tab_id === "B")!.title).toBe("theirs");
  });

  it("a tab the agent added meanwhile comes back with its pointer and a notice", async () => {
    const be = versionedBackend(makeDoc({ active_tab_id: "A", panel_active: { "bottom-up": "A", "top-down": null }, tabs: [makeTab("A")] }));
    const { result } = renderHook(() => useGraphDocSync("t-1"));
    await waitFor(() => expect(result.current.loading).toBe(false));
    be.otherWindow((d) => ({ ...d, agent_tab_id: "G", tabs: [...d.tabs, makeTab("G", { title: "agent", origin: "agent" })] }));
    act(() => { result.current.patchTab("A", { title: "mine" }); });
    await act(async () => { await sleep(400); });
    expect(be.stored().agent_tab_id).toBe("G");
    expect(result.current.agentNotice).toEqual({ tabId: "G", title: "agent" });
    expect(result.current.activeTabId).toBe("A"); // the view is not switched
  });
});

describe("useGraphDocSync — a poll that returns while a save is under way", () => {
  it("is discarded: the stale document does not replace the local close", async () => {
    let releasePut: () => void = () => {};
    const gate = new Promise<void>((r) => { releasePut = r; });
    const staleDoc = makeDoc({ updated_at: "old", tabs: [makeTab("tab-1"), makeTab("tab-2")] });
    let served = staleDoc;
    let gets = 0;
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      if (!String(input).includes("/graph-docs")) return { ok: false, status: 404, json: async () => ({}) } as Response;
      if (init?.method === "PUT") {
        await gate; // the PUT stays in flight
        served = { ...(JSON.parse(String(init.body)).doc as GraphDocV3), updated_at: "new" };
        return { ok: true, status: 200, json: async () => ({ ok: true, updated_at: "new", version: 2 }) } as Response;
      }
      const first = gets++ === 0;
      // The GET reads the server now (a document without the close) and answers late.
      const snapshot = first ? served : { ...served, updated_at: "from-before-the-save" };
      if (!first) await new Promise((r) => setTimeout(r, 600));
      return { ok: true, json: async () => ({ doc: snapshot, version: 1 }) } as Response;
    }));
    const { result } = renderHook(() => useGraphDocSync("t-1"));
    await waitFor(() => expect(result.current.loading).toBe(false), { timeout: 5000 });
    act(() => { result.current.closeTab("tab-2"); });
    await act(async () => { await sleep(2500); }); // a poll starts and the save is in flight
    await act(async () => { await sleep(1500); }); // the poll's late answer arrives
    expect(result.current.closedTabs.map((t) => t.tab_id)).toEqual(["tab-2"]);
    await act(async () => { releasePut(); await sleep(200); });
    expect(result.current.closedTabs.map((t) => t.tab_id)).toEqual(["tab-2"]);
  }, 20000);
});

// P3-D2 round 4 (DEC-098): the graph's exclusion is a conditional pending operation, not an edit of the tab.
describe("useGraphDocSync — excludeSamples is conditional on the manifest the run was made from", () => {
  const run = { manifest_id: "m1", version: 1 };
  const withSamples = (id: string, manifest: string, excluded: string[] = []) =>
    makeTab(id, { samples: { manifest_id: manifest, version: 1, excluded } } as never);
  const samplesOf = (d: GraphDocV3, id: string) =>
    (d.tabs.find((t) => t.tab_id === id) as unknown as { samples: { manifest_id: string; excluded: string[] } }).samples;
  const moveToM2 = (d: GraphDocV3) => ({ ...d, tabs: d.tabs.map((t) => (t.tab_id === "A" ? withSamples("A", "m2") : t)) });
  const base = () => makeDoc({ active_tab_id: "A", panel_active: { "bottom-up": "A", "top-down": null }, tabs: [withSamples("A", "m1"), makeTab("B")] });

  it("another window moved the tab to m2 before the write: the 409 merge keeps m2 and drops the exclusion", async () => {
    const be = versionedBackend(base());
    const { result } = renderHook(() => useGraphDocSync("t-1"));
    await waitFor(() => expect(result.current.loading).toBe(false));
    be.otherWindow(moveToM2);
    act(() => { result.current.excludeSamples("A", ["S7"], run); });
    await act(async () => { await sleep(400); });
    expect(samplesOf(be.stored(), "A")).toMatchObject({ manifest_id: "m2", excluded: [] });
    // nothing carrying the old manifest was ever sent after the conflict
    const afterConflict = be.puts.slice(1).map((p) => samplesOf(p.doc, "A").manifest_id);
    expect(afterConflict).not.toContain("m1");
    expect(samplesOf(result.current.doc!, "A")).toMatchObject({ manifest_id: "m2", excluded: [] });
  });

  it("the same, with every later read failing (nothing is read back to find out)", async () => {
    const be = versionedBackend(base());
    const { result } = renderHook(() => useGraphDocSync("t-1"));
    await waitFor(() => expect(result.current.loading).toBe(false));
    be.failGets();
    be.otherWindow(moveToM2);
    act(() => { result.current.excludeSamples("A", ["S7"], run); });
    await act(async () => { await sleep(400); });
    expect(samplesOf(be.stored(), "A")).toMatchObject({ manifest_id: "m2", excluded: [] });
    expect(be.puts.slice(1).map((p) => samplesOf(p.doc, "A").manifest_id)).not.toContain("m1");
  });

  it("a 409 about something else (the manifest is the same): the exclusion is written onto the server's tab", async () => {
    const be = versionedBackend(base());
    const { result } = renderHook(() => useGraphDocSync("t-1"));
    await waitFor(() => expect(result.current.loading).toBe(false));
    be.otherWindow((d) => ({ ...d, tabs: d.tabs.map((t) => (t.tab_id === "B" ? { ...t, title: "theirs" } : t)) }));
    act(() => { result.current.excludeSamples("A", ["S7"], run); });
    await act(async () => { await sleep(400); });
    expect(samplesOf(be.stored(), "A")).toMatchObject({ manifest_id: "m1", excluded: ["S7"] });
    expect(be.stored().tabs.find((t) => t.tab_id === "B")!.title).toBe("theirs");
  });

  it("the old queue is still in flight when m2 appears: the exclusion queued meanwhile is dropped, and this window's other edit stays", async () => {
    const be = versionedBackend(base());
    const { result } = renderHook(() => useGraphDocSync("t-1"));
    await waitFor(() => expect(result.current.loading).toBe(false));
    const inner = globalThis.fetch;
    let release: () => void = () => {};
    const gate = new Promise<void>((r) => { release = r; });
    let held = false;
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      if (init?.method === "PUT" && !held) { held = true; await gate; }
      return inner(input, init);
    }));
    act(() => { result.current.patchTab("B", { title: "mine" }); });
    await waitFor(() => expect(held).toBe(true), { timeout: 2000 });
    be.otherWindow(moveToM2);
    act(() => { result.current.excludeSamples("A", ["S7"], run); }); // queued while the first save is under way
    release();
    await act(async () => { await sleep(900); });
    expect(samplesOf(be.stored(), "A")).toMatchObject({ manifest_id: "m2", excluded: [] });
    expect(be.stored().tabs.find((t) => t.tab_id === "B")!.title).toBe("mine");
    expect(be.puts.slice(1).map((p) => samplesOf(p.doc, "A").manifest_id)).not.toContain("m1");
  });

  it("an exclusion dropped on tab A leaves this window's unsaved edit of tab B alone", async () => {
    const be = versionedBackend(base());
    const { result } = renderHook(() => useGraphDocSync("t-1"));
    await waitFor(() => expect(result.current.loading).toBe(false));
    be.otherWindow(moveToM2);
    act(() => { result.current.patchTab("B", { title: "mine" }); result.current.excludeSamples("A", ["S7"], run); });
    await act(async () => { await sleep(500); });
    expect(be.stored().tabs.find((t) => t.tab_id === "B")!.title).toBe("mine");
    expect(samplesOf(be.stored(), "A")).toMatchObject({ manifest_id: "m2", excluded: [] });
  });
});

// P3-D2 round 5 (DEC-103): a stale manifest is never written back by an unrelated edit of the tab.
describe("useGraphDocSync — the sample list is the server's unless this window edited it", () => {
  const withSamples = (id: string, manifest: string) => makeTab(id, { samples: { manifest_id: manifest, version: 1, excluded: [] } } as never);
  const samplesOf = (d: GraphDocV3, id: string) =>
    (d.tabs.find((t) => t.tab_id === id) as unknown as { samples: { manifest_id: string } }).samples;
  const base = () => makeDoc({ active_tab_id: "A", panel_active: { "bottom-up": "A", "top-down": null }, tabs: [withSamples("A", "m1"), makeTab("B")] });
  const moveToM2 = (d: GraphDocV3) => ({ ...d, tabs: d.tabs.map((t) => (t.tab_id === "A" ? withSamples("A", "m2") : t)) });

  it("an edit of the tab's title after another window moved it to m2 leaves m2 in place", async () => {
    const be = versionedBackend(base());
    const { result } = renderHook(() => useGraphDocSync("t-1"));
    await waitFor(() => expect(result.current.loading).toBe(false));
    be.otherWindow(moveToM2);
    act(() => { result.current.patchTab("A", { title: "renamed" }); });
    await act(async () => { await sleep(500); });
    expect(samplesOf(be.stored(), "A").manifest_id).toBe("m2");
    expect((be.stored().tabs.find((t) => t.tab_id === "A") as GraphTab).title).toEqual("renamed");
  });

  it("an edit of the sample list itself is this window's to write (last writer wins)", async () => {
    const be = versionedBackend(base());
    const { result } = renderHook(() => useGraphDocSync("t-1"));
    await waitFor(() => expect(result.current.loading).toBe(false));
    be.otherWindow(moveToM2);
    act(() => { result.current.patchTab("A", { samples: { manifest_id: "m3", version: 1, excluded: [] } } as never); });
    await act(async () => { await sleep(500); });
    expect(samplesOf(be.stored(), "A").manifest_id).toBe("m3");
  });

  it("excluding against a manifest the local tab no longer has queues nothing and says changed", async () => {
    const be = versionedBackend(base());
    const { result } = renderHook(() => useGraphDocSync("t-1"));
    await waitFor(() => expect(result.current.loading).toBe(false));
    act(() => { result.current.patchTab("A", { samples: { manifest_id: "m2", version: 1, excluded: [] } } as never); });
    await act(async () => { await sleep(400); });
    const sent = be.puts.length;
    let pending: Promise<{ outcome: string }> | null = null;
    act(() => { pending = result.current.excludeSamples("A", ["S7"], { manifest_id: "m1", version: 1 }); });
    const out = await pending!;
    await act(async () => { await sleep(400); });
    expect(out).toMatchObject({ outcome: "changed" });
    expect(be.puts.length).toBe(sent);
  });

  it("a dropped exclusion is reported to the caller as it is dropped", async () => {
    const be = versionedBackend(base());
    const { result } = renderHook(() => useGraphDocSync("t-1"));
    await waitFor(() => expect(result.current.loading).toBe(false));
    be.otherWindow(moveToM2);
    let pending: Promise<{ outcome: string; dropped: Promise<unknown> }> | null = null;
    act(() => { pending = result.current.excludeSamples("A", ["S7"], { manifest_id: "m1", version: 1 }); });
    const q = await pending!;
    expect(q.outcome).toBe("queued");
    let dropped = false;
    void q.dropped.then(() => { dropped = true; });
    await act(async () => { await sleep(500); });
    expect(dropped).toBe(true);
  });
});

describe("useGraphDocSync — giving up after three conflicts tells the exclusion's caller", () => {
  it("the exclusion that was sent and given up settles as dropped", async () => {
    const doc = makeDoc({ active_tab_id: "A", panel_active: { "bottom-up": "A", "top-down": null }, tabs: [makeTab("A", { samples: { manifest_id: "m1", version: 1, excluded: [] } } as never)] });
    let version = 1;
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      if (!String(input).includes("/graph-docs")) return { ok: false, status: 404, json: async () => ({}) } as Response;
      if (init?.method === "PUT") { version += 1; return { ok: false, status: 409, json: async () => ({ ok: false, version, doc }) } as Response; }
      return { ok: true, json: async () => ({ doc, version }) } as Response;
    }));
    vi.spyOn(console, "warn").mockImplementation(() => {});
    const { result } = renderHook(() => useGraphDocSync("t-1"));
    await waitFor(() => expect(result.current.loading).toBe(false));
    let pending: Promise<{ outcome: string; dropped: Promise<unknown> }> | null = null;
    act(() => { pending = result.current.excludeSamples("A", ["S7"], { manifest_id: "m1", version: 1 }); });
    const q = await pending!;
    expect(q.outcome).toBe("queued");
    let dropped = false;
    void q.dropped.then(() => { dropped = true; });
    await act(async () => { await sleep(600); });
    expect(dropped).toBe(true);
  });
});
