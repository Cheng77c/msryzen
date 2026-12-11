import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import type { GraphDocV3, GraphPanel, GraphTab } from "@/lib/graph-doc";
import { resetToolRegistry, type RegistryTool } from "@/lib/tool-registry/registry";
import { WorkbenchPanel, tabBadge } from "./WorkbenchPanel";
import { afterAll as pinAfterAll, beforeAll as pinBeforeAll } from "vitest";
import { setDefaultGraphDocChannel } from "@/hooks/use-graph-doc-sync";
// P5-W2: this file pins the whole-document PUT channel, which stays as the fallback for a backend
// without PATCH /graph-docs; the per-tab PATCH channel is covered by src/hooks/p5w2/.
pinBeforeAll(() => setDefaultGraphDocChannel("put"));
pinAfterAll(() => setDefaultGraphDocChannel("patch"));


// GraphCanvas itself is covered by X6Canvas.test.tsx; here a stub lists the
// steps the panel hands it.
vi.mock("./GraphCanvas", async () => {
  const { createElement, forwardRef, useImperativeHandle } = await import("react");
  const GraphCanvas = forwardRef(function GraphCanvasStub(
    { steps }: { steps: { step_id: string; tool: string }[] },
    ref,
  ) {
    useImperativeHandle(ref, () => ({
      clientToLocal: (x: number, y: number) => ({ x, y }),
      fit: () => {},
      applyPositions: () => 0,
    }));
    return createElement(
      "div",
      null,
      steps.map((s) =>
        createElement("div", { key: s.step_id, "data-testid": `wb-node-${s.step_id}` }, s.tool),
      ),
    );
  });
  return { GraphCanvas, NODE_W: 210, NODE_H: 100 };
});

function tool(name: string, family: string[], extra: Partial<RegistryTool> = {}): RegistryTool {
  return {
    name, label: `L:${name}`, summary: `about ${name}`, family, version: "1",
    origin: "builtin", available: true, unavailable_reason: null,
    multi_parent: "single", inputs: [], outputs: [], ...extra,
  };
}

const TOOLS = [
  tool("msconvert", ["convert", "top-down", "bottom-up"], {
    declared_inputs: [
      { role: "spectra", type: "raw", extensions: [".raw"], required: false, from: "nearest", as: null },
      { role: "spectra_mzml", type: "mzml", extensions: [".mzML"], required: false, from: "nearest", as: null },
    ],
  }),
  tool("topfd", ["top-down", "deconvolution"]),
  tool("promex", ["top-down", "feature"], {
    available: false, unavailable_reason: "binary not found: /opt/promex",
  }),
  tool("msfragger-closed", ["bottom-up", "search-engine"], {
    declared_inputs: [
      { role: "spectra", type: "mzml", extensions: [".mzML"], required: false, from: "nearest", as: null },
      { role: "database", type: "fasta", extensions: [], required: true, from: "nearest", as: "param:database_path" },
    ],
  }),
  tool("ws-demo", ["bottom-up", "database"], { label: "WS Demo", origin: "workspace" }),
  tool("spectrum-qc", ["analysis"]),
];

function makeTab(tabId: string, panel: GraphPanel, title: string): GraphTab {
  return {
    tab_id: tabId, panel, title, origin: "user", steps: [], edges: [],
    positions: {}, runs: [], selection: [], raw_paths: [],
  };
}

/** GET /api/tools serves TOOLS; the thread's v3 graph document round-trips.
 *  `routes` answers any other URL containing one of its keys. */
function stubBackend(doc?: GraphDocV3, routes: Record<string, unknown> = {}) {
  let stored: GraphDocV3 = doc ?? {
    schema_version: 3,
    active_tab_id: "t1",
    panel_active: { "top-down": null, "bottom-up": "t1" },
    tabs: [makeTab("t1", "bottom-up", "Untitled-1")],
    updated_at: "u0",
  };
  let rev = 0;
  const ok = (body: unknown) => ({ ok: true, json: async () => body }) as Response;
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (/\/api\/tools(\?|$)/.test(url)) return ok({ rev: "r1", tools: TOOLS, invalid: [] });
    if (url.includes("/graph-docs")) {
      if (init?.method === "PUT") {
        stored = {
          ...(JSON.parse(String(init.body)).doc as GraphDocV3),
          updated_at: `u${++rev}`,
        };
        return ok({ ok: true, updated_at: stored.updated_at });
      }
      return ok({ doc: stored });
    }
    for (const [part, body] of Object.entries(routes)) {
      if (url.includes(part)) return ok(body);
    }
    return { ok: false, status: 404, json: async () => ({}) } as Response;
  });
  vi.stubGlobal("fetch", fetchMock);
  return { fetchMock, saved: () => stored };
}

describe("WorkbenchPanel", () => {
  afterEach(() => {
    // Unmount before dropping the fetch stub. Vitest runs afterEach in reverse
    // registration order, so Testing Library's own cleanup runs after this one
    // — and a test that ends with an edit still pending (e.g. one that failed
    // mid-body) would flush it into the real fetch, which cannot parse a
    // relative URL. cleanup() is idempotent.
    cleanup();
    resetToolRegistry();
    vi.unstubAllGlobals();
    window.localStorage.clear();
  });

  it("filters the registry palette by family", async () => {
    stubBackend();
    render(<WorkbenchPanel threadId="t1" />);
    expect(await screen.findByText("L:msfragger-closed")).toBeInTheDocument();
    expect(screen.getByText("L:spectrum-qc")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Top-down" }));
    for (const name of ["L:msconvert", "L:topfd", "L:promex"]) {
      expect(screen.getByText(name)).toBeInTheDocument();
    }
    for (const name of ["L:msfragger-closed", "WS Demo", "L:spectrum-qc"]) {
      expect(screen.queryByText(name)).toBeNull();
    }
    // Unavailable stays listed, greyed, with its reason — now a muted entry
    // tagged 不可用 whose floating card (not a native title) gives the reason.
    const promex = screen.getByText("L:promex").closest<HTMLElement>(".bu-palette__item")!;
    expect(promex).toHaveClass("bu-palette__item--unavailable");
    expect(promex).toHaveTextContent("不可用");
    act(() => promex.focus());
    expect(screen.getByRole("tooltip")).toHaveTextContent("binary not found: /opt/promex");
    act(() => promex.blur());

    fireEvent.click(screen.getByRole("button", { name: "分析" }));
    expect(screen.getByText("L:spectrum-qc")).toBeInTheDocument();
    expect(screen.queryByText("L:topfd")).toBeNull();

    fireEvent.click(screen.getByRole("button", { name: "Bottom-up" }));
    expect(screen.getByText("WS Demo")).toBeInTheDocument();
    expect(screen.queryByText("L:topfd")).toBeNull();
  });

  it("a workspace tool dropped on the canvas becomes a node in the bottom-up tab", async () => {
    const { fetchMock, saved } = stubBackend();
    render(<WorkbenchPanel threadId="t1" />);
    await screen.findByText("WS Demo");
    await screen.findByText("0 个步骤 · 0 条连线");

    fireEvent.drop(screen.getByTestId("wb-canvas"), {
      dataTransfer: {
        getData: (mime: string) => (mime === "application/x-bu-tool" ? "ws-demo" : ""),
      },
    });

    expect(await screen.findByTestId("wb-node-ws_demo")).toHaveTextContent("ws-demo");
    // The flush is debounced, so wait for the document to land before asking
    // how it travelled.
    await waitFor(() =>
      expect(saved().tabs.find((t) => t.tab_id === "t1")!.steps).toEqual([
        expect.objectContaining({ tool: "ws-demo" }),
      ]),
    );
    expect(
      fetchMock.mock.calls.some(
        ([u, i]) =>
          String(u).includes("/graph-docs") &&
          (i as RequestInit | undefined)?.method === "PUT",
      ),
    ).toBe(true);
  });

  it("lists both panels' tabs, and an edit here leaves the other panel's tab verbatim", async () => {
    const td: GraphTab = {
      ...makeTab("t-td", "top-down", "TD draft"),
      steps: [{ step_id: "c", tool: "msconvert" }],
    };
    const { saved } = stubBackend({
      schema_version: 3,
      active_tab_id: "t1",
      panel_active: { "top-down": "t-td", "bottom-up": "t1" },
      tabs: [
        td,
        makeTab("t1", "bottom-up", "Untitled-1"),
        makeTab("t2", "bottom-up", "Second"),
      ],
      updated_at: "u0",
    });
    render(<WorkbenchPanel threadId="t1" />);

    const tabEls = await screen.findAllByRole("tab");
    expect(tabEls).toHaveLength(3);
    // Quick tabs carry a state dot, not the TD/BU badge: the TD draft's
    // msconvert has no spectra chosen yet; the empty tabs show none.
    expect(
      tabEls.map((el) => el.querySelector(".wb-dot")?.getAttribute("data-state") ?? null),
    ).toEqual(["needsData", null, null]);
    expect(
      tabEls.map((el) => el.querySelector(".bu-tab__title")?.textContent),
    ).toEqual(["TD draft", "Untitled-1", "Second"]);

    // Drop a tool on the active (bottom-up) tab — the whole-document write
    // this triggers must carry the top-down tab through untouched.
    await screen.findByText("WS Demo");
    fireEvent.drop(screen.getByTestId("wb-canvas"), {
      dataTransfer: {
        getData: (mime: string) => (mime === "application/x-bu-tool" ? "ws-demo" : ""),
      },
    });

    await waitFor(() =>
      expect(saved().tabs.find((t) => t.tab_id === "t1")!.steps).toHaveLength(1),
    );
    expect(saved().tabs.find((t) => t.tab_id === "t-td")).toEqual(td);
  });

  it("quick tabs: four recent graphs, 'N more' opens the full list, dots show run and data state", async () => {
    window.localStorage.setItem("wb.recentTabs.t1", JSON.stringify(["g6", "g2", "g5", "gone"]));
    const tabs = [1, 2, 3, 4, 5, 6].map((i) => makeTab(`g${i}`, "bottom-up", `Graph ${i}`));
    tabs[1] = { ...tabs[1], steps: [{ step_id: "x", tool: "topfd" }] };
    tabs[4] = { ...tabs[4], steps: [{ step_id: "y", tool: "msfragger-closed" }] };
    const { saved } = stubBackend(
      {
        schema_version: 3,
        active_tab_id: "g1",
        panel_active: { "top-down": null, "bottom-up": "g1" },
        tabs,
        updated_at: "u0",
      },
      { "dag-tab-status": { steps: { x: { node_id: "n-x", status: "FAILED" } } } },
    );
    render(<WorkbenchPanel threadId="t1" />);

    // g1 is on the canvas, then the three most recent: in document order.
    await waitFor(() =>
      expect(screen.getAllByRole("tab").map((el) => el.getAttribute("data-tab-id"))).toEqual([
        "g1", "g2", "g5", "g6",
      ]),
    );
    expect(screen.getByTestId("wb-graph-name").textContent).toContain("Graph 1");
    // Recorded as used; the closed graph's id is pruned.
    await waitFor(() =>
      expect(JSON.parse(window.localStorage.getItem("wb.recentTabs.t1")!)).toEqual([
        "g1", "g6", "g2", "g5",
      ]),
    );
    // g5's search engine has no spectra/FASTA chosen; g2's latest run failed.
    await waitFor(() =>
      expect(
        screen.getAllByRole("tab").map((el) => el.querySelector(".wb-dot")?.getAttribute("data-state") ?? null),
      ).toEqual([null, "failed", "needsData", null]),
    );

    const more = screen.getByTestId("wb-tabs-more");
    expect(more.textContent).toBe("另有 2 个");
    fireEvent.click(more);
    const panel = screen.getByTestId("wb-graph-panel");
    expect(within(panel).getAllByTestId("wb-graph-row")).toHaveLength(6);

    // Closing from the list marks the graph closed (it stays in the document)
    // and drops it from the recent record.
    fireEvent.click(within(panel).getByRole("button", { name: "关闭 Graph 6" }));
    await waitFor(() => expect(saved().tabs.find((x) => x.tab_id === "g6")?.closed_at).toBeTruthy());
    expect(JSON.parse(window.localStorage.getItem("wb.recentTabs.t1")!)).not.toContain("g6");
  });

  it("tab strip: double-click renames (and marks the title as the user's), x closes, + adds", async () => {
    const withSteps: GraphTab = {
      ...makeTab("t2", "bottom-up", "Second"),
      origin: "agent",
      steps: [{ step_id: "tf", tool: "topfd" }],
    };
    const { saved } = stubBackend({
      schema_version: 3,
      active_tab_id: "t1",
      panel_active: { "top-down": null, "bottom-up": "t1" },
      agent_tab_id: "t2",
      tabs: [makeTab("t1", "bottom-up", "Untitled-1"), withSteps],
      updated_at: "u0",
    } as GraphDocV3);
    render(<WorkbenchPanel threadId="t1" />);

    const tabEls = await screen.findAllByRole("tab");
    // The TD/BU family moved to the graph list's secondary text.
    expect(tabEls[1].querySelector(".bu-tab__badge")).toBeNull();

    fireEvent.doubleClick(tabEls[1]);
    const input = tabEls[1].querySelector("input") as HTMLInputElement;
    fireEvent.change(input, { target: { value: "My search" } });
    fireEvent.keyDown(input, { key: "Enter" });
    await waitFor(() =>
      expect(saved().tabs.find((x) => x.tab_id === "t2")).toMatchObject({
        title: "My search", title_by: "user",
      }),
    );
    expect((saved() as GraphDocV3 & { agent_tab_id?: string }).agent_tab_id).toBe("t2");

    fireEvent.click(screen.getByRole("button", { name: "新建图" }));
    await waitFor(() => expect(saved().tabs).toHaveLength(3));

    fireEvent.click(screen.getByRole("button", { name: "关闭 My search" }));
    await waitFor(() => expect(saved().tabs.find((x) => x.tab_id === "t2")?.closed_at).toBeTruthy());
    expect(saved().tabs).toHaveLength(3); // marked, not removed
  });

  const docOf = (tab: GraphTab): GraphDocV3 => ({
    schema_version: 3,
    active_tab_id: tab.tab_id,
    panel_active: { "top-down": null, "bottom-up": tab.tab_id },
    tabs: [tab],
    updated_at: "u0",
  });

  it("lays out and saves a tab whose steps arrived without positions", async () => {
    // A template or workflow built on the server: no step has a position, and
    // the canvas would stack every card on the origin.
    const { saved } = stubBackend(
      docOf({
        ...makeTab("t1", "bottom-up", "LFQ"),
        steps: [
          { step_id: "search", tool: "msfragger-closed" },
          { step_id: "qc", tool: "spectrum-qc" },
        ],
        edges: [{ from: "search", to: "qc" }],
        positions: {},
      }),
    );
    render(<WorkbenchPanel threadId="t1" />);
    await waitFor(() => {
      const pos = saved().tabs[0].positions as Record<string, { x: number; y: number }>;
      expect(Object.keys(pos).sort()).toEqual(["qc", "search"]);
      expect(pos.search).not.toEqual(pos.qc);
    });
  });

  const agentTab = (params: Record<string, unknown> = {}): GraphTab => ({
    ...makeTab("t1", "bottom-up", "Agent workflow"),
    steps: [{ step_id: "search", tool: "msfragger-closed", params: { database_path: "", ...params } }],
    positions: { search: { x: 0, y: 0 } },
    raw_paths: ["/data/day30a_1.mzML"],
  });

  it("reports a FASTA nobody supplied as missing", async () => {
    stubBackend(docOf(agentTab()));
    render(<WorkbenchPanel threadId="t1" />);
    expect(await screen.findByTestId("wb-readiness")).toHaveTextContent("缺少 1 项数据");
  });

  it("takes the FASTA the tab's last run was given, instead of reporting it missing", async () => {
    // The agent's run injected the FASTA as a run input; it is on the run
    // record, not the tab.
    const { saved } = stubBackend(docOf(agentTab()), {
      "/api/dag-tab-runs": {
        runs: [{ run_id: "r1", metadata: { fasta_path: "/ws/db/target_decoy.fasta" } }],
      },
    });
    render(<WorkbenchPanel threadId="t1" />);
    await waitFor(() =>
      expect(screen.getByTestId("wb-readiness")).toHaveTextContent("数据已齐备"),
    );
    await waitFor(() => expect(saved().tabs[0].fasta_path).toBe("/ws/db/target_decoy.fasta"));
  });

  it("takes the spectra and FASTA a run was given when the tab holds neither", async () => {
    // The agent's LFQ run: msconvert at the root reads the spectra, the search
    // step the FASTA; both are on the run record only.
    const { saved } = stubBackend(
      docOf({
        ...makeTab("t1", "bottom-up", "Agent workflow"),
        steps: [
          { step_id: "convert", tool: "msconvert" },
          { step_id: "search", tool: "msfragger-closed", params: { database_path: "" } },
        ],
        edges: [{ from: "convert", to: "search" }],
        positions: { convert: { x: 0, y: 0 }, search: { x: 330, y: 0 } },
      }),
      {
        "/api/dag-tab-runs": {
          runs: [{
            run_id: "r1",
            metadata: {
              fasta_path: "/ws/erwinia/erwinia-decoys.fas",
              raw_paths: ["/ws/erwinia/pxd000001.mzML"],
            },
          }],
        },
      },
    );
    render(<WorkbenchPanel threadId="t1" />);
    await waitFor(() =>
      expect(screen.getByTestId("wb-readiness")).toHaveTextContent("数据已齐备"),
    );
    await waitFor(() => {
      const tab = saved().tabs[0];
      expect(tab.raw_paths).toEqual(["/ws/erwinia/pxd000001.mzML"]);
      expect(tab.fasta_path).toBe("/ws/erwinia/erwinia-decoys.fas");
    });
  });

  it("counts a FASTA named in the step's own params as supplied", async () => {
    stubBackend(docOf(agentTab({ database_path: "/ws/db/target_decoy.fasta" })));
    render(<WorkbenchPanel threadId="t1" />);
    expect(await screen.findByTestId("wb-readiness")).toHaveTextContent("数据已齐备");
  });
});

describe("tabBadge", () => {
  const byName = {
    flashdeconv: { family: ["top-down", "deconvolution"] },
    toppic: { family: ["top-down", "search-engine"] },
    maxquant: { family: ["bottom-up", "search-engine", "quant"] },
    msconvert: { family: ["convert", "top-down", "bottom-up"] },
  } as unknown as Parameters<typeof tabBadge>[1];

  it("names the side from the tools on the tab, not the tab's panel", () => {
    expect(tabBadge([{ tool: "flashdeconv" }, { tool: "toppic" }], byName)).toBe("TD");
    expect(tabBadge([{ tool: "maxquant" }], byName)).toBe("BU");
    expect(tabBadge([{ tool: "toppic" }, { tool: "maxquant" }], byName)).toBe("TD+BU");
  });

  it("shows nothing when no tool is specific to either side", () => {
    expect(tabBadge([], byName)).toBe("");
    expect(tabBadge([{ tool: "msconvert" }, { tool: "unknown" }], byName)).toBe("");
  });
});
