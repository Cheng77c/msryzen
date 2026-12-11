// The tool rail's 模板 tab: GET /api/templates grouped by where each template
// comes from and searchable; a click (or a drop on the canvas) writes the
// template's steps and edges into the graph document — into the active tab
// when it is empty, into a new tab named after the template otherwise.
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { GraphDocV3, GraphTab } from "@/lib/graph-doc";
import { resetToolRegistry, type RegistryTool } from "@/lib/tool-registry/registry";
import { TemplateGallery, type TemplateLite } from "./TemplateGallery";
import { WorkbenchPanel } from "./WorkbenchPanel";
import { afterAll as pinAfterAll, beforeAll as pinBeforeAll } from "vitest";
import { setDefaultGraphDocChannel } from "@/hooks/use-graph-doc-sync";
// P5-W2: this file pins the whole-document PUT channel, which stays as the fallback for a backend
// without PATCH /graph-docs; the per-tab PATCH channel is covered by src/hooks/p5w2/.
pinBeforeAll(() => setDefaultGraphDocChannel("put"));
pinAfterAll(() => setDefaultGraphDocChannel("patch"));


vi.mock("sonner", () => ({ toast: { success: vi.fn(), error: vi.fn(), warning: vi.fn() } }));

const spy = vi.hoisted(() => ({ fits: 0 }));

vi.mock("./GraphCanvas", async () => {
  const { createElement, forwardRef, useImperativeHandle } = await import("react");
  const GraphCanvas = forwardRef(function GraphCanvasStub(
    { steps }: { steps: { step_id: string; tool: string }[] },
    ref,
  ) {
    useImperativeHandle(ref, () => ({
      clientToLocal: (x: number, y: number) => ({ x, y }),
      fit: () => {
        spy.fits += 1;
      },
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

function tool(name: string): RegistryTool {
  return {
    name, label: `L:${name}`, summary: "", family: ["bottom-up", "convert"], version: "1",
    origin: "builtin", available: true, unavailable_reason: null, multi_parent: "single",
    inputs: [], outputs: [],
  };
}

const TEMPLATES = [
  { id: "topdown-topfd", label: "Top-down — TopPIC (TopFD)", description: "TopFD 去卷积后 TopPIC 检索", origin: "official", step_count: 3,
    raw_types: [".raw", ".mzML"] },
  { id: "fp-basic-search", label: "FragPipe — fp-basic-search", description: "闭式检索", origin: "official", step_count: 3 },
  { id: "fp-nonspecific-hla", label: "FragPipe — fp-nonspecific-hla", description: "HLA 非特异酶切", origin: "official", step_count: 6,
    runtime_badge: "耗时很长", estimated_runtime: "约 8–13 小时", runtime_note: "建议单独运行。" },
  { id: "my-closed", label: "我的闭式流程", description: null, origin: "user", scope: "workspace", step_count: 2,
    provenance: { thread_id: "t0", saved_at: "2026-09-18T09:00:00Z", saved_by: "review",
                  run: { steps: [], facts: {} } } },
];

const BASIC_SEARCH = {
  id: "fp-basic-search",
  label: "FragPipe — fp-basic-search",
  origin: "official",
  steps: [
    { step_id: "convert", tool: "msconvert", params: {} },
    { step_id: "search", tool: "msfragger-closed", params: { precursor_mass_tolerance: 20 } },
    { step_id: "rescore", tool: "percolator", params: {}, inputs: { pin: { from: "search.pin" } } },
  ],
  edges: [
    { from: "convert", to: "search" },
    { from: "search", to: "rescore" },
  ],
};

function tab(id: string, title: string, extra: Partial<GraphTab> = {}): GraphTab {
  return {
    tab_id: id, panel: "bottom-up", title, origin: "user", steps: [], edges: [],
    positions: {}, runs: [], selection: [], raw_paths: [], ...extra,
  };
}

function stubBackend(
  first: GraphTab,
  templates: TemplateLite[] = TEMPLATES,
  statuses: Record<string, string> = {},
) {
  let stored: GraphDocV3 = {
    schema_version: 3, active_tab_id: first.tab_id,
    panel_active: { "top-down": null, "bottom-up": first.tab_id },
    tabs: [first],
    updated_at: "u0",
  };
  let rev = 0;
  // The gallery re-reads the list after a save or a delete, so the stub keeps
  // its own copy of it — that is what makes "the new card shows up" testable.
  let list: TemplateLite[] = templates.map((t) => ({ ...t }));
  const posted: { id: string; body: Record<string, unknown> }[] = [];
  const deleted: string[] = [];
  const deleteUrls: string[] = [];
  const ok = (body: unknown) => ({ ok: true, json: async () => body }) as Response;
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    const one = /\/api\/templates\/([^?/]+)(?:\?.*)?$/.exec(url);
    if (one && init?.method === "POST") {
      const body = JSON.parse(String(init.body)) as Record<string, unknown>;
      posted.push({ id: one[1], body });
      list = [...list, {
        id: one[1], label: String(body.label ?? one[1]), description: null,
        origin: "user", step_count: 1,
        provenance: { thread_id: String(body.thread_id ?? ""), saved_at: "2026-09-19T10:00:00Z" },
      }];
      return ok({ ok: true, id: one[1], path: `/tpl/user/${one[1]}.yaml`,
                  overwrote: false, slots: [{ step_id: "x", kind: "param", name: "database_path" }] });
    }
    if (one && init?.method === "DELETE") {
      deleted.push(one[1]);
      deleteUrls.push(url);
      list = list.filter((t) => t.id !== one[1]);
      return ok({ ok: true, id: one[1] });
    }
    if (/\/api\/templates\/fp-basic-search(\?|$)/.test(url)) return ok(BASIC_SEARCH);
    if (/\/api\/templates(\?|$)/.test(url)) return ok({ templates: list, warnings: [] });
    if (/\/api\/tools\/([^?]+)/.test(url)) return { ok: false, status: 404, json: async () => ({}) } as Response;
    if (/\/api\/tools(\?|$)/.test(url)) return ok({ rev: "r1", tools: [tool("msconvert")], invalid: [] });
    if (url.includes("/graph-docs")) {
      if (init?.method === "PUT") {
        stored = { ...(JSON.parse(String(init.body)).doc as GraphDocV3), updated_at: `u${++rev}` };
        return ok({ ok: true, updated_at: stored.updated_at });
      }
      return ok({ doc: stored });
    }
    if (url.includes("/dag-tab-status")) {
      const steps = Object.fromEntries(
        Object.entries(statuses).map(([id, status]) => [id, { node_id: `n-${id}`, status }]),
      );
      return ok({ steps, rev: "r1" });
    }
    return { ok: false, status: 404, json: async () => ({}) } as Response;
  });
  vi.stubGlobal("fetch", fetchMock);
  return {
    saved: () => stored, posted: () => posted, deleted: () => deleted, deleteUrls: () => deleteUrls,
    detailReads: () =>
      fetchMock.mock.calls.filter(([u]) => /\/api\/templates\/fp-basic-search(\?|$)/.test(String(u))).length,
  };
}

async function openTemplates() {
  await screen.findByText("L:msconvert");
  fireEvent.click(screen.getByRole("button", { name: "模板" }));
  return screen.findByTestId("wb-tpl-fp-basic-search");
}

beforeEach(() => {
  vi.unstubAllGlobals();
  spy.fits = 0;
});

afterEach(() => {
  cleanup();
  resetToolRegistry();
  vi.unstubAllGlobals();
});

describe("WorkbenchPanel templates tab", () => {
  it("shows the backend's reason when it refuses a template with a 409", async () => {
    stubBackend(tab("t1", "Untitled-1"));
    const inner = globalThis.fetch;
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) =>
      /\/api\/templates\/fp-basic-search(\?|$)/.test(String(input))
        ? ({
            ok: false, status: 409,
            json: async () => ({
              detail: "template 'fp-basic-search' cannot run here: easypqp (missing): 找不到程序 easypqp",
            }),
          } as Response)
        : inner(input, init)));
    const { toast } = await import("sonner");
    render(<WorkbenchPanel threadId="t1" />);
    fireEvent.click(await openTemplates());

    await waitFor(() =>
      expect(vi.mocked(toast.error)).toHaveBeenCalledWith(
        expect.stringContaining("找不到程序 easypqp"),
      ),
    );
    expect(vi.mocked(toast.error).mock.calls.at(-1)![0]).toContain("无法载入");
  });

  it("lists the templates grouped as 内置 / FragPipe 迁移 / 用户自定义, beside the 工具 tab", async () => {
    stubBackend(tab("t1", "Untitled-1"));
    render(<WorkbenchPanel threadId="t1" />);
    await openTemplates();

    // The switch is not the family filter the browser suite matches on.
    expect(screen.getByRole("button", { name: "工具" })).not.toHaveClass("bu-palette__tab");
    expect(screen.getByRole("button", { name: "模板" })).toHaveClass("wb-rail-tab--active");
    expect(screen.queryByRole("button", { name: "Top-down" })).toBeNull();
    expect(document.querySelector(".bu-palette__item")).toBeNull();

    const ids = (group: string) =>
      [...screen.getByTestId(`wb-tpl-group-${group}`).querySelectorAll("[data-testid^='wb-tpl-']")]
        .map((el) => el.getAttribute("data-testid"))
        .filter((id) => !id!.startsWith("wb-tpl-group-"));
    expect(ids("builtin")).toEqual(["wb-tpl-topdown-topfd"]);
    expect(ids("migrated")).toEqual(["wb-tpl-fp-basic-search", "wb-tpl-fp-nonspecific-hla"]);
    expect(ids("user")).toEqual(["wb-tpl-my-closed"]);
    expect(within(screen.getByTestId("wb-tpl-group-migrated")).getByRole("button", { name: /FragPipe 迁移/ }))
      .toBeInTheDocument();

    // Inside the FragPipe group the shared "FragPipe — " prefix is dropped
    // from the card; the full label stays in its title.
    const card = screen.getByTestId("wb-tpl-fp-nonspecific-hla");
    expect(card.querySelector(".bu-tpl-card__label")).toHaveTextContent(/^fp-nonspecific-hla$/);
    expect(card).toHaveAttribute("title", "FragPipe — fp-nonspecific-hla\nHLA 非特异酶切");
    expect(card).toHaveTextContent("HLA 非特异酶切");
    expect(card).toHaveTextContent("6 步");
    expect(screen.getByText("4 个模板")).toBeInTheDocument();

    // Back to 工具: the palette is there again.
    fireEvent.click(screen.getByRole("button", { name: "工具" }));
    expect(await screen.findByText("L:msconvert")).toBeInTheDocument();
  });

  it("searches by name, id and description", async () => {
    stubBackend(tab("t1", "Untitled-1"));
    render(<WorkbenchPanel threadId="t1" />);
    await openTemplates();
    const search = screen.getByRole("searchbox", { name: "搜索模板" });

    fireEvent.change(search, { target: { value: "basic" } });
    expect(screen.getByTestId("wb-tpl-fp-basic-search")).toBeInTheDocument();
    expect(screen.queryByTestId("wb-tpl-fp-nonspecific-hla")).toBeNull();
    expect(screen.queryByTestId("wb-tpl-group-builtin")).toBeNull();
    expect(screen.getByText("1 个模板")).toBeInTheDocument();

    fireEvent.change(search, { target: { value: "去卷积" } });
    expect(screen.getByTestId("wb-tpl-topdown-topfd")).toBeInTheDocument();
    expect(screen.queryByTestId("wb-tpl-fp-basic-search")).toBeNull();

    fireEvent.change(search, { target: { value: "no-such-template" } });
    expect(screen.getByText("无匹配的模板")).toBeInTheDocument();
  });

  it("loads into the active tab when it is empty, keeping its datasets unfilled otherwise", async () => {
    const { saved } = stubBackend(tab("t1", "Untitled-1", { raw_paths: ["/data/a.raw"] }));
    render(<WorkbenchPanel threadId="t1" />);
    fireEvent.click(await openTemplates());

    await waitFor(() => expect(saved().tabs[0].steps).toHaveLength(3));
    const doc = saved();
    expect(doc.tabs).toHaveLength(1);
    const t = doc.tabs[0];
    expect(t.tab_id).toBe("t1");
    expect(t.title).toBe("FragPipe — fp-basic-search");
    expect(t.template_id).toBe("fp-basic-search");
    expect(t.steps).toEqual(BASIC_SEARCH.steps);
    expect(t.edges).toEqual(BASIC_SEARCH.edges);
    expect(Object.keys(t.positions).sort()).toEqual(["convert", "rescore", "search"]);
    expect(t.selection).toEqual([]);
    // Datasets are the user's to pick: what the tab had stays, nothing is added.
    expect(t.raw_paths).toEqual(["/data/a.raw"]);
    expect(t.fasta_path).toBeUndefined();

    expect(await screen.findByTestId("wb-node-rescore")).toBeInTheDocument();
    await waitFor(() => expect(spy.fits).toBeGreaterThan(0));
  });

  it("opens a new tab named after the template when the active tab has steps", async () => {
    const busy = tab("t1", "Mine", { steps: [{ step_id: "x", tool: "msconvert" }] });
    const { saved } = stubBackend(busy);
    render(<WorkbenchPanel threadId="t1" />);
    fireEvent.click(await openTemplates());

    await waitFor(() => expect(saved().tabs).toHaveLength(2));
    const doc = saved();
    expect(doc.tabs[0]).toMatchObject({ tab_id: "t1", title: "Mine", steps: busy.steps });
    const added = doc.tabs[1];
    // P5-W2: the new tab is this window's active tab; the document's pointer is not moved
    await waitFor(() => expect(document.querySelector(`[role="tab"][data-tab-id="${added.tab_id}"]`)).toHaveAttribute("aria-selected", "true"));
    expect(added.title).toBe("FragPipe — fp-basic-search");
    expect(added.steps).toEqual(BASIC_SEARCH.steps);
    expect(added.edges).toEqual(BASIC_SEARCH.edges);
    expect(added.raw_paths).toEqual([]);

    const titles = (await screen.findAllByRole("tab")).map((el) => el.textContent);
    expect(titles).toEqual(["Mine", "FragPipe — fp-basic-search"]);
  });

  it("loads a template dropped on the canvas", async () => {
    const { saved } = stubBackend(tab("t1", "Untitled-1"));
    render(<WorkbenchPanel threadId="t1" />);
    await screen.findByText("L:msconvert");

    fireEvent.drop(screen.getByTestId("wb-canvas"), {
      dataTransfer: {
        getData: (mime: string) => (mime === "application/x-bu-template" ? "fp-basic-search" : ""),
      },
    });

    await waitFor(() => expect(saved().tabs[0].edges).toEqual(BASIC_SEARCH.edges));
    expect(saved().tabs[0].title).toBe("FragPipe — fp-basic-search");
  });

  it("saves the current canvas as a user template and lists it under 我的模板", async () => {
    const busy = tab("t1", "Mine", { steps: [{ step_id: "x", tool: "msconvert" }] });
    const { posted } = stubBackend(busy, TEMPLATES, { x: "COMPLETED" });
    render(<WorkbenchPanel threadId="t1" />);
    await openTemplates();

    fireEvent.click(screen.getByTestId("wb-tpl-save"));
    fireEvent.change(screen.getByLabelText("标识"), { target: { value: "my-run" } });
    fireEvent.change(screen.getByLabelText("名称"), { target: { value: "我的去卷积链" } });
    fireEvent.change(screen.getByLabelText("说明"), { target: { value: "跑通过的一条" } });
    fireEvent.click(screen.getByTestId("wb-tpl-save-confirm"));

    await waitFor(() => expect(posted()).toHaveLength(1));
    expect(posted()[0].id).toBe("my-run");
    expect(posted()[0].body).toMatchObject({
      thread_id: "t1", tab_id: "t1", label: "我的去卷积链", description: "跑通过的一条", scope: "workspace",
    });

    // The gallery re-reads the list, so the new template is there to load.
    const card = await screen.findByTestId("wb-tpl-my-run");
    expect(card).toHaveTextContent("我的去卷积链");
    expect(card).toHaveTextContent("保存于 2026-09-19");
    expect(screen.queryByTestId("wb-tpl-save-dialog")).toBeNull();
  });

  it("disables saving a canvas whose step has not completed, and names the step", async () => {
    stubBackend(tab("t1", "Mine", { steps: [{ step_id: "x", tool: "msconvert" }] }), TEMPLATES, { x: "FAILED" });
    render(<WorkbenchPanel threadId="t1" />);
    await openTemplates();
    expect(screen.getByTestId("wb-tpl-save")).toBeDisabled();
    expect(screen.getByTestId("wb-tpl-save-blocked")).toHaveTextContent("x");
  });

  it("reads a template with thread_id, and the scope of a saved one", async () => {
    stubBackend(tab("t1", "Untitled-1"));
    const inner = globalThis.fetch;
    const urls: string[] = [];
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const u = String(input);
      urls.push(u);
      if (/\/api\/templates\/my-closed\?/.test(u))
        return { ok: true, status: 200, json: async () => BASIC_SEARCH } as Response;
      return inner(input, init);
    }));
    render(<WorkbenchPanel threadId="t1" />);
    fireEvent.click(await openTemplates());
    await waitFor(() => expect(urls).toContain("/api/templates/fp-basic-search?thread_id=t1"));
    fireEvent.click(screen.getByTestId("wb-tpl-my-closed"));
    await waitFor(() => expect(urls).toContain("/api/templates/my-closed?thread_id=t1&scope=workspace"));
  });

  it("refuses to save an empty canvas", async () => {
    stubBackend(tab("t1", "Untitled-1"));
    render(<WorkbenchPanel threadId="t1" />);
    await openTemplates();
    expect(screen.getByTestId("wb-tpl-save")).toBeDisabled();
  });

  it("deletes a user template after the card asks to confirm", async () => {
    const { deleted, deleteUrls } = stubBackend(tab("t1", "Untitled-1"));
    render(<WorkbenchPanel threadId="t1" />);
    await openTemplates();

    const card = screen.getByTestId("wb-tpl-my-closed");
    expect(card).toHaveTextContent("沉淀自 2026-09-18 的成功运行");
    // Official templates offer no delete.
    expect(screen.queryByTestId("wb-del-topdown-topfd")).toBeNull();

    fireEvent.click(screen.getByTestId("wb-del-my-closed"));
    expect(deleted()).toEqual([]);              // asking is not deleting
    fireEvent.click(screen.getByTestId("wb-del-ok-my-closed"));

    await waitFor(() => expect(deleted()).toEqual(["my-closed"]));
    expect(deleteUrls()).toEqual(["/api/templates/my-closed?scope=workspace&thread_id=t1"]);
    await waitFor(() => expect(screen.queryByTestId("wb-tpl-my-closed")).toBeNull());
  });

  it("shows each card's data types and long-runtime tag, and 我的模板 first", async () => {
    stubBackend(tab("t1", "Untitled-1"));
    render(<WorkbenchPanel threadId="t1" />);
    await openTemplates();

    expect(screen.getByTestId("wb-tpl-topdown-topfd")).toHaveTextContent("3 步 · 数据 .raw / .mzML");
    const tag = within(screen.getByTestId("wb-tpl-fp-nonspecific-hla")).getByText("耗时很长");
    expect(tag).toHaveAttribute("title", "约 8–13 小时 建议单独运行。");
    const groups = [...document.querySelectorAll("[data-testid^='wb-tpl-group-']")].map((el) =>
      el.getAttribute("data-testid"),
    );
    expect(groups).toEqual(["wb-tpl-group-user", "wb-tpl-group-builtin", "wb-tpl-group-migrated"]);
    expect(within(screen.getByTestId("wb-tpl-group-user")).getByRole("button", { name: /我的模板/ }))
      .toBeInTheDocument();
  });

  it("says how to fill an empty 我的模板, and hides it while searching", async () => {
    stubBackend(tab("t1", "Untitled-1"), TEMPLATES.filter((t) => t.origin !== "user"));
    render(<WorkbenchPanel threadId="t1" />);
    await openTemplates();
    expect(screen.getByTestId("wb-tpl-group-user")).toHaveTextContent("尚无保存的模板");

    fireEvent.change(screen.getByRole("searchbox", { name: "搜索模板" }), { target: { value: "basic" } });
    expect(screen.queryByTestId("wb-tpl-group-user")).toBeNull();
  });

  it("previews a template's steps on demand without loading it", async () => {
    const { saved, detailReads } = stubBackend(tab("t1", "Untitled-1"));
    render(<WorkbenchPanel threadId="t1" />);
    await openTemplates();

    const more = screen.getByTestId("wb-steps-fp-basic-search");
    expect(more).toHaveAttribute("aria-expanded", "false");
    fireEvent.click(more);
    const card = screen.getByTestId("wb-tpl-fp-basic-search");
    // Registry labels where the tool is known, the id otherwise.
    await waitFor(() =>
      expect([...card.querySelectorAll("li")].map((li) => li.textContent)).toEqual([
        "L:msconvert", "msfragger-closed", "percolator",
      ]),
    );
    expect(more).toHaveAttribute("aria-expanded", "true");
    expect(saved().tabs[0].steps).toEqual([]);

    // Read once: collapsing and reopening does not fetch again.
    fireEvent.click(more);
    fireEvent.click(more);
    expect(detailReads()).toBe(1);
  });

  it("loads once however fast the card is clicked, and shows the load in flight", async () => {
    const { saved, detailReads } = stubBackend(tab("t1", "Untitled-1"));
    render(<WorkbenchPanel threadId="t1" />);
    const card = await openTemplates();

    fireEvent.click(card);
    expect(card).toHaveAttribute("aria-busy", "true");
    expect(card).toHaveTextContent("正在载入…");
    fireEvent.click(card);
    fireEvent.keyDown(card, { key: "Enter" });

    await waitFor(() => expect(saved().tabs[0].steps).toHaveLength(3));
    await waitFor(() => expect(card).not.toHaveAttribute("aria-busy"));
    expect(saved().tabs).toHaveLength(1);
    expect(detailReads()).toBe(1);
  });

  it("explains a failed list and retries it", async () => {
    stubBackend(tab("t1", "Untitled-1"));
    const inner = globalThis.fetch as unknown as (i: RequestInfo | URL, n?: RequestInit) => Promise<Response>;
    let fails = 1;
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      if (/\/api\/templates(\?|$)/.test(String(input)) && fails-- > 0) {
        return { ok: false, status: 503, json: async () => ({}) } as Response;
      }
      return inner(input, init);
    }));
    render(<WorkbenchPanel threadId="t1" />);
    await screen.findByText("L:msconvert");
    fireEvent.click(screen.getByRole("button", { name: "模板" }));

    const alert = await screen.findByTestId("wb-tpl-error");
    expect(alert).toHaveTextContent("模板列表加载失败");
    expect(alert).toHaveTextContent("HTTP 503");
    fireEvent.click(within(alert).getByRole("button", { name: "重试" }));
    expect(await screen.findByTestId("wb-tpl-fp-basic-search")).toBeInTheDocument();
  });
});


describe("TemplateGallery scope, evidence and guarded saving", () => {
  const T = [
    { id: "official-a", label: "官方 A", origin: "official", scope: "official", step_count: 2 },
    {
      id: "same", label: "工作区同名", origin: "user", scope: "workspace", step_count: 2,
      evidence_summary: { run_id: "node-1", metrics: [{ id: "psm", value: 9000, constraint: { fdr: 0.01 } }] },
    },
    {
      id: "same", label: "全局同名", origin: "user", scope: "global", step_count: 3, stale: true,
      stale_reason: "toppic 参数 foo 已不被识别",
      evidence_summary: { run_id: "node-2", metrics: [{ id: "psm", value: 8000, constraint: null }] },
    },
  ];

  function stub(list: unknown[] = T) {
    const calls: { url: string; method: string; body: unknown }[] = [];
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const method = (init?.method ?? "GET").toUpperCase();
      calls.push({ url: String(input), method, body: init?.body ? JSON.parse(String(init.body)) : null });
      if (method === "GET" && /\/api\/templates(\?|$)/.test(String(input)))
        return { ok: true, status: 200, json: async () => ({ templates: list }) } as Response;
      if (method === "GET") return { ok: true, status: 200, json: async () => ({ steps: [] }) } as Response;
      return { ok: true, status: 200, json: async () => ({ ok: true, slots: [] }) } as Response;
    }));
    return calls;
  }

  it("reads the list and each step preview with thread_id and scope", async () => {
    const calls = stub();
    render(<TemplateGallery onLoad={vi.fn()} threadId="t1" stepCount={1} />);
    await screen.findByTestId("wb-tpl-official-a");
    expect(calls[0].url).toBe("/api/templates?thread_id=t1");

    fireEvent.click(screen.getAllByTestId("wb-steps-same")[1]);
    await waitFor(() => expect(calls.some((c) => c.url.startsWith("/api/templates/same"))).toBe(true));
    expect(calls.find((c) => c.url.startsWith("/api/templates/same"))!.url)
      .toBe("/api/templates/same?thread_id=t1&scope=global");
  });

  it("shows scope, evidence, the unconstrained marker and the stale reason on the cards", async () => {
    stub();
    render(<TemplateGallery onLoad={vi.fn()} threadId="t1" stepCount={1} />);
    await screen.findByTestId("wb-tpl-official-a");
    const [ws, gl] = screen.getAllByTestId("wb-tpl-same");
    expect(ws).toHaveTextContent("本工作区");
    expect(ws).toHaveTextContent("node-1");
    expect(ws).toHaveTextContent("1% FDR");
    expect(gl).toHaveTextContent("全局");
    expect(gl.querySelector("[data-testid='wb-tpl-unconstrained']")).toHaveTextContent("无约束口径");
    expect(gl.querySelector("[data-testid='wb-tpl-stale']")).toHaveTextContent("toppic 参数 foo 已不被识别");
  });

  it("deletes with the scope of the clicked card, leaving the same id in the other scope alone", async () => {
    const calls = stub();
    render(<TemplateGallery onLoad={vi.fn()} threadId="t1" stepCount={1} />);
    await screen.findByTestId("wb-tpl-official-a");
    fireEvent.click(screen.getAllByTestId("wb-del-same")[1]);
    expect(calls.filter((c) => c.method === "DELETE")).toEqual([]);
    fireEvent.click(screen.getByTestId("wb-del-ok-same"));

    await waitFor(() => expect(calls.some((c) => c.method === "DELETE")).toBe(true));
    const del = calls.filter((c) => c.method === "DELETE");
    expect(del).toHaveLength(1);
    expect(del[0].url).toBe("/api/templates/same?scope=global&thread_id=t1");
  });

  it("offers no delete for a template without an explicit scope", async () => {
    stub([{ id: "old", label: "旧", origin: "user", step_count: 1 }]);
    render(<TemplateGallery onLoad={vi.fn()} threadId="t1" stepCount={1} />);
    await screen.findByTestId("wb-tpl-old");
    expect(screen.queryByTestId("wb-del-old")).toBeNull();
  });

  it("saves into the scope chosen in the dialog", async () => {
    const calls = stub();
    render(<TemplateGallery onLoad={vi.fn()} threadId="t1" tabId="tab-1" stepCount={2} />);
    await screen.findByTestId("wb-tpl-official-a");
    fireEvent.click(screen.getByTestId("wb-tpl-save"));
    fireEvent.change(screen.getByLabelText("标识"), { target: { value: "g-flow" } });
    fireEvent.click(screen.getByTestId("wb-tpl-save-scope-global"));
    fireEvent.click(screen.getByTestId("wb-tpl-save-confirm"));

    await waitFor(() => expect(calls.some((c) => c.method === "POST")).toBe(true));
    const post = calls.find((c) => c.method === "POST")!;
    expect(post.url).toBe("/api/templates/g-flow");
    expect(post.body).toMatchObject({ thread_id: "t1", tab_id: "tab-1", scope: "global" });
  });

  it("disables saving for a canvas that has not run through, and says why", async () => {
    stub();
    render(
      <TemplateGallery
        onLoad={vi.fn()} threadId="t1" stepCount={2} saveBlockedReason="步骤 search 尚未完成"
      />,
    );
    await screen.findByTestId("wb-tpl-official-a");
    expect(screen.getByTestId("wb-tpl-save")).toBeDisabled();
    expect(screen.getByTestId("wb-tpl-save-blocked")).toHaveTextContent("步骤 search 尚未完成");
  });

  it("shows the backend's refusal in the dialog and keeps it open", async () => {
    stub();
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      if ((init?.method ?? "GET") === "POST")
        return { ok: false, status: 422, json: async () => ({ detail: { code: "EVIDENCE_NOT_ELIGIBLE", message: "step search is FAILED" } }) } as Response;
      return { ok: true, status: 200, json: async () => ({ templates: T }) } as Response;
    }));
    render(<TemplateGallery onLoad={vi.fn()} threadId="t1" stepCount={2} />);
    await screen.findByTestId("wb-tpl-official-a");
    fireEvent.click(screen.getByTestId("wb-tpl-save"));
    fireEvent.change(screen.getByLabelText("标识"), { target: { value: "bad" } });
    fireEvent.click(screen.getByTestId("wb-tpl-save-confirm"));
    expect(await screen.findByTestId("wb-tpl-save-error")).toHaveTextContent("step search is FAILED");
    expect(screen.getByTestId("wb-tpl-save-dialog")).toBeInTheDocument();
  });
});
