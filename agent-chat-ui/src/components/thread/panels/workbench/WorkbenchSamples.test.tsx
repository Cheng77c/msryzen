// P3-D1: the sample manifest dialog and the pre-run warnings, through the real panel.
// Confirming goes by a button over REST; the graph pins a version and switches samples
// off; a graph that uses a manifest submits no spectra of its own; warnings are shown
// and never stop the run.
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { GraphDocV3, GraphTab } from "@/lib/graph-doc";
import { resetToolRegistry, type RegistryTool } from "@/lib/tool-registry/registry";
import { FLUSH_RETRY_DELAYS_MS } from "@/hooks/use-graph-doc-sync";
import { WorkbenchPanel } from "./WorkbenchPanel";
import { afterAll as pinAfterAll, beforeAll as pinBeforeAll } from "vitest";
import { setDefaultGraphDocChannel } from "@/hooks/use-graph-doc-sync";
// P5-W2: this file pins the whole-document PUT channel, which stays as the fallback for a backend
// without PATCH /graph-docs; the per-tab PATCH channel is covered by src/hooks/p5w2/.
pinBeforeAll(() => setDefaultGraphDocChannel("put"));
pinAfterAll(() => setDefaultGraphDocChannel("patch"));


const toastMock = vi.hoisted(() => ({
  fn: Object.assign(vi.fn(() => "toast-id"), { success: vi.fn(), error: vi.fn(), warning: vi.fn(), dismiss: vi.fn() }),
}));
vi.mock("sonner", () => ({ toast: toastMock.fn }));

vi.mock("./GraphCanvas", async () => {
  const { createElement, forwardRef, useImperativeHandle } = await import("react");
  const GraphCanvas = forwardRef(function GraphCanvasStub({ steps }: { steps: { step_id: string; tool: string }[] }, ref) {
    useImperativeHandle(ref, () => ({ clientToLocal: (x: number, y: number) => ({ x, y }), fit: () => {}, applyPositions: () => 0 }));
    return createElement("div", null, steps.map((s) => createElement("div", { key: s.step_id, "data-testid": `wb-node-${s.step_id}` }, s.tool)));
  });
  return { GraphCanvas, NODE_W: 210, NODE_H: 100 };
});

const tool = (name: string): RegistryTool => ({
  name, label: `L:${name}`, summary: `about ${name}`, family: ["bottom-up"], version: "1",
  origin: "builtin", available: true, unavailable_reason: null, multi_parent: "single", inputs: [], outputs: [],
});

const ROWS = ["N01", "N02", "N03"].map((k) => ({
  sample_key: k, file: `raw/${k}.mzML`, experiment: "exp1", condition: null, bio_rep: "1",
  tech_rep: null, fraction: null, plex: null, data_type: "DDA",
}));

type Ver = { version: number; status: "proposed" | "confirmed" | "discarded"; origin: string };

function stub(opts: {
  versions?: Ver[]; withRef?: boolean | { version: number; excluded: string[] };
  /** rows of a version, by version number (default: ROWS) */
  rowsByVersion?: Record<number, typeof ROWS>;
  /** the graph's own input files (default: just the FASTA) */
  tabRaw?: string[];
  /** earlier runs of the graph, as /api/dag-tab-runs lists them */
  runs?: unknown[];
  /** the manifest version of m1 is read only once this resolves */
  gateVersion?: Promise<void>;
  /** every graph write fails */
  putFail?: boolean;
  /** a graph write answers only once this resolves */
  gatePut?: Promise<void>; preflight?: unknown; submit?: Record<string, unknown>;
  importPreview?: Record<string, unknown>;
  /** the manifest list answers only once this resolves, after an import was committed */
  gateList?: Promise<void>;
  /** the answer to a committed import waits for this */
  gateCommit?: Promise<void>;
} = {}) {
  let imported = false;
  const versions = (opts.versions ?? [{ version: 1, status: "confirmed", origin: "import" }]).map((v) => ({ ...v }));
  const tab: GraphTab = {
    tab_id: "t1", panel: "bottom-up", title: "S", origin: "user",
    steps: [{ step_id: "A", tool: "msconvert" }], edges: [], positions: {}, runs: [], selection: [],
    raw_paths: opts.tabRaw ?? ["/data/db.fasta"],
    ...(opts.withRef
      ? { samples: { manifest_id: "m1", ...(opts.withRef === true ? { version: 1, excluded: [] } : opts.withRef) } }
      : {}),
  };
  let stored: GraphDocV3 = {
    schema_version: 3, active_tab_id: "t1", panel_active: { "top-down": null, "bottom-up": "t1" }, tabs: [tab], updated_at: "u0",
  };
  let rev = 0;
  let docVersion = 4;
  let puts = 0;
  const ok = (body: unknown) => ({ ok: true, status: 200, json: async () => body, text: async () => JSON.stringify(body) }) as Response;
  const fail = (status: number, body: unknown) => ({ ok: false, status, statusText: "x", json: async () => body, text: async () => JSON.stringify(body) }) as Response;
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    const method = init?.method ?? "GET";
    if (/\/api\/tools(\?|$)/.test(url)) return ok({ rev: "r1", tools: [tool("msconvert")], invalid: [] });
    if (url.includes("/graph-docs")) {
      if (method === "PUT") {
        puts++;
        if (opts.putFail) return fail(500, {});
        if (opts.gatePut) await opts.gatePut;
        stored = { ...(JSON.parse(String(init!.body)).doc as GraphDocV3), updated_at: `u${++rev}` };
        return ok({ ok: true, updated_at: stored.updated_at, version: ++docVersion });
      }
      return ok({ doc: stored, version: docVersion });
    }
    if (/\/api\/threads\/t1$/.test(url)) return ok({ thread_id: "t1", workspace: "/proj", data_roots: [] });
    if (url.includes("/api/sample-manifests/import")) {
      const body = JSON.parse(String(init!.body));
      const prev = opts.importPreview ?? { format: "samples.tsv", rows: ROWS, errors: [], valid: true, content_hash: "h" };
      if (!body.commit) return ok(prev);
      if (opts.gateCommit) await opts.gateCommit;
      imported = true;
      return ok({ ...prev, manifest_id: "m2", version: 1 });
    }
    if (/\/api\/sample-manifests\/m1\/versions\/(\d+)\/(confirm|discard)$/.test(url)) {
      const [, v, to] = /versions\/(\d+)\/(confirm|discard)$/.exec(url)!;
      versions[Number(v) - 1].status = to === "confirm" ? "confirmed" : "discarded";
      return ok({ status: versions[Number(v) - 1].status });
    }
    if (/\/api\/sample-manifests\/m1\/versions\/(\d+)\/export/.test(url)) return { ok: true, status: 200, text: async () => "a\tb" } as Response;
    if (/\/api\/sample-manifests\/m2\/versions\/1$/.test(url)) {
      return ok({ manifest_id: "m2", name: "later", project_path: "/proj", version: 1, status: "confirmed", origin: "import", rows: ROWS.slice(0, 1), corrupt: false, content_hash: "h2", created_at: "t" });
    }
    const one = /\/api\/sample-manifests\/m1\/versions\/(\d+)$/.exec(url);
    if (one) {
      if (opts.gateVersion) await opts.gateVersion;
      const v = versions[Number(one[1]) - 1];
      return ok({ manifest_id: "m1", name: "cohort", project_path: "/proj", ...v, rows: opts.rowsByVersion?.[v.version] ?? ROWS, corrupt: false, content_hash: "h", created_at: "t" });
    }
    if (url.includes("/api/sample-manifests?")) {
      if (imported && opts.gateList) await opts.gateList;
      const last = versions[versions.length - 1];
      return ok({ manifests: [
        { manifest_id: "m1", name: "cohort", latest_confirmed_version: 1, latest: { version: last.version, status: last.status, n_rows: 3 } },
        ...(imported ? [{ manifest_id: "m2", name: "later", latest_confirmed_version: 1, latest: { version: 1, status: "confirmed", n_rows: 1 } }] : []),
      ] });
    }
    if (url.includes("/dag/preflight")) {
      return ok(opts.preflight ?? { valid: true, errors: [], warnings: [], execution_plan: { requires_confirmation: false, implicit_dependencies: [] } });
    }
    if (url.includes("/dag/submit")) {
      if (opts.submit) return fail(400, opts.submit);
      return ok({ ok: true, pre_ref: { job_group_id: "jg1", node_id: "n1", template_id: "tpl" } });
    }
    if (url.includes("/dag-tab-status")) return ok({ steps: {}, rev: "r1" });
    if (/\/api\/dag-tab-runs/.test(url)) return ok({ runs: opts.runs ?? [] });
    if (url.includes("/api/nodes")) return ok({ nodes: [] });
    return fail(404, {});
  });
  vi.stubGlobal("fetch", fetchMock);
  return { fetchMock, saved: () => stored, puts: () => puts, docVersion: () => docVersion };
}

const calls = (m: ReturnType<typeof vi.fn>, re: RegExp, method = "POST") =>
  m.mock.calls.filter(([u, i]) => re.test(String(u)) && ((i as RequestInit | undefined)?.method ?? "GET") === method);

async function openDialog() {
  render(<WorkbenchPanel threadId="t1" />);
  await screen.findByTestId("wb-node-A");
  fireEvent.click(screen.getByTestId("wb-samples-open"));
  await screen.findByTestId("wb-samples-detail");
}

describe("sample manifest dialog", () => {
  beforeEach(() => { vi.unstubAllGlobals(); vi.clearAllMocks(); });
  afterEach(() => { cleanup(); resetToolRegistry(); vi.restoreAllMocks(); });

  it("a proposed version is confirmed by the button, over REST, and is told as awaiting confirmation", async () => {
    const { fetchMock } = stub({ versions: [{ version: 1, status: "proposed", origin: "agent" }] });
    await openDialog();
    expect(screen.getByTestId("wb-samples-proposed").textContent).toContain("需要确认后才能用于运行");
    expect(screen.getByTestId("wb-samples-version-1").textContent).toContain("待确认");
    fireEvent.click(screen.getByTestId("wb-samples-confirm"));
    await waitFor(() => expect(calls(fetchMock, /\/m1\/versions\/1\/confirm$/)).toHaveLength(1));
    const sent = JSON.parse(String((calls(fetchMock, /\/confirm$/)[0][1] as RequestInit).body));
    expect(sent).toMatchObject({ thread_id: "t1", actor: "ui" });
    await waitFor(() => expect(screen.queryByTestId("wb-samples-confirm")).toBeNull());
    expect(screen.getByTestId("wb-samples-version-1").textContent).toContain("已确认");
  });

  it("the graph pins the version, and a ticked-off sample is saved as excluded", async () => {
    const { saved } = stub();
    await openDialog();
    expect(screen.queryByTestId("wb-samples-include-N01")).toBeNull();
    fireEvent.click(screen.getByTestId("wb-samples-use"));
    await screen.findByTestId("wb-samples-include-N01");
    fireEvent.click(screen.getByTestId("wb-samples-include-N02"));
    await waitFor(() => expect((saved().tabs[0] as GraphTab).samples).toEqual({ manifest_id: "m1", version: 1, excluded: ["N02"] }));
    expect(screen.getByTestId("wb-samples-count").textContent).toContain("2 / 3");
    expect(screen.getByTestId("wb-samples-row-N02").getAttribute("data-excluded")).toBe("1");
  });

  it("exports in both formats through the REST export", async () => {
    const { fetchMock } = stub();
    (URL as unknown as { createObjectURL: () => string }).createObjectURL = () => "blob:x";
    (URL as unknown as { revokeObjectURL: () => void }).revokeObjectURL = () => {};
    await openDialog();
    fireEvent.click(screen.getByTestId("wb-samples-export-fragpipe"));
    fireEvent.click(screen.getByTestId("wb-samples-export-tsv"));
    await waitFor(() => expect(calls(fetchMock, /\/export\?/, "GET")).toHaveLength(2));
    expect(calls(fetchMock, /\/export\?/, "GET").map(([u]) => String(u))).toEqual([
      "/api/sample-manifests/m1/versions/1/export?format=fragpipe",
      "/api/sample-manifests/m1/versions/1/export?format=samples.tsv",
    ]);
  });

  it("an import with problems lists them by row and cannot be committed; a clean one can", async () => {
    stub({ importPreview: { format: "samples.tsv", rows: [], valid: false, content_hash: null,
      errors: [{ code: "SAMPLE_KEY_DUPLICATE", row: 2, field: "sample_key", message: "样本键重复：N01" }] } });
    await openDialog();
    fireEvent.change(screen.getByTestId("wb-samples-text"), { target: { value: "sample_key\tfile\nN01\ta.mzML" } });
    fireEvent.change(screen.getByTestId("wb-samples-name"), { target: { value: "new" } });
    fireEvent.click(screen.getByTestId("wb-samples-preview"));
    const list = await screen.findByTestId("wb-samples-problems");
    expect(list.textContent).toContain("第 2 行：样本键重复：N01");
    expect((screen.getByTestId("wb-samples-commit") as HTMLButtonElement).disabled).toBe(true);
  });

  it("a clean import is committed under the chosen name", async () => {
    const { fetchMock } = stub();
    await openDialog();
    fireEvent.change(screen.getByTestId("wb-samples-text"), { target: { value: "sample_key\tfile\nN01\ta.mzML" } });
    fireEvent.change(screen.getByTestId("wb-samples-name"), { target: { value: "new" } });
    fireEvent.click(screen.getByTestId("wb-samples-preview"));
    await screen.findByTestId("wb-samples-valid");
    fireEvent.click(screen.getByTestId("wb-samples-commit"));
    await waitFor(() => expect(calls(fetchMock, /\/import$/).filter(([, i]) => JSON.parse(String((i as RequestInit).body)).commit)).toHaveLength(1));
    const body = JSON.parse(String((calls(fetchMock, /\/import$/)[1][1] as RequestInit).body));
    expect(body).toMatchObject({ project: "/proj", name: "new", commit: true, actor: "ui" });
    await waitFor(() => expect(screen.getByTestId("wb-samples-msg").textContent).toContain("已导入"));
  });

  it("a pick made while a refresh is out is kept: the late answer updates the list and does not move the selection", async () => {
    let release: () => void = () => {};
    const gate = new Promise<void>((r) => { release = r; });
    stub({ gateList: gate });
    await openDialog();
    fireEvent.change(screen.getByTestId("wb-samples-text"), { target: { value: "x" } });
    fireEvent.change(screen.getByTestId("wb-samples-name"), { target: { value: "later" } });
    fireEvent.click(screen.getByTestId("wb-samples-preview"));
    await screen.findByTestId("wb-samples-valid");
    fireEvent.click(screen.getByTestId("wb-samples-commit"));
    await screen.findByTestId("wb-samples-msg");
    // the refresh after the import is still waiting; the user picks the first manifest
    fireEvent.click(screen.getByTestId("wb-samples-manifest-cohort"));
    release();
    await screen.findByTestId("wb-samples-manifest-later");
    await act(async () => { await new Promise((r) => setTimeout(r, 30)); });
    expect(screen.getByTestId("wb-samples-manifest-cohort").getAttribute("aria-pressed")).toBe("true");
    expect(screen.getByTestId("wb-samples-manifest-later").getAttribute("aria-pressed")).toBe("false");
    expect(screen.getByTestId("wb-samples-row-N03")).toBeTruthy();
  });

  it("a pick made while an import is being stored is kept: finishing the import does not take the selection back", async () => {
    let release: () => void = () => {};
    const gate = new Promise<void>((r) => { release = r; });
    stub({ gateCommit: gate });
    await openDialog();
    fireEvent.change(screen.getByTestId("wb-samples-text"), { target: { value: "x" } });
    fireEvent.change(screen.getByTestId("wb-samples-name"), { target: { value: "later" } });
    fireEvent.click(screen.getByTestId("wb-samples-preview"));
    await screen.findByTestId("wb-samples-valid");
    fireEvent.click(screen.getByTestId("wb-samples-commit"));
    fireEvent.click(screen.getByTestId("wb-samples-manifest-cohort"));
    release();
    await screen.findByTestId("wb-samples-manifest-later");
    await act(async () => { await new Promise((r) => setTimeout(r, 30)); });
    expect(screen.getByTestId("wb-samples-manifest-cohort").getAttribute("aria-pressed")).toBe("true");
    expect(screen.getByTestId("wb-samples-manifest-later").getAttribute("aria-pressed")).toBe("false");
  });

  it("an edit after a preview drops the preview, so a changed text is never committed on the old verdict", async () => {
    stub();
    await openDialog();
    fireEvent.change(screen.getByTestId("wb-samples-text"), { target: { value: "x" } });
    fireEvent.click(screen.getByTestId("wb-samples-preview"));
    await screen.findByTestId("wb-samples-valid");
    fireEvent.change(screen.getByTestId("wb-samples-text"), { target: { value: "xy" } });
    expect(screen.queryByTestId("wb-samples-valid")).toBeNull();
    expect((screen.getByTestId("wb-samples-commit") as HTMLButtonElement).disabled).toBe(true);
  });
});

describe("a run of a graph that uses a manifest", () => {
  beforeEach(() => { vi.unstubAllGlobals(); vi.clearAllMocks(); });
  afterEach(() => { cleanup(); resetToolRegistry(); vi.restoreAllMocks(); });

  const runAll = async () => {
    render(<WorkbenchPanel threadId="t1" />);
    await screen.findByTestId("wb-node-A");
    await waitFor(() => expect(screen.getByTestId("wb-samples-badge")).toBeTruthy());
    // the manifest's rows are read before a run is allowed
    await act(async () => { await new Promise((r) => setTimeout(r, 30)); });
    fireEvent.click(screen.getByRole("button", { name: "运行整图" }));
  };

  it("submits no spectra of its own, and shows the warnings of the check without stopping the run", async () => {
    const { fetchMock } = stub({
      withRef: true,
      preflight: {
        valid: true, errors: [], execution_plan: { requires_confirmation: false, implicit_dependencies: [] },
        warnings: [
          { severity: "warning", code: "CONNECT_TYPE_MISMATCH", field: "A->B", message: "A 的输出类型与 B 的输入不匹配" },
          { severity: "warning", code: "FASTA_HAS_DECOY", field: "fasta", message: "序列库已含 rev_ 前缀条目" },
        ],
      },
    });
    await runAll();
    await waitFor(() => expect(calls(fetchMock, /\/dag\/submit/)).toHaveLength(1));
    const body = JSON.parse(String((calls(fetchMock, /\/dag\/submit/)[0][1] as RequestInit).body));
    expect(body.raw_paths).toEqual([]);
    expect(body.fasta_path).toBe("/data/db.fasta");
    const strip = await screen.findByTestId("wb-preflight-warnings");
    expect(within(strip).getByTestId("wb-preflight-warning-0").textContent).toContain("连接的数据类型不匹配");
    expect(within(strip).getByTestId("wb-preflight-warning-1").getAttribute("data-code")).toBe("FASTA_HAS_DECOY");
    fireEvent.click(screen.getByTestId("wb-preflight-warnings-dismiss"));
    expect(screen.queryByTestId("wb-preflight-warnings")).toBeNull();
  });

  it.each([
    ["SAMPLES_UNCONFIRMED", "样本清单尚未确认"],
    ["SAMPLES_PROJECT_MISMATCH", "样本清单属于另一个项目目录"],
    ["PAIRING_AMBIGUOUS", "无法判定这些文件分别属于哪个样本"],
    ["PAIRING_UNMATCHED", "这些文件不属于任何一个样本"],
  ])("a run refused with %s is told in writing", async (code, words) => {
    stub({ withRef: true, submit: { ok: false, error_code: "RUNTIME_ERROR", message: `[${code}] detail-text` } });
    await runAll();
    await waitFor(() => expect(toastMock.fn.error).toHaveBeenCalled());
    const said = String((toastMock.fn.error.mock.calls as unknown as unknown[][])[0][0]);
    expect(said).toContain(words);
    expect(said).not.toContain(`[${code}]`);
  });
});

describe("run after a change of the sample selection (CX-1 fix 1)", () => {
  beforeEach(() => { vi.unstubAllGlobals(); vi.clearAllMocks(); });
  afterEach(() => { cleanup(); resetToolRegistry(); vi.restoreAllMocks(); });

  const bodyOf = (m: ReturnType<typeof vi.fn>, re: RegExp) =>
    JSON.parse(String((calls(m, re)[0][1] as RequestInit).body));

  async function untickN02() {
    render(<WorkbenchPanel threadId="t1" />);
    await screen.findByTestId("wb-node-A");
    await waitFor(() => expect(screen.getByTestId("wb-samples-badge")).toBeTruthy());
    fireEvent.click(screen.getByTestId("wb-samples-open"));
    await screen.findByTestId("wb-samples-include-N02");
    await act(async () => { await new Promise((r) => setTimeout(r, 30)); });
    fireEvent.click(screen.getByTestId("wb-samples-include-N02"));
  }

  it("waits for the selection to be stored, then checks and submits the same stored version", async () => {
    let release: () => void = () => {};
    const gate = new Promise<void>((r) => { release = r; });
    const { fetchMock, saved, docVersion } = stub({ withRef: true, gatePut: gate });
    await untickN02();
    fireEvent.click(screen.getByRole("button", { name: "运行整图" }));
    await act(async () => { await new Promise((r) => setTimeout(r, 250)); });
    // the write is out and has not been answered: nothing may be checked or submitted yet
    expect(calls(fetchMock, /\/dag\/preflight/)).toHaveLength(0);
    expect(calls(fetchMock, /\/dag\/submit/)).toHaveLength(0);
    release();
    await waitFor(() => expect(calls(fetchMock, /\/dag\/submit/)).toHaveLength(1));
    expect((saved().tabs[0] as GraphTab).samples?.excluded).toEqual(["N02"]);
    expect(bodyOf(fetchMock, /\/dag\/preflight/).tab_version).toBe(docVersion());
    expect(bodyOf(fetchMock, /\/dag\/submit/).tab_version).toBe(docVersion());
  });

  it("does not run when the selection could not be stored, and says so", async () => {
    (FLUSH_RETRY_DELAYS_MS as number[]).fill(0);
    const { fetchMock } = stub({ withRef: true, putFail: true });
    await untickN02();
    fireEvent.click(screen.getByRole("button", { name: "运行整图" }));
    await waitFor(() => expect(toastMock.fn.error).toHaveBeenCalled());
    expect(String((toastMock.fn.error.mock.calls as unknown as unknown[][])[0][0])).toContain("保存");
    expect(calls(fetchMock, /\/dag\/preflight/)).toHaveLength(0);
    expect(calls(fetchMock, /\/dag\/submit/)).toHaveLength(0);
  });
});

describe("a newer version of the same manifest (DEC-093 P2)", () => {
  beforeEach(() => { vi.unstubAllGlobals(); vi.clearAllMocks(); });
  afterEach(() => { cleanup(); resetToolRegistry(); vi.restoreAllMocks(); });

  const row = (k: string) => ({ ...ROWS[0], sample_key: k, file: `raw/${k}.mzML` });

  it("keeps the switched-off samples that are still there; a new sample is on, a gone one drops out", async () => {
    const { saved } = stub({
      withRef: { version: 1, excluded: ["N02", "N03"] },
      versions: [{ version: 1, status: "confirmed", origin: "import" }, { version: 2, status: "confirmed", origin: "import" }],
      rowsByVersion: { 2: [row("N01"), row("N02"), row("N04")] },
    });
    render(<WorkbenchPanel threadId="t1" />);
    await screen.findByTestId("wb-node-A");
    fireEvent.click(screen.getByTestId("wb-samples-open"));
    await screen.findByTestId("wb-samples-detail");
    fireEvent.click(screen.getByTestId("wb-samples-version-2"));
    await screen.findByTestId("wb-samples-row-N04");
    fireEvent.click(screen.getByTestId("wb-samples-use"));
    await waitFor(() => expect((saved().tabs[0] as GraphTab).samples?.version).toBe(2));
    expect((saved().tabs[0] as GraphTab).samples?.excluded).toEqual(["N02"]);
    expect((screen.getByTestId("wb-samples-include-N04") as HTMLInputElement).checked).toBe(true);
    expect((screen.getByTestId("wb-samples-include-N02") as HTMLInputElement).checked).toBe(false);
  });
});

describe("words of the dialog and the strip", () => {
  beforeEach(() => { vi.unstubAllGlobals(); vi.clearAllMocks(); });
  afterEach(() => { cleanup(); resetToolRegistry(); vi.restoreAllMocks(); });

  it("a warning's English backend detail is not shown; its written explanation is", async () => {
    stub({
      withRef: true,
      preflight: {
        valid: true, errors: [], execution_plan: { requires_confirmation: false, implicit_dependencies: [] },
        warnings: [{ severity: "warning", code: "REDUNDANT_CONVERSION", field: "steps.A",
          message: "every input is already mzML/mzXML, so A would rewrite the same spectra; read the spectra from workflow.raw" }],
      },
    });
    render(<WorkbenchPanel threadId="t1" />);
    await screen.findByTestId("wb-node-A");
    await waitFor(() => expect(screen.getByTestId("wb-samples-badge")).toBeTruthy());
    await act(async () => { await new Promise((r) => setTimeout(r, 30)); });
    fireEvent.click(screen.getByRole("button", { name: "运行整图" }));
    const strip = await screen.findByTestId("wb-preflight-warnings");
    expect(strip.textContent).toContain("格式转换可能多余");
    expect(strip.textContent).not.toContain("workflow.raw");
    expect(strip.textContent).not.toContain("mzML");
  });

  it("an English detail is never shown, also when it holds Chinese words (a Chinese step id)", async () => {
    stub({
      withRef: true,
      preflight: {
        valid: true, errors: [], execution_plan: { requires_confirmation: false, implicit_dependencies: [] },
        warnings: [{ severity: "warning", code: "REDUNDANT_CONVERSION", field: "steps.转换",
          message: "every input of 转换 is already mzML, so 转换 would rewrite the same spectra; read them from workflow.raw" }],
      },
    });
    render(<WorkbenchPanel threadId="t1" />);
    await screen.findByTestId("wb-node-A");
    await waitFor(() => expect(screen.getByTestId("wb-samples-badge")).toBeTruthy());
    await act(async () => { await new Promise((r) => setTimeout(r, 30)); });
    fireEvent.click(screen.getByRole("button", { name: "运行整图" }));
    const strip = await screen.findByTestId("wb-preflight-warnings");
    expect(strip.textContent).toContain("格式转换可能多余");
    expect(strip.textContent).not.toContain("workflow.raw");
    expect(strip.textContent).not.toContain("rewrite");
  });

  it("a row problem that already names its file line is not prefixed a second time", async () => {
    stub({ importPreview: { format: "samples.tsv", rows: [], valid: false, content_hash: null,
      errors: [{ code: "SAMPLES_PARSE", row: 6, field: null, message: "第 6 行有 3 列，表头有 2 列" }] } });
    await openDialog();
    fireEvent.change(screen.getByTestId("wb-samples-text"), { target: { value: "x" } });
    fireEvent.click(screen.getByTestId("wb-samples-preview"));
    const list = await screen.findByTestId("wb-samples-problems");
    expect(list.textContent).toBe("第 6 行有 3 列，表头有 2 列");
  });
});

describe("taking a graph off its manifest (CX-1 fix 4)", () => {
  beforeEach(() => { vi.unstubAllGlobals(); vi.clearAllMocks(); });
  afterEach(() => { cleanup(); resetToolRegistry(); vi.restoreAllMocks(); });

  it("the graph's own input files are not overwritten by an earlier run's while the manifest is still being read", async () => {
    let release: () => void = () => {};
    const gate = new Promise<void>((r) => { release = r; });
    const { saved } = stub({
      withRef: true, gateVersion: gate, tabRaw: ["/data/a.mzML", "/data/db.fasta"],
      runs: [{ run_id: "r1", metadata: { fasta_path: "/data/db.fasta", raw_paths: ["/hist/old.mzML"] } }],
    });
    render(<WorkbenchPanel threadId="t1" />);
    await screen.findByTestId("wb-node-A");
    // the run history is answered while the manifest's rows are not
    await act(async () => { await new Promise((r) => setTimeout(r, 300)); });
    release();
    await act(async () => { await new Promise((r) => setTimeout(r, 50)); });
    fireEvent.click(screen.getByTestId("wb-samples-open"));
    await screen.findByTestId("wb-samples-unuse");
    fireEvent.click(screen.getByTestId("wb-samples-unuse"));
    await waitFor(() => expect((saved().tabs[0] as GraphTab).samples ?? null).toBeNull());
    expect((saved().tabs[0] as GraphTab).raw_paths).toEqual(["/data/a.mzML", "/data/db.fasta"]);
  });
});
